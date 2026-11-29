//! Multi-core parallel execution for certified normal-form loops.
//!
//! Uses `std::thread::scope` over disjoint lane chunks with zero `unsafe` code,
//! preserving exact source trap/return ordering (minimum lane index, L15),
//! exact overflow semantics, and exact step accounting.

use std::ops::Range;

use super::{
    Stop,
    fast_lanes::{ArrSource, FProg, FStmt, FStop, FVal, LaneRange, ReadArr, eval_expr},
    value::{Array, Elems, Val},
};
use crate::{
    eval::TrapCategory,
    front::Span,
    general_net::normal_form::{ArrayLaw, LoopNode},
};

fn chunk_bounds(count: usize, workers: usize) -> Vec<Range<usize>> {
    let p = workers.clamp(1, (count / 4096).max(1));
    let base = count / p;
    let rem = count % p;
    let mut out = Vec::with_capacity(p);
    let mut start = 0;
    for t in 0..p {
        let len = base + usize::from(t < rem);
        out.push(start..start + len);
        start += len;
    }
    out
}

/// Dispatch parallel execution across `workers` threads. Returns `None` to fall
/// back cleanly to `run_serial_fast`.
pub(super) fn try_run_parallel(
    prog: &FProg,
    range: LaneRange,
    arrays: &[Array],
    node: &LoopNode,
    workers: usize,
    steps: &mut u64,
    step_limit: u64,
) -> Option<Result<Vec<FVal>, Stop>> {
    let count = range.len();
    let chunks = chunk_bounds(count, workers);
    if chunks.len() <= 1 {
        return None;
    }
    let has_combine = node
        .arrays
        .iter()
        .any(|(_, law)| matches!(law, ArrayLaw::Combine { .. }));

    if node.carried.is_empty() && !has_combine {
        return par_independent(prog, range, arrays, node, &chunks, steps, step_limit);
    }
    if node.carried.is_empty() && has_combine && !prog.has_return {
        return par_histogram(prog, range, arrays, node, &chunks, steps, step_limit);
    }
    if !node.carried.is_empty() && !has_combine {
        if prog.has_store {
            return super::fast_par_compact::par_compaction(
                prog, range, arrays, node, &chunks, steps, step_limit,
            );
        }
        return super::fast_par_monoid::par_carried_scalar(
            prog, range, arrays, node, &chunks, steps, step_limit,
        );
    }
    None
}

// ---------------------------------------------------------------------------
// 1. Independent / Search / WriteOnly parallel lanes (e.g., first-20, maps)
// ---------------------------------------------------------------------------

struct IndChunkOut {
    event: Option<(usize, FStop)>,
    writes: Vec<(u16, usize, FVal)>,
    steps: u64,
}

pub(super) fn exec_block_ro_buf(
    prog: &FProg,
    stmts_range: Range<usize>,
    slots: &mut [FVal],
    arrs: &[ReadArr<'_>],
    writes: &mut Vec<(u16, usize, FVal)>,
    steps: &mut u64,
    step_budget: u64,
) -> Result<(), Stop> {
    for stmt in &prog.stmts[stmts_range] {
        *steps += 1;
        if *steps > step_budget {
            return Err(Stop::tool("step limit"));
        }
        match stmt {
            FStmt::Assign { slot, expr } => {
                slots[*slot as usize] = eval_expr(prog, *expr, slots, arrs)?;
            }
            FStmt::Store {
                arr,
                idx,
                val,
                span,
            } => {
                let v = eval_expr(prog, *val, slots, arrs)?;
                let FVal::U32(i) = eval_expr(prog, *idx, slots, arrs)? else {
                    return Err(Stop::internal("store index type"));
                };
                if (i as usize) >= arrs[*arr as usize].len() {
                    return Err(Stop::Trap(TrapCategory::IndexOutOfBounds, *span));
                }
                writes.push((*arr, i as usize, v));
            }
            FStmt::Eval(e) => {
                let _ = eval_expr(prog, *e, slots, arrs)?;
            }
            FStmt::If { cond, yes, no } => {
                let FVal::Bool(b) = eval_expr(prog, *cond, slots, arrs)? else {
                    return Err(Stop::internal("if condition type"));
                };
                let branch = if b { yes.clone() } else { no.clone() };
                if !branch.is_empty() {
                    exec_block_ro_buf(prog, branch, slots, arrs, writes, steps, step_budget)?;
                }
            }
            FStmt::Return { val, .. } => {
                let v = match val {
                    Some(e) => eval_expr(prog, *e, slots, arrs)?.to_val(),
                    None => Val::Unit,
                };
                return Err(Stop::Return(v));
            }
        }
    }
    Ok(())
}

fn par_independent(
    prog: &FProg,
    range: LaneRange,
    arrays: &[Array],
    node: &LoopNode,
    chunks: &[Range<usize>],
    steps: &mut u64,
    step_limit: u64,
) -> Option<Result<Vec<FVal>, Stop>> {
    // If any written array is also read (Own read-after-write inside a lane), skip to serial.
    if node
        .arrays
        .iter()
        .any(|(_, law)| matches!(law, ArrayLaw::Own))
        && prog.has_store
    {
        return None;
    }
    let budget = step_limit.saturating_sub(*steps);
    let guards: Vec<_> = arrays.iter().map(|a| a.borrow()).collect();
    let ro: Vec<ReadArr<'_>> = guards.iter().map(|g| ReadArr::from_elems(g)).collect();
    let ro_slice = ro.as_slice();

    let results: Vec<IndChunkOut> = std::thread::scope(|scope| {
        let handles: Vec<_> = chunks
            .iter()
            .map(|ch| {
                let ch = ch.clone();
                scope.spawn(move || {
                    let mut slots = prog.init_scalars.clone();
                    let mut writes = Vec::new();
                    let mut local_steps = 0u64;
                    let ind = prog.ind_slot as usize;
                    for k in ch {
                        slots[ind] = range.at(k);
                        if let Err(stop) = exec_block_ro_buf(
                            prog,
                            prog.root.clone(),
                            &mut slots,
                            ro_slice,
                            &mut writes,
                            &mut local_steps,
                            budget,
                        ) {
                            return IndChunkOut {
                                event: Some((k, FStop::from_stop(stop))),
                                writes,
                                steps: local_steps,
                            };
                        }
                    }
                    IndChunkOut {
                        event: None,
                        writes,
                        steps: local_steps,
                    }
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    drop(guards);

    let first_event = results
        .iter()
        .enumerate()
        .filter_map(|(ci, r)| r.event.as_ref().map(|(k, s)| (ci, *k, s.clone())))
        .min_by_key(|(_, k, _)| *k);

    if let Some((ci, _, fstop)) = first_event {
        let used: u64 = results[..=ci].iter().map(|r| r.steps).sum();
        *steps = steps.saturating_add(used);
        if *steps > step_limit {
            return Some(Err(Stop::tool("step limit")));
        }
        let stop = fstop.into_stop();
        if let Stop::Return(v) = stop {
            for r in &results[..=ci] {
                if let Err(e) = apply_writes(arrays, &r.writes) {
                    return Some(Err(e));
                }
            }
            return Some(Err(Stop::Return(v)));
        }
        return Some(Err(stop));
    }

    let total_steps: u64 = results.iter().map(|r| r.steps).sum();
    *steps = steps.saturating_add(total_steps);
    if *steps > step_limit {
        return Some(Err(Stop::tool("step limit")));
    }

    for r in &results {
        if let Err(e) = apply_writes(arrays, &r.writes) {
            return Some(Err(e));
        }
    }
    Some(Ok(prog.init_scalars.clone()))
}

fn apply_writes(arrays: &[Array], writes: &[(u16, usize, FVal)]) -> Result<(), Stop> {
    if writes.is_empty() {
        return Ok(());
    }
    let mut borrowed: Vec<Option<std::cell::RefMut<'_, Elems>>> =
        (0..arrays.len()).map(|_| None).collect();
    for &(arr, idx, val) in writes {
        let guard = borrowed[arr as usize].get_or_insert_with(|| arrays[arr as usize].borrow_mut());
        let ok = match (&mut **guard, val) {
            (Elems::I32(v), FVal::I32(x)) => v.get_mut(idx).map(|s| *s = x),
            (Elems::U32(v), FVal::U32(x)) => v.get_mut(idx).map(|s| *s = x),
            (Elems::F32(v), FVal::F32(x)) => v.get_mut(idx).map(|s| *s = x),
            _ => return Err(Stop::internal("write type")),
        };
        if ok.is_none() {
            return Err(Stop::internal("write bounds"));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// 2. Parallel Combine / Histogram (e.g., hist-20)
// ---------------------------------------------------------------------------

struct HistArrs<'a> {
    ro: &'a [ReadArr<'a>],
    target: u16,
    bins_i64: &'a mut [i64],
    min_pref: &'a mut [i64],
    max_pref: &'a mut [i64],
    is_u32: bool,
    overflowed: bool,
}

impl ArrSource for HistArrs<'_> {
    #[inline(always)]
    fn arr_len(&self, arr: u16) -> usize {
        if arr == self.target {
            self.bins_i64.len()
        } else {
            self.ro[arr as usize].len()
        }
    }
    #[inline(always)]
    fn arr_get(&self, arr: u16, i: usize, span: Span) -> Result<FVal, Stop> {
        if arr == self.target {
            let v = *self
                .bins_i64
                .get(i)
                .ok_or(Stop::Trap(TrapCategory::IndexOutOfBounds, span))?;
            if self.is_u32 {
                Ok(FVal::U32(v as u32))
            } else {
                Ok(FVal::I32(v as i32))
            }
        } else {
            self.ro[arr as usize].get(i, span)
        }
    }
}

fn exec_hist_block(
    prog: &FProg,
    stmts_range: Range<usize>,
    slots: &mut [FVal],
    h: &mut HistArrs<'_>,
    steps: &mut u64,
    budget: u64,
) -> Result<(), Stop> {
    for stmt in &prog.stmts[stmts_range] {
        *steps += 1;
        if *steps > budget {
            return Err(Stop::tool("step limit"));
        }
        match stmt {
            FStmt::Assign { slot, expr } => {
                slots[*slot as usize] = eval_expr(prog, *expr, slots, h)?;
            }
            FStmt::Store {
                arr,
                idx,
                val,
                span,
            } => {
                if *arr != h.target {
                    h.overflowed = true;
                    return Ok(());
                }
                let v = eval_expr(prog, *val, slots, h)?;
                let FVal::U32(i) = eval_expr(prog, *idx, slots, h)? else {
                    return Err(Stop::internal("hist index"));
                };
                let b = i as usize;
                if b >= h.bins_i64.len() {
                    return Err(Stop::Trap(TrapCategory::IndexOutOfBounds, *span));
                }
                match v {
                    FVal::I32(x) if !h.is_u32 => {
                        let next = i64::from(x);
                        h.bins_i64[b] = next;
                        if next < h.min_pref[b] {
                            h.min_pref[b] = next;
                        }
                        if next > h.max_pref[b] {
                            h.max_pref[b] = next;
                        }
                    }
                    FVal::U32(x) if h.is_u32 => {
                        h.bins_i64[b] = i64::from(x);
                    }
                    _ => {
                        h.overflowed = true;
                        return Ok(());
                    }
                }
            }
            FStmt::Eval(e) => {
                let _ = eval_expr(prog, *e, slots, h)?;
            }
            FStmt::If { cond, yes, no } => {
                let FVal::Bool(b) = eval_expr(prog, *cond, slots, h)? else {
                    return Err(Stop::internal("if cond"));
                };
                let branch = if b { yes.clone() } else { no.clone() };
                if !branch.is_empty() {
                    exec_hist_block(prog, branch, slots, h, steps, budget)?;
                    if h.overflowed {
                        return Ok(());
                    }
                }
            }
            FStmt::Return { .. } => {
                h.overflowed = true;
                return Ok(());
            }
        }
    }
    Ok(())
}

fn par_histogram(
    prog: &FProg,
    range: LaneRange,
    arrays: &[Array],
    node: &LoopNode,
    chunks: &[Range<usize>],
    steps: &mut u64,
    step_limit: u64,
) -> Option<Result<Vec<FVal>, Stop>> {
    // Support single small Combine array with addition (i32 checked or u32 wrapping/checked).
    let written: Vec<usize> = prog
        .written_arrs
        .iter()
        .enumerate()
        .filter_map(|(i, &w)| w.then_some(i))
        .collect();
    if written.len() != 1 {
        return None;
    }
    let target = written[0] as u16;
    let wrapping = node.arrays.iter().find_map(|(name, law)| {
        (prog.arr_name_to_idx.get(name) == Some(&target))
            .then_some(law)
            .and_then(|l| match l {
                ArrayLaw::Combine { wrapping } => Some(*wrapping),
                _ => None,
            })
    })?;
    let (bins, is_u32, is_wrapping) = {
        let b = arrays[target as usize].borrow();
        match &*b {
            Elems::I32(v) if v.len() <= 65536 => (v.len(), false, wrapping),
            Elems::U32(v) if v.len() <= 65536 => (v.len(), true, wrapping),
            _ => return None,
        }
    };
    let budget = step_limit.saturating_sub(*steps);
    let guards: Vec<_> = arrays.iter().map(|a| a.borrow()).collect();
    let ro: Vec<ReadArr<'_>> = guards.iter().map(|g| ReadArr::from_elems(g)).collect();
    let ro_slice = ro.as_slice();

    struct HistOut {
        bins: Vec<i64>,
        min_pref: Vec<i64>,
        max_pref: Vec<i64>,
        steps: u64,
        fallback: bool,
    }

    let outs: Vec<HistOut> = std::thread::scope(|scope| {
        let handles: Vec<_> = chunks
            .iter()
            .map(|ch| {
                let ch = ch.clone();
                scope.spawn(move || {
                    let mut slots = prog.init_scalars.clone();
                    let mut local_bins = vec![0i64; bins];
                    let mut min_pref = vec![0i64; bins];
                    let mut max_pref = vec![0i64; bins];
                    let mut local_steps = 0u64;
                    let ind = prog.ind_slot as usize;
                    let mut h = HistArrs {
                        ro: ro_slice,
                        target,
                        bins_i64: &mut local_bins,
                        min_pref: &mut min_pref,
                        max_pref: &mut max_pref,
                        is_u32,
                        overflowed: false,
                    };
                    for k in ch {
                        slots[ind] = range.at(k);
                        if exec_hist_block(
                            prog,
                            prog.root.clone(),
                            &mut slots,
                            &mut h,
                            &mut local_steps,
                            budget,
                        )
                        .is_err()
                            || h.overflowed
                        {
                            return HistOut {
                                bins: Vec::new(),
                                min_pref: Vec::new(),
                                max_pref: Vec::new(),
                                steps: local_steps,
                                fallback: true,
                            };
                        }
                    }
                    HistOut {
                        bins: local_bins,
                        min_pref,
                        max_pref,
                        steps: local_steps,
                        fallback: false,
                    }
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    drop(guards);

    if outs.iter().any(|o| o.fallback) {
        return None;
    }
    let total_steps: u64 = outs.iter().map(|o| o.steps).sum();
    *steps = steps.saturating_add(total_steps);
    if *steps > step_limit {
        return Some(Err(Stop::tool("step limit")));
    }

    // Verify zero intermediate overflow before committing!
    let mut target_guard = arrays[target as usize].borrow_mut();
    match &mut *target_guard {
        Elems::I32(base) => {
            let mut running: Vec<i64> = base.iter().map(|&x| i64::from(x)).collect();
            for o in &outs {
                for (b, run) in running.iter_mut().enumerate().take(bins) {
                    let lo = *run + o.min_pref[b];
                    let hi = *run + o.max_pref[b];
                    if lo < i64::from(i32::MIN) || hi > i64::from(i32::MAX) {
                        return None; // Replay serially for exact trap position.
                    }
                    *run += o.bins[b];
                }
            }
            for (dst, val) in base.iter_mut().zip(running) {
                *dst = val as i32;
            }
        }
        Elems::U32(base) => {
            if is_wrapping {
                for o in &outs {
                    for (dst, &delta) in base.iter_mut().zip(&o.bins) {
                        *dst = dst.wrapping_add(delta as u32);
                    }
                }
            } else {
                let mut running: Vec<u64> = base.iter().map(|&x| u64::from(x)).collect();
                for o in &outs {
                    for (run, &delta) in running.iter_mut().zip(&o.bins) {
                        *run += delta as u64;
                        if *run > u64::from(u32::MAX) {
                            return None;
                        }
                    }
                }
                for (dst, val) in base.iter_mut().zip(running) {
                    *dst = val as u32;
                }
            }
        }
        _ => return None,
    }
    Some(Ok(prog.init_scalars.clone()))
}
