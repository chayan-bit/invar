//! Multi-core parallel compaction (`Counter` + `ArrayLaw::Compaction`).

use std::ops::Range;

use super::{
    Stop,
    fast_lanes::{FProg, FStmt, FVal, LaneRange, ReadArr, eval_expr},
    value::{Array, Elems},
};
use crate::{
    eval::TrapCategory,
    general_net::normal_form::{ArrayLaw, IntTy, LoopNode, Rep},
};

// ---------------------------------------------------------------------------
// 3. Parallel Compaction (Counter + ArrayLaw::Compaction, e.g., compact-20)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn exec_count_block(
    prog: &FProg,
    stmts_range: Range<usize>,
    slots: &mut [FVal],
    arrs: &[ReadArr<'_>],
    target_arr: u16,
    counter_slot: usize,
    steps: &mut u64,
    budget: u64,
) -> Result<bool, Stop> {
    for stmt in &prog.stmts[stmts_range] {
        *steps += 1;
        if *steps > budget {
            return Err(Stop::tool("step limit"));
        }
        match stmt {
            FStmt::Assign { slot, expr } => {
                slots[*slot as usize] = eval_expr(prog, *expr, slots, arrs)?;
            }
            FStmt::Store { arr, idx, val, .. } => {
                if *arr != target_arr {
                    return Ok(false);
                }
                let _ = eval_expr(prog, *val, slots, arrs)?;
                let idx_v = eval_expr(prog, *idx, slots, arrs)?;
                if idx_v != slots[counter_slot] {
                    return Ok(false);
                }
            }
            FStmt::Eval(e) => {
                let _ = eval_expr(prog, *e, slots, arrs)?;
            }
            FStmt::If { cond, yes, no } => {
                let FVal::Bool(b) = eval_expr(prog, *cond, slots, arrs)? else {
                    return Err(Stop::internal("if cond"));
                };
                let branch = if b { yes.clone() } else { no.clone() };
                if !branch.is_empty()
                    && !exec_count_block(
                        prog,
                        branch,
                        slots,
                        arrs,
                        target_arr,
                        counter_slot,
                        steps,
                        budget,
                    )?
                {
                    return Ok(false);
                }
            }
            FStmt::Return { .. } => return Ok(false),
        }
    }
    Ok(true)
}

enum MutSlice<'a> {
    I32(&'a mut [i32]),
    U32(&'a mut [u32]),
    F32(&'a mut [crate::numeric_contract::F32Bits]),
}

impl MutSlice<'_> {
    #[inline(always)]
    fn set(&mut self, i: usize, v: FVal) -> bool {
        match (self, v) {
            (Self::I32(s), FVal::I32(x)) => s.get_mut(i).map(|d| *d = x).is_some(),
            (Self::U32(s), FVal::U32(x)) => s.get_mut(i).map(|d| *d = x).is_some(),
            (Self::F32(s), FVal::F32(x)) => s.get_mut(i).map(|d| *d = x).is_some(),
            _ => false,
        }
    }
}

fn exec_scatter_block(
    prog: &FProg,
    stmts_range: Range<usize>,
    slots: &mut [FVal],
    arrs: &[ReadArr<'_>],
    target_arr: u16,
    base_offset: usize,
    out_slice: &mut MutSlice<'_>,
) -> Result<(), Stop> {
    for stmt in &prog.stmts[stmts_range] {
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
                    return Err(Stop::internal("compact idx"));
                };
                if *arr != target_arr || !out_slice.set(i as usize - base_offset, v) {
                    return Err(Stop::Trap(TrapCategory::IndexOutOfBounds, *span));
                }
            }
            FStmt::Eval(e) => {
                let _ = eval_expr(prog, *e, slots, arrs)?;
            }
            FStmt::If { cond, yes, no } => {
                let FVal::Bool(b) = eval_expr(prog, *cond, slots, arrs)? else {
                    return Err(Stop::internal("if cond"));
                };
                let branch = if b { yes.clone() } else { no.clone() };
                if !branch.is_empty() {
                    exec_scatter_block(
                        prog,
                        branch,
                        slots,
                        arrs,
                        target_arr,
                        base_offset,
                        out_slice,
                    )?;
                }
            }
            FStmt::Return { .. } => return Err(Stop::internal("unexpected return")),
        }
    }
    Ok(())
}

pub(super) fn par_compaction(
    prog: &FProg,
    range: LaneRange,
    arrays: &[Array],
    node: &LoopNode,
    chunks: &[Range<usize>],
    steps: &mut u64,
    step_limit: u64,
) -> Option<Result<Vec<FVal>, Stop>> {
    if prog.has_return || node.carried.len() != 1 {
        return None;
    }
    let carried = &node.carried[0];
    let (Rep::Counter(IntTy::U32) | Rep::LiftedSum(IntTy::U32)) = carried.rep else {
        return None;
    };
    let counter_slot = *prog.slot_map.get(&carried.var)? as usize;
    let FVal::U32(entry_c) = prog.init_scalars[counter_slot] else {
        return None;
    };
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
    let is_compact = node.arrays.iter().any(|(name, law)| {
        prog.arr_name_to_idx.get(name) == Some(&target)
            && matches!(law, ArrayLaw::Compaction { .. })
    });
    if !is_compact {
        return None;
    }

    let budget = step_limit.saturating_sub(*steps);
    let guards: Vec<_> = arrays.iter().map(|a| a.borrow()).collect();
    let ro: Vec<ReadArr<'_>> = guards.iter().map(|g| ReadArr::from_elems(g)).collect();
    let ro_slice = ro.as_slice();
    let out_len = ro_slice[target as usize].len();

    // Pass 1: parallel count per chunk.
    let counts: Vec<Option<(u32, u64)>> = std::thread::scope(|scope| {
        let handles: Vec<_> = chunks
            .iter()
            .map(|ch| {
                let ch = ch.clone();
                scope.spawn(move || {
                    let mut slots = prog.init_scalars.clone();
                    slots[counter_slot] = FVal::U32(0);
                    let mut local_steps = 0u64;
                    let ind = prog.ind_slot as usize;
                    for k in ch {
                        slots[ind] = range.at(k);
                        match exec_count_block(
                            prog,
                            prog.root.clone(),
                            &mut slots,
                            ro_slice,
                            target,
                            counter_slot,
                            &mut local_steps,
                            budget,
                        ) {
                            Ok(true) => {}
                            _ => return None,
                        }
                    }
                    let FVal::U32(c) = slots[counter_slot] else {
                        return None;
                    };
                    Some((c, local_steps))
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    drop(guards);

    let mut offsets = Vec::with_capacity(chunks.len() + 1);
    let mut cur = entry_c as u64;
    let mut total_steps = 0u64;
    offsets.push(cur as usize);
    for item in counts {
        let (c, st) = item?;
        cur += u64::from(c);
        if cur > u64::from(u32::MAX) || (cur as usize) > out_len {
            return None;
        }
        total_steps += st;
        offsets.push(cur as usize);
    }
    *steps = steps.saturating_add(total_steps);
    if *steps > step_limit {
        return Some(Err(Stop::tool("step limit")));
    }

    // Pass 2: parallel scatter into disjoint mutable slices of target array!
    let ro_guards: Vec<_> = arrays
        .iter()
        .enumerate()
        .map(|(i, a)| (i != target as usize).then(|| a.borrow()))
        .collect();
    let mut target_mut = arrays[target as usize].borrow_mut();
    let empty_ro: [i32; 0] = [];
    let ro2: Vec<ReadArr<'_>> = ro_guards
        .iter()
        .map(|g| match g {
            Some(r) => ReadArr::from_elems(r),
            None => ReadArr::I32(&empty_ro),
        })
        .collect();
    let ro2_slice = ro2.as_slice();

    let mut slices: Vec<MutSlice<'_>> = Vec::with_capacity(chunks.len());
    match &mut *target_mut {
        Elems::I32(v) => {
            let mut rest = &mut v[offsets[0]..offsets[chunks.len()]];
            for t in 0..chunks.len() {
                let len = offsets[t + 1] - offsets[t];
                let (head, tail) = rest.split_at_mut(len);
                slices.push(MutSlice::I32(head));
                rest = tail;
            }
        }
        Elems::U32(v) => {
            let mut rest = &mut v[offsets[0]..offsets[chunks.len()]];
            for t in 0..chunks.len() {
                let len = offsets[t + 1] - offsets[t];
                let (head, tail) = rest.split_at_mut(len);
                slices.push(MutSlice::U32(head));
                rest = tail;
            }
        }
        Elems::F32(v) => {
            let mut rest = &mut v[offsets[0]..offsets[chunks.len()]];
            for t in 0..chunks.len() {
                let len = offsets[t + 1] - offsets[t];
                let (head, tail) = rest.split_at_mut(len);
                slices.push(MutSlice::F32(head));
                rest = tail;
            }
        }
    }

    let ok = std::thread::scope(|scope| {
        let handles: Vec<_> = chunks
            .iter()
            .zip(slices)
            .enumerate()
            .map(|(t, (ch, mut sl))| {
                let ch = ch.clone();
                let base_off = offsets[t];
                scope.spawn(move || {
                    let mut slots = prog.init_scalars.clone();
                    slots[counter_slot] = FVal::U32(base_off as u32);
                    let ind = prog.ind_slot as usize;
                    for k in ch {
                        slots[ind] = range.at(k);
                        if exec_scatter_block(
                            prog,
                            prog.root.clone(),
                            &mut slots,
                            ro2_slice,
                            target,
                            base_off,
                            &mut sl,
                        )
                        .is_err()
                        {
                            return false;
                        }
                    }
                    true
                })
            })
            .collect();
        handles.into_iter().all(|h| h.join().unwrap())
    });
    if !ok {
        return None;
    }

    let mut final_slots = prog.init_scalars.clone();
    final_slots[counter_slot] = FVal::U32(cur as u32);
    Some(Ok(final_slots))
}
