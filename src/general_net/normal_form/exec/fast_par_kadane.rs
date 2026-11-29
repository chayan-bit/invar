//! Parallel tropical + select chunk executor (Kadane maximum-subarray family).

use std::ops::Range;

use super::{
    Stop,
    fast_lanes::{FExpr, FProg, FStmt, FVal, LaneRange, ReadArr},
    fast_par_monoid::{
        ConcreteOut, ReplayOut, SymBounds, SymV, eval_sym_expr, int_of, replay_chunk_concrete,
    },
    value::Array,
};
use crate::front::BinaryOp;

fn count_max_stmts(prog: &FProg, range: Range<usize>) -> u64 {
    let mut total = 0u64;
    for stmt in &prog.stmts[range] {
        total += 1;
        if let FStmt::If { yes, no, .. } = stmt {
            let y = count_max_stmts(prog, yes.clone());
            let n = count_max_stmts(prog, no.clone());
            total += y.max(n);
        }
    }
    total
}

#[allow(clippy::too_many_arguments)]
pub(super) fn par_kadane(
    prog: &FProg,
    range: LaneRange,
    arrays: &[Array],
    cur_slot: usize,
    best_slot: usize,
    chunks: &[Range<usize>],
    steps: &mut u64,
    step_limit: u64,
) -> Option<Result<Vec<FVal>, Stop>> {
    let budget = step_limit.saturating_sub(*steps);
    let max_lane_stmts = count_max_stmts(prog, prog.root.clone());
    let guards: Vec<_> = arrays.iter().map(|a| a.borrow()).collect();
    let ro: Vec<ReadArr<'_>> = guards.iter().map(|g| ReadArr::from_elems(g)).collect();
    let ro_slice = ro.as_slice();

    struct KadChunk {
        ta: Option<i128>,
        tb: Option<i128>,
        best_a: Option<i128>,
        best_b: Option<i128>,
        safe_lo: i128,
        safe_hi: i128,
        steps: u64,
        concrete_out: Option<ConcreteOut>,
        fallback: bool,
    }

    let make_fallback = |steps: u64| KadChunk {
        ta: Some(0),
        tb: None,
        best_a: None,
        best_b: None,
        safe_lo: 1,
        safe_hi: 0,
        steps,
        concrete_out: None,
        fallback: true,
    };

    let opt_max = |x: Option<i128>, y: Option<i128>| match (x, y) {
        (Some(a), Some(b)) => Some(a.max(b)),
        (a, None) => a,
        (None, b) => b,
    };

    let p1: Vec<KadChunk> = std::thread::scope(|scope| {
        let handles: Vec<_> = chunks
            .iter()
            .enumerate()
            .map(|(t, ch)| {
                let ch = ch.clone();
                scope.spawn(move || {
                    if t == 0 {
                        let (slots, ev, st) = replay_chunk_concrete(
                            prog,
                            range,
                            ch,
                            prog.init_scalars.clone(),
                            ro_slice,
                            budget,
                        );
                        return KadChunk {
                            ta: Some(0),
                            tb: None,
                            best_a: None,
                            best_b: None,
                            safe_lo: i128::from(i32::MIN),
                            safe_hi: i128::from(i32::MAX),
                            steps: st,
                            concrete_out: Some((slots, ev)),
                            fallback: false,
                        };
                    }
                    let mut ta: Option<i128> = Some(0);
                    let mut tb: Option<i128> = None;
                    let mut best_a: Option<i128> = None;
                    let mut best_b: Option<i128> = None;
                    let mut bounds = SymBounds::new_trop();
                    let mut local_steps = 0u64;
                    let mut sym_slots: Vec<SymV> = prog
                        .init_scalars
                        .iter()
                        .copied()
                        .map(SymV::Concrete)
                        .collect();
                    let ind = prog.ind_slot as usize;

                    for k in ch {
                        local_steps = local_steps.saturating_add(max_lane_stmts);
                        sym_slots[ind] = SymV::Concrete(range.at(k));
                        sym_slots[cur_slot] = SymV::Trop { a: Some(0), b: None };
                        sym_slots[best_slot] = SymV::Best;
                        bounds.set_trop_state(ta, tb);
                        let mut saw_best_update = false;
                        for stmt in &prog.stmts[prog.root.clone()] {
                            match stmt {
                                FStmt::Assign { slot, expr } => {
                                    let mut bnd_opt = Some(&mut bounds);
                                    let Some(v) = eval_sym_expr(
                                        prog,
                                        *expr,
                                        &sym_slots,
                                        ro_slice,
                                        false,
                                        &mut bnd_opt,
                                    ) else {
                                        return make_fallback(local_steps);
                                    };
                                    sym_slots[*slot as usize] = v;
                                }
                                FStmt::If { cond, yes, no } if no.is_empty() && yes.len() == 1 => {
                                    let FExpr::Binary {
                                        op, left, right, ..
                                    } = prog.exprs[*cond as usize]
                                    else {
                                        return make_fallback(local_steps);
                                    };
                                    let FStmt::Assign { slot, expr } = prog.stmts[yes.start] else {
                                        return make_fallback(local_steps);
                                    };
                                    if slot as usize == cur_slot
                                        && matches!(op, BinaryOp::Lt | BinaryOp::Le)
                                        && matches!(prog.exprs[left as usize], FExpr::Var(s) if s as usize == cur_slot)
                                    {
                                        let mut no_bnd = None;
                                        let Some(SymV::Concrete(cv)) = eval_sym_expr(
                                            prog,
                                            right,
                                            &sym_slots,
                                            ro_slice,
                                            false,
                                            &mut no_bnd,
                                        ) else {
                                            return make_fallback(local_steps);
                                        };
                                        let Some(SymV::Concrete(av)) = eval_sym_expr(
                                            prog,
                                            expr,
                                            &sym_slots,
                                            ro_slice,
                                            false,
                                            &mut no_bnd,
                                        ) else {
                                            return make_fallback(local_steps);
                                        };
                                        let (Some(ci), Some(ai)) = (int_of(cv), int_of(av)) else {
                                            return make_fallback(local_steps);
                                        };
                                        if ci != ai {
                                            return make_fallback(local_steps);
                                        }
                                        if let SymV::Trop { a: cur_a, b: cur_b } =
                                            sym_slots[cur_slot]
                                        {
                                            sym_slots[cur_slot] = SymV::Trop {
                                                a: cur_a,
                                                b: opt_max(cur_b, Some(ci)),
                                            };
                                        } else {
                                            return make_fallback(local_steps);
                                        }
                                    } else if slot as usize == best_slot
                                        && matches!(prog.exprs[expr as usize], FExpr::Var(s) if s as usize == cur_slot)
                                        && ((matches!(op, BinaryOp::Gt | BinaryOp::Ge)
                                            && matches!(prog.exprs[left as usize], FExpr::Var(s) if s as usize == cur_slot)
                                            && matches!(prog.exprs[right as usize], FExpr::Var(s) if s as usize == best_slot))
                                            || (matches!(op, BinaryOp::Lt | BinaryOp::Le)
                                                && matches!(prog.exprs[left as usize], FExpr::Var(s) if s as usize == best_slot)
                                                && matches!(prog.exprs[right as usize], FExpr::Var(s) if s as usize == cur_slot)))
                                    {
                                        saw_best_update = true;
                                    } else {
                                        return make_fallback(local_steps);
                                    }
                                }
                                _ => return make_fallback(local_steps),
                            }
                        }
                        let SymV::Trop { a: la, b: lb } = sym_slots[cur_slot] else {
                            return make_fallback(local_steps);
                        };
                        let next_ta = match (ta, la) {
                            (Some(x), Some(y)) => match x.checked_add(y) {
                                Some(s) => Some(s),
                                None => {
                                    bounds.mark_unsafe();
                                    return make_fallback(local_steps);
                                }
                            },
                            _ => None,
                        };
                        let next_tb_from_tb = match (tb, la) {
                            (Some(x), Some(y)) => match x.checked_add(y) {
                                Some(s) => Some(s),
                                None => {
                                    bounds.mark_unsafe();
                                    return make_fallback(local_steps);
                                }
                            },
                            _ => None,
                        };
                        ta = next_ta;
                        tb = opt_max(next_tb_from_tb, lb);
                        if saw_best_update {
                            best_a = opt_max(best_a, ta);
                            best_b = opt_max(best_b, tb);
                        }
                    }
                    let (safe_lo, safe_hi) = bounds.safe_interval();
                    KadChunk {
                        ta,
                        tb,
                        best_a,
                        best_b,
                        safe_lo,
                        safe_hi,
                        steps: local_steps,
                        concrete_out: None,
                        fallback: false,
                    }
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    if p1.iter().any(|c| c.fallback) {
        return None;
    }
    let mut chunk_steps: Vec<u64> = p1.iter().map(|c| c.steps).collect();

    let (c0_slots, c0_ev) = p1[0].concrete_out.as_ref()?;
    if let Some((_, stop)) = c0_ev {
        *steps = steps.saturating_add(chunk_steps[0]);
        if *steps > step_limit {
            return Some(Err(Stop::tool("step limit")));
        }
        return Some(Err(stop.clone().into_stop()));
    }

    let mut cur_val = int_of(c0_slots[cur_slot])?;
    let mut best_val = int_of(c0_slots[best_slot])?;
    let mut seeds = vec![(cur_val, best_val)];
    let mut needs_replay = vec![false; chunks.len()];

    for t in 1..chunks.len() {
        seeds.push((cur_val, best_val));
        let c = &p1[t];
        if !(c.safe_lo <= cur_val && cur_val <= c.safe_hi) {
            needs_replay[t] = true;
        }
        let chunk_best = opt_max(c.best_a.and_then(|a| cur_val.checked_add(a)), c.best_b);
        if let Some(cb) = chunk_best {
            best_val = best_val.max(cb);
        }
        cur_val = opt_max(c.ta.and_then(|a| cur_val.checked_add(a)), c.tb).unwrap_or(cur_val);
        if cur_val < i128::from(i32::MIN) || cur_val > i128::from(i32::MAX) {
            needs_replay[t] = true;
            cur_val = cur_val.clamp(i128::from(i32::MIN), i128::from(i32::MAX));
        }
    }

    let skipped_some = needs_replay[1..].iter().any(|&r| !r);
    if needs_replay.iter().any(|&r| r) {
        let replays: Vec<ReplayOut> = std::thread::scope(|scope| {
            let handles: Vec<_> = (1..chunks.len())
                .filter(|&t| needs_replay[t])
                .map(|t| {
                    let ch = chunks[t].clone();
                    let (sc, sb) = seeds[t];
                    scope.spawn(move || {
                        let mut init = prog.init_scalars.clone();
                        init[cur_slot] = FVal::I32(sc as i32);
                        init[best_slot] = FVal::I32(sb as i32);
                        let (sl, ev, st) =
                            replay_chunk_concrete(prog, range, ch, init, ro_slice, budget);
                        (t, sl, ev, st)
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        drop(guards);
        for (t, _, _, st) in &replays {
            chunk_steps[*t] = *st;
        }
        if let Some((ev_t, _, Some((_, stop)), _)) = replays
            .iter()
            .filter(|(_, _, ev, _)| ev.is_some())
            .min_by_key(|(_, _, ev, _)| ev.as_ref().unwrap().0)
        {
            let used: u64 = chunk_steps[..=*ev_t].iter().sum();
            if skipped_some && steps.saturating_add(used) > step_limit {
                return None;
            }
            *steps = steps.saturating_add(used);
            if *steps > step_limit {
                return Some(Err(Stop::tool("step limit")));
            }
            return Some(Err(stop.clone().into_stop()));
        }
        for (t, sl, _, _) in replays {
            if t == chunks.len() - 1 {
                cur_val = int_of(sl[cur_slot])?;
                best_val = int_of(sl[best_slot])?;
            }
        }
    } else {
        drop(guards);
    }

    let total_steps: u64 = chunk_steps.iter().sum();
    if skipped_some && steps.saturating_add(total_steps) > step_limit {
        return None;
    }
    *steps = steps.saturating_add(total_steps);
    if *steps > step_limit {
        return Some(Err(Stop::tool("step limit")));
    }

    let mut final_slots = prog.init_scalars.clone();
    final_slots[cur_slot] = FVal::I32(i32::try_from(cur_val).ok()?);
    final_slots[best_slot] = FVal::I32(i32::try_from(best_val).ok()?);
    Some(Ok(final_slots))
}
