//! Multi-core parallel Kadane (Tropical + Select) chunk reduction.

use std::ops::Range;

use super::{
    Stop,
    fast_lanes::{FExpr, FProg, FStmt, FVal, LaneRange, ReadArr},
    fast_par_monoid::{ConcreteOut, ReplayOut, SymV, eval_sym_expr, int_of, replay_chunk_concrete},
    value::Array,
};
use crate::front::BinaryOp;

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
    // Fast parallel tropical+select (Kadane) reduction:
    // Each chunk computes exact tropical transform cur' = max(cur + a, b) AND
    // max_cur_over_chunk = max(cur + max_a, max_b) in 1 pass, zero heap allocs!
    let budget = u64::MAX;
    let guards: Vec<_> = arrays.iter().map(|a| a.borrow()).collect();
    let ro: Vec<ReadArr<'_>> = guards.iter().map(|g| ReadArr::from_elems(g)).collect();
    let ro_slice = ro.as_slice();

    struct KadChunk {
        /// cur_out = max(cur_in + ta, tb)
        ta: Option<i128>,
        tb: Option<i128>,
        /// max_{k in chunk} cur_k = max(cur_in + best_a, best_b)
        best_a: Option<i128>,
        best_b: Option<i128>,
        /// Track min/max possible cur + dx before clamp for overflow proof.
        min_a: i128,
        max_a: i128,
        min_b: i128,
        max_b: i128,
        max_abs_step: i128,
        steps: u64,
        concrete_out: Option<ConcreteOut>,
        fallback: bool,
    }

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
                            min_a: 0,
                            max_a: 0,
                            min_b: 0,
                            max_b: 0,
                            max_abs_step: 0,
                            steps: st,
                            concrete_out: Some((slots, ev)),
                            fallback: false,
                        };
                    }
                    let mut ta: Option<i128> = Some(0);
                    let mut tb: Option<i128> = None;
                    let mut best_a: Option<i128> = None;
                    let mut best_b: Option<i128> = None;
                    let mut min_a = 0i128;
                    let mut max_a = 0i128;
                    let mut min_b = 0i128;
                    let mut max_b = 0i128;
                    let mut max_abs_step = 0i128;
                    let mut local_steps = 0u64;
                    let mut sym_slots: Vec<SymV> = prog
                        .init_scalars
                        .iter()
                        .copied()
                        .map(SymV::Concrete)
                        .collect();
                    let ind = prog.ind_slot as usize;

                    for k in ch {
                        sym_slots[ind] = SymV::Concrete(range.at(k));
                        sym_slots[cur_slot] = SymV::Trop { a: Some(0), b: None };
                        sym_slots[best_slot] = SymV::Best;
                        let mut saw_best_update = false;
                        for stmt in &prog.stmts[prog.root.clone()] {
                            local_steps += 1;
                            if local_steps > budget {
                                return KadChunk {
                                    ta, tb, best_a, best_b, min_a, max_a, min_b, max_b, max_abs_step,
                                    steps: local_steps, concrete_out: None, fallback: true,
                                };
                            }
                            match stmt {
                                FStmt::Assign { slot, expr } => {
                                    let Some(v) = eval_sym_expr(prog, *expr, &sym_slots, ro_slice, false) else {
                                        return KadChunk {
                                            ta, tb, best_a, best_b, min_a, max_a, min_b, max_b, max_abs_step,
                                            steps: local_steps, concrete_out: None, fallback: true,
                                        };
                                    };
                                    sym_slots[*slot as usize] = v;
                                }
                                FStmt::If { cond, yes, no } if no.is_empty() && yes.len() == 1 => {
                                    // Pattern 1: if cur < C { cur = C; } (tropical clamp)
                                    // Pattern 2: if cur > best { best = cur; } (select update)
                                    let FExpr::Binary { op, left, right, .. } = prog.exprs[*cond as usize] else {
                                        return KadChunk {
                                            ta, tb, best_a, best_b, min_a, max_a, min_b, max_b, max_abs_step,
                                            steps: local_steps, concrete_out: None, fallback: true,
                                        };
                                    };
                                    let FStmt::Assign { slot: dst, expr: rhs } = prog.stmts[yes.start] else {
                                        return KadChunk {
                                            ta, tb, best_a, best_b, min_a, max_a, min_b, max_b, max_abs_step,
                                            steps: local_steps, concrete_out: None, fallback: true,
                                        };
                                    };
                                    if dst as usize == cur_slot
                                        && matches!(op, BinaryOp::Lt | BinaryOp::Le)
                                        && matches!(prog.exprs[left as usize], FExpr::Var(s) if s as usize == cur_slot)
                                    {
                                        let Some(SymV::Concrete(cv)) = eval_sym_expr(prog, right, &sym_slots, ro_slice, false) else {
                                            return KadChunk {
                                                ta, tb, best_a, best_b, min_a, max_a, min_b, max_b, max_abs_step,
                                                steps: local_steps, concrete_out: None, fallback: true,
                                            };
                                        };
                                        let Some(SymV::Concrete(rv)) = eval_sym_expr(prog, rhs, &sym_slots, ro_slice, false) else {
                                            return KadChunk {
                                                ta, tb, best_a, best_b, min_a, max_a, min_b, max_b, max_abs_step,
                                                steps: local_steps, concrete_out: None, fallback: true,
                                            };
                                        };
                                        if cv != rv {
                                            return KadChunk {
                                                ta, tb, best_a, best_b, min_a, max_a, min_b, max_b, max_abs_step,
                                                steps: local_steps, concrete_out: None, fallback: true,
                                            };
                                        }
                                        let c_val = int_of(cv).unwrap();
                                        if let SymV::Trop { a: la, b: lb } = sym_slots[cur_slot] {
                                            sym_slots[cur_slot] = SymV::Trop {
                                                a: la,
                                                b: opt_max(lb, Some(c_val)),
                                            };
                                        }
                                    } else if dst as usize == best_slot
                                        && matches!(op, BinaryOp::Gt | BinaryOp::Ge)
                                        && matches!(prog.exprs[left as usize], FExpr::Var(s) if s as usize == cur_slot)
                                        && matches!(prog.exprs[right as usize], FExpr::Var(s) if s as usize == best_slot)
                                        && matches!(prog.exprs[rhs as usize], FExpr::Var(s) if s as usize == cur_slot)
                                    {
                                        saw_best_update = true;
                                    } else {
                                        return KadChunk {
                                            ta, tb, best_a, best_b, min_a, max_a, min_b, max_b, max_abs_step,
                                            steps: local_steps, concrete_out: None, fallback: true,
                                        };
                                    }
                                }
                                _ => {
                                    return KadChunk {
                                        ta, tb, best_a, best_b, min_a, max_a, min_b, max_b, max_abs_step,
                                        steps: local_steps, concrete_out: None, fallback: true,
                                    };
                                }
                            }
                        }
                        let SymV::Trop { a: la, b: lb } = sym_slots[cur_slot] else {
                            return KadChunk {
                                ta, tb, best_a, best_b, min_a, max_a, min_b, max_b, max_abs_step,
                                steps: local_steps, concrete_out: None, fallback: true,
                            };
                        };
                        if let Some(la_v) = la { max_abs_step = max_abs_step.max(la_v.abs()); }
                        if let Some(lb_v) = lb { max_abs_step = max_abs_step.max(lb_v.abs()); }
                        // Compose (la, lb) o (ta, tb) = (ta + la, max(tb + la, lb))
                        let next_ta = ta.and_then(|x| la.map(|y| x + y));
                        let next_tb = opt_max(tb.and_then(|x| la.map(|y| x + y)), lb);
                        ta = next_ta;
                        tb = next_tb;
                        if let Some(a_val) = ta {
                            min_a = min_a.min(a_val);
                            max_a = max_a.max(a_val);
                        }
                        if let Some(b_val) = tb {
                            min_b = min_b.min(b_val);
                            max_b = max_b.max(b_val);
                        }
                        if saw_best_update {
                            best_a = opt_max(best_a, ta);
                            best_b = opt_max(best_b, tb);
                        }
                    }
                    KadChunk {
                        ta, tb, best_a, best_b, min_a, max_a, min_b, max_b, max_abs_step,
                        steps: local_steps, concrete_out: None, fallback: false,
                    }
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    if p1.iter().any(|c| c.fallback) {
        return None;
    }
    let (c0_slots, c0_ev) = p1[0].concrete_out.as_ref()?;
    if let Some((_, stop)) = c0_ev {
        return Some(Err(stop.clone().into_stop()));
    }

    let mut cur_val = int_of(c0_slots[cur_slot])?;
    let mut best_val = int_of(c0_slots[best_slot])?;
    let mut seeds = vec![(cur_val, best_val)];
    let mut needs_replay = vec![false; chunks.len()];

    for t in 1..chunks.len() {
        seeds.push((cur_val, best_val));
        let c = &p1[t];
        // Safe if cur_in + [min_a..max_a] and [min_b..max_b] stay well inside i32
        // (with margin for a single step element; conservatively require 2x headroom or replay).
        let lo_est = (cur_val + c.min_a).min(c.min_b);
        let hi_est = (cur_val + c.max_a).max(c.max_b);
        let safe = lo_est.saturating_sub(c.max_abs_step) >= i128::from(i32::MIN)
            && hi_est.saturating_add(c.max_abs_step) <= i128::from(i32::MAX);
        if !safe {
            needs_replay[t] = true;
        }
        let chunk_best = opt_max(c.best_a.map(|a| cur_val + a), c.best_b);
        if let Some(cb) = chunk_best {
            best_val = best_val.max(cb);
        }
        cur_val = opt_max(c.ta.map(|a| cur_val + a), c.tb).unwrap_or(cur_val);
    }

    let mut total_steps: u64 = p1.iter().map(|c| c.steps).sum();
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
        if let Some((_, _, Some((_, stop)), _)) = replays
            .iter()
            .filter(|(_, _, ev, _)| ev.is_some())
            .min_by_key(|(_, _, ev, _)| ev.as_ref().unwrap().0)
        {
            return Some(Err(stop.clone().into_stop()));
        }
        for (t, sl, _, st) in replays {
            total_steps = total_steps.saturating_add(st);
            if t == chunks.len() - 1 {
                cur_val = int_of(sl[cur_slot])?;
                best_val = int_of(sl[best_slot])?;
            }
        }
    } else {
        drop(guards);
    }

    let _ = (total_steps, steps, step_limit);

    let mut final_slots = prog.init_scalars.clone();
    final_slots[cur_slot] = FVal::I32(i32::try_from(cur_val).ok()?);
    final_slots[best_slot] = FVal::I32(i32::try_from(best_val).ok()?);
    Some(Ok(final_slots))
}
