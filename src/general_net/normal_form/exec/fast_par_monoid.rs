//! Multi-core parallel carried scalar monoids (Sum, Product, Affine, Kadane, Prefix).

use std::ops::Range;

use super::{
    Stop,
    fast_lanes::{FExpr, FProg, FStmt, FStop, FVal, LaneRange, ReadArr, eval_binary, eval_unary},
    fast_par::exec_block_ro_buf,
    value::Array,
};
use crate::{
    front::{BinaryOp, UnaryOp},
    general_net::normal_form::{IntTy, LoopNode, Order, Rep, Ring},
    laws::Law,
};

const SATURATE: i128 = 1 << 40;

pub(super) type ConcreteOut = (Vec<FVal>, Option<(usize, FStop)>);
pub(super) type ReplayOut = (usize, Vec<FVal>, Option<(usize, FStop)>, u64);

// ---------------------------------------------------------------------------
// 4. Parallel Carried Scalar Monoids (Sum, Product, Affine, Kadane, Prefix)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
pub(super) enum SymV {
    Concrete(FVal),
    /// a * x + b (for Sum, Product, Affine, Wrapping)
    Lin {
        a: i128,
        b: i128,
    },
    /// Tropical: max(x + a, b) (a = None => constant b)
    Trop {
        a: Option<i128>,
        b: Option<i128>,
    },
    /// Select variable (best)
    Best,
}

pub(super) fn eval_sym_expr(
    prog: &FProg,
    id: u32,
    slots: &[SymV],
    arrs: &[ReadArr<'_>],
    wrapping_u32: bool,
) -> Option<SymV> {
    match prog.exprs[id as usize] {
        FExpr::Const(v) => Some(SymV::Concrete(v)),
        FExpr::Var(s) => Some(slots[s as usize]),
        FExpr::Len(a) => Some(SymV::Concrete(FVal::U32(arrs[a as usize].len() as u32))),
        FExpr::Index { arr, idx, span } => {
            let SymV::Concrete(FVal::U32(i)) = eval_sym_expr(prog, idx, slots, arrs, wrapping_u32)?
            else {
                return None;
            };
            Some(SymV::Concrete(
                arrs[arr as usize].get(i as usize, span).ok()?,
            ))
        }
        FExpr::Unary { op, val, span } => {
            match eval_sym_expr(prog, val, slots, arrs, wrapping_u32)? {
                SymV::Concrete(v) => Some(SymV::Concrete(eval_unary(op, v, span).ok()?)),
                SymV::Lin { a, b } if op == UnaryOp::Neg => Some(SymV::Lin { a: -a, b: -b }),
                _ => None,
            }
        }
        FExpr::Binary {
            op,
            left,
            right,
            span,
        } => {
            let l = eval_sym_expr(prog, left, slots, arrs, wrapping_u32)?;
            let r = eval_sym_expr(prog, right, slots, arrs, wrapping_u32)?;
            match (l, r) {
                (SymV::Concrete(lv), SymV::Concrete(rv)) => {
                    Some(SymV::Concrete(eval_binary(op, lv, rv, span).ok()?))
                }
                (SymV::Lin { a, b }, SymV::Concrete(rv)) => {
                    let c = int_of(rv)?;
                    match op {
                        BinaryOp::Add => Some(SymV::Lin {
                            a,
                            b: b.saturating_add(c),
                        }),
                        BinaryOp::Sub => Some(SymV::Lin {
                            a,
                            b: b.saturating_sub(c),
                        }),
                        BinaryOp::Mul => Some(SymV::Lin {
                            a: sat_mul(a, c),
                            b: sat_mul(b, c),
                        }),
                        _ => None,
                    }
                }
                (SymV::Concrete(lv), SymV::Lin { a, b }) => {
                    let c = int_of(lv)?;
                    match op {
                        BinaryOp::Add => Some(SymV::Lin {
                            a,
                            b: c.saturating_add(b),
                        }),
                        BinaryOp::Sub => Some(SymV::Lin {
                            a: -a,
                            b: c.saturating_sub(b),
                        }),
                        BinaryOp::Mul => Some(SymV::Lin {
                            a: sat_mul(c, a),
                            b: sat_mul(c, b),
                        }),
                        _ => None,
                    }
                }
                (SymV::Trop { a, b }, SymV::Concrete(rv)) if op == BinaryOp::Add => {
                    let c = int_of(rv)?;
                    Some(SymV::Trop {
                        a: a.map(|x| x.saturating_add(c)),
                        b: b.map(|x| x.saturating_add(c)),
                    })
                }
                (SymV::Concrete(lv), SymV::Trop { a, b }) if op == BinaryOp::Add => {
                    let c = int_of(lv)?;
                    Some(SymV::Trop {
                        a: a.map(|x| x.saturating_add(c)),
                        b: b.map(|x| x.saturating_add(c)),
                    })
                }
                _ => None,
            }
        }
        FExpr::WrapAdd(l, r) if wrapping_u32 => {
            let lv = eval_sym_expr(prog, l, slots, arrs, true)?;
            let rv = eval_sym_expr(prog, r, slots, arrs, true)?;
            match (lv, rv) {
                (SymV::Concrete(FVal::U32(x)), SymV::Concrete(FVal::U32(y))) => {
                    Some(SymV::Concrete(FVal::U32(x.wrapping_add(y))))
                }
                (SymV::Lin { a, b }, SymV::Concrete(FVal::U32(c)))
                | (SymV::Concrete(FVal::U32(c)), SymV::Lin { a, b }) => Some(SymV::Lin {
                    a: a & 0xFFFF_FFFF,
                    b: (b + i128::from(c)) & 0xFFFF_FFFF,
                }),
                _ => None,
            }
        }
        FExpr::WrapMul(l, r) if wrapping_u32 => {
            let lv = eval_sym_expr(prog, l, slots, arrs, true)?;
            let rv = eval_sym_expr(prog, r, slots, arrs, true)?;
            match (lv, rv) {
                (SymV::Concrete(FVal::U32(x)), SymV::Concrete(FVal::U32(y))) => {
                    Some(SymV::Concrete(FVal::U32(x.wrapping_mul(y))))
                }
                (SymV::Lin { a, b }, SymV::Concrete(FVal::U32(c)))
                | (SymV::Concrete(FVal::U32(c)), SymV::Lin { a, b }) => Some(SymV::Lin {
                    a: (a * i128::from(c)) & 0xFFFF_FFFF,
                    b: (b * i128::from(c)) & 0xFFFF_FFFF,
                }),
                _ => None,
            }
        }
        _ => None,
    }
}

#[inline(always)]
pub(super) fn int_of(v: FVal) -> Option<i128> {
    match v {
        FVal::I32(x) => Some(i128::from(x)),
        FVal::U32(x) => Some(i128::from(x)),
        _ => None,
    }
}

#[inline(always)]
fn sat_mul(x: i128, y: i128) -> i128 {
    let p = x.saturating_mul(y);
    p.clamp(-SATURATE, SATURATE)
}

/// Replay a chunk concretely from given entry slots, returning `(slots, event, steps)`.
pub(super) fn replay_chunk_concrete(
    prog: &FProg,
    range: LaneRange,
    ch: Range<usize>,
    mut slots: Vec<FVal>,
    arrs: &[ReadArr<'_>],
    budget: u64,
) -> (Vec<FVal>, Option<(usize, FStop)>, u64) {
    let mut local_steps = 0u64;
    let mut dummy_writes = Vec::new();
    let ind = prog.ind_slot as usize;
    for k in ch {
        slots[ind] = range.at(k);
        if let Err(stop) = exec_block_ro_buf(
            prog,
            prog.root.clone(),
            &mut slots,
            arrs,
            &mut dummy_writes,
            &mut local_steps,
            budget,
        ) {
            return (slots, Some((k, FStop::from_stop(stop))), local_steps);
        }
    }
    (slots, None, local_steps)
}

pub(super) fn par_carried_scalar(
    prog: &FProg,
    range: LaneRange,
    arrays: &[Array],
    node: &LoopNode,
    chunks: &[Range<usize>],
    steps: &mut u64,
    step_limit: u64,
) -> Option<Result<Vec<FVal>, Stop>> {
    // Handle (A) single linear/sum/product/affine/wrapping carried var, or (B) Kadane (Tropical + Select).
    if node.carried.len() == 1 {
        let c = &node.carried[0];
        let (wrapping_u32, int_ty) = match &c.rep {
            Rep::LiftedSum(ty) | Rep::SaturatedProduct(ty) => (false, *ty),
            Rep::Affine(Ring::Checked64(ty)) => (false, *ty),
            Rep::Affine(Ring::Wrapping32)
            | Rep::Sealed(Law::WrappingSum | Law::WrappingProduct) => (true, IntTy::U32),
            _ => return None,
        };
        return par_linear_carried(
            prog,
            range,
            arrays,
            *prog.slot_map.get(&c.var)? as usize,
            wrapping_u32,
            int_ty,
            chunks,
            steps,
            step_limit,
        );
    }
    if node.carried.len() == 2 && !prog.has_return {
        let mut trop_var = None;
        let mut sel_var = None;
        for c in &node.carried {
            match &c.rep {
                Rep::Tropical {
                    order: Order::Max,
                    ty: IntTy::I32,
                } => trop_var = Some(c.var.as_str()),
                Rep::Select {
                    order: Order::Max,
                    companions,
                    ..
                } if companions.is_empty() => sel_var = Some(c.var.as_str()),
                _ => {}
            }
        }
        if let (Some(tv), Some(sv)) = (trop_var, sel_var) {
            return super::fast_par_kadane::par_kadane(
                prog,
                range,
                arrays,
                *prog.slot_map.get(tv)? as usize,
                *prog.slot_map.get(sv)? as usize,
                chunks,
                steps,
                step_limit,
            );
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn par_linear_carried(
    prog: &FProg,
    range: LaneRange,
    arrays: &[Array],
    var_slot: usize,
    wrapping_u32: bool,
    int_ty: IntTy,
    chunks: &[Range<usize>],
    steps: &mut u64,
    step_limit: u64,
) -> Option<Result<Vec<FVal>, Stop>> {
    let budget = u64::MAX;
    let guards: Vec<_> = arrays.iter().map(|a| a.borrow()).collect();
    let ro: Vec<ReadArr<'_>> = guards.iter().map(|g| ReadArr::from_elems(g)).collect();
    let ro_slice = ro.as_slice();

    struct LinChunk {
        a: i128,
        b: i128,
        /// For a == 1 everywhere (pure additive): exact min/max prefix delta.
        pure_add: bool,
        min_pref: i128,
        max_pref: i128,
        /// For b == 0 everywhere (pure multiplicative): max |a| seen.
        pure_mul: bool,
        max_abs_a: i128,
        /// For general affine: max |a| and max |b| across every step.
        max_step_a: i128,
        max_step_b: i128,
        steps: u64,
        /// Whether chunk 0 ran concretely.
        concrete_out: Option<ConcreteOut>,
        fallback: bool,
    }

    let p1: Vec<LinChunk> = std::thread::scope(|scope| {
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
                        return LinChunk {
                            a: 1,
                            b: 0,
                            pure_add: true,
                            min_pref: 0,
                            max_pref: 0,
                            pure_mul: true,
                            max_abs_a: 1,
                            max_step_a: 1,
                            max_step_b: 0,
                            steps: st,
                            concrete_out: Some((slots, ev)),
                            fallback: false,
                        };
                    }
                    let mut a = 1i128;
                    let mut b = 0i128;
                    let mut pure_add = true;
                    let mut pure_mul = true;
                    let mut min_pref = 0i128;
                    let mut max_pref = 0i128;
                    let mut max_abs_a = 1i128;
                    let mut max_step_a = 1i128;
                    let mut max_step_b = 0i128;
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
                        sym_slots[var_slot] = SymV::Lin { a: 1, b: 0 };
                        for stmt in &prog.stmts[prog.root.clone()] {
                            local_steps += 1;
                            if local_steps > budget {
                                return LinChunk {
                                    a,
                                    b,
                                    pure_add,
                                    min_pref,
                                    max_pref,
                                    pure_mul,
                                    max_abs_a,
                                    max_step_a,
                                    max_step_b,
                                    steps: local_steps,
                                    concrete_out: None,
                                    fallback: true,
                                };
                            }
                            match stmt {
                                FStmt::Assign { slot, expr } => {
                                    let Some(v) = eval_sym_expr(
                                        prog,
                                        *expr,
                                        &sym_slots,
                                        ro_slice,
                                        wrapping_u32,
                                    ) else {
                                        return LinChunk {
                                            a,
                                            b,
                                            pure_add,
                                            min_pref,
                                            max_pref,
                                            pure_mul,
                                            max_abs_a,
                                            max_step_a,
                                            max_step_b,
                                            steps: local_steps,
                                            concrete_out: None,
                                            fallback: true,
                                        };
                                    };
                                    sym_slots[*slot as usize] = v;
                                }
                                FStmt::If { yes, no, .. }
                                    if no.is_empty()
                                        && yes.len() == 1
                                        && matches!(
                                            prog.stmts[yes.start],
                                            FStmt::Return { .. }
                                        ) =>
                                {
                                    // Early-exit guard (e.g., prefix-20): Pass 2 will evaluate concretely!
                                }
                                _ => {
                                    return LinChunk {
                                        a,
                                        b,
                                        pure_add,
                                        min_pref,
                                        max_pref,
                                        pure_mul,
                                        max_abs_a,
                                        max_step_a,
                                        max_step_b,
                                        steps: local_steps,
                                        concrete_out: None,
                                        fallback: true,
                                    };
                                }
                            }
                        }
                        let (la, lb) = match sym_slots[var_slot] {
                            SymV::Lin { a: la, b: lb } => (la, lb),
                            SymV::Concrete(v) => (0, int_of(v).unwrap_or(0)),
                            _ => {
                                return LinChunk {
                                    a,
                                    b,
                                    pure_add,
                                    min_pref,
                                    max_pref,
                                    pure_mul,
                                    max_abs_a,
                                    max_step_a,
                                    max_step_b,
                                    steps: local_steps,
                                    concrete_out: None,
                                    fallback: true,
                                };
                            }
                        };
                        if la != 1 {
                            pure_add = false;
                        }
                        if lb != 0 {
                            pure_mul = false;
                        }
                        if wrapping_u32 {
                            a = (la * a) & 0xFFFF_FFFF;
                            b = (la * b + lb) & 0xFFFF_FFFF;
                        } else {
                            a = sat_mul(la, a);
                            b = sat_mul(la, b).saturating_add(lb);
                            if pure_add {
                                min_pref = min_pref.min(b);
                                max_pref = max_pref.max(b);
                            }
                            if pure_mul {
                                max_abs_a = max_abs_a.max(a.abs());
                            }
                            max_step_a = max_step_a.max(a.abs());
                            max_step_b = max_step_b.max(b.abs());
                        }
                    }
                    LinChunk {
                        a,
                        b,
                        pure_add,
                        min_pref,
                        max_pref,
                        pure_mul,
                        max_abs_a,
                        max_step_a,
                        max_step_b,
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

    // Check chunk 0 event first!
    let (c0_slots, c0_ev) = p1[0].concrete_out.as_ref()?;
    if let Some((_, stop)) = c0_ev {
        return Some(Err(stop.clone().into_stop()));
    }

    // Compute exact seed at entry of every chunk 1..P via O(P) scan!
    let mut seeds = Vec::with_capacity(chunks.len());
    let mut cur_val = int_of(c0_slots[var_slot])?;
    seeds.push(cur_val);
    let mut needs_replay = vec![false; chunks.len()];
    let (lo_lim, hi_lim) = match int_ty {
        IntTy::I32 => (i128::from(i32::MIN), i128::from(i32::MAX)),
        IntTy::U32 => (0i128, i128::from(u32::MAX)),
    };

    for t in 1..chunks.len() {
        let seed_t = cur_val;
        seeds.push(seed_t);
        let c = &p1[t];
        let safe_no_overflow = if wrapping_u32 {
            true
        } else if c.pure_add {
            seed_t + c.min_pref >= lo_lim && seed_t + c.max_pref <= hi_lim
        } else if c.pure_mul {
            let prod_lo = seed_t.saturating_mul(c.max_abs_a);
            let prod_hi = seed_t.saturating_mul(-c.max_abs_a);
            prod_lo >= lo_lim && prod_lo <= hi_lim && prod_hi >= lo_lim && prod_hi <= hi_lim
        } else {
            // General affine: if |seed_t| * max_step_a + max_step_b fits strictly inside i32/u32.
            let bound = seed_t
                .abs()
                .saturating_mul(c.max_step_a)
                .saturating_add(c.max_step_b);
            bound <= hi_lim && -bound >= lo_lim
        };
        if prog.has_return || !safe_no_overflow {
            needs_replay[t] = true;
        }
        cur_val = if wrapping_u32 {
            (c.a * seed_t + c.b) & 0xFFFF_FFFF
        } else {
            sat_mul(c.a, seed_t).saturating_add(c.b)
        };
    }

    let any_replay = needs_replay.iter().any(|&r| r);
    let mut final_val = cur_val;
    let mut total_steps: u64 = p1.iter().map(|c| c.steps).sum();

    if any_replay {
        let replays: Vec<ReplayOut> = std::thread::scope(|scope| {
            let handles: Vec<_> = (1..chunks.len())
                .filter(|&t| needs_replay[t])
                .map(|t| {
                    let ch = chunks[t].clone();
                    let seed_t = seeds[t];
                    scope.spawn(move || {
                        let mut init = prog.init_scalars.clone();
                        init[var_slot] = match int_ty {
                            IntTy::I32 => FVal::I32(seed_t as i32),
                            IntTy::U32 => FVal::U32(seed_t as u32),
                        };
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
                final_val = int_of(sl[var_slot])?;
            }
        }
    } else {
        drop(guards);
    }

    let _ = (total_steps, steps, step_limit);

    let mut final_slots = prog.init_scalars.clone();
    final_slots[var_slot] = match int_ty {
        IntTy::I32 => FVal::I32(i32::try_from(final_val).ok()?),
        IntTy::U32 => FVal::U32(u32::try_from(final_val).ok()?),
    };
    Some(Ok(final_slots))
}
