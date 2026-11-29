//! Parallel symbolic monoid chunk executor for carried scalar recurrences:
//! LiftedSum, SaturatedProduct, Affine (checked & wrapping), Sealed wrapping sum/product.
//! Stack-allocated `Copy` symbolic values (`SymV`): zero heap allocations per lane.

use std::ops::Range;

use super::{
    Stop,
    fast_lanes::{FExpr, FProg, FStmt, FStop, FVal, LaneRange, ReadArr, eval_binary, eval_unary},
    fast_par::exec_block_ro_buf,
    value::Array,
};
use crate::{
    front::{BinaryOp, UnaryOp},
    general_net::normal_form::{IntTy, Law, LoopNode, Order, Rep, Ring},
};

pub(super) type ConcreteOut = (Vec<FVal>, Option<(usize, FStop)>);
pub(super) type ReplayOut = (usize, Vec<FVal>, Option<(usize, FStop)>, u64);

#[inline(always)]
fn div_ceil_pos(n: i128, d: i128) -> i128 {
    let q = n.div_euclid(d);
    if n.rem_euclid(d) != 0 { q + 1 } else { q }
}

const SATURATE: i128 = 1i128 << 62;

/// Exact entry-value safe interval `[safe_lo, safe_hi]` proving every checked
/// intermediate arithmetic operation in a chunk stays inside its target integer
/// range. Any violation or `i128` overflow collapses the interval (`safe_lo > safe_hi`)
/// so the chunk is replayed concretely in Pass 2.
#[derive(Clone, Copy)]
pub(super) enum SymBounds {
    Lin {
        chunk_a: i128,
        chunk_b: i128,
        ty_lo: i128,
        ty_hi: i128,
        safe_lo: i128,
        safe_hi: i128,
    },
    Trop {
        chunk_ta: Option<i128>,
        chunk_tb: Option<i128>,
        safe_lo: i128,
        safe_hi: i128,
    },
}

impl SymBounds {
    pub(super) fn new_lin(ty_lo: i128, ty_hi: i128) -> Self {
        Self::Lin {
            chunk_a: 1,
            chunk_b: 0,
            ty_lo,
            ty_hi,
            safe_lo: ty_lo,
            safe_hi: ty_hi,
        }
    }

    pub(super) fn new_trop() -> Self {
        Self::Trop {
            chunk_ta: Some(0),
            chunk_tb: None,
            safe_lo: i128::from(i32::MIN),
            safe_hi: i128::from(i32::MAX),
        }
    }

    #[inline(always)]
    pub(super) fn mark_unsafe(&mut self) {
        match self {
            Self::Lin {
                safe_lo, safe_hi, ..
            }
            | Self::Trop {
                safe_lo, safe_hi, ..
            } => {
                *safe_lo = 1;
                *safe_hi = 0;
            }
        }
    }

    #[inline(always)]
    pub(super) fn set_lin_state(&mut self, a: i128, b: i128) {
        if let Self::Lin {
            chunk_a, chunk_b, ..
        } = self
        {
            *chunk_a = a;
            *chunk_b = b;
        }
    }

    #[inline(always)]
    pub(super) fn set_trop_state(&mut self, ta: Option<i128>, tb: Option<i128>) {
        if let Self::Trop {
            chunk_ta, chunk_tb, ..
        } = self
        {
            *chunk_ta = ta;
            *chunk_tb = tb;
        }
    }

    #[inline(always)]
    pub(super) fn safe_interval(self) -> (i128, i128) {
        match self {
            Self::Lin {
                safe_lo, safe_hi, ..
            }
            | Self::Trop {
                safe_lo, safe_hi, ..
            } => (safe_lo, safe_hi),
        }
    }

    /// Constrain entry `x0` so that the checked intermediate value `ea * x_lane + eb`
    /// (where `x_lane = chunk_a * x0 + chunk_b`) fits in `[ty_lo, ty_hi]`.
    #[inline(always)]
    fn constrain_lin(&mut self, ea: i128, eb: i128) {
        let Self::Lin {
            chunk_a,
            chunk_b,
            ty_lo,
            ty_hi,
            safe_lo,
            safe_hi,
        } = self
        else {
            return;
        };
        if *safe_lo > *safe_hi {
            return;
        }
        let Some(tot_a) = ea.checked_mul(*chunk_a) else {
            self.mark_unsafe();
            return;
        };
        let Some(ab) = ea.checked_mul(*chunk_b) else {
            self.mark_unsafe();
            return;
        };
        let Some(tot_b) = ab.checked_add(eb) else {
            self.mark_unsafe();
            return;
        };
        if tot_a == 0 {
            if tot_b < *ty_lo || tot_b > *ty_hi {
                self.mark_unsafe();
            }
            return;
        }
        let (req_lo, req_hi) = if tot_a > 0 {
            let (Some(lo_num), Some(hi_num)) = (ty_lo.checked_sub(tot_b), ty_hi.checked_sub(tot_b))
            else {
                self.mark_unsafe();
                return;
            };
            (div_ceil_pos(lo_num, tot_a), hi_num.div_euclid(tot_a))
        } else {
            let Some(pos_a) = tot_a.checked_neg() else {
                self.mark_unsafe();
                return;
            };
            let (Some(lo_num), Some(hi_num)) =
                (tot_b.checked_sub(*ty_hi), tot_b.checked_sub(*ty_lo))
            else {
                self.mark_unsafe();
                return;
            };
            (div_ceil_pos(lo_num, pos_a), hi_num.div_euclid(pos_a))
        };
        *safe_lo = (*safe_lo).max(req_lo);
        *safe_hi = (*safe_hi).min(req_hi);
    }

    /// Constrain entry `cur0` so that the checked tropical intermediate
    /// `max(x_lane + ra, rb)` (where `x_lane = max(cur0 + chunk_ta, chunk_tb)`)
    /// fits in `[i32::MIN, i32::MAX]`.
    #[inline(always)]
    fn constrain_trop(&mut self, ra: Option<i128>, rb: Option<i128>) {
        let Self::Trop {
            chunk_ta,
            chunk_tb,
            safe_lo,
            safe_hi,
        } = self
        else {
            return;
        };
        if *safe_lo > *safe_hi {
            return;
        }
        let lo = i128::from(i32::MIN);
        let hi = i128::from(i32::MAX);
        if let Some(ra_v) = ra {
            if let Some(cta) = *chunk_ta {
                let Some(delta) = cta.checked_add(ra_v) else {
                    self.mark_unsafe();
                    return;
                };
                let (Some(req_lo), Some(req_hi)) = (lo.checked_sub(delta), hi.checked_sub(delta))
                else {
                    self.mark_unsafe();
                    return;
                };
                *safe_lo = (*safe_lo).max(req_lo);
                *safe_hi = (*safe_hi).min(req_hi);
            }
            if let Some(ctb) = *chunk_tb {
                match ctb.checked_add(ra_v) {
                    Some(v) if v >= lo && v <= hi => {}
                    _ => {
                        self.mark_unsafe();
                        return;
                    }
                }
            }
        }
        if let Some(rb_v) = rb
            && (rb_v < lo || rb_v > hi)
        {
            self.mark_unsafe();
        }
    }
}

/// Stack-allocated `Copy` symbolic value for parallel chunk reduction.
#[derive(Clone, Copy)]
pub(super) enum SymV {
    Concrete(FVal),
    /// Affine in carried var `x`: `a * x + b` (in `i128`, or mod 2^32 for wrapping u32).
    Lin {
        a: i128,
        b: i128,
    },
    /// Tropical max-plus in `cur`: `max(cur + a, b)`. `None` means `-inf`.
    Trop {
        a: Option<i128>,
        b: Option<i128>,
    },
    /// Placeholder for the select `best` variable in Kadane.
    Best,
}

pub(super) fn eval_sym_expr(
    prog: &FProg,
    id: u32,
    slots: &[SymV],
    arrs: &[ReadArr<'_>],
    wrapping_u32: bool,
    bounds: &mut Option<&mut SymBounds>,
) -> Option<SymV> {
    match prog.exprs[id as usize] {
        FExpr::Const(v) => Some(SymV::Concrete(v)),
        FExpr::Var(s) => Some(slots[s as usize]),
        FExpr::Len(a) => Some(SymV::Concrete(FVal::U32(arrs[a as usize].len() as u32))),
        FExpr::Index { arr, idx, span } => {
            let SymV::Concrete(FVal::U32(i)) =
                eval_sym_expr(prog, idx, slots, arrs, wrapping_u32, bounds)?
            else {
                return None;
            };
            Some(SymV::Concrete(
                arrs[arr as usize].get(i as usize, span).ok()?,
            ))
        }
        FExpr::Unary { op, val, span } => {
            match eval_sym_expr(prog, val, slots, arrs, wrapping_u32, bounds)? {
                SymV::Concrete(v) => Some(SymV::Concrete(eval_unary(op, v, span).ok()?)),
                SymV::Lin { a, b } if op == UnaryOp::Neg => {
                    let (ra, rb) = match (a.checked_neg(), b.checked_neg()) {
                        (Some(ra), Some(rb)) => (ra, rb),
                        _ => {
                            if let Some(bnd) = bounds.as_deref_mut() {
                                bnd.mark_unsafe();
                            }
                            return None;
                        }
                    };
                    if let Some(bnd) = bounds.as_deref_mut() {
                        bnd.constrain_lin(ra, rb);
                    }
                    Some(SymV::Lin { a: ra, b: rb })
                }
                _ => None,
            }
        }
        FExpr::Binary {
            op,
            left,
            right,
            span,
        } => {
            let l = eval_sym_expr(prog, left, slots, arrs, wrapping_u32, bounds)?;
            let r = eval_sym_expr(prog, right, slots, arrs, wrapping_u32, bounds)?;
            match (l, r) {
                (SymV::Concrete(lv), SymV::Concrete(rv)) => {
                    Some(SymV::Concrete(eval_binary(op, lv, rv, span).ok()?))
                }
                (SymV::Lin { a, b }, SymV::Concrete(rv)) => {
                    let c = int_of(rv)?;
                    let (ra, rb) = match op {
                        BinaryOp::Add => (a, b.checked_add(c)?),
                        BinaryOp::Sub => (a, b.checked_sub(c)?),
                        BinaryOp::Mul => (a.checked_mul(c)?, b.checked_mul(c)?),
                        _ => return None,
                    };
                    if let Some(bnd) = bounds.as_deref_mut() {
                        bnd.constrain_lin(ra, rb);
                    }
                    Some(SymV::Lin { a: ra, b: rb })
                }
                (SymV::Concrete(lv), SymV::Lin { a, b }) => {
                    let c = int_of(lv)?;
                    let (ra, rb) = match op {
                        BinaryOp::Add => (a, c.checked_add(b)?),
                        BinaryOp::Sub => (a.checked_neg()?, c.checked_sub(b)?),
                        BinaryOp::Mul => (c.checked_mul(a)?, c.checked_mul(b)?),
                        _ => return None,
                    };
                    if let Some(bnd) = bounds.as_deref_mut() {
                        bnd.constrain_lin(ra, rb);
                    }
                    Some(SymV::Lin { a: ra, b: rb })
                }
                (SymV::Trop { a, b }, SymV::Concrete(rv))
                    if matches!(op, BinaryOp::Add | BinaryOp::Sub) =>
                {
                    let c = int_of(rv)?;
                    let delta = if op == BinaryOp::Add {
                        c
                    } else {
                        c.checked_neg()?
                    };
                    let ra = match a {
                        Some(x) => Some(x.checked_add(delta)?),
                        None => None,
                    };
                    let rb = match b {
                        Some(x) => Some(x.checked_add(delta)?),
                        None => None,
                    };
                    if let Some(bnd) = bounds.as_deref_mut() {
                        bnd.constrain_trop(ra, rb);
                    }
                    Some(SymV::Trop { a: ra, b: rb })
                }
                (SymV::Concrete(lv), SymV::Trop { a, b }) if op == BinaryOp::Add => {
                    let c = int_of(lv)?;
                    let ra = match a {
                        Some(x) => Some(x.checked_add(c)?),
                        None => None,
                    };
                    let rb = match b {
                        Some(x) => Some(x.checked_add(c)?),
                        None => None,
                    };
                    if let Some(bnd) = bounds.as_deref_mut() {
                        bnd.constrain_trop(ra, rb);
                    }
                    Some(SymV::Trop { a: ra, b: rb })
                }
                _ => None,
            }
        }
        FExpr::WrapAdd(l, r) if wrapping_u32 => {
            let lv = eval_sym_expr(prog, l, slots, arrs, true, bounds)?;
            let rv = eval_sym_expr(prog, r, slots, arrs, true, bounds)?;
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
            let lv = eval_sym_expr(prog, l, slots, arrs, true, bounds)?;
            let rv = eval_sym_expr(prog, r, slots, arrs, true, bounds)?;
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
    let budget = step_limit.saturating_sub(*steps);
    let (ty_lo, ty_hi) = match int_ty {
        IntTy::I32 => (i128::from(i32::MIN), i128::from(i32::MAX)),
        IntTy::U32 => (0i128, i128::from(u32::MAX)),
    };
    let guards: Vec<_> = arrays.iter().map(|a| a.borrow()).collect();
    let ro: Vec<ReadArr<'_>> = guards.iter().map(|g| ReadArr::from_elems(g)).collect();
    let ro_slice = ro.as_slice();

    struct LinChunk {
        a: i128,
        b: i128,
        safe_lo: i128,
        safe_hi: i128,
        overflowed: bool,
        has_guard: bool,
        steps: u64,
        concrete_out: Option<ConcreteOut>,
        fallback: bool,
    }

    let make_fallback = |steps: u64| LinChunk {
        a: 1,
        b: 0,
        safe_lo: 1,
        safe_hi: 0,
        overflowed: false,
        has_guard: false,
        steps,
        concrete_out: None,
        fallback: true,
    };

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
                            safe_lo: ty_lo,
                            safe_hi: ty_hi,
                            overflowed: false,
                            has_guard: false,
                            steps: st,
                            concrete_out: Some((slots, ev)),
                            fallback: false,
                        };
                    }
                    let mut a = 1i128;
                    let mut b = 0i128;
                    let mut overflowed = false;
                    let mut has_guard = false;
                    let mut bounds = SymBounds::new_lin(ty_lo, ty_hi);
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
                        bounds.set_lin_state(a, b);
                        for stmt in &prog.stmts[prog.root.clone()] {
                            local_steps += 1;
                            if local_steps > budget {
                                return make_fallback(local_steps);
                            }
                            match stmt {
                                FStmt::Assign { slot, expr } => {
                                    let mut bnd_opt = Some(&mut bounds);
                                    let Some(v) = eval_sym_expr(
                                        prog,
                                        *expr,
                                        &sym_slots,
                                        ro_slice,
                                        wrapping_u32,
                                        &mut bnd_opt,
                                    ) else {
                                        return make_fallback(local_steps);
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
                                    has_guard = true;
                                }
                                _ => return make_fallback(local_steps),
                            }
                        }
                        let (la, lb) = match sym_slots[var_slot] {
                            SymV::Lin { a: la, b: lb } => (la, lb),
                            SymV::Concrete(v) => (0, int_of(v).unwrap_or(0)),
                            _ => return make_fallback(local_steps),
                        };
                        if wrapping_u32 {
                            a = (la * a) & 0xFFFF_FFFF;
                            b = (la * b + lb) & 0xFFFF_FFFF;
                        } else if let (Some(na), Some(nb)) = (
                            la.checked_mul(a),
                            la.checked_mul(b).and_then(|v| v.checked_add(lb)),
                        ) {
                            a = na;
                            b = nb;
                        } else {
                            overflowed = true;
                            bounds.mark_unsafe();
                            a = sat_mul(la, a);
                            b = sat_mul(la, b).saturating_add(lb);
                        }
                    }
                    let (safe_lo, safe_hi) = bounds.safe_interval();
                    LinChunk {
                        a,
                        b,
                        safe_lo,
                        safe_hi,
                        overflowed,
                        has_guard,
                        steps: local_steps,
                        concrete_out: None,
                        fallback: false,
                    }
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    if p1.iter().any(|c| c.fallback || c.overflowed) {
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

    let mut seeds = Vec::with_capacity(chunks.len());
    let mut cur_val = int_of(c0_slots[var_slot])?;
    seeds.push(cur_val);
    let mut needs_replay = vec![false; chunks.len()];

    for t in 1..chunks.len() {
        seeds.push(cur_val);
        let c = &p1[t];
        let safe = !prog.has_return && !c.has_guard && c.safe_lo <= cur_val && cur_val <= c.safe_hi;
        if !safe {
            needs_replay[t] = true;
        }
        if wrapping_u32 {
            cur_val = (c.a * cur_val + c.b) & 0xFFFF_FFFF;
        } else {
            let next_val = c.a.checked_mul(cur_val).and_then(|v| v.checked_add(c.b));
            match next_val {
                Some(v) if v >= ty_lo && v <= ty_hi => cur_val = v,
                _ => {
                    needs_replay[t] = true;
                    cur_val = cur_val.clamp(ty_lo, ty_hi);
                }
            }
        }
    }

    let mut final_val = cur_val;
    if needs_replay.iter().any(|&r| r) {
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

        for (t, _, _, st) in &replays {
            chunk_steps[*t] = *st;
        }
        if let Some((ev_t, _, Some((_, stop)), _)) = replays
            .iter()
            .filter(|(_, _, ev, _)| ev.is_some())
            .min_by_key(|(_, _, ev, _)| ev.as_ref().unwrap().0)
        {
            let used: u64 = chunk_steps[..=*ev_t].iter().sum();
            *steps = steps.saturating_add(used);
            if *steps > step_limit {
                return Some(Err(Stop::tool("step limit")));
            }
            return Some(Err(stop.clone().into_stop()));
        }
        for (t, sl, _, _) in replays {
            if t == chunks.len() - 1 {
                final_val = int_of(sl[var_slot])?;
            }
        }
    } else {
        drop(guards);
    }

    let total_steps: u64 = chunk_steps.iter().sum();
    *steps = steps.saturating_add(total_steps);
    if *steps > step_limit {
        return Some(Err(Stop::tool("step limit")));
    }

    let mut final_slots = prog.init_scalars.clone();
    final_slots[var_slot] = match int_ty {
        IntTy::I32 => FVal::I32(i32::try_from(final_val).ok()?),
        IntTy::U32 => FVal::U32(u32::try_from(final_val).ok()?),
    };
    Some(Ok(final_slots))
}
