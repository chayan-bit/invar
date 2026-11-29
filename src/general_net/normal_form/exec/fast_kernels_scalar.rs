//! Specialized unboxed scalar-reduction slice kernels (Kadane, affine, product, scaled sum).

use std::ops::Range;

use super::{
    Stop,
    fast_lanes::{FProg, FVal},
    value::{Array, Elems},
};

#[allow(clippy::too_many_arguments)]
pub(super) fn run_kadane(
    prog: &FProg,
    arrays: &[Array],
    xs_arr: usize,
    cur_slot: usize,
    best_slot: usize,
    clamp: i32,
    clamp_le: bool,
    best_ge: bool,
    n: usize,
    chunks: &[Range<usize>],
    steps: &mut u64,
    step_limit: u64,
) -> Option<Result<Vec<FVal>, Stop>> {
    let guard = arrays[xs_arr].borrow();
    let Elems::I32(xs) = &*guard else {
        return None;
    };
    if xs.len() < n {
        return None;
    }
    let slice = &xs[..n];
    let FVal::I32(cur0) = prog.init_scalars[cur_slot] else {
        return None;
    };
    let FVal::I32(best0) = prog.init_scalars[best_slot] else {
        return None;
    };
    let clamp64 = i64::from(clamp);

    if chunks.len() == 1 {
        let mut cur = i64::from(cur0);
        let mut best = i64::from(best0);
        let mut used = 0u64;
        for &x in slice {
            let sum = cur + i64::from(x);
            if sum < i64::from(i32::MIN) || sum > i64::from(i32::MAX) {
                return None;
            }
            cur = sum;
            used += 3;
            let do_clamp = if clamp_le {
                cur <= clamp64
            } else {
                cur < clamp64
            };
            if do_clamp {
                cur = clamp64;
                used += 1;
            }
            let do_best = if best_ge { cur >= best } else { cur > best };
            if do_best {
                best = cur;
                used += 1;
            }
        }
        if steps.saturating_add(used) > step_limit {
            return Some(Err(Stop::tool("step limit")));
        }
        *steps += used;
        let mut out = prog.init_scalars.clone();
        out[cur_slot] = FVal::I32(cur as i32);
        out[best_slot] = FVal::I32(best as i32);
        return Some(Ok(out));
    }

    struct KChunk {
        /// Running sum from chunk entry (if never clamped).
        ta: Option<i64>,
        /// Max clamped suffix value.
        tb: Option<i64>,
        /// Best prefix from chunk entry.
        best_a: Option<i64>,
        /// Best internal subarray after a clamp.
        best_b: Option<i64>,
        /// Exact safe interval for chunk entry `cur_in` so no `cur + x` overflows `i32`.
        safe_lo: i64,
        safe_hi: i64,
        /// Minimum element in chunk (to prove clamp never fires when `min_x >= 0`).
        min_x: i32,
        pos_count: u64,
        /// Exact steps for chunk 0, or upper bound for chunks 1..P.
        steps_exact: Option<u64>,
        c0_cur: i64,
        c0_best: i64,
        overflow: bool,
    }

    let opt_max = |a: Option<i64>, b: Option<i64>| match (a, b) {
        (Some(x), Some(y)) => Some(x.max(y)),
        (x, None) => x,
        (None, y) => y,
    };

    let outs: Vec<KChunk> = std::thread::scope(|scope| {
        let handles: Vec<_> = chunks
            .iter()
            .enumerate()
            .map(|(t, ch)| {
                let sub = &slice[ch.clone()];
                scope.spawn(move || {
                    if t == 0 {
                        let mut cur = i64::from(cur0);
                        let mut best = i64::from(best0);
                        let mut used = 0u64;
                        for &x in sub {
                            let sum = cur + i64::from(x);
                            if sum < i64::from(i32::MIN) || sum > i64::from(i32::MAX) {
                                return KChunk {
                                    ta: None,
                                    tb: None,
                                    best_a: None,
                                    best_b: None,
                                    safe_lo: 1,
                                    safe_hi: 0,
                                    min_x: i32::MIN,
                                    pos_count: 0,
                                    steps_exact: None,
                                    c0_cur: 0,
                                    c0_best: 0,
                                    overflow: true,
                                };
                            }
                            cur = sum;
                            used += 3;
                            if if clamp_le {
                                cur <= clamp64
                            } else {
                                cur < clamp64
                            } {
                                cur = clamp64;
                                used += 1;
                            }
                            if if best_ge { cur >= best } else { cur > best } {
                                best = cur;
                                used += 1;
                            }
                        }
                        return KChunk {
                            ta: Some(0),
                            tb: None,
                            best_a: None,
                            best_b: None,
                            safe_lo: i64::from(i32::MIN),
                            safe_hi: i64::from(i32::MAX),
                            min_x: 0,
                            pos_count: 0,
                            steps_exact: Some(used),
                            c0_cur: cur,
                            c0_best: best,
                            overflow: false,
                        };
                    }
                    let mut ta: Option<i64> = Some(0);
                    let mut tb: Option<i64> = None;
                    let mut best_a: Option<i64> = None;
                    let mut best_b: Option<i64> = None;
                    let mut safe_lo = i64::from(i32::MIN);
                    let mut safe_hi = i64::from(i32::MAX);
                    let mut min_x = i32::MAX;
                    let mut pos_count = 0u64;
                    let lo32 = i64::from(i32::MIN);
                    let hi32 = i64::from(i32::MAX);
                    for &x in sub {
                        if x > 0 {
                            pos_count += 1;
                        }
                        if x < min_x {
                            min_x = x;
                        }
                        let x64 = i64::from(x);
                        if let Some(a) = ta {
                            let na = a + x64;
                            safe_lo = safe_lo.max(lo32 - na);
                            safe_hi = safe_hi.min(hi32 - na);
                            ta = Some(na);
                        }
                        if let Some(b) = tb {
                            let nb = b + x64;
                            if nb < lo32 || nb > hi32 {
                                safe_lo = 1;
                                safe_hi = 0;
                            }
                            tb = Some(nb.max(clamp64));
                        } else {
                            tb = Some(clamp64);
                        }
                        best_a = opt_max(best_a, ta);
                        best_b = opt_max(best_b, tb);
                    }
                    KChunk {
                        ta,
                        tb,
                        best_a,
                        best_b,
                        safe_lo,
                        safe_hi,
                        min_x,
                        pos_count,
                        steps_exact: None,
                        c0_cur: 0,
                        c0_best: 0,
                        overflow: false,
                    }
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    if outs[0].overflow {
        return None;
    }
    let mut cur = outs[0].c0_cur;
    let mut best = outs[0].c0_best;
    let mut total_steps = outs[0].steps_exact?;
    let mut replay_chunks: Vec<(usize, i64, i64)> = Vec::new();

    for (t, c) in outs.iter().enumerate().skip(1) {
        if !(c.safe_lo <= cur && cur <= c.safe_hi) {
            return None;
        }
        let len = chunks[t].len() as u64;
        // When every element >= 0, entry cur stays strictly/non-strictly above clamp,
        // and cur >= best, the clamp branch never fires and best updates iff x > 0 (or
        // on every lane when best_ge is true). Otherwise replay the chunk's exact step count.
        let clamp_never = c.min_x >= 0
            && if clamp_le {
                cur > clamp64
            } else {
                cur >= clamp64
            };
        if clamp_never && cur >= best {
            let best_updates = if best_ge { len } else { c.pos_count };
            total_steps = total_steps.saturating_add(len * 3 + best_updates);
        } else {
            replay_chunks.push((t, cur, best));
        }
        if let Some(ba) = c.best_a {
            best = best.max(cur + ba);
        }
        if let Some(bb) = c.best_b {
            best = best.max(bb);
        }
        cur = opt_max(c.ta.map(|a| cur + a), c.tb).unwrap_or(cur);
        if cur < i64::from(i32::MIN) || cur > i64::from(i32::MAX) {
            return None;
        }
    }

    if !replay_chunks.is_empty() {
        let extra_steps: u64 = std::thread::scope(|scope| {
            let handles: Vec<_> = replay_chunks
                .iter()
                .map(|&(t, entry_cur, entry_best)| {
                    let sub = &slice[chunks[t].clone()];
                    scope.spawn(move || {
                        let mut c = entry_cur;
                        let mut b = entry_best;
                        let mut used = 0u64;
                        for &x in sub {
                            c += i64::from(x);
                            used += 3;
                            if if clamp_le { c <= clamp64 } else { c < clamp64 } {
                                c = clamp64;
                                used += 1;
                            }
                            if if best_ge { c >= b } else { c > b } {
                                b = c;
                                used += 1;
                            }
                        }
                        used
                    })
                })
                .collect();
            handles
                .into_iter()
                .fold(0u64, |acc, h| acc.saturating_add(h.join().unwrap()))
        });
        total_steps = total_steps.saturating_add(extra_steps);
    }

    if steps.saturating_add(total_steps) > step_limit {
        return Some(Err(Stop::tool("step limit")));
    }
    *steps += total_steps;
    let mut out = prog.init_scalars.clone();
    out[cur_slot] = FVal::I32(cur as i32);
    out[best_slot] = FVal::I32(best as i32);
    Some(Ok(out))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_affine(
    prog: &FProg,
    arrays: &[Array],
    a_arr: usize,
    b_arr: usize,
    var_slot: usize,
    n: usize,
    chunks: &[Range<usize>],
    steps: &mut u64,
    step_limit: u64,
) -> Option<Result<Vec<FVal>, Stop>> {
    let need_steps = n as u64;
    let ga = arrays[a_arr].borrow();
    let gb = if b_arr == a_arr {
        None
    } else {
        Some(arrays[b_arr].borrow())
    };
    let Elems::I32(av) = &*ga else {
        return None;
    };
    let Elems::I32(bv) = gb.as_deref().unwrap_or(&*ga) else {
        return None;
    };
    if av.len() < n || bv.len() < n {
        return None;
    }
    let FVal::I32(s0) = prog.init_scalars[var_slot] else {
        return None;
    };
    let aslice = &av[..n];
    let bslice = &bv[..n];
    let lo32 = i128::from(i32::MIN);
    let hi32 = i128::from(i32::MAX);

    if chunks.len() == 1 {
        let mut s = i64::from(s0);
        for (&a, &b) in aslice.iter().zip(bslice) {
            let p = s.checked_mul(i64::from(a))?;
            if p < i64::from(i32::MIN) || p > i64::from(i32::MAX) {
                return None;
            }
            let r = p + i64::from(b);
            if r < i64::from(i32::MIN) || r > i64::from(i32::MAX) {
                return None;
            }
            s = r;
        }
        if steps.saturating_add(need_steps) > step_limit {
            return Some(Err(Stop::tool("step limit")));
        }
        *steps += need_steps;
        let mut out = prog.init_scalars.clone();
        out[var_slot] = FVal::I32(s as i32);
        return Some(Ok(out));
    }

    let outs: Vec<Option<(i128, i128, i128, i128)>> = std::thread::scope(|scope| {
        let handles: Vec<_> = chunks
            .iter()
            .map(|ch| {
                let sa = &aslice[ch.clone()];
                let sb = &bslice[ch.clone()];
                scope.spawn(move || {
                    let mut ca = 1i128;
                    let mut cb = 0i128;
                    let mut safe_lo = lo32;
                    let mut safe_hi = hi32;
                    let mut constrain = |ea: i128, eb: i128| {
                        if safe_lo > safe_hi {
                            return;
                        }
                        if ea == 0 {
                            if eb < lo32 || eb > hi32 {
                                safe_lo = 1;
                                safe_hi = 0;
                            }
                            return;
                        }
                        if ea == 1 {
                            safe_lo = safe_lo.max(lo32 - eb);
                            safe_hi = safe_hi.min(hi32 - eb);
                            return;
                        }
                        if ea > 0 {
                            let l = lo32 - eb;
                            let q = l.div_euclid(ea);
                            let req_lo = if l.rem_euclid(ea) != 0 { q + 1 } else { q };
                            let req_hi = (hi32 - eb).div_euclid(ea);
                            safe_lo = safe_lo.max(req_lo);
                            safe_hi = safe_hi.min(req_hi);
                        } else {
                            let pa = -ea;
                            let l = eb - hi32;
                            let q = l.div_euclid(pa);
                            let req_lo = if l.rem_euclid(pa) != 0 { q + 1 } else { q };
                            let req_hi = (eb - lo32).div_euclid(pa);
                            safe_lo = safe_lo.max(req_lo);
                            safe_hi = safe_hi.min(req_hi);
                        }
                    };
                    for (&a, &b) in sa.iter().zip(sb) {
                        let a128 = i128::from(a);
                        let b128 = i128::from(b);
                        let pa = ca.checked_mul(a128)?;
                        let pb = cb.checked_mul(a128)?;
                        constrain(pa, pb);
                        let nb = pb.checked_add(b128)?;
                        constrain(pa, nb);
                        ca = pa;
                        cb = nb;
                    }
                    Some((ca, cb, safe_lo, safe_hi))
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let mut cur = i128::from(s0);
    for item in outs {
        let (ca, cb, slo, shi) = item?;
        if cur < slo || cur > shi {
            return None;
        }
        cur = ca.checked_mul(cur)?.checked_add(cb)?;
        if cur < lo32 || cur > hi32 {
            return None;
        }
    }
    if steps.saturating_add(need_steps) > step_limit {
        return Some(Err(Stop::tool("step limit")));
    }
    *steps += need_steps;
    let mut out = prog.init_scalars.clone();
    out[var_slot] = FVal::I32(cur as i32);
    Some(Ok(out))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_product(
    prog: &FProg,
    arrays: &[Array],
    a_arr: usize,
    var_slot: usize,
    n: usize,
    chunks: &[Range<usize>],
    steps: &mut u64,
    step_limit: u64,
) -> Option<Result<Vec<FVal>, Stop>> {
    let need_steps = n as u64;
    let ga = arrays[a_arr].borrow();
    let Elems::I32(av) = &*ga else {
        return None;
    };
    if av.len() < n {
        return None;
    }
    let FVal::I32(p0) = prog.init_scalars[var_slot] else {
        return None;
    };
    let slice = &av[..n];
    let lo32 = i128::from(i32::MIN);
    let hi32 = i128::from(i32::MAX);

    let outs: Vec<Option<(i128, i128)>> = std::thread::scope(|scope| {
        let handles: Vec<_> = chunks
            .iter()
            .map(|ch| {
                let sub = &slice[ch.clone()];
                scope.spawn(move || {
                    let mut prod = 1i128;
                    let mut max_abs = 1i128;
                    for &x in sub {
                        if x == 1 {
                            continue;
                        }
                        prod = prod.checked_mul(i128::from(x))?;
                        let ap = prod.abs();
                        if ap > max_abs {
                            max_abs = ap;
                            if max_abs > (1i128 << 33) {
                                return None;
                            }
                        }
                    }
                    Some((prod, max_abs))
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let mut cur = i128::from(p0);
    for item in outs {
        let (prod, max_abs) = item?;
        if cur != 0 && cur.abs().checked_mul(max_abs)? > hi32 {
            // Might overflow i32 (or hit i32::MIN * -1); fall back to exact FProg.
            return None;
        }
        cur = cur.checked_mul(prod)?;
        if cur < lo32 || cur > hi32 {
            return None;
        }
    }
    if steps.saturating_add(need_steps) > step_limit {
        return Some(Err(Stop::tool("step limit")));
    }
    *steps += need_steps;
    let mut out = prog.init_scalars.clone();
    out[var_slot] = FVal::I32(cur as i32);
    Some(Ok(out))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_scaled_sum(
    prog: &FProg,
    arrays: &[Array],
    a_arr: usize,
    var_slot: usize,
    scale: i64,
    n: usize,
    chunks: &[Range<usize>],
    steps: &mut u64,
    step_limit: u64,
) -> Option<Result<Vec<FVal>, Stop>> {
    let need_steps = n as u64;
    let ga = arrays[a_arr].borrow();
    let Elems::I32(av) = &*ga else {
        return None;
    };
    if av.len() < n {
        return None;
    }
    let FVal::I32(s0) = prog.init_scalars[var_slot] else {
        return None;
    };
    let slice = &av[..n];
    let lo32 = i64::from(i32::MIN);
    let hi32 = i64::from(i32::MAX);

    let outs: Vec<Option<(i64, i64, i64)>> = std::thread::scope(|scope| {
        let handles: Vec<_> = chunks
            .iter()
            .map(|ch| {
                let sub = &slice[ch.clone()];
                scope.spawn(move || {
                    let mut sum = 0i64;
                    let mut min_p = 0i64;
                    let mut max_p = 0i64;
                    if scale == 1 {
                        for &x in sub {
                            sum += i64::from(x);
                            if sum < min_p {
                                min_p = sum;
                            }
                            if sum > max_p {
                                max_p = sum;
                            }
                        }
                    } else {
                        for &x in sub {
                            let t = i64::from(x) * scale;
                            if t < lo32 || t > hi32 {
                                return None;
                            }
                            sum += t;
                            if sum < min_p {
                                min_p = sum;
                            }
                            if sum > max_p {
                                max_p = sum;
                            }
                        }
                    }
                    Some((sum, min_p, max_p))
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let mut cur = i64::from(s0);
    for item in outs {
        let (sum, min_p, max_p) = item?;
        if cur + min_p < lo32 || cur + max_p > hi32 {
            return None;
        }
        cur += sum;
    }
    if steps.saturating_add(need_steps) > step_limit {
        return Some(Err(Stop::tool("step limit")));
    }
    *steps += need_steps;
    let mut out = prog.init_scalars.clone();
    out[var_slot] = FVal::I32(cur as i32);
    Some(Ok(out))
}
