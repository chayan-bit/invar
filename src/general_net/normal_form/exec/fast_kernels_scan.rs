//! Specialized unboxed scan/histogram/compaction/search slice kernels.

use std::ops::Range;

use super::{
    Stop,
    fast_lanes::{FProg, FVal},
    value::{Array, Elems, Val},
};

#[allow(clippy::too_many_arguments)]
pub(super) fn run_prefix_exit(
    prog: &FProg,
    arrays: &[Array],
    xs_arr: usize,
    var_slot: usize,
    key_val: i32,
    ge: bool,
    n: usize,
    chunks: &[Range<usize>],
    steps: &mut u64,
    step_limit: u64,
) -> Option<Result<Vec<FVal>, Stop>> {
    let ga = arrays[xs_arr].borrow();
    let Elems::I32(xs) = &*ga else {
        return None;
    };
    if xs.len() < n {
        return None;
    }
    let FVal::I32(s0) = prog.init_scalars[var_slot] else {
        return None;
    };
    let slice = &xs[..n];
    let lo32 = i64::from(i32::MIN);
    let hi32 = i64::from(i32::MAX);
    let key64 = i64::from(key_val);

    let outs: Vec<(i64, i64, i64)> = std::thread::scope(|scope| {
        let handles: Vec<_> = chunks
            .iter()
            .map(|ch| {
                let sub = &slice[ch.clone()];
                scope.spawn(move || {
                    let mut sum = 0i64;
                    let mut min_p = 0i64;
                    let mut max_p = 0i64;
                    for &x in sub {
                        sum += i64::from(x);
                        if sum < min_p {
                            min_p = sum;
                        }
                        if sum > max_p {
                            max_p = sum;
                        }
                    }
                    (sum, min_p, max_p)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let mut cur = i64::from(s0);
    for (t, &(sum, min_p, max_p)) in outs.iter().enumerate() {
        let may_overflow = cur + min_p < lo32 || cur + max_p > hi32;
        let may_exit = if ge {
            cur + max_p >= key64
        } else {
            cur + max_p > key64
        };
        if may_overflow || may_exit {
            // Replay ONLY this single chunk sequentially to find exact first event!
            let ch = chunks[t].clone();
            let mut used = (ch.start as u64) * 2;
            for (offset, &x) in slice[ch.clone()].iter().enumerate() {
                let next = cur + i64::from(x);
                if next < lo32 || next > hi32 {
                    return None;
                }
                cur = next;
                used += 2;
                let hit = if ge { cur >= key64 } else { cur > key64 };
                if hit {
                    used += 1;
                    if steps.saturating_add(used) > step_limit {
                        return Some(Err(Stop::tool("step limit")));
                    }
                    *steps += used;
                    return Some(Err(Stop::Return(Val::U32((ch.start + offset) as u32))));
                }
            }
        } else {
            cur += sum;
        }
    }

    let need_steps = (n as u64) * 2;
    if steps.saturating_add(need_steps) > step_limit {
        return Some(Err(Stop::tool("step limit")));
    }
    *steps += need_steps;
    let mut out = prog.init_scalars.clone();
    out[var_slot] = FVal::I32(cur as i32);
    Some(Ok(out))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_hist_mod(
    prog: &FProg,
    arrays: &[Array],
    a_arr: usize,
    h_arr: usize,
    modulus: usize,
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
    let slice = &av[..n];
    {
        let gh = arrays[h_arr].borrow();
        let Elems::I32(hv) = &*gh else {
            return None;
        };
        if hv.len() < modulus {
            return None;
        }
    }

    let outs: Vec<(Vec<i64>, Vec<i64>, Vec<i64>)> = std::thread::scope(|scope| {
        let handles: Vec<_> = chunks
            .iter()
            .map(|ch| {
                let start = ch.start;
                let sub = &slice[ch.clone()];
                scope.spawn(move || {
                    let mut delta = vec![0i64; modulus];
                    let mut min_p = vec![0i64; modulus];
                    let mut max_p = vec![0i64; modulus];
                    let mut b = start % modulus;
                    for &x in sub {
                        let v = delta[b] + i64::from(x);
                        delta[b] = v;
                        if v < min_p[b] {
                            min_p[b] = v;
                        }
                        if v > max_p[b] {
                            max_p[b] = v;
                        }
                        b += 1;
                        if b == modulus {
                            b = 0;
                        }
                    }
                    (delta, min_p, max_p)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    drop(ga);

    if steps.saturating_add(need_steps) > step_limit {
        return Some(Err(Stop::tool("step limit")));
    }

    let mut gh = arrays[h_arr].borrow_mut();
    let Elems::I32(hv) = &mut *gh else {
        return None;
    };
    let mut running: Vec<i64> = hv[..modulus].iter().map(|&x| i64::from(x)).collect();
    let lo32 = i64::from(i32::MIN);
    let hi32 = i64::from(i32::MAX);
    for (delta, min_p, max_p) in &outs {
        for b in 0..modulus {
            if running[b] + min_p[b] < lo32 || running[b] + max_p[b] > hi32 {
                return None;
            }
            running[b] += delta[b];
        }
    }
    for b in 0..modulus {
        hv[b] = running[b] as i32;
    }
    *steps += need_steps;
    Some(Ok(prog.init_scalars.clone()))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_compact(
    prog: &FProg,
    arrays: &[Array],
    xs_arr: usize,
    out_arr: usize,
    counter_slot: usize,
    threshold: i32,
    ge: bool,
    n: usize,
    chunks: &[Range<usize>],
    steps: &mut u64,
    step_limit: u64,
) -> Option<Result<Vec<FVal>, Stop>> {
    let FVal::U32(entry_c) = prog.init_scalars[counter_slot] else {
        return None;
    };
    let gx = arrays[xs_arr].borrow();
    let Elems::I32(xs) = &*gx else {
        return None;
    };
    if xs.len() < n {
        return None;
    }
    let slice = &xs[..n];

    // Pass 1: parallel SIMD-friendly count over &[i32].
    let counts: Vec<usize> = std::thread::scope(|scope| {
        let handles: Vec<_> = chunks
            .iter()
            .map(|ch| {
                let sub = &slice[ch.clone()];
                scope.spawn(move || {
                    if ge {
                        sub.iter().filter(|&&x| x >= threshold).count()
                    } else {
                        sub.iter().filter(|&&x| x > threshold).count()
                    }
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let mut offsets = Vec::with_capacity(chunks.len() + 1);
    let mut cur = entry_c as usize;
    let mut total_matched = 0usize;
    offsets.push(cur);
    for c in counts {
        total_matched += c;
        cur = cur.checked_add(c)?;
        offsets.push(cur);
    }
    if cur > u32::MAX as usize {
        return None;
    }

    let need_steps = (n as u64).saturating_add((total_matched as u64).saturating_mul(2));
    if steps.saturating_add(need_steps) > step_limit {
        return Some(Err(Stop::tool("step limit")));
    }

    let mut go = arrays[out_arr].borrow_mut();
    let Elems::I32(out_v) = &mut *go else {
        return None;
    };
    if cur > out_v.len() {
        return None;
    }

    // Pass 2: parallel scatter into disjoint &mut [i32] slices.
    let mut rest = &mut out_v[offsets[0]..offsets[chunks.len()]];
    let mut dst_slices: Vec<&mut [i32]> = Vec::with_capacity(chunks.len());
    for t in 0..chunks.len() {
        let len = offsets[t + 1] - offsets[t];
        let (head, tail) = rest.split_at_mut(len);
        dst_slices.push(head);
        rest = tail;
    }

    std::thread::scope(|scope| {
        let handles: Vec<_> = chunks
            .iter()
            .zip(dst_slices)
            .map(|(ch, dst)| {
                let sub = &slice[ch.clone()];
                scope.spawn(move || {
                    let mut w = 0usize;
                    if ge {
                        for &x in sub {
                            if x >= threshold {
                                dst[w] = x;
                                w += 1;
                            }
                        }
                    } else {
                        for &x in sub {
                            if x > threshold {
                                dst[w] = x;
                                w += 1;
                            }
                        }
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
    });

    *steps += need_steps;
    let mut out = prog.init_scalars.clone();
    out[counter_slot] = FVal::U32(cur as u32);
    Some(Ok(out))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_first_div(
    prog: &FProg,
    arrays: &[Array],
    xs_arr: usize,
    numer: i32,
    key_val: i32,
    n: usize,
    chunks: &[Range<usize>],
    steps: &mut u64,
    step_limit: u64,
) -> Option<Result<Vec<FVal>, Stop>> {
    let gx = arrays[xs_arr].borrow();
    let Elems::I32(xs) = &*gx else {
        return None;
    };
    if xs.len() < n {
        return None;
    }
    let slice = &xs[..n];

    #[derive(Clone, Copy)]
    enum Hit {
        Trap(usize),
        Match(usize),
    }

    let hits: Vec<Option<Hit>> = std::thread::scope(|scope| {
        let handles: Vec<_> = chunks
            .iter()
            .map(|ch| {
                let start = ch.start;
                let sub = &slice[ch.clone()];
                scope.spawn(move || {
                    for (off, &x) in sub.iter().enumerate() {
                        if x == 0 || (numer == i32::MIN && x == -1) {
                            return Some(Hit::Trap(start + off));
                        }
                        if numer / x == key_val {
                            return Some(Hit::Match(start + off));
                        }
                    }
                    None
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let earliest = hits.into_iter().flatten().min_by_key(|h| match *h {
        Hit::Trap(k) | Hit::Match(k) => k,
    });
    match earliest {
        Some(Hit::Trap(_)) => None, // Fall back to exact FProg for exact trap span.
        Some(Hit::Match(k)) => {
            let used = (k as u64) + 2; // k+1 If ticks + 1 Return tick
            if steps.saturating_add(used) > step_limit {
                return Some(Err(Stop::tool("step limit")));
            }
            *steps += used;
            Some(Err(Stop::Return(Val::U32(k as u32))))
        }
        None => {
            let used = n as u64;
            if steps.saturating_add(used) > step_limit {
                return Some(Err(Stop::tool("step limit")));
            }
            *steps += used;
            Some(Ok(prog.init_scalars.clone()))
        }
    }
}
