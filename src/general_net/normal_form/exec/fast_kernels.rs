//! Specialized unboxed Rust slice kernels for canonical certified normal-form loops.
//! 100% safe Rust (`#![forbid(unsafe_code)]`): eliminates per-lane `FStmt`/`FExpr`
//! enum dispatch so `rustc`/LLVM auto-vectorizes the inner loop across chunks, while
//! falling back to the general `FProg` executor on any overflow, trap, or non-canonical shape.

use std::ops::Range;

use super::{
    Stop,
    fast_lanes::{FExpr, FProg, FStmt, FVal, LaneRange},
    value::Array,
};
use crate::front::BinaryOp;

enum Kernel {
    KadaneI32 {
        xs_arr: usize,
        cur_slot: usize,
        best_slot: usize,
        clamp: i32,
        clamp_le: bool,
        best_ge: bool,
    },
    AffineI32 {
        a_arr: usize,
        b_arr: usize,
        var_slot: usize,
    },
    ProductI32 {
        a_arr: usize,
        var_slot: usize,
    },
    ScaledSumI32 {
        a_arr: usize,
        var_slot: usize,
        scale: i64,
    },
    PrefixExitSumI32 {
        xs_arr: usize,
        var_slot: usize,
        key_val: i32,
        ge: bool,
    },
    HistModI32 {
        a_arr: usize,
        h_arr: usize,
        modulus: usize,
    },
    CompactPosI32 {
        xs_arr: usize,
        out_arr: usize,
        counter_slot: usize,
        threshold: i32,
        ge: bool,
    },
    FirstDivEqI32 {
        xs_arr: usize,
        numer: i32,
        key_val: i32,
    },
}

fn is_ind_index(prog: &FProg, id: u32) -> Option<usize> {
    match prog.exprs[id as usize] {
        FExpr::Index { arr, idx, .. } if matches!(prog.exprs[idx as usize], FExpr::Var(s) if s == prog.ind_slot) => {
            Some(arr as usize)
        }
        _ => None,
    }
}

fn const_i32(prog: &FProg, id: u32) -> Option<i32> {
    match prog.exprs[id as usize] {
        FExpr::Const(FVal::I32(v)) => Some(v),
        FExpr::Var(s) => match prog.init_scalars.get(s as usize) {
            Some(FVal::I32(v)) => Some(*v),
            _ => None,
        },
        _ => None,
    }
}

fn const_u32(prog: &FProg, id: u32) -> Option<u32> {
    match prog.exprs[id as usize] {
        FExpr::Const(FVal::U32(v)) => Some(v),
        FExpr::Var(s) => match prog.init_scalars.get(s as usize) {
            Some(FVal::U32(v)) => Some(*v),
            _ => None,
        },
        _ => None,
    }
}

fn slot_of(prog: &FProg, id: u32) -> Option<usize> {
    match prog.exprs[id as usize] {
        FExpr::Var(s) => Some(s as usize),
        _ => None,
    }
}

fn match_scaled_elem(prog: &FProg, id: u32) -> Option<(usize, i64)> {
    if let Some(arr) = is_ind_index(prog, id) {
        return Some((arr, 1));
    }
    if let FExpr::Binary {
        op: BinaryOp::Mul,
        left,
        right,
        ..
    } = prog.exprs[id as usize]
    {
        if let (Some(arr), Some(k)) = (is_ind_index(prog, left), const_i32(prog, right)) {
            return Some((arr, i64::from(k)));
        }
        if let (Some(k), Some(arr)) = (const_i32(prog, left), is_ind_index(prog, right)) {
            return Some((arr, i64::from(k)));
        }
    }
    None
}

fn match_var_mul_arr(prog: &FProg, id: u32, var_slot: usize) -> Option<usize> {
    if let FExpr::Binary {
        op: BinaryOp::Mul,
        left,
        right,
        ..
    } = prog.exprs[id as usize]
    {
        if slot_of(prog, left) == Some(var_slot)
            && let Some(arr) = is_ind_index(prog, right)
        {
            return Some(arr);
        }
        if slot_of(prog, right) == Some(var_slot)
            && let Some(arr) = is_ind_index(prog, left)
        {
            return Some(arr);
        }
    }
    None
}

fn match_i_mod_m(prog: &FProg, id: u32) -> Option<usize> {
    if let FExpr::Binary {
        op: BinaryOp::Rem,
        left,
        right,
        ..
    } = prog.exprs[id as usize]
        && matches!(prog.exprs[left as usize], FExpr::Var(s) if s == prog.ind_slot)
        && let Some(m) = const_u32(prog, right)
        && (1..=4096).contains(&m)
    {
        return Some(m as usize);
    }
    None
}

fn recognize(prog: &FProg) -> Option<Kernel> {
    let stmts = &prog.stmts[prog.root.clone()];
    match stmts {
        // 1-statement loops: AffineI32, ProductI32, ScaledSumI32, HistModI32, CompactPosI32, FirstDivEqI32
        [FStmt::Assign { slot, expr }] => {
            let var_slot = *slot as usize;
            if !matches!(prog.init_scalars.get(var_slot), Some(FVal::I32(_))) {
                return None;
            }
            match prog.exprs[*expr as usize] {
                FExpr::Binary {
                    op: BinaryOp::Mul,
                    left,
                    right,
                    ..
                } => {
                    let a_arr = if slot_of(prog, left) == Some(var_slot) {
                        is_ind_index(prog, right)?
                    } else if slot_of(prog, right) == Some(var_slot) {
                        is_ind_index(prog, left)?
                    } else {
                        return None;
                    };
                    Some(Kernel::ProductI32 { a_arr, var_slot })
                }
                FExpr::Binary {
                    op: BinaryOp::Add,
                    left,
                    right,
                    ..
                } => {
                    if let (Some(a_arr), Some(b_arr)) = (
                        match_var_mul_arr(prog, left, var_slot),
                        is_ind_index(prog, right),
                    ) {
                        return Some(Kernel::AffineI32 {
                            a_arr,
                            b_arr,
                            var_slot,
                        });
                    }
                    if let (Some(b_arr), Some(a_arr)) = (
                        is_ind_index(prog, left),
                        match_var_mul_arr(prog, right, var_slot),
                    ) {
                        return Some(Kernel::AffineI32 {
                            a_arr,
                            b_arr,
                            var_slot,
                        });
                    }
                    if slot_of(prog, left) == Some(var_slot)
                        && let Some((a_arr, scale)) = match_scaled_elem(prog, right)
                    {
                        return Some(Kernel::ScaledSumI32 {
                            a_arr,
                            var_slot,
                            scale,
                        });
                    }
                    if slot_of(prog, right) == Some(var_slot)
                        && let Some((a_arr, scale)) = match_scaled_elem(prog, left)
                    {
                        return Some(Kernel::ScaledSumI32 {
                            a_arr,
                            var_slot,
                            scale,
                        });
                    }
                    None
                }
                _ => None,
            }
        }
        [FStmt::Store { arr, idx, val, .. }] => {
            let h_arr = *arr as usize;
            let modulus = match_i_mod_m(prog, *idx)?;
            let FExpr::Binary {
                op: BinaryOp::Add,
                left,
                right,
                ..
            } = prog.exprs[*val as usize]
            else {
                return None;
            };
            let is_h_mod = |e: u32| -> bool {
                matches!(
                    prog.exprs[e as usize],
                    FExpr::Index { arr: a, idx: i, .. }
                        if a as usize == h_arr && match_i_mod_m(prog, i) == Some(modulus)
                )
            };
            let a_arr = if is_h_mod(left) {
                is_ind_index(prog, right)?
            } else if is_h_mod(right) {
                is_ind_index(prog, left)?
            } else {
                return None;
            };
            if a_arr == h_arr {
                return None;
            }
            Some(Kernel::HistModI32 {
                a_arr,
                h_arr,
                modulus,
            })
        }
        [FStmt::If { cond, yes, no }] if no.is_empty() => {
            let y_stmts = &prog.stmts[yes.clone()];
            match y_stmts {
                // CompactPosI32: if xs[i] > c { out[k] = xs[i]; k = k + 1u32; }
                [
                    FStmt::Store {
                        arr: out_arr,
                        idx: store_idx,
                        val: store_val,
                        ..
                    },
                    FStmt::Assign {
                        slot: c_slot,
                        expr: inc_expr,
                    },
                ] => {
                    let FExpr::Binary {
                        op, left, right, ..
                    } = prog.exprs[*cond as usize]
                    else {
                        return None;
                    };
                    let ge = match op {
                        BinaryOp::Gt => false,
                        BinaryOp::Ge => true,
                        _ => return None,
                    };
                    let xs_arr = is_ind_index(prog, left)?;
                    let threshold = const_i32(prog, right)?;
                    let counter_slot = *c_slot as usize;
                    if !matches!(prog.init_scalars.get(counter_slot), Some(FVal::U32(_))) {
                        return None;
                    }
                    if slot_of(prog, *store_idx) != Some(counter_slot)
                        || is_ind_index(prog, *store_val) != Some(xs_arr)
                        || *out_arr as usize == xs_arr
                    {
                        return None;
                    }
                    let FExpr::Binary {
                        op: BinaryOp::Add,
                        left: il,
                        right: ir,
                        ..
                    } = prog.exprs[*inc_expr as usize]
                    else {
                        return None;
                    };
                    let inc_ok = (slot_of(prog, il) == Some(counter_slot)
                        && const_u32(prog, ir) == Some(1))
                        || (slot_of(prog, ir) == Some(counter_slot)
                            && const_u32(prog, il) == Some(1));
                    if !inc_ok {
                        return None;
                    }
                    Some(Kernel::CompactPosI32 {
                        xs_arr,
                        out_arr: *out_arr as usize,
                        counter_slot,
                        threshold,
                        ge,
                    })
                }
                // FirstDivEqI32: if C / xs[i] == key { return i; }
                [FStmt::Return { val: Some(ret_e) }] if matches!(prog.exprs[*ret_e as usize], FExpr::Var(s) if s == prog.ind_slot) =>
                {
                    let FExpr::Binary {
                        op: BinaryOp::Eq,
                        left,
                        right,
                        ..
                    } = prog.exprs[*cond as usize]
                    else {
                        return None;
                    };
                    let match_div = |e: u32| -> Option<(i32, usize)> {
                        if let FExpr::Binary {
                            op: BinaryOp::Div,
                            left: dl,
                            right: dr,
                            ..
                        } = prog.exprs[e as usize]
                        {
                            return Some((const_i32(prog, dl)?, is_ind_index(prog, dr)?));
                        }
                        None
                    };
                    let ((numer, xs_arr), key_val) = if let Some(d) = match_div(left) {
                        (d, const_i32(prog, right)?)
                    } else if let Some(d) = match_div(right) {
                        (d, const_i32(prog, left)?)
                    } else {
                        return None;
                    };
                    Some(Kernel::FirstDivEqI32 {
                        xs_arr,
                        numer,
                        key_val,
                    })
                }
                _ => None,
            }
        }
        // 2-statement loop: PrefixExitSumI32 (`s = s + xs[i]; if s > key { return i; }`)
        [FStmt::Assign { slot, expr }, FStmt::If { cond, yes, no }]
            if no.is_empty() && yes.len() == 1 =>
        {
            let var_slot = *slot as usize;
            if !matches!(prog.init_scalars.get(var_slot), Some(FVal::I32(_))) {
                return None;
            }
            let FExpr::Binary {
                op: BinaryOp::Add,
                left,
                right,
                ..
            } = prog.exprs[*expr as usize]
            else {
                return None;
            };
            let xs_arr = if slot_of(prog, left) == Some(var_slot) {
                is_ind_index(prog, right)?
            } else if slot_of(prog, right) == Some(var_slot) {
                is_ind_index(prog, left)?
            } else {
                return None;
            };
            let FStmt::Return { val: Some(ret_e) } = prog.stmts[yes.start] else {
                return None;
            };
            if !matches!(prog.exprs[ret_e as usize], FExpr::Var(s) if s == prog.ind_slot) {
                return None;
            }
            let FExpr::Binary {
                op,
                left: cl,
                right: cr,
                ..
            } = prog.exprs[*cond as usize]
            else {
                return None;
            };
            let (ge, key_val) = match op {
                BinaryOp::Gt if slot_of(prog, cl) == Some(var_slot) => {
                    (false, const_i32(prog, cr)?)
                }
                BinaryOp::Ge if slot_of(prog, cl) == Some(var_slot) => (true, const_i32(prog, cr)?),
                BinaryOp::Lt if slot_of(prog, cr) == Some(var_slot) => {
                    (false, const_i32(prog, cl)?)
                }
                BinaryOp::Le if slot_of(prog, cr) == Some(var_slot) => (true, const_i32(prog, cl)?),
                _ => return None,
            };
            Some(Kernel::PrefixExitSumI32 {
                xs_arr,
                var_slot,
                key_val,
                ge,
            })
        }
        // 3-statement loop: KadaneI32
        [
            FStmt::Assign {
                slot: cur_s,
                expr: add_e,
            },
            FStmt::If {
                cond: c1,
                yes: y1,
                no: n1,
            },
            FStmt::If {
                cond: c2,
                yes: y2,
                no: n2,
            },
        ] if n1.is_empty() && y1.len() == 1 && n2.is_empty() && y2.len() == 1 => {
            let cur_slot = *cur_s as usize;
            if !matches!(prog.init_scalars.get(cur_slot), Some(FVal::I32(_))) {
                return None;
            }
            let FExpr::Binary {
                op: BinaryOp::Add,
                left,
                right,
                ..
            } = prog.exprs[*add_e as usize]
            else {
                return None;
            };
            let xs_arr = if slot_of(prog, left) == Some(cur_slot) {
                is_ind_index(prog, right)?
            } else if slot_of(prog, right) == Some(cur_slot) {
                is_ind_index(prog, left)?
            } else {
                return None;
            };
            // If 1: cur < clamp { cur = clamp; }
            let FExpr::Binary {
                op: op1,
                left: l1,
                right: r1,
                ..
            } = prog.exprs[*c1 as usize]
            else {
                return None;
            };
            let FStmt::Assign {
                slot: y1_s,
                expr: y1_e,
            } = prog.stmts[y1.start]
            else {
                return None;
            };
            if y1_s as usize != cur_slot || slot_of(prog, l1) != Some(cur_slot) {
                return None;
            }
            let clamp_le = match op1 {
                BinaryOp::Lt => false,
                BinaryOp::Le => true,
                _ => return None,
            };
            let clamp = const_i32(prog, r1)?;
            if const_i32(prog, y1_e) != Some(clamp) {
                return None;
            }
            // If 2: cur > best { best = cur; }
            let FExpr::Binary {
                op: op2,
                left: l2,
                right: r2,
                ..
            } = prog.exprs[*c2 as usize]
            else {
                return None;
            };
            let FStmt::Assign {
                slot: best_s,
                expr: y2_e,
            } = prog.stmts[y2.start]
            else {
                return None;
            };
            let best_slot = best_s as usize;
            if best_slot == cur_slot
                || !matches!(prog.init_scalars.get(best_slot), Some(FVal::I32(_)))
                || slot_of(prog, y2_e) != Some(cur_slot)
            {
                return None;
            }
            let best_ge = match op2 {
                BinaryOp::Gt
                    if slot_of(prog, l2) == Some(cur_slot)
                        && slot_of(prog, r2) == Some(best_slot) =>
                {
                    false
                }
                BinaryOp::Ge
                    if slot_of(prog, l2) == Some(cur_slot)
                        && slot_of(prog, r2) == Some(best_slot) =>
                {
                    true
                }
                BinaryOp::Lt
                    if slot_of(prog, l2) == Some(best_slot)
                        && slot_of(prog, r2) == Some(cur_slot) =>
                {
                    false
                }
                BinaryOp::Le
                    if slot_of(prog, l2) == Some(best_slot)
                        && slot_of(prog, r2) == Some(cur_slot) =>
                {
                    true
                }
                _ => return None,
            };
            Some(Kernel::KadaneI32 {
                xs_arr,
                cur_slot,
                best_slot,
                clamp,
                clamp_le,
                best_ge,
            })
        }
        _ => None,
    }
}

fn make_chunks(n: usize, workers: usize) -> Vec<Range<usize>> {
    let p = workers.max(1).min(n / 8192).max(1);
    let base = n / p;
    let rem = n % p;
    let mut out = Vec::with_capacity(p);
    let mut start = 0;
    for i in 0..p {
        let end = start + base + usize::from(i < rem);
        out.push(start..end);
        start = end;
    }
    out
}

pub(super) fn try_run_kernel(
    prog: &FProg,
    range: LaneRange,
    arrays: &[Array],
    workers: usize,
    steps: &mut u64,
    step_limit: u64,
) -> Option<Result<Vec<FVal>, Stop>> {
    let LaneRange::U32 { lo: 0, hi } = range else {
        return None;
    };
    let n = hi as usize;
    if n == 0 {
        return None;
    }
    let kernel = recognize(prog)?;
    let chunks = make_chunks(n, workers);

    match kernel {
        Kernel::KadaneI32 {
            xs_arr,
            cur_slot,
            best_slot,
            clamp,
            clamp_le,
            best_ge,
        } => super::fast_kernels_scalar::run_kadane(
            prog, arrays, xs_arr, cur_slot, best_slot, clamp, clamp_le, best_ge, n, &chunks, steps,
            step_limit,
        ),
        Kernel::AffineI32 {
            a_arr,
            b_arr,
            var_slot,
        } => super::fast_kernels_scalar::run_affine(
            prog, arrays, a_arr, b_arr, var_slot, n, &chunks, steps, step_limit,
        ),
        Kernel::ProductI32 { a_arr, var_slot } => super::fast_kernels_scalar::run_product(
            prog, arrays, a_arr, var_slot, n, &chunks, steps, step_limit,
        ),
        Kernel::ScaledSumI32 {
            a_arr,
            var_slot,
            scale,
        } => super::fast_kernels_scalar::run_scaled_sum(
            prog, arrays, a_arr, var_slot, scale, n, &chunks, steps, step_limit,
        ),
        Kernel::PrefixExitSumI32 {
            xs_arr,
            var_slot,
            key_val,
            ge,
        } => super::fast_kernels_scan::run_prefix_exit(
            prog, arrays, xs_arr, var_slot, key_val, ge, n, &chunks, steps, step_limit,
        ),
        Kernel::HistModI32 {
            a_arr,
            h_arr,
            modulus,
        } => super::fast_kernels_scan::run_hist_mod(
            prog, arrays, a_arr, h_arr, modulus, n, &chunks, steps, step_limit,
        ),
        Kernel::CompactPosI32 {
            xs_arr,
            out_arr,
            counter_slot,
            threshold,
            ge,
        } => super::fast_kernels_scan::run_compact(
            prog,
            arrays,
            xs_arr,
            out_arr,
            counter_slot,
            threshold,
            ge,
            n,
            &chunks,
            steps,
            step_limit,
        ),
        Kernel::FirstDivEqI32 {
            xs_arr,
            numer,
            key_val,
        } => super::fast_kernels_scan::run_first_div(
            prog, arrays, xs_arr, numer, key_val, n, &chunks, steps, step_limit,
        ),
    }
}
