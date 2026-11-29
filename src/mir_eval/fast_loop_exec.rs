//! Unboxed register-machine executor for [`super::fast_loop::FastLoop`].

use std::cell::{Ref, RefMut};
use std::rc::Rc;

use super::fast_loop::{ArrElem, FastLoop, ScalarTy, UOp};
use super::frame::Slot;
use super::vm::{ArithKind, CmpKind};
use super::*;

#[inline(always)]
fn unbox_scalar(ty: ScalarTy, val: &Value) -> Option<u64> {
    match (ty, val) {
        (ScalarTy::I32, Value::I32(v)) => Some((*v as i64) as u64),
        (ScalarTy::U32, Value::U32(v)) => Some(u64::from(*v)),
        (ScalarTy::Bool, Value::Bool(v)) => Some(u64::from(*v)),
        _ => None,
    }
}

#[inline(always)]
fn box_scalar(ty: ScalarTy, raw: u64) -> Value {
    match ty {
        ScalarTy::I32 => Value::I32((raw as i64) as i32),
        ScalarTy::U32 => Value::U32(raw as u32),
        ScalarTy::Bool => Value::Bool(raw != 0),
    }
}

enum BorrowedArr<'a> {
    ReadI32(Ref<'a, Vec<i32>>),
    MutI32(RefMut<'a, Vec<i32>>),
    ReadU32(Ref<'a, Vec<u32>>),
    MutU32(RefMut<'a, Vec<u32>>),
    ReadBool(Ref<'a, Vec<bool>>),
    MutBool(RefMut<'a, Vec<bool>>),
}

impl BorrowedArr<'_> {
    #[inline(always)]
    fn len(&self) -> usize {
        match self {
            Self::ReadI32(v) => v.len(),
            Self::MutI32(v) => v.len(),
            Self::ReadU32(v) => v.len(),
            Self::MutU32(v) => v.len(),
            Self::ReadBool(v) => v.len(),
            Self::MutBool(v) => v.len(),
        }
    }
}

#[inline(always)]
fn eval_arith_i32(op: ArithKind, l: i32, r: i32, span: Span) -> Result<i32, EvalError> {
    match op {
        ArithKind::Add => l
            .checked_add(r)
            .ok_or(trap(TrapCategory::IntegerOverflow, span)),
        ArithKind::Sub => l
            .checked_sub(r)
            .ok_or(trap(TrapCategory::IntegerOverflow, span)),
        ArithKind::Mul => l
            .checked_mul(r)
            .ok_or(trap(TrapCategory::IntegerOverflow, span)),
        ArithKind::Div => {
            if r == 0 {
                Err(trap(TrapCategory::DivisionByZero, span))
            } else {
                l.checked_div(r)
                    .ok_or(trap(TrapCategory::IntegerOverflow, span))
            }
        }
        ArithKind::Rem => {
            if r == 0 {
                Err(trap(TrapCategory::DivisionByZero, span))
            } else if l == i32::MIN && r == -1 {
                Ok(0)
            } else {
                Ok(l % r)
            }
        }
    }
}

#[inline(always)]
fn eval_arith_u32(op: ArithKind, l: u32, r: u32, span: Span) -> Result<u32, EvalError> {
    match op {
        ArithKind::Add => l
            .checked_add(r)
            .ok_or(trap(TrapCategory::IntegerOverflow, span)),
        ArithKind::Sub => l
            .checked_sub(r)
            .ok_or(trap(TrapCategory::IntegerOverflow, span)),
        ArithKind::Mul => l
            .checked_mul(r)
            .ok_or(trap(TrapCategory::IntegerOverflow, span)),
        ArithKind::Div => l
            .checked_div(r)
            .ok_or(trap(TrapCategory::DivisionByZero, span)),
        ArithKind::Rem => l
            .checked_rem(r)
            .ok_or(trap(TrapCategory::DivisionByZero, span)),
    }
}

#[inline(always)]
fn eval_cmp_i32(op: CmpKind, l: i32, r: i32) -> bool {
    match op {
        CmpKind::Eq => l == r,
        CmpKind::Ne => l != r,
        CmpKind::Lt => l < r,
        CmpKind::Le => l <= r,
        CmpKind::Gt => l > r,
        CmpKind::Ge => l >= r,
    }
}

#[inline(always)]
fn eval_cmp_u32(op: CmpKind, l: u32, r: u32) -> bool {
    match op {
        CmpKind::Eq => l == r,
        CmpKind::Ne => l != r,
        CmpKind::Lt => l < r,
        CmpKind::Le => l <= r,
        CmpKind::Gt => l > r,
        CmpKind::Ge => l >= r,
    }
}

/// Attempt to execute `fl` directly in the unboxed register machine.
/// Returns `Ok(Some(next_block))` on normal exit, `Ok(None)` if declined
/// (e.g., provider hook needed on iter 0 or aliased/unexpected array slot),
/// or `Err(eval_err)` on exact trap or fuel exhaustion (with `steps_used`
/// and scalar `slots` already synchronized).
pub(super) fn try_exec(
    fl: &FastLoop,
    has_provider: bool,
    fuel_limit: u64,
    steps_used: &mut u64,
    slots: &mut [Slot],
    values: &mut [Option<Value>],
) -> Result<Option<usize>, EvalError> {
    if has_provider {
        if fl.has_inner_provider_site {
            return Ok(None);
        }
        // Let vm_exec run iteration 0 (or non-counted header) so `live_loop` provider gets its hook.
        match fl.header_iv {
            Some(iv) => {
                if matches!(values.get(iv), Some(Some(Value::U32(0)))) {
                    return Ok(None);
                }
            }
            None => return Ok(None),
        }
    }

    // 1. Unbox imported registers and scalar locals into compact stack arrays.
    let mut regs = [0u64; 64];
    let mut reg_valid: u64 = 0;
    for &(r, vid, ty) in &fl.imports {
        if let Some(Some(v)) = values.get(vid) {
            let Some(raw) = unbox_scalar(ty, v) else {
                return Ok(None);
            };
            regs[r as usize] = raw;
            reg_valid |= 1u64 << r;
        }
    }

    let mut local_regs = [0u64; 64];
    let mut local_valid: u64 = 0;
    for &(l, s, ty) in &fl.locals {
        if let Some(v) = slots[s].value.as_ref() {
            let Some(raw) = unbox_scalar(ty, v) else {
                return Ok(None);
            };
            local_regs[l as usize] = raw;
            local_valid |= 1u64 << l;
        }
    }

    // 2. Validate & hoist all array borrows before entering the loop.
    //    Check pairwise Rc::ptr_eq whenever any slot is mutable so try_borrow_mut never aliases.
    let mut mut_ptrs: Vec<usize> = Vec::new();
    for spec in &fl.arrays {
        let Some(v) = slots[spec.slot].value.as_ref() else {
            return Ok(None);
        };
        let ptr_addr = match (spec.elem, v) {
            (ArrElem::I32, Value::ArrayI32(rc)) => Rc::as_ptr(rc) as usize,
            (ArrElem::U32, Value::ArrayU32(rc)) => Rc::as_ptr(rc) as usize,
            (ArrElem::Bool, Value::ArrayBool(rc)) => Rc::as_ptr(rc) as usize,
            _ => return Ok(None),
        };
        if spec.mutable {
            mut_ptrs.push(ptr_addr);
        }
    }
    if !mut_ptrs.is_empty() {
        // Ensure no two arrays alias a mutable array.
        let mut all_ptrs: Vec<(usize, bool)> = Vec::with_capacity(fl.arrays.len());
        for spec in &fl.arrays {
            let v = slots[spec.slot].value.as_ref().unwrap();
            let p = match (spec.elem, v) {
                (ArrElem::I32, Value::ArrayI32(rc)) => Rc::as_ptr(rc) as usize,
                (ArrElem::U32, Value::ArrayU32(rc)) => Rc::as_ptr(rc) as usize,
                (ArrElem::Bool, Value::ArrayBool(rc)) => Rc::as_ptr(rc) as usize,
                _ => return Ok(None),
            };
            if all_ptrs
                .iter()
                .any(|&(q, qm)| q == p && (qm || spec.mutable))
            {
                return Ok(None);
            }
            all_ptrs.push((p, spec.mutable));
        }
    }

    let mut rem = fuel_limit.saturating_sub(*steps_used);
    let mut copy_tmp = [0u64; 64];

    // Lexical scope guarantees all Ref/RefMut array borrows drop before syncing `slots` back.
    let outcome: Result<usize, EvalError> = {
        let mut arrs: Vec<BorrowedArr<'_>> = Vec::with_capacity(fl.arrays.len());
        let mut arr_lens: [u32; 16] = [0; 16];
        for (i, spec) in fl.arrays.iter().enumerate() {
            let v = slots[spec.slot].value.as_ref().unwrap();
            let borrowed = match (spec.elem, spec.mutable, v) {
                (ArrElem::I32, false, Value::ArrayI32(rc)) => match rc.try_borrow() {
                    Ok(r) => BorrowedArr::ReadI32(r),
                    Err(_) => return Ok(None),
                },
                (ArrElem::I32, true, Value::ArrayI32(rc)) => match rc.try_borrow_mut() {
                    Ok(r) => BorrowedArr::MutI32(r),
                    Err(_) => return Ok(None),
                },
                (ArrElem::U32, false, Value::ArrayU32(rc)) => match rc.try_borrow() {
                    Ok(r) => BorrowedArr::ReadU32(r),
                    Err(_) => return Ok(None),
                },
                (ArrElem::U32, true, Value::ArrayU32(rc)) => match rc.try_borrow_mut() {
                    Ok(r) => BorrowedArr::MutU32(r),
                    Err(_) => return Ok(None),
                },
                (ArrElem::Bool, false, Value::ArrayBool(rc)) => match rc.try_borrow() {
                    Ok(r) => BorrowedArr::ReadBool(r),
                    Err(_) => return Ok(None),
                },
                (ArrElem::Bool, true, Value::ArrayBool(rc)) => match rc.try_borrow_mut() {
                    Ok(r) => BorrowedArr::MutBool(r),
                    Err(_) => return Ok(None),
                },
                _ => return Ok(None),
            };
            let len = borrowed.len();
            if len > u32::MAX as usize {
                return Ok(None);
            }
            arr_lens[i] = len as u32;
            arrs.push(borrowed);
        }

        let _ = fl.num_regs;
        let ops = fl.ops.as_slice();
        let copy_pairs = fl.copy_pairs.as_slice();
        let mut pc: usize = 0;

        loop {
            match ops[pc] {
                UOp::Tick(n) => {
                    if rem < n {
                        rem = 0;
                        break Err(EvalError::EvaluationLimit {
                            fuel_limit,
                            steps_used: fuel_limit,
                        });
                    }
                    rem -= n;
                    pc += 1;
                }
                UOp::Const { dst, val } => {
                    regs[dst as usize] = val;
                    reg_valid |= 1u64 << dst;
                    pc += 1;
                }
                UOp::LoadLocal { dst, local } => {
                    if (local_valid >> local) & 1 == 0 {
                        break Err(tool("MIR_PLACE", "unavailable verified MIR place"));
                    }
                    regs[dst as usize] = local_regs[local as usize];
                    reg_valid |= 1u64 << dst;
                    pc += 1;
                }
                UOp::StoreLocal { local, src } => {
                    local_regs[local as usize] = regs[src as usize];
                    local_valid |= 1u64 << local;
                    pc += 1;
                }
                UOp::DropLocal { local } => {
                    local_valid &= !(1u64 << local);
                    pc += 1;
                }
                UOp::ArrLen { dst, arr } => {
                    regs[dst as usize] = u64::from(arr_lens[arr as usize]);
                    reg_valid |= 1u64 << dst;
                    pc += 1;
                }
                UOp::LoadArr {
                    dst,
                    arr,
                    idx,
                    span,
                } => {
                    let i = regs[idx as usize] as u32 as usize;
                    let val = match &arrs[arr as usize] {
                        BorrowedArr::ReadI32(v) => v.get(i).map(|&x| (x as i64) as u64),
                        BorrowedArr::MutI32(v) => v.get(i).map(|&x| (x as i64) as u64),
                        BorrowedArr::ReadU32(v) => v.get(i).map(|&x| u64::from(x)),
                        BorrowedArr::MutU32(v) => v.get(i).map(|&x| u64::from(x)),
                        BorrowedArr::ReadBool(v) => v.get(i).map(|&x| u64::from(x)),
                        BorrowedArr::MutBool(v) => v.get(i).map(|&x| u64::from(x)),
                    };
                    let Some(v) = val else {
                        break Err(trap(TrapCategory::IndexOutOfBounds, span));
                    };
                    regs[dst as usize] = v;
                    reg_valid |= 1u64 << dst;
                    pc += 1;
                }
                UOp::StoreArr {
                    arr,
                    idx,
                    val,
                    span,
                } => {
                    let i = regs[idx as usize] as u32 as usize;
                    let raw = regs[val as usize];
                    let ok = match &mut arrs[arr as usize] {
                        BorrowedArr::MutI32(v) => {
                            if let Some(e) = v.get_mut(i) {
                                *e = (raw as i64) as i32;
                                true
                            } else {
                                false
                            }
                        }
                        BorrowedArr::MutU32(v) => {
                            if let Some(e) = v.get_mut(i) {
                                *e = raw as u32;
                                true
                            } else {
                                false
                            }
                        }
                        BorrowedArr::MutBool(v) => {
                            if let Some(e) = v.get_mut(i) {
                                *e = raw != 0;
                                true
                            } else {
                                false
                            }
                        }
                        _ => false,
                    };
                    if !ok {
                        break Err(trap(TrapCategory::IndexOutOfBounds, span));
                    }
                    pc += 1;
                }
                UOp::ArithI32 {
                    dst,
                    op,
                    l,
                    r,
                    span,
                } => {
                    let lv = (regs[l as usize] as i64) as i32;
                    let rv = (regs[r as usize] as i64) as i32;
                    match eval_arith_i32(op, lv, rv, span) {
                        Ok(v) => {
                            regs[dst as usize] = (v as i64) as u64;
                            reg_valid |= 1u64 << dst;
                            pc += 1;
                        }
                        Err(e) => break Err(e),
                    }
                }
                UOp::ArithU32 {
                    dst,
                    op,
                    l,
                    r,
                    span,
                } => {
                    let lv = regs[l as usize] as u32;
                    let rv = regs[r as usize] as u32;
                    match eval_arith_u32(op, lv, rv, span) {
                        Ok(v) => {
                            regs[dst as usize] = u64::from(v);
                            reg_valid |= 1u64 << dst;
                            pc += 1;
                        }
                        Err(e) => break Err(e),
                    }
                }
                UOp::CmpI32 { dst, op, l, r } => {
                    let lv = (regs[l as usize] as i64) as i32;
                    let rv = (regs[r as usize] as i64) as i32;
                    regs[dst as usize] = u64::from(eval_cmp_i32(op, lv, rv));
                    reg_valid |= 1u64 << dst;
                    pc += 1;
                }
                UOp::CmpU32 { dst, op, l, r } => {
                    let lv = regs[l as usize] as u32;
                    let rv = regs[r as usize] as u32;
                    regs[dst as usize] = u64::from(eval_cmp_u32(op, lv, rv));
                    reg_valid |= 1u64 << dst;
                    pc += 1;
                }
                UOp::CmpBool { dst, op, l, r } => {
                    let lv = regs[l as usize] != 0;
                    let rv = regs[r as usize] != 0;
                    let truth = match op {
                        CmpKind::Eq => lv == rv,
                        CmpKind::Ne => lv != rv,
                        _ => false,
                    };
                    regs[dst as usize] = u64::from(truth);
                    reg_valid |= 1u64 << dst;
                    pc += 1;
                }
                UOp::NotBool { dst, src } => {
                    regs[dst as usize] = u64::from(regs[src as usize] == 0);
                    reg_valid |= 1u64 << dst;
                    pc += 1;
                }
                UOp::NegI32 { dst, src, span } => {
                    let sv = (regs[src as usize] as i64) as i32;
                    match sv.checked_neg() {
                        Some(v) => {
                            regs[dst as usize] = (v as i64) as u64;
                            reg_valid |= 1u64 << dst;
                            pc += 1;
                        }
                        None => break Err(trap(TrapCategory::IntegerOverflow, span)),
                    }
                }
                UOp::WrapU32 { dst, mul, l, r } => {
                    let lv = regs[l as usize] as u32;
                    let rv = regs[r as usize] as u32;
                    let v = if mul {
                        lv.wrapping_mul(rv)
                    } else {
                        lv.wrapping_add(rv)
                    };
                    regs[dst as usize] = u64::from(v);
                    reg_valid |= 1u64 << dst;
                    pc += 1;
                }
                UOp::ForNext { dst, src } => {
                    regs[dst as usize] = u64::from((regs[src as usize] as u32).wrapping_add(1));
                    reg_valid |= 1u64 << dst;
                    pc += 1;
                }
                UOp::Copy1 { dst, src } => {
                    regs[dst as usize] = regs[src as usize];
                    reg_valid |= 1u64 << dst;
                    pc += 1;
                }
                UOp::CopyMany { start, len } => {
                    let s = start as usize;
                    let n = len as usize;
                    for i in 0..n {
                        copy_tmp[i] = regs[copy_pairs[s + i].1 as usize];
                    }
                    for i in 0..n {
                        let d = copy_pairs[s + i].0;
                        regs[d as usize] = copy_tmp[i];
                        reg_valid |= 1u64 << d;
                    }
                    pc += 1;
                }
                UOp::Jump(target_pc) => {
                    pc = target_pc as usize;
                }
                UOp::Branch {
                    cond,
                    yes_pc,
                    no_pc,
                } => {
                    pc = if regs[cond as usize] != 0 {
                        yes_pc as usize
                    } else {
                        no_pc as usize
                    };
                }
                UOp::Exit(target_block) => {
                    break Ok(target_block);
                }
            }
        }
    };

    // 3. Synchronize exact fuel, scalar locals, and exported SSA registers back.
    *steps_used = fuel_limit - rem;
    for &(l, s, ty) in &fl.locals {
        if (local_valid >> l) & 1 != 0 {
            slots[s].value = Some(box_scalar(ty, local_regs[l as usize]));
        } else {
            slots[s].value = None;
        }
    }
    match outcome {
        Ok(next_block) => {
            for &(r, vid, ty) in &fl.exports {
                if (reg_valid >> r) & 1 != 0 {
                    values[vid] = Some(box_scalar(ty, regs[r as usize]));
                }
            }
            Ok(Some(next_block))
        }
        Err(err) => Err(err),
    }
}
