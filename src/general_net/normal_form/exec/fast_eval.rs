//! Fast concrete expression & operator evaluators for compiled normal-form loops.

use super::{
    Stop,
    fast_lanes::{ArrSource, FExpr, FProg, FVal},
};
use crate::{
    eval::{self, TrapCategory, floating},
    front::{BinaryOp, Span, UnaryOp},
    numeric_contract::F32Bits,
};

#[inline(always)]
pub(super) fn eval_binary(op: BinaryOp, left: FVal, right: FVal, span: Span) -> Result<FVal, Stop> {
    use BinaryOp as B;
    match (left, right) {
        (FVal::I32(a), FVal::I32(b)) => Ok(match op {
            B::Add => FVal::I32(
                a.checked_add(b)
                    .ok_or(Stop::Trap(TrapCategory::IntegerOverflow, span))?,
            ),
            B::Sub => FVal::I32(
                a.checked_sub(b)
                    .ok_or(Stop::Trap(TrapCategory::IntegerOverflow, span))?,
            ),
            B::Mul => FVal::I32(
                a.checked_mul(b)
                    .ok_or(Stop::Trap(TrapCategory::IntegerOverflow, span))?,
            ),
            B::Div => {
                if b == 0 {
                    return Err(Stop::Trap(TrapCategory::DivisionByZero, span));
                }
                FVal::I32(
                    a.checked_div(b)
                        .ok_or(Stop::Trap(TrapCategory::IntegerOverflow, span))?,
                )
            }
            B::Rem => {
                if b == 0 {
                    return Err(Stop::Trap(TrapCategory::DivisionByZero, span));
                }
                if a == i32::MIN && b == -1 {
                    FVal::I32(0)
                } else {
                    FVal::I32(
                        a.checked_rem(b)
                            .ok_or(Stop::Trap(TrapCategory::IntegerOverflow, span))?,
                    )
                }
            }
            B::Eq => FVal::Bool(a == b),
            B::Ne => FVal::Bool(a != b),
            B::Lt => FVal::Bool(a < b),
            B::Le => FVal::Bool(a <= b),
            B::Gt => FVal::Bool(a > b),
            B::Ge => FVal::Bool(a >= b),
            B::And | B::Or => return Err(Stop::internal("logic on integers")),
        }),
        (FVal::U32(a), FVal::U32(b)) => Ok(match op {
            B::Add => FVal::U32(
                a.checked_add(b)
                    .ok_or(Stop::Trap(TrapCategory::IntegerOverflow, span))?,
            ),
            B::Sub => FVal::U32(
                a.checked_sub(b)
                    .ok_or(Stop::Trap(TrapCategory::IntegerOverflow, span))?,
            ),
            B::Mul => FVal::U32(
                a.checked_mul(b)
                    .ok_or(Stop::Trap(TrapCategory::IntegerOverflow, span))?,
            ),
            B::Div => {
                if b == 0 {
                    return Err(Stop::Trap(TrapCategory::DivisionByZero, span));
                }
                FVal::U32(a / b)
            }
            B::Rem => {
                if b == 0 {
                    return Err(Stop::Trap(TrapCategory::DivisionByZero, span));
                }
                FVal::U32(a % b)
            }
            B::Eq => FVal::Bool(a == b),
            B::Ne => FVal::Bool(a != b),
            B::Lt => FVal::Bool(a < b),
            B::Le => FVal::Bool(a <= b),
            B::Gt => FVal::Bool(a > b),
            B::Ge => FVal::Bool(a >= b),
            B::And | B::Or => return Err(Stop::internal("logic on integers")),
        }),
        (FVal::F32(a), FVal::F32(b)) => match floating::binary(a, op, b) {
            Ok(eval::Value::F32(x)) => Ok(FVal::F32(x)),
            Ok(eval::Value::Bool(x)) => Ok(FVal::Bool(x)),
            _ => Err(Stop::internal("f32 operation")),
        },
        (FVal::Bool(a), FVal::Bool(b)) => Ok(FVal::Bool(match op {
            B::Eq => a == b,
            B::Ne => a != b,
            B::And => a && b,
            B::Or => a || b,
            _ => return Err(Stop::internal("bool operation")),
        })),
        _ => Err(Stop::internal("binary operand types")),
    }
}

#[inline(always)]
pub(super) fn eval_unary(op: UnaryOp, val: FVal, span: Span) -> Result<FVal, Stop> {
    match (op, val) {
        (UnaryOp::Neg, FVal::I32(x)) => Ok(FVal::I32(
            x.checked_neg()
                .ok_or(Stop::Trap(TrapCategory::IntegerOverflow, span))?,
        )),
        (UnaryOp::Neg, FVal::F32(x)) => Ok(FVal::F32(x.negate())),
        (UnaryOp::Not, FVal::Bool(x)) => Ok(FVal::Bool(!x)),
        _ => Err(Stop::internal("unary operand type")),
    }
}

#[inline(always)]
pub(super) fn eval_expr<A: ArrSource + ?Sized>(
    prog: &FProg,
    id: u32,
    slots: &[FVal],
    arrs: &A,
) -> Result<FVal, Stop> {
    match prog.exprs[id as usize] {
        FExpr::Const(v) => Ok(v),
        FExpr::Var(s) => Ok(slots[s as usize]),
        FExpr::Len(a) => Ok(FVal::U32(arrs.arr_len(a) as u32)),
        FExpr::Index { arr, idx, span } => {
            let FVal::U32(i) = eval_expr(prog, idx, slots, arrs)? else {
                return Err(Stop::internal("index type"));
            };
            arrs.arr_get(arr, i as usize, span)
        }
        FExpr::Unary { op, val, span } => eval_unary(op, eval_expr(prog, val, slots, arrs)?, span),
        FExpr::Binary {
            op,
            left,
            right,
            span,
        } => {
            let l = eval_expr(prog, left, slots, arrs)?;
            let r = eval_expr(prog, right, slots, arrs)?;
            eval_binary(op, l, r, span)
        }
        FExpr::Logic { and, left, right } => {
            let FVal::Bool(b) = eval_expr(prog, left, slots, arrs)? else {
                return Err(Stop::internal("logic type"));
            };
            if (and && !b) || (!and && b) {
                Ok(FVal::Bool(b))
            } else {
                eval_expr(prog, right, slots, arrs)
            }
        }
        FExpr::WrapAdd(a, b) => match (
            eval_expr(prog, a, slots, arrs)?,
            eval_expr(prog, b, slots, arrs)?,
        ) {
            (FVal::U32(x), FVal::U32(y)) => Ok(FVal::U32(x.wrapping_add(y))),
            _ => Err(Stop::internal("wrapping_add args")),
        },
        FExpr::WrapMul(a, b) => match (
            eval_expr(prog, a, slots, arrs)?,
            eval_expr(prog, b, slots, arrs)?,
        ) {
            (FVal::U32(x), FVal::U32(y)) => Ok(FVal::U32(x.wrapping_mul(y))),
            _ => Err(Stop::internal("wrapping_mul args")),
        },
        FExpr::Fma(a, b, c) => match (
            eval_expr(prog, a, slots, arrs)?,
            eval_expr(prog, b, slots, arrs)?,
            eval_expr(prog, c, slots, arrs)?,
        ) {
            (FVal::F32(x), FVal::F32(y), FVal::F32(z)) => Ok(FVal::F32(x.fma(y, z))),
            _ => Err(Stop::internal("fma args")),
        },
        FExpr::F32FromI32(a) => match eval_expr(prog, a, slots, arrs)? {
            FVal::I32(x) => Ok(FVal::F32(F32Bits::from_i32(x))),
            _ => Err(Stop::internal("f32_from_i32 args")),
        },
        FExpr::F32FromU32(a) => match eval_expr(prog, a, slots, arrs)? {
            FVal::U32(x) => Ok(FVal::F32(F32Bits::from_u32(x))),
            _ => Err(Stop::internal("f32_from_u32 args")),
        },
    }
}
