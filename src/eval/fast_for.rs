//! Direct-from-AST dense-slot fast loop evaluator for the reference engine (`src/eval`).
//! Compiles pure scalar+array `StmtKind::For` bodies directly from the source AST
//! (100% independent of MIR), preserving exact source `steps_used`, trap order,
//! trap spans, and affine cleanup semantics. Falls back to the general AST walker
//! whenever fuel could run out inside the loop or an unsupported construct appears.

use std::{
    cell::{Ref, RefMut},
    collections::HashMap,
    ops::Range,
};

use super::{Env, EvalError, Evaluator, Flow, TrapCategory, Value};
use crate::{
    front::{BinaryOp, Block, Expr, ExprKind, Place, Span, StmtKind, UnaryOp},
    numeric_contract::{F32Bits, F64Bits},
};

#[derive(Clone, Copy)]
enum SVal {
    I32(i32),
    U32(u32),
    F32(F32Bits),
    F64(F64Bits),
    Bool(bool),
    Unit,
}

impl SVal {
    fn from_value(v: &Value) -> Option<Self> {
        match *v {
            Value::I32(x) => Some(Self::I32(x)),
            Value::U32(x) => Some(Self::U32(x)),
            Value::F32(x) => Some(Self::F32(x)),
            Value::F64(x) => Some(Self::F64(x)),
            Value::Bool(x) => Some(Self::Bool(x)),
            Value::Unit => Some(Self::Unit),
            _ => None,
        }
    }

    fn to_value(self) -> Value {
        match self {
            Self::I32(x) => Value::I32(x),
            Self::U32(x) => Value::U32(x),
            Self::F32(x) => Value::F32(x),
            Self::F64(x) => Value::F64(x),
            Self::Bool(x) => Value::Bool(x),
            Self::Unit => Value::Unit,
        }
    }
}

enum ArrRo<'a> {
    I32(Ref<'a, Vec<i32>>),
    U32(Ref<'a, Vec<u32>>),
    F32(Ref<'a, Vec<F32Bits>>),
    F64(Ref<'a, Vec<F64Bits>>),
    Bool(Ref<'a, Vec<bool>>),
}

enum ArrRw<'a> {
    I32(RefMut<'a, Vec<i32>>),
    U32(RefMut<'a, Vec<u32>>),
    F32(RefMut<'a, Vec<F32Bits>>),
    F64(RefMut<'a, Vec<F64Bits>>),
    Bool(RefMut<'a, Vec<bool>>),
}

enum ArrSlot<'a> {
    Ro(ArrRo<'a>),
    Rw(ArrRw<'a>),
}

impl ArrSlot<'_> {
    #[inline(always)]
    fn len(&self) -> u32 {
        let n = match self {
            Self::Ro(ArrRo::I32(v)) => v.len(),
            Self::Ro(ArrRo::U32(v)) => v.len(),
            Self::Ro(ArrRo::F32(v)) => v.len(),
            Self::Ro(ArrRo::F64(v)) => v.len(),
            Self::Ro(ArrRo::Bool(v)) => v.len(),
            Self::Rw(ArrRw::I32(v)) => v.len(),
            Self::Rw(ArrRw::U32(v)) => v.len(),
            Self::Rw(ArrRw::F32(v)) => v.len(),
            Self::Rw(ArrRw::F64(v)) => v.len(),
            Self::Rw(ArrRw::Bool(v)) => v.len(),
        };
        n as u32
    }

    #[inline(always)]
    fn get(&self, idx: u32, span: Span) -> Result<SVal, EvalError> {
        let i = idx as usize;
        let out = match self {
            Self::Ro(ArrRo::I32(v)) => v.get(i).copied().map(SVal::I32),
            Self::Ro(ArrRo::U32(v)) => v.get(i).copied().map(SVal::U32),
            Self::Ro(ArrRo::F32(v)) => v.get(i).copied().map(SVal::F32),
            Self::Ro(ArrRo::F64(v)) => v.get(i).copied().map(SVal::F64),
            Self::Ro(ArrRo::Bool(v)) => v.get(i).copied().map(SVal::Bool),
            Self::Rw(ArrRw::I32(v)) => v.get(i).copied().map(SVal::I32),
            Self::Rw(ArrRw::U32(v)) => v.get(i).copied().map(SVal::U32),
            Self::Rw(ArrRw::F32(v)) => v.get(i).copied().map(SVal::F32),
            Self::Rw(ArrRw::F64(v)) => v.get(i).copied().map(SVal::F64),
            Self::Rw(ArrRw::Bool(v)) => v.get(i).copied().map(SVal::Bool),
        };
        out.ok_or(EvalError::Trap {
            category: TrapCategory::IndexOutOfBounds,
            span,
        })
    }

    #[inline(always)]
    fn set(&mut self, idx: u32, val: SVal, span: Span) -> Result<(), EvalError> {
        let i = idx as usize;
        let ok = match (self, val) {
            (Self::Rw(ArrRw::I32(v)), SVal::I32(x)) => v.get_mut(i).map(|s| *s = x).is_some(),
            (Self::Rw(ArrRw::U32(v)), SVal::U32(x)) => v.get_mut(i).map(|s| *s = x).is_some(),
            (Self::Rw(ArrRw::F32(v)), SVal::F32(x)) => v.get_mut(i).map(|s| *s = x).is_some(),
            (Self::Rw(ArrRw::F64(v)), SVal::F64(x)) => v.get_mut(i).map(|s| *s = x).is_some(),
            (Self::Rw(ArrRw::Bool(v)), SVal::Bool(x)) => v.get_mut(i).map(|s| *s = x).is_some(),
            _ => return Err(EvalError::tool("INTERNAL_TYPE", "fast_for store mismatch")),
        };
        if ok {
            Ok(())
        } else {
            Err(EvalError::Trap {
                category: TrapCategory::IndexOutOfBounds,
                span,
            })
        }
    }
}

#[derive(Clone, Copy)]
enum EExpr {
    Const(SVal, u64),
    Var(u16),
    Len(u16),
    Index {
        arr: u16,
        idx: u32,
        span: Span,
    },
    Unary {
        op: UnaryOp,
        val: u32,
        op_span: Span,
    },
    Binary {
        op: BinaryOp,
        left: u32,
        right: u32,
        op_span: Span,
    },
    Logic {
        and: bool,
        left: u32,
        right: u32,
    },
    WrapAdd(u32, u32),
    WrapMul(u32, u32),
}

#[derive(Clone)]
enum EStmt {
    Assign {
        slot: u16,
        expr: u32,
    },
    Store {
        arr: u16,
        idx: u32,
        val: u32,
        span: Span,
    },
    If {
        cond: u32,
        yes: Range<usize>,
        no: Range<usize>,
    },
    Return {
        val: Option<u32>,
    },
    Break,
    Continue,
}

struct CompiledFor {
    exprs: Vec<EExpr>,
    stmts: Vec<EStmt>,
    root: Range<usize>,
    ind_slot: u16,
    outer_scalars: Vec<(String, u16)>,
    init_scalars: Vec<SVal>,
    arr_names: Vec<(String, bool)>,
}

struct Compiler<'a> {
    eval: &'a Evaluator<'a>,
    env: &'a Env,
    exprs: Vec<EExpr>,
    stmts: Vec<EStmt>,
    outer_map: HashMap<String, u16>,
    outer_scalars: Vec<(String, u16)>,
    init_scalars: Vec<SVal>,
    scopes: Vec<HashMap<String, u16>>,
    arr_map: HashMap<String, usize>,
    arr_names: Vec<(String, bool)>,
}

impl<'a> Compiler<'a> {
    fn resolve_scalar(&mut self, name: &str) -> Option<u16> {
        for sc in self.scopes.iter().rev() {
            if let Some(&slot) = sc.get(name) {
                return Some(slot);
            }
        }
        if let Some(&slot) = self.outer_map.get(name) {
            return Some(slot);
        }
        let val = self.env.slot(name).ok()?;
        let sv = SVal::from_value(val)?;
        let slot = u16::try_from(self.init_scalars.len()).ok()?;
        self.init_scalars.push(sv);
        self.outer_map.insert(name.to_owned(), slot);
        self.outer_scalars.push((name.to_owned(), slot));
        Some(slot)
    }

    fn resolve_array(&mut self, name: &str, write: bool) -> Option<u16> {
        // Must not be shadowed by an inner scalar binding.
        if self.scopes.iter().any(|sc| sc.contains_key(name)) {
            return None;
        }
        if let Some(&idx) = self.arr_map.get(name) {
            if write {
                self.arr_names[idx].1 = true;
            }
            return u16::try_from(idx).ok();
        }
        let val = self.env.slot(name).ok()?;
        if !matches!(
            val,
            Value::ArrayI32(_)
                | Value::ArrayU32(_)
                | Value::ArrayF32(_)
                | Value::ArrayF64(_)
                | Value::ArrayBool(_)
        ) {
            return None;
        }
        let idx = self.arr_names.len();
        self.arr_names.push((name.to_owned(), write));
        self.arr_map.insert(name.to_owned(), idx);
        u16::try_from(idx).ok()
    }

    fn alloc_local(&mut self, name: &str) -> Option<u16> {
        let slot = u16::try_from(self.init_scalars.len()).ok()?;
        self.init_scalars.push(SVal::Unit);
        self.scopes.last_mut()?.insert(name.to_owned(), slot);
        Some(slot)
    }

    fn push_expr(&mut self, e: EExpr) -> u32 {
        let id = self.exprs.len() as u32;
        self.exprs.push(e);
        id
    }

    fn compile_expr(&mut self, expr: &Expr) -> Option<(u32, u64)> {
        if let ExprKind::Group(inner) = &expr.kind {
            return self.compile_expr(inner);
        }
        match &expr.kind {
            ExprKind::Integer(raw) => {
                let v = self.eval.integer(raw, expr.span).ok()?;
                let sv = SVal::from_value(&v)?;
                Some((self.push_expr(EExpr::Const(sv, 1)), 1))
            }
            ExprKind::Float(raw) => {
                let v = super::floating::literal(raw, self.eval.types.get(&expr.span)).ok()?;
                let sv = SVal::from_value(&v)?;
                Some((self.push_expr(EExpr::Const(sv, 1)), 1))
            }
            ExprKind::Bool(b) => Some((self.push_expr(EExpr::Const(SVal::Bool(*b), 1)), 1)),
            ExprKind::Name(name) => {
                let slot = self.resolve_scalar(name)?;
                Some((self.push_expr(EExpr::Var(slot)), 1))
            }
            ExprKind::Unary {
                op: UnaryOp::Neg,
                value,
                op_span,
            } => {
                if let ExprKind::Integer(raw) = &value.kind {
                    let digits = raw.strip_suffix("i32").unwrap_or(raw);
                    let mag = digits.parse::<u64>().ok()?;
                    let signed = i64::try_from(mag).ok()?;
                    let res = i32::try_from(-signed).ok()?;
                    return Some((self.push_expr(EExpr::Const(SVal::I32(res), 2)), 2));
                }
                let (v, t) = self.compile_expr(value)?;
                Some((
                    self.push_expr(EExpr::Unary {
                        op: UnaryOp::Neg,
                        val: v,
                        op_span: *op_span,
                    }),
                    1 + t,
                ))
            }
            ExprKind::Unary {
                op: UnaryOp::Not,
                value,
                op_span,
            } => {
                let (v, t) = self.compile_expr(value)?;
                Some((
                    self.push_expr(EExpr::Unary {
                        op: UnaryOp::Not,
                        val: v,
                        op_span: *op_span,
                    }),
                    1 + t,
                ))
            }
            ExprKind::Binary {
                left,
                op,
                op_span,
                right,
            } => {
                let (l, tl) = self.compile_expr(left)?;
                let (r, tr) = self.compile_expr(right)?;
                let e = match op {
                    BinaryOp::And => EExpr::Logic {
                        and: true,
                        left: l,
                        right: r,
                    },
                    BinaryOp::Or => EExpr::Logic {
                        and: false,
                        left: l,
                        right: r,
                    },
                    _ => EExpr::Binary {
                        op: *op,
                        left: l,
                        right: r,
                        op_span: *op_span,
                    },
                };
                Some((self.push_expr(e), 1 + tl + tr))
            }
            ExprKind::Index { base, index } => {
                let ExprKind::Name(arr_name) = &base.kind else {
                    return None;
                };
                let arr = self.resolve_array(arr_name, false)?;
                let (idx, ti) = self.compile_expr(index)?;
                // 1 for Index expr + 1 for named_array base
                Some((
                    self.push_expr(EExpr::Index {
                        arr,
                        idx,
                        span: expr.span,
                    }),
                    2 + ti,
                ))
            }
            ExprKind::Call { name, args } => match (name.as_str(), args.as_slice()) {
                ("len", [arg]) => {
                    let ExprKind::Name(arr_name) = &arg.kind else {
                        return None;
                    };
                    let arr = self.resolve_array(arr_name, false)?;
                    // 1 for Call + 1 for named array arg
                    Some((self.push_expr(EExpr::Len(arr)), 2))
                }
                ("wrapping_add", [a, b]) => {
                    let (la, ta) = self.compile_expr(a)?;
                    let (lb, tb) = self.compile_expr(b)?;
                    Some((self.push_expr(EExpr::WrapAdd(la, lb)), 1 + ta + tb))
                }
                ("wrapping_mul", [a, b]) => {
                    let (la, ta) = self.compile_expr(a)?;
                    let (lb, tb) = self.compile_expr(b)?;
                    Some((self.push_expr(EExpr::WrapMul(la, lb)), 1 + ta + tb))
                }
                _ => None,
            },
            _ => None,
        }
    }

    fn compile_block(&mut self, block: &Block) -> Option<(Range<usize>, u64)> {
        self.scopes.push(HashMap::new());
        let mut compiled = Vec::with_capacity(block.statements.len());
        let mut max_ticks = 0u64;
        for stmt in &block.statements {
            max_ticks += 1; // statement charge
            match &stmt.kind {
                StmtKind::Binding { name, value, .. } => {
                    let (e, t) = self.compile_expr(value)?;
                    let slot = self.alloc_local(name)?;
                    max_ticks += t;
                    compiled.push(EStmt::Assign { slot, expr: e });
                }
                StmtKind::Assign { place, value } => {
                    let (v, tv) = self.compile_expr(value)?;
                    max_ticks += tv;
                    match place {
                        Place::Name(name, _) => {
                            let slot = self.resolve_scalar(name)?;
                            compiled.push(EStmt::Assign { slot, expr: v });
                        }
                        Place::Index { name, index, span } => {
                            let (idx, ti) = self.compile_expr(index)?;
                            let arr = self.resolve_array(name, true)?;
                            max_ticks += ti;
                            compiled.push(EStmt::Store {
                                arr,
                                idx,
                                val: v,
                                span: *span,
                            });
                        }
                    }
                }
                StmtKind::If {
                    condition,
                    then_block,
                    else_arm,
                } => {
                    let (cond, tc) = self.compile_expr(condition)?;
                    let (yes, ty) = self.compile_block(then_block)?;
                    let (no, tn) = match else_arm {
                        None => (0..0, 0),
                        Some(crate::front::ElseArm::Block(b)) => self.compile_block(b)?,
                        Some(crate::front::ElseArm::If(_)) => return None,
                    };
                    max_ticks += tc + ty.max(tn);
                    compiled.push(EStmt::If { cond, yes, no });
                }
                StmtKind::Return(expr) => {
                    let (val, tv) = match expr {
                        None => (None, 0),
                        Some(e) => {
                            // Owned return consumes from env; decline to keep affine transfer exact.
                            if let ExprKind::Name(n) = &e.kind
                                && self.arr_map.contains_key(n)
                            {
                                return None;
                            }
                            let (id, t) = self.compile_expr(e)?;
                            (Some(id), t)
                        }
                    };
                    max_ticks += tv;
                    compiled.push(EStmt::Return { val });
                }
                StmtKind::Break(0) => compiled.push(EStmt::Break),
                StmtKind::Continue(0) => compiled.push(EStmt::Continue),
                _ => return None,
            }
        }
        self.scopes.pop();
        let start = self.stmts.len();
        self.stmts.extend(compiled);
        Some((start..self.stmts.len(), max_ticks))
    }
}

#[inline(always)]
fn eval_expr(
    prog: &CompiledFor,
    id: u32,
    slots: &[SVal],
    arrs: &[ArrSlot<'_>],
    steps: &mut u64,
) -> Result<SVal, EvalError> {
    match prog.exprs[id as usize] {
        EExpr::Const(v, cost) => {
            *steps += cost;
            Ok(v)
        }
        EExpr::Var(s) => {
            *steps += 1;
            Ok(slots[s as usize])
        }
        EExpr::Len(a) => {
            *steps += 2;
            Ok(SVal::U32(arrs[a as usize].len()))
        }
        EExpr::Index { arr, idx, span } => {
            *steps += 2;
            let SVal::U32(i) = eval_expr(prog, idx, slots, arrs, steps)? else {
                return Err(EvalError::tool("INTERNAL_TYPE", "fast_for index type"));
            };
            arrs[arr as usize].get(i, span)
        }
        EExpr::Unary { op, val, op_span } => {
            *steps += 1;
            let v = eval_expr(prog, val, slots, arrs, steps)?;
            match (op, v) {
                (UnaryOp::Not, SVal::Bool(b)) => Ok(SVal::Bool(!b)),
                (UnaryOp::Neg, SVal::I32(x)) => {
                    x.checked_neg().map(SVal::I32).ok_or(EvalError::Trap {
                        category: TrapCategory::IntegerOverflow,
                        span: op_span,
                    })
                }
                (UnaryOp::Neg, SVal::F32(x)) => Ok(SVal::F32(x.negate())),
                (UnaryOp::Neg, SVal::F64(x)) => Ok(SVal::F64(x.negate())),
                _ => Err(EvalError::tool("INTERNAL_TYPE", "fast_for unary type")),
            }
        }
        EExpr::Logic { and, left, right } => {
            *steps += 1;
            let SVal::Bool(lv) = eval_expr(prog, left, slots, arrs, steps)? else {
                return Err(EvalError::tool("INTERNAL_TYPE", "fast_for logic type"));
            };
            if and && !lv {
                return Ok(SVal::Bool(false));
            }
            if !and && lv {
                return Ok(SVal::Bool(true));
            }
            eval_expr(prog, right, slots, arrs, steps)
        }
        EExpr::Binary {
            op,
            left,
            right,
            op_span,
        } => {
            *steps += 1;
            let lv = eval_expr(prog, left, slots, arrs, steps)?;
            let rv = eval_expr(prog, right, slots, arrs, steps)?;
            eval_bin(lv, op, rv, op_span)
        }
        EExpr::WrapAdd(l, r) => {
            *steps += 1;
            let SVal::U32(a) = eval_expr(prog, l, slots, arrs, steps)? else {
                return Err(EvalError::tool("INTERNAL_TYPE", "fast_for wrap_add"));
            };
            let SVal::U32(b) = eval_expr(prog, r, slots, arrs, steps)? else {
                return Err(EvalError::tool("INTERNAL_TYPE", "fast_for wrap_add"));
            };
            Ok(SVal::U32(a.wrapping_add(b)))
        }
        EExpr::WrapMul(l, r) => {
            *steps += 1;
            let SVal::U32(a) = eval_expr(prog, l, slots, arrs, steps)? else {
                return Err(EvalError::tool("INTERNAL_TYPE", "fast_for wrap_mul"));
            };
            let SVal::U32(b) = eval_expr(prog, r, slots, arrs, steps)? else {
                return Err(EvalError::tool("INTERNAL_TYPE", "fast_for wrap_mul"));
            };
            Ok(SVal::U32(a.wrapping_mul(b)))
        }
    }
}

#[inline(always)]
fn eval_bin(lv: SVal, op: BinaryOp, rv: SVal, span: Span) -> Result<SVal, EvalError> {
    let trap = |category| EvalError::Trap { category, span };
    let ov = || trap(TrapCategory::IntegerOverflow);
    let dz = || trap(TrapCategory::DivisionByZero);
    match (lv, rv) {
        (SVal::I32(a), SVal::I32(b)) => Ok(match op {
            BinaryOp::Add => SVal::I32(a.checked_add(b).ok_or_else(ov)?),
            BinaryOp::Sub => SVal::I32(a.checked_sub(b).ok_or_else(ov)?),
            BinaryOp::Mul => SVal::I32(a.checked_mul(b).ok_or_else(ov)?),
            BinaryOp::Div if b == 0 => return Err(dz()),
            BinaryOp::Div => SVal::I32(a.checked_div(b).ok_or_else(ov)?),
            BinaryOp::Rem if b == 0 => return Err(dz()),
            BinaryOp::Rem => SVal::I32(if a == i32::MIN && b == -1 { 0 } else { a % b }),
            BinaryOp::Eq => SVal::Bool(a == b),
            BinaryOp::Ne => SVal::Bool(a != b),
            BinaryOp::Lt => SVal::Bool(a < b),
            BinaryOp::Le => SVal::Bool(a <= b),
            BinaryOp::Gt => SVal::Bool(a > b),
            BinaryOp::Ge => SVal::Bool(a >= b),
            BinaryOp::And | BinaryOp::Or => unreachable!(),
        }),
        (SVal::U32(a), SVal::U32(b)) => Ok(match op {
            BinaryOp::Add => SVal::U32(a.checked_add(b).ok_or_else(ov)?),
            BinaryOp::Sub => SVal::U32(a.checked_sub(b).ok_or_else(ov)?),
            BinaryOp::Mul => SVal::U32(a.checked_mul(b).ok_or_else(ov)?),
            BinaryOp::Div if b == 0 => return Err(dz()),
            BinaryOp::Div => SVal::U32(a / b),
            BinaryOp::Rem if b == 0 => return Err(dz()),
            BinaryOp::Rem => SVal::U32(a % b),
            BinaryOp::Eq => SVal::Bool(a == b),
            BinaryOp::Ne => SVal::Bool(a != b),
            BinaryOp::Lt => SVal::Bool(a < b),
            BinaryOp::Le => SVal::Bool(a <= b),
            BinaryOp::Gt => SVal::Bool(a > b),
            BinaryOp::Ge => SVal::Bool(a >= b),
            BinaryOp::And | BinaryOp::Or => unreachable!(),
        }),
        (SVal::F32(_), SVal::F32(_)) | (SVal::F64(_), SVal::F64(_)) => {
            let v = super::binary(lv.to_value(), op, rv.to_value(), span)?;
            SVal::from_value(&v).ok_or_else(|| EvalError::tool("INTERNAL_TYPE", "fast_for float"))
        }
        (SVal::Bool(a), SVal::Bool(b)) => Ok(match op {
            BinaryOp::Eq => SVal::Bool(a == b),
            BinaryOp::Ne => SVal::Bool(a != b),
            _ => return Err(EvalError::tool("INTERNAL_TYPE", "fast_for bool op")),
        }),
        _ => Err(EvalError::tool("INTERNAL_TYPE", "fast_for binary mismatch")),
    }
}

enum StepFlow {
    Continue,
    Break,
    Next,
    Return(SVal),
}

#[inline(always)]
fn exec_stmts(
    prog: &CompiledFor,
    range: Range<usize>,
    slots: &mut [SVal],
    arrs: &mut [ArrSlot<'_>],
    steps: &mut u64,
) -> Result<StepFlow, EvalError> {
    for stmt in &prog.stmts[range] {
        *steps += 1;
        match stmt {
            EStmt::Assign { slot, expr } => {
                slots[*slot as usize] = eval_expr(prog, *expr, slots, arrs, steps)?;
            }
            EStmt::Store {
                arr,
                idx,
                val,
                span,
            } => {
                let v = eval_expr(prog, *val, slots, arrs, steps)?;
                let SVal::U32(i) = eval_expr(prog, *idx, slots, arrs, steps)? else {
                    return Err(EvalError::tool("INTERNAL_TYPE", "fast_for store idx"));
                };
                arrs[*arr as usize].set(i, v, *span)?;
            }
            EStmt::If { cond, yes, no } => {
                let SVal::Bool(b) = eval_expr(prog, *cond, slots, arrs, steps)? else {
                    return Err(EvalError::tool("INTERNAL_TYPE", "fast_for if cond"));
                };
                let branch = if b { yes.clone() } else { no.clone() };
                if !branch.is_empty() {
                    match exec_stmts(prog, branch, slots, arrs, steps)? {
                        StepFlow::Continue => {}
                        other => return Ok(other),
                    }
                }
            }
            EStmt::Return { val } => {
                let v = match val {
                    Some(e) => eval_expr(prog, *e, slots, arrs, steps)?,
                    None => SVal::Unit,
                };
                return Ok(StepFlow::Return(v));
            }
            EStmt::Break => return Ok(StepFlow::Break),
            EStmt::Continue => return Ok(StepFlow::Next),
        }
    }
    Ok(StepFlow::Continue)
}

pub(super) fn try_run_for(
    eval: &mut Evaluator<'_>,
    env: &mut Env,
    ind_name: &str,
    lo: u32,
    hi: u32,
    body: &Block,
) -> Option<Result<Flow, EvalError>> {
    if hi <= lo {
        return Some(Ok(Flow::Continue));
    }
    let trip_count = u64::from(hi - lo);
    if trip_count < 64 {
        return None;
    }

    let mut compiler = Compiler {
        eval,
        env,
        exprs: Vec::new(),
        stmts: Vec::new(),
        outer_map: HashMap::new(),
        outer_scalars: Vec::new(),
        init_scalars: Vec::new(),
        scopes: vec![HashMap::new()],
        arr_map: HashMap::new(),
        arr_names: Vec::new(),
    };
    let ind_slot = compiler.alloc_local(ind_name)?;
    let (root, body_max_ticks) = compiler.compile_block(body)?;
    // +1 per trip for the loop head `self.charge()?`
    let max_iter_ticks = 1u64.checked_add(body_max_ticks)?;
    let max_total_ticks = trip_count.checked_mul(max_iter_ticks)?;
    let rem_fuel = eval.fuel_limit.checked_sub(eval.steps_used)?;
    if max_total_ticks > rem_fuel {
        // Fuel could exhaust mid-loop: fall back to exact per-node checking in engine.rs.
        return None;
    }

    let prog = CompiledFor {
        exprs: compiler.exprs,
        stmts: compiler.stmts,
        root,
        ind_slot,
        outer_scalars: compiler.outer_scalars,
        init_scalars: compiler.init_scalars,
        arr_names: compiler.arr_names,
    };

    // Borrow every referenced array ONCE for the entire loop!
    let mut arrs: Vec<ArrSlot<'_>> = Vec::with_capacity(prog.arr_names.len());
    for (name, is_rw) in &prog.arr_names {
        let val = env.slot(name).ok()?;
        let slot = match (val, *is_rw) {
            (Value::ArrayI32(rc), false) => ArrSlot::Ro(ArrRo::I32(rc.try_borrow().ok()?)),
            (Value::ArrayU32(rc), false) => ArrSlot::Ro(ArrRo::U32(rc.try_borrow().ok()?)),
            (Value::ArrayF32(rc), false) => ArrSlot::Ro(ArrRo::F32(rc.try_borrow().ok()?)),
            (Value::ArrayF64(rc), false) => ArrSlot::Ro(ArrRo::F64(rc.try_borrow().ok()?)),
            (Value::ArrayBool(rc), false) => ArrSlot::Ro(ArrRo::Bool(rc.try_borrow().ok()?)),
            (Value::ArrayI32(rc), true) => ArrSlot::Rw(ArrRw::I32(rc.try_borrow_mut().ok()?)),
            (Value::ArrayU32(rc), true) => ArrSlot::Rw(ArrRw::U32(rc.try_borrow_mut().ok()?)),
            (Value::ArrayF32(rc), true) => ArrSlot::Rw(ArrRw::F32(rc.try_borrow_mut().ok()?)),
            (Value::ArrayF64(rc), true) => ArrSlot::Rw(ArrRw::F64(rc.try_borrow_mut().ok()?)),
            (Value::ArrayBool(rc), true) => ArrSlot::Rw(ArrRw::Bool(rc.try_borrow_mut().ok()?)),
            _ => return None,
        };
        arrs.push(slot);
    }

    let mut slots = prog.init_scalars.clone();
    let mut steps = eval.steps_used;
    let ind = prog.ind_slot as usize;
    let root = prog.root.clone();
    let mut flow = Flow::Continue;
    let mut err: Option<EvalError> = None;

    for i in lo..hi {
        steps += 1;
        slots[ind] = SVal::U32(i);
        match exec_stmts(&prog, root.clone(), &mut slots, &mut arrs, &mut steps) {
            Ok(StepFlow::Continue | StepFlow::Next) => {}
            Ok(StepFlow::Break) => break,
            Ok(StepFlow::Return(v)) => {
                flow = Flow::Return(v.to_value());
                break;
            }
            Err(e) => {
                err = Some(e);
                break;
            }
        }
    }
    drop(arrs);

    eval.steps_used = steps;
    if let Some(e) = err {
        return Some(Err(e));
    }
    for (name, slot) in &prog.outer_scalars {
        if let Err(e) = env.set(name, slots[*slot as usize].to_value()) {
            return Some(Err(e));
        }
    }
    Some(Ok(flow))
}
