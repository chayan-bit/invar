//! Fast flat-register compiled executor for certified normal-form loops.
//!
//! Compiles a certified loop's `Stmt`/`Expr` tree once into contiguous `Vec`
//! arenas indexed by integer slot/array IDs so execution runs with zero
//! `HashMap` lookups, zero `String` clones, zero `Rc`/`RefCell` borrows inside
//! the loop, and zero 1M-element `Vec<Val>` / `Vec<LaneOut>` allocations.
//! Delegates large loops with `workers > 1` to [`super::fast_par`].

use std::{collections::HashMap, ops::Range};

use super::{
    Machine, Mutation, Stop, fast_par,
    interp::Frame,
    lanes::{Pending, check_entry_pub},
    value::{Array, Elems, Val, array_id},
};
use crate::{
    eval::TrapCategory,
    front::{BinaryOp, Span, UnaryOp},
    general_net::{
        normal_form::{ArrayLaw, Guard, LoopForm, LoopNode, Rep, Ring},
        regions::{
            Counting,
            tree::{Expr, Loop, LoopKind, Stmt},
        },
    },
    numeric_contract::F32Bits,
};

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum FVal {
    I32(i32),
    U32(u32),
    F32(F32Bits),
    Bool(bool),
    Unit,
}

impl FVal {
    pub(super) fn from_val(v: &Val) -> Option<Self> {
        match v {
            Val::I32(x) => Some(Self::I32(*x)),
            Val::U32(x) => Some(Self::U32(*x)),
            Val::F32(x) => Some(Self::F32(*x)),
            Val::Bool(x) => Some(Self::Bool(*x)),
            Val::Unit => Some(Self::Unit),
            Val::Arr(_) | Val::Sym(_) => None,
        }
    }

    pub(super) fn to_val(self) -> Val {
        match self {
            Self::I32(x) => Val::I32(x),
            Self::U32(x) => Val::U32(x),
            Self::F32(x) => Val::F32(x),
            Self::Bool(x) => Val::Bool(x),
            Self::Unit => Val::Unit,
        }
    }
}

#[derive(Clone, Debug)]
pub(super) enum FStop {
    Trap(TrapCategory, Span),
    Return(FVal),
    Tool(&'static str, String),
}

impl FStop {
    pub(super) fn from_stop(stop: Stop) -> Self {
        match stop {
            Stop::Trap(c, s) => Self::Trap(c, s),
            Stop::Return(v) => match FVal::from_val(&v) {
                Some(fv) => Self::Return(fv),
                None => Self::Tool("MIR_INVALID", "non-scalar return in fast loop".to_owned()),
            },
            Stop::Tool(c, m) => Self::Tool(c, m),
            other => Self::Tool("MIR_INVALID", format!("unexpected stop {other:?}")),
        }
    }

    pub(super) fn into_stop(self) -> Stop {
        match self {
            Self::Trap(c, s) => Stop::Trap(c, s),
            Self::Return(v) => Stop::Return(v.to_val()),
            Self::Tool(c, m) => Stop::Tool(c, m),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) enum LaneRange {
    U32 { lo: u32, hi: u32 },
    I32 { lo: i32, hi: i32 },
}

impl LaneRange {
    pub(super) fn len(self) -> usize {
        match self {
            Self::U32 { lo, hi } => hi.saturating_sub(lo) as usize,
            Self::I32 { lo, hi } => (i64::from(hi) - i64::from(lo)).max(0) as usize,
        }
    }

    #[inline(always)]
    pub(super) fn at(self, k: usize) -> FVal {
        match self {
            Self::U32 { lo, .. } => FVal::U32(lo + k as u32),
            Self::I32 { lo, .. } => FVal::I32((i64::from(lo) + k as i64) as i32),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) enum FExpr {
    Const(FVal),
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
        span: Span,
    },
    Binary {
        op: BinaryOp,
        left: u32,
        right: u32,
        span: Span,
    },
    Logic {
        and: bool,
        left: u32,
        right: u32,
    },
    WrapAdd(u32, u32),
    WrapMul(u32, u32),
    Fma(u32, u32, u32),
    F32FromI32(u32),
    F32FromU32(u32),
}

#[derive(Clone, Debug)]
pub(super) enum FStmt {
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
    Eval(u32),
    If {
        cond: u32,
        yes: Range<usize>,
        no: Range<usize>,
    },
    Return {
        val: Option<u32>,
    },
}

pub(super) trait ArrSource {
    fn arr_len(&self, arr: u16) -> usize;
    fn arr_get(&self, arr: u16, i: usize, span: Span) -> Result<FVal, Stop>;
}

#[derive(Clone, Copy)]
pub(super) enum ReadArr<'a> {
    I32(&'a [i32]),
    U32(&'a [u32]),
    F32(&'a [F32Bits]),
}

impl<'a> ReadArr<'a> {
    pub(super) fn from_elems(e: &'a Elems) -> Self {
        match e {
            Elems::I32(v) => Self::I32(v),
            Elems::U32(v) => Self::U32(v),
            Elems::F32(v) => Self::F32(v),
        }
    }

    #[inline(always)]
    pub(super) fn len(self) -> usize {
        match self {
            Self::I32(v) => v.len(),
            Self::U32(v) => v.len(),
            Self::F32(v) => v.len(),
        }
    }

    #[inline(always)]
    pub(super) fn get(self, i: usize, span: Span) -> Result<FVal, Stop> {
        match self {
            Self::I32(v) => v.get(i).copied().map(FVal::I32),
            Self::U32(v) => v.get(i).copied().map(FVal::U32),
            Self::F32(v) => v.get(i).copied().map(FVal::F32),
        }
        .ok_or(Stop::Trap(TrapCategory::IndexOutOfBounds, span))
    }
}

impl ArrSource for [ReadArr<'_>] {
    #[inline(always)]
    fn arr_len(&self, arr: u16) -> usize {
        self[arr as usize].len()
    }
    #[inline(always)]
    fn arr_get(&self, arr: u16, i: usize, span: Span) -> Result<FVal, Stop> {
        self[arr as usize].get(i, span)
    }
}

enum SlotArr<'a> {
    Ro(ReadArr<'a>),
    Rw(&'a mut Elems),
}

impl SlotArr<'_> {
    #[inline(always)]
    fn set(&mut self, i: usize, val: FVal, span: Span) -> Result<(), Stop> {
        let Self::Rw(e) = self else {
            return Err(Stop::internal("write to read-only array"));
        };
        let ok = match (e, val) {
            (Elems::I32(v), FVal::I32(x)) => v.get_mut(i).map(|s| *s = x),
            (Elems::U32(v), FVal::U32(x)) => v.get_mut(i).map(|s| *s = x),
            (Elems::F32(v), FVal::F32(x)) => v.get_mut(i).map(|s| *s = x),
            _ => return Err(Stop::internal("array store type")),
        };
        ok.ok_or(Stop::Trap(TrapCategory::IndexOutOfBounds, span))
    }
}

impl ArrSource for [SlotArr<'_>] {
    #[inline(always)]
    fn arr_len(&self, arr: u16) -> usize {
        match &self[arr as usize] {
            SlotArr::Ro(r) => r.len(),
            SlotArr::Rw(e) => e.len(),
        }
    }
    #[inline(always)]
    fn arr_get(&self, arr: u16, i: usize, span: Span) -> Result<FVal, Stop> {
        match &self[arr as usize] {
            SlotArr::Ro(r) => r.get(i, span),
            SlotArr::Rw(e) => ReadArr::from_elems(e).get(i, span),
        }
    }
}

pub(super) struct FProg {
    pub(super) exprs: Vec<FExpr>,
    pub(super) stmts: Vec<FStmt>,
    pub(super) root: Range<usize>,
    pub(super) ind_slot: u16,
    pub(super) init_scalars: Vec<FVal>,
    pub(super) slot_map: HashMap<String, u16>,
    pub(super) array_ids: Vec<usize>,
    pub(super) arr_name_to_idx: HashMap<String, u16>,
    pub(super) written_arrs: Vec<bool>,
    pub(super) has_return: bool,
    pub(super) has_store: bool,
}

struct Compiler<'a> {
    frame: &'a Frame,
    exprs: Vec<FExpr>,
    stmts: Vec<FStmt>,
    init_scalars: Vec<FVal>,
    slot_map: HashMap<String, u16>,
    array_ids: Vec<usize>,
    arr_id_to_idx: HashMap<usize, u16>,
    arr_name_to_idx: HashMap<String, u16>,
    written_arrs: Vec<bool>,
    has_return: bool,
    has_store: bool,
}

impl<'a> Compiler<'a> {
    fn slot(&mut self, name: &str) -> Option<u16> {
        if let Some(&idx) = self.slot_map.get(name) {
            return Some(idx);
        }
        let init = match self.frame.vars.get(name) {
            Some(v) => FVal::from_val(v)?,
            None => FVal::Unit,
        };
        let idx = u16::try_from(self.init_scalars.len()).ok()?;
        self.init_scalars.push(init);
        self.slot_map.insert(name.to_owned(), idx);
        Some(idx)
    }

    fn arr(&mut self, name: &str) -> Option<u16> {
        if let Some(&idx) = self.arr_name_to_idx.get(name) {
            return Some(idx);
        }
        let arr = self.frame.vars.get(name)?.array().ok()?;
        let id = array_id(arr);
        let idx = if let Some(&existing) = self.arr_id_to_idx.get(&id) {
            existing
        } else {
            let next = u16::try_from(self.array_ids.len()).ok()?;
            self.array_ids.push(id);
            self.written_arrs.push(false);
            self.arr_id_to_idx.insert(id, next);
            next
        };
        self.arr_name_to_idx.insert(name.to_owned(), idx);
        Some(idx)
    }

    fn compile_expr(&mut self, expr: &Expr) -> Option<u32> {
        let fexpr = match expr {
            Expr::I32(x) => FExpr::Const(FVal::I32(*x)),
            Expr::U32(x) => FExpr::Const(FVal::U32(*x)),
            Expr::F32(x) => FExpr::Const(FVal::F32(*x)),
            Expr::Bool(x) => FExpr::Const(FVal::Bool(*x)),
            Expr::Local(name) => FExpr::Var(self.slot(name)?),
            Expr::Len(name) => FExpr::Len(self.arr(name)?),
            Expr::Index { array, index, span } => {
                let a = self.arr(array)?;
                let idx = self.compile_expr(index)?;
                FExpr::Index {
                    arr: a,
                    idx,
                    span: *span,
                }
            }
            Expr::Unary { op, value, span } => FExpr::Unary {
                op: *op,
                val: self.compile_expr(value)?,
                span: *span,
            },
            Expr::Binary {
                op,
                left,
                right,
                span,
            } => FExpr::Binary {
                op: *op,
                left: self.compile_expr(left)?,
                right: self.compile_expr(right)?,
                span: *span,
            },
            Expr::Logic { and, left, right } => FExpr::Logic {
                and: *and,
                left: self.compile_expr(left)?,
                right: self.compile_expr(right)?,
            },
            Expr::Call { name, args, .. } => match (name.as_str(), args.as_slice()) {
                ("wrapping_add", [a, b]) => {
                    FExpr::WrapAdd(self.compile_expr(a)?, self.compile_expr(b)?)
                }
                ("wrapping_mul", [a, b]) => {
                    FExpr::WrapMul(self.compile_expr(a)?, self.compile_expr(b)?)
                }
                ("fma", [a, b, c]) => FExpr::Fma(
                    self.compile_expr(a)?,
                    self.compile_expr(b)?,
                    self.compile_expr(c)?,
                ),
                ("f32_from_i32", [a]) => FExpr::F32FromI32(self.compile_expr(a)?),
                ("f32_from_u32", [a]) => FExpr::F32FromU32(self.compile_expr(a)?),
                _ => return None,
            },
            Expr::Owner { .. } | Expr::Move(_) | Expr::ArrayLit { .. } => return None,
        };
        let id = u32::try_from(self.exprs.len()).ok()?;
        self.exprs.push(fexpr);
        Some(id)
    }

    fn compile_block(&mut self, body: &[Stmt]) -> Option<Range<usize>> {
        let mut compiled = Vec::with_capacity(body.len());
        for stmt in body {
            let fstmt = match stmt {
                Stmt::Let { name, value } | Stmt::Assign { name, value } => FStmt::Assign {
                    expr: self.compile_expr(value)?,
                    slot: self.slot(name)?,
                },
                Stmt::Store {
                    array,
                    index,
                    value,
                    span,
                } => {
                    let a = self.arr(array)?;
                    self.written_arrs[a as usize] = true;
                    let val = self.compile_expr(value)?;
                    let idx = self.compile_expr(index)?;
                    self.has_store = true;
                    FStmt::Store {
                        arr: a,
                        idx,
                        val,
                        span: *span,
                    }
                }
                Stmt::Eval(e) => FStmt::Eval(self.compile_expr(e)?),
                Stmt::If { cond, yes, no } => FStmt::If {
                    cond: self.compile_expr(cond)?,
                    yes: self.compile_block(yes)?,
                    no: self.compile_block(no)?,
                },
                Stmt::Return { value, .. } => {
                    self.has_return = true;
                    FStmt::Return {
                        val: match value {
                            Some(e) => Some(self.compile_expr(e)?),
                            None => None,
                        },
                    }
                }
                Stmt::Loop(_) => return None,
            };
            compiled.push(fstmt);
        }
        let start = self.stmts.len();
        self.stmts.extend(compiled);
        Some(start..self.stmts.len())
    }
}

pub(super) use super::fast_eval::{eval_binary, eval_expr, eval_unary};

#[inline(always)]
fn exec_block_rw(
    prog: &FProg,
    range: Range<usize>,
    slots: &mut [FVal],
    arrs: &mut [SlotArr<'_>],
    steps: &mut u64,
    step_limit: u64,
) -> Result<(), Stop> {
    for stmt in &prog.stmts[range] {
        *steps += 1;
        if *steps > step_limit {
            return Err(Stop::tool("step limit"));
        }
        match stmt {
            FStmt::Assign { slot, expr } => {
                slots[*slot as usize] = eval_expr(prog, *expr, slots, arrs)?;
            }
            FStmt::Store {
                arr,
                idx,
                val,
                span,
            } => {
                let v = eval_expr(prog, *val, slots, arrs)?;
                let FVal::U32(i) = eval_expr(prog, *idx, slots, arrs)? else {
                    return Err(Stop::internal("store index type"));
                };
                arrs[*arr as usize].set(i as usize, v, *span)?;
            }
            FStmt::Eval(e) => {
                let _ = eval_expr(prog, *e, slots, arrs)?;
            }
            FStmt::If { cond, yes, no } => {
                let FVal::Bool(b) = eval_expr(prog, *cond, slots, arrs)? else {
                    return Err(Stop::internal("if condition type"));
                };
                let branch = if b { yes.clone() } else { no.clone() };
                if !branch.is_empty() {
                    exec_block_rw(prog, branch, slots, arrs, steps, step_limit)?;
                }
            }
            FStmt::Return { val, .. } => {
                let v = match val {
                    Some(e) => eval_expr(prog, *e, slots, arrs)?.to_val(),
                    None => Val::Unit,
                };
                return Err(Stop::Return(v));
            }
        }
    }
    Ok(())
}

pub(super) fn run_serial_fast(
    prog: &FProg,
    range: LaneRange,
    arrays: &[Array],
    steps: &mut u64,
    step_limit: u64,
) -> Result<Vec<FVal>, Stop> {
    let mut slots = prog.init_scalars.clone();
    let mut ro_guards = Vec::new();
    let mut rw_guards = Vec::new();
    let mut tags = Vec::with_capacity(arrays.len());
    for (i, arr) in arrays.iter().enumerate() {
        if prog.written_arrs[i] {
            rw_guards.push(arr.borrow_mut());
            tags.push((true, rw_guards.len() - 1));
        } else {
            ro_guards.push(arr.borrow());
            tags.push((false, ro_guards.len() - 1));
        }
    }
    let mut rw_refs: Vec<Option<&mut Elems>> =
        rw_guards.iter_mut().map(|g| Some(&mut **g)).collect();
    let mut slot_arrs = Vec::with_capacity(arrays.len());
    for (is_rw, idx) in tags {
        if is_rw {
            slot_arrs.push(SlotArr::Rw(
                rw_refs[idx].take().ok_or_else(|| Stop::internal("rw"))?,
            ));
        } else {
            slot_arrs.push(SlotArr::Ro(ReadArr::from_elems(&ro_guards[idx])));
        }
    }
    let count = range.len();
    let ind = prog.ind_slot as usize;
    let root = prog.root.clone();
    for k in 0..count {
        slots[ind] = range.at(k);
        exec_block_rw(
            prog,
            root.clone(),
            &mut slots,
            &mut slot_arrs,
            steps,
            step_limit,
        )?;
    }
    Ok(slots)
}

fn eligible(form: &LoopForm, node: &LoopNode) -> bool {
    if node
        .arrays
        .iter()
        .any(|(_, law)| matches!(law, ArrayLaw::Monotone { .. }))
    {
        return false;
    }
    for cert in &form.certificates {
        if matches!(
            cert.rep,
            Some(
                Rep::Affine(Ring::Residue { .. })
                    | Rep::Matrix {
                        ring: Ring::Residue { .. },
                        ..
                    }
                    | Rep::Lifted(_)
            )
        ) {
            return false;
        }
        for guard in &cert.guards {
            if matches!(
                guard,
                Guard::NonNegativeCoefficients(_)
                    | Guard::TableRange { .. }
                    | Guard::NoOverflowCombine
                    | Guard::StateTable { .. }
                    | Guard::ReducedSeed(_)
            ) {
                return false;
            }
        }
    }
    true
}

pub(super) fn try_run(
    machine: &mut Machine<'_>,
    frame: &mut Frame,
    inner: &Loop,
    form: &LoopForm,
    node: &LoopNode,
    pending: Option<&Pending>,
) -> Option<Result<(), Stop>> {
    if machine.mutation != Mutation::None || pending.is_some() || node.fused_with.is_some() {
        return None;
    }
    if !eligible(form, node) {
        return None;
    }
    let (body, induction, range, final_induction) = match (&inner.kind, &node.counting) {
        (LoopKind::For { var, lo, hi }, _) => {
            let lo_v = match machine.eval(frame, lo) {
                Ok(Val::U32(v)) => v,
                Ok(_) => return None,
                Err(e) => return Some(Err(e)),
            };
            let hi_v = match machine.eval(frame, hi) {
                Ok(Val::U32(v)) => v,
                Ok(_) => return None,
                Err(e) => return Some(Err(e)),
            };
            (
                inner.body.as_slice(),
                var.as_str(),
                LaneRange::U32 { lo: lo_v, hi: hi_v },
                None,
            )
        }
        (
            LoopKind::While {
                cond: Expr::Binary { right, .. },
            },
            Counting::CountedWhile { induction },
        ) => {
            let start = match frame.get(induction) {
                Ok(v) => v,
                Err(e) => return Some(Err(e)),
            };
            let bound = match machine.eval(frame, right) {
                Ok(v) => v,
                Err(e) => return Some(Err(e)),
            };
            let range = match (&start, &bound) {
                (Val::I32(a), Val::I32(b)) => LaneRange::I32 { lo: *a, hi: *b },
                (Val::U32(a), Val::U32(b)) => LaneRange::U32 { lo: *a, hi: *b },
                _ => return None,
            };
            let body = inner.body.split_last()?.1;
            (
                body,
                induction.as_str(),
                range,
                (range.len() > 0).then_some(bound),
            )
        }
        _ => return None,
    };

    if let Err(e) = machine.charge(range.len() as u64) {
        return Some(Err(e));
    }
    if machine.guards_on() {
        for certificate in &form.certificates {
            for guard in &certificate.guards {
                if let Err(e) = check_entry_pub(frame, guard, certificate.rep.as_ref()) {
                    return Some(Err(e));
                }
            }
        }
    }
    if range.len() == 0 {
        return Some(Ok(()));
    }

    let mut compiler = Compiler {
        frame,
        exprs: Vec::new(),
        stmts: Vec::new(),
        init_scalars: Vec::new(),
        slot_map: HashMap::new(),
        array_ids: Vec::new(),
        arr_id_to_idx: HashMap::new(),
        arr_name_to_idx: HashMap::new(),
        written_arrs: Vec::new(),
        has_return: false,
        has_store: false,
    };
    let ind_slot = compiler.slot(induction)?;
    for c in &node.carried {
        compiler.slot(&c.var)?;
        if let Rep::Matrix { vars, .. } = &c.rep {
            for v in vars {
                compiler.slot(v)?;
            }
        }
        if let Rep::Select { companions, .. } = &c.rep {
            for v in companions {
                compiler.slot(v)?;
            }
        }
    }
    let root = compiler.compile_block(body)?;
    let prog = FProg {
        exprs: compiler.exprs,
        stmts: compiler.stmts,
        root,
        ind_slot,
        init_scalars: compiler.init_scalars,
        slot_map: compiler.slot_map,
        array_ids: compiler.array_ids,
        arr_name_to_idx: compiler.arr_name_to_idx,
        written_arrs: compiler.written_arrs,
        has_return: compiler.has_return,
        has_store: compiler.has_store,
    };

    let mut arrays: Vec<Option<Array>> = vec![None; prog.array_ids.len()];
    for (name, &idx) in &prog.arr_name_to_idx {
        if arrays[idx as usize].is_none() {
            arrays[idx as usize] = frame.vars.get(name).and_then(|v| v.array().ok()).cloned();
        }
    }
    let arrays: Vec<Array> = arrays.into_iter().collect::<Option<Vec<_>>>()?;

    let step_limit = machine.step_limit;
    let mut steps = machine.steps;
    let res = if let Some(r) = super::fast_kernels::try_run_kernel(
        &prog,
        range,
        &arrays,
        machine.workers,
        &mut steps,
        step_limit,
    ) {
        r
    } else if machine.workers > 1 && range.len() >= 8192 {
        match fast_par::try_run_parallel(
            &prog,
            range,
            &arrays,
            node,
            machine.workers,
            &mut steps,
            step_limit,
        ) {
            Some(r) => r,
            None => run_serial_fast(&prog, range, &arrays, &mut steps, step_limit),
        }
    } else {
        run_serial_fast(&prog, range, &arrays, &mut steps, step_limit)
    };
    machine.steps = steps;
    machine.receipt.lanes += range.len() as u64;

    match res {
        Ok(final_slots) => {
            for c in &node.carried {
                let mut names = vec![c.var.as_str()];
                if let Rep::Matrix { vars, .. } = &c.rep {
                    names.extend(vars.iter().map(String::as_str));
                }
                if let Rep::Select { companions, .. } = &c.rep {
                    names.extend(companions.iter().map(String::as_str));
                }
                for name in names {
                    if let Some(&slot) = prog.slot_map.get(name) {
                        frame
                            .vars
                            .insert(name.to_owned(), final_slots[slot as usize].to_val());
                    }
                }
            }
            if let Some(bound) = final_induction {
                frame.vars.insert(induction.to_owned(), bound);
            }
            Some(Ok(()))
        }
        Err(e) => Some(Err(e)),
    }
}
