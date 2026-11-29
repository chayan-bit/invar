//! Fast dense-slot bytecode VM for verified MIR functions.
//! Preserves exact trap order, fuel prefixes, affine moves, cleanup traces,
//! and provider/reducer/selector hooks while eliminating HashMap lookups,
//! per-jump Vec allocations, per-read Rc clones, and redundant per-op tick checks.

use std::collections::HashMap;
use std::hash::BuildHasherDefault;

use super::*;
use crate::mir_eval::frame::NameHasher;

type NameMap<V> = HashMap<String, V, BuildHasherDefault<NameHasher>>;

#[derive(Clone, Copy)]
pub(super) enum CmpKind {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

#[derive(Clone, Copy)]
pub(super) enum ArithKind {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
}

pub(super) enum FastOp {
    TickN(u64),
    ConstI32(usize, i32),
    ConstU32(usize, u32),
    ConstF32(usize, crate::numeric_contract::F32Bits),
    ConstF64(usize, crate::numeric_contract::F64Bits),
    ConstBool(usize, bool),
    ReadLocal(usize, usize),
    StoreScalarLocal(usize, usize),
    StoreOwnedLocal(usize, usize),
    ArrayRefLocal(usize, usize),
    LenLocal(usize, usize),
    IndexLocal {
        dst: usize,
        slot: usize,
        idx: usize,
        span: Span,
    },
    IndexVal {
        dst: usize,
        arr: usize,
        idx: usize,
        span: Span,
    },
    StoreIndexLocal {
        slot: usize,
        idx: usize,
        val: usize,
        span: Span,
    },
    Arith {
        dst: usize,
        op: ArithKind,
        left: usize,
        right: usize,
        span: Span,
    },
    Cmp {
        dst: usize,
        op: CmpKind,
        left: usize,
        right: usize,
    },
    NotBool(usize, usize),
    WrapU32 {
        dst: usize,
        mul: bool,
        left: usize,
        right: usize,
    },
    ForNext {
        dst: usize,
        src: usize,
    },
    BindLocal(usize, usize),
    Neg {
        dst: usize,
        src: usize,
        span: Span,
    },
    DropScalars(Vec<usize>),
    DropLocals(Vec<usize>),
    Slow(usize),
}

pub(super) enum FastTerm {
    Goto {
        target: usize,
        src_args: Vec<usize>,
        dst_params: Vec<usize>,
    },
    Branch {
        condition: usize,
        yes: usize,
        no: usize,
        span: Span,
        /// If `condition` is `Binary(Lt, left, _)` in this block, cache `left`
        /// so `i != 0` skips `live_loop` in 1 array lookup!
        loop_iv: Option<usize>,
    },
    Return {
        value: Option<usize>,
        cleanup: Vec<usize>,
    },
}

pub(super) struct CompiledBlock {
    pub(super) ops: Vec<FastOp>,
    pub(super) term: FastTerm,
}

pub(super) struct CompiledFn {
    pub(super) slot_names: Vec<String>,
    pub(super) slot_owned_default: Vec<bool>,
    pub(super) param_slots: Vec<(usize, bool)>,
    pub(super) max_val: usize,
    pub(super) blocks: Vec<CompiledBlock>,
    pub(super) fast_loops: Vec<Option<super::fast_loop::FastLoop>>,
}

fn is_scalar_type(ty: &Type) -> bool {
    matches!(
        ty,
        Type::I32 | Type::U32 | Type::F32 | Type::F64 | Type::Bool | Type::Unit
    )
}

fn is_pure_no_trap(op: &Operation) -> bool {
    match op {
        Operation::Tick
        | Operation::I32(_)
        | Operation::U32(_)
        | Operation::F32(_)
        | Operation::F64(_)
        | Operation::Bool(_)
        | Operation::Read(_)
        | Operation::Move(_)
        | Operation::ArrayRef { .. }
        | Operation::RecordRef { .. }
        | Operation::Bind { .. } => true,
        Operation::Unary { op, .. } => matches!(op, UnaryOp::Not),
        Operation::Binary { op, .. } => matches!(
            op,
            BinaryOp::Eq | BinaryOp::Ne | BinaryOp::Lt | BinaryOp::Le | BinaryOp::Gt | BinaryOp::Ge
        ),
        _ => false,
    }
}

fn intern_slot(
    name: &str,
    map: &mut NameMap<usize>,
    names: &mut Vec<String>,
    owned_defaults: &mut Vec<bool>,
    function: &Function,
) -> usize {
    if let Some(&id) = map.get(name) {
        return id;
    }
    let id = names.len();
    map.insert(name.to_owned(), id);
    names.push(name.to_owned());
    let owned = function
        .locals
        .get(name)
        .map(|l| !matches!(l.mode, Some(Mode::Read | Mode::Mut)))
        .unwrap_or(true);
    owned_defaults.push(owned);
    id
}

pub(super) fn compile_function(function: &Function) -> CompiledFn {
    let mut map: NameMap<usize> = NameMap::default();
    let mut slot_names = Vec::new();
    let mut slot_owned_default = Vec::new();

    for name in &function.declaration_order {
        intern_slot(
            name,
            &mut map,
            &mut slot_names,
            &mut slot_owned_default,
            function,
        );
    }
    for param in &function.params {
        intern_slot(
            &param.name,
            &mut map,
            &mut slot_names,
            &mut slot_owned_default,
            function,
        );
    }
    for name in function.locals.keys() {
        intern_slot(
            name,
            &mut map,
            &mut slot_names,
            &mut slot_owned_default,
            function,
        );
    }

    let mut max_val = 0usize;
    let mut val_uses: HashMap<usize, usize, BuildHasherDefault<NameHasher>> = HashMap::default();
    let count_use = |id: usize,
                     uses: &mut HashMap<usize, usize, BuildHasherDefault<NameHasher>>,
                     max_val: &mut usize| {
        *max_val = (*max_val).max(id);
        *uses.entry(id).or_insert(0) += 1;
    };

    for block in &function.blocks {
        for &(id, _) in &block.params {
            max_val = max_val.max(id);
        }
        for inst in &block.instructions {
            if let Some((id, _)) = inst.output {
                max_val = max_val.max(id);
            }
            match &inst.kind {
                Operation::Read(n)
                | Operation::Move(n)
                | Operation::MoveField { name: n, .. }
                | Operation::ArrayRef { name: n, .. }
                | Operation::RecordRef { name: n, .. }
                | Operation::Length(n) => {
                    intern_slot(
                        n,
                        &mut map,
                        &mut slot_names,
                        &mut slot_owned_default,
                        function,
                    );
                }
                Operation::Bind { name: n, value } | Operation::Store { name: n, value } => {
                    intern_slot(
                        n,
                        &mut map,
                        &mut slot_names,
                        &mut slot_owned_default,
                        function,
                    );
                    count_use(*value, &mut val_uses, &mut max_val);
                }
                Operation::StoreIndex {
                    name: n,
                    index,
                    value,
                } => {
                    intern_slot(
                        n,
                        &mut map,
                        &mut slot_names,
                        &mut slot_owned_default,
                        function,
                    );
                    count_use(*index, &mut val_uses, &mut max_val);
                    count_use(*value, &mut val_uses, &mut max_val);
                }
                Operation::Drop(ns) => {
                    for n in ns {
                        intern_slot(
                            n,
                            &mut map,
                            &mut slot_names,
                            &mut slot_owned_default,
                            function,
                        );
                    }
                }
                Operation::Unary { value: operand, .. }
                | Operation::ForNext(operand)
                | Operation::VariantTag(operand)
                | Operation::DropValue(operand)
                | Operation::VariantPayload { value: operand, .. }
                | Operation::VariantTakePayload { value: operand, .. }
                | Operation::Field {
                    record: operand, ..
                }
                | Operation::PairGet { pair: operand, .. } => {
                    count_use(*operand, &mut val_uses, &mut max_val);
                }
                Operation::Binary { left, right, .. }
                | Operation::Index {
                    array: left,
                    index: right,
                }
                | Operation::Pair(left, right) => {
                    count_use(*left, &mut val_uses, &mut max_val);
                    count_use(*right, &mut val_uses, &mut max_val);
                }
                Operation::Array(items) | Operation::Call { args: items, .. } => {
                    for id in items {
                        count_use(*id, &mut val_uses, &mut max_val);
                    }
                }
                Operation::Record { fields, .. } => {
                    for (_, id) in fields {
                        count_use(*id, &mut val_uses, &mut max_val);
                    }
                }
                Operation::Variant { payload, .. } => {
                    if let Some(id) = payload {
                        count_use(*id, &mut val_uses, &mut max_val);
                    }
                }
                Operation::Tick
                | Operation::I32(_)
                | Operation::U32(_)
                | Operation::F32(_)
                | Operation::F64(_)
                | Operation::Bool(_)
                | Operation::Blob { .. } => {}
            }
        }
        if let Some(end) = &block.end {
            match end {
                Terminator::Goto { args, .. } => {
                    for id in args {
                        count_use(*id, &mut val_uses, &mut max_val);
                    }
                }
                Terminator::Branch { condition, .. } => {
                    count_use(*condition, &mut val_uses, &mut max_val);
                }
                Terminator::Return { value, cleanup, .. } => {
                    if let Some(id) = value {
                        count_use(*id, &mut val_uses, &mut max_val);
                    }
                    for n in cleanup {
                        intern_slot(
                            n,
                            &mut map,
                            &mut slot_names,
                            &mut slot_owned_default,
                            function,
                        );
                    }
                }
            }
        }
    }

    let param_slots = function
        .params
        .iter()
        .map(|p| {
            (
                map[&p.name],
                !matches!(p.mode, Some(Mode::Read | Mode::Mut)),
            )
        })
        .collect();

    let mut blocks = Vec::with_capacity(function.blocks.len());
    for block in &function.blocks {
        let mut ops = Vec::with_capacity(block.instructions.len());
        let mut pending_ticks = 0u64;
        // Pre-scan this basic block for single-use ArrayRef SSA values whose sole
        // consumer is an Operation::Index in the same block with no intervening
        // mutation/move/drop/call/trap on that slot.
        let mut array_ref_slot: HashMap<usize, usize, BuildHasherDefault<NameHasher>> =
            HashMap::default();
        {
            let mut candidates: HashMap<usize, usize, BuildHasherDefault<NameHasher>> =
                HashMap::default();
            for inst in &block.instructions {
                match &inst.kind {
                    Operation::ArrayRef { name, .. } => {
                        if let Some((dst, _)) = inst.output
                            && val_uses.get(&dst).copied().unwrap_or(0) == 1
                        {
                            candidates.insert(dst, map[name.as_str()]);
                        }
                    }
                    Operation::Index { array, .. } => {
                        if let Some(s) = candidates.remove(array) {
                            array_ref_slot.insert(*array, s);
                        }
                    }
                    Operation::Store { name, .. }
                    | Operation::Move(name)
                    | Operation::MoveField { name, .. } => {
                        if let Some(&s) = map.get(name.as_str()) {
                            candidates.retain(|_, v| *v != s);
                        }
                    }
                    Operation::Drop(names) => {
                        for n in names {
                            if let Some(&s) = map.get(n.as_str()) {
                                candidates.retain(|_, v| *v != s);
                            }
                        }
                    }
                    Operation::Call { .. } => candidates.clear(),
                    kind if !is_pure_no_trap(kind) => candidates.clear(),
                    _ => {}
                }
            }
        }

        for (idx, inst) in block.instructions.iter().enumerate() {
            if matches!(inst.kind, Operation::Tick) {
                pending_ticks += 1;
                continue;
            }
            if pending_ticks > 0 && !is_pure_no_trap(&inst.kind) {
                ops.push(FastOp::TickN(pending_ticks));
                pending_ticks = 0;
            }

            let out_id = inst.output.as_ref().map(|(id, _)| *id);
            let op = match (&inst.kind, out_id) {
                (Operation::I32(v), Some(dst)) => FastOp::ConstI32(dst, *v),
                (Operation::U32(v), Some(dst)) => FastOp::ConstU32(dst, *v),
                (Operation::F32(v), Some(dst)) => FastOp::ConstF32(dst, *v),
                (Operation::F64(v), Some(dst)) => FastOp::ConstF64(dst, *v),
                (Operation::Bool(v), Some(dst)) => FastOp::ConstBool(dst, *v),
                (Operation::Read(name), Some(dst)) => FastOp::ReadLocal(dst, map[name.as_str()]),
                (Operation::ArrayRef { name, .. }, Some(dst)) => {
                    if array_ref_slot.contains_key(&dst) {
                        continue;
                    }
                    FastOp::ArrayRefLocal(dst, map[name.as_str()])
                }
                (Operation::Index { array, index }, Some(dst)) => {
                    if let Some(s) = array_ref_slot.remove(array) {
                        FastOp::IndexLocal {
                            dst,
                            slot: s,
                            idx: *index,
                            span: inst.span,
                        }
                    } else {
                        FastOp::IndexVal {
                            dst,
                            arr: *array,
                            idx: *index,
                            span: inst.span,
                        }
                    }
                }
                (Operation::Length(name), Some(dst)) => FastOp::LenLocal(dst, map[name.as_str()]),
                (Operation::Bind { name, value }, None) => {
                    FastOp::BindLocal(map[name.as_str()], *value)
                }
                (Operation::Store { name, value }, None) => {
                    let s = map[name.as_str()];
                    let is_scalar = function
                        .locals
                        .get(name.as_str())
                        .is_some_and(|l| is_scalar_type(&l.ty));
                    if is_scalar {
                        FastOp::StoreScalarLocal(s, *value)
                    } else {
                        FastOp::StoreOwnedLocal(s, *value)
                    }
                }
                (Operation::StoreIndex { name, index, value }, None) => FastOp::StoreIndexLocal {
                    slot: map[name.as_str()],
                    idx: *index,
                    val: *value,
                    span: inst.span,
                },
                (
                    Operation::Binary {
                        op,
                        left,
                        right,
                        operator,
                    },
                    Some(dst),
                ) => match op {
                    BinaryOp::Add => FastOp::Arith {
                        dst,
                        op: ArithKind::Add,
                        left: *left,
                        right: *right,
                        span: *operator,
                    },
                    BinaryOp::Sub => FastOp::Arith {
                        dst,
                        op: ArithKind::Sub,
                        left: *left,
                        right: *right,
                        span: *operator,
                    },
                    BinaryOp::Mul => FastOp::Arith {
                        dst,
                        op: ArithKind::Mul,
                        left: *left,
                        right: *right,
                        span: *operator,
                    },
                    BinaryOp::Div => FastOp::Arith {
                        dst,
                        op: ArithKind::Div,
                        left: *left,
                        right: *right,
                        span: *operator,
                    },
                    BinaryOp::Rem => FastOp::Arith {
                        dst,
                        op: ArithKind::Rem,
                        left: *left,
                        right: *right,
                        span: *operator,
                    },
                    BinaryOp::Eq => FastOp::Cmp {
                        dst,
                        op: CmpKind::Eq,
                        left: *left,
                        right: *right,
                    },
                    BinaryOp::Ne => FastOp::Cmp {
                        dst,
                        op: CmpKind::Ne,
                        left: *left,
                        right: *right,
                    },
                    BinaryOp::Lt => FastOp::Cmp {
                        dst,
                        op: CmpKind::Lt,
                        left: *left,
                        right: *right,
                    },
                    BinaryOp::Le => FastOp::Cmp {
                        dst,
                        op: CmpKind::Le,
                        left: *left,
                        right: *right,
                    },
                    BinaryOp::Gt => FastOp::Cmp {
                        dst,
                        op: CmpKind::Gt,
                        left: *left,
                        right: *right,
                    },
                    BinaryOp::Ge => FastOp::Cmp {
                        dst,
                        op: CmpKind::Ge,
                        left: *left,
                        right: *right,
                    },
                    _ => FastOp::Slow(idx),
                },
                (
                    Operation::Unary {
                        op: UnaryOp::Not,
                        value: operand,
                        ..
                    },
                    Some(dst),
                ) => FastOp::NotBool(dst, *operand),
                (
                    Operation::Unary {
                        op: UnaryOp::Neg,
                        value: operand,
                        operator,
                    },
                    Some(dst),
                ) => FastOp::Neg {
                    dst,
                    src: *operand,
                    span: *operator,
                },
                (Operation::Call { name, args }, Some(dst))
                    if args.len() == 2
                        && matches!(name.as_str(), "wrapping_add" | "wrapping_mul") =>
                {
                    FastOp::WrapU32 {
                        dst,
                        mul: name == "wrapping_mul",
                        left: args[0],
                        right: args[1],
                    }
                }
                (Operation::ForNext(src), Some(dst)) => FastOp::ForNext { dst, src: *src },
                (Operation::Drop(names), None) => {
                    let drop_slots: Vec<usize> = names.iter().map(|n| map[n.as_str()]).collect();
                    let all_scalar = names.iter().all(|n| {
                        function
                            .locals
                            .get(n.as_str())
                            .is_some_and(|l| is_scalar_type(&l.ty))
                    });
                    if all_scalar {
                        FastOp::DropScalars(drop_slots)
                    } else {
                        FastOp::DropLocals(drop_slots)
                    }
                }
                _ => FastOp::Slow(idx),
            };
            ops.push(op);
        }
        if pending_ticks > 0 {
            ops.push(FastOp::TickN(pending_ticks));
        }

        let term = match block.end.as_ref() {
            Some(Terminator::Goto { target, args, .. }) => {
                let dst_params = function
                    .blocks
                    .get(*target)
                    .map(|b| b.params.iter().map(|(id, _)| *id).collect())
                    .unwrap_or_default();
                FastTerm::Goto {
                    target: *target,
                    src_args: args.clone(),
                    dst_params,
                }
            }
            Some(Terminator::Branch {
                condition,
                yes,
                no,
                span,
            }) => {
                let loop_iv = block.instructions.iter().find_map(|i| {
                    if i.output.as_ref().is_some_and(|(id, _)| *id == *condition)
                        && let Operation::Binary {
                            op: BinaryOp::Lt,
                            left,
                            ..
                        } = &i.kind
                    {
                        Some(*left)
                    } else {
                        None
                    }
                });
                FastTerm::Branch {
                    condition: *condition,
                    yes: *yes,
                    no: *no,
                    span: *span,
                    loop_iv,
                }
            }
            Some(Terminator::Return { value, cleanup, .. }) => FastTerm::Return {
                value: *value,
                cleanup: cleanup.iter().map(|n| map[n.as_str()]).collect(),
            },
            None => FastTerm::Return {
                value: None,
                cleanup: Vec::new(),
            },
        };
        blocks.push(CompiledBlock { ops, term });
    }

    let fast_loops = super::fast_loop::compile_loops(function, &slot_names, max_val, &blocks);
    CompiledFn {
        slot_names,
        slot_owned_default,
        param_slots,
        max_val,
        blocks,
        fast_loops,
    }
}
