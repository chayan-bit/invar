//! Unboxed register-machine fast loop executor for verified MIR loops.
//!
//! Compiles eligible natural loops inside [`super::vm::CompiledFn`] into a flat
//! unboxed `u64`-register bytecode with hoisted `RefCell` array borrows, exact
//! fuel/step accounting, exact trap categories & source spans, and zero `unsafe`.

use std::collections::{HashMap, HashSet};

use super::vm::{ArithKind, CmpKind, CompiledBlock, FastOp, FastTerm};
use super::*;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum ScalarTy {
    I32,
    U32,
    Bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum ArrElem {
    I32,
    U32,
    Bool,
}

#[derive(Clone, Copy)]
pub(super) struct ArrSpec {
    pub(super) slot: usize,
    pub(super) elem: ArrElem,
    pub(super) mutable: bool,
}

#[derive(Clone, Copy)]
pub(super) enum UOp {
    Tick(u64),
    Const {
        dst: u8,
        val: u64,
    },
    LoadLocal {
        dst: u8,
        local: u8,
    },
    StoreLocal {
        local: u8,
        src: u8,
    },
    DropLocal {
        local: u8,
    },
    ArrLen {
        dst: u8,
        arr: u8,
    },
    LoadArr {
        dst: u8,
        arr: u8,
        idx: u8,
        span: Span,
    },
    StoreArr {
        arr: u8,
        idx: u8,
        val: u8,
        span: Span,
    },
    ArithI32 {
        dst: u8,
        op: ArithKind,
        l: u8,
        r: u8,
        span: Span,
    },
    ArithU32 {
        dst: u8,
        op: ArithKind,
        l: u8,
        r: u8,
        span: Span,
    },
    CmpI32 {
        dst: u8,
        op: CmpKind,
        l: u8,
        r: u8,
    },
    CmpU32 {
        dst: u8,
        op: CmpKind,
        l: u8,
        r: u8,
    },
    CmpBool {
        dst: u8,
        op: CmpKind,
        l: u8,
        r: u8,
    },
    NotBool {
        dst: u8,
        src: u8,
    },
    NegI32 {
        dst: u8,
        src: u8,
        span: Span,
    },
    WrapU32 {
        dst: u8,
        mul: bool,
        l: u8,
        r: u8,
    },
    ForNext {
        dst: u8,
        src: u8,
    },
    Copy1 {
        dst: u8,
        src: u8,
    },
    CopyMany {
        start: u16,
        len: u8,
    },
    Jump(u32),
    Branch {
        cond: u8,
        yes_pc: u32,
        no_pc: u32,
    },
    Exit(usize),
}

pub(super) struct FastLoop {
    pub(super) ops: Vec<UOp>,
    pub(super) copy_pairs: Vec<(u8, u8)>,
    pub(super) num_regs: usize,
    /// All `(reg, mir_val_id, ty)` imported from `values` on entry.
    pub(super) imports: Vec<(u8, usize, ScalarTy)>,
    /// All `(reg, mir_val_id, ty)` exported back to `values` on exit.
    pub(super) exports: Vec<(u8, usize, ScalarTy)>,
    /// All `(local_idx, slot_idx, ty)` synced in on entry and out on exit/error.
    pub(super) locals: Vec<(u8, usize, ScalarTy)>,
    /// All array slots accessed in the loop (read-only or read-write).
    pub(super) arrays: Vec<ArrSpec>,
    /// Optional header loop IV (`ValueId`) for checking `provider` skip on iter 0.
    pub(super) header_iv: Option<usize>,
    /// True if any nested block in the loop could invoke `provider`/`live_loop`.
    pub(super) has_inner_provider_site: bool,
}

fn scalar_ty_of(ty: &Type) -> Option<ScalarTy> {
    match ty {
        Type::I32 => Some(ScalarTy::I32),
        Type::U32 => Some(ScalarTy::U32),
        Type::Bool => Some(ScalarTy::Bool),
        _ => None,
    }
}

fn arr_elem_of(ty: &Type) -> Option<ArrElem> {
    match ty {
        Type::ArrayI32 => Some(ArrElem::I32),
        Type::ArrayU32 => Some(ArrElem::U32),
        Type::ArrayBool => Some(ArrElem::Bool),
        _ => None,
    }
}

fn collect_val_types(function: &Function, max_val: usize) -> Vec<Option<Type>> {
    let mut out = vec![None; max_val + 1];
    for block in &function.blocks {
        for (id, ty) in &block.params {
            if *id < out.len() {
                out[*id] = Some(ty.clone());
            }
        }
        for inst in &block.instructions {
            if let Some((id, ty)) = &inst.output
                && *id < out.len()
            {
                out[*id] = Some(ty.clone());
            }
        }
    }
    out
}

fn collect_slot_types(function: &Function, slot_names: &[String]) -> Vec<Option<Type>> {
    slot_names
        .iter()
        .map(|name| {
            if let Some(local) = function.locals.get(name) {
                Some(local.ty.clone())
            } else {
                function
                    .params
                    .iter()
                    .find(|p| p.name == *name)
                    .map(|p| p.ty.clone())
            }
        })
        .collect()
}

pub(super) fn compile_loops(
    function: &Function,
    slot_names: &[String],
    max_val: usize,
    blocks: &[CompiledBlock],
) -> Vec<Option<FastLoop>> {
    let n = blocks.len();
    let mut result: Vec<Option<FastLoop>> = (0..n).map(|_| None).collect();
    if n == 0 {
        return result;
    }

    // Build reverse CFG edges.
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut back_preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (b, cb) in blocks.iter().enumerate() {
        match &cb.term {
            FastTerm::Goto { target, .. } => {
                if *target < n {
                    preds[*target].push(b);
                    if *target <= b {
                        back_preds[*target].push(b);
                    }
                }
            }
            FastTerm::Branch { yes, no, .. } => {
                if *yes < n {
                    preds[*yes].push(b);
                    if *yes <= b {
                        back_preds[*yes].push(b);
                    }
                }
                if *no < n {
                    preds[*no].push(b);
                    if *no <= b {
                        back_preds[*no].push(b);
                    }
                }
            }
            FastTerm::Return { .. } => {}
        }
    }

    let val_types = collect_val_types(function, max_val);
    let slot_types = collect_slot_types(function, slot_names);

    for h in 0..n {
        if back_preds[h].is_empty() {
            continue;
        }
        // Natural loop body = H plus all blocks reaching any back-edge predecessor without passing H.
        let mut loop_set: HashSet<usize> = HashSet::new();
        loop_set.insert(h);
        let mut stack: Vec<usize> = Vec::new();
        for &bp in &back_preds[h] {
            if loop_set.insert(bp) {
                stack.push(bp);
            }
        }
        let mut valid_region = true;
        while let Some(cur) = stack.pop() {
            if cur < h {
                // Irreducible loop / jumps above header; skip cleanly.
                valid_region = false;
                break;
            }
            for &p in &preds[cur] {
                if loop_set.insert(p) {
                    stack.push(p);
                }
            }
        }
        if !valid_region {
            continue;
        }
        let mut loop_blocks: Vec<usize> = loop_set.iter().copied().collect();
        loop_blocks.sort_unstable();
        if let Some(fl) = try_compile_region(
            h,
            &loop_blocks,
            &loop_set,
            blocks,
            &val_types,
            &slot_types,
            &back_preds,
        ) {
            result[h] = Some(fl);
        }
    }
    result
}

#[allow(clippy::too_many_arguments)]
fn try_compile_region(
    header: usize,
    loop_blocks: &[usize],
    loop_set: &HashSet<usize>,
    blocks: &[CompiledBlock],
    val_types: &[Option<Type>],
    slot_types: &[Option<Type>],
    back_preds: &[Vec<usize>],
) -> Option<FastLoop> {
    let mut reg_map: HashMap<usize, u8> = HashMap::new();
    let mut reg_tys: Vec<(usize, ScalarTy)> = Vec::new();
    let mut defined_in_loop: HashSet<usize> = HashSet::new();
    let mut read_in_loop: HashSet<usize> = HashSet::new();
    let mut local_map: HashMap<usize, u8> = HashMap::new();
    let mut locals: Vec<(u8, usize, ScalarTy)> = Vec::new();
    let mut arr_map: HashMap<usize, u8> = HashMap::new();
    let mut arrays: Vec<ArrSpec> = Vec::new();

    let alloc_reg = |vid: usize,
                     reg_map: &mut HashMap<usize, u8>,
                     reg_tys: &mut Vec<(usize, ScalarTy)>|
     -> Option<u8> {
        if let Some(&r) = reg_map.get(&vid) {
            return Some(r);
        }
        if reg_tys.len() >= 64 {
            return None;
        }
        let ty = scalar_ty_of(val_types.get(vid)?.as_ref()?)?;
        let r = reg_tys.len() as u8;
        reg_map.insert(vid, r);
        reg_tys.push((vid, ty));
        Some(r)
    };

    let alloc_local = |slot: usize,
                       local_map: &mut HashMap<usize, u8>,
                       locals: &mut Vec<(u8, usize, ScalarTy)>|
     -> Option<u8> {
        if let Some(&l) = local_map.get(&slot) {
            return Some(l);
        }
        if locals.len() >= 64 {
            return None;
        }
        let ty = scalar_ty_of(slot_types.get(slot)?.as_ref()?)?;
        let l = locals.len() as u8;
        local_map.insert(slot, l);
        locals.push((l, slot, ty));
        Some(l)
    };

    let alloc_arr = |slot: usize,
                     mutable: bool,
                     arr_map: &mut HashMap<usize, u8>,
                     arrays: &mut Vec<ArrSpec>|
     -> Option<u8> {
        let elem = arr_elem_of(slot_types.get(slot)?.as_ref()?)?;
        if let Some(&idx) = arr_map.get(&slot) {
            if mutable {
                arrays[idx as usize].mutable = true;
            }
            return Some(idx);
        }
        if arrays.len() >= 16 {
            return None;
        }
        let idx = arrays.len() as u8;
        arr_map.insert(slot, idx);
        arrays.push(ArrSpec {
            slot,
            elem,
            mutable,
        });
        Some(idx)
    };

    // Header must appear first at PC 0.
    let mut ordered_blocks = Vec::with_capacity(loop_blocks.len());
    ordered_blocks.push(header);
    for &b in loop_blocks {
        if b != header {
            ordered_blocks.push(b);
        }
    }

    let mut header_iv = None;
    let mut has_inner_provider_site = false;

    // Pre-pass: check every block's ops and terminators, register all arrays/locals/regs.
    for &b in &ordered_blocks {
        let cb = &blocks[b];
        for op in &cb.ops {
            match op {
                FastOp::TickN(_) => {}
                FastOp::ConstI32(d, _) | FastOp::ConstU32(d, _) | FastOp::ConstBool(d, _) => {
                    alloc_reg(*d, &mut reg_map, &mut reg_tys)?;
                    defined_in_loop.insert(*d);
                }
                FastOp::ReadLocal(d, s) => {
                    alloc_reg(*d, &mut reg_map, &mut reg_tys)?;
                    alloc_local(*s, &mut local_map, &mut locals)?;
                    defined_in_loop.insert(*d);
                }
                FastOp::StoreScalarLocal(s, src) | FastOp::BindLocal(s, src) => {
                    alloc_local(*s, &mut local_map, &mut locals)?;
                    alloc_reg(*src, &mut reg_map, &mut reg_tys)?;
                    read_in_loop.insert(*src);
                }
                FastOp::DropScalars(ds) => {
                    for &s in ds {
                        alloc_local(s, &mut local_map, &mut locals)?;
                    }
                }
                FastOp::LenLocal(d, s) => {
                    alloc_reg(*d, &mut reg_map, &mut reg_tys)?;
                    alloc_arr(*s, false, &mut arr_map, &mut arrays)?;
                    defined_in_loop.insert(*d);
                }
                FastOp::IndexLocal { dst, slot, idx, .. } => {
                    alloc_reg(*dst, &mut reg_map, &mut reg_tys)?;
                    alloc_reg(*idx, &mut reg_map, &mut reg_tys)?;
                    alloc_arr(*slot, false, &mut arr_map, &mut arrays)?;
                    read_in_loop.insert(*idx);
                    defined_in_loop.insert(*dst);
                }
                FastOp::StoreIndexLocal { slot, idx, val, .. } => {
                    alloc_reg(*idx, &mut reg_map, &mut reg_tys)?;
                    alloc_reg(*val, &mut reg_map, &mut reg_tys)?;
                    alloc_arr(*slot, true, &mut arr_map, &mut arrays)?;
                    read_in_loop.insert(*idx);
                    read_in_loop.insert(*val);
                }
                FastOp::Arith {
                    dst, left, right, ..
                }
                | FastOp::Cmp {
                    dst, left, right, ..
                } => {
                    alloc_reg(*dst, &mut reg_map, &mut reg_tys)?;
                    alloc_reg(*left, &mut reg_map, &mut reg_tys)?;
                    alloc_reg(*right, &mut reg_map, &mut reg_tys)?;
                    read_in_loop.insert(*left);
                    read_in_loop.insert(*right);
                    defined_in_loop.insert(*dst);
                }
                FastOp::NotBool(d, s)
                | FastOp::ForNext { dst: d, src: s }
                | FastOp::Neg { dst: d, src: s, .. } => {
                    alloc_reg(*d, &mut reg_map, &mut reg_tys)?;
                    alloc_reg(*s, &mut reg_map, &mut reg_tys)?;
                    read_in_loop.insert(*s);
                    defined_in_loop.insert(*d);
                }
                FastOp::WrapU32 {
                    dst, left, right, ..
                } => {
                    alloc_reg(*dst, &mut reg_map, &mut reg_tys)?;
                    alloc_reg(*left, &mut reg_map, &mut reg_tys)?;
                    alloc_reg(*right, &mut reg_map, &mut reg_tys)?;
                    read_in_loop.insert(*left);
                    read_in_loop.insert(*right);
                    defined_in_loop.insert(*dst);
                }
                FastOp::ConstF32(..)
                | FastOp::ConstF64(..)
                | FastOp::StoreOwnedLocal(..)
                | FastOp::ArrayRefLocal(..)
                | FastOp::IndexVal { .. }
                | FastOp::DropLocals(..)
                | FastOp::Slow(..) => return None,
            }
        }
        match &cb.term {
            FastTerm::Goto {
                src_args,
                dst_params,
                ..
            } => {
                if src_args.len() != dst_params.len() {
                    return None;
                }
                for (&s, &d) in src_args.iter().zip(dst_params) {
                    alloc_reg(s, &mut reg_map, &mut reg_tys)?;
                    alloc_reg(d, &mut reg_map, &mut reg_tys)?;
                    read_in_loop.insert(s);
                    defined_in_loop.insert(d);
                }
            }
            FastTerm::Branch {
                condition, loop_iv, ..
            } => {
                alloc_reg(*condition, &mut reg_map, &mut reg_tys)?;
                read_in_loop.insert(*condition);
                if b == header {
                    header_iv = *loop_iv;
                } else if loop_iv.is_some() || !back_preds[b].is_empty() {
                    has_inner_provider_site = true;
                }
            }
            FastTerm::Return { .. } => return None,
        }
    }

    // Emit flat bytecode with placeholder jump targets, then patch block PCs.
    let mut ops: Vec<UOp> = Vec::new();
    let mut copy_pairs: Vec<(u8, u8)> = Vec::new();
    let mut block_pc: HashMap<usize, u32> = HashMap::new();
    // Patches: `(op_idx, target_block, is_yes_arm_of_branch)`
    enum Patch {
        Jump(usize, usize),
        Branch(usize, usize, usize),
    }
    let mut patches: Vec<Patch> = Vec::new();
    let mut exit_blocks: Vec<usize> = Vec::new();
    let mut exit_pc_map: HashMap<usize, u32> = HashMap::new();

    for &b in &ordered_blocks {
        block_pc.insert(b, ops.len() as u32);
        let cb = &blocks[b];
        for op in &cb.ops {
            match op {
                FastOp::TickN(n) => ops.push(UOp::Tick(*n)),
                FastOp::ConstI32(d, v) => ops.push(UOp::Const {
                    dst: reg_map[d],
                    val: (*v as i64) as u64,
                }),
                FastOp::ConstU32(d, v) => ops.push(UOp::Const {
                    dst: reg_map[d],
                    val: u64::from(*v),
                }),
                FastOp::ConstBool(d, v) => ops.push(UOp::Const {
                    dst: reg_map[d],
                    val: u64::from(*v),
                }),
                FastOp::ReadLocal(d, s) => ops.push(UOp::LoadLocal {
                    dst: reg_map[d],
                    local: local_map[s],
                }),
                FastOp::StoreScalarLocal(s, src) | FastOp::BindLocal(s, src) => {
                    ops.push(UOp::StoreLocal {
                        local: local_map[s],
                        src: reg_map[src],
                    })
                }
                FastOp::DropScalars(ds) => {
                    for &s in ds {
                        ops.push(UOp::DropLocal {
                            local: local_map[&s],
                        });
                    }
                }
                FastOp::LenLocal(d, s) => ops.push(UOp::ArrLen {
                    dst: reg_map[d],
                    arr: arr_map[s],
                }),
                FastOp::IndexLocal {
                    dst,
                    slot,
                    idx,
                    span,
                } => ops.push(UOp::LoadArr {
                    dst: reg_map[dst],
                    arr: arr_map[slot],
                    idx: reg_map[idx],
                    span: *span,
                }),
                FastOp::StoreIndexLocal {
                    slot,
                    idx,
                    val,
                    span,
                } => ops.push(UOp::StoreArr {
                    arr: arr_map[slot],
                    idx: reg_map[idx],
                    val: reg_map[val],
                    span: *span,
                }),
                FastOp::Arith {
                    dst,
                    op,
                    left,
                    right,
                    span,
                } => {
                    let lr = reg_map[left];
                    let rr = reg_map[right];
                    let dr = reg_map[dst];
                    match reg_tys[lr as usize].1 {
                        ScalarTy::I32 => ops.push(UOp::ArithI32 {
                            dst: dr,
                            op: *op,
                            l: lr,
                            r: rr,
                            span: *span,
                        }),
                        ScalarTy::U32 => ops.push(UOp::ArithU32 {
                            dst: dr,
                            op: *op,
                            l: lr,
                            r: rr,
                            span: *span,
                        }),
                        ScalarTy::Bool => return None,
                    }
                }
                FastOp::Cmp {
                    dst,
                    op,
                    left,
                    right,
                } => {
                    let lr = reg_map[left];
                    let rr = reg_map[right];
                    let dr = reg_map[dst];
                    match reg_tys[lr as usize].1 {
                        ScalarTy::I32 => ops.push(UOp::CmpI32 {
                            dst: dr,
                            op: *op,
                            l: lr,
                            r: rr,
                        }),
                        ScalarTy::U32 => ops.push(UOp::CmpU32 {
                            dst: dr,
                            op: *op,
                            l: lr,
                            r: rr,
                        }),
                        ScalarTy::Bool => ops.push(UOp::CmpBool {
                            dst: dr,
                            op: *op,
                            l: lr,
                            r: rr,
                        }),
                    }
                }
                FastOp::NotBool(d, s) => ops.push(UOp::NotBool {
                    dst: reg_map[d],
                    src: reg_map[s],
                }),
                FastOp::Neg { dst, src, span } => {
                    let sr = reg_map[src];
                    if reg_tys[sr as usize].1 != ScalarTy::I32 {
                        return None;
                    }
                    ops.push(UOp::NegI32 {
                        dst: reg_map[dst],
                        src: sr,
                        span: *span,
                    });
                }
                FastOp::WrapU32 {
                    dst,
                    mul,
                    left,
                    right,
                } => ops.push(UOp::WrapU32 {
                    dst: reg_map[dst],
                    mul: *mul,
                    l: reg_map[left],
                    r: reg_map[right],
                }),
                FastOp::ForNext { dst, src } => ops.push(UOp::ForNext {
                    dst: reg_map[dst],
                    src: reg_map[src],
                }),
                _ => return None,
            }
        }
        match &cb.term {
            FastTerm::Goto {
                target,
                src_args,
                dst_params,
            } => {
                if src_args.len() == 1 {
                    let s = reg_map[&src_args[0]];
                    let d = reg_map[&dst_params[0]];
                    if s != d {
                        ops.push(UOp::Copy1 { dst: d, src: s });
                    }
                } else if !src_args.is_empty() {
                    let start = u16::try_from(copy_pairs.len()).ok()?;
                    let len = u8::try_from(src_args.len()).ok()?;
                    for (&s, &d) in src_args.iter().zip(dst_params) {
                        copy_pairs.push((reg_map[&d], reg_map[&s]));
                    }
                    ops.push(UOp::CopyMany { start, len });
                }
                if loop_set.contains(target) {
                    let idx = ops.len();
                    ops.push(UOp::Jump(0));
                    patches.push(Patch::Jump(idx, *target));
                } else {
                    ops.push(UOp::Exit(*target));
                }
            }
            FastTerm::Branch {
                condition, yes, no, ..
            } => {
                for &t in [yes, no] {
                    if !loop_set.contains(&t) && !exit_pc_map.contains_key(&t) {
                        exit_pc_map.insert(t, 0);
                        exit_blocks.push(t);
                    }
                }
                let idx = ops.len();
                ops.push(UOp::Branch {
                    cond: reg_map[condition],
                    yes_pc: 0,
                    no_pc: 0,
                });
                patches.push(Patch::Branch(idx, *yes, *no));
            }
            FastTerm::Return { .. } => return None,
        }
    }

    // Append exit trampolines for branch targets outside the loop.
    for target in exit_blocks {
        let pc = ops.len() as u32;
        exit_pc_map.insert(target, pc);
        ops.push(UOp::Exit(target));
    }

    let resolve = |target: usize| -> u32 {
        block_pc
            .get(&target)
            .copied()
            .unwrap_or_else(|| exit_pc_map[&target])
    };
    for p in patches {
        match p {
            Patch::Jump(idx, target) => ops[idx] = UOp::Jump(resolve(target)),
            Patch::Branch(idx, yes, no) => {
                if let UOp::Branch { cond, .. } = ops[idx] {
                    ops[idx] = UOp::Branch {
                        cond,
                        yes_pc: resolve(yes),
                        no_pc: resolve(no),
                    };
                }
            }
        }
    }

    // Build imports (anything read inside loop, plus header params or any reg potentially read before def)
    // and exports (every reg defined inside the loop or target of an exit Goto).
    let mut imports = Vec::new();
    let mut exports = Vec::new();
    for (r, &(vid, ty)) in reg_tys.iter().enumerate() {
        let r_u8 = r as u8;
        if read_in_loop.contains(&vid) || !defined_in_loop.contains(&vid) {
            imports.push((r_u8, vid, ty));
        }
        if defined_in_loop.contains(&vid) {
            exports.push((r_u8, vid, ty));
        }
    }

    Some(FastLoop {
        ops,
        copy_pairs,
        num_regs: reg_tys.len(),
        imports,
        exports,
        locals,
        arrays,
        header_iv,
        has_inner_provider_site,
    })
}
