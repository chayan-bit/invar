//! Leaf counting-loop analysis for native preheader fuel hoisting.
//! Recognizes `for i in lo..hi` loops with no calls or nested loops and computes
//! an exact acyclic upper bound `max_iter_ticks` per iteration.

use std::collections::{HashMap, HashSet, VecDeque};

use crate::{
    front::{BinaryOp, Type},
    mir::{BlockId, Function, Operation, Terminator, ValueId},
};

#[derive(Clone, Debug)]
pub(super) struct HoistedLoop {
    pub head: BlockId,
    pub induction: ValueId,
    pub upper: ValueId,
    pub blocks: HashSet<BlockId>,
    pub max_iter_ticks: u64,
}

pub(super) fn find_hoisted_loops(function: &Function) -> HashMap<BlockId, HoistedLoop> {
    let mut result = HashMap::new();
    let mut claimed: HashSet<BlockId> = HashSet::new();

    // Precompute incoming edges per block.
    let mut preds: Vec<Vec<BlockId>> = vec![Vec::new(); function.blocks.len()];
    for (bid, block) in function.blocks.iter().enumerate() {
        match block.end.as_ref() {
            Some(Terminator::Goto { target, .. }) => preds[*target].push(bid),
            Some(Terminator::Branch { yes, no, .. }) => {
                preds[*yes].push(bid);
                preds[*no].push(bid);
            }
            _ => {}
        }
    }

    for (head, hblock) in function.blocks.iter().enumerate() {
        if claimed.contains(&head) || hblock.params.len() != 1 {
            continue;
        }
        let (induction, ref ind_ty) = hblock.params[0];
        if *ind_ty != Type::U32 {
            continue;
        }
        // Header must have only `less = Binary(Lt, induction, upper)` (plus optional Ticks).
        let Some(Terminator::Branch {
            condition,
            yes: body_start,
            no: exit,
            ..
        }) = hblock.end.as_ref()
        else {
            continue;
        };
        let mut upper = None;
        let mut head_ok = true;
        let mut head_ticks = 0u64;
        for inst in &hblock.instructions {
            match &inst.kind {
                Operation::Tick => head_ticks += 1,
                Operation::Binary {
                    op: BinaryOp::Lt,
                    left,
                    right,
                    ..
                } if *left == induction
                    && inst
                        .output
                        .as_ref()
                        .is_some_and(|(id, _)| *id == *condition) =>
                {
                    upper = Some(*right);
                }
                _ => {
                    head_ok = false;
                    break;
                }
            }
        }
        let Some(upper) = upper else {
            continue;
        };
        if !head_ok || *body_start == head || *exit == head || *body_start == *exit {
            continue;
        }

        // Collect all blocks reachable from `body_start` without crossing `head` or `exit`.
        let mut blocks = HashSet::new();
        blocks.insert(head);
        let mut queue = VecDeque::new();
        queue.push_back(*body_start);
        blocks.insert(*body_start);
        let mut too_big = false;
        let mut total_insts = hblock.instructions.len();
        while let Some(b) = queue.pop_front() {
            if blocks.len() > 16 || total_insts > 120 {
                too_big = true;
                break;
            }
            let blk = &function.blocks[b];
            total_insts += blk.instructions.len();
            match blk.end.as_ref() {
                Some(Terminator::Goto { target, .. }) => {
                    if *target != head && *target != *exit && blocks.insert(*target) {
                        queue.push_back(*target);
                    }
                }
                Some(Terminator::Branch { yes, no, .. }) => {
                    for &t in &[*yes, *no] {
                        if t != head && t != *exit && blocks.insert(t) {
                            queue.push_back(t);
                        }
                    }
                }
                Some(Terminator::Return { .. }) => {}
                None => {
                    too_big = true;
                    break;
                }
            }
        }
        if too_big || blocks.iter().any(|b| claimed.contains(b)) {
            continue;
        }

        // Every block in `blocks \ {head}` must have ALL its predecessors inside `blocks`
        // (single-entry loop), NO calls, NO nested cycles, and every backedge to `head`
        // must pass `ForNext(induction)`.
        let mut valid = true;
        let mut has_backedge = false;
        let mut defined_in_loop = HashSet::new();
        for &b in &blocks {
            if b != head && preds[b].iter().any(|p| !blocks.contains(p)) {
                valid = false;
                break;
            }
            let blk = &function.blocks[b];
            let mut for_next_outputs = HashSet::new();
            for inst in &blk.instructions {
                if let Some((oid, _)) = &inst.output {
                    defined_in_loop.insert(*oid);
                }
                if matches!(inst.kind, Operation::Call { .. }) {
                    valid = false;
                    break;
                }
                if let Operation::ForNext(v) = inst.kind
                    && v == induction
                    && let Some((oid, _)) = &inst.output
                {
                    for_next_outputs.insert(*oid);
                }
            }
            if !valid {
                break;
            }
            if let Some(Terminator::Goto { target, args, .. }) = blk.end.as_ref()
                && *target == head
            {
                has_backedge = true;
                if args.len() != 1 || !for_next_outputs.contains(&args[0]) {
                    valid = false;
                    break;
                }
            } else if let Some(Terminator::Branch { yes, no, .. }) = blk.end.as_ref()
                && (*yes == head || *no == head)
            {
                valid = false;
                break;
            }
        }
        if !valid || !has_backedge || defined_in_loop.contains(&upper) {
            continue;
        }

        // Verify the body subgraph (excluding backedges to `head`) is a DAG and compute
        // exact maximum ticks along any path from `body_start` to `head` / `exit` / `Return`.
        let mut indeg: HashMap<BlockId, usize> = HashMap::new();
        for &b in &blocks {
            if b != head {
                indeg.insert(b, 0);
            }
        }
        for &b in &blocks {
            if b == head {
                continue;
            }
            match function.blocks[b].end.as_ref() {
                Some(Terminator::Goto { target, .. })
                    if *target != head && blocks.contains(target) =>
                {
                    *indeg.entry(*target).or_insert(0) += 1;
                }
                Some(Terminator::Branch { yes, no, .. }) => {
                    for &t in &[*yes, *no] {
                        if t != head && blocks.contains(&t) {
                            *indeg.entry(t).or_insert(0) += 1;
                        }
                    }
                }
                _ => {}
            }
        }
        let mut topo = Vec::new();
        let mut q: VecDeque<BlockId> = indeg
            .iter()
            .filter_map(|(&b, &d)| (d == 0).then_some(b))
            .collect();
        while let Some(b) = q.pop_front() {
            topo.push(b);
            match function.blocks[b].end.as_ref() {
                Some(Terminator::Goto { target, .. })
                    if *target != head && blocks.contains(target) =>
                {
                    let d = indeg.get_mut(target).unwrap();
                    *d -= 1;
                    if *d == 0 {
                        q.push_back(*target);
                    }
                }
                Some(Terminator::Branch { yes, no, .. }) => {
                    for &t in &[*yes, *no] {
                        if t != head && blocks.contains(&t) {
                            let d = indeg.get_mut(&t).unwrap();
                            *d -= 1;
                            if *d == 0 {
                                q.push_back(t);
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        if topo.len() != blocks.len() - 1 {
            // Contains an inner cycle (nested loop).
            continue;
        }
        let mut max_from: HashMap<BlockId, u64> = HashMap::new();
        for &b in topo.iter().rev() {
            let own = function.blocks[b]
                .instructions
                .iter()
                .filter(|i| matches!(i.kind, Operation::Tick))
                .count() as u64;
            let succ_max = match function.blocks[b].end.as_ref() {
                Some(Terminator::Goto { target, .. })
                    if *target != head && blocks.contains(target) =>
                {
                    *max_from.get(target).unwrap_or(&0)
                }
                Some(Terminator::Branch { yes, no, .. }) => {
                    let y = if *yes != head && blocks.contains(yes) {
                        *max_from.get(yes).unwrap_or(&0)
                    } else {
                        0
                    };
                    let n = if *no != head && blocks.contains(no) {
                        *max_from.get(no).unwrap_or(&0)
                    } else {
                        0
                    };
                    y.max(n)
                }
                _ => 0,
            };
            max_from.insert(b, own + succ_max);
        }
        let body_max = *max_from.get(body_start).unwrap_or(&0);
        let max_iter_ticks = head_ticks + body_max;
        if max_iter_ticks == 0 {
            continue;
        }
        claimed.extend(blocks.iter().copied());
        result.insert(
            head,
            HoistedLoop {
                head,
                induction,
                upper,
                blocks,
                max_iter_ticks,
            },
        );
    }

    result
}

use crate::front::Span;

use super::{Ir, error, fast_ir};

pub(super) fn emit_ticks_unchecked(ir: &mut Ir<'_>, count: u64) {
    if count == 0 {
        return;
    }
    let s = ir.tmp();
    let next = ir.tmp();
    ir.line(format!("{s} = load i64, ptr %invar_steps_slot"));
    ir.line(format!("{next} = add i64 {s}, {count}"));
    ir.line(format!("store i64 {next}, ptr %invar_steps_slot"));
}

pub(super) fn emit_hoisted_entry(ir: &mut Ir<'_>, lp: &HoistedLoop, lo_val: &str) {
    let hi = ir.load(lp.upper);
    let has_trips = ir.tmp();
    let diff = ir.tmp();
    let trip = ir.tmp();
    let need = ir.tmp();
    let s = ir.tmp();
    let rem = ir.tmp();
    let enough = ir.tmp();
    ir.line(format!("{has_trips} = icmp ult i64 {lo_val}, {hi}"));
    ir.line(format!("{diff} = sub i64 {hi}, {lo_val}"));
    ir.line(format!("{trip} = select i1 {has_trips}, i64 {diff}, i64 0"));
    ir.line(format!("{need} = mul i64 {trip}, {}", lp.max_iter_ticks));
    ir.line(format!("{s} = load i64, ptr %invar_steps_slot"));
    ir.line(format!("{rem} = sub i64 %invar_fuel_val, {s}"));
    ir.line(format!("{enough} = icmp uge i64 {rem}, {need}"));
    ir.line(format!(
        "br i1 {enough}, label %fl_{}_b{}, label %b{}",
        lp.head, lp.head, lp.head
    ));
}

pub(super) fn emit_cache_slot(ir: &mut Ir<'_>, slot: usize, handle: &str, expected_tag: u32) {
    let slot_idx = ir.tmp();
    let flen = ir.tmp();
    let in_tbl = ir.tmp();
    let chk = ir.fresh("cs_chk");
    let set = ir.fresh("cs_set");
    let clr = ir.fresh("cs_clr");
    let done = ir.fresh("cs_done");

    ir.line(format!("{slot_idx} = sub i64 {handle}, 1"));
    ir.line(format!("{flen} = load i64, ptr @invar_fast_len_v1"));
    ir.line(format!("{in_tbl} = icmp ult i64 {slot_idx}, {flen}"));
    ir.line(format!("br i1 {in_tbl}, label %{chk}, label %{clr}"));

    ir.label(&chk);
    let fptr = ir.tmp();
    let sptr = ir.tmp();
    let tptr = ir.tmp();
    let tag = ir.tmp();
    let tok = ir.tmp();
    ir.line(format!("{fptr} = load ptr, ptr @invar_fast_ptr_v1"));
    ir.line(format!(
        "{sptr} = getelementptr {{ ptr, i64, i32, i32 }}, ptr {fptr}, i64 {slot_idx}"
    ));
    ir.line(format!(
        "{tptr} = getelementptr {{ ptr, i64, i32, i32 }}, ptr {sptr}, i32 0, i32 2"
    ));
    ir.line(format!("{tag} = load i32, ptr {tptr}"));
    ir.line(format!("{tok} = icmp eq i32 {tag}, {expected_tag}"));
    ir.line(format!("br i1 {tok}, label %{set}, label %{clr}"));

    ir.label(&set);
    let dptr = ir.tmp();
    let lptr = ir.tmp();
    let alen = ir.tmp();
    ir.line(format!("{dptr} = load ptr, ptr {sptr}"));
    ir.line(format!(
        "{lptr} = getelementptr {{ ptr, i64, i32, i32 }}, ptr {sptr}, i32 0, i32 1"
    ));
    ir.line(format!("{alen} = load i64, ptr {lptr}"));
    ir.line(format!("store ptr {dptr}, ptr %fp{slot}"));
    ir.line(format!("store i64 {alen}, ptr %fl{slot}"));
    ir.line(format!("br label %{done}"));

    ir.label(&clr);
    ir.line(format!("store ptr null, ptr %fp{slot}"));
    ir.line(format!("store i64 0, ptr %fl{slot}"));
    ir.line(format!("br label %{done}"));

    ir.label(&done);
}

pub(super) fn emit_clear_slot(ir: &mut Ir<'_>, slot: usize) {
    ir.line(format!("store ptr null, ptr %fp{slot}"));
    ir.line(format!("store i64 0, ptr %fl{slot}"));
}

pub(super) fn emit_resync_all_slots(ir: &mut Ir<'_>) {
    let entries: Vec<(usize, u32)> = ir.fast_array_locals.iter().map(|(&s, &t)| (s, t)).collect();
    for (slot, expected_tag) in entries {
        let handle = ir.tmp();
        ir.line(format!("{handle} = load i64, ptr %s{slot}"));
        emit_cache_slot(ir, slot, &handle, expected_tag);
    }
}

pub(super) fn emit_index_cached(
    ir: &mut Ir<'_>,
    slot: usize,
    expected_tag: u32,
    array: &str,
    index: &str,
    at: Span,
) -> Result<String, String> {
    let (start, end) = ir.site(at)?;
    let data = ir.tmp();
    let alen = ir.tmp();
    let p_ok = ir.tmp();
    let i_ok = ir.tmp();
    let ok = ir.tmp();
    let fast = ir.fresh("cidx_f");
    let slow = ir.fresh("cidx_s");
    let done = ir.fresh("cidx_d");

    ir.line(format!("{data} = load ptr, ptr %fp{slot}"));
    ir.line(format!("{alen} = load i64, ptr %fl{slot}"));
    ir.line(format!("{p_ok} = icmp ne ptr {data}, null"));
    ir.line(format!("{i_ok} = icmp ult i64 {index}, {alen}"));
    ir.line(format!("{ok} = and i1 {p_ok}, {i_ok}"));
    ir.line(format!("br i1 {ok}, label %{fast}, label %{slow}"));

    ir.label(&fast);
    let elem_ptr = ir.tmp();
    let fast_val = ir.tmp();
    match expected_tag {
        1 => {
            let raw = ir.tmp();
            ir.line(format!(
                "{elem_ptr} = getelementptr i32, ptr {data}, i64 {index}"
            ));
            ir.line(format!("{raw} = load i32, ptr {elem_ptr}"));
            ir.line(format!("{fast_val} = sext i32 {raw} to i64"));
        }
        2 => {
            let raw = ir.tmp();
            ir.line(format!(
                "{elem_ptr} = getelementptr i32, ptr {data}, i64 {index}"
            ));
            ir.line(format!("{raw} = load i32, ptr {elem_ptr}"));
            ir.line(format!("{fast_val} = zext i32 {raw} to i64"));
        }
        4 => {
            ir.line(format!(
                "{elem_ptr} = getelementptr i64, ptr {data}, i64 {index}"
            ));
            ir.line(format!("{fast_val} = load i64, ptr {elem_ptr}"));
        }
        _ => unreachable!(),
    }
    ir.line(format!("br label %{done}"));

    ir.label(&slow);
    fast_ir::emit_flush_steps_to_global(ir);
    let slow_val = ir.tmp();
    ir.line(format!(
        "{slow_val} = call i64 @invar_array_index_v1(i64 {array}, i64 {index}, i32 {start}, i32 {end}) cold"
    ));
    ir.line(format!("br label %{done}"));

    ir.label(&done);
    let res = ir.tmp();
    ir.line(format!(
        "{res} = phi i64 [ {fast_val}, %{fast} ], [ {slow_val}, %{slow} ]"
    ));
    Ok(res)
}

pub(super) fn emit_store_index_cached(
    ir: &mut Ir<'_>,
    slot: usize,
    expected_tag: u32,
    handle: &str,
    index: &str,
    value: &str,
    at: Span,
) -> Result<(), String> {
    let (start, end) = ir.site(at)?;
    let data = ir.tmp();
    let alen = ir.tmp();
    let p_ok = ir.tmp();
    let i_ok = ir.tmp();
    let ok = ir.tmp();
    let fast = ir.fresh("cst_f");
    let slow = ir.fresh("cst_s");
    let done = ir.fresh("cst_d");

    ir.line(format!("{data} = load ptr, ptr %fp{slot}"));
    ir.line(format!("{alen} = load i64, ptr %fl{slot}"));
    ir.line(format!("{p_ok} = icmp ne ptr {data}, null"));
    ir.line(format!("{i_ok} = icmp ult i64 {index}, {alen}"));
    ir.line(format!("{ok} = and i1 {p_ok}, {i_ok}"));
    ir.line(format!("br i1 {ok}, label %{fast}, label %{slow}"));

    ir.label(&fast);
    let elem_ptr = ir.tmp();
    match expected_tag {
        1 | 2 => {
            let trunc = ir.tmp();
            ir.line(format!(
                "{elem_ptr} = getelementptr i32, ptr {data}, i64 {index}"
            ));
            ir.line(format!("{trunc} = trunc i64 {value} to i32"));
            ir.line(format!("store i32 {trunc}, ptr {elem_ptr}"));
        }
        4 => {
            ir.line(format!(
                "{elem_ptr} = getelementptr i64, ptr {data}, i64 {index}"
            ));
            ir.line(format!("store i64 {value}, ptr {elem_ptr}"));
        }
        _ => unreachable!(),
    }
    ir.line(format!("br label %{done}"));

    ir.label(&slow);
    fast_ir::emit_flush_steps_to_global(ir);
    ir.line(format!(
        "call void @invar_array_store_v1(i64 {handle}, i64 {index}, i64 {value}, i32 {start}, i32 {end}) cold"
    ));
    ir.line(format!("br label %{done}"));

    ir.label(&done);
    Ok(())
}

pub(super) fn emit_length_cached(ir: &mut Ir<'_>, slot: usize, handle: &str) -> String {
    let data = ir.tmp();
    let p_ok = ir.tmp();
    let fast = ir.fresh("clen_f");
    let slow = ir.fresh("clen_s");
    let done = ir.fresh("clen_d");

    ir.line(format!("{data} = load ptr, ptr %fp{slot}"));
    ir.line(format!("{p_ok} = icmp ne ptr {data}, null"));
    ir.line(format!("br i1 {p_ok}, label %{fast}, label %{slow}"));

    ir.label(&fast);
    let flen = ir.tmp();
    ir.line(format!("{flen} = load i64, ptr %fl{slot}"));
    ir.line(format!("br label %{done}"));

    ir.label(&slow);
    let slen = ir.tmp();
    ir.line(format!(
        "{slen} = call i64 @invar_array_len_v1(i64 {handle}) cold"
    ));
    ir.line(format!("br label %{done}"));

    ir.label(&done);
    let res = ir.tmp();
    ir.line(format!(
        "{res} = phi i64 [ {flen}, %{fast} ], [ {slen}, %{slow} ]"
    ));
    res
}

pub(super) fn emit_terminator(
    ir: &mut Ir<'_>,
    function: &Function,
    term: &Terminator,
    cur: BlockId,
) -> Result<(), String> {
    match term {
        Terminator::Goto { target, args, .. } => {
            let values = args.iter().map(|arg| ir.load(*arg)).collect::<Vec<_>>();
            for ((id, _), value) in function.blocks[*target].params.iter().zip(&values) {
                ir.line(format!("store i64 {value}, ptr %v{id}"));
            }
            if let Some(head) = ir.in_fast_loop {
                let in_lp = ir.hoisted_loops[&head].blocks.contains(target);
                if in_lp {
                    ir.line(format!("br label %fl_{head}_b{target}"));
                } else {
                    ir.line(format!("br label %b{target}"));
                }
            } else if let Some(lp) = ir.hoisted_loops.get(target).cloned()
                && !lp.blocks.contains(&cur)
                && values.len() == 1
            {
                emit_hoisted_entry(ir, &lp, &values[0]);
            } else {
                ir.line(format!("br label %b{target}"));
            }
        }
        Terminator::Branch {
            condition, yes, no, ..
        } => {
            let value = ir.load(*condition);
            let truth = ir.tmp();
            ir.line(format!("{truth} = icmp ne i64 {value}, 0"));
            let (yl, nl) = if let Some(head) = ir.in_fast_loop {
                let b = &ir.hoisted_loops[&head].blocks;
                (
                    if b.contains(yes) {
                        format!("fl_{head}_b{yes}")
                    } else {
                        format!("b{yes}")
                    },
                    if b.contains(no) {
                        format!("fl_{head}_b{no}")
                    } else {
                        format!("b{no}")
                    },
                )
            } else {
                (format!("b{yes}"), format!("b{no}"))
            };
            ir.line(format!("br i1 {truth}, label %{yl}, label %{nl}"));
        }
        Terminator::Return { value, cleanup, .. } => {
            let result = value
                .map(|value| ir.load(value))
                .unwrap_or_else(|| "0".into());
            if crate::contraction_source::mir_is_tc(function) {
                if ir.exporting || function.params.len() != 5 {
                    return Err(error("TC native signature/export is unsupported"));
                }
                ir.line(format!("call void @invar_tc_reference_v1(i64 %a0, i64 %a1, i64 %a2, i64 %a3, i64 %a4, i64 {result})"));
            }
            if !ir.exporting {
                fast_ir::emit_flush_steps_to_global(ir);
            }
            for name in cleanup {
                ir.cleanup(function, name)?;
            }
            ir.line("call void @invar_leave_v1()");
            if ir.exporting {
                let pair = ir.tmp();
                ir.line(format!(
                    "{pair} = insertvalue {{ i32, i64 }} {{ i32 0, i64 0 }}, i64 {result}, 1"
                ));
                ir.line(format!("ret {{ i32, i64 }} {pair}"));
            } else {
                ir.line(format!("ret i64 {result}"));
            }
        }
    }
    Ok(())
}
