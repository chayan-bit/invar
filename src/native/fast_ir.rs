//! Standalone native fast paths: function-local register fuel counter with
//! exact coalesced tick flushes, inline contiguous-array load/store/len with
//! cold slow-path fallback, and embedded program metadata globals so the
//! pre-compiled static host runtime links without spawning rustc.

use std::fmt::Write as _;

use crate::front::{BinaryOp, Span, Type, UnaryOp};
use crate::mir::Operation;

use super::{Ir, error};

pub(super) const FAST_DECLS: &str = "\
@invar_steps_v1 = external global i64\n\
@invar_fuel_v1 = external global i64\n\
@invar_fast_ptr_v1 = external global ptr\n\
@invar_fast_len_v1 = external global i64\n\
declare void @invar_fuel_exhausted_v1() cold noreturn\n";

pub(super) fn fast_tag(ty: &Type) -> Option<u32> {
    match ty {
        Type::I32 | Type::ArrayI32 => Some(1),
        Type::U32 | Type::F32 | Type::Bool | Type::ArrayU32 | Type::ArrayF32 | Type::ArrayBool => {
            Some(2)
        }
        Type::F64 | Type::ArrayF64 => Some(4),
        _ => None,
    }
}

/// Ops that never trap, never call into host/user code, and never observe `steps_used`.
/// Consecutive ticks across these ops can be coalesced into one exact check before the
/// next observable boundary (trap, call, or block exit).
pub(super) fn is_pure_no_trap(op: &Operation) -> bool {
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
        | Operation::RecordRef { .. } => true,
        Operation::Unary { op, .. } => matches!(op, UnaryOp::Not),
        Operation::Binary { op, .. } => matches!(
            op,
            BinaryOp::Eq | BinaryOp::Ne | BinaryOp::Lt | BinaryOp::Le | BinaryOp::Gt | BinaryOp::Ge
        ),
        _ => false,
    }
}

pub(super) fn emit_fn_prologue(ir: &mut Ir<'_>) {
    ir.line("%invar_steps_slot = alloca i64");
    ir.line("%invar_fuel_val = load i64, ptr @invar_fuel_v1");
    let s0 = ir.tmp();
    ir.line(format!("{s0} = load i64, ptr @invar_steps_v1"));
    ir.line(format!("store i64 {s0}, ptr %invar_steps_slot"));
}

pub(super) fn emit_flush_steps_to_global(ir: &mut Ir<'_>) {
    let s = ir.tmp();
    ir.line(format!("{s} = load i64, ptr %invar_steps_slot"));
    ir.line(format!("store i64 {s}, ptr @invar_steps_v1"));
}

pub(super) fn emit_reload_steps_from_global(ir: &mut Ir<'_>) {
    let s = ir.tmp();
    ir.line(format!("{s} = load i64, ptr @invar_steps_v1"));
    ir.line(format!("store i64 {s}, ptr %invar_steps_slot"));
}

/// Flush `count` coalesced `Operation::Tick` steps using the function-local
/// register slot `%invar_steps_slot` and `%invar_fuel_val`.
/// Semantics: if `steps + count > fuel` (computed overflow-safely as `fuel - steps < count`),
/// we hit `steps == fuel` during these `count` pure ticks -> store `fuel` to
/// `@invar_steps_v1` and trap to `@invar_fuel_exhausted_v1`.
pub(super) fn emit_ticks_coalesced(ir: &mut Ir<'_>, count: u64) {
    if count == 0 {
        return;
    }
    let s = ir.tmp();
    let rem = ir.tmp();
    let hit = ir.tmp();
    let next = ir.tmp();
    let oom = ir.fresh("fuel_oom");
    let ok = ir.fresh("fuel_ok");
    ir.line(format!("{s} = load i64, ptr %invar_steps_slot"));
    ir.line(format!("{rem} = sub i64 %invar_fuel_val, {s}"));
    ir.line(format!("{hit} = icmp ult i64 {rem}, {count}"));
    ir.line(format!("br i1 {hit}, label %{oom}, label %{ok}"));
    ir.label(&oom);
    ir.line("store i64 %invar_fuel_val, ptr @invar_steps_v1");
    ir.line("call void @invar_fuel_exhausted_v1()");
    ir.line("unreachable");
    ir.label(&ok);
    ir.line(format!("{next} = add i64 {s}, {count}"));
    ir.line(format!("store i64 {next}, ptr %invar_steps_slot"));
}

pub(super) fn emit_index_inline(
    ir: &mut Ir<'_>,
    array: &str,
    index: &str,
    out_ty: Option<&Type>,
    at: Span,
) -> Result<String, String> {
    let (start, end) = ir.site(at)?;
    let Some(expected_tag) = out_ty.and_then(fast_tag) else {
        emit_flush_steps_to_global(ir);
        let value = ir.tmp();
        ir.line(format!(
            "{value} = call i64 @invar_array_index_v1(i64 {array}, i64 {index}, i32 {start}, i32 {end})"
        ));
        return Ok(value);
    };
    let slot_idx = ir.tmp();
    let flen = ir.tmp();
    let in_tbl = ir.tmp();
    let check_slot = ir.fresh("idx_slot");
    let do_fast = ir.fresh("idx_fast");
    let do_slow = ir.fresh("idx_slow");
    let done = ir.fresh("idx_done");

    ir.line(format!("{slot_idx} = sub i64 {array}, 1"));
    ir.line(format!("{flen} = load i64, ptr @invar_fast_len_v1"));
    ir.line(format!("{in_tbl} = icmp ult i64 {slot_idx}, {flen}"));
    ir.line(format!(
        "br i1 {in_tbl}, label %{check_slot}, label %{do_slow}"
    ));

    ir.label(&check_slot);
    let fptr = ir.tmp();
    let slot_ptr = ir.tmp();
    let tag_ptr = ir.tmp();
    let tag = ir.tmp();
    let tag_ok = ir.tmp();
    let len_ptr = ir.tmp();
    let alen = ir.tmp();
    let idx_ok = ir.tmp();
    let both_ok = ir.tmp();
    ir.line(format!("{fptr} = load ptr, ptr @invar_fast_ptr_v1"));
    ir.line(format!(
        "{slot_ptr} = getelementptr {{ ptr, i64, i32, i32 }}, ptr {fptr}, i64 {slot_idx}"
    ));
    ir.line(format!(
        "{tag_ptr} = getelementptr {{ ptr, i64, i32, i32 }}, ptr {slot_ptr}, i32 0, i32 2"
    ));
    ir.line(format!("{tag} = load i32, ptr {tag_ptr}"));
    ir.line(format!("{tag_ok} = icmp eq i32 {tag}, {expected_tag}"));
    ir.line(format!(
        "{len_ptr} = getelementptr {{ ptr, i64, i32, i32 }}, ptr {slot_ptr}, i32 0, i32 1"
    ));
    ir.line(format!("{alen} = load i64, ptr {len_ptr}"));
    ir.line(format!("{idx_ok} = icmp ult i64 {index}, {alen}"));
    ir.line(format!("{both_ok} = and i1 {tag_ok}, {idx_ok}"));
    ir.line(format!(
        "br i1 {both_ok}, label %{do_fast}, label %{do_slow}"
    ));

    ir.label(&do_fast);
    let data = ir.tmp();
    let elem_ptr = ir.tmp();
    let fast_val = ir.tmp();
    ir.line(format!("{data} = load ptr, ptr {slot_ptr}"));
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

    ir.label(&do_slow);
    emit_flush_steps_to_global(ir);
    let slow_val = ir.tmp();
    ir.line(format!(
        "{slow_val} = call i64 @invar_array_index_v1(i64 {array}, i64 {index}, i32 {start}, i32 {end})"
    ));
    ir.line(format!("br label %{done}"));

    ir.label(&done);
    let res = ir.tmp();
    ir.line(format!(
        "{res} = phi i64 [ {fast_val}, %{do_fast} ], [ {slow_val}, %{do_slow} ]"
    ));
    Ok(res)
}

pub(super) fn emit_store_index_inline(
    ir: &mut Ir<'_>,
    handle: &str,
    index: &str,
    value: &str,
    local_ty: Option<&Type>,
    at: Span,
) -> Result<(), String> {
    let (start, end) = ir.site(at)?;
    let Some(expected_tag) = local_ty.and_then(fast_tag) else {
        emit_flush_steps_to_global(ir);
        ir.line(format!(
            "call void @invar_array_store_v1(i64 {handle}, i64 {index}, i64 {value}, i32 {start}, i32 {end})"
        ));
        return Ok(());
    };
    let slot_idx = ir.tmp();
    let flen = ir.tmp();
    let in_tbl = ir.tmp();
    let check_slot = ir.fresh("st_slot");
    let do_fast = ir.fresh("st_fast");
    let do_slow = ir.fresh("st_slow");
    let done = ir.fresh("st_done");

    ir.line(format!("{slot_idx} = sub i64 {handle}, 1"));
    ir.line(format!("{flen} = load i64, ptr @invar_fast_len_v1"));
    ir.line(format!("{in_tbl} = icmp ult i64 {slot_idx}, {flen}"));
    ir.line(format!(
        "br i1 {in_tbl}, label %{check_slot}, label %{do_slow}"
    ));

    ir.label(&check_slot);
    let fptr = ir.tmp();
    let slot_ptr = ir.tmp();
    let tag_ptr = ir.tmp();
    let tag = ir.tmp();
    let tag_ok = ir.tmp();
    let len_ptr = ir.tmp();
    let alen = ir.tmp();
    let idx_ok = ir.tmp();
    let both_ok = ir.tmp();
    ir.line(format!("{fptr} = load ptr, ptr @invar_fast_ptr_v1"));
    ir.line(format!(
        "{slot_ptr} = getelementptr {{ ptr, i64, i32, i32 }}, ptr {fptr}, i64 {slot_idx}"
    ));
    ir.line(format!(
        "{tag_ptr} = getelementptr {{ ptr, i64, i32, i32 }}, ptr {slot_ptr}, i32 0, i32 2"
    ));
    ir.line(format!("{tag} = load i32, ptr {tag_ptr}"));
    ir.line(format!("{tag_ok} = icmp eq i32 {tag}, {expected_tag}"));
    ir.line(format!(
        "{len_ptr} = getelementptr {{ ptr, i64, i32, i32 }}, ptr {slot_ptr}, i32 0, i32 1"
    ));
    ir.line(format!("{alen} = load i64, ptr {len_ptr}"));
    ir.line(format!("{idx_ok} = icmp ult i64 {index}, {alen}"));
    ir.line(format!("{both_ok} = and i1 {tag_ok}, {idx_ok}"));
    ir.line(format!(
        "br i1 {both_ok}, label %{do_fast}, label %{do_slow}"
    ));

    ir.label(&do_fast);
    let data = ir.tmp();
    let elem_ptr = ir.tmp();
    ir.line(format!("{data} = load ptr, ptr {slot_ptr}"));
    match expected_tag {
        1 | 2 => {
            let narrow = ir.tmp();
            ir.line(format!(
                "{elem_ptr} = getelementptr i32, ptr {data}, i64 {index}"
            ));
            ir.line(format!("{narrow} = trunc i64 {value} to i32"));
            ir.line(format!("store i32 {narrow}, ptr {elem_ptr}"));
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

    ir.label(&do_slow);
    emit_flush_steps_to_global(ir);
    ir.line(format!(
        "call void @invar_array_store_v1(i64 {handle}, i64 {index}, i64 {value}, i32 {start}, i32 {end})"
    ));
    ir.line(format!("br label %{done}"));

    ir.label(&done);
    Ok(())
}

pub(super) fn emit_length_inline(ir: &mut Ir<'_>, handle: &str, local_ty: Option<&Type>) -> String {
    let Some(expected_tag) = local_ty.and_then(fast_tag) else {
        emit_flush_steps_to_global(ir);
        let value = ir.tmp();
        ir.line(format!(
            "{value} = call i64 @invar_array_len_v1(i64 {handle})"
        ));
        return value;
    };
    let slot_idx = ir.tmp();
    let flen = ir.tmp();
    let in_tbl = ir.tmp();
    let check_slot = ir.fresh("len_slot");
    let do_fast = ir.fresh("len_fast");
    let do_slow = ir.fresh("len_slow");
    let done = ir.fresh("len_done");

    ir.line(format!("{slot_idx} = sub i64 {handle}, 1"));
    ir.line(format!("{flen} = load i64, ptr @invar_fast_len_v1"));
    ir.line(format!("{in_tbl} = icmp ult i64 {slot_idx}, {flen}"));
    ir.line(format!(
        "br i1 {in_tbl}, label %{check_slot}, label %{do_slow}"
    ));

    ir.label(&check_slot);
    let fptr = ir.tmp();
    let slot_ptr = ir.tmp();
    let tag_ptr = ir.tmp();
    let tag = ir.tmp();
    let tag_ok = ir.tmp();
    ir.line(format!("{fptr} = load ptr, ptr @invar_fast_ptr_v1"));
    ir.line(format!(
        "{slot_ptr} = getelementptr {{ ptr, i64, i32, i32 }}, ptr {fptr}, i64 {slot_idx}"
    ));
    ir.line(format!(
        "{tag_ptr} = getelementptr {{ ptr, i64, i32, i32 }}, ptr {slot_ptr}, i32 0, i32 2"
    ));
    ir.line(format!("{tag} = load i32, ptr {tag_ptr}"));
    ir.line(format!("{tag_ok} = icmp eq i32 {tag}, {expected_tag}"));
    ir.line(format!(
        "br i1 {tag_ok}, label %{do_fast}, label %{do_slow}"
    ));

    ir.label(&do_fast);
    let len_ptr = ir.tmp();
    let fast_len = ir.tmp();
    ir.line(format!(
        "{len_ptr} = getelementptr {{ ptr, i64, i32, i32 }}, ptr {slot_ptr}, i32 0, i32 1"
    ));
    ir.line(format!("{fast_len} = load i64, ptr {len_ptr}"));
    ir.line(format!("br label %{done}"));

    ir.label(&do_slow);
    emit_flush_steps_to_global(ir);
    let slow_len = ir.tmp();
    ir.line(format!(
        "{slow_len} = call i64 @invar_array_len_v1(i64 {handle})"
    ));
    ir.line(format!("br label %{done}"));

    ir.label(&done);
    let res = ir.tmp();
    ir.line(format!(
        "{res} = phi i64 [ {fast_len}, %{do_fast} ], [ {slow_len}, %{do_slow} ]"
    ));
    res
}

fn llvm_bytes_literal(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 3 + 4);
    out.push_str("c\"");
    for &b in bytes {
        let _ = write!(out, "\\{b:02X}");
    }
    out.push('"');
    out
}

pub(super) fn emit_metadata_globals(
    output: &mut String,
    names: &[String],
    blobs: &[(Vec<u8>, bool)],
) -> Result<(), String> {
    let fmt_err = |_| error("native metadata IR formatting failed");
    for (i, name) in names.iter().enumerate() {
        let b = name.as_bytes();
        let lit = llvm_bytes_literal(b);
        writeln!(
            output,
            "@.invar_mn_{i} = private unnamed_addr constant [{} x i8] {lit}",
            b.len()
        )
        .map_err(fmt_err)?;
    }
    if names.is_empty() {
        writeln!(
            output,
            "@invar_meta_names_data = constant [1 x {{ ptr, i64 }}] zeroinitializer"
        )
        .map_err(fmt_err)?;
    } else {
        write!(
            output,
            "@invar_meta_names_data = constant [{} x {{ ptr, i64 }}] [",
            names.len()
        )
        .map_err(fmt_err)?;
        for (i, name) in names.iter().enumerate() {
            if i > 0 {
                output.push_str(", ");
            }
            write!(
                output,
                "{{ ptr, i64 }} {{ ptr @.invar_mn_{i}, i64 {} }}",
                name.len()
            )
            .map_err(fmt_err)?;
        }
        output.push_str("]\n");
    }
    writeln!(
        output,
        "@invar_meta_names_len = constant i64 {}",
        names.len()
    )
    .map_err(fmt_err)?;

    for (i, (bytes, _)) in blobs.iter().enumerate() {
        let lit = llvm_bytes_literal(bytes);
        writeln!(
            output,
            "@.invar_mb_{i} = private unnamed_addr constant [{} x i8] {lit}",
            bytes.len()
        )
        .map_err(fmt_err)?;
    }
    if blobs.is_empty() {
        writeln!(
            output,
            "@invar_meta_blobs_data = constant [1 x {{ ptr, i64, i64 }}] zeroinitializer"
        )
        .map_err(fmt_err)?;
    } else {
        write!(
            output,
            "@invar_meta_blobs_data = constant [{} x {{ ptr, i64, i64 }}] [",
            blobs.len()
        )
        .map_err(fmt_err)?;
        for (i, (bytes, text)) in blobs.iter().enumerate() {
            if i > 0 {
                output.push_str(", ");
            }
            write!(
                output,
                "{{ ptr, i64, i64 }} {{ ptr @.invar_mb_{i}, i64 {}, i64 {} }}",
                bytes.len(),
                u8::from(*text)
            )
            .map_err(fmt_err)?;
        }
        output.push_str("]\n");
    }
    writeln!(
        output,
        "@invar_meta_blobs_len = constant i64 {}",
        blobs.len()
    )
    .map_err(fmt_err)?;
    Ok(())
}
