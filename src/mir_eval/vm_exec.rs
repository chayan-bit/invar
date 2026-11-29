//! Execution loop for [`super::vm::CompiledFn`].

use super::frame::Slots;
use super::vm::{ArithKind, CmpKind, CompiledFn, FastOp, FastTerm};
use super::*;

#[inline(always)]
fn fast_copy(val: &Value) -> Value {
    match val {
        Value::I32(v) => Value::I32(*v),
        Value::U32(v) => Value::U32(*v),
        Value::F32(v) => Value::F32(*v),
        Value::F64(v) => Value::F64(*v),
        Value::Bool(v) => Value::Bool(*v),
        Value::Unit => Value::Unit,
        other => copied(other),
    }
}

#[inline(always)]
fn eval_arith(op: ArithKind, a: &Value, b: &Value, span: Span) -> Result<Value, EvalError> {
    match (a, b, op) {
        (Value::I32(l), Value::I32(r), ArithKind::Add) => l
            .checked_add(*r)
            .map(Value::I32)
            .ok_or(trap(TrapCategory::IntegerOverflow, span)),
        (Value::I32(l), Value::I32(r), ArithKind::Sub) => l
            .checked_sub(*r)
            .map(Value::I32)
            .ok_or(trap(TrapCategory::IntegerOverflow, span)),
        (Value::I32(l), Value::I32(r), ArithKind::Mul) => l
            .checked_mul(*r)
            .map(Value::I32)
            .ok_or(trap(TrapCategory::IntegerOverflow, span)),
        (Value::I32(l), Value::I32(r), ArithKind::Div) => {
            if *r == 0 {
                Err(trap(TrapCategory::DivisionByZero, span))
            } else {
                l.checked_div(*r)
                    .map(Value::I32)
                    .ok_or(trap(TrapCategory::IntegerOverflow, span))
            }
        }
        (Value::I32(l), Value::I32(r), ArithKind::Rem) => {
            if *r == 0 {
                Err(trap(TrapCategory::DivisionByZero, span))
            } else if *l == i32::MIN && *r == -1 {
                Ok(Value::I32(0))
            } else {
                Ok(Value::I32(l % r))
            }
        }
        (Value::U32(l), Value::U32(r), ArithKind::Add) => l
            .checked_add(*r)
            .map(Value::U32)
            .ok_or(trap(TrapCategory::IntegerOverflow, span)),
        (Value::U32(l), Value::U32(r), ArithKind::Sub) => l
            .checked_sub(*r)
            .map(Value::U32)
            .ok_or(trap(TrapCategory::IntegerOverflow, span)),
        (Value::U32(l), Value::U32(r), ArithKind::Mul) => l
            .checked_mul(*r)
            .map(Value::U32)
            .ok_or(trap(TrapCategory::IntegerOverflow, span)),
        (Value::U32(l), Value::U32(r), ArithKind::Div) => {
            if *r == 0 {
                Err(trap(TrapCategory::DivisionByZero, span))
            } else {
                Ok(Value::U32(l / r))
            }
        }
        (Value::U32(l), Value::U32(r), ArithKind::Rem) => {
            if *r == 0 {
                Err(trap(TrapCategory::DivisionByZero, span))
            } else {
                Ok(Value::U32(l % r))
            }
        }
        _ => {
            let bop = match op {
                ArithKind::Add => BinaryOp::Add,
                ArithKind::Sub => BinaryOp::Sub,
                ArithKind::Mul => BinaryOp::Mul,
                ArithKind::Div => BinaryOp::Div,
                ArithKind::Rem => BinaryOp::Rem,
            };
            binary(bop, fast_copy(a), fast_copy(b), span)
        }
    }
}

#[inline(always)]
fn eval_cmp(op: CmpKind, a: &Value, b: &Value) -> Result<Value, EvalError> {
    let truth = match (a, b, op) {
        (Value::I32(l), Value::I32(r), CmpKind::Eq) => l == r,
        (Value::I32(l), Value::I32(r), CmpKind::Ne) => l != r,
        (Value::I32(l), Value::I32(r), CmpKind::Lt) => l < r,
        (Value::I32(l), Value::I32(r), CmpKind::Le) => l <= r,
        (Value::I32(l), Value::I32(r), CmpKind::Gt) => l > r,
        (Value::I32(l), Value::I32(r), CmpKind::Ge) => l >= r,
        (Value::U32(l), Value::U32(r), CmpKind::Eq) => l == r,
        (Value::U32(l), Value::U32(r), CmpKind::Ne) => l != r,
        (Value::U32(l), Value::U32(r), CmpKind::Lt) => l < r,
        (Value::U32(l), Value::U32(r), CmpKind::Le) => l <= r,
        (Value::U32(l), Value::U32(r), CmpKind::Gt) => l > r,
        (Value::U32(l), Value::U32(r), CmpKind::Ge) => l >= r,
        (Value::Bool(l), Value::Bool(r), CmpKind::Eq) => l == r,
        (Value::Bool(l), Value::Bool(r), CmpKind::Ne) => l != r,
        _ => {
            let bop = match op {
                CmpKind::Eq => BinaryOp::Eq,
                CmpKind::Ne => BinaryOp::Ne,
                CmpKind::Lt => BinaryOp::Lt,
                CmpKind::Le => BinaryOp::Le,
                CmpKind::Gt => BinaryOp::Gt,
                CmpKind::Ge => BinaryOp::Ge,
            };
            return binary(bop, fast_copy(a), fast_copy(b), Span { start: 0, end: 0 });
        }
    };
    Ok(Value::Bool(truth))
}

#[inline(always)]
fn index_fast(array: &Value, index: u32, span: Span) -> Result<Value, EvalError> {
    let i = index as usize;
    match array {
        Value::ArrayI32(v) => v
            .borrow()
            .get(i)
            .copied()
            .map(Value::I32)
            .ok_or(trap(TrapCategory::IndexOutOfBounds, span)),
        Value::ArrayU32(v) => v
            .borrow()
            .get(i)
            .copied()
            .map(Value::U32)
            .ok_or(trap(TrapCategory::IndexOutOfBounds, span)),
        Value::ArrayF32(v) => v
            .borrow()
            .get(i)
            .copied()
            .map(Value::F32)
            .ok_or(trap(TrapCategory::IndexOutOfBounds, span)),
        Value::ArrayF64(v) => v
            .borrow()
            .get(i)
            .copied()
            .map(Value::F64)
            .ok_or(trap(TrapCategory::IndexOutOfBounds, span)),
        Value::ArrayBool(v) => v
            .borrow()
            .get(i)
            .copied()
            .map(Value::Bool)
            .ok_or(trap(TrapCategory::IndexOutOfBounds, span)),
        _ => indexed(array, index, span),
    }
}

#[inline(always)]
fn store_index_fast(
    slot: &mut Option<Value>,
    index: u32,
    value: Value,
    span: Span,
) -> Result<(), EvalError> {
    let i = index as usize;
    match (slot.as_ref(), &value) {
        (Some(Value::ArrayI32(v)), Value::I32(x)) => v
            .borrow_mut()
            .get_mut(i)
            .map(|e| *e = *x)
            .ok_or(trap(TrapCategory::IndexOutOfBounds, span)),
        (Some(Value::ArrayU32(v)), Value::U32(x)) => v
            .borrow_mut()
            .get_mut(i)
            .map(|e| *e = *x)
            .ok_or(trap(TrapCategory::IndexOutOfBounds, span)),
        (Some(Value::ArrayF32(v)), Value::F32(x)) => v
            .borrow_mut()
            .get_mut(i)
            .map(|e| *e = *x)
            .ok_or(trap(TrapCategory::IndexOutOfBounds, span)),
        (Some(Value::ArrayF64(v)), Value::F64(x)) => v
            .borrow_mut()
            .get_mut(i)
            .map(|e| *e = *x)
            .ok_or(trap(TrapCategory::IndexOutOfBounds, span)),
        (Some(Value::ArrayBool(v)), Value::Bool(x)) => v
            .borrow_mut()
            .get_mut(i)
            .map(|e| *e = *x)
            .ok_or(trap(TrapCategory::IndexOutOfBounds, span)),
        _ => {
            let target = slot
                .as_mut()
                .ok_or_else(|| tool("MIR_PLACE", "unavailable verified MIR array"))?;
            store_index(target, index, value, span)
        }
    }
}

fn export_frame(
    compiled: &CompiledFn,
    slots: &mut [Slot],
    values: &mut Vec<Option<Value>>,
) -> Frame {
    let mut map = Slots::default();
    for (i, slot) in slots.iter_mut().enumerate() {
        if slot.value.is_some() {
            map.insert(
                compiled.slot_names[i].clone(),
                Slot {
                    value: slot.value.take(),
                    owned: slot.owned,
                },
            );
        }
    }
    Frame {
        slots: map,
        values: std::mem::take(values),
    }
}

fn import_frame(
    compiled: &CompiledFn,
    frame: Frame,
    slots: &mut [Slot],
    values: &mut Vec<Option<Value>>,
) {
    *values = frame.values;
    let mut frame_slots = frame.slots;
    for (i, slot) in slots.iter_mut().enumerate() {
        if let Some(s) = frame_slots.remove(&compiled.slot_names[i]) {
            *slot = s;
        } else {
            slot.value = None;
        }
    }
}

impl Interpreter<'_> {
    pub(super) fn run_compiled(
        &mut self,
        fn_idx: usize,
        function: &Function,
        args: Vec<Value>,
    ) -> Result<Value, EvalError> {
        let compiled = self.compiled_fn(fn_idx, function);
        let mut slots: Vec<Slot> = compiled
            .slot_owned_default
            .iter()
            .map(|&owned| Slot { value: None, owned })
            .collect();
        for (&(slot_idx, owned), val) in compiled.param_slots.iter().zip(args) {
            slots[slot_idx] = Slot {
                value: Some(val),
                owned,
            };
        }
        let mut values: Vec<Option<Value>> = (0..=compiled.max_val).map(|_| None).collect();
        let mut goto_buf: Vec<Value> = Vec::new();
        let mut block_id = function.entry;
        let mut definitions = None;

        loop {
            if let Some(Some(fl)) = compiled.fast_loops.get(block_id)
                && let Some(next_block) = super::fast_loop_exec::try_exec(
                    fl,
                    self.provider.is_some(),
                    self.fuel_limit,
                    &mut self.steps_used,
                    &mut slots,
                    &mut values,
                )?
            {
                block_id = next_block;
                continue;
            }
            let cblock = compiled
                .blocks
                .get(block_id)
                .ok_or_else(|| tool("MIR_BLOCK", "missing verified block"))?;
            for op in &cblock.ops {
                match op {
                    FastOp::TickN(n) => {
                        if self.fuel_limit - self.steps_used < *n {
                            self.steps_used = self.fuel_limit;
                            return Err(EvalError::EvaluationLimit {
                                fuel_limit: self.fuel_limit,
                                steps_used: self.steps_used,
                            });
                        }
                        self.steps_used += *n;
                    }
                    FastOp::ConstI32(dst, v) => values[*dst] = Some(Value::I32(*v)),
                    FastOp::ConstU32(dst, v) => values[*dst] = Some(Value::U32(*v)),
                    FastOp::ConstF32(dst, v) => values[*dst] = Some(Value::F32(*v)),
                    FastOp::ConstF64(dst, v) => values[*dst] = Some(Value::F64(*v)),
                    FastOp::ConstBool(dst, v) => values[*dst] = Some(Value::Bool(*v)),
                    FastOp::ReadLocal(dst, s) => {
                        let v = slots[*s]
                            .value
                            .as_ref()
                            .ok_or_else(|| tool("MIR_PLACE", "unavailable verified MIR place"))?;
                        values[*dst] = Some(fast_copy(v));
                    }
                    FastOp::StoreScalarLocal(s, src) => {
                        let v = values[*src]
                            .as_ref()
                            .ok_or_else(|| tool("MIR_VALUE", "missing verified MIR value"))?;
                        slots[*s].value = Some(fast_copy(v));
                    }
                    FastOp::StoreOwnedLocal(s, src) => {
                        let v = values[*src]
                            .as_ref()
                            .map(fast_copy)
                            .ok_or_else(|| tool("MIR_VALUE", "missing verified MIR value"))?;
                        let old = slots[*s]
                            .value
                            .replace(v)
                            .ok_or_else(|| tool("MIR_PLACE", "moved store place"))?;
                        record_cleanup(
                            &mut self.trace,
                            &mut self.live_elements,
                            &compiled.slot_names[*s],
                            &old,
                        )?;
                    }
                    FastOp::ArrayRefLocal(dst, s) => {
                        let v = slots[*s]
                            .value
                            .as_ref()
                            .ok_or_else(|| tool("MIR_PLACE", "unavailable verified MIR place"))?;
                        values[*dst] = Some(match v {
                            Value::ArrayI32(a) => Value::ArrayI32(Rc::clone(a)),
                            Value::ArrayU32(a) => Value::ArrayU32(Rc::clone(a)),
                            Value::ArrayF32(a) => Value::ArrayF32(Rc::clone(a)),
                            Value::ArrayF64(a) => Value::ArrayF64(Rc::clone(a)),
                            Value::ArrayBool(a) => Value::ArrayBool(Rc::clone(a)),
                            Value::Bytes(a) => Value::Bytes(Rc::clone(a)),
                            Value::Text(a) => Value::Text(Rc::clone(a)),
                            Value::ViewI32(a, r) => Value::ViewI32(Rc::clone(a), *r),
                            Value::ViewU32(a, r) => Value::ViewU32(Rc::clone(a), *r),
                            _ => return Err(tool("MIR_TYPE", "array reference on scalar place")),
                        });
                    }
                    FastOp::LenLocal(dst, s) => {
                        let v = slots[*s]
                            .value
                            .as_ref()
                            .ok_or_else(|| tool("MIR_PLACE", "unavailable verified MIR place"))?;
                        let len = array_length(v)?;
                        values[*dst] = Some(Value::U32(mir_len_u32(len)?));
                    }
                    FastOp::IndexLocal {
                        dst,
                        slot,
                        idx,
                        span,
                    } => {
                        let Some(Value::U32(i)) = values[*idx] else {
                            return Err(tool("MIR_TYPE", "index must be u32"));
                        };
                        let arr = slots[*slot]
                            .value
                            .as_ref()
                            .ok_or_else(|| tool("MIR_PLACE", "unavailable verified MIR place"))?;
                        values[*dst] = Some(index_fast(arr, i, *span)?);
                    }
                    FastOp::IndexVal {
                        dst,
                        arr,
                        idx,
                        span,
                    } => {
                        let Some(Value::U32(i)) = values[*idx] else {
                            return Err(tool("MIR_TYPE", "index must be u32"));
                        };
                        let a = values[*arr]
                            .as_ref()
                            .ok_or_else(|| tool("MIR_VALUE", "missing verified MIR value"))?;
                        values[*dst] = Some(index_fast(a, i, *span)?);
                    }
                    FastOp::StoreIndexLocal {
                        slot,
                        idx,
                        val,
                        span,
                    } => {
                        let Some(Value::U32(i)) = values[*idx] else {
                            return Err(tool("MIR_TYPE", "index must be u32"));
                        };
                        let v = values[*val]
                            .as_ref()
                            .map(fast_copy)
                            .ok_or_else(|| tool("MIR_VALUE", "missing verified MIR value"))?;
                        store_index_fast(&mut slots[*slot].value, i, v, *span)?;
                    }
                    FastOp::Arith {
                        dst,
                        op,
                        left,
                        right,
                        span,
                    } => {
                        let a = values[*left]
                            .as_ref()
                            .ok_or_else(|| tool("MIR_VALUE", "missing verified MIR value"))?;
                        let b = values[*right]
                            .as_ref()
                            .ok_or_else(|| tool("MIR_VALUE", "missing verified MIR value"))?;
                        values[*dst] = Some(eval_arith(*op, a, b, *span)?);
                    }
                    FastOp::Cmp {
                        dst,
                        op,
                        left,
                        right,
                    } => {
                        let a = values[*left]
                            .as_ref()
                            .ok_or_else(|| tool("MIR_VALUE", "missing verified MIR value"))?;
                        let b = values[*right]
                            .as_ref()
                            .ok_or_else(|| tool("MIR_VALUE", "missing verified MIR value"))?;
                        values[*dst] = Some(eval_cmp(*op, a, b)?);
                    }
                    FastOp::NotBool(dst, src) => {
                        let Some(Value::Bool(b)) = values[*src] else {
                            return Err(tool("MIR_TYPE", "invalid unary operand"));
                        };
                        values[*dst] = Some(Value::Bool(!b));
                    }
                    FastOp::WrapU32 {
                        dst,
                        mul,
                        left,
                        right,
                    } => {
                        let (Some(Value::U32(a)), Some(Value::U32(b))) =
                            (&values[*left], &values[*right])
                        else {
                            return Err(tool("MIR_TYPE", "invalid wrapping u32 operand"));
                        };
                        values[*dst] = Some(Value::U32(if *mul {
                            a.wrapping_mul(*b)
                        } else {
                            a.wrapping_add(*b)
                        }));
                    }
                    FastOp::ForNext { dst, src } => {
                        let Some(Value::U32(v)) = values[*src] else {
                            return Err(tool("MIR_FOR", "invalid for induction value"));
                        };
                        let next = v
                            .checked_add(1)
                            .ok_or_else(|| tool("MIR_FOR", "for induction overflowed u32"))?;
                        values[*dst] = Some(Value::U32(next));
                    }
                    FastOp::BindLocal(s, src) => {
                        let v = values[*src]
                            .as_ref()
                            .map(fast_copy)
                            .ok_or_else(|| tool("MIR_VALUE", "missing verified MIR value"))?;
                        slots[*s] = Slot {
                            value: Some(v),
                            owned: true,
                        };
                    }
                    FastOp::Neg { dst, src, span } => {
                        let v = match values[*src].as_ref() {
                            Some(Value::I32(x)) => x
                                .checked_neg()
                                .map(Value::I32)
                                .ok_or(trap(TrapCategory::IntegerOverflow, *span))?,
                            Some(Value::F32(x)) => {
                                Value::F32(crate::numeric_contract::F32Bits::from_bits(
                                    x.to_bits() ^ 0x8000_0000,
                                ))
                            }
                            Some(Value::F64(x)) => {
                                Value::F64(crate::numeric_contract::F64Bits::from_bits(
                                    x.to_bits() ^ 0x8000_0000_0000_0000,
                                ))
                            }
                            _ => {
                                return Err(tool("MIR_TYPE", "invalid verified unary neg operand"));
                            }
                        };
                        values[*dst] = Some(v);
                    }
                    FastOp::DropScalars(drop_slots) => {
                        for &s in drop_slots {
                            slots[s].value = None;
                        }
                    }
                    FastOp::DropLocals(drop_slots) => {
                        for &s in drop_slots {
                            let slot = &mut slots[s];
                            if slot.owned
                                && let Some(old) = slot.value.take()
                            {
                                record_cleanup(
                                    &mut self.trace,
                                    &mut self.live_elements,
                                    &compiled.slot_names[s],
                                    &old,
                                )?;
                            } else {
                                slot.value = None;
                            }
                        }
                    }
                    FastOp::Slow(instr_idx) => {
                        let inst = &function.blocks[block_id].instructions[*instr_idx];
                        let mut frame = export_frame(&compiled, &mut slots, &mut values);
                        let res = match &inst.kind {
                            Operation::Call { name, args }
                                if crate::fsum::Kind::from_name(name).is_some() =>
                            {
                                self.reduce(function, name, args, inst.span, &frame)
                                    .map(Some)
                            }
                            Operation::Call { name, args }
                                if crate::extremum::Kind::from_name(name).is_some() =>
                            {
                                self.extremum(function, name, args, inst.span, &frame)
                                    .map(Some)
                            }
                            kind => self.operation(
                                &function.name,
                                kind,
                                inst.output.as_ref().map(|(_, ty)| ty),
                                inst.span,
                                &mut frame,
                            ),
                        };
                        import_frame(&compiled, frame, &mut slots, &mut values);
                        let val = res?;
                        match (&inst.output, val) {
                            (Some((id, _)), Some(v)) => {
                                if *id >= values.len() {
                                    values.resize_with(*id + 1, || None);
                                }
                                values[*id] = Some(v);
                            }
                            (None, None) => {}
                            _ => return Err(tool("MIR_VALUE", "operation output mismatch")),
                        }
                    }
                }
            }

            match &cblock.term {
                FastTerm::Goto {
                    target,
                    src_args,
                    dst_params,
                } => {
                    if src_args.len() == 1 {
                        let v = values[src_args[0]]
                            .as_ref()
                            .map(fast_copy)
                            .ok_or_else(|| tool("MIR_VALUE", "missing verified MIR value"))?;
                        if let Some(&dst) = dst_params.first() {
                            values[dst] = Some(v);
                        }
                    } else if !src_args.is_empty() {
                        goto_buf.clear();
                        for &src in src_args {
                            let v = values[src]
                                .as_ref()
                                .map(fast_copy)
                                .ok_or_else(|| tool("MIR_VALUE", "missing verified MIR value"))?;
                            goto_buf.push(v);
                        }
                        for (&dst, v) in dst_params.iter().zip(goto_buf.drain(..)) {
                            values[dst] = Some(v);
                        }
                    }
                    block_id = *target;
                }
                FastTerm::Branch {
                    condition,
                    yes,
                    no,
                    span,
                    loop_iv,
                } => {
                    let truth = matches!(values[*condition], Some(Value::Bool(true)));
                    if self.provider.is_none() {
                        block_id = if truth { *yes } else { *no };
                        continue;
                    }
                    // Fast guard: live_loop only triggers when loop_iv == 0 (or empty_pair).
                    let maybe_live = if truth {
                        loop_iv.is_some_and(|iv| matches!(values[iv], Some(Value::U32(0))))
                    } else {
                        crate::pair_reduction::reduction_in(
                            function,
                            definitions
                                .get_or_insert_with(|| crate::counted::definitions(function)),
                            block_id,
                        )
                        .is_ok()
                    };
                    if !maybe_live {
                        block_id = if truth { *yes } else { *no };
                        continue;
                    }
                    let mut frame = export_frame(&compiled, &mut slots, &mut values);
                    let block = &function.blocks[block_id];
                    let live = live_loop(
                        function,
                        block,
                        *yes,
                        *condition,
                        *span,
                        &frame,
                        self.fuel_limit.saturating_sub(self.steps_used),
                    );
                    let bulk = if let (Some(provider), Some(live)) = (self.provider.as_mut(), live)
                    {
                        provider(&live)?
                    } else {
                        None
                    };
                    let applied = match bulk.as_ref() {
                        Some(plan) => {
                            let before = self.used_overrides;
                            let applied = self.apply_override(
                                function, block, *condition, *yes, &mut frame, plan,
                            );
                            self.published.push(self.used_overrides != before);
                            applied
                        }
                        None => Ok(false),
                    };
                    import_frame(&compiled, frame, &mut slots, &mut values);
                    let applied = applied?;
                    block_id = if applied || !truth { *no } else { *yes };
                }
                FastTerm::Return { value, cleanup } => {
                    let result = match value {
                        Some(id) => values[*id]
                            .as_ref()
                            .map(fast_copy)
                            .ok_or_else(|| tool("MIR_VALUE", "missing verified MIR value"))?,
                        None => Value::Unit,
                    };
                    for &s in cleanup {
                        let slot = &mut slots[s];
                        if slot.owned
                            && let Some(old) = slot.value.take()
                        {
                            record_cleanup(
                                &mut self.trace,
                                &mut self.live_elements,
                                &compiled.slot_names[s],
                                &old,
                            )?;
                        } else {
                            slot.value = None;
                        }
                    }
                    return Ok(result);
                }
            }
        }
    }
}
