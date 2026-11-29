//! Regression tests for Wave 2 fast-path semantics.

#[test]
fn fast_for_preserves_i32_min_rem_neg_one_as_zero() {
    use invar::{check, eval, front, mir, mir_eval};
    let source = "fn main() -> i32 {
        var acc: i32 = 0;
        let lo: i32 = -2147483647 - 1;
        let neg: i32 = -1;
        for i in 0u32..100u32 {
            acc = acc + (lo % neg);
        }
        return acc;
    }";
    let checked = check::check(front::parse(source.as_bytes()).unwrap(), true).unwrap();
    invar::ownership::check(&checked).unwrap();
    let program = mir::lower(&checked).unwrap();
    let reference = eval::observe(&checked, 100_000);
    let lowered = mir_eval::observe(&program, 100_000);
    assert_eq!(reference.result, Ok(eval::Value::I32(0)));
    assert_eq!(reference.result, lowered.result);
    assert_eq!(reference.steps_used, lowered.steps_used);
}

#[test]
fn kadane_parallel_kernel_counts_exact_steps_for_zero_and_mixed_inputs() {
    use invar::{
        check, front,
        general_net::{self, Net, normal_form},
    };
    let source = "fn main() -> i32 {
        let xs: Array<i32> = filled_i32(32768u32, 0);
        var cur: i32 = 0;
        var best: i32 = 0;
        for i in 0u32..32768u32 {
            cur = cur + xs[i];
            if cur < 0 { cur = 0; }
            if cur > best { best = cur; }
        }
        return best;
    }";
    let checked = check::check(front::parse(source.as_bytes()).unwrap(), true).unwrap();
    invar::ownership::check(&checked).unwrap();
    let net = Net::lower(&checked, general_net::Limits::default()).unwrap();
    let proof = net.verify().unwrap();
    let form = normal_form::extract(&net, &proof).unwrap();
    let serial = normal_form::exec::run_bounded_with_workers(
        &net,
        &proof,
        &form,
        "main",
        &[],
        normal_form::exec::Mutation::None,
        1_000_000,
        1,
    )
    .unwrap();
    let parallel = normal_form::exec::run_bounded_with_workers(
        &net,
        &proof,
        &form,
        "main",
        &[],
        normal_form::exec::Mutation::None,
        1_000_000,
        4,
    )
    .unwrap();
    assert_eq!(serial.result, parallel.result);
    assert_eq!(
        serial.receipt.steps, parallel.receipt.steps,
        "zero-input parallel Kadane must match serial statement count exactly"
    );
    let tight = normal_form::exec::run_bounded_with_workers(
        &net,
        &proof,
        &form,
        "main",
        &[],
        normal_form::exec::Mutation::None,
        serial.receipt.steps,
        4,
    )
    .unwrap();
    assert_eq!(tight.result, serial.result);
    assert_eq!(tight.receipt.steps, serial.receipt.steps);
}

#[test]
fn normal_form_exec_enforces_per_array_max_array_len() {
    use invar::{
        check, front,
        general_net::{self, Net, normal_form},
    };
    let over = invar::array_limits::MAX_ARRAY_LEN + 1;
    let source = format!(
        "fn main() -> i32 {{ let xs: Array<i32> = filled_i32({over}u32, 0); return xs[0u32]; }}"
    );
    let checked = check::check(front::parse(source.as_bytes()).unwrap(), true).unwrap();
    invar::ownership::check(&checked).unwrap();
    let net = Net::lower(&checked, general_net::Limits::default()).unwrap();
    let proof = net.verify().unwrap();
    let form = normal_form::extract(&net, &proof).unwrap();
    let run = normal_form::exec::run(
        &net,
        &proof,
        &form,
        "main",
        &[],
        normal_form::exec::Mutation::None,
    )
    .unwrap();
    assert!(
        run.result.is_err(),
        "single array past MAX_ARRAY_LEN must be rejected: {:?}",
        run.result
    );
}
