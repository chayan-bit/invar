#![forbid(unsafe_code)]
#![allow(clippy::duplicate_mod, clippy::module_inception)]

#[path = "cli/main.rs"]
mod cli;
#[path = "contraction/main.rs"]
mod contraction;
#[path = "contraction_emitter/main.rs"]
mod contraction_emitter;
#[path = "device/main.rs"]
mod device;
#[path = "device_reductions_scans.rs"]
mod device_reductions_scans;
#[path = "diagnostics/main.rs"]
mod diagnostics;
#[path = "editor_grammar.rs"]
mod editor_grammar;
#[path = "exports/main.rs"]
mod exports;
#[path = "family_lowerings.rs"]
mod family_lowerings;
#[path = "fsum_math_sort_spatial/main.rs"]
mod fsum_math_sort_spatial;
#[path = "indexed/main.rs"]
mod indexed;
#[path = "issue_m3_06_metal/main.rs"]
mod issue_m3_06_metal;
#[path = "language/main.rs"]
mod language;
#[path = "law_collective/main.rs"]
mod law_collective;
#[path = "laws_prover/main.rs"]
mod laws_prover;
#[path = "limits/main.rs"]
mod limits;
#[path = "mir/main.rs"]
mod mir;
#[path = "numeric_layout/main.rs"]
mod numeric_layout;
#[path = "numeric_tiers/main.rs"]
mod numeric_tiers;
#[path = "robotics/main.rs"]
mod robotics;
#[path = "schedule_cpu/main.rs"]
mod schedule_cpu;
#[path = "schedule_tuning.rs"]
mod schedule_tuning;
#[path = "segmented/main.rs"]
mod segmented;
#[path = "spec_budget.rs"]
mod spec_budget;
#[path = "spec_examples.rs"]
mod spec_examples;
#[path = "summary/main.rs"]
mod summary;
#[path = "transpose_stencil/main.rs"]
mod transpose_stencil;
