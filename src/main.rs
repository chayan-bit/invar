#![forbid(unsafe_code)]

#[cfg(feature = "cuda")]
use invar::engine::nvrtc_helper;
mod auto_command;
mod calibrate_command;
mod cli;
#[cfg(feature = "system")]
mod component_test;
mod fix_cli;
mod gnet_device_command;
mod metal_build;
mod native_command;
mod scheduled_command;
mod source_device_command;
mod spec_command;
#[cfg(feature = "system")]
mod system_command;

/// Numeric contracts of the program `invar run` executes, recorded in its
/// JSON receipt (one program per process).
static RUN_CONTRACTS: std::sync::OnceLock<serde_json::Value> = std::sync::OnceLock::new();
/// Its fold receipt (D12).
static RUN_FOLD: std::sync::OnceLock<serde_json::Value> = std::sync::OnceLock::new();

use cli::usage;
use std::ffi::OsString;
use std::io::Read;

use invar::{
    eval::{EvalError, Value},
    front::{ErrorKind, FrontError},
};

fn main() {
    std::process::exit(run(std::env::args_os().collect()));
}

fn run(args: Vec<OsString>) -> i32 {
    let args = match cli::region_options(args) {
        Ok(args) => args,
        Err(code) => return code,
    };
    if let Some(code) = native_command::debug_command(&args) {
        return code;
    }
    if args.len() >= 3
        && (args[1] == "run" || args[1] == "explain")
        && args[3..]
            .windows(2)
            .any(|p| p[0] == "--engine" && p[1] == "auto")
        && auto_command::placement_requested(&args[3..])
    {
        return auto_command::command(&args);
    }
    match args.get(1).and_then(|arg| arg.to_str()) {
        Some("calibrate") => return calibrate_command::command(&args[2..]),
        Some("source-device") => return source_device_command::command(&args[2..]),
        Some("gnet-device") => return gnet_device_command::command(&args[2..]),
        Some("spec") => return spec_command::command(&args[2..]),
        _ => {}
    }
    if args.len() == 2 && (args[1] == "--help" || args[1] == "-h") {
        print!("{}", invar::help());
        return 0;
    }
    #[cfg(feature = "system")]
    if let Some(code) = system_command::dispatch_system(&args) {
        return code;
    }
    if args.len() >= 3 && args[1] == "check" {
        if args.get(3).is_some_and(|flag| flag == "--fix") {
            return fix_cli::run(&args[2], &args[4..]);
        }
        if args.len() != 3 && (args.len() != 5 || args[3] != "--format" || args[4] != "json") {
            return usage();
        }
        if let Ok(source) = read_source(&args[2])
            && invar::front::contains_system_declaration(&source)
        {
            #[cfg(feature = "system")]
            return system_command::check_system(&args[2]);
            #[cfg(not(feature = "system"))]
            return usage();
        }
        return execute(
            &args[2],
            args.len() == 5,
            None,
            None,
            None,
            None,
            None,
            None,
        );
    }
    if args.len() == 5 && args[1] == "explain" && args[3] == "--format" && args[4] == "json" {
        return explain(&args[2], None, None);
    }
    if args.len() == 7
        && args[1] == "explain"
        && args[3] == "--engine"
        && (args[4] == "cuda" || args[4] == "metal" || args[4] == "auto")
        && args[5] == "--format"
        && args[6] == "json"
    {
        return explain(
            &args[2],
            Some(if args[4] == "cuda" {
                "cuda"
            } else if args[4] == "metal" {
                "metal"
            } else {
                "auto"
            }),
            None,
        );
    }
    if args.len() == 11
        && args[1] == "build"
        && args[3] == "--target"
        && args[4] == "cuda"
        && args[5] == "--entry"
        && args[7] == "--sm"
        && args[9] == "--output"
    {
        return gnet_device_command::build(&args[2], &args[6], &args[8], &args[10]);
    }
    if args.len() == 9
        && args[1] == "explain"
        && args[3] == "--engine"
        && (args[4] == "metal" || args[4] == "auto")
        && args[5] == "--artifact"
        && args[7] == "--format"
        && args[8] == "json"
    {
        let engine = if args[4] == "metal" { "metal" } else { "auto" };
        return explain(&args[2], Some(engine), Some(&args[6]));
    }
    if args.len() == 7
        && args[1] == "build"
        && args[3] == "--target"
        && args[4] == "metal"
        && args[5] == "--output"
    {
        return metal_build::run(&args[2], None, &args[6]);
    }
    if args.len() == 9
        && args[1] == "build"
        && args[3] == "--target"
        && args[4] == "metal"
        && args[5] == "--entry"
        && args[7] == "--output"
    {
        return metal_build::run(&args[2], Some(&args[6]), &args[8]);
    }
    if args.len() == 13
        && args[1] == "build"
        && args[3] == "--target"
        && args[4] == "metal"
        && args[5] == "--entry"
        && args[7] == "--family"
        && args[8] == "tensor"
        && args[9] == "--fuel"
        && args[11] == "--output"
    {
        return metal_build::run_tensor(&args[2], &args[6], &args[10], &args[12]);
    }
    if args.len() == 7
        && args[1] == "build"
        && args[3] == "--target"
        && args[4] == "native"
        && args[5] == "--output"
    {
        return native_command::build(&args[2], &args[6], None);
    }
    if args.len() == 9
        && args[1] == "build"
        && args[3] == "--target"
        && args[4] == "native"
        && args[5] == "--output"
        && args[7] == "--c-library"
    {
        return native_command::build(&args[2], &args[6], Some(&args[8]));
    }
    if args.len() >= 5 && args[1] == "run" {
        let mut engine = None;
        let mut json = false;
        let mut fuel = invar::eval::DEFAULT_FUEL;
        let mut fuel_seen = false;
        let mut workers = None;
        let mut check_workers = None;
        let mut c_library = None;
        let mut artifact = None;
        let mut options = args[3..].chunks_exact(2);
        if !options.remainder().is_empty() {
            return usage();
        }
        for pair in &mut options {
            if pair[0] == "--engine"
                && engine.is_none()
                && let Some(selected) = pair[1].to_str().and_then(invar::engine::Engine::parse)
            {
                engine = Some(selected.name());
            } else if pair[0] == "--workers" && workers.is_none() {
                let Some(text) = pair[1].to_str() else {
                    return usage();
                };
                let Ok(count) = text.parse::<usize>() else {
                    return usage();
                };
                if !(1..=invar::schedule::MAX_WORKERS).contains(&count) {
                    return usage();
                }
                workers = Some(count);
            } else if pair[0] == "--check-workers" && check_workers.is_none() {
                let Some(counts) = pair[1].to_str().and_then(invar::invariance::parse_counts)
                else {
                    return usage();
                };
                check_workers = Some(counts);
            } else if pair[0] == "--format" && pair[1] == "json" && !json {
                json = true;
            } else if pair[0] == "--c-library" && c_library.is_none() {
                c_library = Some(&pair[1]);
            } else if pair[0] == "--artifact" && artifact.is_none() {
                artifact = Some(&pair[1]);
            } else if pair[0] == "--fuel" && !fuel_seen {
                let Some(text) = pair[1].to_str() else {
                    return usage();
                };
                if text.is_empty() || !text.bytes().all(|byte| byte.is_ascii_digit()) {
                    return usage();
                }
                let Ok(parsed) = text.parse::<u64>() else {
                    return usage();
                };
                if parsed == 0 {
                    return usage();
                }
                fuel = parsed;
                fuel_seen = true;
            } else {
                return usage();
            }
        }
        let Some(engine) = engine else {
            return usage();
        };
        // `--check-workers` replaces `--workers`: the run uses the largest listed count.
        if check_workers.is_some() && workers.is_some() {
            return usage();
        }
        let workers = workers.or_else(|| check_workers.as_ref().and_then(|c| c.last().copied()));
        if (engine == "cpu-parallel") != workers.is_some()
            || (artifact.is_some() && engine != "metal" && engine != "auto")
        {
            return usage();
        }
        return execute(
            &args[2],
            json,
            Some(fuel),
            Some(engine),
            workers,
            c_library,
            artifact,
            check_workers.as_deref(),
        );
    }
    usage()
}

fn print_run_json(mut document: serde_json::Value, path: &OsString) -> i32 {
    if let Some(contracts) = RUN_CONTRACTS.get() {
        document["numeric_contracts"] = contracts.clone();
    }
    if let Some(fold) = RUN_FOLD.get() {
        document["numeric_contracts"]["fold"] = fold.clone();
    }
    document["schema"] = serde_json::json!(invar::diagnostics::SCHEMA);
    let serialized = document.to_string();
    if serialized.len() > 1_000_000 {
        println!(
            "{}",
            invar::diagnostics::document(
                "tool_error",
                vec![invar::diagnostics::diagnostic(
                    "DIAGNOSTIC_DOCUMENT_LIMIT",
                    "JSON output exceeds one million bytes",
                    &path.to_string_lossy(),
                    &[],
                    None,
                )],
            )
        );
        2
    } else {
        println!("{serialized}");
        0
    }
}

fn load_checked(
    path: &OsString,
    needs_main: bool,
) -> Result<(Vec<u8>, invar::check::CheckedProgram), FrontError> {
    read_source(path).and_then(|bytes| {
        let checked = invar::front::parse(&bytes)
            .and_then(|program| invar::check::check(program, needs_main))?;
        Ok((bytes, checked))
    })
}

pub(crate) fn read_source(path: &OsString) -> Result<Vec<u8>, FrontError> {
    if std::path::Path::new(path).extension() != Some(std::ffi::OsStr::new("inv")) {
        return Err(FrontError::tool(
            "FILE_EXTENSION",
            "Invar source paths must end in .inv",
        ));
    }
    std::fs::read(path)
        .map_err(|error| FrontError::tool("FILE_READ", format!("cannot read source: {error}")))
}

fn explain(path: &OsString, engine: Option<&str>, artifact: Option<&OsString>) -> i32 {
    if let Some(error) = unhonored_artifact(artifact) {
        return report_eval(error, path, true);
    }
    let source = match read_source(path) {
        Ok(source) => source,
        Err(error) => return report_front(error, path, true),
    };
    let checked = match invar::front::parse(&source)
        .and_then(|program| invar::check::check(program, engine.is_some()))
    {
        Ok(checked) => checked,
        Err(error) => return report_front(error, path, true),
    };
    let lowered = match invar::mir::lower(&checked) {
        Ok(lowered) => lowered,
        Err(error) => return report_front(FrontError::tool(error.code, error.message), path, true),
    };
    match invar::schedule::regions(&source, &lowered) {
        Ok(report) => {
            let mut document = report.to_json();
            explain_intrinsics(&mut document, &lowered);
            if let Some(engine) = engine {
                let Some(selected) = invar::engine::Engine::parse(engine) else {
                    return usage();
                };
                let device_result = invar::engine::metal_image(artifact.map(std::path::Path::new))
                    .and_then(|image| {
                        invar::engine::run_mir(
                            &source,
                            &lowered,
                            selected,
                            1_000_000,
                            1,
                            image.as_ref(),
                        )
                    });
                match device_result {
                    Ok(device) => {
                        let mut device = invar::engine::device_document(&device);
                        invar::spatial::placement::annotate_device(&lowered, &mut device);
                        document["device_execution"] = device;
                    }
                    Err(error) => return auto_command::report(error, path, true, selected),
                }
            }
            // Every `--engine auto` explain records its path (#50).
            if engine == Some("auto") {
                document["auto_path"] = serde_json::json!("established");
            }
            document["schema"] = serde_json::json!(invar::admission::SCHEMA);
            if document.get("device_execution").is_some() {
                document["device_schema"] = serde_json::json!(invar::admission::DEVICE_SCHEMA);
            }
            if document.to_string().len() > 1_000_000 {
                return report_front(
                    FrontError::tool(
                        "DIAGNOSTIC_DOCUMENT_LIMIT",
                        "explain document exceeds one million bytes",
                    ),
                    path,
                    true,
                );
            }
            println!("{document}");
            0
        }
        Err(error) => report_front(FrontError::tool(error.code, error.message), path, true),
    }
}

/// The numeric contracts, axis levels and intrinsic sites (sort, spatial) of every explain.
fn explain_intrinsics(document: &mut serde_json::Value, program: &invar::mir::Program) {
    if let Some(contracts) = invar::math::contracts(program) {
        document["numeric_contracts"] = contracts;
    }
    invar::axes::record_levels(document, program);
    let sorts = invar::sorting::explain(program);
    if sorts.as_array().is_some_and(|sites| !sites.is_empty()) {
        document["explicit_sorts"] = sorts;
    }
    let spatial = invar::spatial::placement::explain(program);
    if spatial.as_array().is_some_and(|sites| !sites.is_empty()) {
        document["explicit_spatial"] = spatial;
    }
}

pub(crate) fn report_front(error: FrontError, path: &OsString, json: bool) -> i32 {
    if json {
        println!(
            "{}",
            error.to_diagnostics_json(&path.to_string_lossy(), &diagnostic_source(path))
        );
    } else {
        eprintln!(
            "{}: {}: {}",
            path.to_string_lossy(),
            error.code,
            error.message
        );
    }
    if error.kind == ErrorKind::Source {
        1
    } else {
        2
    }
}

#[allow(clippy::too_many_arguments)] // CLI flags map one-to-one onto the run options.
fn execute(
    path: &OsString,
    json: bool,
    fuel: Option<u64>,
    engine: Option<&str>,
    workers: Option<usize>,
    c_library: Option<&OsString>,
    artifact: Option<&OsString>,
    check_workers: Option<&[usize]>,
) -> i32 {
    if let Some(error) = unhonored_artifact(artifact) {
        return report_eval(error, path, json);
    }
    let (source, checked) = match load_checked(path, fuel.is_some()) {
        Ok(checked) => checked,
        Err(error) => return report_front(error, path, json),
    };
    let Some(fuel) = fuel else {
        if json {
            return print_run_json(
                serde_json::json!({
                    "schema_version": 3, "status": "ok", "diagnostics": [],
                    "checks_completed": ["syntax", "names", "types", "local_ownership", "call_loans", "view_lifetimes"],
                    "checks_pending": []
                }),
                path,
            );
        } else {
            println!("Syntax, names, types, ownership, and call loans accepted.");
        }
        return 0;
    };
    if let Some(contracts) = invar::mir::lower(&checked)
        .ok()
        .and_then(|program| invar::math::contracts(&program))
    {
        let _ = RUN_CONTRACTS.set(contracts);
    }
    let foreign = !checked.program.foreign_functions.is_empty();
    if foreign != c_library.is_some()
        || (foreign && !matches!(engine, Some("reference" | "native-serial")))
    {
        return usage();
    }
    if let Some(library) = c_library {
        let library = std::path::Path::new(library);
        if !library.is_absolute() || !library.is_file() {
            return usage();
        }
    }
    if engine == Some("native-serial") {
        return execute_native(&checked, path, json, fuel, c_library);
    }
    if let Some(selected) = engine.and_then(invar::engine::Engine::parse)
        && !matches!(selected, invar::engine::Engine::Reference)
    {
        return scheduled_command::execute(
            &source,
            &checked,
            path,
            json,
            fuel,
            selected,
            workers.unwrap_or(1),
            artifact,
            check_workers,
        );
    }
    match invar::eval::run(&checked, fuel) {
        Ok(outcome) => match outcome.value {
            Value::I32(value) => {
                if json {
                    return print_run_json(
                        serde_json::json!({
                            "schema_version": 3, "status": "ok", "diagnostics": [],
                            "result": {"type": "i32", "value": value}
                        }),
                        path,
                    );
                } else {
                    println!("Result: {value}");
                }
                0
            }
            _ => report_eval(
                EvalError::Tool {
                    code: "INTERNAL_MAIN",
                    message: "checked main returned non-i32".into(),
                },
                path,
                json,
            ),
        },
        Err(error) => report_eval(error, path, json),
    }
}

/// `--artifact` names a compiled-ahead Metal library; a build without Metal
/// cannot honor it, so it is refused before any backend is chosen.
fn unhonored_artifact(artifact: Option<&OsString>) -> Option<EvalError> {
    (artifact.is_some() && !cfg!(all(feature = "metal", target_os = "macos"))).then(|| {
        EvalError::Tool {
            code: "METAL_UNAVAILABLE",
            message: "this invar build has no Metal support, so --artifact cannot be honored"
                .into(),
        }
    })
}

fn execute_native(
    checked: &invar::check::CheckedProgram,
    path: &OsString,
    json: bool,
    fuel: u64,
    c_library: Option<&OsString>,
) -> i32 {
    let program = match invar::mir::lower(checked) {
        Ok(program) => program,
        Err(error) => return report_front(FrontError::tool(error.code, error.message), path, json),
    };
    match invar::engine::run_native_with(
        &program,
        fuel,
        &path.to_string_lossy(),
        &diagnostic_source(path),
        c_library.map(std::path::Path::new),
        native_command::debug(),
    ) {
        Ok((status, document)) => {
            if json {
                if print_run_json(document, path) == 2 {
                    return 2;
                }
            } else if status == 0 {
                println!("Result: {}", document["result"]["value"]);
            } else {
                eprintln!("{}: {document}", path.to_string_lossy());
            }
            status
        }
        Err(error) => report_eval(error, path, json),
    }
}

fn report_eval(error: EvalError, path: &OsString, json: bool) -> i32 {
    let (name, source) = (path.to_string_lossy(), diagnostic_source(path));
    if json {
        println!("{}", error.to_diagnostics_json(&name, &source));
    } else {
        eprintln!("{name}: {}", error.human(&source));
    }
    match error {
        EvalError::Trap { .. } => 3,
        EvalError::EvaluationLimit { .. } => 4,
        EvalError::Tool { .. } => 2,
    }
}

fn diagnostic_source(path: &OsString) -> Vec<u8> {
    let mut source = Vec::new();
    if let Ok(file) = std::fs::File::open(path) {
        let _ = file.take(1_048_577).read_to_end(&mut source);
    }
    source
}

#[cfg(test)]
mod diagnostic_tests {
    use super::*;

    #[cfg(feature = "native")]
    #[test]
    fn machine_diagnostics_native_build_fault() {
        let error = native_command::build_error("injected linker failure".into());
        let document = error.to_diagnostics_json("fixture.inv", b"");
        assert_eq!(document["diagnostics"][0]["code"], "NATIVE_BUILD");
        let schema: serde_json::Value =
            serde_json::from_str(include_str!("../schema/invar-diagnostics-v3.schema.json"))
                .unwrap();
        assert!(jsonschema::is_valid(&schema, &document));
    }

    #[test]
    fn machine_diagnostics_document_size_limit() {
        let oversized = serde_json::json!({"payload": "x".repeat(1_000_001)});
        assert_eq!(print_run_json(oversized, &OsString::from("x.inv")), 2);
    }
}
