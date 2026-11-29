use crate::cli::source_directory;
use crate::{component_test, read_source, report_front};
use invar::front::FrontError;
use std::ffi::OsString;
use std::io::Read;

pub(crate) fn dispatch_system(args: &[OsString]) -> Option<i32> {
    if args.len() == 4 && args[1] == "import" && (args[2] == "mjcf" || args[2] == "urdf") {
        return Some(
            match if args[2] == "urdf" {
                invar::system::import_urdf(std::path::Path::new(&args[3]))
            } else {
                invar::system::import_mjcf(std::path::Path::new(&args[3]))
            } {
                Ok((source, warnings)) => {
                    print!("{source}");
                    for warning in warnings {
                        eprintln!("S1604 warning: {warning}");
                    }
                    0
                }
                Err(error) => report_front(error, &args[3], false),
            },
        );
    }
    if args.len() == 6 && args[1] == "component" && args[2] == "generate" && args[4] == "--output" {
        return Some(component_generate(&args[3], &args[5]));
    }
    if args.len() >= 4 && args[1] == "component" && args[2] == "test" {
        return Some(component_test::command(&args[3..]));
    }
    if args.len() == 4 && args[1] == "system" && args[2] == "ir" {
        return Some(system_command(&args[3], SystemAction::Ir));
    }
    if args.len() == 4 && args[1] == "system" && args[2] == "report" {
        return Some(system_command(&args[3], SystemAction::Report(None)));
    }
    if args.len() == 6 && args[1] == "system" && args[2] == "report" && args[4] == "--run-evidence"
    {
        return Some(system_command(
            &args[3],
            SystemAction::Report(Some(&args[5])),
        ));
    }
    if args.len() == 7 && args[1] == "system" && args[2] == "gen" && args[5] == "--out" {
        match args[3].to_str() {
            Some("ros2") => return Some(system_gen_ros2(&args[4], &args[6])),
            Some(format @ ("mjcf" | "urdf")) => {
                return Some(system_gen_robot(&args[4], &args[6], format));
            }
            _ => {}
        }
    }
    if args.len() == 6
        && args[1] == "system"
        && args[2] == "check"
        && args[4] == "--format"
        && args[5] == "json"
    {
        return Some(system_command(&args[3], SystemAction::Check));
    }
    None
}

fn component_generate(path: &OsString, output: &OsString) -> i32 {
    let source = match read_source(path) {
        Ok(source) => source,
        Err(error) => return report_front(error, path, true),
    };
    let manifest =
        match invar::front::parse_system(&source).and_then(invar::system::compile_manifest) {
            Ok(manifest) => manifest,
            Err(error) => return report_front(error, path, true),
        };
    let header = match invar::system::foreign::header(&manifest) {
        Ok(header) => header,
        Err(message) => return report_front(FrontError::tool("S1400", message), path, true),
    };
    let Some(prefix) = manifest["abi"]["prefix"].as_str() else {
        return report_front(
            FrontError::tool("S1400", "checked ABI prefix missing"),
            path,
            true,
        );
    };
    let directory = std::path::Path::new(output);
    if std::fs::create_dir(directory).is_err() {
        return report_front(
            FrontError::tool(
                "S1400",
                "output directory must not exist and its parent must be writable",
            ),
            path,
            true,
        );
    }
    for (name, bytes) in [
        (format!("{prefix}.h"), header.into_bytes()),
        (
            format!("{prefix}.manifest.json"),
            manifest.to_string().into_bytes(),
        ),
    ] {
        let result = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(directory.join(name))
            .and_then(|mut file| std::io::Write::write_all(&mut file, &bytes));
        if result.is_err() {
            return report_front(
                FrontError::tool("S1400", "cannot write generated component file"),
                path,
                true,
            );
        }
    }
    println!(
        "{}",
        serde_json::json!({"status":"ok","abi":prefix,"generated_files":2})
    );
    0
}

enum SystemAction<'a> {
    Check,
    Ir,
    Report(Option<&'a OsString>),
}

fn system_gen_ros2(path: &OsString, output: &OsString) -> i32 {
    let source = match read_source(path) {
        Ok(source) => source,
        Err(error) => return report_front(error, path, true),
    };
    let program = match invar::front::parse_system(&source) {
        Ok(program) => program,
        Err(error) => return report_front(error, path, true),
    };
    let ir = match invar::system::compile_at(program, source_directory(path)) {
        Ok(ir) => ir,
        Err(error) => return report_front(error, path, true),
    };
    if let Some((code, message, span)) = ir.graph_issues().into_iter().next() {
        return report_generated_source(code, &message, path, &source, span);
    }
    let files = match invar::system::ros2::generate(&ir) {
        Ok(files) => files,
        Err(error) => {
            return report_generated_source(
                error.code,
                &error.message,
                path,
                &source,
                invar::front::Span { start: 0, end: 0 },
            );
        }
    };
    let mut files: std::collections::BTreeMap<String, Vec<u8>> = files
        .into_iter()
        .map(|(name, content)| (name, content.into_bytes()))
        .collect();
    if ir
        .checked_document()
        .is_ok_and(|document| document["robots"].is_array())
    {
        let model_files = match invar::system::generate_ros2_mjcf(&ir) {
            Ok(files) => files,
            Err(error) => return report_front(error, path, true),
        };
        files.extend(model_files.into_iter().map(|(name, content)| {
            (
                format!("src/invar_cell_bringup/config/mjcf/{name}"),
                content,
            )
        }));
    }
    write_generated_files(path, output, files, "ros2", "S1500")
}

fn system_gen_robot(path: &OsString, output: &OsString, kind: &str) -> i32 {
    let source = match read_source(path) {
        Ok(source) => source,
        Err(error) => return report_front(error, path, true),
    };
    let program = match invar::front::parse_system(&source) {
        Ok(program) => program,
        Err(error) => return report_front(error, path, true),
    };
    let ir = match invar::system::compile_at(program, source_directory(path)) {
        Ok(ir) => ir,
        Err(error) => return report_front(error, path, true),
    };
    if let Some((code, message, span)) = ir.graph_issues().into_iter().next() {
        return report_generated_source(code, &message, path, &source, span);
    }
    let files = match if kind == "urdf" {
        invar::system::generate_urdf(&ir)
    } else {
        invar::system::generate_mjcf(&ir)
    } {
        Ok(files) => files,
        Err(error) => return report_front(error, path, true),
    };
    write_generated_files(path, output, files, kind, "S1605")
}

fn write_generated_files(
    path: &OsString,
    output: &OsString,
    files: std::collections::BTreeMap<String, Vec<u8>>,
    label: &str,
    code: &'static str,
) -> i32 {
    let destination = std::path::Path::new(output);
    if destination.exists() || destination.file_name().is_none() {
        return report_front(
            FrontError::tool(code, "output directory must be new"),
            path,
            true,
        );
    }
    let parent = destination
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| std::path::Path::new("."));
    let mut temporary = None;
    for attempt in 0..16 {
        let candidate = parent.join(format!(".invar-{label}-{}-{attempt}", std::process::id()));
        if std::fs::create_dir(&candidate).is_ok() {
            temporary = Some(candidate);
            break;
        }
    }
    let Some(temporary) = temporary else {
        return report_front(
            FrontError::tool(code, "cannot create temporary output directory"),
            path,
            true,
        );
    };
    let write_result = (|| -> std::io::Result<()> {
        for (name, contents) in &files {
            let file = temporary.join(name);
            if let Some(parent) = file.parent() {
                std::fs::create_dir_all(parent)?;
            }
            std::fs::write(file, contents)?;
        }
        if destination.exists() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::AlreadyExists,
                "output directory exists",
            ));
        }
        std::fs::rename(&temporary, destination)
    })();
    if write_result.is_err() {
        let _ = std::fs::remove_dir_all(&temporary);
        return report_front(
            FrontError::tool(code, "cannot publish generated workspace"),
            path,
            true,
        );
    }
    println!(
        "{}",
        serde_json::json!({"status":"ok","generated_files":files.len()})
    );
    0
}

fn report_generated_source(
    code: &'static str,
    message: &str,
    path: &OsString,
    source: &[u8],
    span: invar::front::Span,
) -> i32 {
    let diagnostic =
        invar::diagnostics::diagnostic(code, message, &path.to_string_lossy(), source, Some(span));
    println!(
        "{}",
        invar::diagnostics::document("source_error", vec![diagnostic])
    );
    1
}

fn system_command(path: &OsString, action: SystemAction<'_>) -> i32 {
    let source = match read_source(path) {
        Ok(source) => source,
        Err(error) => return report_front(error, path, true),
    };
    let program = match invar::front::parse_system(&source) {
        Ok(program) => program,
        Err(error) => return report_front(error, path, true),
    };
    if matches!(action, SystemAction::Check)
        && matches!(
            program.system_items.as_slice(),
            [invar::front::SystemItem {
                kind: invar::front::SystemItemKind::Component { external: true, .. },
                ..
            }]
        )
    {
        return match invar::system::compile_manifest(program) {
            Ok(_) => {
                println!("{}", invar::diagnostics::document("ok", Vec::new()));
                0
            }
            Err(error) => report_front(error, path, true),
        };
    }
    let ir = match invar::system::compile_at(program, source_directory(path)) {
        Ok(ir) => ir,
        Err(error) => return report_front(error, path, true),
    };
    let path_name = path.to_string_lossy();
    let graph_issues = ir.graph_issues();
    if !graph_issues.is_empty() {
        let diagnostics = graph_issues
            .into_iter()
            .map(|(code, message, span)| {
                invar::diagnostics::diagnostic(code, &message, &path_name, &source, Some(span))
            })
            .collect();
        println!(
            "{}",
            invar::diagnostics::document_in_order("source_error", diagnostics)
        );
        return 1;
    }
    if matches!(action, SystemAction::Ir) {
        println!("{}", ir.canonical_json());
    } else if let SystemAction::Report(evidence) = action {
        if let Some(evidence) = evidence {
            let mut bytes = Vec::new();
            if let Err(error) = std::fs::File::open(evidence)
                .and_then(|file| file.take(1_048_577).read_to_end(&mut bytes))
            {
                return report_front(
                    FrontError::tool("FILE_READ", format!("cannot read run evidence: {error}")),
                    evidence,
                    true,
                );
            }
            return match ir.report_with_run_evidence(&bytes) {
                Ok((report, accepted)) => {
                    print!("{report}");
                    i32::from(!accepted)
                }
                Err(message) => report_front(FrontError::tool("S1406", message), evidence, true),
            };
        }
        match ir.report() {
            Ok(report) => print!("{report}"),
            Err(message) => {
                return report_front(FrontError::tool("UNSUPPORTED_FEATURE", message), path, true);
            }
        }
    } else {
        let warnings = ir
            .warnings()
            .iter()
            .map(|(message, span)| {
                let mut diagnostic = invar::diagnostics::diagnostic(
                    "S1011",
                    message,
                    &path_name,
                    &source,
                    Some(*span),
                );
                diagnostic["severity"] = serde_json::json!("warning");
                diagnostic
            })
            .chain(ir.robot_warnings().iter().map(|(message, span)| {
                let mut diagnostic = invar::diagnostics::diagnostic(
                    "S1604",
                    message,
                    &path_name,
                    &source,
                    Some(*span),
                );
                diagnostic["severity"] = serde_json::json!("warning");
                diagnostic
            }))
            .collect();
        println!("{}", invar::diagnostics::document("ok", warnings));
    }
    0
}

pub(crate) fn check_system(path: &OsString) -> i32 {
    system_command(path, SystemAction::Check)
}
