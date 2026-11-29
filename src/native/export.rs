//! PIC scalar objects and a separate returning-failure host. Legacy executable
//! callbacks are never linked into these libraries.
use super::*;
use std::collections::HashSet;

pub(crate) fn linkage() -> &'static str {
    if cfg!(target_os = "macos") {
        "MachO-twolevel"
    } else {
        "ELF-Bsymbolic"
    }
}

type ExportConfigCache =
    std::sync::Mutex<std::collections::HashMap<std::ffi::OsString, (String, String, String)>>;
static EXPORT_CONFIG_CACHE: std::sync::OnceLock<ExportConfigCache> = std::sync::OnceLock::new();

pub(crate) fn configuration() -> Result<(String, String, String), String> {
    let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
    let cache =
        EXPORT_CONFIG_CACHE.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()));
    if let Ok(guard) = cache.lock()
        && let Some(cached) = guard.get(&rustc)
    {
        return Ok(cached.clone());
    }
    Target::initialize_native(&InitializationConfig::default())?;
    let triple = TargetMachine::get_default_triple();
    let target = Target::from_triple(&triple).map_err(|e| e.to_string())?;
    let machine = target
        .create_target_machine(
            &triple,
            "generic",
            "",
            OptimizationLevel::Default,
            RelocMode::PIC,
            CodeModel::Default,
        )
        .ok_or("LLVM could not create the export target machine")?;
    let layout = machine.get_target_data().get_data_layout();
    let mut command = Command::new(&rustc);
    command.arg("-vV");
    let version = wait_bounded(command)?;
    if !version.status.success() {
        return Err("export rustc version probe failed".into());
    }
    let tuple = (
        triple.as_str().to_string_lossy().into_owned(),
        layout.as_str().to_string_lossy().into_owned(),
        String::from_utf8(version.stdout).map_err(|e| e.to_string())?,
    );
    if let Ok(mut guard) = cache.lock() {
        guard.insert(rustc, tuple.clone());
    }
    Ok(tuple)
}

pub(crate) fn build(
    program: &mir::Program,
    selected: &[usize],
    reachable: &HashSet<usize>,
    input_identity: &[u8; 32],
    output: &Path,
) -> Result<Object, String> {
    if !cfg!(any(target_os = "linux", target_os = "macos")) {
        return Err("scalar shared exports require Linux or macOS".into());
    }
    if output.exists() {
        return Err("export library output already exists".into());
    }
    let hex = input_identity
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<String>();
    let namespace = format!("invar_{hex}_");
    let raw_ir = llvm_ir_mode(program, Some((selected, reachable, &namespace)))?;
    if raw_ir.0.contains("unreachable") || raw_ir.0.contains("alloca ") {
        return Err("scalar export emitted a terminating failure or native value frame".into());
    }
    let (glue_ir, exported) = build_glue_ir(program, selected, input_identity, &namespace)?;
    let mut combined_ir = raw_ir.0.clone();
    for helper in [
        "tick_v1",
        "enter_v1",
        "frame_new_v1",
        "leave_v1",
        "trap_v1",
        "tool_v1",
        "array_len_v1",
        "array_index_v1",
        "array_store_v1",
    ] {
        combined_ir = combined_ir.replace(
            &format!("@{namespace}{helper}"),
            &format!("@invar_export_host_{helper}"),
        );
    }
    combined_ir.push('\n');
    combined_ir.push_str(&glue_ir);
    let mut object = object_from_ir((combined_ir, raw_ir.1, raw_ir.2, raw_ir.3))?;
    object.ir = raw_ir.0;
    let directory = unique_directory()?;
    let result = (|| {
        let object_path = directory.join("export.o");
        fs::write(&object_path, &object.bytes).map_err(|e| e.to_string())?;
        let linked_library = directory.join(format!("library.{}", std::env::consts::DLL_EXTENSION));
        let host_source =
            include_str!("export_host.rs").replace("inv_private_namespace", "invar_export_host_");
        let cached_linked = cache::try_link_export_shared(
            &host_source,
            &object_path,
            &exported,
            &directory,
            &linked_library,
        )?;
        if !cached_linked {
            let legacy_object =
                object_from_ir((object.ir.clone(), Vec::new(), Vec::new(), Vec::new()))?;
            fs::write(&object_path, &legacy_object.bytes).map_err(|e| e.to_string())?;
            let host_path = directory.join("export_host.rs");
            let mut host =
                include_str!("export_host.rs").replace("inv_private_namespace", &namespace);
            writeln!(host, "const INPUT_IDENTITY: [u8;32] = {input_identity:?};")
                .map_err(|e| e.to_string())?;
            let signatures = selected
                .iter()
                .map(|id| {
                    let function = &program.functions[*id];
                    let tags = function
                        .params
                        .iter()
                        .map(|p| parameter_tag(p).map(|tag| tag.to_string()))
                        .collect::<Result<Vec<_>, _>>()?
                        .join(", ");
                    Ok(format!("(&[{tags}], {})", foreign_tag(&function.result)?))
                })
                .collect::<Result<Vec<_>, String>>()?
                .join(", ");
            writeln!(
                host,
                "const SIGNATURES: &[(&[u32], u32)] = &[{signatures}];"
            )
            .map_err(|e| e.to_string())?;
            host.push_str("unsafe extern \"C\" {\n");
            for (ordinal, id) in selected.iter().enumerate() {
                let args = (0..program.functions[*id].params.len())
                    .map(|n| format!(", a{n}: i64"))
                    .collect::<String>();
                writeln!(host, "#[link_name = \"{namespace}entry_{ordinal}\"] fn entry_{ordinal}(out: *mut i64{args}) -> i32;")
                .map_err(|e| e.to_string())?;
            }
            host.push_str("}\nunsafe fn call_entry(ordinal: usize, args: &[i64;8], out: *mut i64) -> i32 {\n match ordinal {\n");
            for (ordinal, id) in selected.iter().enumerate() {
                let args = (0..program.functions[*id].params.len())
                    .map(|n| format!(", args[{n}]"))
                    .collect::<String>();
                // All unsafe generated entry calls share the same reviewed invariants
                // documented at dispatch: exact signatures and valid output storage.
                writeln!(
                    host,
                    "{ordinal} => unsafe {{ entry_{ordinal}(out{args}) }},"
                )
                .map_err(|e| e.to_string())?;
            }
            host.push_str("_ => { tool(1); 1 }\n }\n}\n");
            for (ordinal, id) in selected.iter().enumerate() {
                // HA-1.2: a function with array parameters is reachable only
                // through the private export_call_arrays_v1 entry.
                if has_array_parameters(&program.functions[*id]) {
                    continue;
                }
                writeln!(host, "// SAFETY: public C callers uphold pointer validity; dispatch checks all scalar wire fields.\n#[unsafe(no_mangle)] pub unsafe extern \"C\" fn inv_export_{ordinal}(args: *const Arg, argc: u32, out: *mut Output) -> i32 {{ unsafe {{ dispatch({ordinal}, args, argc, out) }} }}")
                .map_err(|e| e.to_string())?;
            }
            fs::write(&host_path, host).map_err(|e| e.to_string())?;
            let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
            let mut command = Command::new(rustc);
            command
                .arg("--edition=2024")
                .arg("--crate-type=cdylib")
                .arg("--crate-name")
                .arg(format!("invar_export_{hex}"))
                .arg("-C")
                .arg("opt-level=2")
                .arg("-C")
                .arg("panic=abort")
                .arg("-C")
                .arg("relocation-model=pic")
                .arg("-C")
                .arg(if cfg!(target_os = "macos") {
                    "link-arg=-Wl,-twolevel_namespace"
                } else {
                    "link-arg=-Wl,-Bsymbolic"
                })
                .arg("-C")
                .arg(format!("link-arg={}", object_path.display()))
                .arg("-o")
                .arg(&linked_library)
                .arg(&host_path);
            let linked = wait_bounded(command)?;
            if !linked.status.success() {
                return Err(format!(
                    "returning export host link failed: {}",
                    String::from_utf8_lossy(&linked.stderr)
                ));
            }
        }
        let mut source = fs::File::open(linked_library).map_err(|e| e.to_string())?;
        let mut destination = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(output)
            .map_err(|e| e.to_string())?;
        if let Err(e) = std::io::copy(&mut source, &mut destination) {
            let _ = fs::remove_file(output);
            return Err(e.to_string());
        }
        Ok(())
    })();
    let _ = fs::remove_dir_all(directory);
    result.map(|()| object)
}

fn build_glue_ir(
    program: &mir::Program,
    selected: &[usize],
    input_identity: &[u8; 32],
    namespace: &str,
) -> Result<(String, Vec<String>), String> {
    let mut ir = String::with_capacity(2048);
    let mut id_bytes = String::with_capacity(32 * 3);
    for b in input_identity {
        write!(id_bytes, "\\{b:02X}").map_err(|e| e.to_string())?;
    }
    writeln!(
        ir,
        "@invar_export_input_identity = private unnamed_addr constant [32 x i8] c\"{id_bytes}\", align 1"
    )
    .map_err(|e| e.to_string())?;

    let mut sig_specs: Vec<(usize, Vec<u32>, u32, bool)> = Vec::with_capacity(selected.len());
    for (ordinal, id) in selected.iter().enumerate() {
        let function = &program.functions[*id];
        let tags = function
            .params
            .iter()
            .map(parameter_tag)
            .collect::<Result<Vec<_>, _>>()?;
        let res = foreign_tag(&function.result)?;
        let has_arr = has_array_parameters(function);
        if !tags.is_empty() {
            let elems = tags
                .iter()
                .map(|t| format!("i32 {t}"))
                .collect::<Vec<_>>()
                .join(", ");
            writeln!(
                ir,
                "@invar_sig_p_{ordinal} = private unnamed_addr constant [{} x i32] [{elems}], align 4",
                tags.len()
            )
            .map_err(|e| e.to_string())?;
        }
        sig_specs.push((ordinal, tags, res, has_arr));
    }

    ir.push_str(
        "declare hidden i32 @invar_export_host_export_begin_v1(i64)
         declare hidden i32 @invar_export_host_export_end_v1(ptr)
         declare hidden i32 @invar_export_host_dispatch_v1(i64, ptr, i32, ptr)
         declare hidden i32 @invar_export_host_export_call_arrays_v1(i32, ptr, i32, ptr, i32, ptr)
",
    );

    ir.push_str(
        "define hidden i32 @invar_export_sig_v1(i64 %ordinal, ptr %out_params, ptr %out_len, ptr %out_result) {
         entry:
         switch i64 %ordinal, label %none [
",
    );
    for (ordinal, _, _, _) in &sig_specs {
        writeln!(ir, "  i64 {ordinal}, label %s{ordinal}").map_err(|e| e.to_string())?;
    }
    ir.push_str(
        "]
",
    );
    for (ordinal, tags, res, _) in &sig_specs {
        let ptr_val = if tags.is_empty() {
            "null".to_string()
        } else {
            format!("@invar_sig_p_{ordinal}")
        };
        writeln!(
            ir,
            "s{ordinal}:
  store ptr {ptr_val}, ptr %out_params
  store i64 {}, ptr %out_len
  store i32 {res}, ptr %out_result
  ret i32 0",
            tags.len()
        )
        .map_err(|e| e.to_string())?;
    }
    ir.push_str(
        "none:
  ret i32 1
}
",
    );

    ir.push_str(
        "define hidden i32 @invar_export_call_entry_v1(i64 %ordinal, ptr %args, ptr %out) {
         entry:
         switch i64 %ordinal, label %none [
",
    );
    for (ordinal, _, _, _) in &sig_specs {
        writeln!(ir, "  i64 {ordinal}, label %c{ordinal}").map_err(|e| e.to_string())?;
    }
    ir.push_str(
        "]
",
    );
    for (ordinal, tags, _, _) in &sig_specs {
        writeln!(ir, "c{ordinal}:").map_err(|e| e.to_string())?;
        let mut call_args = String::new();
        for n in 0..tags.len() {
            writeln!(
                ir,
                "  %p{ordinal}_{n} = getelementptr i64, ptr %args, i64 {n}
  %a{ordinal}_{n} = load i64, ptr %p{ordinal}_{n}"
            )
            .map_err(|e| e.to_string())?;
            write!(call_args, ", i64 %a{ordinal}_{n}").map_err(|e| e.to_string())?;
        }
        writeln!(
            ir,
            "  %r{ordinal} = tail call i32 @{namespace}entry_{ordinal}(ptr %out{call_args})
  ret i32 %r{ordinal}"
        )
        .map_err(|e| e.to_string())?;
    }
    ir.push_str(
        "none:
  call void @invar_export_host_tool_v1(i32 1)
  ret i32 1
}
",
    );

    let mut exported = vec![
        "inv_abi_version_v1".to_owned(),
        format!("{namespace}export_identity_v1"),
        format!("{namespace}export_begin_v1"),
        format!("{namespace}export_end_v1"),
        format!("{namespace}export_call_arrays_v1"),
    ];
    writeln!(
        ir,
        "define dso_local i32 @inv_abi_version_v1() {{ ret i32 1 }}
         define dso_local ptr @{namespace}export_identity_v1() {{ ret ptr @invar_export_input_identity }}
         define dso_local i32 @{namespace}export_begin_v1(i64 %f) {{ %r = tail call i32 @invar_export_host_export_begin_v1(i64 %f)
 ret i32 %r }}
         define dso_local i32 @{namespace}export_end_v1(ptr %o) {{ %r = tail call i32 @invar_export_host_export_end_v1(ptr %o)
 ret i32 %r }}
         define dso_local i32 @{namespace}export_call_arrays_v1(i32 %ord, ptr %args, i32 %argc, ptr %arrs, i32 %cnt, ptr %out) {{ %r = tail call i32 @invar_export_host_export_call_arrays_v1(i32 %ord, ptr %args, i32 %argc, ptr %arrs, i32 %cnt, ptr %out)
 ret i32 %r }}"
    )
    .map_err(|e| e.to_string())?;

    for (ordinal, _, _, has_arr) in &sig_specs {
        if *has_arr {
            continue;
        }
        exported.push(format!("inv_export_{ordinal}"));
        writeln!(
            ir,
            "define dso_local i32 @inv_export_{ordinal}(ptr %args, i32 %argc, ptr %out) {{ %r = tail call i32 @invar_export_host_dispatch_v1(i64 {ordinal}, ptr %args, i32 %argc, ptr %out)
 ret i32 %r }}"
        )
        .map_err(|e| e.to_string())?;
    }

    Ok((ir, exported))
}

fn has_array_parameters(function: &mir::Function) -> bool {
    function.params.iter().any(|p| {
        matches!(
            p.ty,
            Type::ArrayI32 | Type::ArrayU32 | Type::ArrayF32 | Type::ArrayF64 | Type::ArrayBool
        )
    })
}

/// Public scalar tag, or the private HA-1.2 descriptor tag of an admitted
/// `read`/`mut` `Array<i32|u32|f32|f64|bool>` parameter (never a public `inv_arg_v1` tag).
pub(crate) fn parameter_tag(param: &mir::Parameter) -> Result<u32, String> {
    use crate::front::Mode;
    use invar_foreign::host_array as host;
    let element = match param.ty {
        Type::ArrayI32 => host::ELEMENT_I32,
        Type::ArrayU32 => host::ELEMENT_U32,
        Type::ArrayF32 => host::ELEMENT_F32,
        Type::ArrayF64 => host::ELEMENT_F64,
        Type::ArrayBool => host::ELEMENT_BOOL,
        _ => return foreign_tag(&param.ty),
    };
    let mode = match param.mode {
        Some(Mode::Read) => host::MODE_READ,
        Some(Mode::Mut) => host::MODE_MUT,
        _ => return Err(error("export array parameter mode is unsupported")),
    };
    Ok(host::descriptor_tag(element, mode))
}

#[cfg(test)]
#[test]
fn issue_l1_06_f32_export_host_record_validation() {
    let directory = unique_directory().unwrap();
    let source = directory.join("record_tests.rs");
    let executable = directory.join("record_tests");
    let mut host = include_str!("export_host.rs").to_owned();
    host.push_str(
        r#"
const INPUT_IDENTITY: [u8; 32] = [0; 32];
const SIGNATURES: &[(&[u32], u32)] = &[];
unsafe fn call_entry(_: usize, _: &[i64; 8], _: *mut i64) -> i32 { 1 }
#[test]
fn f32_record_metadata() {
    let mut xs = [0u32; 4];
    let record = HostArray { element: 3, mode: 1, data: xs.as_mut_ptr().cast(), len: 4 };
    assert!(entry_for(0x131, record).is_some());
    assert!(entry_for(0x133, HostArray { mode: 3, ..record }).is_some());
    assert!(entry_for(0x133, record).is_none());
    assert!(entry_for(0x121, record).is_none());
    assert!(entry_for(0x141, record).is_none());
    for bad in [
        HostArray { element: 2, ..record }, HostArray { mode: 2, ..record },
        HostArray { len: 1_000_001, ..record }, HostArray { data: ptr::null_mut(), ..record },
        HostArray { len: 0, ..record },
        HostArray { data: ptr::without_provenance_mut(1), ..record },
        HostArray { data: ptr::without_provenance_mut(usize::MAX - 3), len: 2, ..record },
    ] { assert!(entry_for(0x131, bad).is_none()); }
    assert!(entry_for(0x131, HostArray { data: ptr::null_mut(), len: 0, ..record }).is_some());
}
#[test]
fn f64_and_bool_record_metadata() {
    let mut words = [0u64; 4];
    let f64_record = HostArray { element: 4, mode: 1, data: words.as_mut_ptr().cast(), len: 4 };
    assert!(entry_for(0x141, f64_record).is_some());
    assert!(entry_for(0x143, HostArray { mode: 3, ..f64_record }).is_some());
    assert!(entry_for(0x143, f64_record).is_none());
    assert!(entry_for(0x131, f64_record).is_none());
    // f64 needs 8-byte alignment; a 4-aligned address is refused.
    let skewed = HostArray { data: ptr::without_provenance_mut(4), ..f64_record };
    assert!(entry_for(0x141, skewed).is_none());
    let mut bytes = [0u8; 9];
    let bool_record = HostArray { element: 5, mode: 1, data: bytes.as_mut_ptr().wrapping_add(1), len: 3 };
    assert!(entry_for(0x151, bool_record).is_some());
    assert!(entry_for(0x153, HostArray { mode: 3, ..bool_record }).is_some());
    assert!(entry_for(0x141, bool_record).is_none());
    assert!(entry_for(0x151, HostArray { len: 1_000_001, ..bool_record }).is_none());
    assert!(entry_for(0x151, HostArray { len: 0, ..bool_record }).is_none());
    assert!(entry_for(0x151, HostArray { data: ptr::null_mut(), len: 0, ..bool_record }).is_some());
}
"#,
    );
    fs::write(&source, host).unwrap();
    let mut compiler = Command::new(std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into()));
    compiler
        .args(["--edition=2024", "--test"])
        .arg(&source)
        .arg("-o")
        .arg(&executable);
    let result = wait_bounded(compiler).unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let result = wait_bounded(Command::new(executable)).unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stdout)
    );
    fs::remove_dir_all(directory).unwrap();
}
