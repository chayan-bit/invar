//! Pre-compiled cached native host staticlibs + direct linker fast path.
//! - Pure scalar/array standalone programs link a tiny `#![no_std]` Rust host
//!   (~16 KB binaries).
//! - Full standalone programs (sort, fsum, extremum, tc, angle, views, objects,
//!   blobs/text) link a cached pre-compiled `std` Rust host (~320 KB binaries).
//! - On Linux, probes `cc -###` once per toolchain and caches the exact direct
//!   `mold`/`ld.lld` invocation (skipping `cc` shell wrappers + `collect2`),
//!   while caching toolchain identity via `fs::metadata` (zero `rustc -vV`
//!   subprocess per CLI invocation).

use std::{
    ffi::OsString,
    fs,
    path::{Path, PathBuf},
    process::Command,
    sync::{
        OnceLock,
        atomic::{AtomicU64, Ordering},
    },
    time::UNIX_EPOCH,
};

use sha2::{Digest, Sha256};

use super::{error, wait_bounded};

static NEXT_TMP: AtomicU64 = AtomicU64::new(0);
static FAST_LINKER: OnceLock<Option<(&'static str, PathBuf)>> = OnceLock::new();
static TOOLCHAIN_KEY: OnceLock<Option<String>> = OnceLock::new();
static DIRECT_LINK_SPEC: OnceLock<Option<DirectLinkSpec>> = OnceLock::new();
static DIRECT_SHARED_LINK_SPEC: OnceLock<Option<DirectLinkSpec>> = OnceLock::new();

#[derive(Clone, Debug)]
struct DirectLinkSpec {
    linker: String,
    prefix: Vec<String>,
    suffix: Vec<String>,
}

impl DirectLinkSpec {
    fn encode(&self) -> String {
        let mut out = String::new();
        out.push_str(&self.linker);
        out.push('\n');
        for a in &self.prefix {
            out.push_str(a);
            out.push('\n');
        }
        out.push_str("---\n");
        for a in &self.suffix {
            out.push_str(a);
            out.push('\n');
        }
        out
    }

    fn decode(text: &str) -> Option<Self> {
        let mut lines = text.lines();
        let linker = lines.next()?.to_owned();
        let mut prefix = Vec::new();
        let mut suffix = Vec::new();
        let mut in_suffix = false;
        for line in lines {
            if !in_suffix && line == "---" {
                in_suffix = true;
            } else if in_suffix {
                suffix.push(line.to_owned());
            } else {
                prefix.push(line.to_owned());
            }
        }
        in_suffix.then_some(Self {
            linker,
            prefix,
            suffix,
        })
    }
}

fn rustc_bin() -> OsString {
    std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into())
}

fn cc_bin() -> OsString {
    std::env::var_os("CC").unwrap_or_else(|| "cc".into())
}

fn find_in_path(bin: &OsString) -> Option<PathBuf> {
    let p = Path::new(bin);
    if p.components().count() > 1 {
        return p.is_file().then(|| p.to_path_buf());
    }
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let cand = dir.join(bin);
        if cand.is_file() {
            return Some(cand);
        }
    }
    None
}

fn file_stamp(path: &Path) -> Option<String> {
    let canon = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let meta = fs::metadata(&canon).ok()?;
    let mtime = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| (d.as_secs(), d.subsec_nanos()))
        .unwrap_or((0, 0));
    Some(format!(
        "{}:{}:{}:{}",
        canon.to_string_lossy(),
        meta.len(),
        mtime.0,
        mtime.1
    ))
}

fn toolchain_key() -> Option<&'static str> {
    TOOLCHAIN_KEY
        .get_or_init(|| {
            let rustc = rustc_bin();
            if let Some(p) = find_in_path(&rustc)
                && let Some(stamp) = file_stamp(&p)
            {
                return Some(stamp);
            }
            let out = Command::new(rustc).arg("-vV").output().ok()?;
            out.status
                .success()
                .then(|| String::from_utf8_lossy(&out.stdout).into_owned())
        })
        .as_deref()
}

fn unwrap_linker_binary(path: &Path) -> PathBuf {
    let Ok(bytes) = fs::read(path) else {
        return path.to_path_buf();
    };
    if !bytes.starts_with(b"#!") {
        return path.to_path_buf();
    }
    let text = String::from_utf8_lossy(&bytes);
    for token in text.split_whitespace() {
        let clean = token.trim_matches(|c| c == '"' || c == '\'' || c == ';');
        if clean.starts_with('/')
            && (clean.ends_with("/mold") || clean.ends_with("/ld.lld"))
            && clean != path.to_string_lossy()
        {
            let cand = Path::new(clean);
            if cand.is_file()
                && fs::read(cand)
                    .map(|b| !b.starts_with(b"#!"))
                    .unwrap_or(false)
            {
                return cand.to_path_buf();
            }
        }
    }
    path.to_path_buf()
}

fn fast_linker() -> Option<(&'static str, &'static Path)> {
    if !cfg!(target_os = "linux") {
        return None;
    }
    FAST_LINKER
        .get_or_init(|| {
            for (flag, bin) in [("-fuse-ld=mold", "mold"), ("-fuse-ld=lld", "ld.lld")] {
                if let Some(path) = find_in_path(&OsString::from(bin)) {
                    return Some((flag, unwrap_linker_binary(&path)));
                }
            }
            None
        })
        .as_ref()
        .map(|(f, p)| (*f, p.as_path()))
}

pub(super) fn fast_linker_arg() -> Option<&'static str> {
    fast_linker().map(|(flag, _)| flag)
}

fn cache_dir() -> PathBuf {
    if let Some(dir) = std::env::var_os("INVAR_NATIVE_CACHE_DIR") {
        return PathBuf::from(dir);
    }
    std::env::temp_dir().join("invar-native-host-cache-v5")
}

fn digest_hex(parts: &[&[u8]]) -> String {
    let mut hasher = Sha256::new();
    for p in parts {
        hasher.update((p.len() as u64).to_le_bytes());
        hasher.update(p);
    }
    crate::hex::hex(&hasher.finalize())[..24].to_owned()
}

/// Split a `cc -###` linker invocation line (handles quoted tokens).
fn split_shell_tokens(line: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_quote = false;
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '"' => in_quote = !in_quote,
            '\\' if in_quote => {
                if let Some(next) = chars.next() {
                    cur.push(next);
                }
            }
            c if c.is_ascii_whitespace() && !in_quote => {
                if !cur.is_empty() {
                    out.push(std::mem::take(&mut cur));
                }
            }
            c => cur.push(c),
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

fn probe_direct_link_spec(shared: bool) -> Option<DirectLinkSpec> {
    if !cfg!(target_os = "linux") {
        return None;
    }
    let (ld_flag, ld_path) = fast_linker()?;
    let cc = cc_bin();
    let cc_stamp = find_in_path(&cc)
        .and_then(|p| file_stamp(&p))
        .unwrap_or_else(|| cc.to_string_lossy().into_owned());
    let ld_stamp = file_stamp(ld_path).unwrap_or_else(|| ld_path.to_string_lossy().into_owned());
    let kind: &[u8] = if shared {
        b"direct-shared-link-v1"
    } else {
        b"direct-link-v1"
    };
    let spec_key = digest_hex(&[kind, cc_stamp.as_bytes(), ld_stamp.as_bytes()]);
    let dir = cache_dir();
    let spec_file = dir.join(format!("link_spec_{spec_key}.txt"));
    if let Ok(text) = fs::read_to_string(&spec_file)
        && let Some(spec) = DirectLinkSpec::decode(&text)
        && Path::new(&spec.linker).is_file()
    {
        return Some(spec);
    }

    let sentinel_in = "/tmp/__invar_probe_in__.o";
    let sentinel_out = if shared {
        "/tmp/__invar_probe_out__.so"
    } else {
        "/tmp/__invar_probe_out__"
    };
    let mut probe = Command::new(&cc);
    if shared {
        probe.arg("-shared");
    }
    let out = probe
        .arg(ld_flag)
        .args(["-###", sentinel_in, "-lm", "-o", sentinel_out])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let stderr = String::from_utf8_lossy(&out.stderr);
    let link_line = stderr.lines().find(|l| {
        l.contains(sentinel_in)
            && l.contains(sentinel_out)
            && (l.contains("collect2") || l.contains("ld"))
    })?;
    let tokens = split_shell_tokens(link_line);
    if tokens.len() < 4 {
        return None;
    }

    let mut prefix = Vec::new();
    let mut suffix = Vec::new();
    let mut seen_in = false;
    let mut i = 1; // skip collect2 / ld path
    while i < tokens.len() {
        let tok = &tokens[i];
        if tok == sentinel_in {
            seen_in = true;
            i += 1;
            continue;
        }
        if tok == "-o" {
            i += 2; // skip -o sentinel_out
            continue;
        }
        if tok == "-plugin" {
            i += 2;
            continue;
        }
        if tok.starts_with("-plugin-opt=")
            || tok.starts_with("-fuse-ld=")
            || (shared && tok.starts_with("-dynamic-linker="))
        {
            i += 1;
            continue;
        }
        if shared && tok == "-dynamic-linker" {
            i += 2;
            continue;
        }
        if seen_in {
            suffix.push(tok.clone());
        } else {
            prefix.push(tok.clone());
        }
        i += 1;
    }
    if !seen_in {
        return None;
    }
    let spec = DirectLinkSpec {
        linker: ld_path.to_string_lossy().into_owned(),
        prefix,
        suffix,
    };
    let _ = fs::create_dir_all(&dir);
    let encoded = spec.encode();
    let stamp = format!(
        "{}-{}",
        std::process::id(),
        NEXT_TMP.fetch_add(1, Ordering::Relaxed)
    );
    let tmp = dir.join(format!(".tmp-spec-{stamp}.txt"));
    if fs::write(&tmp, encoded.as_bytes()).is_ok() {
        let _ = fs::rename(&tmp, &spec_file);
        let _ = fs::remove_file(&tmp);
    }
    Some(spec)
}

fn direct_link_spec() -> Option<&'static DirectLinkSpec> {
    DIRECT_LINK_SPEC
        .get_or_init(|| probe_direct_link_spec(false))
        .as_ref()
}

fn direct_shared_link_spec() -> Option<&'static DirectLinkSpec> {
    DIRECT_SHARED_LINK_SPEC
        .get_or_init(|| probe_direct_link_spec(true))
        .as_ref()
}

/// True when `ir` only invokes the core scalar/array host subset implemented
/// by the tiny `#![no_std]` Rust host.
pub(super) fn eligible_for_tiny_host(ir: &str) -> bool {
    const FULL_ONLY: &[&str] = &[
        "call i64 @invar_sort_v1(",
        "call i64 @invar_fsum_v1(",
        "call i64 @invar_extremum_v1(",
        "call i64 @invar_tc_step_v1(",
        "call void @invar_tc_reference_v1(",
        "call i64 @invar_angle_convert_v1(",
        "call i64 @invar_text_v1(",
        "call i64 @invar_blob_new_v1(",
        "call i64 @invar_view_new_v1(",
        "call void @invar_view_drop_v1(",
        "call void @invar_object_set_v1(",
        "call i64 @invar_object_take_v1(",
        "call i64 @invar_variant_payload_v1(",
        "call i64 @invar_variant_take_payload_v1(",
        "call i64 @invar_foreign_call_v1(",
        "call i64 @invar_spatial_v1(",
        "@invar_array_new_v1(i32 3,",
    ];
    !FULL_ONLY.iter().any(|needle| ir.contains(needle))
}

fn ensure_cached_host(
    tag: &str,
    host_source: &str,
    opt_level: &str,
    extra_cfgs: &[&str],
) -> Result<(PathBuf, PathBuf, PathBuf), String> {
    let version = toolchain_key().ok_or_else(|| error("rustc version probe failed"))?;
    let key = digest_hex(&[
        tag.as_bytes(),
        opt_level.as_bytes(),
        version.as_bytes(),
        host_source.as_bytes(),
        invar_math::ARCHIVE,
    ]);
    let dir = cache_dir();
    fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let emit_obj = tag == "tiny";
    let host_lib = dir.join(if emit_obj {
        format!("invar_{tag}_{key}.o")
    } else {
        format!("libinvar_{tag}_{key}.a")
    });
    let entry_obj = dir.join(format!("entry_{key}.o"));
    let core_math = dir.join(format!("libinvar_coremath_{key}.a"));

    if !core_math.is_file() {
        let stamp = format!(
            "{}-{}",
            std::process::id(),
            NEXT_TMP.fetch_add(1, Ordering::Relaxed)
        );
        let tmp = dir.join(format!(".tmp-math-{stamp}.a"));
        fs::write(&tmp, invar_math::ARCHIVE).map_err(|e| e.to_string())?;
        let _ = fs::rename(&tmp, &core_math);
        let _ = fs::remove_file(&tmp);
    }
    if !entry_obj.is_file() {
        let stamp = format!(
            "{}-{}",
            std::process::id(),
            NEXT_TMP.fetch_add(1, Ordering::Relaxed)
        );
        let c_src = dir.join(format!(".tmp-entry-{stamp}.c"));
        let tmp_o = dir.join(format!(".tmp-entry-{stamp}.o"));
        fs::write(
            &c_src,
            "extern int invar_host_main_v1(int, const char**);\nint main(int argc, const char** argv) { return invar_host_main_v1(argc, argv); }\n",
        )
        .map_err(|e| e.to_string())?;
        let mut cc = Command::new(cc_bin());
        cc.args(["-c", "-Os", "-ffunction-sections", "-fdata-sections"])
            .arg(&c_src)
            .arg("-o")
            .arg(&tmp_o);
        let res = wait_bounded(cc)?;
        let _ = fs::remove_file(&c_src);
        if !res.status.success() {
            let _ = fs::remove_file(&tmp_o);
            return Err(format!(
                "native entry shim compile failed: {}",
                String::from_utf8_lossy(&res.stderr)
            ));
        }
        let _ = fs::rename(&tmp_o, &entry_obj);
        let _ = fs::remove_file(&tmp_o);
    }
    if !host_lib.is_file() {
        let stamp = format!(
            "{}-{}",
            std::process::id(),
            NEXT_TMP.fetch_add(1, Ordering::Relaxed)
        );
        let rs_src = dir.join(format!(".tmp-{tag}-{stamp}.rs"));
        let tmp_a = dir.join(if emit_obj {
            format!(".tmp-{tag}-{stamp}.o")
        } else {
            format!(".tmp-{tag}-{stamp}.a")
        });
        fs::write(&rs_src, host_source).map_err(|e| e.to_string())?;
        let mut cmd = Command::new(rustc_bin());
        cmd.arg("--edition=2024");
        if emit_obj {
            cmd.arg("--crate-type=lib")
                .arg("--emit=obj")
                .arg("-C")
                .arg("codegen-units=1");
        } else {
            cmd.arg("--crate-type=staticlib").arg("-C").arg("lto=thin");
        }
        cmd.arg(format!("--crate-name=invar_native_{tag}"))
            .arg("-C")
            .arg(format!("opt-level={opt_level}"))
            .arg("-C")
            .arg("panic=abort");
        if !emit_obj {
            let (deps_dir, bigint) = super::dependency_rlib("num_bigint")?;
            cmd.arg("-L")
                .arg(format!("dependency={}", deps_dir.display()))
                .arg("--extern")
                .arg(format!("num_bigint={}", bigint.display()));
        }
        for cfg in extra_cfgs {
            cmd.arg("--cfg").arg(cfg);
        }
        cmd.arg(&rs_src).arg("-o").arg(&tmp_a);
        let built = wait_bounded(cmd)?;
        let _ = fs::remove_file(&rs_src);
        if !built.status.success() {
            let _ = fs::remove_file(&tmp_a);
            return Err(format!(
                "native cached {tag} compile failed: {}",
                String::from_utf8_lossy(&built.stderr)
            ));
        }
        let _ = fs::rename(&tmp_a, &host_lib);
        let _ = fs::remove_file(&tmp_a);
    }
    Ok((host_lib, entry_obj, core_math))
}

pub(super) fn try_link_cached(
    ir: &str,
    full_host_source: &str,
    tiny_host_source: &str,
    object_path: &Path,
    executable: &Path,
) -> Result<bool, String> {
    if !cfg!(any(target_os = "linux", target_os = "macos")) {
        return Ok(false);
    }
    let use_tiny = eligible_for_tiny_host(ir);
    let (host_lib, entry_obj, core_math) = if use_tiny {
        match ensure_cached_host("tiny", tiny_host_source, "z", &[]) {
            Ok(paths) => paths,
            Err(_) => {
                match ensure_cached_host("host", full_host_source, "s", &["invar_cached_host"]) {
                    Ok(paths) => paths,
                    Err(_) => return Ok(false),
                }
            }
        }
    } else {
        match ensure_cached_host("host", full_host_source, "s", &["invar_cached_host"]) {
            Ok(paths) => paths,
            Err(_) => return Ok(false),
        }
    };
    let needs_core_math =
        !use_tiny || ir.contains("call float @cr_") || ir.contains("call double @cr_");

    // Fast path: invoke mold / ld.lld directly using cached CRT args (2-4 ms vs 85 ms via cc wrapper!).
    if let Some(spec) = direct_link_spec() {
        let mut ld = Command::new(&spec.linker);
        if use_tiny && spec.linker.ends_with("/mold") {
            ld.arg("--threads=1");
        }
        ld.args(&spec.prefix)
            .args(["--gc-sections", "--strip-all"])
            .arg(object_path)
            .arg(&entry_obj)
            .arg(&host_lib);
        if needs_core_math {
            ld.arg(&core_math);
        }
        if !use_tiny {
            ld.args(["-lpthread", "-ldl"]);
        }
        ld.args(&spec.suffix).arg("-o").arg(executable);
        if let Ok(linked) = wait_bounded(ld)
            && linked.status.success()
        {
            return Ok(true);
        }
    }

    let mut cc = Command::new(cc_bin());
    if let Some(ld) = fast_linker_arg() {
        cc.arg(ld);
    }
    if cfg!(target_os = "linux") {
        cc.args(["-Wl,--gc-sections", "-Wl,--strip-all"]);
    } else if cfg!(target_os = "macos") {
        cc.args(["-Wl,-dead_strip", "-Wl,-S"]);
    }
    cc.arg(object_path).arg(&entry_obj).arg(&host_lib);
    if needs_core_math {
        cc.arg(&core_math);
    }
    if cfg!(target_os = "linux") {
        if use_tiny {
            cc.arg("-lm");
        } else {
            cc.args(["-lm", "-lpthread", "-ldl"]);
        }
    } else {
        cc.arg("-lm");
    }
    cc.arg("-o").arg(executable);
    let linked = wait_bounded(cc)?;
    if !linked.status.success() {
        return Err(format!(
            "native cached host link failed: {}",
            String::from_utf8_lossy(&linked.stderr)
        ));
    }
    Ok(true)
}

fn ensure_export_host_object(host_source: &str) -> Result<PathBuf, String> {
    let version = toolchain_key().ok_or_else(|| error("rustc version probe failed"))?;
    let key = digest_hex(&[
        b"export-host-obj-v2",
        version.as_bytes(),
        host_source.as_bytes(),
    ]);
    let dir = cache_dir();
    fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let obj = dir.join(format!("invar_export_host_{key}.o"));
    if obj.is_file() {
        return Ok(obj);
    }
    let stamp = format!(
        "{}-{}",
        std::process::id(),
        NEXT_TMP.fetch_add(1, Ordering::Relaxed)
    );
    let rs_src = dir.join(format!(".tmp-exporthost-{stamp}.rs"));
    let tmp_o = dir.join(format!(".tmp-exporthost-{stamp}.o"));
    fs::write(&rs_src, host_source).map_err(|e| e.to_string())?;
    let mut cmd = Command::new(rustc_bin());
    cmd.arg("--edition=2024")
        .arg("--crate-type=lib")
        .arg("--emit=obj")
        .arg("--crate-name=invar_export_host")
        .arg("-C")
        .arg("codegen-units=1")
        .arg("-C")
        .arg("opt-level=2")
        .arg("-C")
        .arg("panic=abort")
        .arg("-C")
        .arg("relocation-model=pic")
        .arg("--cfg")
        .arg("invar_cached_export_host")
        .arg(&rs_src)
        .arg("-o")
        .arg(&tmp_o);
    let built = wait_bounded(cmd)?;
    let _ = fs::remove_file(&rs_src);
    if !built.status.success() {
        let _ = fs::remove_file(&tmp_o);
        return Err(format!(
            "cached export host compile failed: {}",
            String::from_utf8_lossy(&built.stderr)
        ));
    }
    let _ = fs::rename(&tmp_o, &obj);
    let _ = fs::remove_file(&tmp_o);
    Ok(obj)
}

pub(super) fn try_link_export_shared(
    host_source: &str,
    object_path: &Path,
    exported_symbols: &[String],
    scratch_dir: &Path,
    output: &Path,
) -> Result<bool, String> {
    if !cfg!(any(target_os = "linux", target_os = "macos")) {
        return Ok(false);
    }
    let Ok(host_obj) = ensure_export_host_object(host_source) else {
        return Ok(false);
    };

    let version_script = if cfg!(target_os = "linux") {
        let vs_path = scratch_dir.join("exports.map");
        let mut map = String::from(
            "{
  global:
",
        );
        for sym in exported_symbols {
            map.push_str("    ");
            map.push_str(sym);
            map.push_str(
                ";
",
            );
        }
        map.push_str(
            "  local:
    *;
};
",
        );
        fs::write(&vs_path, map).map_err(|e| e.to_string())?;
        Some(vs_path)
    } else {
        None
    };

    // Fast path on Linux: invoke mold / ld.lld directly (~2 ms vs ~1,500 ms via rustc cdylib).
    if let Some(spec) = direct_shared_link_spec()
        && let Some(vs) = &version_script
    {
        let mut ld = Command::new(&spec.linker);
        if spec.linker.ends_with("/mold") {
            ld.arg("--threads=1");
        }
        ld.args(&spec.prefix)
            .args(["-Bsymbolic", "--gc-sections", "--no-undefined"])
            .arg(format!("--version-script={}", vs.display()))
            .arg(object_path)
            .arg(&host_obj)
            .args(&spec.suffix)
            .arg("-o")
            .arg(output);
        if let Ok(linked) = wait_bounded(ld)
            && linked.status.success()
        {
            return Ok(true);
        }
    }

    let mut cc = Command::new(cc_bin());
    if cfg!(target_os = "linux") {
        if let Some(ld) = fast_linker_arg() {
            cc.arg(ld);
        }
        cc.args([
            "-shared",
            "-Wl,-Bsymbolic",
            "-Wl,--gc-sections",
            "-Wl,--no-undefined",
        ]);
        if let Some(vs) = &version_script {
            cc.arg(format!("-Wl,--version-script={}", vs.display()));
        }
    } else if cfg!(target_os = "macos") {
        cc.args(["-dynamiclib", "-Wl,-twolevel_namespace", "-Wl,-dead_strip"]);
        for sym in exported_symbols {
            cc.arg(format!("-Wl,-exported_symbol,_{sym}"));
        }
    }
    cc.arg(object_path).arg(&host_obj).arg("-o").arg(output);
    let linked = wait_bounded(cc)?;
    Ok(linked.status.success())
}
