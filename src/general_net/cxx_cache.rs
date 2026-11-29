//! Shared C++ precompiled-header (`.gch`), fast-linker (`mold`/`ld.lld`), and
//! content-addressed compiled-artifact disk cache for all `general_net` CPU
//! model & host compilers.
//!
//! Safety & isolation guarantees:
//! - Every cache key includes the resolved compiler canonical path + file size +
//!   mtime (or exact SHA-256), the exact flag list, and the exact source bytes.
//! - A nonexistent or failing test compiler never hits another compiler's cache.
//! - Callers still copy cached bytes into their own private scratch directory
//!   before `dlopen`/exec so library globals are never shared across runs.

use std::{
    collections::HashMap,
    ffi::OsString,
    fs,
    path::{Path, PathBuf},
    process::Command,
    sync::{
        Mutex, OnceLock,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, UNIX_EPOCH},
};

use sha2::{Digest, Sha256};

static NEXT_TMP: AtomicU64 = AtomicU64::new(0);
static FAST_LD_FLAG: OnceLock<Option<&'static str>> = OnceLock::new();
type VersionMap = HashMap<(PathBuf, [u8; 32]), (Vec<u8>, Vec<u8>)>;
static VERSION_CACHE: OnceLock<Mutex<VersionMap>> = OnceLock::new();

fn find_in_path(bin: &Path) -> Option<PathBuf> {
    if bin.components().count() > 1 {
        return bin.is_file().then(|| bin.to_path_buf());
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

pub(super) fn compiler_stamp(compiler: &Path) -> Option<String> {
    let resolved = find_in_path(compiler)?;
    let canon = fs::canonicalize(&resolved).unwrap_or(resolved);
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

pub(super) fn fast_ld_flag() -> Option<&'static str> {
    if !cfg!(target_os = "linux") {
        return None;
    }
    *FAST_LD_FLAG.get_or_init(|| {
        for (flag, bin) in [("-fuse-ld=mold", "mold"), ("-fuse-ld=lld", "ld.lld")] {
            if find_in_path(Path::new(&OsString::from(bin))).is_some() {
                return Some(flag);
            }
        }
        None
    })
}

fn cache_dir() -> PathBuf {
    if let Some(dir) = std::env::var_os("INVAR_CPU_MODEL_CACHE_DIR") {
        return PathBuf::from(dir);
    }
    std::env::temp_dir().join("invar-cpu-model-cache-v2")
}

fn digest_hex(parts: &[&[u8]]) -> String {
    let mut h = Sha256::new();
    for p in parts {
        h.update((p.len() as u64).to_le_bytes());
        h.update(p);
    }
    crate::hex::hex(&h.finalize())[..32].to_owned()
}

fn artifact_path(
    tag: &str,
    stamp: &str,
    flags: &[&str],
    code_digest: &[u8; 32],
    ext: &str,
) -> PathBuf {
    let mut h = Sha256::new();
    h.update(b"cxx-cache-v2");
    h.update(tag.as_bytes());
    h.update(stamp.as_bytes());
    for f in flags {
        h.update((f.len() as u64).to_le_bytes());
        h.update(f.as_bytes());
    }
    h.update(code_digest);
    let key = &crate::hex::hex(&h.finalize())[..32];
    if ext.is_empty() {
        cache_dir().join(format!("{tag}_{key}"))
    } else {
        cache_dir().join(format!("{tag}_{key}.{ext}"))
    }
}

pub(super) fn read_cached(
    tag: &str,
    stamp: &str,
    flags: &[&str],
    code_digest: &[u8; 32],
    ext: &str,
) -> Option<Vec<u8>> {
    let path = artifact_path(tag, stamp, flags, code_digest, ext);
    fs::read(path).ok().filter(|b| !b.is_empty())
}

pub(super) fn write_cached(
    tag: &str,
    stamp: &str,
    flags: &[&str],
    code_digest: &[u8; 32],
    ext: &str,
    bytes: &[u8],
) {
    let dir = cache_dir();
    if fs::create_dir_all(&dir).is_err() {
        return;
    }
    let dst = artifact_path(tag, stamp, flags, code_digest, ext);
    if dst.is_file() {
        return;
    }
    let tmp = dir.join(format!(
        ".tmp-{tag}-{}-{}",
        std::process::id(),
        NEXT_TMP.fetch_add(1, Ordering::Relaxed),
    ));
    if fs::write(&tmp, bytes).is_ok() {
        let _ = fs::rename(&tmp, &dst);
        let _ = fs::remove_file(&tmp);
    }
}

/// Ensure the precompiled header for `(compiler, flags, prelude)` exists and
/// return the `.hpp` path to pass via `-include <hpp>`.
pub(super) fn ensure_pch(
    compiler: &Path,
    stamp: &str,
    flags: &[&str],
    guard_macro: &str,
    prelude: &str,
) -> Option<PathBuf> {
    if !cfg!(unix) {
        return None;
    }
    let mut parts: Vec<&[u8]> = vec![
        b"pch-v2",
        stamp.as_bytes(),
        guard_macro.as_bytes(),
        prelude.as_bytes(),
    ];
    for f in flags {
        parts.push(f.as_bytes());
    }
    let key = digest_hex(&parts);
    let dir = cache_dir();
    fs::create_dir_all(&dir).ok()?;
    let hpp = dir.join(format!("pch_{key}.hpp"));
    let gch = dir.join(format!("pch_{key}.hpp.gch"));
    if hpp.is_file() && gch.is_file() {
        return Some(hpp);
    }
    let uid = format!(
        "{}-{}",
        std::process::id(),
        NEXT_TMP.fetch_add(1, Ordering::Relaxed)
    );
    let tmp_hpp = dir.join(format!(".tmp-pch-{uid}.hpp"));
    let tmp_gch = dir.join(format!(".tmp-pch-{uid}.hpp.gch"));
    let contents = format!("#pragma once\n#define {guard_macro} 1\n{prelude}\n");
    fs::write(&tmp_hpp, contents).ok()?;
    let status = Command::new(compiler)
        .args(flags)
        .args(["-x", "c++-header"])
        .arg(&tmp_hpp)
        .arg("-o")
        .arg(&tmp_gch)
        .output()
        .ok()?;
    if !status.status.success() {
        let _ = fs::remove_file(&tmp_hpp);
        let _ = fs::remove_file(&tmp_gch);
        return None;
    }
    if !hpp.is_file() {
        let _ = fs::rename(&tmp_hpp, &hpp);
    }
    let _ = fs::remove_file(&tmp_hpp);
    let _ = fs::rename(&tmp_gch, &gch);
    let _ = fs::remove_file(&tmp_gch);
    (hpp.is_file() && gch.is_file()).then_some(hpp)
}

/// Cached `compiler --version` keyed by `(compiler_path, compiler_sha256)`.
pub(super) fn compiler_version(
    compiler: &Path,
    compiler_hash: [u8; 32],
    evidence: &Path,
    deadline: Duration,
) -> Result<(bool, Vec<u8>, Vec<u8>), String> {
    let map = VERSION_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let key = (compiler.to_path_buf(), compiler_hash);
    if let Ok(guard) = map.lock()
        && let Some((out, err)) = guard.get(&key)
    {
        return Ok((true, out.clone(), err.clone()));
    }
    let (ok, out, err) = super::compiler_child::bounded(
        Command::new(compiler).arg("--version"),
        evidence,
        deadline,
    )?;
    if ok && let Ok(mut guard) = map.lock() {
        guard.insert(key, (out.clone(), err.clone()));
    }
    Ok((ok, out, err))
}

/// Compile a C++ shared library with optional PCH, fast linker, and disk cache.
#[allow(clippy::too_many_arguments)]
pub(super) fn compile_shared_cached(
    tag: &str,
    compiler: &Path,
    options: &[&str],
    pch: Option<(&str, &str)>,
    source_path: &Path,
    code_bytes: &[u8],
    library: &Path,
    evidence: &Path,
    deadline: Duration,
) -> Result<(bool, Vec<u8>, Vec<u8>), String> {
    let stamp = compiler_stamp(compiler);
    let code_digest: [u8; 32] = Sha256::digest(code_bytes).into();
    let ext = std::env::consts::DLL_EXTENSION;
    if let Some(st) = stamp.as_deref()
        && let Some(cached) = read_cached(tag, st, options, &code_digest, ext)
        && fs::write(library, &cached).is_ok()
    {
        return Ok((true, Vec::new(), Vec::new()));
    }
    let mut command = Command::new(compiler);
    command.args(options).arg(if cfg!(target_os = "macos") {
        "-dynamiclib"
    } else {
        "-shared"
    });
    if let Some(ld) = fast_ld_flag() {
        command.arg(ld);
    }
    if let (Some(st), Some((guard, prelude))) = (stamp.as_deref(), pch)
        && let Some(hpp) = ensure_pch(compiler, st, options, guard, prelude)
    {
        command.arg("-include").arg(hpp);
    }
    command.arg(source_path).arg("-o").arg(library);
    let res = super::compiler_child::bounded(&mut command, evidence, deadline)?;
    if res.0
        && let Some(st) = stamp.as_deref()
        && let Ok(bytes) = fs::read(library)
    {
        write_cached(tag, st, options, &code_digest, ext, &bytes);
    }
    Ok(res)
}

pub(super) const ABI11_PCH: &str = "#include <climits>\n#include <cstddef>\n#include <cstring>\n#include <memory>\n#include <new>\n#include <type_traits>\n";

pub(super) fn compile_abi11(
    compiler: &Path,
    options: &[&str],
    source_path: &Path,
    code_bytes: &[u8],
    library: &Path,
    evidence: &Path,
    deadline: Duration,
) -> Result<(bool, Vec<u8>, Vec<u8>), String> {
    compile_shared_cached(
        "abi11-host",
        compiler,
        options,
        Some(("INVAR_ABI11_PCH", ABI11_PCH)),
        source_path,
        code_bytes,
        library,
        evidence,
        deadline,
    )
}
