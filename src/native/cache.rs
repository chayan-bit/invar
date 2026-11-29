//! Pre-compiled cached native host staticlibs + direct C linker fast path.
//! - Pure scalar/array standalone programs link a tiny `#![no_std]` Rust host
//!   (~20 KB binaries, ~20 ms link time).
//! - Full standalone programs (sort, fsum, extremum, tc, angle, views, objects,
//!   blobs/text) link a cached pre-compiled `std` Rust host (~320 KB binaries).

use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
    sync::{
        OnceLock,
        atomic::{AtomicU64, Ordering},
    },
};

use sha2::{Digest, Sha256};

use super::{error, wait_bounded};

static NEXT_TMP: AtomicU64 = AtomicU64::new(0);
static FAST_LINKER_ARG: OnceLock<Option<&'static str>> = OnceLock::new();
static RUSTC_VERSION: OnceLock<Option<String>> = OnceLock::new();

fn rustc_bin() -> std::ffi::OsString {
    std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into())
}

fn cc_bin() -> std::ffi::OsString {
    std::env::var_os("CC").unwrap_or_else(|| "cc".into())
}

fn rustc_version() -> Option<&'static str> {
    RUSTC_VERSION
        .get_or_init(|| {
            let out = Command::new(rustc_bin()).arg("-vV").output().ok()?;
            out.status
                .success()
                .then(|| String::from_utf8_lossy(&out.stdout).into_owned())
        })
        .as_deref()
}

pub(super) fn fast_linker_arg() -> Option<&'static str> {
    if !cfg!(target_os = "linux") {
        return None;
    }
    *FAST_LINKER_ARG.get_or_init(|| {
        for candidate in ["mold", "lld"] {
            if Command::new(candidate)
                .arg("--version")
                .output()
                .is_ok_and(|o| o.status.success())
            {
                return Some(match candidate {
                    "mold" => "-fuse-ld=mold",
                    "lld" => "-fuse-ld=lld",
                    _ => unreachable!(),
                });
            }
        }
        None
    })
}

fn cache_dir() -> PathBuf {
    if let Some(dir) = std::env::var_os("INVAR_NATIVE_CACHE_DIR") {
        return PathBuf::from(dir);
    }
    std::env::temp_dir().join("invar-native-host-cache-v3")
}

fn digest_hex(parts: &[&[u8]]) -> String {
    let mut hasher = Sha256::new();
    for p in parts {
        hasher.update((p.len() as u64).to_le_bytes());
        hasher.update(p);
    }
    crate::hex::hex(&hasher.finalize())[..24].to_owned()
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
    let version = rustc_version().ok_or_else(|| error("rustc version probe failed"))?;
    let key = digest_hex(&[
        tag.as_bytes(),
        opt_level.as_bytes(),
        version.as_bytes(),
        host_source.as_bytes(),
        invar_math::ARCHIVE,
    ]);
    let dir = cache_dir();
    fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let host_lib = dir.join(format!("libinvar_{tag}_{key}.a"));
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
        let tmp_a = dir.join(format!(".tmp-{tag}-{stamp}.a"));
        fs::write(&rs_src, host_source).map_err(|e| e.to_string())?;
        let mut cmd = Command::new(rustc_bin());
        cmd.arg("--edition=2024")
            .arg("--crate-type=staticlib")
            .arg(format!("--crate-name=invar_native_{tag}"))
            .arg("-C")
            .arg(format!("opt-level={opt_level}"))
            .arg("-C")
            .arg("lto=thin")
            .arg("-C")
            .arg("panic=abort");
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
    let needs_core_math = ir.contains("@cr_");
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
