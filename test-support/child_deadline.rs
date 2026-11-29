//! Test harness child processes: wall deadlines, scratch directories and exit
//! checks. Never use this module in production code.
use std::{
    ffi::{OsStr, OsString},
    path::{Path, PathBuf},
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
    time::Duration,
};

pub fn parse_scale(value: &str) -> Result<u32, &'static str> {
    if value.is_empty() || !value.bytes().all(|c| c.is_ascii_digit()) {
        return Err("expected an integer in 1..=64");
    }
    value
        .parse::<u32>()
        .ok()
        .filter(|n| (1..=64).contains(n))
        .ok_or("expected an integer in 1..=64")
}

pub fn wall(base: Duration) -> Duration {
    let scale = match std::env::var("INVAR_TEST_TIMEOUT_SCALE") {
        Ok(value) => {
            parse_scale(&value).expect("INVAR_TEST_TIMEOUT_SCALE: expected an integer in 1..=64")
        }
        Err(std::env::VarError::NotPresent) => 1,
        Err(error) => panic!("INVAR_TEST_TIMEOUT_SCALE: {error}"),
    };
    base.checked_mul(scale)
        .expect("test wall deadline overflow")
}

pub fn seconds(base: u64) -> u64 {
    wall(Duration::from_secs(base)).as_secs()
}

/// GNU timeout owns the process group; TERM then KILL bounds uncooperative children.
/// 124 is timeout; forced kill is SIGKILL (shell status 137). Compilation and execution get separate calls.
pub fn command(base_seconds: u64) -> Command {
    let mut command = Command::new(gnu_timeout());
    command.args(["--kill-after=2", &seconds(base_seconds).to_string()]);
    command
}

/// Windows resolves a bare program name in its system directory before PATH,
/// and `System32\timeout.exe` is a sleep command; take GNU coreutils' from
/// PATH instead (Git for Windows ships it in `usr\bin`).
fn gnu_timeout() -> PathBuf {
    if !cfg!(windows) {
        return "timeout".into();
    }
    let system = std::env::var("SystemRoot")
        .unwrap_or_default()
        .to_lowercase();
    std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default())
        .map(|dir| dir.join("timeout.exe"))
        .find(|path| {
            path.is_file()
                && (system.is_empty()
                    || !path.to_string_lossy().to_lowercase().starts_with(&system))
        })
        .expect("GNU timeout on PATH (Git for Windows usr\\bin)")
}

/// C++17 with UBSan aborting on the first report: the emitted-CPU harness builds.
/// A fresh `<temp>/<prefix>-<pid>-<n>` directory for one compiled harness; the
/// counter keeps concurrent callers in one process apart.
pub fn scratch(prefix: &str) -> PathBuf {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let dir = std::env::temp_dir().join(format!(
        "{prefix}-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir(&dir).unwrap();
    dir
}

pub const CXX17_UBSAN_O1: &[&str] = &[
    "-std=c++17",
    "-O1",
    "-fsanitize=undefined",
    "-fno-sanitize-recover=all",
];
pub const CXX17_UBSAN_O2: &[&str] = &[
    "-std=c++17",
    "-O2",
    "-fsanitize=undefined",
    "-fno-sanitize-recover=all",
];

/// Compile a C++ test harness `source` into `exe` with `$CXX` (else `c++`) and `flags`,
/// under a 120-second base wall deadline; panics with the compiler's stderr on failure.
/// Uses fast linker (`mold`/`lld` on Linux), shared standard-header PCH (Unix), and a
/// content-addressed compiled-binary cache keyed on compiler identity, flags, and exact inputs.
pub fn cxx<S: AsRef<OsStr>>(flags: &[S], source: &Path, exe: &Path) {
    let compiler = PathBuf::from(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()));
    let flag_vec: Vec<OsString> = flags.iter().map(|f| f.as_ref().to_os_string()).collect();
    if let Err(err) = cxx_with_runner(&compiler, &flag_vec, source, exe, |comp, args| {
        let output = command(120)
            .arg(comp)
            .args(args)
            .output()
            .unwrap_or_else(|error| panic!("timeout {comp:?}: {error}"));
        if output.status.success() {
            Ok(())
        } else {
            Err(format!(
                "{comp:?} {}: {}\n{}",
                source.display(),
                output.status,
                String::from_utf8_lossy(&output.stderr)
            ))
        }
    }) {
        panic!("{err}");
    }
}

/// Compile `source` into `exe` using a caller-supplied bounded runner, with fast-linker
/// injection (Linux), shared Unix PCH, and a content-addressed binary cache.
#[allow(dead_code)]
pub fn cxx_with_runner<F>(
    compiler: &Path,
    flags: &[OsString],
    source: &Path,
    exe: &Path,
    mut run: F,
) -> Result<(), String>
where
    F: FnMut(&Path, &[OsString]) -> Result<(), String>,
{
    cxx_fast::compile(compiler, flags, source, exe, &mut run)
}

#[allow(dead_code)]
mod cxx_fast {
    use std::{
        collections::HashSet,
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

    static NEXT_TMP: AtomicU64 = AtomicU64::new(0);
    static FAST_LD: OnceLock<Option<&'static str>> = OnceLock::new();

    const PCH_CORE: &str = "\
#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>
";

    const PCH_IO: &str = "\
#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>
";

    const PCH_CONC17: &str = "\
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
";

    const PCH_CONC20: &str = "\
#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
";

    fn sha256(data: &[u8]) -> [u8; 32] {
        const K: [u32; 64] = [
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
            0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
            0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
            0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
            0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
            0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
            0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
            0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
            0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
            0xc67178f2,
        ];
        let mut h: [u32; 8] = [
            0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
            0x5be0cd19,
        ];
        let bit_len = (data.len() as u64).wrapping_mul(8);
        let mut msg = Vec::with_capacity((data.len() + 9 + 63) & !63);
        msg.extend_from_slice(data);
        msg.push(0x80);
        while (msg.len() % 64) != 56 {
            msg.push(0);
        }
        msg.extend_from_slice(&bit_len.to_be_bytes());
        for chunk in msg.chunks_exact(64) {
            let mut w = [0u32; 64];
            for (i, word) in chunk.chunks_exact(4).enumerate() {
                w[i] = u32::from_be_bytes([word[0], word[1], word[2], word[3]]);
            }
            for i in 16..64 {
                let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
                let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
                w[i] = w[i - 16]
                    .wrapping_add(s0)
                    .wrapping_add(w[i - 7])
                    .wrapping_add(s1);
            }
            let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
            for i in 0..64 {
                let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
                let ch = (e & f) ^ ((!e) & g);
                let t1 = hh
                    .wrapping_add(s1)
                    .wrapping_add(ch)
                    .wrapping_add(K[i])
                    .wrapping_add(w[i]);
                let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
                let maj = (a & b) ^ (a & c) ^ (b & c);
                let t2 = s0.wrapping_add(maj);
                hh = g;
                g = f;
                f = e;
                e = d.wrapping_add(t1);
                d = c;
                c = b;
                b = a;
                a = t1.wrapping_add(t2);
            }
            for (slot, delta) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
                *slot = slot.wrapping_add(delta);
            }
        }
        let mut out = [0u8; 32];
        for (i, word) in h.iter().enumerate() {
            out[i * 4..(i + 1) * 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    fn hex16(digest: &[u8; 32]) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut out = String::with_capacity(32);
        for &b in &digest[..16] {
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 0xf) as usize] as char);
        }
        out
    }

    fn hash_parts(parts: &[&[u8]]) -> String {
        let mut buf = Vec::new();
        for p in parts {
            buf.extend_from_slice(&(p.len() as u64).to_le_bytes());
            buf.extend_from_slice(p);
        }
        hex16(&sha256(&buf))
    }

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

    fn compiler_stamp(compiler: &Path) -> Option<String> {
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

    fn fast_ld_flag() -> Option<&'static str> {
        if !cfg!(target_os = "linux") {
            return None;
        }
        *FAST_LD.get_or_init(|| {
            for (flag, bin) in [("-fuse-ld=mold", "mold"), ("-fuse-ld=lld", "ld.lld")] {
                if find_in_path(Path::new(bin)).is_some() {
                    return Some(flag);
                }
            }
            None
        })
    }

    fn cache_dir() -> PathBuf {
        if let Some(dir) = std::env::var_os("INVAR_TEST_CXX_CACHE_DIR") {
            return PathBuf::from(dir);
        }
        std::env::temp_dir().join("invar-test-cxx-cache-v1")
    }

    fn flag_strings(flags: &[OsString]) -> Vec<String> {
        flags
            .iter()
            .map(|f| f.to_string_lossy().into_owned())
            .collect()
    }

    fn include_dirs(flags: &[String], source: &Path) -> Vec<PathBuf> {
        let mut dirs = Vec::new();
        if let Some(parent) = source.parent() {
            dirs.push(parent.to_path_buf());
        }
        let mut i = 0;
        while i < flags.len() {
            if flags[i] == "-I" && i + 1 < flags.len() {
                dirs.push(PathBuf::from(&flags[i + 1]));
                i += 2;
                continue;
            }
            if let Some(rest) = flags[i].strip_prefix("-I")
                && !rest.is_empty()
            {
                dirs.push(PathBuf::from(rest));
            }
            i += 1;
        }
        dirs
    }

    fn collect_local_includes(
        bytes: &[u8],
        dirs: &[PathBuf],
        visited: &mut HashSet<PathBuf>,
        out: &mut Vec<u8>,
    ) -> bool {
        let Ok(text) = std::str::from_utf8(bytes) else {
            return false;
        };
        for line in text.lines() {
            let trimmed = line.trim_start();
            let Some(rest) = trimmed.strip_prefix("#include") else {
                continue;
            };
            let rest = rest.trim_start();
            let Some(rest) = rest.strip_prefix('"') else {
                continue;
            };
            let Some(end) = rest.find('"') else {
                return false;
            };
            let rel = &rest[..end];
            let Some(found) = dirs.iter().map(|d| d.join(rel)).find(|p| p.is_file()) else {
                return false;
            };
            let canon = fs::canonicalize(&found).unwrap_or(found);
            if !visited.insert(canon.clone()) {
                continue;
            }
            let Ok(inc_bytes) = fs::read(&canon) else {
                return false;
            };
            out.extend_from_slice(&(rel.len() as u64).to_le_bytes());
            out.extend_from_slice(rel.as_bytes());
            out.extend_from_slice(&(inc_bytes.len() as u64).to_le_bytes());
            out.extend_from_slice(&inc_bytes);
            let mut next_dirs = dirs.to_vec();
            if let Some(p) = canon.parent() {
                next_dirs.insert(0, p.to_path_buf());
            }
            if !collect_local_includes(&inc_bytes, &next_dirs, visited, out) {
                return false;
            }
        }
        true
    }

    fn cache_key(stamp: &str, flags: &[String], source: &Path) -> Option<String> {
        for f in flags {
            if matches!(
                f.as_str(),
                "-c" | "-S" | "-E" | "-include" | "-isystem" | "-MF" | "-MT" | "-MD" | "-MMD"
            ) {
                return None;
            }
        }
        let src_bytes = fs::read(source).ok()?;
        let dirs = include_dirs(flags, source);
        let mut inc_buf = Vec::new();
        let mut visited = HashSet::new();
        if !collect_local_includes(&src_bytes, &dirs, &mut visited, &mut inc_buf) {
            return None;
        }
        let mut skip_next = false;
        let mut norm_flags = Vec::new();
        for f in flags {
            if skip_next {
                skip_next = false;
                continue;
            }
            if f == "-I" {
                skip_next = true;
                continue;
            }
            if f.starts_with("-I") {
                continue;
            }
            norm_flags.push(f.as_str());
        }
        let mut parts: Vec<&[u8]> = vec![b"test-cxx-bin-v1", stamp.as_bytes()];
        for f in norm_flags {
            parts.push(f.as_bytes());
        }
        parts.push(&src_bytes);
        parts.push(&inc_buf);
        Some(hash_parts(&parts))
    }

    fn source_allows_pch(source: &Path) -> bool {
        let Ok(text) = fs::read_to_string(source) else {
            return false;
        };
        if !text.contains("#include <") {
            return false;
        }
        // Skip PCH if the source defines feature-test macros that alter system headers.
        for bad in [
            "#define _GNU_SOURCE",
            "#define _POSIX_",
            "#define _XOPEN_",
            "#define _DEFAULT_SOURCE",
            "#define NDEBUG",
            "#define __STDC_",
        ] {
            if text.contains(bad) {
                return false;
            }
        }
        true
    }

    fn ensure_pch(
        compiler: &Path,
        stamp: &str,
        flags: &[String],
        source: &Path,
    ) -> Option<PathBuf> {
        if !cfg!(unix) || !source_allows_pch(source) {
            return None;
        }
        let mut is_cxx20 = false;
        let mut is_cxx = false;
        for f in flags {
            match f.as_str() {
                "-c" | "-S" | "-E" | "-include" | "-Werror" | "-pedantic" => return None,
                "-std=c++17" | "-std=gnu++17" => is_cxx = true,
                "-std=c++20" | "-std=gnu++20" => {
                    is_cxx = true;
                    is_cxx20 = true;
                }
                _ => {}
            }
        }
        if !is_cxx {
            return None;
        }
        let text = fs::read_to_string(source).ok()?;
        let needs_conc = text.contains("<thread>")
            || text.contains("<barrier>")
            || text.contains("<atomic>")
            || text.contains("<chrono>");
        let needs_io =
            text.contains("<iostream>") || text.contains("<sstream>") || text.contains("<string>");
        let prelude = if needs_conc {
            if is_cxx20 { PCH_CONC20 } else { PCH_CONC17 }
        } else if needs_io {
            PCH_IO
        } else {
            PCH_CORE
        };
        let mut pch_flags: Vec<&str> = Vec::new();
        let mut skip_next = false;
        for f in flags {
            if skip_next {
                skip_next = false;
                continue;
            }
            if matches!(f.as_str(), "-I" | "-L" | "-isystem" | "-o") {
                skip_next = true;
                continue;
            }
            if f.starts_with("-I")
                || f.starts_with("-L")
                || f.starts_with("-l")
                || f.starts_with("-Wl,")
                || f.starts_with("-fuse-ld=")
                || f == "-shared"
                || f == "-dynamiclib"
            {
                continue;
            }
            pch_flags.push(f.as_str());
        }
        let mut parts: Vec<&[u8]> = vec![b"test-cxx-pch-v1", stamp.as_bytes(), prelude.as_bytes()];
        for f in &pch_flags {
            parts.push(f.as_bytes());
        }
        let key = hash_parts(&parts);
        let dir = cache_dir();
        fs::create_dir_all(&dir).ok()?;
        let hpp = dir.join(format!("pch_{key}.hpp"));
        let gch = dir.join(format!("pch_{key}.hpp.gch"));
        if hpp.is_file() && gch.is_file() {
            return Some(hpp);
        }
        let lock = dir.join(format!("pch_{key}.lock"));
        let acquired = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&lock)
            .is_ok();
        if !acquired {
            for _ in 0..200 {
                if hpp.is_file() && gch.is_file() {
                    return Some(hpp);
                }
                if !lock.exists() {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(50));
            }
            return (hpp.is_file() && gch.is_file()).then_some(hpp);
        }
        let uid = format!(
            "{}-{}",
            std::process::id(),
            NEXT_TMP.fetch_add(1, Ordering::Relaxed)
        );
        let tmp_hpp = dir.join(format!(".tmp-pch-{uid}.hpp"));
        let tmp_gch = dir.join(format!(".tmp-pch-{uid}.hpp.gch"));
        let built = (|| -> Option<PathBuf> {
            fs::write(&tmp_hpp, format!("#pragma once\n{prelude}")).ok()?;
            let status = Command::new(compiler)
                .args(&pch_flags)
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
        })();
        let _ = fs::remove_file(&lock);
        built
    }

    pub fn compile<F>(
        compiler: &Path,
        flags: &[OsString],
        source: &Path,
        exe: &Path,
        run: &mut F,
    ) -> Result<(), String>
    where
        F: FnMut(&Path, &[OsString]) -> Result<(), String>,
    {
        let fstrs = flag_strings(flags);
        let stamp = compiler_stamp(compiler);
        let ckey = stamp
            .as_deref()
            .and_then(|st| cache_key(st, &fstrs, source));

        if let Some(key) = &ckey {
            let cached = cache_dir().join(format!("bin_{key}"));
            if cached.is_file() {
                let _ = fs::remove_file(exe);
                if fs::hard_link(&cached, exe).is_ok() {
                    return Ok(());
                }
                if fs::copy(&cached, exe).is_ok() {
                    #[cfg(unix)]
                    {
                        use std::os::unix::fs::PermissionsExt;
                        let _ = fs::set_permissions(exe, fs::Permissions::from_mode(0o555));
                    }
                    return Ok(());
                }
            }
        }

        let is_link = !fstrs
            .iter()
            .any(|f| matches!(f.as_str(), "-c" | "-S" | "-E") || f.starts_with("-fuse-ld="));
        let ld = if is_link { fast_ld_flag() } else { None };
        let pch = stamp
            .as_deref()
            .and_then(|st| ensure_pch(compiler, st, &fstrs, source));

        let build_args = |use_pch: Option<&Path>| -> Vec<OsString> {
            let mut out = Vec::with_capacity(flags.len() + 6);
            out.extend_from_slice(flags);
            if let Some(ld_flag) = ld {
                out.push(OsString::from(ld_flag));
            }
            if let Some(hpp) = use_pch {
                out.push(OsString::from("-include"));
                out.push(hpp.as_os_str().to_os_string());
            }
            out.push(source.as_os_str().to_os_string());
            out.push(OsString::from("-o"));
            out.push(exe.as_os_str().to_os_string());
            out
        };

        let res = if let Some(ref hpp) = pch {
            match run(compiler, &build_args(Some(hpp))) {
                Ok(()) => Ok(()),
                Err(_) => run(compiler, &build_args(None)),
            }
        } else {
            run(compiler, &build_args(None))
        };

        if res.is_ok()
            && let Some(key) = &ckey
            && let Ok(bytes) = fs::read(exe)
            && !bytes.is_empty()
        {
            let dir = cache_dir();
            if fs::create_dir_all(&dir).is_ok() {
                let dst = dir.join(format!("bin_{key}"));
                if !dst.is_file() {
                    let tmp = dir.join(format!(
                        ".tmp-bin-{}-{}",
                        std::process::id(),
                        NEXT_TMP.fetch_add(1, Ordering::Relaxed)
                    ));
                    if fs::write(&tmp, &bytes).is_ok() {
                        #[cfg(unix)]
                        {
                            use std::os::unix::fs::PermissionsExt;
                            let _ = fs::set_permissions(&tmp, fs::Permissions::from_mode(0o555));
                        }
                        let _ = fs::rename(&tmp, &dst);
                        let _ = fs::remove_file(&tmp);
                    }
                }
            }
        }
        res
    }
}

/// Panics with the child's stderr unless it exited successfully.
#[track_caller]
pub fn assert_success(output: &std::process::Output) {
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}
