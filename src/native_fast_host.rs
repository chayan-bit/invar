#[repr(C)]
#[derive(Clone, Copy)]
pub struct FastArray {
    pub ptr: *mut u8,
    pub len: u64,
    pub tag: u32,
    pub _pad: u32,
}

impl FastArray {
    const EMPTY: Self = Self { ptr: std::ptr::null_mut(), len: 0, tag: 0, _pad: 0 };

    fn from_array(array: &Array) -> Self {
        match array {
            Array::I32(v) => Self { ptr: v.as_ptr() as *mut u8, len: v.len() as u64, tag: 1, _pad: 0 },
            Array::U32(v) => Self { ptr: v.as_ptr() as *mut u8, len: v.len() as u64, tag: 2, _pad: 0 },
            Array::F64(v) => Self { ptr: v.as_ptr() as *mut u8, len: v.len() as u64, tag: 4, _pad: 0 },
            _ => Self::EMPTY,
        }
    }
}

#[unsafe(no_mangle)]
pub static mut invar_steps_v1: u64 = 0;
#[unsafe(no_mangle)]
pub static mut invar_fuel_v1: u64 = 0;
#[unsafe(no_mangle)]
pub static mut invar_fast_ptr_v1: *const FastArray = std::ptr::null();
#[unsafe(no_mangle)]
pub static mut invar_fast_len_v1: u64 = 0;

fn push_array_slot(runtime: &mut Runtime, array: Array) -> Result<u64, u32> {
    if runtime.arrays.try_reserve(1).is_err() || runtime.fast.try_reserve(1).is_err() {
        return Err(3);
    }
    let slot = FastArray::from_array(&array);
    runtime.arrays.push(Some(array));
    runtime.fast.push(slot);
    unsafe {
        invar_fast_ptr_v1 = runtime.fast.as_ptr();
        invar_fast_len_v1 = runtime.fast.len() as u64;
    }
    Ok(runtime.arrays.len() as u64)
}

fn sync_fast_slot(runtime: &mut Runtime, handle: u64) {
    let idx = handle.wrapping_sub(1) as usize;
    if idx < runtime.fast.len() {
        runtime.fast[idx] = match runtime.arrays.get(idx).and_then(Option::as_ref) {
            Some(a) => FastArray::from_array(a),
            None => FastArray::EMPTY,
        };
    }
}

fn clear_fast_slot(runtime: &mut Runtime, handle: u64) {
    let idx = handle.wrapping_sub(1) as usize;
    if idx < runtime.fast.len() {
        runtime.fast[idx] = FastArray::EMPTY;
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn invar_fuel_exhausted_v1() -> ! {
    let (fuel, steps) = unsafe { (invar_fuel_v1, invar_steps_v1) };
    report(
        "evaluation_limit",
        &format!("\"fuel_limit\":{fuel},\"steps_used_at_limit\":{steps}"),
        4,
    )
}

#[cfg(invar_cached_host)]
#[repr(C)]
struct MetaName {
    ptr: *const u8,
    len: usize,
}

#[cfg(invar_cached_host)]
#[repr(C)]
struct MetaBlob {
    ptr: *const u8,
    len: usize,
    text: usize,
}

#[cfg(invar_cached_host)]
unsafe extern "C" {
    static invar_meta_names_data: [MetaName; 0];
    static invar_meta_names_len: usize;
    static invar_meta_blobs_data: [MetaBlob; 0];
    static invar_meta_blobs_len: usize;
}

#[cfg(invar_cached_host)]
fn meta_name_len() -> usize {
    unsafe { invar_meta_names_len }
}

#[cfg(invar_cached_host)]
fn meta_name(idx: usize) -> &'static str {
    unsafe {
        let entry = &*invar_meta_names_data.as_ptr().add(idx);
        let bytes = std::slice::from_raw_parts(entry.ptr, entry.len);
        std::str::from_utf8_unchecked(bytes)
    }
}

#[cfg(invar_cached_host)]
fn meta_blob(idx: usize) -> Option<(&'static [u8], bool)> {
    unsafe {
        if idx >= invar_meta_blobs_len {
            return None;
        }
        let entry = &*invar_meta_blobs_data.as_ptr().add(idx);
        let bytes = std::slice::from_raw_parts(entry.ptr, entry.len);
        Some((bytes, entry.text != 0))
    }
}

#[cfg(not(invar_cached_host))]
fn meta_name_len() -> usize {
    NAMES.len()
}

#[cfg(not(invar_cached_host))]
fn meta_name(idx: usize) -> &'static str {
    NAMES[idx]
}

#[cfg(not(invar_cached_host))]
fn meta_blob(idx: usize) -> Option<(&'static [u8], bool)> {
    BLOBS.get(idx).copied()
}

fn run_host_with_fuel(fuel: Option<u64>) -> ! {
    let Some(fuel) = fuel.filter(|fuel| *fuel > 0) else {
        eprintln!("expected positive fuel argument");
        process::exit(2);
    };
    unsafe {
        invar_fuel_v1 = fuel;
        invar_steps_v1 = 0;
    }
    RUNTIME.with(|cell| cell.borrow_mut().fuel = fuel);
    std::hint::black_box(invar_debug_render_v1 as extern "C" fn(u64, u32) -> *const u8);
    // SAFETY: `invar_entry_v1` is emitted with this exact C signature and
    // LLVM-verified before linking. Every callback has a fixed ABI version.
    let value = unsafe { invar_entry_v1() } as i32;
    report(
        "ok",
        &format!("\"result\":{{\"type\":\"i32\",\"value\":{value}}}"),
        0,
    );
}

#[cfg(invar_cached_host)]
#[unsafe(no_mangle)]
pub extern "C" fn invar_host_main_v1(argc: i32, argv: *const *const u8) -> i32 {
    let fuel = if argc >= 2 && !argv.is_null() {
        let ptr = unsafe { *argv.add(1) };
        if ptr.is_null() {
            None
        } else {
            let bytes = unsafe { std::ffi::CStr::from_ptr(ptr as *const std::ffi::c_char) }.to_bytes();
            std::str::from_utf8(bytes).ok().and_then(|s| s.parse::<u64>().ok())
        }
    } else {
        Some(1_000_000)
    };
    run_host_with_fuel(fuel);
}
