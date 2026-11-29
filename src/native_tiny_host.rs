#![no_std]
#![allow(non_upper_case_globals)]

use core::panic::PanicInfo;

#[panic_handler]
fn panic(_: &PanicInfo) -> ! {
    unsafe { exit(2) }
}

unsafe extern "C" {
    fn calloc(nmemb: usize, size: usize) -> *mut u8;
    fn realloc(ptr: *mut u8, size: usize) -> *mut u8;
    fn free(ptr: *mut u8);
    fn write(fd: i32, buf: *const u8, count: usize) -> isize;
    fn exit(status: i32) -> !;
    fn invar_entry_v1() -> i64;
    static invar_meta_names_data: [MetaName; 0];
    static invar_meta_names_len: usize;
}

#[repr(C)]
struct MetaName {
    ptr: *const u8,
    len: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct FastArray {
    pub ptr: *mut u8,
    pub len: u64,
    pub tag: u32,
    pub _pad: u32,
}

#[unsafe(no_mangle)]
pub static mut invar_steps_v1: u64 = 0;
#[unsafe(no_mangle)]
pub static mut invar_fuel_v1: u64 = 0;
#[unsafe(no_mangle)]
pub static mut invar_fast_ptr_v1: *const FastArray = core::ptr::null();
#[unsafe(no_mangle)]
pub static mut invar_fast_len_v1: u64 = 0;

const MAX_CLEANUP_EVENTS: usize = 512;

static mut SLOTS_PTR: *mut FastArray = core::ptr::null_mut();
static mut SLOTS_LEN: usize = 0;
static mut SLOTS_CAP: usize = 0;
static mut LIVE_ELEMENTS: usize = 0;
static mut CALL_DEPTH: usize = 0;
static mut CLEANUP: [(usize, usize); MAX_CLEANUP_EVENTS] = [(0, 0); MAX_CLEANUP_EVENTS];
static mut CLEANUP_LEN: usize = 0;

struct Buf {
    data: [u8; 8192],
    len: usize,
}

impl Buf {
    const fn new() -> Self {
        Self { data: [0; 8192], len: 0 }
    }
    fn flush(&mut self, fd: i32) {
        if self.len > 0 {
            unsafe { write(fd, self.data.as_ptr(), self.len); }
            self.len = 0;
        }
    }
    fn push_bytes(&mut self, s: &[u8]) {
        let mut off = 0;
        while off < s.len() {
            if self.len == self.data.len() {
                self.flush(1);
            }
            let n = (self.data.len() - self.len).min(s.len() - off);
            unsafe { core::ptr::copy_nonoverlapping(s.as_ptr().add(off), self.data.as_mut_ptr().add(self.len), n); }
            self.len += n;
            off += n;
        }
    }
    fn push_u64(&mut self, mut n: u64) {
        let mut tmp = [0u8; 20];
        let mut i = 20;
        if n == 0 {
            self.push_bytes(b"0");
            return;
        }
        while n > 0 && i > 0 {
            i -= 1;
            unsafe { *tmp.as_mut_ptr().add(i) = b'0' + (n % 10) as u8; }
            n /= 10;
        }
        let slice = unsafe { core::slice::from_raw_parts(tmp.as_ptr().add(i), 20 - i) };
        self.push_bytes(slice);
    }
    fn push_i32(&mut self, n: i32) {
        if n < 0 {
            self.push_bytes(b"-");
            self.push_u64(n.unsigned_abs() as u64);
        } else {
            self.push_u64(n as u64);
        }
    }
    fn push_json_str(&mut self, s: &[u8]) {
        self.push_bytes(b"\"");
        for &b in s {
            match b {
                b'"' => self.push_bytes(b"\\\""),
                b'\\' => self.push_bytes(b"\\\\"),
                b'\n' => self.push_bytes(b"\\n"),
                b'\r' => self.push_bytes(b"\\r"),
                b'\t' => self.push_bytes(b"\\t"),
                0x20..=0x7e => self.push_bytes(&[b]),
                _ => {
                    const HEX: &[u8; 16] = b"0123456789abcdef";
                    self.push_bytes(&[b'\\', b'u', b'0', b'0', HEX[(b >> 4) as usize], HEX[(b & 0xf) as usize]]);
                }
            }
        }
        self.push_bytes(b"\"");
    }
}

fn finish(status: &[u8], extra_fn: impl FnOnce(&mut Buf), code: i32) -> ! {
    let mut b = Buf::new();
    b.push_bytes(b"{\"schema_version\":3,\"status\":\"");
    b.push_bytes(status);
    b.push_bytes(b"\",\"diagnostics\":[],");
    extra_fn(&mut b);
    b.push_bytes(b",\"steps_used\":");
    b.push_u64(unsafe { invar_steps_v1 });
    b.push_bytes(b",\"cleanup_trace\":[");
    let clen = unsafe { CLEANUP_LEN };
    for i in 0..clen {
        if i > 0 {
            b.push_bytes(b",");
        }
        let (nid, len) = unsafe { *(&raw const CLEANUP as *const (usize, usize)).add(i) };
        let name = unsafe {
            let e = &*invar_meta_names_data.as_ptr().add(nid);
            core::slice::from_raw_parts(e.ptr, e.len)
        };
        b.push_bytes(b"{\"name\":");
        b.push_json_str(name);
        b.push_bytes(b",\"length\":");
        b.push_u64(len as u64);
        b.push_bytes(b"}");
    }
    b.push_bytes(b"]}\n");
    b.flush(1);
    unsafe { exit(code) }
}

fn tool(code: u32) -> ! {
    let name: &[u8] = match code {
        1 => b"NATIVE_ABI",
        2 => b"ARRAY_SIZE_LIMIT",
        3 => b"RESOURCE_LIMIT",
        4 => b"MIR_FOR",
        5 => b"CALL_DEPTH_LIMIT",
        6 => b"NATIVE_TRACE_LIMIT",
        7 => b"TC_INPUT_RANGE",
        _ => b"NATIVE_TOOL",
    };
    finish(b"tool_error", |b| {
        b.push_bytes(b"\"tool_code\":\"");
        b.push_bytes(name);
        b.push_bytes(b"\"");
    }, 2)
}

fn trap(category: u32, start: u32, end: u32) -> ! {
    let name: &[u8] = match category {
        1 => b"INTEGER_OVERFLOW",
        2 => b"DIVISION_BY_ZERO",
        3 => b"INDEX_OUT_OF_BOUNDS",
        4 => b"UNIT_CONVERSION_INEXACT",
        5 => b"ASSERTION_FAILED",
        _ => tool(1),
    };
    finish(b"trap", |b| {
        b.push_bytes(b"\"trap\":{\"category\":\"");
        b.push_bytes(name);
        b.push_bytes(b"\",\"span\":{\"start\":");
        b.push_u64(start as u64);
        b.push_bytes(b",\"end\":");
        b.push_u64(end as u64);
        b.push_bytes(b"}}");
    }, 3)
}

#[unsafe(no_mangle)]
pub extern "C" fn invar_fuel_exhausted_v1() -> ! {
    finish(b"evaluation_limit", |b| {
        b.push_bytes(b"\"fuel_limit\":");
        b.push_u64(unsafe { invar_fuel_v1 });
        b.push_bytes(b",\"steps_used_at_limit\":");
        b.push_u64(unsafe { invar_steps_v1 });
    }, 4)
}

#[unsafe(no_mangle)]
pub extern "C" fn invar_tick_v1() {
    unsafe {
        if invar_steps_v1 == invar_fuel_v1 {
            invar_fuel_exhausted_v1();
        }
        invar_steps_v1 += 1;
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn invar_enter_v1() {
    unsafe {
        if CALL_DEPTH == 64 {
            tool(5);
        }
        CALL_DEPTH += 1;
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn invar_leave_v1() {
    unsafe { CALL_DEPTH -= 1; }
}

#[unsafe(no_mangle)]
pub extern "C" fn invar_trap_v1(category: u32, start: u32, end: u32) {
    trap(category, start, end)
}

#[unsafe(no_mangle)]
pub extern "C" fn invar_tool_v1(code: u32) {
    tool(code)
}

fn elem_size(kind: u32) -> usize {
    match kind {
        1 | 2 => 4,
        4 => 8,
        _ => tool(1),
    }
}

fn alloc_array(kind: u32, len: usize, fill: i64) -> u64 {
    let esz = elem_size(kind);
    let live = unsafe { LIVE_ELEMENTS };
    if len > MAX_ARRAY_LEN || live.checked_add(len).is_none_or(|n| n > MAX_LIVE_ELEMENTS) {
        tool(2);
    }
    unsafe {
        if SLOTS_LEN == SLOTS_CAP {
            let new_cap = if SLOTS_CAP == 0 { 16 } else { SLOTS_CAP * 2 };
            let bytes = new_cap.checked_mul(core::mem::size_of::<FastArray>()).unwrap_or_else(|| tool(3));
            let p = realloc(SLOTS_PTR as *mut u8, bytes) as *mut FastArray;
            if p.is_null() { tool(3); }
            SLOTS_PTR = p;
            SLOTS_CAP = new_cap;
        }
        let ptr = if len == 0 {
            core::ptr::null_mut()
        } else {
            let p = calloc(len, esz);
            if p.is_null() { tool(3); }
            if fill != 0 {
                match kind {
                    1 => {
                        let s = core::slice::from_raw_parts_mut(p as *mut i32, len);
                        s.fill(fill as i32);
                    }
                    2 => {
                        let s = core::slice::from_raw_parts_mut(p as *mut u32, len);
                        s.fill(fill as u32);
                    }
                    4 => {
                        let s = core::slice::from_raw_parts_mut(p as *mut i64, len);
                        s.fill(fill);
                    }
                    _ => tool(1),
                }
            }
            p
        };
        *SLOTS_PTR.add(SLOTS_LEN) = FastArray { ptr, len: len as u64, tag: kind, _pad: 0 };
        SLOTS_LEN += 1;
        LIVE_ELEMENTS += len;
        invar_fast_ptr_v1 = SLOTS_PTR;
        invar_fast_len_v1 = SLOTS_LEN as u64;
        SLOTS_LEN as u64
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn invar_array_new_v1(kind: u32, len: u32) -> u64 {
    alloc_array(kind, len as usize, 0)
}

#[unsafe(no_mangle)]
pub extern "C" fn invar_array_fill_v1(kind: u32, len: u64, fill: i64) -> u64 {
    let Ok(len) = usize::try_from(len) else { tool(2) };
    alloc_array(kind, len, fill)
}

#[unsafe(no_mangle)]
pub extern "C" fn invar_array_set_v1(handle: u64, index: u32, value: i64) {
    unsafe {
        let idx = handle.wrapping_sub(1) as usize;
        if idx >= SLOTS_LEN { tool(1); }
        let slot = &*SLOTS_PTR.add(idx);
        let i = index as usize;
        if i >= slot.len as usize { tool(1); }
        match slot.tag {
            1 => *(slot.ptr as *mut i32).add(i) = value as i32,
            2 => *(slot.ptr as *mut u32).add(i) = value as u32,
            4 => *(slot.ptr as *mut i64).add(i) = value,
            _ => tool(1),
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn invar_array_index_v1(handle: u64, index: u64, start: u32, end: u32) -> i64 {
    unsafe {
        let idx = handle.wrapping_sub(1) as usize;
        if idx >= SLOTS_LEN { tool(1); }
        let slot = &*SLOTS_PTR.add(idx);
        if slot.tag == 0 { tool(1); }
        if index >= slot.len { trap(3, start, end); }
        let i = index as usize;
        match slot.tag {
            1 => i64::from(*(slot.ptr as *const i32).add(i)),
            2 => i64::from(*(slot.ptr as *const u32).add(i)),
            4 => *(slot.ptr as *const i64).add(i),
            _ => tool(1),
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn invar_array_store_v1(handle: u64, index: u64, value: i64, start: u32, end: u32) {
    unsafe {
        let idx = handle.wrapping_sub(1) as usize;
        if idx >= SLOTS_LEN { tool(1); }
        let slot = &*SLOTS_PTR.add(idx);
        if slot.tag == 0 { tool(1); }
        if index >= slot.len { trap(3, start, end); }
        let i = index as usize;
        match slot.tag {
            1 => *(slot.ptr as *mut i32).add(i) = value as i32,
            2 => *(slot.ptr as *mut u32).add(i) = value as u32,
            4 => *(slot.ptr as *mut i64).add(i) = value,
            _ => tool(1),
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn invar_array_len_v1(handle: u64) -> u64 {
    unsafe {
        let idx = handle.wrapping_sub(1) as usize;
        if idx >= SLOTS_LEN { tool(1); }
        let slot = &*SLOTS_PTR.add(idx);
        if slot.tag == 0 { tool(1); }
        slot.len
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn invar_array_drop_v1(handle: u64, name: u32) {
    if handle == 0 { return; }
    unsafe {
        if (name as usize) >= invar_meta_names_len { tool(1); }
        if CLEANUP_LEN == MAX_CLEANUP_EVENTS { tool(6); }
        let idx = handle.wrapping_sub(1) as usize;
        if idx >= SLOTS_LEN { tool(1); }
        let slot = &mut *SLOTS_PTR.add(idx);
        if slot.tag == 0 { tool(1); }
        let len = slot.len as usize;
        if !slot.ptr.is_null() {
            free(slot.ptr);
        }
        *slot = FastArray { ptr: core::ptr::null_mut(), len: 0, tag: 0, _pad: 0 };
        LIVE_ELEMENTS = LIVE_ELEMENTS.checked_sub(len).unwrap_or_else(|| tool(1));
        *(&raw mut CLEANUP as *mut (usize, usize)).add(CLEANUP_LEN) = (name as usize, len);
        CLEANUP_LEN += 1;
    }
}

fn parse_u64(ptr: *const u8) -> Option<u64> {
    if ptr.is_null() { return None; }
    let mut n: u64 = 0;
    let mut i = 0;
    loop {
        let b = unsafe { *ptr.add(i) };
        if b == 0 {
            return (i > 0).then_some(n);
        }
        if !b.is_ascii_digit() { return None; }
        n = n.checked_mul(10)?.checked_add((b - b'0') as u64)?;
        i += 1;
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn invar_host_main_v1(argc: i32, argv: *const *const u8) -> i32 {
    let fuel = if argc >= 2 && !argv.is_null() {
        parse_u64(unsafe { *argv.add(1) })
    } else {
        Some(1_000_000)
    };
    let Some(fuel) = fuel.filter(|&f| f > 0) else {
        let msg = b"expected positive fuel argument\n";
        unsafe { write(2, msg.as_ptr(), msg.len()); exit(2); }
    };
    unsafe {
        invar_fuel_v1 = fuel;
        invar_steps_v1 = 0;
    }
    let value = unsafe { invar_entry_v1() } as i32;
    finish(b"ok", |b| {
        b.push_bytes(b"\"result\":{\"type\":\"i32\",\"value\":");
        b.push_i32(value);
        b.push_bytes(b"}");
    }, 0)
}
