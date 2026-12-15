//! Safe wrappers over the `engine-kernels` CUDA library (built by
//! `build.rs` via CMake). Host entry points are `ek_*`; this module is
//! the only place raw externs live. Device memory is opaque per the FFI
//! contract (engine/SPEC.md section 9): handles are u64 pointers Rust
//! never dereferences.

use std::os::raw::c_void;

/// Number of CUDA devices (-1 on error).
pub fn device_count() -> i32 {
    // SAFETY: `ek_device_count` takes no arguments and touches no Rust state.
    unsafe { ek_device_count() }
}

/// Round-trip smoke: alloc -> probe kernel -> copy back -> free on the
/// default device. `Ok(42)` proves the full Rust -> CUDA -> GPU loop.
pub fn smoke() -> Result<i32, i32> {
    let mut out = 0i32;
    // SAFETY: `out` is a valid, initialized, uniquely-borrowed `&mut i32`
    // for the duration of the call; the C side writes at most one int.
    let rc = unsafe { ek_smoke(&mut out) };
    if rc == 0 {
        Ok(out)
    } else {
        Err(rc)
    }
}

/// RAII device-memory allocation. `None` if the allocator failed.
pub struct DeviceBuf(u64);

impl DeviceBuf {
    /// Allocate `bytes` of device memory.
    pub fn new(bytes: usize) -> Option<Self> {
        // SAFETY: `ek_mem_alloc` owns the allocation until `ek_mem_free`.
        let h = unsafe { ek_mem_alloc(bytes as u64) };
        if h == 0 {
            None
        } else {
            Some(Self(h))
        }
    }

    /// Opaque handle (pointer bits) for FFI calls.
    pub fn handle(&self) -> u64 {
        self.0
    }

    /// Raw pointer for FFI calls (never dereferenced in Rust).
    pub fn ptr(&self) -> *mut c_void {
        self.0 as *mut c_void
    }
}

impl Drop for DeviceBuf {
    fn drop(&mut self) {
        // SAFETY: each handle is freed exactly once (owned by this value).
        unsafe { ek_mem_free(self.0) };
    }
}

/// Host -> device byte copy.
pub fn copy_h_to_d(dst: &DeviceBuf, src: &[u8]) -> Result<(), i32> {
    // SAFETY: `src` outlives the call; `dst` has >= src.len() bytes.
    let rc = unsafe { ek_copy_h_to_d(dst.ptr(), src.as_ptr(), src.len()) };
    if rc == 0 {
        Ok(())
    } else {
        Err(rc)
    }
}

/// Device -> host byte copy.
pub fn copy_d_to_h(dst: &mut [u8], src: &DeviceBuf) -> Result<(), i32> {
    // SAFETY: `dst` outlives the call; `src` has >= dst.len() bytes.
    let rc = unsafe { ek_copy_d_to_h(dst.as_mut_ptr(), src.ptr(), dst.len()) };
    if rc == 0 {
        Ok(())
    } else {
        Err(rc)
    }
}

/// Dequantize `numel` elements on the device (quantized `w` -> f32 `out`).
pub fn dequant(type_id: i32, dev_w: &DeviceBuf, dev_out: &DeviceBuf, numel: i64) -> Result<(), i32> {
    // SAFETY: device buffers span the requested ranges (caller-sized).
    let rc = unsafe { ek_dequant(type_id, dev_w.ptr(), dev_out.ptr() as *mut f32, numel) };
    if rc == 0 {
        Ok(())
    } else {
        Err(rc)
    }
}

/// Fused dequant + GEMV on the device: `y = W * x`, W quantized row-major.
pub fn gemv(
    type_id: i32,
    w: &DeviceBuf,
    x: &DeviceBuf,
    y: &DeviceBuf,
    out_dim: i32,
    in_dim: i32,
) -> Result<(), i32> {
    // SAFETY: device buffers span out_dim*in_dim (w), in_dim (x), out_dim (y).
    let rc = unsafe {
        ek_gemv(
            type_id,
            w.ptr(),
            x.ptr() as *const f32,
            y.ptr() as *mut f32,
            out_dim,
            in_dim,
        )
    };
    if rc == 0 {
        Ok(())
    } else {
        Err(rc)
    }
}

extern "C" {
    fn ek_device_count() -> i32;
    fn ek_smoke(out: *mut i32) -> i32;
    fn ek_mem_alloc(bytes: u64) -> u64;
    fn ek_mem_free(p: u64);
    fn ek_copy_h_to_d(dst: *mut c_void, h: *const u8, bytes: usize) -> i32;
    fn ek_copy_d_to_h(dst: *mut u8, src: *const c_void, bytes: usize) -> i32;
    fn ek_dequant(type_id: i32, w: *const c_void, out: *mut f32, numel: i64) -> i32;
    fn ek_gemv(
        type_id: i32,
        w: *const c_void,
        x: *const f32,
        y: *mut f32,
        out_dim: i32,
        in_dim: i32,
    ) -> i32;
}