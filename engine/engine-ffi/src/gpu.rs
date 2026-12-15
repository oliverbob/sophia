//! Safe wrappers over the `engine-kernels` CUDA library (built by
//! `build.rs` via CMake). Host entry points are `ek_*`; this module is
//! the only place raw externs live.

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

extern "C" {
    fn ek_device_count() -> i32;
    fn ek_smoke(out: *mut i32) -> i32;
}