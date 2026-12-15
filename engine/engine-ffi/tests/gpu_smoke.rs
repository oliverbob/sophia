//! GPU round-trip smoke: proves the Rust -> CMake -> CUDA -> 4090 loop.
//! Skips (not fails) when no CUDA device is present.

#[test]
fn cuda_round_trip() {
    if engine_ffi::gpu::device_count() <= 0 {
        eprintln!("SKIP: no CUDA device");
        return;
    }
    assert_eq!(engine_ffi::gpu::smoke(), Ok(42));
}