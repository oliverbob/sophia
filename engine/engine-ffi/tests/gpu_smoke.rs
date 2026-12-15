//! GPU round-trip smoke: proves the Rust -> CMake -> CUDA -> 4090 loop.
//! Skips (not fails) when no CUDA device is present or the device is busy
//! (shared box: another tenant may hold the GPU).

#[test]
fn cuda_round_trip() {
    if engine_ffi::gpu::device_count() <= 0 {
        eprintln!("SKIP: no CUDA device");
        return;
    }
    match engine_ffi::gpu::smoke() {
        Ok(42) => {}
        Ok(other) => panic!("probe returned {other}, expected 42"),
        // -1 = cudaMalloc failed (device busy/OOM): skip, don't fail CI.
        // Any other error is a genuine kernel failure: surface it.
        Err(-1) => eprintln!("SKIP: cudaMalloc failed (GPU busy/OOM?)"),
        Err(rc) => panic!("probe failed with rc={rc}"),
    }
}