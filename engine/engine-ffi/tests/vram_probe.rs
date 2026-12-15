//! How much device memory can a fresh process actually allocate right now?
//! Allocates 64 MiB chunks until failure, reports the total, then frees all.

use engine_ffi::gpu::DeviceBuf;

#[test]
fn probe_free_vram() {
    if engine_ffi::gpu::device_count() <= 0 {
        eprintln!("SKIP: no CUDA device");
        return;
    }
    let chunk = 64 * 1024 * 1024;
    let mut bufs = Vec::new();
    let mut total = 0usize;
    while let Some(b) = DeviceBuf::new(chunk) {
        total += chunk;
        bufs.push(b);
    }
    eprintln!("allocatable now: {} MiB ({} chunks of 64 MiB)", total / (1024 * 1024), bufs.len());
    drop(bufs);
}
