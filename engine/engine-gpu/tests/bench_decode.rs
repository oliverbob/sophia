//! Full-model decode-throughput benchmark. Runs the complete model
//! (quantization-resident) and measures decode tok/s to compare against the
//! seppia baseline.
//!
//! Marked `#[ignore]` because it needs the whole model resident in VRAM (~21 GB)
//! — run it in a dedicated window with seppia stopped:
//!
//! ```text
//! cargo test -p engine-gpu --test bench_decode -- --ignored --nocapture
//! ```

use std::path::PathBuf;
use std::time::Instant;

use engine_gpu::{GpuModel, GpuRunner};

fn shard(i: usize) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!(
        "../../Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-0000{i}-of-00002.gguf"
    ))
}

fn argmax(v: &[f32]) -> u32 {
    let mut best = 0usize;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best as u32
}

#[test]
#[ignore]
fn bench_decode() {
    if engine_ffi::gpu::device_count() <= 0 {
        eprintln!("SKIP: no CUDA device");
        return;
    }
    let s1 = shard(1);
    if !s1.exists() {
        eprintln!("SKIP: {} not found", s1.display());
        return;
    }
    let mut paths = vec![s1];
    let s2 = shard(2);
    if s2.exists() {
        paths.push(s2);
    }
    let refs: Vec<&std::path::Path> = paths.iter().map(|p| p.as_path()).collect();

    let runner = match GpuRunner::open(&refs) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("SKIP: GpuRunner::open failed: {e}");
            return;
        }
    };
    let num_layers = runner.config().num_layers;
    let model = match GpuModel::new(runner, num_layers) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("SKIP: GpuModel::new failed (VRAM?): {e}");
            return;
        }
    };
    let mut state = match model.new_request() {
        Ok(s) => s,
        Err(e) => {
            eprintln!("SKIP: new_request failed (VRAM?): {e}");
            return;
        }
    };

    // Warmup (first steps pay lazy init / allocator costs).
    let mut token = 1000u32;
    for _ in 0..3 {
        let logits = model.decode_step(&mut state, token).expect("warmup decode");
        token = argmax(&logits);
    }

    // Timed decode.
    const NSTEPS: usize = 32;
    let t0 = Instant::now();
    for _ in 0..NSTEPS {
        let logits = model.decode_step(&mut state, token).expect("decode");
        token = argmax(&logits);
    }
    let elapsed = t0.elapsed().as_secs_f64();
    let tok_s = NSTEPS as f64 / elapsed;
    eprintln!(
        "BENCH decode: {num_layers} layers, {NSTEPS} steps in {elapsed:.3}s = {tok_s:.1} tok/s"
    );
    assert!(elapsed > 0.0, "benchmark measured zero time");
}
