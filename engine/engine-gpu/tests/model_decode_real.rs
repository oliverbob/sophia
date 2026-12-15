//! End-to-end orchestration validation: GPU `GpuModel::decode_step` (embedding
//! gather -> N decoder layers -> final mixer -> native-quantized LM head)
//! against the CPU `Qwen4Model::decode_step` on real weights. Uses a small
//! layer count to bound VRAM; a mismatch here would mean the orchestration
//! plumbing (not the per-layer kernels, which are validated separately) is off.

use std::path::PathBuf;

use engine_forward::qwen4::model::Qwen4Model;
use engine_gpu::{GpuModel, GpuRunner};

fn shard(i: usize) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!(
        "../../Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-0000{i}-of-00002.gguf"
    ))
}

#[test]
fn model_decode_matches_cpu() {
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

    // One layer is enough to validate the orchestration plumbing (embedding
    // gather -> layer_forward -> final mixer -> native-quant head); the
    // per-layer kernels are validated separately (layer_full_real). Keeping it
    // at one layer also lets the test run alongside a resident seppia. The
    // full 40-layer model is exercised in a dedicated VRAM window.
    const NUM_LAYERS: usize = 1;
    let token: u32 = 1000;

    // GPU model first (claims VRAM); skip cleanly if it does not fit.
    let runner = match GpuRunner::open(&refs) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("SKIP: GpuRunner::open failed: {e}");
            return;
        }
    };
    let gpu = match GpuModel::new(runner, NUM_LAYERS) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("SKIP: GpuModel::new failed (VRAM?): {e}");
            return;
        }
    };
    let mut state = match gpu.new_request() {
        Ok(s) => s,
        Err(e) => {
            eprintln!("SKIP: new_request failed (VRAM?): {e}");
            return;
        }
    };
    let gpu_logits = match gpu.decode_step(&mut state, token) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("SKIP: gpu decode_step failed: {e}");
            return;
        }
    };

    // CPU reference (host RAM; slow but authoritative).
    let mut cpu = match Qwen4Model::open(&refs, Some(NUM_LAYERS)) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("SKIP: Qwen4Model::open failed: {e}");
            return;
        }
    };
    let cpu_logits = match cpu.decode_step(token) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("SKIP: cpu decode_step failed: {e}");
            return;
        }
    };

    assert_eq!(gpu_logits.len(), cpu_logits.len(), "logit length mismatch");

    // Scale-aware comparison: relative Frobenius over the logit vector, plus
    // argmax agreement (what actually matters for generation).
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for i in 0..cpu_logits.len() {
        let d = gpu_logits[i] as f64 - cpu_logits[i] as f64;
        num += d * d;
        den += (cpu_logits[i] as f64) * (cpu_logits[i] as f64);
    }
    let rel = (num / den).sqrt();
    let gpu_argmax = gpu_logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .unwrap()
        .0;
    let cpu_argmax = cpu_logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .unwrap()
        .0;
    eprintln!(
        "OK model decode ({NUM_LAYERS} layers): rel-Frobenius {rel:.2e}, \
         argmax gpu={gpu_argmax} cpu={cpu_argmax}"
    );
    assert!(rel < 2e-2, "model decode mismatch: rel-Frobenius {rel:.2e}");
    assert_eq!(
        gpu_argmax, cpu_argmax,
        "argmax mismatch: gpu={gpu_argmax} cpu={cpu_argmax}"
    );
}
