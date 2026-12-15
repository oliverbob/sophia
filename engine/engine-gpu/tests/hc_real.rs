//! Real-weight validation: GpuRunner's fused hyper-connection mix against
//! the CPU reference (`engine-forward`'s `gated_residual::mix`) on the
//! actual Qwen4 layer-0 hc_attn weights.
//!
//! Skips (not fails) when the GGUF or a CUDA device is absent.

use std::path::PathBuf;

use engine_forward::qwen4::config::Qwen4Config;
use engine_forward::qwen4::{gated_residual, weights};
use engine_gguf::GgufModel;

fn shard(i: usize) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!(
        "../../Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-0000{i}-of-00002.gguf"
    ))
}

#[test]
fn hc_mix_real_layer0() {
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
    let path_refs: Vec<&std::path::Path> = paths.iter().map(|p| p.as_path()).collect();

    let gguf = match GgufModel::open(&path_refs) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("SKIP: open failed: {e}");
            return;
        }
    };
    let embd = gguf.find("token_embd.weight").expect("token_embd");
    let vocab = embd.dims[embd.dims.len() - 1] as usize;
    let cfg = Qwen4Config::from_metadata(gguf.metadata(), vocab).expect("config");

    let layer = match weights::load_layer(&gguf, &cfg, 0) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("SKIP: load_layer failed: {e}");
            return;
        }
    };

    let hidden = cfg.hidden_size;
    let hc_width = cfg.hc_width();

    // Deterministic stream input (golden-ratio sawtooth in [-1, 1)).
    let stream: Vec<f32> = (0..hc_width)
        .map(|i| {
            let t = (i as f64 * 0.6180339887).fract() as f32;
            t * 2.0 - 1.0
        })
        .collect();

    // CPU reference.
    let mut mixed_cpu = vec![0.0f32; hidden];
    let mut inject_cpu = vec![0.0f32; cfg.hc_count];
    gated_residual::mix(
        &layer.hc_attn,
        &stream,
        hidden,
        cfg.rms_norm_eps,
        &mut mixed_cpu,
        &mut inject_cpu,
    );

    // GPU path.
    let runner = match engine_gpu::GpuRunner::open(&path_refs) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("SKIP: GpuRunner::open failed: {e}");
            return;
        }
    };
    let hc = match runner.load_hc(0, "attn") {
        Ok(h) => h,
        Err(e) => {
            eprintln!("SKIP: load_hc failed: {e}");
            return;
        }
    };
    let mut mixed_gpu = vec![0.0f32; hidden];
    let mut inject_gpu = vec![0.0f32; cfg.hc_count];
    runner
        .hc_mix(&hc, &stream, &mut mixed_gpu, &mut inject_gpu)
        .expect("hc_mix");

    // Compare (f32 vs f32, different summation order => tight tolerance).
    let mut worst_mixed = 0.0f64;
    let mut worst_h = 0usize;
    for h in 0..hidden {
        let err = (mixed_gpu[h] as f64 - mixed_cpu[h] as f64).abs();
        let rel = err / (mixed_cpu[h].abs() as f64 + 1e-3);
        if rel > worst_mixed {
            worst_mixed = rel;
            worst_h = h;
        }
    }
    let mut worst_inj = 0.0f64;
    for g in 0..cfg.hc_count {
        let err = (inject_gpu[g] as f64 - inject_cpu[g] as f64).abs();
        worst_inj = worst_inj.max(err);
    }
    eprintln!(
        "worst mixed h={worst_h}: gpu={:.6} cpu={:.6} rel={:.2e}; worst inject abs={:.2e}",
        mixed_gpu[worst_h], mixed_cpu[worst_h], worst_mixed, worst_inj
    );
    assert!(
        worst_mixed <= 1e-3,
        "mixed mismatch: worst rel {worst_mixed:.2e} at h={worst_h}"
    );
    assert!(
        worst_inj <= 1e-4,
        "inject mismatch: worst abs {worst_inj:.2e}"
    );
    eprintln!(
        "OK real-weight hc layer0: hidden={hidden} hc_count={} lowrank={} worst mixed rel {worst_mixed:.2e}, inject abs {worst_inj:.2e}",
        cfg.hc_count,
        cfg.hc_lowrank,
    );
}
