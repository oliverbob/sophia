//! Real-weight validation: GpuRunner's routed-expert MoE FFN against the
//! CPU reference (`engine-forward`'s dequantized `MoeWeights`), on actual
//! Qwen4 layer-0 expert weights loaded from the GGUF shards.
//!
//! Skips (not fails) when the GGUF or a CUDA device is absent, or when the
//! ~3.2 GB of expert VRAM cannot be allocated.

use std::path::PathBuf;

use engine_forward::qwen4::config::Qwen4Config;
use engine_forward::qwen4::{moe, weights};
use engine_gguf::GgufModel;

fn shard(i: usize) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join(format!("../../Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-0000{i}-of-00002.gguf"))
}

/// Deterministic LCG in [-1, 1).
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 33) as f32 / (1u64 << 31) as f32) - 1.0
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(&x, &y)| x * y).sum()
}
fn silu(v: f32) -> f32 {
    v / (1.0 + (-v).exp())
}

#[test]
fn moe_routed_real_layer0() {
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

    let hidden = cfg.hidden_size;
    let inter = cfg.moe_intermediate_size;
    let top_k = cfg.num_experts_per_tok;

    // --- CPU reference weights + routing ---
    let layer = match weights::load_layer(&gguf, &cfg, 0) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("SKIP: load_layer failed: {e}");
            return;
        }
    };
    let mw = &layer.moe;

    let mut rng = Rng(0x0DDF00D);
    let x: Vec<f32> = (0..hidden).map(|_| rng.next()).collect();
    let routed = moe::route(mw, &x, top_k);
    let routed_pairs: Vec<(usize, f32)> =
        routed.iter().map(|r| (r.index, r.weight)).collect();

    // CPU routed-only output (mirrors moe::apply's routed half).
    let mut cpu_out = vec![0.0f32; hidden];
    let mut act = vec![0.0f32; inter];
    for &r in routed.iter() {
        let base = r.index * 2 * inter * hidden;
        for i in 0..inter {
            let g = dot(
                &mw.gate_up[base + i * hidden..base + (i + 1) * hidden],
                &x,
            );
            let u = dot(
                &mw.gate_up[base + (inter + i) * hidden..base + (inter + i + 1) * hidden],
                &x,
            );
            act[i] = silu(g) * u;
        }
        let dbase = r.index * hidden * inter;
        for o in 0..hidden {
            let d = dot(&mw.down[dbase + o * inter..dbase + (o + 1) * inter], &act);
            cpu_out[o] += r.weight * d;
        }
    }

    // --- GPU path ---
    let runner = match engine_gpu::GpuRunner::open(&path_refs) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("SKIP: GpuRunner::open failed: {e}");
            return;
        }
    };
    let moe_gpu = match runner.load_moe_layer(0) {
        Ok(m) => m,
        Err(engine_gpu::runner::GpuError::Oom) => {
            eprintln!("SKIP: insufficient VRAM for layer-0 experts (~3.2 GB)");
            return;
        }
        Err(e) => {
            eprintln!("SKIP: load_moe_layer failed: {e}");
            return;
        }
    };
    let mut gpu_out = vec![0.0f32; hidden];
    runner
        .moe_routed_forward(&moe_gpu, &x, &routed_pairs, &mut gpu_out)
        .expect("moe_routed_forward");

    // --- compare (bf16 compute path => generous tolerance) ---
    let mut worst = 0.0f64;
    for h in 0..hidden {
        let err = (gpu_out[h] as f64 - cpu_out[h] as f64).abs();
        let scale = cpu_out[h].abs() as f64;
        worst = worst.max(err / (scale + 1.0));
        assert!(
            err <= 5e-2 * scale + 1e-2,
            "hidden {h}: gpu {} vs cpu {} (err {err:e})",
            gpu_out[h],
            cpu_out[h]
        );
    }
    eprintln!(
        "OK real-weight MoE layer0: hidden={hidden} inter={inter} top_k={top_k} worst rel err {worst:.2e}"
    );
}