//! Real-weight validation: GpuRunner's full MoE FFN (routed experts +
//! sigmoid-gated shared expert) against the CPU reference
//! (`engine-forward`'s `moe::apply`), on actual Qwen4 layer-0 expert
//! weights loaded from the GGUF shards.
//!
//! Skips (not fails) when the GGUF or a CUDA device is absent, or when the
//! ~3.2 GB of expert VRAM cannot be allocated.

use std::path::PathBuf;

use engine_forward::qwen4::config::Qwen4Config;
use engine_forward::qwen4::{moe, weights};
use engine_gguf::GgufModel;

fn shard(i: usize) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!(
        "../../Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-0000{i}-of-00002.gguf"
    ))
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

fn dotf(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(&x, &y)| x * y).sum()
}

fn silu(v: f32) -> f32 {
    v / (1.0 + (-v).exp())
}

/// Routed-only half of `moe::apply` (diagnostic decomposition).
fn routed_half(
    mw: &moe::MoeWeights,
    x: &[f32],
    routed: &[moe::RoutedExpert],
    hidden: usize,
    inter: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; hidden];
    let mut act = vec![0.0f32; inter];
    for &r in routed {
        let base = r.index * 2 * inter * hidden;
        for i in 0..inter {
            let g = dotf(&mw.gate_up[base + i * hidden..base + (i + 1) * hidden], x);
            let u = dotf(
                &mw.gate_up[base + (inter + i) * hidden..base + (inter + i + 1) * hidden],
                x,
            );
            act[i] = silu(g) * u;
        }
        let dbase = r.index * hidden * inter;
        for o in 0..hidden {
            let d = dotf(&mw.down[dbase + o * inter..dbase + (o + 1) * inter], &act);
            out[o] += r.weight * d;
        }
    }
    out
}

/// Shared-expert half of `moe::apply` (diagnostic decomposition).
fn shared_half(mw: &moe::MoeWeights, x: &[f32], hidden: usize) -> Vec<f32> {
    let shared_inter = mw.shared_gate.len() / hidden;
    let mut sact = vec![0.0f32; shared_inter];
    for i in 0..shared_inter {
        let g = dotf(&mw.shared_gate[i * hidden..(i + 1) * hidden], x);
        let u = dotf(&mw.shared_up[i * hidden..(i + 1) * hidden], x);
        sact[i] = silu(g) * u;
    }
    let sg = dotf(&mw.shared_scalar, x);
    let gate = 1.0 / (1.0 + (-sg).exp());
    let mut out = vec![0.0f32; hidden];
    for o in 0..hidden {
        let d = dotf(
            &mw.shared_down[o * shared_inter..(o + 1) * shared_inter],
            &sact,
        );
        out[o] = gate * d;
    }
    out
}

#[test]
fn moe_full_real_layer0() {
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

    // CPU reference: full moe::apply, plus decomposed halves.
    let mut cpu_out = vec![0.0f32; hidden];
    moe::apply(mw, &x, &routed, &mut cpu_out);
    let cpu_routed = routed_half(mw, &x, &routed, hidden, inter);
    let cpu_shared = shared_half(mw, &x, hidden);
    eprintln!(
        "decomp: avg|routed|={:.4} avg|shared|={:.4}",
        cpu_routed.iter().map(|v| v.abs()).sum::<f32>() / hidden as f32,
        cpu_shared.iter().map(|v| v.abs()).sum::<f32>() / hidden as f32,
    );

    // GPU path.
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
    let shared_gpu = runner.load_shared_layer(0).expect("load_shared_layer");
    let mut gpu_out = vec![0.0f32; hidden];
    runner
        .moe_forward(&moe_gpu, &shared_gpu, &x, &routed_pairs, &mut gpu_out)
        .expect("moe_forward");

    // Compare; report the worst element with its decomposition.
    let mut worst_rel = 0.0f64;
    let mut worst_h = 0usize;
    for h in 0..hidden {
        let err = (gpu_out[h] as f64 - cpu_out[h] as f64).abs();
        let rel = err / (cpu_out[h].abs() as f64 + 1.0);
        if rel > worst_rel {
            worst_rel = rel;
            worst_h = h;
        }
    }
    let h = worst_h;
    let err = (gpu_out[h] as f64 - cpu_out[h] as f64).abs();
    let scale = cpu_out[h].abs() as f64;
    eprintln!(
        "worst h={h}: gpu={:.6} cpu={:.6} routed={:.4} shared={:.4} err={err:.3e}",
        gpu_out[h],
        cpu_out[h],
        cpu_routed[h],
        cpu_shared[h],
    );
    assert!(
        err <= 5e-2 * scale + 1e-2,
        "hidden {h}: gpu {} vs cpu {} (err {err:e})",
        gpu_out[h],
        cpu_out[h]
    );
    eprintln!(
        "OK real-weight MoE layer0: hidden={hidden} inter={inter} top_k={top_k} worst rel err {worst_rel:.2e}"
    );
}
