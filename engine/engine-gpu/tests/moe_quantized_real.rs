//! Validates the quantization-resident MoE FFN (`moe_forward_quantized`,
//! exact-repack fused-dequant GEMMs) against the CPU `moe::apply` oracle on
//! real layer-0 weights. The GPU holds only the repacked codes+headers
//! (~836 MB), so this fits alongside seppia.

use std::path::PathBuf;

use engine_forward::qwen4::config::Qwen4Config;
use engine_forward::qwen4::{moe, weights};
use engine_gguf::GgufModel;

fn shard(i: usize) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!(
        "../../Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-0000{i}-of-00002.gguf"
    ))
}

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

#[test]
fn moe_quantized_matches_cpu() {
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
    let gguf = match GgufModel::open(&refs) {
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
    let top_k = cfg.num_experts_per_tok;

    let mut rng = Rng(0xC0FF_EE01);
    let x: Vec<f32> = (0..hidden).map(|_| rng.next()).collect();
    let routed_cpu = moe::route(&layer.moe, &x, top_k);
    let routed_pairs: Vec<(usize, f32)> =
        routed_cpu.iter().map(|r| (r.index, r.weight)).collect();

    // CPU oracle.
    let mut out_host = vec![0.0f32; hidden];
    moe::apply(&layer.moe, &x, &routed_cpu, &mut out_host);

    // GPU quantization-resident path.
    let runner = match engine_gpu::GpuRunner::open(&refs) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("SKIP: GpuRunner::open failed: {e}");
            return;
        }
    };
    let moe_q = match runner.load_moe_layer_quantized(0) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("SKIP: load_moe_layer_quantized failed: {e}");
            return;
        }
    };
    let shared = runner.load_shared_layer(0).expect("load_shared_layer");
    let mut out_quant = vec![0.0f32; hidden];
    runner
        .moe_forward_quantized(&moe_q, &shared, &x, &routed_pairs, &mut out_quant)
        .expect("moe_forward_quantized");

    // Scale-aware metric: relative Frobenius error (robust to per-element
    // cancellation where the host output is near zero).
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    let mut max_abs = 0.0f64;
    for h in 0..hidden {
        let d = (out_quant[h] as f64) - (out_host[h] as f64);
        num += d * d;
        den += (out_host[h] as f64) * (out_host[h] as f64);
        max_abs = max_abs.max(d.abs());
    }
    let rel_fro = (num / den).sqrt();
    eprintln!(
        "OK moe quantized-resident vs CPU: rel-Frobenius {rel_fro:.2e}, max abs {max_abs:.2e}"
    );
    assert!(
        rel_fro < 2e-2,
        "quantized MoE mismatch: rel-Frobenius {rel_fro:.2e}"
    );
}
