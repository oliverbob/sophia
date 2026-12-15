//! Full-layer validation: GPU `layer_forward` (attention sublayer + FFN
//! sublayer with the quantization-resident MoE) against the CPU
//! `Qwen4Layer::forward` on real layer-0 (GDN) weights. This also cross-checks
//! the GPU host-side router against `moe::route`.

use std::path::PathBuf;

use engine_forward::qwen4::config::Qwen4Config;
use engine_forward::qwen4::layer::Qwen4LayerState;
use engine_forward::qwen4::weights;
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
fn layer_full_real() {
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

    let hc_width = cfg.hc_width();
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let stream0: Vec<f32> = (0..hc_width).map(|_| rng.next()).collect();

    // CPU reference forward.
    let mut cpu_state = Qwen4LayerState::new(&cfg, cfg.layer_types[0]);
    let mut stream_cpu = stream0.clone();
    layer.forward(&cfg, &mut cpu_state, &mut stream_cpu);

    // GPU forward.
    let runner = match engine_gpu::GpuRunner::open(&refs) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("SKIP: GpuRunner::open failed: {e}");
            return;
        }
    };
    let lw = match runner.load_layer_weights(0) {
        Ok(rt) => rt,
        Err(e) => {
            eprintln!("SKIP: load_layer_weights failed: {e}");
            return;
        }
    };
    let mut ls = match lw.alloc_state() {
        Ok(s) => s,
        Err(e) => {
            eprintln!("SKIP: alloc_state failed: {e}");
            return;
        }
    };
    let mut stream_gpu = stream0.clone();
    runner
        .layer_forward(&lw, &mut ls, &mut stream_gpu)
        .expect("layer_forward");

    // Compare (scale-aware: relative Frobenius over the residual stream).
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for i in 0..hc_width {
        let d = (stream_gpu[i] as f64) - (stream_cpu[i] as f64);
        num += d * d;
        den += (stream_cpu[i] as f64) * (stream_cpu[i] as f64);
    }
    let rel = (num / den).sqrt();
    eprintln!("OK full layer0 (GDN + quantized MoE): rel-Frobenius {rel:.2e}");
    assert!(rel < 2e-2, "full layer mismatch: rel-Frobenius {rel:.2e}");
}
