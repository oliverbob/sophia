//! Validates the attention-sublayer composition (hc-attn mix -> token mixer
//! -> inject into the residual stream) against the CPU reference on real
//! layer-0 (Gated DeltaNet) weights. The FFN sublayer needs the full ~3.2 GB
//! MoE and is validated separately; this composition (hc + mixer + inject)
//! is the part that fits alongside seppia.
//!
//! Skips gracefully when the GGUF, a CUDA device, or VRAM is absent.

use std::path::PathBuf;

use engine_forward::qwen4::config::Qwen4Config;
use engine_forward::qwen4::{deltanet, gated_residual, weights};
use engine_gguf::GgufModel;
use engine_gpu::runner::{MixerState, MixerWeights};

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

#[test]
fn layer_attn_sublayer_real() {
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
    let dn = match &layer.deltanet {
        Some(d) => d,
        None => {
            eprintln!("SKIP: layer 0 is not a GDN layer");
            return;
        }
    };

    let hidden = cfg.hidden_size;
    let hc_width = cfg.hc_width();
    let hc_count = cfg.hc_count;

    // Deterministic initial residual stream.
    let mut rng = Rng(0x1C7A0000);
    let stream0: Vec<f32> = (0..hc_width).map(|_| rng.next()).collect();

    // --- CPU: mix -> deltanet step -> inject ---
    let mut mixed = vec![0.0f32; hidden];
    let mut inject = vec![0.0f32; hc_count];
    gated_residual::mix(
        &layer.hc_attn,
        &stream0,
        hidden,
        cfg.rms_norm_eps,
        &mut mixed,
        &mut inject,
    );
    let mut cpu_state = deltanet::DeltaNetState::new(&cfg);
    let mut mixer_out = vec![0.0f32; hidden];
    deltanet::step(dn, &mut cpu_state, &mixed, &cfg, &mut mixer_out);
    let mut stream_cpu = stream0.clone();
    for g in 0..hc_count {
        for h in 0..hidden {
            stream_cpu[g * hidden + h] += mixer_out[h] * inject[g];
        }
    }

    // --- GPU: attention_sublayer ---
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
    let gdn_w = match runner.load_gdn(0) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("SKIP: load_gdn failed: {e}");
            return;
        }
    };
    let gdn_s = match gdn_w.alloc_state() {
        Ok(s) => s,
        Err(e) => {
            eprintln!("SKIP: alloc_state failed: {e}");
            return;
        }
    };
    let mixer_w = MixerWeights::Gdn(gdn_w);
    let mut mixer_s = MixerState::Gdn(gdn_s);
    let mut stream_gpu = stream0.clone();
    runner
        .attention_sublayer(&hc, &mixer_w, &mut mixer_s, &mut stream_gpu)
        .expect("attention_sublayer");

    // --- compare ---
    let mut worst = 0.0f64;
    let mut worst_i = 0usize;
    for i in 0..hc_width {
        let err = (stream_gpu[i] as f64 - stream_cpu[i] as f64).abs();
        let rel = err / (stream_cpu[i].abs() as f64 + 1e-3);
        if rel > worst {
            worst = rel;
            worst_i = i;
        }
    }
    eprintln!(
        "OK attention sublayer layer0: worst rel err {worst:.2e} at i={worst_i}"
    );
    assert!(
        worst <= 2e-3,
        "attention sublayer mismatch: worst rel {worst:.2e} at {worst_i}"
    );
}
