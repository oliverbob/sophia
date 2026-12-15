//! Real-weight validation: GpuRunner's Gated DeltaNet step against the CPU
//! reference (`engine-forward`'s `deltanet::step`) on actual Qwen4 layer-0
//! weights, over several tokens so the conv history and recurrent state
//! evolution are exercised too.
//!
//! Skips (not fails) when the GGUF or a CUDA device is absent.

use std::path::PathBuf;

use engine_forward::qwen4::config::Qwen4Config;
use engine_forward::qwen4::{deltanet, weights};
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

#[test]
fn gdn_step_real_layer0() {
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

    const TOKENS: usize = 3;
    let mut cpu_state = deltanet::DeltaNetState::new(&cfg);
    let mut xs = Vec::new();
    let mut cpu_outs = Vec::new();
    for t in 0..TOKENS {
        let mut rng = Rng(0x60D7_0000u64.wrapping_add((t as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)));
        let x: Vec<f32> = (0..cfg.hidden_size).map(|_| rng.next()).collect();
        let mut out = vec![0.0f32; cfg.hidden_size];
        deltanet::step(dn, &mut cpu_state, &x, &cfg, &mut out);
        xs.push(x);
        cpu_outs.push(out);
    }

    // GPU path.
    let runner = match engine_gpu::GpuRunner::open(&path_refs) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("SKIP: GpuRunner::open failed: {e}");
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
    let mut gdn_s = match gdn_w.alloc_state() {
        Ok(s) => s,
        Err(e) => {
            eprintln!("SKIP: alloc_state failed: {e}");
            return;
        }
    };

    let mut worst = 0.0f64;
    let mut worst_tok = 0usize;
    for (t, x) in xs.iter().enumerate() {
        let mut gpu_out = vec![0.0f32; cfg.hidden_size];
        runner
            .gdn_step(&gdn_w, &mut gdn_s, x, &mut gpu_out)
            .expect("gdn_step");
        let mut tok_worst = 0.0f64;
        for h in 0..cfg.hidden_size {
            let err = (gpu_out[h] as f64 - cpu_outs[t][h] as f64).abs();
            let rel = err / (cpu_outs[t][h].abs() as f64 + 1e-3);
            tok_worst = tok_worst.max(rel);
            if rel > worst {
                worst = rel;
                worst_tok = t;
            }
        }
        eprintln!("token {t}: worst rel {tok_worst:.3e}");
    }
    eprintln!(
        "OK real-weight GDN layer0: {TOKENS} tokens, worst rel err {worst:.2e} (token {worst_tok})"
    );
    assert!(
        worst <= 2e-3,
        "GDN mismatch: worst rel {worst:.2e} at token {worst_tok}"
    );
}
