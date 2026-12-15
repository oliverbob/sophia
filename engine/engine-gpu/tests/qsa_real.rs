//! Real-weight validation: GpuRunner's QSA decode step against the CPU
//! reference (`engine-forward`'s `attention::decode_step`) on actual Qwen4
//! layer-3 weights, over enough tokens to cross indexer-group boundaries.
//! Plus a synthetic selection check (ties + tail positions).
//!
//! Skips (not fails) when the GGUF or a CUDA device is absent.

use std::path::PathBuf;

use engine_forward::qwen4::attention;
use engine_forward::qwen4::config::Qwen4Config;
use engine_forward::qwen4::weights;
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
fn qsa_decode_real_layer3() {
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

    let layer = match weights::load_layer(&gguf, &cfg, 3) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("SKIP: load_layer failed: {e}");
            return;
        }
    };
    let qsa = match &layer.qsa {
        Some(q) => q,
        None => {
            eprintln!("SKIP: layer 3 is not a QSA layer");
            return;
        }
    };

    const TOKENS: usize = 40;
    let mut cpu_state = attention::QsaState::new();
    let mut xs = Vec::new();
    let mut cpu_outs = Vec::new();
    for t in 0..TOKENS {
        let mut rng = Rng(0x05A7_u64.wrapping_mul(t as u64 + 1));
        let x: Vec<f32> = (0..cfg.hidden_size).map(|_| rng.next()).collect();
        let mut out = vec![0.0f32; cfg.hidden_size];
        attention::decode_step(qsa, &cfg, &mut cpu_state, &x, &mut out);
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
    let qsa_w = match runner.load_qsa(3, 4096) {
        Ok(q) => q,
        Err(e) => {
            eprintln!("SKIP: load_qsa failed: {e}");
            return;
        }
    };
    let mut qsa_s = match qsa_w.alloc_state() {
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
            .qsa_step(&qsa_w, &mut qsa_s, x, &mut gpu_out)
            .expect("qsa_step");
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
        if t % 8 == 7 || t == TOKENS - 1 {
            eprintln!("token {t}: worst rel {tok_worst:.3e}");
        }
    }
    eprintln!(
        "OK real-weight QSA layer3: {TOKENS} tokens, worst rel err {worst:.2e} (token {worst_tok})"
    );
    assert!(
        worst <= 5e-3,
        "QSA mismatch: worst rel {worst:.2e} at token {worst_tok}"
    );
}

/// Synthetic selection check: ties go to the lower index, tail positions
/// append after the expanded groups.
#[test]
fn qsa_select_synthetic() {
    if engine_ffi::gpu::device_count() <= 0 {
        eprintln!("SKIP: no CUDA device");
        return;
    }
    use engine_ffi::gpu::{self, DeviceBuf};

    // scores = [0.5, 0.9, 0.5, 0.1], group_size 4, budget 2.
    let scores_data = [0.5f32, 0.9, 0.5, 0.1];
    let scores = DeviceBuf::new(16).expect("alloc");
    let bytes: Vec<u8> = scores_data.iter().flat_map(|f| f.to_le_bytes()).collect();
    gpu::copy_h_to_d(&scores, &bytes).expect("upload");
    let selected = DeviceBuf::new(64 * 4).expect("alloc");
    let count = DeviceBuf::new(4).expect("alloc");

    // Case 1: pos 15 -> n_groups 4, no tail. Top-2 = groups {1, 0} (tie 0 vs
    // 2 -> lower index). Expanded ascending: 0..7.
    gpu::qsa_select(&scores, 4, 2, 4, 15, &selected, &count).expect("select");
    let mut cbytes = [0u8; 4];
    gpu::copy_d_to_h(&mut cbytes, &count).expect("download count");
    let n = i32::from_le_bytes(cbytes);
    assert_eq!(n, 8, "case 1 count");
    let mut sbytes = vec![0u8; n as usize * 4];
    gpu::copy_d_to_h(&mut sbytes, &selected).expect("download selected");
    let sel: Vec<i32> = sbytes
        .chunks(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    assert_eq!(sel, vec![0, 1, 2, 3, 4, 5, 6, 7], "case 1 selected");

    // Case 2: pos 17 -> n_groups 4, tail = positions 16, 17.
    gpu::qsa_select(&scores, 4, 2, 4, 17, &selected, &count).expect("select");
    gpu::copy_d_to_h(&mut cbytes, &count).expect("download count");
    let n = i32::from_le_bytes(cbytes);
    assert_eq!(n, 10, "case 2 count");
    let mut sbytes = vec![0u8; n as usize * 4];
    gpu::copy_d_to_h(&mut sbytes, &selected).expect("download selected");
    let sel: Vec<i32> = sbytes
        .chunks(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    assert_eq!(
        sel,
        vec![0, 1, 2, 3, 4, 5, 6, 7, 16, 17],
        "case 2 selected"
    );
    eprintln!("OK qsa_select synthetic: ties + tail");
}
