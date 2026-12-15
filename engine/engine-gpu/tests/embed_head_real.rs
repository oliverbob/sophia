//! Real-weight validation of the embedding lookup and LM head at full scale.
//!
//! Embedding: dequantize `token_embd.weight` (Q5_K, [hidden, vocab]) to f32,
//! gather several token columns on device, compare to the CPU column.
//! LM head: dequantize `output.weight` (Q6_K, [hidden, vocab]) to f32, run
//! `ek_gemv_inout` on a random vector, compare a strided sample of logits to
//! the CPU matvec.
//!
//! Runs the two halves sequentially so peak VRAM stays ~2 GB (one matrix at
//! a time). Skips gracefully when the GGUF, a CUDA device, or VRAM is absent.

use std::path::PathBuf;

use engine_ffi::gpu::{self, DeviceBuf};

fn shard(i: usize) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!(
        "../../Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-0000{i}-of-00002.gguf"
    ))
}

/// Dequantize a tensor to f32 (host), or None if absent.
fn dequant(gguf: &engine_gguf::GgufModel, name: &str) -> Option<Vec<f32>> {
    let t = gguf.find(name)?;
    let data = gguf.tensor_data(name).ok()?;
    let mut out = vec![0.0f32; t.numel as usize];
    engine_quant::dequant_into(t.dtype.id(), data, &mut out).ok()?;
    Some(out)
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
fn embed_and_head_real() {
    if gpu::device_count() <= 0 {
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
    let gguf = match engine_gguf::GgufModel::open(&path_refs) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("SKIP: open failed: {e}");
            return;
        }
    };

    let embd = gguf.find("token_embd.weight").expect("token_embd");
    let hidden = embd.dims[0] as usize;
    let vocab = embd.dims[1] as usize;
    eprintln!("embedding/head: hidden={hidden} vocab={vocab}");

    // ---- Part 1: embedding gather ----
    let embed = match dequant(&gguf, "token_embd.weight") {
        Some(e) => e,
        None => {
            eprintln!("SKIP: token_embd dequant failed");
            return;
        }
    };
    let dev_embed = match DeviceBuf::new(embed.len() * 4) {
        Some(b) => b,
        None => {
            eprintln!("SKIP: no VRAM for f32 embedding (~2 GB)");
            return;
        }
    };
    {
        let bytes: Vec<u8> = embed
            .chunks(4096)
            .flat_map(|c| c.iter().flat_map(|f| f.to_le_bytes()))
            .collect();
        gpu::copy_h_to_d(&dev_embed, &bytes).expect("upload embed");
    }
    let mut worst = 0.0f64;
    for &token in &[0u32, 1, 12345, vocab as u32 - 1] {
        let dev_out = DeviceBuf::new(hidden * 4).expect("alloc out");
        gpu::embed_gather(&dev_embed, vocab as i32, token as i32, &dev_out, hidden as i32)
            .expect("embed_gather");
        let mut got = vec![0.0f32; hidden];
        let mut bytes = vec![0u8; hidden * 4];
        gpu::copy_d_to_h(&mut bytes, &dev_out).expect("download");
        for (h, chunk) in bytes.chunks(4).enumerate() {
            got[h] = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        for h in 0..hidden {
            let want = embed[h * vocab + token as usize];
            let err = (got[h] - want).abs();
            worst = worst.max(f64::from(err));
            let g = got[h];
            assert!(err < 1e-6, "embed token {token} h {h}: gpu {g} vs cpu {want}");
        }
    }
    eprintln!("OK embedding gather: worst abs err {worst:.2e}");
    drop(dev_embed);
    drop(embed);

    // ---- Part 2: LM head ----
    let head = match dequant(&gguf, "output.weight") {
        Some(h) => h,
        None => {
            eprintln!("SKIP: output dequant failed");
            return;
        }
    };
    let dev_head = match DeviceBuf::new(head.len() * 4) {
        Some(b) => b,
        None => {
            eprintln!("SKIP: no VRAM for f32 head (~2 GB)");
            return;
        }
    };
    {
        let bytes: Vec<u8> = head
            .chunks(4096)
            .flat_map(|c| c.iter().flat_map(|f| f.to_le_bytes()))
            .collect();
        gpu::copy_h_to_d(&dev_head, &bytes).expect("upload head");
    }

    let mut rng = Rng(0x1234_5678);
    let x: Vec<f32> = (0..hidden).map(|_| rng.next()).collect();
    let dev_x = DeviceBuf::new(hidden * 4).expect("alloc x");
    let xb: Vec<u8> = x.iter().flat_map(|f| f.to_le_bytes()).collect();
    gpu::copy_h_to_d(&dev_x, &xb).expect("upload x");

    let dev_logits = DeviceBuf::new(vocab * 4).expect("alloc logits");
    gpu::gemv_inout(&dev_head, &dev_x, &dev_logits, hidden as i32, vocab as i32, 1)
        .expect("head gemv");

    let mut logits = vec![0.0f32; vocab];
    let mut lb = vec![0u8; vocab * 4];
    gpu::copy_d_to_h(&mut lb, &dev_logits).expect("download logits");
    for (v, chunk) in lb.chunks(4).enumerate() {
        logits[v] = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
    }

    // Compare a strided sample of logits against the CPU matvec.
    let mut worst_rel = 0.0f64;
    let mut checked = 0;
    let mut v = 0;
    while v < vocab {
        let mut want = 0.0f32;
        for h in 0..hidden {
            want += head[h * vocab + v] * x[h];
        }
        let err = (logits[v] - want).abs();
        let rel = err / (want.abs() + 1e-2);
        worst_rel = worst_rel.max(f64::from(rel));
        checked += 1;
        v += 997;
    }
    eprintln!(
        "OK LM head: checked {checked} logits, worst rel err {worst_rel:.2e}"
    );
    assert!(worst_rel < 1e-3, "LM head mismatch: worst rel {worst_rel:.2e}");
}
