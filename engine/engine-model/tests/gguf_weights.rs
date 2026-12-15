//! Real-artifact tests for the GGUF weight store: directory access, f32
//! decode stats, error paths, and LRU cache behavior. Skipped (not failed)
//! when the model files are absent.

use std::path::Path;
use std::sync::Arc;

use engine_model::gguf::{GgufWeights, WeightError};

fn shard1() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
}

fn open_or_skip() -> Option<GgufWeights> {
    let s1 = shard1();
    if !s1.exists() {
        eprintln!("SKIP: {} not found", s1.display());
        return None;
    }
    Some(
        GgufWeights::open(&[s1.as_path()]).expect("open shard 1"),
    )
}

#[test]
fn opens_and_exposes_directory() {
    let Some(w) = open_or_skip() else { return };
    assert!(w.tensor_count() > 500);
    assert_eq!(w.metadata().string("general.name"), Some("Qwen4-35B-A3B"));

    let t = w.info("blk.0.ssm_a").expect("ssm_a");
    assert_eq!(t.dims, vec![32]);
    assert_eq!(t.numel, 32);
    assert!(w.info("no.such.tensor").is_none());
}

#[test]
fn raw_slice_covers_tensor() {
    let Some(w) = open_or_skip() else { return };
    let t = w.info("blk.0.hc_attn_down_inject.weight").unwrap();
    let raw = w.raw("blk.0.hc_attn_down_inject.weight").unwrap();
    // Q8_0: 34 bytes per 32 weights.
    let expected = t.numel as usize / 32 * 34;
    assert!(raw.len() >= expected, "raw {} < {}", raw.len(), expected);
}

#[test]
fn dequant_into_known_tensor_is_sane() {
    let Some(w) = open_or_skip() else { return };
    let name = "blk.0.hc_attn_down_inject.weight";
    let t = w.info(name).unwrap();
    let mut buf = vec![0.0f32; t.numel as usize];
    w.dequant_into(name, &mut buf).unwrap();

    let n = buf.len() as f64;
    let sum: f64 = buf.iter().map(|&v| f64::from(v)).sum();
    let mean = sum / n;
    let sumsq: f64 = buf.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
    let std = (sumsq / n - mean * mean).max(0.0).sqrt();
    assert!(mean.abs() < 0.05, "mean {mean}");
    assert!(std > 1e-3 && std < 1.0, "std {std}");
    assert!(buf.iter().all(|v| v.is_finite()));
}

#[test]
fn error_paths() {
    let Some(w) = open_or_skip() else { return };
    let name = "blk.0.ssm_a"; // 32 elements

    match w.dequant_into(name, &mut [0.0f32; 31]) {
        Err(WeightError::SizeMismatch { expected, got, .. }) => {
            assert_eq!(expected, 32);
            assert_eq!(got, 31);
        }
        other => panic!("expected SizeMismatch, got {other:?}"),
    }

    match w.dequant_into("no.such.tensor", &mut [0.0f32; 1]) {
        Err(WeightError::UnknownTensor(n)) => assert_eq!(n, "no.such.tensor"),
        other => panic!("expected UnknownTensor, got {other:?}"),
    }
    match w.f32("no.such.tensor") {
        Err(WeightError::UnknownTensor(_)) => {}
        other => panic!("expected UnknownTensor, got {other:?}"),
    }
}

#[test]
fn f32_cache_hits_and_evicts_lru() {
    let s1 = shard1();
    if !s1.exists() {
        eprintln!("SKIP");
        return;
    }
    // Budget 700 B: A (128) + B (128) fit; adding C (512) overflows and
    // must evict the least-recently-used entry (A).
    let w = GgufWeights::open_with_budget(&[s1.as_path()], 700).unwrap();

    let a_name = "blk.0.ssm_a"; // 32 elems = 128 B
    let b_name = "blk.0.ssm_dt.bias"; // 32 elems = 128 B
    let c_name = "blk.0.ssm_norm.weight"; // 128 elems = 512 B

    let a1 = w.f32(a_name).unwrap();
    assert_eq!(w.cached_bytes(), 128);
    let a1_hit = w.f32(a_name).unwrap();
    assert!(Arc::ptr_eq(&a1, &a1_hit), "cache hit returns same allocation");
    let b1 = w.f32(b_name).unwrap();
    assert_eq!(b1.len(), 32);
    assert_eq!(w.cached_bytes(), 256);

    // C does not fit alongside A+B: LRU (A) is evicted to make room.
    let c1 = w.f32(c_name).unwrap();
    assert_eq!(c1.len(), 128);
    assert_eq!(w.cached_bytes(), 640, "B + C cached after evicting A");

    // A was evicted: re-requesting must re-decode. a1 keeps the original
    // allocation alive, so pointer identity is a sound discriminator.
    let a3 = w.f32(a_name).unwrap();
    assert!(!Arc::ptr_eq(&a1, &a3), "evicted tensor must re-decode");
    assert!(a1.iter().zip(a3.iter()).all(|(x, y)| x == y));

    // Oversize tensor (> whole budget): decodes, but is never cached and
    // leaves the cache untouched.
    let big_name = "blk.0.hc_attn_norm.weight"; // 8192 elems = 32 KiB
    let big = w.f32(big_name).unwrap();
    assert_eq!(big.len(), 8192);
    assert_eq!(w.cached_bytes(), 640, "oversize tensor must not be cached");
}
