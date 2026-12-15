//! Real-weight integration: run the DFlash2 layer-0 stateless forward over
//! actual BF16 weights from model.safetensors and gate on properties that
//! must hold for any correct causal transformer:
//! - determinism
//! - finiteness
//! - causality (perturbing the last input row cannot change earlier rows)
//! - weight sanity (loaded weights look like trained weights)
//!
//! Skipped when the model files are absent.

use std::path::Path;

use engine_forward::dflash2::{layer_forward, DFlash2Layer, Q_DIM};
use engine_forward::Mat;
use engine_model::safetensors::SafeTensors;

fn dflash2_path() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../Qwen4-35B-A3B/DFlash2/model.safetensors")
}

fn mat(st: &SafeTensors, name: &str) -> Mat {
    let meta = st.meta(name).unwrap_or_else(|| panic!("{name} missing"));
    let data = st.to_f32(name).unwrap_or_else(|| panic!("{name} not convertible"));
    assert_eq!(data.len(), meta.numel() as usize);
    Mat {
        rows: meta.shape[0] as usize,
        cols: meta.shape[1] as usize,
        data,
    }
}

fn vec(st: &SafeTensors, name: &str) -> Vec<f32> {
    st.to_f32(name).unwrap_or_else(|| panic!("{name} not convertible"))
}

fn load_layer0(st: &SafeTensors) -> DFlash2Layer {
    DFlash2Layer {
        input_norm: vec(st, "layers.0.input_layernorm.weight"),
        wq: mat(st, "layers.0.self_attn.q_proj.weight"),
        wk: mat(st, "layers.0.self_attn.k_proj.weight"),
        wv: mat(st, "layers.0.self_attn.v_proj.weight"),
        wo: mat(st, "layers.0.self_attn.o_proj.weight"),
        q_norm: vec(st, "layers.0.self_attn.q_norm.weight"),
        k_norm: vec(st, "layers.0.self_attn.k_norm.weight"),
        post_norm: vec(st, "layers.0.post_attention_layernorm.weight"),
        w_gate: mat(st, "layers.0.mlp.gate_proj.weight"),
        w_up: mat(st, "layers.0.mlp.up_proj.weight"),
        w_down: mat(st, "layers.0.mlp.down_proj.weight"),
    }
}

fn synthetic_input(seq: usize, seed: u32) -> Mat {
    // Deterministic pseudo-input in a realistic magnitude range.
    let mut state = seed;
    let mut data = Vec::with_capacity(seq * Q_DIM);
    for _ in 0..seq * Q_DIM {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        let v = (state >> 8) as f32 / 8388608.0 - 1.0; // [-1, 1)
        data.push(v * 0.5);
    }
    Mat {
        rows: seq,
        cols: Q_DIM,
        data,
    }
}

#[test]
fn dflash2_layer0_real_weights() {
    let path = dflash2_path();
    if !path.exists() {
        eprintln!("SKIP: {} not found", path.display());
        return;
    }
    let st = SafeTensors::open(&path).expect("open safetensors");
    let layer = load_layer0(&st);

    // Weight sanity: norms near 1, projections small.
    for (name, w) in [
        ("q_proj", &layer.wq),
        ("k_proj", &layer.wk),
        ("gate_proj", &layer.w_gate),
    ] {
        let mean_abs: f32 = w.data.iter().map(|v| v.abs()).sum::<f32>() / w.data.len() as f32;
        assert!(
            mean_abs < 1.0,
            "{name} mean_abs {mean_abs} looks untrained/garbage"
        );
    }

    let x = synthetic_input(6, 42);
    let mut out1 = Mat::zeros(6, Q_DIM);
    let mut out2 = Mat::zeros(6, Q_DIM);
    layer_forward(&layer, &x, 1e-6, &mut out1);
    layer_forward(&layer, &x, 1e-6, &mut out2);

    // Determinism.
    assert_eq!(out1.data, out2.data, "layer forward must be deterministic");

    // Finiteness.
    assert!(
        out1.data.iter().all(|v| v.is_finite()),
        "output contains non-finite values"
    );

    // Causality: perturbing the last input row must not change earlier rows.
    let mut x2 = x.clone();
    for c in 0..Q_DIM {
        x2.set(5, c, x2.get(5, c) + 3.0);
    }
    let mut out3 = Mat::zeros(6, Q_DIM);
    layer_forward(&layer, &x2, 1e-6, &mut out3);
    for r in 0..5 {
        for c in 0..Q_DIM {
            assert!(
                (out1.get(r, c) - out3.get(r, c)).abs() < 1e-4,
                "row {r} col {c} leaked future information"
            );
        }
    }
}