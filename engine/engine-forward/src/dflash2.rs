//! DFlash2 layer forward (wave 1c real-weight integration).
//!
//! Layout derived from the DFlash2 safetensors header (public artifact):
//! - GQA: 16 query heads × 128 head_dim (q_proj 2048), 2 KV heads
//!   (k/v_proj 256) → kv_head = q_head / 8
//! - QK-norm: per-head RMSNorm with q_norm/k_norm [128]
//! - SwiGLU MLP: gate/up [6144, 2048], down [2048, 6144]
//!
//! The short-convolution tensors (attention_conv/mlp_conv) carry stateful
//! context and are deliberately out of scope for the first correctness
//! gate; this module computes the stateless path.

use crate::attention::causal_attention;
use crate::{rms_norm_in_place, silu_in_place, Mat};

pub const HEAD_DIM: usize = 128;
pub const N_Q_HEADS: usize = 16;
pub const N_KV_HEADS: usize = 2;
pub const Q_DIM: usize = N_Q_HEADS * HEAD_DIM; // 2048
pub const KV_DIM: usize = N_KV_HEADS * HEAD_DIM; // 256

/// Stateless weights for one DFlash2 layer (owned; built once per model).
pub struct DFlash2Layer {
    pub input_norm: Vec<f32>,
    pub wq: Mat,
    pub wk: Mat,
    pub wv: Mat,
    pub wo: Mat,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub post_norm: Vec<f32>,
    pub w_gate: Mat,
    pub w_up: Mat,
    pub w_down: Mat,
}

/// One DFlash2 layer, stateless path: pre-norm → GQA causal attention
/// (with QK-norm) → residual → pre-norm → SwiGLU MLP → residual.
///
/// `x` is `seq × Q_DIM`; returns `seq × Q_DIM`.
pub fn layer_forward(w: &DFlash2Layer, x: &Mat, eps: f32, out: &mut Mat) {
    debug_assert_eq!(x.cols, Q_DIM);
    debug_assert_eq!(out.rows, x.rows);
    debug_assert_eq!(out.cols, Q_DIM);
    let seq = x.rows;

    // --- Attention block ---
    let mut h = x.clone();
    for r in 0..seq {
        rms_norm_in_place(
            &mut h.data[r * Q_DIM..(r + 1) * Q_DIM],
             &w.input_norm,
            eps,
        );
    }
    let q = proj(&h, &w.wq);
    let k = proj(&h, &w.wk);
    let v = proj(&h, &w.wv);

    // Per-head QK-norm, then per-head causal attention with GQA mapping.
    let mut attn = Mat::zeros(seq, Q_DIM);
    let scale = 1.0 / (HEAD_DIM as f32).sqrt();
    let q_per_head = Q_DIM / N_Q_HEADS;
    let kv_per_head = KV_DIM / N_KV_HEADS;
    let mut qh = Mat::zeros(seq, HEAD_DIM);
    let mut kh = Mat::zeros(seq, HEAD_DIM);
    let mut vh = Mat::zeros(seq, HEAD_DIM);
    let mut oh = Mat::zeros(seq, HEAD_DIM);

    for h_idx in 0..N_Q_HEADS {
        let kv_idx = h_idx / (N_Q_HEADS / N_KV_HEADS);
        // Gather head slices and apply per-head RMSNorm.
        for r in 0..seq {
            let qs = &q.data[r * Q_DIM + h_idx * q_per_head..r * Q_DIM + (h_idx + 1) * q_per_head];
            let ks = &k.data[r * KV_DIM + kv_idx * kv_per_head..r * KV_DIM + (kv_idx + 1) * kv_per_head];
            let vs = &v.data[r * KV_DIM + kv_idx * kv_per_head..r * KV_DIM + (kv_idx + 1) * kv_per_head];
            qh.data[r * HEAD_DIM..(r + 1) * HEAD_DIM].copy_from_slice(qs);
            kh.data[r * HEAD_DIM..(r + 1) * HEAD_DIM].copy_from_slice(ks);
            vh.data[r * HEAD_DIM..(r + 1) * HEAD_DIM].copy_from_slice(vs);
            rms_norm_in_place(&mut qh.data[r * HEAD_DIM..(r + 1) * HEAD_DIM], &w.q_norm, eps);
            rms_norm_in_place(&mut kh.data[r * HEAD_DIM..(r + 1) * HEAD_DIM], &w.k_norm, eps);
        }
        causal_attention(&qh, &kh, &vh, scale, &mut oh);
        for r in 0..seq {
            attn.data[r * Q_DIM + h_idx * HEAD_DIM..r * Q_DIM + (h_idx + 1) * HEAD_DIM]
                .copy_from_slice(&oh.data[r * HEAD_DIM..(r + 1) * HEAD_DIM]);
        }
    }

    let proj_out = proj(&attn, &w.wo);
    for i in 0..h.data.len() {
        h.data[i] += proj_out.data[i];
    }

    // --- MLP block ---
    let mut h2 = h.clone();
    for r in 0..seq {
        rms_norm_in_place(
            &mut h2.data[r * Q_DIM..(r + 1) * Q_DIM],
             &w.post_norm,
            eps,
        );
    }
    let gate = proj(&h2, &w.w_gate);
    let up = proj(&h2, &w.w_up);
    let mut gated = Mat::zeros(seq, gate.cols);
    let mut gate_mut = gate;
    silu_in_place(&mut gate_mut.data);
    for i in 0..gated.data.len() {
        gated.data[i] = up.data[i] * gate_mut.data[i];
    }
    let down = proj(&gated, &w.w_down);
    for i in 0..out.data.len() {
        out.data[i] = h2.data[i] + down.data[i];
    }
}

/// `x @ w^T` (weights stored out_dim × in_dim).
fn proj(x: &Mat, w: &Mat) -> Mat {
    let mut out = Mat::zeros(x.rows, w.rows);
    crate::matmul_at_bt(x, w, None, &mut out);
    out
}