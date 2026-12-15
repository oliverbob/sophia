//! Causal attention and a full synthetic transformer layer, with the
//! property tests that gate Wave 1c correctness.

use crate::{matmul_at_bt, rms_norm_in_place, softmax_in_place, silu_in_place, Mat};

/// Causal single-head attention.
///
/// `q`, `k`, `v` are `seq × head_dim` (row-major). For each position i:
/// scores over j ≤ i, softmax, weighted sum of v. Writes `out` (seq × dim).
pub fn causal_attention(q: &Mat, k: &Mat, v: &Mat, scale: f32, out: &mut Mat) {
    debug_assert_eq!(q.rows, k.rows);
    debug_assert_eq!(q.rows, v.rows);
    debug_assert_eq!(q.cols, k.cols);
    debug_assert_eq!(q.cols, v.cols);
    debug_assert_eq!(out.rows, q.rows);
    debug_assert_eq!(out.cols, q.cols);

    let dim = q.cols;
    let mut scores = vec![0.0f32; q.rows];
    for i in 0..q.rows {
        // Score every position against q[i]; future positions get -inf.
        for (j, slot) in scores.iter_mut().enumerate() {
            if j > i {
                *slot = f32::NEG_INFINITY;
            } else {
                let dot: f32 = (0..dim).map(|d| q.get(i, d) * k.get(j, d)).sum();
                *slot = dot * scale;
            }
        }
        softmax_in_place(&mut scores[..=i]);
        // Weighted sum of v rows, accumulated into out row i.
        let row = &mut out.data[i * dim..(i + 1) * dim];
        row.fill(0.0);
        for (j, slot) in scores[..=i].iter().enumerate() {
            let vrow = &v.data[j * dim..(j + 1) * dim];
            for (o, vval) in row.iter_mut().zip(vrow) {
                *o += slot * vval;
            }
        }
    }
}

/// A standard pre-norm transformer layer with synthetic weights:
/// attention block + SwiGLU MLP block, both residual-connected.
pub struct LayerWeights {
    pub attn_norm: Vec<f32>,
    pub wq: Mat, // out_dim × in_dim
    pub wk: Mat,
    pub wv: Mat,
    pub wo: Mat,
    pub mlp_norm: Vec<f32>,
    pub w_gate: Mat,
    pub wup: Mat,
    pub w_down: Mat,
}

/// Run one layer over a `seq × in_dim` input; returns `seq × in_dim`.
pub fn layer_forward(w: &LayerWeights, x: &Mat, eps: f32, out: &mut Mat) {
    debug_assert_eq!(out.rows, x.rows);
    debug_assert_eq!(out.cols, x.cols);
    let in_dim = x.cols;
    let seq = x.rows;

    // --- Attention block ---
    let mut h = x.clone();
    for r in 0..seq {
        rms_norm_in_place(&mut h.data[r * in_dim..(r + 1) * in_dim], &w.attn_norm, eps);
    }
    let q = matmul(&h, &w.wq);
    let k = matmul(&h, &w.wk);
    let v = matmul(&h, &w.wv);
    let head_dim = w.wq.rows; // wq is out_dim × in_dim
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut attn_out = Mat::zeros(seq, head_dim);
    causal_attention(&q, &k, &v, scale, &mut attn_out);
    let proj = matmul(&attn_out, &w.wo);
    for i in 0..proj.data.len() {
        h.data[i] += proj.data[i];
    }

    // --- MLP block ---
    let mut h2 = h.clone();
    let inner = w.w_gate.cols;
    for r in 0..seq {
        rms_norm_in_place(&mut h2.data[r * in_dim..(r + 1) * in_dim], &w.mlp_norm, eps);
    }
    let mut gate = matmul(&h2, &w.w_gate);
    let up = matmul(&h2, &w.wup);
    let mut gated = Mat::zeros(seq, inner);
    for i in 0..gated.data.len() {
        gated.data[i] = up.data[i];
    }
    silu_in_place(&mut gate.data);
    for i in 0..gated.data.len() {
        gated.data[i] *= gate.data[i];
    }
    let down = matmul(&gated, &w.w_down);
    for i in 0..out.data.len() {
        out.data[i] = h2.data[i] + down.data[i];
    }
}

/// Helper: `x @ w^T` (w stored out_dim × in_dim).
fn matmul(x: &Mat, w: &Mat) -> Mat {
    let mut out = Mat::zeros(x.rows, w.rows);
    matmul_at_bt(x, w, None, &mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u32);
    impl Rng {
        fn next_f32(&mut self) -> f32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 17;
            self.0 ^= self.0 << 5;
            (self.0 as f32 / u32::MAX as f32) * 2.0 - 1.0
        }
    }

    fn rand_mat(rows: usize, cols: usize, seed: u32) -> Mat {
        let mut rng = Rng(seed);
        Mat {
            rows,
            cols,
            data: (0..rows * cols).map(|_| rng.next_f32() * 0.2).collect(),
        }
    }

    fn synthetic_weights(in_dim: usize, inner: usize, seed: u32) -> LayerWeights {
        LayerWeights {
            attn_norm: vec![1.0; in_dim],
            wq: rand_mat(inner, in_dim, seed + 1),
            wk: rand_mat(inner, in_dim, seed + 2),
            wv: rand_mat(inner, in_dim, seed + 3),
            wo: rand_mat(in_dim, inner, seed + 4),
            mlp_norm: vec![1.0; in_dim],
            w_gate: rand_mat(inner, in_dim, seed + 5),
            wup: rand_mat(inner, in_dim, seed + 6),
            w_down: rand_mat(in_dim, inner, seed + 7),
        }
    }

    #[test]
    fn attention_matches_manual_per_position_loop() {
        // Independent oracle: straightforward per-position computation.
        let seq = 6;
        let dim = 4;
        let q = rand_mat(seq, dim, 11);
        let k = rand_mat(seq, dim, 12);
        let v = rand_mat(seq, dim, 13);
        let scale = 0.7;

        let mut out = Mat::zeros(seq, dim);
        causal_attention(&q, &k, &v, scale, &mut out);

        for i in 0..seq {
            let mut scores = Vec::new();
            for j in 0..=i {
                let dot: f32 = (0..dim).map(|d| q.get(i, d) * k.get(j, d)).sum();
                scores.push(dot * scale);
            }
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
            let sum: f32 = exps.iter().sum();
            for d in 0..dim {
                let mut expect = 0.0;
                for (j, e) in exps.iter().enumerate() {
                    expect += (e / sum) * v.get(j, d);
                }
                assert!((out.get(i, d) - expect).abs() < 1e-5, "pos {i} dim {d}");
            }
        }
    }

    #[test]
    fn attention_is_causal() {
        // Changing the last position's k/v must not change earlier outputs.
        let seq = 5;
        let dim = 4;
        let q = rand_mat(seq, dim, 21);
        let k = rand_mat(seq, dim, 22);
        let v = rand_mat(seq, dim, 23);

        let mut out1 = Mat::zeros(seq, dim);
        causal_attention(&q, &k, &v, 0.5, &mut out1);

        let mut k2 = k.clone();
        let mut v2 = v.clone();
        for d in 0..dim {
            k2.set(seq - 1, d, 99.0);
            v2.set(seq - 1, d, -99.0);
        }
        let mut out2 = Mat::zeros(seq, dim);
        causal_attention(&q, &k2, &v2, 0.5, &mut out2);

        for i in 0..seq - 1 {
            for d in 0..dim {
                assert!((out1.get(i, d) - out2.get(i, d)).abs() < 1e-6);
            }
        }
        // The last position must differ (it consumed the changed k/v).
        let mut differs = false;
        for d in 0..dim {
            if (out1.get(seq - 1, d) - out2.get(seq - 1, d)).abs() > 1e-3 {
                differs = true;
            }
        }
        assert!(differs);
    }

    #[test]
    fn attention_with_ones_v_gives_ones() {
        // Convex combination of all-ones v is ones.
        let seq = 4;
        let dim = 3;
        let q = rand_mat(seq, dim, 31);
        let k = rand_mat(seq, dim, 32);
        let v = Mat { rows: seq, cols: dim, data: vec![1.0; seq * dim] };
        let mut out = Mat::zeros(seq, dim);
        causal_attention(&q, &k, &v, 1.0, &mut out);
        for x in out.data.iter() {
            assert!((x - 1.0).abs() < 1e-5);
        }
    }

    #[test]
    fn layer_forward_is_deterministic_finite_and_causal() {
        let (seq, in_dim, inner) = (5, 8, 8);
        let w = synthetic_weights(in_dim, inner, 41);
        let x = rand_mat(seq, in_dim, 42);

        let mut out1 = Mat::zeros(seq, in_dim);
        let mut out2 = Mat::zeros(seq, in_dim);
        layer_forward(&w, &x, 1e-6, &mut out1);
        layer_forward(&w, &x, 1e-6, &mut out2);
        assert_eq!(out1.data, out2.data, "layer must be deterministic");
        assert!(out1.data.iter().all(|v| v.is_finite()), "all finite");

        // Causality: perturbing the last input row must not change earlier
        // output rows.
        let mut x2 = x.clone();
        for c in 0..in_dim {
            x2.set(seq - 1, c, x2.get(seq - 1, c) + 5.0);
        }
        let mut out3 = Mat::zeros(seq, in_dim);
        layer_forward(&w, &x2, 1e-6, &mut out3);
        for i in 0..seq - 1 {
            for c in 0..in_dim {
                assert!(
                    (out1.get(i, c) - out3.get(i, c)).abs() < 1e-4,
                    "row {i} col {c} leaked future information"
                );
            }
        }
    }
}