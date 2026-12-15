//! Forward-compute core: the tensor ops a transformer layer needs, in
//! plain f32 row-major layouts. No allocation surprises: every op takes
//! slices and writes into caller-provided buffers where it matters.

pub mod attention;
pub mod dflash2;
pub mod qwen4;

/// Row-major matrix: `rows × cols`, data length rows*cols.
#[derive(Debug, Clone)]
pub struct Mat {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f32>,
}

impl Mat {
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self { rows, cols, data: vec![0.0; rows * cols] }
    }

    #[inline]
    pub fn get(&self, r: usize, c: usize) -> f32 {
        self.data[r * self.cols + c]
    }

    #[inline]
    pub fn set(&mut self, r: usize, c: usize, v: f32) {
        self.data[r * self.cols + c] = v;
    }
}

/// C = A (m×k) @ B (n×k)^T + bias — the shape every projection uses
/// (weights stored row-major as out_dim × in_dim).
pub fn matmul_at_bt(a: &Mat, b: &Mat, bias: Option<&[f32]>, out: &mut Mat) {
    debug_assert_eq!(a.cols, b.cols, "inner dims must match");
    debug_assert_eq!(out.rows, a.rows);
    debug_assert_eq!(out.cols, b.rows);
    for r in 0..a.rows {
        for c in 0..b.rows {
            let mut sum = bias.map_or(0.0, |bi| bi[c]);
            for k in 0..a.cols {
                sum += a.get(r, k) * b.get(c, k);
            }
            out.set(r, c, sum);
        }
    }
}

/// In-place RMSNorm over the last dim: x / sqrt(mean(x^2) + eps), scaled
/// by `weight`.
pub fn rms_norm_in_place(x: &mut [f32], weight: &[f32], eps: f32) {
    debug_assert_eq!(x.len(), weight.len());
    let mean_sq = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inv = 1.0 / (mean_sq + eps).sqrt();
    for (v, w) in x.iter_mut().zip(weight) {
        *v *= inv * w;
    }
}

/// Softmax in place over a slice.
pub fn softmax_in_place(x: &mut [f32]) {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    for v in x.iter_mut() {
        *v /= sum;
    }
}

/// RoPE rotation in place over a slice whose length is a multiple of the
/// pair count. `freqs[i]` is the angle for pair i.
pub fn rope_in_place(x: &mut [f32], freqs: &[f32]) {
    debug_assert_eq!(x.len() / 2, freqs.len());
    for i in 0..freqs.len() {
        let (a, b) = (x[2 * i], x[i * 2 + 1]);
        let (sin, cos) = freqs[i].sin_cos();
        x[2 * i] = a * cos - b * sin;
        x[2 * i + 1] = a * sin + b * cos;
    }
}

/// SiLU (swish) in place.
pub fn silu_in_place(x: &mut [f32]) {
    for v in x.iter_mut() {
        let s = 1.0 / (1.0 + (-*v).exp());
        *v *= s;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic tiny PRNG (xorshift32) for test data.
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
            data: (0..rows * cols).map(|_| rng.next_f32()).collect(),
        }
    }

    #[test]
    fn matmul_matches_naive_triple_loop() {
        // Cross-check the projection-shaped matmul against an independent
        // naive implementation on random data.
        let a = rand_mat(5, 7, 1);
        let b = rand_mat(4, 7, 2);
        let mut out = Mat::zeros(5, 4);
        matmul_at_bt(&a, &b, None, &mut out);

        for r in 0..5 {
            for c in 0..4 {
                let mut expect = 0.0;
                for k in 0..7 {
                    expect += a.data[r * 7 + k] * b.data[c * 7 + k];
                }
                assert!((out.get(r, c) - expect).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn matmul_with_bias() {
        let a = rand_mat(2, 3, 3);
        let b = rand_mat(2, 3, 4);
        let bias = [10.0, -10.0];
        let mut out = Mat::zeros(2, 2);
        matmul_at_bt(&a, &b, Some(&bias), &mut out);
        let mut nobias = Mat::zeros(2, 2);
        matmul_at_bt(&a, &b, None, &mut nobias);
        assert!((out.get(0, 0) - (nobias.get(0, 0) + 10.0)).abs() < 1e-6);
        assert!((out.get(1, 1) - (nobias.get(1, 1) - 10.0)).abs() < 1e-6);
    }

    #[test]
    fn rms_norm_gives_unit_rms() {
        let mut x = vec![3.0, -4.0, 1.0, 0.0];
        let weight = vec![1.0; 4];
        rms_norm_in_place(&mut x, &weight, 1e-6);
        let rms = (x.iter().map(|v| v * v).sum::<f32>() / 4.0).sqrt();
        assert!((rms - 1.0).abs() < 1e-3);
    }

    #[test]
    fn softmax_sums_to_one_and_is_shift_invariant() {
        let mut a = vec![1.0, 2.0, 3.0];
        let mut b = vec![101.0, 102.0, 103.0]; // a + 100
        softmax_in_place(&mut a);
        softmax_in_place(&mut b);
        let sum: f32 = a.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6);
        for i in 0..3 {
            assert!((a[i] - b[i]).abs() < 1e-5);
        }
    }

    #[test]
    fn rope_preserves_pair_norms() {
        let mut x = vec![3.0, 4.0, -1.0, 2.0];
        let freqs = vec![0.7, 1.3];
        let pair0_before = x[0] * x[0] + x[1] * x[1];
        let pair1_before = x[2] * x[2] + x[3] * x[3];
        rope_in_place(&mut x, &freqs);
        let pair0_after = x[0] * x[0] + x[1] * x[1];
        let pair1_after = x[2] * x[2] + x[3] * x[3];
        assert!((pair0_before - pair0_after).abs() < 1e-4);
        assert!((pair1_before - pair1_after).abs() < 1e-4);
    }

    #[test]
    fn silu_known_values() {
        let mut x = vec![0.0, 1.0];
        silu_in_place(&mut x);
        assert!(x[0].abs() < 1e-6);
        let expect = 1.0 / (1.0 + (-1.0f32).exp());
        assert!((x[1] - expect).abs() < 1e-6);
    }
}