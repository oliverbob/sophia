//! Gated Residual (hyper-connection) mixing — the block wrapping every
//! Qwen4 sublayer.
//!
//! The residual is `hc_count` parallel streams of `hidden_size`. Before a
//! sublayer, the streams are grouped-RMS-normed, mixed into a single
//! sublayer input through a low-rank sigmoid gate, and a per-stream inject
//! scale is computed to write the sublayer output back.
//!
//! Math (public Qwen4 spec):
//! ```text
//! normed = grouped_rmsnorm(x) * (1 + w)             per-stream groups
//! low    = silu(W_down @ normed / hc_count)         [lowrank]
//! mix    = sigmoid(W_up @ low)                      [hc_count, hidden]
//! input  = mean_over_streams(mix * normed)          [hidden]
//! inject = 2 * sigmoid(W_inj @ normed / hc_count)   [hc_count]
//! ```

/// Weights for one Gated Residual block.
pub struct GatedResidualWeights {
    /// Grouped RMSNorm weight, `[hc_width]` (applied as `1 + w`).
    pub norm: Vec<f32>,
    /// Down projection `[lowrank, hc_width]`.
    pub down: Vec<f32>,
    /// Up projection `[hc_width, lowrank]`.
    pub up: Vec<f32>,
    /// Per-stream inject projection `[hc_count, hc_width]`.
    pub inject: Vec<f32>,
}

#[inline]
fn sigmoid(v: f32) -> f32 {
    1.0 / (1.0 + (-v).exp())
}

#[inline]
fn silu(v: f32) -> f32 {
    v * sigmoid(v)
}

/// Mix `x` (`[hc_width]`) into a sublayer input only (no inject scales).
/// Used by the final hyper-connection mixer, which has no inject weights.
pub fn mix_only(
    w: &GatedResidualWeights,
    x: &[f32],
    hidden_size: usize,
    eps: f32,
    mixed_out: &mut [f32],
) {
    mix_mixed(w, x, hidden_size, eps, mixed_out);
}

/// Mix `x` (`[hc_width]`) into a sublayer input plus per-stream inject
/// scales. `mixed_out` must hold `hidden_size` values; the inject count is
/// derived as `hc_width / hidden_size`.
pub fn mix(
    w: &GatedResidualWeights,
    x: &[f32],
    hidden_size: usize,
    eps: f32,
    mixed_out: &mut [f32],
    inject_out: &mut [f32],
) {
    mix_mixed(w, x, hidden_size, eps, mixed_out);
    // Per-stream inject scales.
    let hc_width = x.len();
    let hc_count = hc_width / hidden_size;
    let mut normed = vec![0.0f32; hc_width];
    grouped_norm(w, x, hidden_size, eps, &mut normed);
    for g in 0..hc_count {
        let row = &w.inject[g * hc_width..(g + 1) * hc_width];
        let dot: f32 = row.iter().zip(&normed).map(|(&a, &n)| a * n).sum();
        inject_out[g] = 2.0 * sigmoid(dot / hc_count as f32);
    }
}

fn grouped_norm(w: &GatedResidualWeights, x: &[f32], hidden_size: usize, eps: f32, normed: &mut [f32]) {
    let hc_count = x.len() / hidden_size;
    for g in 0..hc_count {
        let grp = &x[g * hidden_size..(g + 1) * hidden_size];
        let mean_sq = grp.iter().map(|&v| v * v).sum::<f32>() / hidden_size as f32;
        let inv = 1.0 / (mean_sq + eps).sqrt();
        for i in 0..hidden_size {
            normed[g * hidden_size + i] = x[g * hidden_size + i] * inv * (1.0 + w.norm[g * hidden_size + i]);
        }
    }
}

fn mix_mixed(
    w: &GatedResidualWeights,
    x: &[f32],
    hidden_size: usize,
    eps: f32,
    mixed_out: &mut [f32],
) {
    let hc_width = x.len();
    debug_assert_eq!(hc_width % hidden_size, 0);
    let hc_count = hc_width / hidden_size;
    debug_assert_eq!(mixed_out.len(), hidden_size);

    // 1. Grouped RMS norm with (1 + w) scaling.
    let mut normed = vec![0.0f32; hc_width];
    grouped_norm(w, x, hidden_size, eps, &mut normed);

    // 2. Low-rank gate: silu(down @ normed / hc_count).
    let lowrank = w.down.len() / hc_width;
    let mut low = vec![0.0f32; lowrank];
    for r in 0..lowrank {
        let row = &w.down[r * hc_width..(r + 1) * hc_width];
        let dot: f32 = row.iter().zip(&normed).map(|(&a, &n)| a * n).sum();
        low[r] = silu(dot / hc_count as f32);
    }

    // 3. Up-projection + sigmoid -> per-(stream, dim) mix weights.
    let mut mixv = vec![0.0f32; hc_width];
    for o in 0..hc_width {
        let row = &w.up[o * lowrank..(o + 1) * lowrank];
        let dot: f32 = row.iter().zip(&low).map(|(&a, &l)| a * l).sum();
        mixv[o] = sigmoid(dot);
    }

    // 4. Mean over streams of (mix * normed) -> sublayer input.
    for h in 0..hidden_size {
        let mut acc = 0.0f32;
        for g in 0..hc_count {
            acc += mixv[g * hidden_size + h] * normed[g * hidden_size + h];
        }
        mixed_out[h] = acc / hc_count as f32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny() -> GatedResidualWeights {
        // hc_count=2, hidden=4, lowrank=3 — hand-checkable sizes.
        GatedResidualWeights {
            norm: vec![0.1; 8],
            down: vec![0.2; 3 * 8],
            up: vec![0.3; 8 * 3],
            inject: vec![0.4; 2 * 8],
        }
    }

    #[test]
    fn zero_input_gives_zero_input_and_inject_one() {
        let w = tiny();
        let x = vec![0.0f32; 8];
        let mut mixed = vec![f32::NAN; 4];
        let mut inject = vec![f32::NAN; 2];
        mix(&w, &x, 4, 1e-6, &mut mixed, &mut inject);
        // normed = 0 -> low = silu(0) = 0 -> mix = sigmoid(0) = 0.5 ->
        // mixed = 0.5 * 0 = 0; inject = 2 * sigmoid(0) = 1.
        assert!(mixed.iter().all(|&v| v == 0.0));
        assert!(inject.iter().all(|&v| (v - 1.0).abs() < 1e-6));
    }

    #[test]
    fn per_stream_norm_grouping() {
        // hc_count=2, hidden=2. With down/up/inject all zero: mix = 0.5
        // everywhere and inject = 1, so mixed = 0.5 * mean(normed streams)
        // — isolating the grouped-RMS-norm path.
        let w = GatedResidualWeights {
            norm: vec![0.0; 4],
            down: vec![0.0; 2 * 4],
            up: vec![0.0; 4 * 2],
            inject: vec![0.0; 2 * 4],
        };
        // stream0 = [3, 0]: mean_sq = 4.5 -> normed = 3/sqrt(4.5) ≈ 1.41421
        // stream1 = [0, 0]: normed = 0 (eps keeps it finite)
        let x = vec![3.0, 0.0, 0.0, 0.0];
        let mut mixed = [0.0; 2];
        let mut inject = [0.0; 2];
        mix(&w, &x, 2, 1e-6, &mut mixed, &mut inject);
        let expected = 0.5 * (3.0 / (4.5f32 + 1e-6).sqrt()) / 2.0;
        assert!((mixed[0] - expected).abs() < 1e-5, "{} vs {expected}", mixed[0]);
        assert!(mixed[1].abs() < 1e-5);
        assert!(inject.iter().all(|&v| (v - 1.0).abs() < 1e-6));
    }
}
