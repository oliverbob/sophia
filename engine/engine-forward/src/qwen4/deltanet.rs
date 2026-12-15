//! Gated DeltaNet (linear attention) with causal short convolution.
//!
//! Per-token recurrence in fp32, per value head `h` (key head
//! `h / ratio`, `ratio = num_v_heads / num_k_heads`):
//!
//! ```text
//! S'     = S * exp(g_h)                 decay
//! kv_mem = k_hᵀ S                       [v_head_dim]
//! delta  = (v_h - kv_mem) * beta_h
//! S''    = S' + k_h ⊗ delta
//! out_h  = q_hᵀ S''                    [v_head_dim]
//! ```
//!
//! with `beta = sigmoid(b)`, `g = -exp(A_log) * softplus(a + dt_bias)`,
//! q/k L2-normalized (eps inside the sqrt), q scaled by `1/sqrt(k_dim)`.
//! The convolution is a causal depthwise kernel over `[q | k | v]` (the
//! z gate is excluded), SiLU after convolution; the state holds the last
//! `kernel - 1` raw inputs per channel.

use crate::qwen4::config::Qwen4Config;

/// Weights for one Gated DeltaNet layer.
pub struct DeltaNetWeights {
    /// `[key_dim * 2 + value_dim, hidden]` — rows: q, k, v.
    pub in_proj_qkv: Vec<f32>,
    /// `[value_dim, hidden]` — z gate.
    pub in_proj_z: Vec<f32>,
    /// `[2 * num_v_heads, hidden]` — rows: beta (b), then alpha (a).
    pub in_proj_ba: Vec<f32>,
    /// `[conv_dim, kernel]`, `conv_dim = key_dim * 2 + value_dim`.
    pub conv: Vec<f32>,
    /// `[num_v_heads]` — A_log (decay parameterization).
    pub a_log: Vec<f32>,
    /// `[num_v_heads]` — time-step bias.
    pub dt_bias: Vec<f32>,
    /// `[head_v_dim]` — gated RMSNorm weight.
    pub norm: Vec<f32>,
    /// `[hidden, value_dim]` — output projection.
    pub out_proj: Vec<f32>,
}

/// Recurrent state for one Gated DeltaNet layer.
pub struct DeltaNetState {
    /// `[conv_dim × (kernel - 1)]` — per-channel input history, oldest
    /// first.
    pub conv_hist: Vec<f32>,
    /// `[num_v_heads × key_dim × head_v_dim]`, row-major `[k, v]` per head.
    pub recurrent: Vec<f32>,
}

impl DeltaNetState {
    pub fn new(cfg: &Qwen4Config) -> Self {
        Self {
            conv_hist: vec![0.0; (cfg.linear_key_dim() * 2 + cfg.linear_value_dim())
                * (cfg.linear_conv_kernel - 1)],
            recurrent: vec![0.0; cfg.linear_num_value_heads
                * cfg.linear_key_head_dim
                * cfg.linear_value_head_dim],
        }
    }
}

#[inline]
fn sigmoid(v: f32) -> f32 {
    1.0 / (1.0 + (-v).exp())
}

#[inline]
fn silu(v: f32) -> f32 {
    v * sigmoid(v)
}

/// softplus with an overflow guard (torch uses the same threshold).
#[inline]
fn softplus(v: f32) -> f32 {
    if v > 20.0 {
        v
    } else {
        v.exp().ln_1p()
    }
}

/// Row-major matrix-vector product: `out[r] = dot(w[r, :], x)`.
fn matvec(w: &[f32], x: &[f32], out: &mut [f32]) {
    let cols = x.len();
    let rows = w.len() / cols;
    debug_assert_eq!(w.len(), cols * rows);
    debug_assert_eq!(out.len(), rows);
    for r in 0..rows {
        out[r] = w[cols * r..cols * (r + 1)]
            .iter()
            .zip(x)
            .map(|(&a, &b)| a * b)
            .sum();
    }
}

/// Advance one token: reads `x` (`[hidden]`), updates the state, writes
/// the layer output to `out` (`[hidden]`). `x` and `out` may alias.
pub fn step(
    w: &DeltaNetWeights,
    state: &mut DeltaNetState,
    x: &[f32],
    cfg: &Qwen4Config,
    out: &mut [f32],
) {
    let key_dim = cfg.linear_key_dim();
    let value_dim = cfg.linear_value_dim();
    let k_head_dim = cfg.linear_key_head_dim;
    let v_head_dim = cfg.linear_value_head_dim;
    let num_k_heads = cfg.linear_num_key_heads;
    let num_v_heads = cfg.linear_num_value_heads;
    let kernel = cfg.linear_conv_kernel;
    let ratio = num_v_heads / num_k_heads;
    let conv_dim = cfg.linear_key_dim() * 2 + value_dim;

    debug_assert_eq!(x.len(), cfg.hidden_size);
    debug_assert_eq!(out.len(), cfg.hidden_size);

    // 1. Input projections.
    let mut qkv = vec![0.0f32; conv_dim];
    matvec(&w.in_proj_qkv, x, &mut qkv);
    let mut z = vec![0.0f32; value_dim];
    matvec(&w.in_proj_z, x, &mut z);
    let mut ba = vec![0.0f32; 2 * num_v_heads];
    matvec(&w.in_proj_ba, x, &mut ba);

    // 2. Causal depthwise conv + SiLU; shift the history state.
    let hist_len = kernel - 1;
    let mut conv_out = vec![0.0f32; conv_dim];
    for c in 0..conv_dim {
        let hist = &state.conv_hist[c * (kernel - 1)..(c + 1) * (kernel - 1)];
        let wrow = &w.conv[c * kernel..(c + 1) * kernel];
        let mut acc = qkv[c] * wrow[hist_len];
        for t in 0..hist_len {
            acc += hist[t] * wrow[t];
        }
        conv_out[c] = silu(acc);
        for t in 0..hist_len - 1 {
            state.conv_hist[c * hist_len + t] = state.conv_hist[c * hist_len + t + 1];
        }
        state.conv_hist[c * hist_len + hist_len - 1] = qkv[c];
    }

    // 3. Per-head decay / beta.
    let mut beta = vec![0.0f32; num_v_heads];
    let mut decay = vec![0.0f32; num_v_heads];
    for h in 0..num_v_heads {
        beta[h] = sigmoid(ba[h]);
        let a = ba[num_v_heads + h] + w.dt_bias[h];
        decay[h] = (-w.a_log[h].exp()) * softplus(a);
    }

    // 4. Recurrence.
    let mut q = vec![0.0f32; cfg.linear_key_head_dim];
    let mut k = vec![0.0f32; cfg.linear_key_head_dim];
    let mut kv_mem = vec![0.0f32; cfg.linear_value_head_dim];
    let mut delta = vec![0.0f32; cfg.linear_value_head_dim];
    let mut core = vec![0.0f32; value_dim];
    let qk_scale = 1.0 / (cfg.linear_key_head_dim as f32).sqrt();

    for h in 0..num_v_heads {
        let kh = h / ratio;
        let qsrc = &conv_out[kh * k_head_dim..(kh + 1) * k_head_dim];
        let qsq: f32 = qsrc.iter().map(|&v| v * v).sum();
        let qinv = qk_scale / (qsq + 1e-6).sqrt();
        for (d, &v) in q.iter_mut().zip(qsrc) {
            *d = v * qinv;
        }
        let ksrc = &conv_out[key_dim + kh * k_head_dim..key_dim + (kh + 1) * k_head_dim];
        let ksq: f32 = ksrc.iter().map(|&v| v * v).sum();
        let kinv = 1.0 / (ksq + 1e-6).sqrt();
        for (d, &v) in k.iter_mut().zip(ksrc) {
            *d = v * kinv;
        }
        let vsrc = &conv_out[2 * key_dim + h * v_head_dim..2 * key_dim + (h + 1) * v_head_dim];

        let s_base = h * k_head_dim * v_head_dim;
        let s = &mut state.recurrent[s_base..s_base + k_head_dim * v_head_dim];
        let d = decay[h].exp();
        for v in s.iter_mut() {
            *v *= d;
        }
        for vv in 0..v_head_dim {
            let mut acc = 0.0f32;
            for kk in 0..k_head_dim {
                acc += s[kk * v_head_dim + vv] * k[kk];
            }
            kv_mem[vv] = acc;
        }
        for vv in 0..v_head_dim {
            delta[vv] = (vsrc[vv] - kv_mem[vv]) * beta[h];
        }
        for kk in 0..k_head_dim {
            let kv = k[kk];
            for vv in 0..v_head_dim {
                s[kk * v_head_dim + vv] += kv * delta[vv];
            }
        }
        for vv in 0..v_head_dim {
            let mut acc = 0.0f32;
            for kk in 0..k_head_dim {
                acc += s[kk * v_head_dim + vv] * q[kk];
            }
            core[h * v_head_dim + vv] = acc;
        }
    }

    // 5. Gated RMS norm per head (sigmoid gate from z).
    for h in 0..num_v_heads {
        let base = h * v_head_dim;
        let ms: f32 = core[base..base + v_head_dim]
            .iter()
            .map(|&v| v * v)
            .sum::<f32>()
            / v_head_dim as f32;
        let inv = 1.0 / (ms + cfg.rms_norm_eps).sqrt();
        for ((slot, nw), &zv) in core[base..base + v_head_dim]
            .iter_mut()
            .zip(w.norm.iter())
            .zip(z[base..base + v_head_dim].iter())
        {
            *slot = *slot * inv * *nw * sigmoid(zv);
        }
    }

    // 6. Output projection.
    matvec(&w.out_proj, &core, out);
}
