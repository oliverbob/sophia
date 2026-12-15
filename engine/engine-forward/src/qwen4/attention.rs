//! Qwen Sparse Attention (QSA) — the full-attention layer mixer.
//!
//! Per token: per-head q|gate split from `attn_q`, per-head RMSNorm
//! (`1 + w`) on q/k, partial half-split rotary over the first `rope_dim`
//! dims, an indexer that scores compressed key blocks (mean of
//! `compress_ratio` indexer keys, normed, rope'd at the group's first
//! position), stable top-group selection plus the unfinished tail, GQA
//! softmax over selected positions only, sigmoid gate, output projection.
//!
//! Prefill-style full-sequence forward; the cached decode path lands with
//! the serving wave.

use crate::qwen4::config::Qwen4Config;

/// Weights for one QSA layer.
pub struct QsaWeights {
    /// `[heads * head_dim * 2, hidden]` — per head: q then gate.
    pub q: Vec<f32>,
    /// `[kv_heads * head_dim, hidden]`.
    pub k: Vec<f32>,
    /// `[kv_heads * head_dim, hidden]`.
    pub v: Vec<f32>,
    /// `[hidden, heads * head_dim]` — output projection.
    pub o: Vec<f32>,
    /// `[head_dim]` query norm weight.
    pub q_norm: Vec<f32>,
    /// `[head_dim]` key norm weight.
    pub k_norm: Vec<f32>,
    /// `[indexer_heads * indexer_head_dim, hidden]`.
    pub indexer_q: Vec<f32>,
    /// `[indexer_head_dim, hidden]` — one shared indexer key head.
    pub indexer_k: Vec<f32>,
    /// `[indexer_head_dim]` indexer query norm weight.
    pub indexer_q_norm: Vec<f32>,
    /// `[indexer_head_dim]` indexer key norm weight.
    pub indexer_k_norm: Vec<f32>,
}

/// Rope inverse frequencies: `theta^(-2i / rope_dim)`, i in 0..rope_dim/2.
pub fn inv_freqs(cfg: &Qwen4Config) -> Vec<f32> {
    let half = cfg.rope_dim / 2;
    (0..half)
        .map(|i| cfg.rope_theta.powf(-(2.0 * i as f64) / cfg.rope_dim as f64) as f32)
        .collect()
}

/// RMSNorm with the Qwen4 `(1 + w)` convention.
fn rmsnorm_1pw(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    debug_assert_eq!(x.len(), w.len());
    debug_assert_eq!(out.len(), x.len());
    let mean_sq = x.iter().map(|&v| v * v).sum::<f32>() / x.len() as f32;
    let inv = 1.0 / (mean_sq + eps).sqrt();
    for ((o, &xi), &wi) in out.iter_mut().zip(x).zip(w) {
        *o = xi * inv * (1.0 + wi);
    }
}

/// Half-split rotary over the first `rope_dim` entries of each row of
/// length `row_len`; entries >= rope_dim pass through unchanged.
fn rope_rows(rows: &mut [f32], row_len: usize, rope_dim: usize, cos: &[f32], sin: &[f32]) {
    let half = rope_dim / 2;
    debug_assert_eq!(cos.len(), half);
    debug_assert_eq!(sin.len(), half);
    for row in rows.chunks_mut(row_len) {
        for i in 0..half {
            let (a, b) = (row[i], row[i + half]);
            row[i] = a * cos[i] - b * sin[i];
            row[i + half] = a * sin[i] + b * cos[i];
        }
    }
}

/// Project one row: `out[r] = dot(w[r, :], x)` with w `[rows, cols]`.
fn proj_row(w: &[f32], cols: usize, x: &[f32], out: &mut [f32]) {
    let rows = w.len() / cols;
    debug_assert_eq!(out.len(), rows);
    for r in 0..rows {
        out[r] = w[cols * r..cols * (r + 1)]
            .iter()
            .zip(x)
            .map(|(&a, &b)| a * b)
            .sum();
    }
}

/// Stable top-k selection: descending score, ties to lower index.
/// Returns selected indices in ascending order (order is irrelevant to
/// the softmax result).
fn select_groups(scores: &[f32], budget: usize) -> Vec<usize> {
    let k = budget.min(scores.len());
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| {
        scores[b]
            .partial_cmp(&scores[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
    let mut selected: Vec<usize> = order[..k].to_vec();
    selected.sort_unstable();
    selected
}

/// QSA prefill forward: `xs` (`[T × hidden]`) → `out` (`[T × hidden]`).
/// Populates `state` with the KV cache and indexer compression state so
/// decoding can continue from the prompt boundary.
pub fn prefill(
    w: &QsaWeights,
    cfg: &Qwen4Config,
    xs: &[f32],
    state: &mut QsaState,
    out: &mut [f32],
) {
    let hidden = cfg.hidden_size;
    let t = xs.len() / hidden;
    debug_assert_eq!(xs.len(), t * hidden);
    debug_assert_eq!(out.len(), t * hidden);

    let heads = cfg.num_attention_heads;
    let kv_heads = cfg.num_key_value_heads;
    let head_dim = cfg.head_dim;
    let kv_dim = cfg.num_key_value_heads * head_dim;
    let q_dim = cfg.num_attention_heads * head_dim;
    let q_gate_dim = q_dim * 2;
    let idx_heads = cfg.indexer_heads;
    let idx_dim = cfg.indexer_head_dim;
    let idx_q_dim = idx_heads * idx_dim;
    let group_size = cfg.indexer_compress_ratio;
    let group_budget = cfg.indexer_budget / cfg.indexer_compress_ratio;
    let inv_freq = inv_freqs(cfg);
    let half = cfg.rope_dim / 2;

    // All-token buffers.
    let mut q_all = vec![0.0f32; t * q_dim];
    let mut gate_all = vec![0.0f32; t * q_dim];
    let mut k_all = vec![0.0f32; t * kv_dim];
    let mut v_all = vec![0.0f32; t * kv_dim];
    let mut qi_all = vec![0.0f32; t * idx_q_dim];
    let mut ki_all = vec![0.0f32; t * idx_dim];

    // Per-token scratch.
    let mut qg = vec![0.0f32; q_gate_dim];
    let mut k_buf = vec![0.0f32; kv_dim];
    let mut v_buf = vec![0.0f32; kv_dim];
    let mut qi = vec![0.0f32; idx_q_dim];
    let mut ki = vec![0.0f32; idx_dim];
    let mut cos = vec![0.0f32; half];
    let mut sin = vec![0.0f32; half];

    for token in 0..t {
        let x = &xs[token * hidden..(token + 1) * hidden];
        proj_row(&w.q, hidden, x, &mut qg);
        proj_row(&w.k, hidden, x, &mut k_buf);
        proj_row(&w.v, hidden, x, &mut v_buf);
        proj_row(&w.indexer_q, hidden, x, &mut qi);
        proj_row(&w.indexer_k, hidden, x, &mut ki);

        // Split q|gate per head; norm the q halves; store.
        for h in 0..heads {
            let head = &qg[h * head_dim * 2..(h + 1) * head_dim * 2];
            let q_dst =
                &mut q_all[token * q_dim + h * head_dim..token * q_dim + (h + 1) * head_dim];
            rmsnorm_1pw(&head[..head_dim], &w.q_norm, cfg.rms_norm_eps, q_dst);
            gate_all[token * q_dim + h * head_dim..token * q_dim + (h + 1) * head_dim]
                .copy_from_slice(&head[head_dim..]);
        }
        // Norm + store k; store v.
        for hk in 0..kv_heads {
            let src = &k_buf[hk * head_dim..(hk + 1) * head_dim];
            let dst = &mut k_all[token * kv_dim + hk * head_dim..token * kv_dim + (hk + 1) * head_dim];
            rmsnorm_1pw(src, &w.k_norm, cfg.rms_norm_eps, dst);
        }
        v_all[token * kv_dim..(token + 1) * kv_dim].copy_from_slice(&v_buf);
        // Norm + store indexer queries; raw indexer keys.
        for h in 0..idx_heads {
            let src = &qi[h * idx_dim..(h + 1) * idx_dim];
            let dst = &mut qi_all[token * idx_q_dim + h * idx_dim..token * idx_q_dim + (h + 1) * idx_dim];
            rmsnorm_1pw(src, &w.indexer_q_norm, cfg.rms_norm_eps, dst);
        }
        ki_all[token * idx_dim..(token + 1) * idx_dim].copy_from_slice(&ki);

        // Rope at this position (one row per head).
        for i in 0..half {
            let angle = token as f32 * inv_freq[i];
            cos[i] = angle.cos();
            sin[i] = angle.sin();
        }
        rope_rows(
            &mut q_all[token * q_dim..(token + 1) * q_dim],
            head_dim,
            cfg.rope_dim,
            &cos,
            &sin,
        );
        rope_rows(
            &mut k_all[token * kv_dim..(token + 1) * kv_dim],
            head_dim,
            cfg.rope_dim,
            &cos,
            &sin,
        );
        rope_rows(
            &mut qi_all[token * idx_q_dim..(token + 1) * idx_q_dim],
            idx_dim,
            cfg.rope_dim,
            &cos,
            &sin,
        );
    }

    // Compressed indexer keys for complete groups: mean -> norm -> rope at
    // the group's first position.
    let n_groups = t / group_size;
    let mut k_comp = vec![0.0f32; n_groups * idx_dim];
    let mut mean_buf = vec![0.0f32; idx_dim];
    let mut norm_buf = vec![0.0f32; idx_dim];
    for g in 0..n_groups {
        mean_buf.fill(0.0);
        for s in 0..group_size {
            let src = &ki_all[(g * group_size + s) * idx_dim..(g * group_size + s + 1) * idx_dim];
            for (m, &v) in mean_buf.iter_mut().zip(src) {
                *m += v;
            }
        }
        for m in mean_buf.iter_mut() {
            *m /= group_size as f32;
        }
        rmsnorm_1pw(&mean_buf, &w.indexer_k_norm, cfg.rms_norm_eps, &mut norm_buf);
        let base_pos = g * group_size;
        for i in 0..half {
            let angle = base_pos as f32 * inv_freq[i];
            cos[i] = angle.cos();
            sin[i] = angle.sin();
        }
        rope_rows(&mut norm_buf, idx_dim, cfg.rope_dim, &cos, &sin);
        k_comp[g * idx_dim..(g + 1) * idx_dim].copy_from_slice(&norm_buf);
    }

    // Per-query selection + attention.
    let mut scores = vec![0.0f32; n_groups];
    let scale = 1.0 / (head_dim as f32).sqrt();
    let idx_scale = 1.0 / (idx_dim as f32).sqrt();
    let group_ratio = heads / kv_heads;

    for token in 0..t {
        let cg = (token + 1) / group_size;
        for g in 0..cg {
            let mut s = 0.0f32;
            for h in 0..idx_heads {
                let mut dot = 0.0f32;
                for d in 0..idx_dim {
                    let qv = qi_all[token * idx_q_dim + h * idx_dim + d];
                    dot += qv * k_comp[g * idx_dim + d];
                }
                s += dot.max(0.0);
            }
            scores[g] = s * idx_scale;
        }
        let groups = select_groups(&scores[..cg], group_budget);
        // Expand selected groups to their member token positions, then
        // append the unfinished tail (positions, not groups).
        let mut selected: Vec<usize> = Vec::with_capacity(groups.len() * group_size + group_size);
        for &g in &groups {
            for s in 0..group_size {
                selected.push(g * group_size + s);
            }
        }
        let tail_start = cg * group_size;
        if tail_start <= token {
            let tail_end = token.min(tail_start + group_size - 2);
            for p in tail_start..=tail_end {
                selected.push(p);
            }
        }

        // Attention over selected positions.
        let mut acc = vec![0.0f32; q_dim];
        for h in 0..heads {
            let kv_head = h / group_ratio;
            let mut row: Vec<f32> = Vec::with_capacity(selected.len());
            let mut max_score = f32::NEG_INFINITY;
            for &p in &selected {
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    let qv = q_all[token * q_dim + h * head_dim + d];
                    let kv = k_all[p * kv_dim + kv_head * head_dim + d];
                    dot += qv * kv;
                }
                let s = dot * scale;
                row.push(s);
                if s > max_score {
                    max_score = s;
                }
            }
            let mut sum = 0.0f32;
            for s in row.iter_mut() {
                *s = (*s - max_score).exp();
                sum += *s;
            }
            for (i, &p) in selected.iter().enumerate() {
                let prob = row[i] / sum;
                for d in 0..head_dim {
                    let vv = v_all[p * kv_dim + kv_head * head_dim + d];
                    acc[h * head_dim + d] += prob * vv;
                }
            }
        }

        // Gate + output projection.
        let mut gated = vec![0.0f32; q_dim];
        for i in 0..q_dim {
            let gate = gate_all[token * q_dim + i];
            gated[i] = acc[i] / (1.0 + (-gate).exp());
        }
        proj_row(
            &w.o,
            q_dim,
            &gated,
            &mut out[token * hidden..(token + 1) * hidden],
        );
    }

    // Hand off to decode: move the computed caches into the state.
    state.k = k_all;
    state.v = v_all;
    state.len = t;
    state.compressed = k_comp;
    state.tail = ki_all[n_groups * group_size..].to_vec();
}

/// Per-layer decode state: KV cache plus the incremental indexer
/// compression state (compressed group keys + the current unfinished
/// group's raw keys).
pub struct QsaState {
    /// KV cache, `[cap × kv_dim]` each; `len` entries valid.
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    /// Number of valid cache entries (= next position).
    pub len: usize,
    /// Compressed indexer keys, `[n_groups × idx_dim]`, rope'd at each
    /// group's first position.
    pub compressed: Vec<f32>,
    /// Raw indexer keys of the current unfinished group (≤ group_size − 1
    /// entries, oldest first).
    pub tail: Vec<f32>,
}

impl QsaState {
    pub fn new() -> Self {
        Self {
            k: Vec::new(),
            v: Vec::new(),
            len: 0,
            compressed: Vec::new(),
            tail: Vec::new(),
        }
    }
}

impl Default for QsaState {
    fn default() -> Self {
        Self::new()
    }
}

/// One decode step: reads `x` (`[hidden]`) at position `state.len`,
/// updates the caches, writes the layer output to `out` (`[hidden]`).
pub fn decode_step(
    w: &QsaWeights,
    cfg: &Qwen4Config,
    state: &mut QsaState,
    x: &[f32],
    out: &mut [f32],
) {
    let hidden = cfg.hidden_size;
    let pos = state.len;
    let heads = cfg.num_attention_heads;
    let head_dim = cfg.head_dim;
    let kv_dim = cfg.num_key_value_heads * head_dim;
    let q_dim = heads * head_dim;
    let idx_q_dim = cfg.indexer_heads * cfg.indexer_head_dim;
    let group_size = cfg.indexer_compress_ratio;
    let group_budget = cfg.indexer_budget / cfg.indexer_compress_ratio;
    let inv_freq = inv_freqs(cfg);
    let half = cfg.rope_dim / 2;
    let idx_scale = 1.0 / (cfg.indexer_head_dim as f32).sqrt();
    let scale = 1.0 / (head_dim as f32).sqrt();

    debug_assert_eq!(x.len(), hidden);
    debug_assert_eq!(out.len(), hidden);

    // Projections.
    let mut qg = vec![0.0f32; q_dim * 2];
    proj_row(&w.q, hidden, x, &mut qg);
    let mut k_buf = vec![0.0f32; kv_dim];
    proj_row(&w.k, hidden, x, &mut k_buf);
    let mut v_buf = vec![0.0f32; kv_dim];
    proj_row(&w.v, hidden, x, &mut v_buf);
    let mut qi = vec![0.0f32; idx_q_dim];
    proj_row(&w.indexer_q, hidden, x, &mut qi);
    let mut ki = vec![0.0f32; cfg.indexer_head_dim];
    proj_row(&w.indexer_k, hidden, x, &mut ki);

    // cos/sin at the current position.
    let mut cos = vec![0.0f32; half];
    let mut sin = vec![0.0f32; half];
    for i in 0..half {
        let angle = pos as f32 * inv_freq[i];
        cos[i] = angle.cos();
        sin[i] = angle.sin();
    }

    // Query: per-head norm + rope.
    let mut q_normed = vec![0.0f32; q_dim];
    for h in 0..heads {
        let head = &qg[h * head_dim * 2..(h + 1) * head_dim * 2];
        rmsnorm_1pw(
            &head[..head_dim],
            &w.q_norm,
            cfg.rms_norm_eps,
            &mut q_normed[h * head_dim..(h + 1) * head_dim],
        );
    }
    rope_rows(&mut q_normed, head_dim, cfg.rope_dim, &cos, &sin);

    // Key: per-head norm + rope; append K/V to the cache.
    let mut k_normed = vec![0.0f32; kv_dim];
    for hk in 0..cfg.num_key_value_heads {
        rmsnorm_1pw(
            &k_buf[hk * head_dim..(hk + 1) * head_dim],
            &w.k_norm,
            cfg.rms_norm_eps,
            &mut k_normed[hk * head_dim..(hk + 1) * head_dim],
        );
    }
    rope_rows(&mut k_normed, head_dim, cfg.rope_dim, &cos, &sin);

    let need = (pos + 1) * kv_dim;
    if state.k.len() < need {
        let mut cap = state.k.len().max(kv_dim);
        while cap < need {
            cap *= 2;
        }
        state.k.resize(cap, 0.0);
        state.v.resize(cap, 0.0);
    }
    state.k[pos * kv_dim..need].copy_from_slice(&k_normed);
    state.v[pos * kv_dim..need].copy_from_slice(&v_buf);
    state.len = pos + 1;

    // Indexer query: norm + rope.
    let mut qi_normed = vec![0.0f32; idx_q_dim];
    for h in 0..cfg.indexer_heads {
        rmsnorm_1pw(
            &qi[h * cfg.indexer_head_dim..(h + 1) * cfg.indexer_head_dim],
            &w.indexer_q_norm,
            cfg.rms_norm_eps,
            &mut qi_normed[h * cfg.indexer_head_dim..(h + 1) * cfg.indexer_head_dim],
        );
    }
    rope_rows(
        &mut qi_normed,
        cfg.indexer_head_dim,
        cfg.rope_dim,
        &cos,
        &sin,
    );

    // Indexer key: complete the group when it fills, else accumulate tail.
    if pos % group_size == group_size - 1 {
        let g = pos / group_size;
        let mut mean = vec![0.0f32; cfg.indexer_head_dim];
        for s in 0..group_size - 1 {
            let src = &state.tail[s * cfg.indexer_head_dim..(s + 1) * cfg.indexer_head_dim];
            for (m, &kv) in mean.iter_mut().zip(src) {
                *m += kv;
            }
        }
        for (m, &kv) in mean.iter_mut().zip(&ki) {
            *m += kv;
        }
        for m in mean.iter_mut() {
            *m /= group_size as f32;
        }
        let mut mean_normed = vec![0.0f32; cfg.indexer_head_dim];
        rmsnorm_1pw(
            &mean,
            &w.indexer_k_norm,
            cfg.rms_norm_eps,
            &mut mean_normed,
        );
        // Rope at the group's first position.
        let base = g * group_size;
        let mut cos_g = vec![0.0f32; half];
        let mut sin_g = vec![0.0f32; half];
        for i in 0..half {
            let angle = base as f32 * inv_freq[i];
            cos_g[i] = angle.cos();
            sin_g[i] = angle.sin();
        }
        rope_rows(&mut mean_normed, cfg.indexer_head_dim, cfg.rope_dim, &cos_g, &sin_g);
        state.compressed.extend_from_slice(&mean_normed);
        state.tail.clear();
    } else {
        state.tail.extend_from_slice(&ki);
    }

    // Selection: score compressed groups, take top-k, add tail positions.
    let n_groups = state.compressed.len() / cfg.indexer_head_dim;
    let mut scores = vec![0.0f32; n_groups];
    for g in 0..n_groups {
        let mut s = 0.0f32;
        for h in 0..cfg.indexer_heads {
            let mut dot = 0.0f32;
            for d in 0..cfg.indexer_head_dim {
                let qv = qi_normed[h * cfg.indexer_head_dim + d];
                let kv = state.compressed[g * cfg.indexer_head_dim + d];
                dot += qv * kv;
            }
            s += dot.max(0.0);
        }
        scores[g] = s * idx_scale;
    }
    let groups = select_groups(&scores, group_budget);
    let mut selected: Vec<usize> = Vec::new();
    for &g in &groups {
        for s in 0..group_size {
            selected.push(g * group_size + s);
        }
    }
    for p in n_groups * group_size..=pos {
        selected.push(p);
    }

    // Attention over selected cache positions.
    let group_ratio = heads / cfg.num_key_value_heads;
    let mut acc = vec![0.0f32; q_dim];
    for h in 0..heads {
        let kv_head = h / group_ratio;
        let mut row: Vec<f32> = Vec::with_capacity(selected.len());
        let mut max_score = f32::NEG_INFINITY;
        for &p in &selected {
            let mut dot = 0.0f32;
            for d in 0..head_dim {
                let qv = q_normed[h * head_dim + d];
                let kv = state.k[p * kv_dim + kv_head * head_dim + d];
                dot += qv * kv;
            }
            let s = dot * scale;
            row.push(s);
            if s > max_score {
                max_score = s;
            }
        }
        let mut sum = 0.0f32;
        for s in row.iter_mut() {
            *s = (*s - max_score).exp();
            sum += *s;
        }
        for (i, &p) in selected.iter().enumerate() {
            let prob = row[i] / sum;
            for d in 0..head_dim {
                let vv = state.v[p * kv_dim + kv_head * head_dim + d];
                acc[h * head_dim + d] += prob * vv;
            }
        }
    }

    // Gate + output projection.
    let mut gated = vec![0.0f32; q_dim];
    for h in 0..heads {
        for d in 0..head_dim {
            let gate = qg[h * head_dim * 2 + head_dim + d];
            let g = 1.0 / (1.0 + (-gate).exp());
            gated[h * head_dim + d] = acc[h * head_dim + d] * g;
        }
    }
    proj_row(&w.o, q_dim, &gated, out);
}
