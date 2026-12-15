//! KV-cache-backed decode loop (Wave 3 integration).
//!
//! A minimal single-layer, single-head causal model with fixed synthetic
//! weights validates the incremental-decode pattern: the same logits must
//! come out whether each step recomputes the whole prefix (the cache-free
//! reference) or reuses a paged KV cache (the path under test). Real model
//! weights plug into the same `ModelRunner` shape later.

use engine_api::generate::{ModelError, ModelRunner};
use engine_kv::PagedKvCache;

/// Small deterministic LCG for reproducible synthetic weights.
struct Rng(u64);

impl Rng {
    fn next_f32(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 33) as f32 / (1u64 << 31) as f32) - 1.0
    }
}

/// Matrix-vector product: `w` is rows×cols row-major, `x` is cols.
fn matvec(w: &[f32], x: &[f32]) -> Vec<f32> {
    let cols = x.len();
    let rows = w.len() / cols;
    (0..rows)
        .map(|i| {
            let mut s = 0.0;
            for j in 0..cols {
                s += w[i * cols + j] * x[j];
            }
            s
        })
        .collect()
}

fn softmax(x: &mut [f32]) {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    for v in x.iter_mut() {
        *v /= sum;
    }
}

/// Minimal causal model: token embedding → one causal attention layer →
/// vocab head. Single head, dim `D`.
pub struct MiniCausal {
    vocab: usize,
    dim: usize,
    embed: Vec<f32>, // [vocab * dim]
    wq: Vec<f32>,    // [dim * dim]
    wk: Vec<f32>,
    wv: Vec<f32>,
    wo: Vec<f32>,
    head: Vec<f32>, // [vocab * dim]
    cache: PagedKvCache,
    slot: engine_kv::Slot,
    pos: usize,
}

impl MiniCausal {
    pub fn new(vocab: usize, dim: usize, seed: u64) -> Self {
        let mut rng = Rng(seed);
        let mut w = |n: usize| -> Vec<f32> {
            (0..n).map(|_| rng.next_f32() * 0.3).collect()
        };
        let embed = w(vocab * dim);
        let wq = w(dim * dim);
        let wk = w(dim * dim);
        let wv = w(dim * dim);
        let wo = w(dim * dim);
        let head = w(vocab * dim);
        let mut cache = PagedKvCache::new(1, dim, 16, 1024);
        let slot = cache.alloc_slot().expect("alloc slot");
        Self {
            vocab,
            dim,
            embed,
            wq,
            wk,
            wv,
            wo,
            head,
            cache,
            slot,
            pos: 0,
        }
    }

    /// Embed + project one token to (q, k, v). Shared by both paths so the
    /// model math is identical; only the K/V sourcing differs.
    fn project(&self, tok: u32) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let d = self.dim;
        let mut x = vec![0.0; d];
        for i in 0..d {
            x[i] = self.embed[tok as usize * d + i];
        }
        (matvec(&self.wq, &x), matvec(&self.wk, &x), matvec(&self.wv, &x))
    }

    /// Scaled-dot causal attention of `q` against the given K/V sequences.
    fn attend(&self, q: &[f32], ks: &[&[f32]], vs: &[&[f32]]) -> Vec<f32> {
        let d = self.dim;
        let scale = 1.0 / (self.dim as f32).sqrt();
        let mut scores = vec![0.0; ks.len()];
        for (j, kj) in ks.iter().enumerate() {
            let mut s = 0.0;
            for i in 0..d {
                s += q[i] * kj[i];
            }
            scores[j] = s * scale;
        }
        softmax(&mut scores);
        let mut out = vec![0.0; d];
        for (j, vj) in vs.iter().enumerate() {
            for i in 0..d {
                out[i] += scores[j] * vj[i];
            }
        }
        out
    }

    fn logits_from(&self, attn_out: &[f32]) -> Vec<f32> {
        let proj = matvec(&self.wo, attn_out);
        let mut logits = vec![0.0; self.vocab];
        for vid in 0..self.vocab {
            let mut s = 0.0;
            for i in 0..self.dim {
                s += self.head[vid * self.dim + i] * proj[i];
            }
            logits[vid] = s;
        }
        logits
    }

    /// Cache-free reference: recompute the whole prefix, return logits for
    /// the last position. Used by the equivalence test.
    pub fn forward_full_recompute(&self, tokens: &[u32]) -> Vec<f32> {
        let mut ks: Vec<Vec<f32>> = Vec::new();
        let mut vs: Vec<Vec<f32>> = Vec::new();
        let mut last_q = Vec::new();
        for &tok in tokens {
            let (q, k, v) = self.project(tok);
            last_q = q;
            ks.push(k);
            vs.push(v);
        }
        if ks.is_empty() {
            return vec![0.0; self.vocab];
        }
        let ks_ref: Vec<&[f32]> = ks.iter().map(|x| x.as_slice()).collect();
        let vs_ref: Vec<&[f32]> = vs.iter().map(|x| x.as_slice()).collect();
        let attn = self.attend(&last_q, &ks_ref, &vs_ref);
        self.logits_from(&attn)
    }
}

impl ModelRunner for MiniCausal {
    fn forward(&mut self, new_tokens: &[u32]) -> Result<Vec<f32>, ModelError> {
        let mut logits = Vec::new();
        for &tok in new_tokens {
            let (q, k, v) = self.project(tok);
            self.cache
                .append(self.slot, 0, &k, &v)
                .map_err(|e| ModelError(format!("kv append: {e}")))?;
            self.pos += 1;
            let mut ks_ref = Vec::with_capacity(self.pos);
            let mut vs_ref = Vec::with_capacity(self.pos);
            for j in 0..self.pos {
                ks_ref.push(self.cache.get_k(self.slot, 0, j).unwrap());
                vs_ref.push(self.cache.get_v(self.slot, 0, j).unwrap());
            }
            let attn = self.attend(&q, &ks_ref, &vs_ref);
            logits = self.logits_from(&attn);
        }
        Ok(logits)
    }

    fn reset(&mut self) {
        let _ = self.cache.clear(self.slot);
        self.pos = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kv_cache_matches_full_recompute() {
        let vocab = 32;
        let dim = 8;
        let mut model = MiniCausal::new(vocab, dim, 12345);
        let tokens: Vec<u32> = vec![1, 5, 7, 2, 9, 3, 11, 4];

        // Path A: incremental decode through the paged KV cache.
        model.reset();
        let mut logits_a = Vec::new();
        for &t in &tokens {
            logits_a.push(model.forward(&[t]).unwrap());
        }

        // Path B: cache-free full recompute of the prefix each step.
        let mut logits_b = Vec::new();
        for i in 0..tokens.len() {
            logits_b.push(model.forward_full_recompute(&tokens[..=i]));
        }

        for i in 0..tokens.len() {
            for d in 0..vocab {
                assert!(
                    (logits_a[i][d] - logits_b[i][d]).abs() < 1e-4,
                    "step {i} dim {d}: cache {} vs recompute {}",
                    logits_a[i][d],
                    logits_b[i][d]
                );
            }
        }
    }

    #[test]
    fn generation_is_deterministic_and_finite() {
        let mut model = MiniCausal::new(24, 8, 777);
        let prompt = vec![3, 4, 5];
        let cfg = engine_sampling::SamplerConfig::default();
        let stop = engine_sampling::StopChecker::new(vec![]);
        let out1 = engine_api::generate::generate_with_prompt(
            &mut model,
            &prompt,
            &cfg,
            &stop,
            6,
            None,
        )
        .unwrap();
        let mut model2 = MiniCausal::new(24, 8, 777);
        let out2 = engine_api::generate::generate_with_prompt(
            &mut model2,
            &prompt,
            &cfg,
            &stop,
            6,
            None,
        )
        .unwrap();
        assert_eq!(out1.tokens, out2.tokens);
        assert!(!out1.tokens.is_empty());
    }
}