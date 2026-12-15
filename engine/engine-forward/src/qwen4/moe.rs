//! Mixture-of-experts block: softmax router over `num_experts`, top-k
//! selection with renormalized weights, plus one always-on shared expert
//! gated by a learned scalar projection.
//!
//! Math (public Qwen4 spec):
//! ```text
//! logits = W_router @ x                      [num_experts]
//! probs  = softmax(logits)                   (fp32)
//! top-k  = largest k probs; weights renormalized to sum 1
//! out    = Σ_i w_i · expert_i(x) + σ(scalar @ x) · shared(x)
//! expert(x) = W_down_i @ (silu(W_gate_i @ x) * (W_up_i @ x))
//! ```

/// Weights for one MoE block. Expert matrices are per-expert contiguous:
/// `gate_up[e]` holds the gate rows first, then the up rows.
pub struct MoeWeights {
    /// Router `[num_experts, hidden]`.
    pub router: Vec<f32>,
    /// Fused gate+up `[num_experts, 2 * inter, hidden]`; gate rows first.
    pub gate_up: Vec<f32>,
    /// Down `[num_experts, hidden, inter]`.
    pub down: Vec<f32>,
    /// Shared expert gate `[inter_shared, hidden]`.
    pub shared_gate: Vec<f32>,
    /// Shared expert up `[inter_shared, hidden]`.
    pub shared_up: Vec<f32>,
    /// Shared expert down `[hidden, inter_shared]`.
    pub shared_down: Vec<f32>,
    /// Shared-expert scalar gate `[hidden]`.
    pub shared_scalar: Vec<f32>,
}

/// One selected expert with its renormalized weight.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RoutedExpert {
    pub index: usize,
    pub weight: f32,
}

#[inline]
fn sigmoid(v: f32) -> f32 {
    1.0 / (1.0 + (-v).exp())
}

#[inline]
fn silu(v: f32) -> f32 {
    v * sigmoid(v)
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(&x, &y)| x * y).sum()
}

/// Route one token: softmax over all experts, take top-k, renormalize.
/// Returns `top_k` experts ordered by decreasing weight.
pub fn route(w: &MoeWeights, x: &[f32], top_k: usize) -> Vec<RoutedExpert> {
    let hidden = x.len();
    let num_experts = w.router.len() / x.len();
    debug_assert_eq!(w.router.len(), num_experts * hidden);

    // Logits -> softmax (fp32, max-subtracted).
    let mut probs = vec![0.0f32; num_experts];
    let mut max_logit = f32::NEG_INFINITY;
    for e in 0..num_experts {
        let row = &w.router[e * hidden..(e + 1) * hidden];
        let d = dot(row, x);
        probs[e] = d;
        if d > max_logit {
            max_logit = d;
        }
    }
    let mut sum = 0.0f32;
    for p in probs.iter_mut() {
        *p = (*p - max_logit).exp();
        sum += *p;
    }
    for p in probs.iter_mut() {
        *p /= sum;
    }

    // Top-k by descending probability.
    let k = top_k.min(num_experts);
    let mut order: Vec<usize> = (0..num_experts).collect();
    order.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]));
    let total: f32 = order[..k].iter().map(|&i| probs[i]).sum();
    order[..k]
        .iter()
        .map(|&i| RoutedExpert {
            index: i,
            weight: probs[i] / total,
        })
        .collect()
}

/// Apply the MoE block: routed experts + sigmoid-gated shared expert.
/// Adds into `out` (which must hold `hidden` values); callers zero it.
pub fn apply(w: &MoeWeights, x: &[f32], routed: &[RoutedExpert], out: &mut [f32]) {
    let hidden = x.len();
    let num_experts = w.router.len() / hidden;
    let inter = w.gate_up.len() / (num_experts * 2 * hidden);
    debug_assert_eq!(w.down.len(), num_experts * hidden * inter);

    // Routed experts.
    let mut act = vec![0.0f32; inter];
    for r in routed {
        debug_assert!(r.index < num_experts);
        let base = r.index * 2 * inter * hidden;
        for i in 0..inter {
            let g = dot(&w.gate_up[base + i * hidden..base + (i + 1) * hidden], x);
            let u = dot(
                &w.gate_up[base + (inter + i) * hidden..base + (inter + i + 1) * hidden],
                x,
            );
            act[i] = silu(g) * u;
        }
        let dbase = r.index * hidden * inter;
        for o in 0..hidden {
            let d = dot(&w.down[dbase + o * inter..dbase + (o + 1) * inter], &act);
            out[o] += r.weight * d;
        }
    }

    // Shared expert with sigmoid scalar gate.
    let shared_inter = w.shared_gate.len() / hidden;
    debug_assert_eq!(w.shared_up.len(), shared_inter * hidden);
    debug_assert_eq!(w.shared_down.len(), hidden * shared_inter);
    let mut sact = vec![0.0f32; shared_inter];
    for i in 0..shared_inter {
        let g = dot(&w.shared_gate[i * hidden..(i + 1) * hidden], x);
        let u = dot(&w.shared_up[i * hidden..(i + 1) * hidden], x);
        sact[i] = silu(g) * u;
    }
    let gate = sigmoid(dot(&w.shared_scalar, x));
    for o in 0..hidden {
        let d = dot(&w.shared_down[o * shared_inter..(o + 1) * shared_inter], &sact);
        out[o] += gate * d;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn routing_picks_top_k_renormalized() {
        // 4 experts, hidden 2. Router rows chosen so expert 2 has the
        // highest logit for x = [1, 0].
        let w = MoeWeights {
            router: vec![0.0, 0.0, 3.0, 0.0, 5.0, 0.0, 0.0, 0.0],
            gate_up: vec![0.0; 4 * 2 * 2 * 2],
            down: vec![0.0; 4 * 2 * 2],
            shared_gate: vec![0.0; 2],
            shared_up: vec![0.0; 2],
            shared_down: vec![0.0; 2],
            shared_scalar: vec![0.0; 2],
        };
        let r = route(&w, &[1.0, 0.0], 2);
        assert_eq!(r.len(), 2);
        assert_eq!(r[0].index, 2);
        assert_eq!(r[1].index, 1);
        let total: f32 = r.iter().map(|e| e.weight).sum();
        assert!((total - 1.0).abs() < 1e-6, "weights sum to {total}");
        // softmax over [0, 3, 5, 0] -> top2 {5, 3} renormalized.
        let e5 = 5.0f32.exp();
        let e3 = 3.0f32.exp();
        let expect0 = e5 / (e5 + e3);
        assert!((r[0].weight - expect0).abs() < 1e-6);
    }

    #[test]
    fn shared_gate_bounds_output() {
        // Single expert, identity-ish matrices; shared scalar gate at 0
        // contributes exactly half of the shared-expert output.
        let hidden = 2;
        let w = MoeWeights {
            router: vec![1.0, 0.0],
            gate_up: vec![1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0], // expert 0: gate=I, up=I
            down: vec![1.0, 0.0, 0.0, 1.0],                         // identity
            shared_gate: vec![1.0, 0.0, 0.0, 1.0],
            shared_up: vec![1.0, 0.0, 0.0, 1.0],
            shared_down: vec![1.0, 0.0, 0.0, 1.0],
            shared_scalar: vec![0.0, 0.0], // sigmoid(0) = 0.5
        };
        let routed = route(&w, &[1.0, 1.0], 1);
        let mut out = vec![0.0f32; hidden];
        apply(&w, &[1.0, 1.0], &routed, &mut out);
        // Per dim: routed expert gives silu(1) = s; shared gives 0.5 * s.
        let s = 1.0 / (1.0 + (-1.0f32).exp());
        let expect_total = s + 0.5 * s;
        assert!((out[0] - expect_total).abs() < 1e-6, "{} vs {expect_total}", out[0]);
    }
}
