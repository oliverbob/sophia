//! One Qwen4 decoder layer: Gated Residual wraps the token mixer and the
//! MoE block.
//!
//! Per-layer flow (public Qwen4 spec):
//!
//! ```text
//! (mixed, inject_a) = hc_attn.mix(stream)
//! attn_out          = mixer(mixed)                    // DeltaNet (QSA later)
//! stream            = stream + inject_a ⊗ attn_out
//! (mixed, inject_f) = hc_ffn.mix(stream)
//! ffn_out           = moe(mixed)
//! stream            = stream + inject_f ⊗ ffn_out
//! ```
//!
//! `stream` is the `[hc_count × hidden]` residual, updated in place.

use crate::qwen4::config::{LayerType, Qwen4Config};
use crate::qwen4::{attention, deltanet, gated_residual, moe};

/// Weights for one decoder layer.
pub struct Qwen4Layer {
    pub layer_type: LayerType,
    pub hc_attn: gated_residual::GatedResidualWeights,
    pub hc_ffn: gated_residual::GatedResidualWeights,
    /// Present for Gated DeltaNet layers.
    pub deltanet: Option<deltanet::DeltaNetWeights>,
    /// QSA weights for full-attention layers.
    pub qsa: Option<attention::QsaWeights>,
    pub moe: moe::MoeWeights,
}

/// Recurrent state for one decoder layer.
pub struct Qwen4LayerState {
    pub deltanet: Option<deltanet::DeltaNetState>,
    pub qsa: Option<attention::QsaState>,
}

impl Qwen4LayerState {
    pub fn new(cfg: &Qwen4Config, layer_type: LayerType) -> Self {
        Self {
            deltanet: (layer_type == LayerType::Linear)
                .then(|| deltanet::DeltaNetState::new(cfg)),
            qsa: (layer_type == LayerType::Full).then(attention::QsaState::new),
        }
    }
}

impl Qwen4Layer {
    /// Forward one token through the layer, updating the residual `stream`
    /// (`[hc_width]`) and the recurrent state in place.
    pub fn forward(
        &self,
        cfg: &Qwen4Config,
        state: &mut Qwen4LayerState,
        stream: &mut [f32],
    ) {
        let hidden = cfg.hidden_size;
        debug_assert_eq!(stream.len(), cfg.hc_width());

        let mut mixed = vec![0.0f32; hidden];
        let mut inject = vec![0.0f32; cfg.hc_count];
        let mut mixer_out = vec![0.0f32; hidden];
        let mut ffn_out = vec![0.0f32; hidden];

        // --- Token mixer sublayer.
        gated_residual::mix(
            &self.hc_attn,
            stream,
            hidden,
            cfg.rms_norm_eps,
            &mut mixed,
            &mut inject,
        );
        match (&self.deltanet, &self.qsa) {
            (Some(dn), None) => {
                let st = state.deltanet.as_mut().expect("deltanet state");
                deltanet::step(dn, st, &mixed, cfg, &mut mixer_out);
            }
            (None, Some(qsa)) => {
                let qs = state.qsa.as_mut().expect("qsa state");
                attention::decode_step(qsa, cfg, qs, &mixed, &mut mixer_out);
            }
            _ => unreachable!("exactly one mixer per layer"),
        }
        inject_streams(stream, &mixer_out, &inject, hidden, cfg.hc_count);

        // --- FFN sublayer.
        gated_residual::mix(
            &self.hc_ffn,
            stream,
            hidden,
            cfg.rms_norm_eps,
            &mut mixed,
            &mut inject,
        );
        let routed = moe::route(&self.moe, &mixed, cfg.num_experts_per_tok);
        moe::apply(&self.moe, &mixed, &routed, &mut ffn_out);
        inject_streams(stream, &ffn_out, &inject, hidden, cfg.hc_count);
    }
}

/// `stream[g][h] += out[h] * inject[g]` for every stream `g`.
fn inject_streams(stream: &mut [f32], out: &[f32], inject: &[f32], hidden: usize, hc_count: usize) {
    for g in 0..hc_count {
        for h in 0..hidden {
            stream[g * hidden + h] += out[h] * inject[g];
        }
    }
}

impl Qwen4Layer {
    /// Batched prefill over `t` tokens. `streams` is `[t × hc_width]`,
    /// updated in place. Linear layers run the DeltaNet recurrence per
    /// token (state carried in `state`); full-attention layers run QSA
    /// over the whole sequence.
    pub fn prefill(&self, cfg: &Qwen4Config, state: &mut Qwen4LayerState, streams: &mut [f32]) {
        let hidden = cfg.hidden_size;
        let hw = cfg.hc_width();
        let t = streams.len() / hw;
        debug_assert_eq!(streams.len(), t * hw);

        let mut mixed = vec![0.0f32; t * hidden];
        let mut inject = vec![0.0f32; t * cfg.hc_count];
        let mut mixer_out = vec![0.0f32; t * hidden];

        // --- Attention sublayer: mix, run the mixer, inject.
        for token in 0..t {
            gated_residual::mix(
                &self.hc_attn,
                &streams[token * hw..(token + 1) * hw],
                hidden,
                cfg.rms_norm_eps,
                &mut mixed[token * hidden..(token + 1) * hidden],
                &mut inject[token * cfg.hc_count..(token + 1) * cfg.hc_count],
            );
        }
        match (&self.deltanet, &self.qsa) {
            (Some(dn), None) => {
                let st = state.deltanet.as_mut().expect("deltanet state");
                for token in 0..t {
                    deltanet::step(
                        dn,
                        st,
                        &mixed[token * hidden..(token + 1) * hidden],
                        cfg,
                        &mut mixer_out[token * hidden..(token + 1) * hidden],
                    );
                }
            }
            (None, Some(qsa)) => {
                let qs = state.qsa.as_mut().expect("qsa state");
                attention::prefill(qsa, cfg, &mixed, qs, &mut mixer_out)
            }
            _ => unreachable!("exactly one mixer per layer"),
        }
        for token in 0..t {
            for g in 0..cfg.hc_count {
                for h in 0..hidden {
                    streams[token * hw + g * hidden + h] +=
                        mixer_out[token * hidden + h] * inject[token * cfg.hc_count + g];
                }
            }
        }

        // --- FFN sublayer: mix, MoE, inject.
        for token in 0..t {
            gated_residual::mix(
                &self.hc_ffn,
                &streams[token * hw..(token + 1) * hw],
                hidden,
                cfg.rms_norm_eps,
                &mut mixed[token * hidden..(token + 1) * hidden],
                &mut inject[token * cfg.hc_count..(token + 1) * cfg.hc_count],
            );
        }
        let mut ffn_out = vec![0.0f32; t * hidden];
        for token in 0..t {
            let routed =
                moe::route(&self.moe, &mixed[token * hidden..(token + 1) * hidden], cfg.num_experts_per_tok);
            moe::apply(
                &self.moe,
                &mixed[token * hidden..(token + 1) * hidden],
                &routed,
                &mut ffn_out[token * hidden..(token + 1) * hidden],
            );
        }
        for token in 0..t {
            for g in 0..cfg.hc_count {
                for h in 0..hidden {
                    streams[token * hw + g * hidden + h] +=
                        ffn_out[token * hidden + h] * inject[token * cfg.hc_count + g];
                }
            }
        }
    }
}
