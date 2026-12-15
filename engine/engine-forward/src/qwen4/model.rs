//! Full Qwen4 model assembly + generation.
//!
//! Wires the validated pieces into the complete pipeline described by the
//! public reference: token embedding → `hc_count`-wide hyper-connection
//! residual → decoder layers → final hyper-connection mixer → LM head.
//!
//! Memory architecture: the GGUF shards stay mmap'd (OS page cache); each
//! decoder layer's weights are dequantized to f32 on demand, used, and
//! dropped, so only one layer is resident at a time (~3.3 GB) plus the
//! embedding/head (~2 GB each). This keeps peak RSS well under the full
//! f32 model (~140 GB), which would not fit.
//!
//! Known gaps (documented, not silent):
//! - **PLE is not implemented.** The real model injects hashed n-gram
//!   embeddings at layer 1; here that injection is absent, so layer 1 runs
//!   without it. Outputs are therefore not reference-faithful until PLE
//!   lands. The rest of the pipeline is HF-xval'd per layer.
//! - **Speed.** Per-layer dequant is scalar (~15 s/layer), so a full 40-layer
//!   pass is minutes. Quantized matvec / faster dequant is a follow-up.

use std::fmt;
use std::path::Path;

use engine_gguf::{GgufError, GgufModel};

use crate::qwen4::config::{ConfigError, Qwen4Config};
use crate::qwen4::gated_residual::{self, GatedResidualWeights};
use crate::qwen4::layer::Qwen4LayerState;
use crate::qwen4::{weights, weights::LoadError};

/// Model assembly / generation failure.
#[derive(Debug)]
pub enum ModelError {
    /// GGUF open/read error.
    Gguf(GgufError),
    /// Per-layer weight loading error.
    Load(LoadError),
    /// Dequantization error.
    Quant(String),
    /// A required tensor is absent.
    Unknown(String),
    /// Config derivation from metadata failed.
    Config(ConfigError),
    /// Empty prompt.
    EmptyPrompt,
}

impl fmt::Display for ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ModelError::Gguf(e) => write!(f, "gguf: {e}"),
            ModelError::Load(e) => write!(f, "load: {e}"),
            ModelError::Quant(m) => write!(f, "dequant: {m}"),
            ModelError::Unknown(n) => write!(f, "missing tensor {n:?}"),
            ModelError::Config(e) => write!(f, "config: {e}"),
            ModelError::EmptyPrompt => write!(f, "empty prompt"),
        }
    }
}

impl std::error::Error for ModelError {}

impl From<GgufError> for ModelError {
    fn from(e: GgufError) -> Self {
        ModelError::Gguf(e)
    }
}

impl From<LoadError> for ModelError {
    fn from(e: LoadError) -> Self {
        ModelError::Load(e)
    }
}

impl From<ConfigError> for ModelError {
    fn from(e: ConfigError) -> Self {
        ModelError::Config(e)
    }
}

/// Dequantize a whole tensor to f32 (row-major, GGUF layout).
fn dequant_tensor(model: &GgufModel, name: &str) -> Result<Vec<f32>, ModelError> {
    let t = model
        .find(name)
        .ok_or_else(|| ModelError::Unknown(name.to_string()))?;
    let data = model.tensor_data(name)?;
    let mut out = vec![0.0f32; t.numel as usize];
    engine_quant::dequant_into(t.dtype.id(), data, &mut out)
        .map_err(|e| ModelError::Quant(format!("{name}: {e}")))?;
    Ok(out)
}

/// Transpose a row-major `[rows, cols]` matrix to `[cols, rows]`.
fn transpose2(src: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    debug_assert_eq!(src.len(), rows * cols);
    let mut dst = vec![0.0f32; cols * rows];
    for r in 0..rows {
        for c in 0..cols {
            dst[c * rows + r] = src[r * cols + c];
        }
    }
    dst
}

/// Assembled Qwen4 model: resident embedding/head + per-layer states, with
/// layer weights loaded on demand.
pub struct Qwen4Model {
    cfg: Qwen4Config,
    model: GgufModel,
    /// `[hidden × vocab]` f32; `embed[h * vocab + token]`.
    embed: Vec<f32>,
    /// `[hidden × vocab]` f32 LM head; `head[h * vocab + v]`.
    head: Vec<f32>,
    /// Final hyper-connection mixer (no inject).
    out_hc: GatedResidualWeights,
    states: Vec<Qwen4LayerState>,
    num_layers: usize,
    vocab: usize,
    hidden: usize,
}

impl Qwen4Model {
    /// Open the shards and assemble. `num_layers` overrides the layer count
    /// (capped at the model's); `None` uses all layers.
    pub fn open(paths: &[&Path], num_layers: Option<usize>) -> Result<Self, ModelError> {
        let model = GgufModel::open(paths)?;
        let embd = model
            .find("token_embd.weight")
            .ok_or_else(|| ModelError::Unknown("token_embd.weight".into()))?;
        let hidden = embd.dims[0] as usize;
        let vocab = embd.dims[1] as usize;
        let cfg = Qwen4Config::from_metadata(model.metadata(), vocab)?;

        let embed = dequant_tensor(&model, "token_embd.weight")?;
        let head = dequant_tensor(&model, "output.weight")?;
        let out_hc = load_output_hc(&model, &cfg)?;

        let num_layers = num_layers.unwrap_or(cfg.num_layers).min(cfg.num_layers);
        let states = (0..num_layers)
            .map(|i| Qwen4LayerState::new(&cfg, cfg.layer_types[i]))
            .collect();

        Ok(Self {
            cfg,
            model,
            embed,
            head,
            out_hc,
            states,
            num_layers,
            vocab,
            hidden,
        })
    }

    fn embed_token(&self, token: u32, out: &mut [f32]) {
        debug_assert_eq!(out.len(), self.hidden);
        let v = token as usize;
        for h in 0..self.hidden {
            out[h] = self.embed[h * self.vocab + v];
        }
    }

    /// Final mixer + LM head for a single position's residual stream.
    fn final_logits(&self, stream: &[f32]) -> Vec<f32> {
        let mut hidden = vec![0.0f32; self.hidden];
        gated_residual::mix_only(
            &self.out_hc,
            stream,
            self.hidden,
            self.cfg.rms_norm_eps,
            &mut hidden,
        );
        let mut logits = vec![0.0f32; self.vocab];
        for h in 0..self.hidden {
            let hh = hidden[h];
            let row = &self.head[h * self.vocab..(h + 1) * self.vocab];
            for (l, &w) in logits.iter_mut().zip(row) {
                *l += w * hh;
            }
        }
        logits
    }

    /// Prefill `tokens`, returning logits for the next token.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>, ModelError> {
        let t = tokens.len();
        if t == 0 {
            return Err(ModelError::EmptyPrompt);
        }
        let hw = self.cfg.hc_width();
        let hidden = self.hidden;
        let hc = self.cfg.hc_count;

        let mut streams = vec![0.0f32; t * hw];
        let mut emb = vec![0.0f32; hidden];
        for (i, &tok) in tokens.iter().enumerate() {
            self.embed_token(tok, &mut emb);
            for g in 0..hc {
                let dst = &mut streams[i * hw + g * hidden..i * hw + (g + 1) * hidden];
                dst.copy_from_slice(&emb);
            }
        }

        for i in 0..self.num_layers {
            let layer = weights::load_layer(&self.model, &self.cfg, i)?;
            layer.prefill(&self.cfg, &mut self.states[i], &mut streams);
        }

        let last = &streams[(t - 1) * hw..t * hw];
        Ok(self.final_logits(last))
    }

    /// Decode one token, returning logits for the next.
    pub fn decode_step(&mut self, token: u32) -> Result<Vec<f32>, ModelError> {
        let hw = self.cfg.hc_width();
        let hidden = self.hidden;
        let hc = self.cfg.hc_count;

        let mut stream = vec![0.0f32; hw];
        let mut emb = vec![0.0f32; hidden];
        self.embed_token(token, &mut emb);
        for g in 0..hc {
            stream[g * hidden..(g + 1) * hidden].copy_from_slice(&emb);
        }

        for i in 0..self.num_layers {
            let layer = weights::load_layer(&self.model, &self.cfg, i)?;
            layer.forward(&self.cfg, &mut self.states[i], &mut stream);
        }

        Ok(self.final_logits(&stream))
    }

    /// Greedy generation: prefill, then `max_new` tokens.
    pub fn generate(&mut self, tokens: &[u32], max_new: usize) -> Result<Vec<u32>, ModelError> {
        let mut logits = self.prefill(tokens)?;
        let mut out = Vec::with_capacity(max_new);
        for _ in 0..max_new {
            let next = argmax(&logits);
            out.push(next);
            logits = self.decode_step(next)?;
        }
        Ok(out)
    }
}

fn argmax(v: &[f32]) -> u32 {
    let mut best = 0usize;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best as u32
}

/// Load the final hyper-connection mixer (norm + down + up; no inject).
fn load_output_hc(
    model: &GgufModel,
    cfg: &Qwen4Config,
) -> Result<GatedResidualWeights, ModelError> {
    let norm = dequant_tensor(model, "output_hc_norm.weight")?;
    // GGUF down [hc_width, lowrank] -> [lowrank, hc_width].
    let down_raw = dequant_tensor(model, "output_hc_down.weight")?;
    let down = transpose2(&down_raw, cfg.hc_width(), cfg.hc_lowrank);
    // GGUF up [lowrank, hc_width] -> [hc_width, lowrank].
    let up_raw = dequant_tensor(model, "output_hc_up.weight")?;
    let up = transpose2(&up_raw, cfg.hc_lowrank, cfg.hc_width());
    Ok(GatedResidualWeights {
        norm,
        down,
        up,
        inject: Vec::new(),
    })
}
