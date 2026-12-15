//! Qwen4-35B-A3B architecture configuration.
//!
//! Every value is read from the GGUF metadata (the shards are the source of
//! truth) and cross-checked for internal consistency. Expected values match
//! the public Qwen4 config (HF `Qwen/Qwen4-35B-A3B`, Apache 2.0):
//! 40 layers in a 3:1 Gated-DeltaNet : full-attention cadence, hidden 2048,
//! 16 Q / 2 KV heads of dim 256, DeltaNet 16 K-heads × 128 / 32 V-heads ×
//! 128, 256 experts top-8 + shared (512), 4 hyper-connection streams of
//! rank 256, PLE at layer 1, QSA indexer 4×128 with a 2048-token budget.

use engine_gguf::GgufMetadata;

/// Per-layer token mixer kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerType {
    /// Gated DeltaNet (linear attention) with fixed-size recurrent state.
    Linear,
    /// Qwen Sparse Attention (full attention + indexer-selected blocks).
    Full,
}

/// Fully-resolved architecture configuration.
#[derive(Debug, Clone)]
pub struct Qwen4Config {
    pub hidden_size: usize,
    pub vocab_size: usize,
    /// Decoder layers (excludes the MTP layer).
    pub num_layers: usize,
    /// MTP layers (`nextn_predict_layers`); Qwen4 has 1.
    pub num_mtp_layers: usize,
    pub max_position_embeddings: usize,

    // Full-attention block.
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rope_theta: f64,
    /// Rotary dimensions (partial rope): 64 of head_dim 256.
    pub rope_dim: usize,
    /// M-RoPE sections over rope_dim/2 frequency pairs.
    pub rope_sections: [usize; 3],

    // Qwen Sparse Attention indexer.
    pub indexer_heads: usize,
    pub indexer_kv_heads: usize,
    pub indexer_head_dim: usize,
    pub indexer_budget: usize,
    pub indexer_compress_ratio: usize,

    // Gated DeltaNet block.
    pub linear_num_key_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_num_value_heads: usize,
    pub linear_value_head_dim: usize,
    pub linear_conv_kernel: usize,

    // Mixture of experts.
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,

    // Hyper-connections (Gated Residual).
    pub hc_count: usize,
    pub hc_lowrank: usize,

    // Per-layer embeddings (PLE).
    /// GGUF block indices carrying a PLE branch.
    pub ple_layers: Vec<usize>,
    pub ple_ngram_size: usize,
    pub ple_heads_per_ngram: usize,
    /// Full PLE output width: heads_per_ngram × (ngram_size − 1) × row dim.
    pub ple_embed_dim: usize,
    /// Per-row width of the PLE table (one n-gram lookup's embedding).
    pub ple_row_dim: usize,
    pub ple_conv_kernel: usize,

    pub rms_norm_eps: f32,

    /// Token-mixer kind per decoder layer (len == num_layers).
    pub layer_types: Vec<LayerType>,
}

impl Qwen4Config {
    /// DeltaNet key projection width (num_key_heads × key head dim).
    pub fn linear_key_dim(&self) -> usize {
        self.linear_num_key_heads * self.linear_key_head_dim
    }

    /// DeltaNet value projection width (num_value_heads × value head dim).
    pub fn linear_value_dim(&self) -> usize {
        self.linear_num_value_heads * self.linear_value_head_dim
    }

    /// Hyper-connection residual width (hc_count × hidden_size).
    pub fn hc_width(&self) -> usize {
        self.hc_count * self.hidden_size
    }

    /// Full-attention query width including the per-head output gate
    /// (num_attention_heads × head_dim × 2).
    pub fn attn_q_gate_dim(&self) -> usize {
        self.num_attention_heads * self.head_dim * 2
    }

    /// Build from GGUF metadata, failing fast on missing or inconsistent
    /// values. `vocab_size` comes from the tensor directory
    /// (`token_embd.weight` dims), which is authoritative.
    pub fn from_metadata(md: &GgufMetadata, vocab_size: usize) -> Result<Self, ConfigError> {
        let u32 = |key: &str| md.u32(key).ok_or(ConfigError::Missing(key.into()));
        let i32arr = |key: &str| -> Result<Vec<i32>, ConfigError> {
            md.array(key)
                .ok_or_else(|| ConfigError::Missing(key.into()))?
                .iter()
                .map(|v| v.as_i32().ok_or_else(|| ConfigError::NotInteger(key.into())))
                .collect()
        };

        let block_count = u32("qwen4exp.block_count")? as usize;
        let mtp = u32("qwen4exp.nextn_predict_layers")? as usize;
        let num_layers = block_count
            .checked_sub(mtp)
            .ok_or(ConfigError::Inconsistent {
                key: "qwen4exp.block_count",
                why: "block_count < nextn_predict_layers",
            })?;

        let hidden = u32("qwen4exp.embedding_length")? as usize;
        let head_count = u32("qwen4exp.attention.head_count")? as usize;
        let kv_count = u32("qwen4exp.attention.head_count_kv")? as usize;
        let head_dim = u32("qwen4exp.attention.key_length")? as usize;
        if u32("qwen4exp.attention.value_length")? as usize != head_dim {
            return Err(ConfigError::Inconsistent {
                key: "qwen4exp.attention.value_length",
                why: "value_length != key_length",
            });
        }
        if kv_count == 0 || !head_count.is_multiple_of(kv_count) {
            return Err(ConfigError::Inconsistent {
                key: "qwen4exp.attention.head_count_kv",
                why: "head_count not divisible by head_count_kv",
            });
        }

        // Layer classification: recurrent_layers[i] == true means layer i is
        // a Gated DeltaNet layer; full-attention layers are the rest. The
        // array covers block_count entries (decoder + MTP).
        let recurrent: Vec<bool> = md
            .array("qwen4exp.attention.recurrent_layers")
            .ok_or_else(|| ConfigError::Missing("qwen4exp.attention.recurrent_layers".into()))?
            .iter()
            .map(|v| match v {
                engine_gguf::GgufValue::Bool(b) => Ok(*b),
                _ => Err(ConfigError::NotInteger("recurrent_layers".into())),
            })
            .collect::<Result<Vec<_>, ConfigError>>()?;
        if recurrent.len() != block_count {
            return Err(ConfigError::Inconsistent {
                key: "qwen4exp.attention.recurrent_layers",
                why: "length != block_count",
            });
        }
        // Cross-check against the advertised cadence.
        let interval = u32("qwen4exp.full_attention_interval")? as usize;
        for (i, &is_recurrent) in recurrent.iter().enumerate().take(num_layers) {
            let expected_recurrent = (i + 1) % interval != 0;
            if is_recurrent != expected_recurrent {
                return Err(ConfigError::Inconsistent {
                    key: "qwen4exp.attention.recurrent_layers",
                    why: "does not follow full_attention_interval cadence",
                });
            }
        }
        let layer_types: Vec<LayerType> = recurrent[..num_layers]
            .iter()
            .map(|&r| {
                if r {
                    LayerType::Linear
                } else {
                    LayerType::Full
                }
            })
            .collect();

        // DeltaNet dims from the ssm block.
        let num_k_heads = u32("qwen4exp.ssm.group_count")? as usize;
        let key_head_dim = u32("qwen4exp.ssm.state_size")? as usize;
        let num_v_heads = u32("qwen4exp.ssm.time_step_rank")? as usize;
        let inner_size = u32("qwen4exp.ssm.inner_size")? as usize;
        if !inner_size.is_multiple_of(num_v_heads) {
            return Err(ConfigError::Inconsistent {
                key: "qwen4exp.ssm.inner_size",
                why: "not divisible by time_step_rank",
            });
        }
        let value_head_dim = inner_size / num_v_heads;
        let conv_kernel = u32("qwen4exp.ssm.conv_kernel")? as usize;

        // RoPE: partial rotary over rope_dim, M-RoPE sections summing to
        // rope_dim / 2.
        let rope_dim = u32("qwen4exp.rope.dimension_count")? as usize;
        let sections_raw = i32arr("qwen4exp.rope.dimension_sections")?;
        if sections_raw.len() != 4 {
            return Err(ConfigError::Inconsistent {
                key: "qwen4exp.rope.dimension_sections",
                why: "expected 4 entries",
            });
        }
        let sec = |i: usize| -> Result<usize, ConfigError> {
            usize::try_from(sections_raw[i]).map_err(|_| ConfigError::NotInteger("rope.dimension_sections".into()))
        };
        let sections: [usize; 3] = [sec(0)?, sec(1)?, sec(2)?];
        if sections[0] + sections[1] + sections[2] + sec(3)? != rope_dim / 2 {
            return Err(ConfigError::Inconsistent {
                key: "qwen4exp.rope.dimension_sections",
                why: "sections do not sum to rope_dim / 2",
            });
        }
        let rope_theta = md
            .f64("qwen4exp.rope.freq_base")
            .ok_or(ConfigError::Missing("qwen4exp.rope.freq_base".into()))?;

        // PLE.
        let ple_layers: Vec<usize> = i32arr("qwen4exp.ple.layers")?
            .iter()
            .map(|v| {
                usize::try_from(*v).map_err(|_| ConfigError::NotInteger("ple.layers".into()))
            })
            .collect::<Result<Vec<_>, _>>()?;

        // QSA compression: the per-layer ratio array gives the block size.
        let compress_ratios = i32arr("qwen4exp.attention.compress_ratios")?;
        if compress_ratios.len() != block_count {
            return Err(ConfigError::Inconsistent {
                key: "qwen4exp.attention.compress_ratios",
                why: "length != block_count",
            });
        }
        let indexer_compress_ratio = compress_ratios
            .iter()
            .find(|&&r| r != 0)
            .ok_or(ConfigError::Inconsistent {
                key: "qwen4exp.attention.compress_ratios",
                why: "no non-zero entry",
            })?;
        let indexer_compress_ratio = *indexer_compress_ratio as usize;
        let indexer_budget = u32("qwen4exp.attention.indexer.top_k")? as usize;
        if !indexer_budget.is_multiple_of(indexer_compress_ratio) {
            return Err(ConfigError::Inconsistent {
                key: "qwen4exp.attention.indexer.top_k",
                why: "not a multiple of the compression ratio",
            });
        }

        // PLE width: one lookup per (n-gram size − 1) × heads, each row
        // `ple_row_dim` wide (e.g. 8 heads × 2 gram sizes × 128 = 2048).
        let ple_ngram_size = u32("qwen4exp.ple.ngram_size")? as usize;
        let ple_heads = u32("qwen4exp.ple.heads_per_ngram")? as usize;
        let ple_row_dim = u32("qwen4exp.embedding_length_per_layer_input")? as usize;
        let ple_embed_dim = ple_heads * (ple_ngram_size - 1) * ple_row_dim;

        Ok(Self {
            hidden_size: hidden,
            vocab_size,
            num_layers,
            num_mtp_layers: mtp,
            max_position_embeddings: u32("qwen4exp.context_length")? as usize,
            num_attention_heads: head_count,
            num_key_value_heads: kv_count,
            head_dim,
            rope_theta,
            rope_dim,
            rope_sections: sections,
            indexer_heads: u32("qwen4exp.attention.indexer.head_count")? as usize,
            indexer_kv_heads: 1, // MQA indexer: one shared key head (public config)
            indexer_head_dim: u32("qwen4exp.attention.indexer.key_length")? as usize,
            indexer_budget,
            indexer_compress_ratio,
            linear_num_key_heads: num_k_heads,
            linear_key_head_dim: key_head_dim,
            linear_num_value_heads: num_v_heads,
            linear_value_head_dim: value_head_dim,
            linear_conv_kernel: conv_kernel,
            num_experts: u32("qwen4exp.expert_count")? as usize,
            num_experts_per_tok: u32("qwen4exp.expert_used_count")? as usize,
            moe_intermediate_size: u32("qwen4exp.expert_feed_forward_length")? as usize,
            shared_expert_intermediate_size: u32("qwen4exp.expert_shared_feed_forward_length")? as usize,
            hc_count: u32("qwen4exp.hyper_connection.count")? as usize,
            hc_lowrank: u32("qwen4exp.hyper_connection.low_rank")? as usize,
            ple_layers,
            ple_ngram_size,
            ple_heads_per_ngram: ple_heads,
            ple_embed_dim,
            ple_row_dim,
            ple_conv_kernel: u32("qwen4exp.ple.conv_kernel")? as usize,
            rms_norm_eps: md
                .f64("qwen4exp.attention.layer_norm_rms_epsilon")
                .ok_or(ConfigError::Missing(
                    "qwen4exp.attention.layer_norm_rms_epsilon".into(),
                ))? as f32,
            layer_types,
        })
    }
}

/// Config derivation failure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConfigError {
    /// A required metadata key is absent.
    Missing(String),
    /// A value that should be an integer is not.
    NotInteger(String),
    /// Two metadata values contradict each other.
    Inconsistent { key: &'static str, why: &'static str },
}

impl std::fmt::Display for ConfigError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ConfigError::Missing(k) => write!(f, "missing metadata key {k:?}"),
            ConfigError::NotInteger(k) => write!(f, "metadata key {k:?} is not an integer"),
            ConfigError::Inconsistent { key, why } => {
                write!(f, "metadata key {key:?}: {why}")
            }
        }
    }
}

impl std::error::Error for ConfigError {}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_gguf::GgufValue;
    use std::collections::HashMap;
    use std::path::Path;

    /// Synthetic metadata mirroring the real Qwen4 shard-1 values.
    fn synth_md() -> GgufMetadata {
        let mut e = HashMap::new();
        let mut put = |k: &str, v: GgufValue| e.insert(k.to_string(), v);
        put("qwen4exp.block_count", GgufValue::U32(41));
        put("qwen4exp.nextn_predict_layers", GgufValue::U32(1));
        put("qwen4exp.embedding_length", GgufValue::U32(2048));
        put("qwen4exp.context_length", GgufValue::U32(1048576));
        put("qwen4exp.attention.head_count", GgufValue::U32(16));
        put("qwen4exp.attention.head_count_kv", GgufValue::U32(2));
        put("qwen4exp.attention.key_length", GgufValue::U32(256));
        put("qwen4exp.attention.value_length", GgufValue::U32(256));
        put(
            "qwen4exp.attention.recurrent_layers",
            GgufValue::Array(
                (0..41)
                    .map(|i| GgufValue::Bool((i + 1) % 4 != 0))
                    .collect(),
            ),
        );
        put("qwen4exp.full_attention_interval", GgufValue::U32(4));
        put(
            "qwen4exp.attention.compress_ratios",
            GgufValue::Array(
                (0..41)
                    .map(|i| GgufValue::I32(if (i + 1) % 4 == 0 { 4 } else { 0 }))
                    .collect(),
            ),
        );
        put("qwen4exp.attention.indexer.head_count", GgufValue::U32(4));
        put("qwen4exp.attention.indexer.key_length", GgufValue::U32(128));
        put("qwen4exp.attention.indexer.top_k", GgufValue::U32(2048));
        put("qwen4exp.attention.layer_norm_rms_epsilon", GgufValue::F32(1e-6));
        put("qwen4exp.ssm.group_count", GgufValue::U32(16));
        put("qwen4exp.ssm.state_size", GgufValue::U32(128));
        put("qwen4exp.ssm.time_step_rank", GgufValue::U32(32));
        put("qwen4exp.ssm.inner_size", GgufValue::U32(4096));
        put("qwen4exp.ssm.conv_kernel", GgufValue::U32(4));
        put("qwen4exp.rope.dimension_count", GgufValue::U32(64));
        put(
            "qwen4exp.rope.dimension_sections",
            GgufValue::Array(vec![
                GgufValue::I32(11),
                GgufValue::I32(11),
                GgufValue::I32(10),
                GgufValue::I32(0),
            ]),
        );
        put("qwen4exp.rope.freq_base", GgufValue::F32(1e7));
        put("qwen4exp.expert_count", GgufValue::U32(256));
        put("qwen4exp.expert_used_count", GgufValue::U32(8));
        put("qwen4exp.expert_feed_forward_length", GgufValue::U32(512));
        put("qwen4exp.expert_shared_feed_forward_length", GgufValue::U32(512));
        put("qwen4exp.hyper_connection.count", GgufValue::U32(4));
        put("qwen4exp.hyper_connection.low_rank", GgufValue::U32(256));
        put("qwen4exp.ple.layers", GgufValue::Array(vec![GgufValue::I32(1)]));
        put("qwen4exp.ple.ngram_size", GgufValue::U32(3));
        put("qwen4exp.ple.heads_per_ngram", GgufValue::U32(8));
        put("qwen4exp.embedding_length_per_layer_input", GgufValue::U32(128));
        put("qwen4exp.ple.conv_kernel", GgufValue::U32(4));
        GgufMetadata { entries: e }
    }

    #[test]
    fn synthetic_metadata_builds_expected_config() {
        let cfg = Qwen4Config::from_metadata(&synth_md(), 248320).unwrap();
        assert_eq!(cfg.hidden_size, 2048);
        assert_eq!(cfg.vocab_size, 248320);
        assert_eq!(cfg.num_layers, 40);
        assert_eq!(cfg.num_mtp_layers, 1);
        assert_eq!(cfg.max_position_embeddings, 1048576);
        assert_eq!(cfg.num_attention_heads, 16);
        assert_eq!(cfg.num_key_value_heads, 2);
        assert_eq!(cfg.head_dim, 256);
        assert_eq!(cfg.rope_theta, 1e7);
        assert_eq!(cfg.rope_dim, 64);
        assert_eq!(cfg.rope_sections, [11, 11, 10]);
        assert_eq!(cfg.indexer_heads, 4);
        assert_eq!(cfg.indexer_head_dim, 128);
        assert_eq!(cfg.indexer_budget, 2048);
        assert_eq!(cfg.indexer_compress_ratio, 4);
        assert_eq!(cfg.linear_num_key_heads, 16);
        assert_eq!(cfg.linear_key_head_dim, 128);
        assert_eq!(cfg.linear_num_value_heads, 32);
        assert_eq!(cfg.linear_value_head_dim, 128);
        assert_eq!(cfg.linear_key_dim(), 2048);
        assert_eq!(cfg.linear_value_dim(), 4096);
        assert_eq!(cfg.linear_conv_kernel, 4);
        assert_eq!(cfg.num_experts, 256);
        assert_eq!(cfg.num_experts_per_tok, 8);
        assert_eq!(cfg.moe_intermediate_size, 512);
        assert_eq!(cfg.hc_count, 4);
        assert_eq!(cfg.hc_lowrank, 256);
        assert_eq!(cfg.hc_width(), 8192);
        assert_eq!(cfg.ple_layers, vec![1]);
        assert_eq!(cfg.attn_q_gate_dim(), 16 * 256 * 2);
        assert!((cfg.rms_norm_eps - 1e-6).abs() < 1e-12);
        // 3:1 cadence: Linear ×3 then Full, ten times.
        assert_eq!(cfg.layer_types.len(), 40);
        for g in 0..10 {
            assert_eq!(cfg.layer_types[g * 4], LayerType::Linear);
            assert_eq!(cfg.layer_types[g * 4 + 1], LayerType::Linear);
            assert_eq!(cfg.layer_types[g * 4 + 2], LayerType::Linear);
            assert_eq!(cfg.layer_types[g * 4 + 3], LayerType::Full);
        }
    }

    #[test]
    fn cadence_mismatch_is_rejected() {
        let mut md = synth_md();
        // Flip layer 3 (a full-attention layer) to recurrent.
        if let Some(GgufValue::Array(a)) = md.entries.get_mut("qwen4exp.attention.recurrent_layers")
        {
            a[3] = GgufValue::Bool(true);
        }
        let err = Qwen4Config::from_metadata(&md, 248320).unwrap_err();
        assert!(matches!(err, ConfigError::Inconsistent { .. }), "{err}");
    }

    #[test]
    fn missing_key_is_rejected() {
        let mut md = synth_md();
        md.entries.remove("qwen4exp.ssm.inner_size");
        let err = Qwen4Config::from_metadata(&md, 248320).unwrap_err();
        assert!(matches!(err, ConfigError::Missing(_)), "{err}");
    }

    #[test]
    fn real_shard_metadata_matches_public_config() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf");
        if !path.exists() {
            eprintln!("SKIP: {} not found", path.display());
            return;
        }
        let model = engine_gguf::GgufModel::open(&[path.as_path()]).unwrap();
        let embd = model.find("token_embd.weight").expect("token_embd");
        let vocab = *embd.dims.last().expect("dims");
        let cfg = Qwen4Config::from_metadata(model.metadata(), vocab as usize).unwrap();

        // Public Qwen4-35B-A3B config values (HF config.json, Apache 2.0).
        assert_eq!(cfg.hidden_size, 2048);
        assert_eq!(cfg.vocab_size, 248320);
        assert_eq!(cfg.num_layers, 40);
        assert_eq!(cfg.num_mtp_layers, 1);
        assert_eq!(cfg.num_attention_heads, 16);
        assert_eq!(cfg.num_key_value_heads, 2);
        assert_eq!(cfg.head_dim, 256);
        assert_eq!(cfg.rope_theta, 1e7);
        assert_eq!(cfg.rope_sections, [11, 11, 10]);
        assert_eq!(cfg.indexer_heads, 4);
        assert_eq!(cfg.indexer_head_dim, 128);
        assert_eq!(cfg.indexer_budget, 2048);
        assert_eq!(cfg.indexer_compress_ratio, 4);
        assert_eq!(cfg.linear_num_key_heads, 16);
        assert_eq!(cfg.linear_key_head_dim, 128);
        assert_eq!(cfg.linear_num_value_heads, 32);
        assert_eq!(cfg.linear_value_head_dim, 128);
        assert_eq!(cfg.num_experts, 256);
        assert_eq!(cfg.num_experts_per_tok, 8);
        assert_eq!(cfg.moe_intermediate_size, 512);
        assert_eq!(cfg.shared_expert_intermediate_size, 512);
        assert_eq!(cfg.hc_count, 4);
        assert_eq!(cfg.hc_lowrank, 256);
        assert_eq!(cfg.ple_layers, vec![1]);
        assert_eq!(cfg.ple_ngram_size, 3);
        assert_eq!(cfg.ple_heads_per_ngram, 8);
        assert_eq!(cfg.ple_embed_dim, 2048);
        assert_eq!(cfg.max_position_embeddings, 1048576);
    }
}
