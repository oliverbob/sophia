//! GGUF → Qwen4 layer weight loading.
//!
//! GGUF stores projection weights transposed relative to the usual
//! `[out, in]` convention (`[in, out]`, row-major) and fuses several
//! logical tensors into one (e.g. `attn_qkv_gate` = q|k|v|z,
//! `ssm_beta_alpha` = b|a, `hc_*_down_inject` = mix-down|inject). This
//! module dequantizes each tensor and splits/transposes it into the
//! orientation the compute modules expect.

use engine_gguf::GgufModel;

use crate::qwen4::attention::QsaWeights;
use crate::qwen4::config::{LayerType, Qwen4Config};
use crate::qwen4::deltanet::DeltaNetWeights;
use crate::qwen4::gated_residual::GatedResidualWeights;
use crate::qwen4::layer::Qwen4Layer;
use crate::qwen4::moe::MoeWeights;

/// Weight-loading failure.
#[derive(Debug)]
pub enum LoadError {
    /// Tensor absent from the model.
    Missing(String),
    /// Tensor present but with unexpected dimensions.
    Shape {
        tensor: String,
        expected: String,
        found: String,
    },
    /// Dequantization failed.
    Dequant(String),
}

impl std::fmt::Display for LoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LoadError::Missing(n) => write!(f, "missing tensor {n:?}"),
            LoadError::Shape {
                tensor,
                expected,
                found,
            } => write!(f, "tensor {tensor}: expected {expected}, found {found}"),
            LoadError::Dequant(m) => write!(f, "dequant: {m}"),
        }
    }
}

impl std::error::Error for LoadError {}

/// Dequantize a tensor to f32, keeping GGUF row-major order.
fn tensor_f32(model: &GgufModel, name: &str) -> Result<Vec<f32>, LoadError> {
    let t = model
        .find(name)
        .ok_or_else(|| LoadError::Missing(name.to_string()))?;
    let data = model
        .tensor_data(name)
        .map_err(|e| LoadError::Dequant(format!("{name}: {e}")))?;
    let mut out = vec![0.0f32; t.numel as usize];
    engine_quant::dequant_into(t.dtype.id(), data, &mut out)
        .map_err(|e| LoadError::Dequant(format!("{name}: {e}")))?;
    Ok(out)
}

/// Transpose a 2-D row-major `[rows, cols]` tensor to `[cols, rows]`.
fn transpose2(src: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    debug_assert_eq!(src.len(), rows * cols);
    let mut dst = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            dst[c * rows + r] = src[r * cols + c];
        }
    }
    dst
}

/// Fetch an N-D tensor with exact dims, keeping GGUF row-major order.
fn tensor_nd(model: &GgufModel, name: &str, dims: &[usize]) -> Result<Vec<f32>, LoadError> {
    let t = model
        .find(name)
        .ok_or_else(|| LoadError::Missing(name.to_string()))?;
    let got: Vec<usize> = t.dims.iter().map(|&d| d as usize).collect();
    if got != dims {
        return Err(LoadError::Shape {
            tensor: name.to_string(),
            expected: format!("{dims:?}"),
            found: format!("{got:?}"),
        });
    }
    tensor_f32(model, name)
}

/// Fetch a 2-D tensor with exact dims, returned transposed (`[out, in]`).
fn tensor_t2(
    model: &GgufModel,
    name: &str,
    rows: usize,
    cols: usize,
) -> Result<Vec<f32>, LoadError> {
    let t = model
        .find(name)
        .ok_or_else(|| LoadError::Missing(name.to_string()))?;
    let dims: Vec<usize> = t.dims.iter().map(|&d| d as usize).collect();
    if dims != vec![rows, cols] {
        return Err(LoadError::Shape {
            tensor: name.to_string(),
            expected: format!("{rows}×{cols}"),
            found: format!("{dims:?}"),
        });
    }
    let raw = tensor_f32(model, name)?;
    Ok(transpose2(&raw, rows, cols))
}

/// Fetch a 1-D tensor with exact length.
fn tensor_1d(model: &GgufModel, name: &str, len: usize) -> Result<Vec<f32>, LoadError> {
    let t = model
        .find(name)
        .ok_or_else(|| LoadError::Missing(name.to_string()))?;
    if t.dims.len() != 1 || t.dims[0] as usize != len {
        return Err(LoadError::Shape {
            tensor: name.to_string(),
            expected: format!("[{len}]"),
            found: format!("{:?}", t.dims),
        });
    }
    tensor_f32(model, name)
}

/// Load one decoder layer's weights.
pub fn load_layer(
    model: &GgufModel,
    cfg: &Qwen4Config,
    layer: usize,
) -> Result<Qwen4Layer, LoadError> {
    let p = format!("blk.{layer}.");

    // Mixer: Gated DeltaNet (Linear layers) or QSA (full-attention layers).
    let (deltanet, qsa) = match cfg.layer_types[layer] {
        LayerType::Linear => (Some(load_deltanet(model, cfg, &p)?), None),
        LayerType::Full => (None, Some(load_qsa(model, cfg, &p)?)),
    };

    // --- MoE.
    let router = tensor_t2(model, &format!("{p}ffn_gate_inp.weight"), cfg.hidden_size, cfg.num_experts)?;
    let shared_scalar = tensor_1d(model, &format!("{p}ffn_gate_inp_shexp.weight"), cfg.hidden_size)?;

    // Routed experts: fuse gate+up per expert, transpose down.
    let (inter, num_experts) = (cfg.moe_intermediate_size, cfg.num_experts);
    let hidden = cfg.hidden_size;
    let gate_src = tensor_nd(
        model,
        &format!("{p}ffn_gate_exps.weight"),
        &[hidden, inter, num_experts],
    )?;
    let up_src = tensor_nd(
        model,
        &format!("{p}ffn_up_exps.weight"),
        &[hidden, inter, num_experts],
    )?;
    let down_src = tensor_nd(
        model,
        &format!("{p}ffn_down_exps.weight"),
        &[inter, hidden, num_experts],
    )?;
    let mut gate_up = vec![0.0f32; num_experts * 2 * inter * hidden];
    for e in 0..num_experts {
        for i in 0..inter {
            for h in 0..hidden {
                // src [hidden, inter, experts]: (h, i, e)
                let s = h * inter * num_experts + i * num_experts + e;
                let d_gate = e * 2 * inter * hidden + i * hidden + h;
                let d_up = e * 2 * inter * hidden + (inter + i) * hidden + h;
                gate_up[d_gate] = gate_src[s];
                gate_up[d_up] = up_src[s];
            }
        }
    }
    // src [inter, hidden, experts] -> dst [experts, hidden, inter]
    let mut down = vec![0.0f32; num_experts * hidden * inter];
    for e in 0..num_experts {
        for h in 0..hidden {
            for i in 0..inter {
                down[e * hidden * inter + h * inter + i] =
                    down_src[i * hidden * num_experts + h * num_experts + e];
            }
        }
    }

    let shared_inter = cfg.shared_expert_intermediate_size;
    let shared_gate = tensor_t2(model, &format!("{p}ffn_gate_shexp.weight"), cfg.hidden_size, shared_inter)?;
    let shared_up = tensor_t2(model, &format!("{p}ffn_up_shexp.weight"), cfg.hidden_size, shared_inter)?;
    let shared_down = tensor_t2(model, &format!("{p}ffn_down_shexp.weight"), shared_inter, cfg.hidden_size)?;

    let moe = MoeWeights {
        router,
        gate_up,
        down,
        shared_gate,
        shared_up,
        shared_down,
        shared_scalar,
    };

    // --- Hyper-connections (attn + ffn).
    let hc_attn = load_hc(model, &p, "hc_attn", cfg)?;
    let hc_ffn = load_hc(model, &p, "hc_ffn", cfg)?;

    Ok(Qwen4Layer {
        layer_type: cfg.layer_types[layer],
        hc_attn,
        hc_ffn,
        deltanet,
        qsa,
        moe,
    })
}

/// Load one hyper-connection block (`{prefix}_norm/up/down_inject`).
fn load_hc(
    model: &GgufModel,
    prefix: &str,
    name: &str,
    cfg: &Qwen4Config,
) -> Result<GatedResidualWeights, LoadError> {
    let hc_width = cfg.hc_width();
    let norm = tensor_1d(model, &format!("{prefix}{name}_norm.weight"), hc_width)?;
    let up = tensor_t2(model, &format!("{prefix}{name}_up.weight"), cfg.hc_lowrank, hc_width)?;
    // down_inject fuses [lowrank | hc_count] output rows.
    let di = tensor_t2(
        model,
        &format!("{prefix}{name}_down_inject.weight"),
        hc_width,
        cfg.hc_lowrank + cfg.hc_count,
    )?;
    let down = di[..cfg.hc_lowrank * hc_width].to_vec();
    let inject = di[cfg.hc_lowrank * hc_width..].to_vec();
    Ok(crate::qwen4::gated_residual::GatedResidualWeights {
        norm,
        down,
        up,
        inject,
    })
}

/// Load a Gated DeltaNet mixer's weights.
fn load_deltanet(
    model: &GgufModel,
    cfg: &Qwen4Config,
    p: &str,
) -> Result<DeltaNetWeights, LoadError> {
    let num_v_heads = cfg.linear_num_value_heads;
    let conv_dim = cfg.linear_key_dim() * 2 + cfg.linear_value_dim();

    // Input projections (fused q|k|v|z).
    let qkv_rows = cfg.linear_key_dim() * 2 + cfg.linear_value_dim();
    let qkv_z = tensor_t2(
        model,
        &format!("{p}attn_qkv_gate.weight"),
        cfg.hidden_size,
        qkv_rows + cfg.linear_value_dim(),
    )?;
    let qkv_rows = cfg.linear_key_dim() * 2 + cfg.linear_value_dim();
    let in_proj_qkv = qkv_z[..qkv_rows * cfg.hidden_size].to_vec();
    let in_proj_z = qkv_z[qkv_rows * cfg.hidden_size..].to_vec();

    // beta|alpha fused projection.
    let in_proj_ba =
        tensor_t2(model, &format!("{p}ssm_beta_alpha.weight"), cfg.hidden_size, 2 * num_v_heads)?;

    // Depthwise causal conv over [q|k|v].
    let conv = tensor_t2(
        model,
        &format!("{p}ssm_conv1d.weight"),
        cfg.linear_conv_kernel,
        conv_dim,
    )?;

    // 1-D DeltaNet parameters.
    let a_log = tensor_1d(model, &format!("{p}ssm_a"), num_v_heads)?;
    let dt_bias = tensor_1d(model, &format!("{p}ssm_dt.bias"), num_v_heads)?;
    let norm =
        tensor_1d(model, &format!("{p}ssm_norm.weight"), cfg.linear_value_head_dim)?;
    let out_proj = tensor_t2(
        model,
        &format!("{p}ssm_out.weight"),
        cfg.linear_value_dim(),
        cfg.hidden_size,
    )?;

    Ok(DeltaNetWeights {
        in_proj_qkv,
        in_proj_z,
        in_proj_ba,
        conv,
        a_log,
        dt_bias,
        norm,
        out_proj,
    })
}

/// Load a Qwen Sparse Attention (QSA) mixer's weights.
fn load_qsa(model: &GgufModel, cfg: &Qwen4Config, p: &str) -> Result<QsaWeights, LoadError> {
    let head_dim = cfg.head_dim;
    let kv_dim = cfg.num_key_value_heads * head_dim;
    let q_dim = cfg.num_attention_heads * head_dim;

    let q = tensor_t2(model, &format!("{p}attn_q.weight"), cfg.hidden_size, q_dim * 2)?;
    let k = tensor_t2(model, &format!("{p}attn_k.weight"), cfg.hidden_size, kv_dim)?;
    let v = tensor_t2(model, &format!("{p}attn_v.weight"), cfg.hidden_size, kv_dim)?;
    let o = tensor_t2(model, &format!("{p}attn_output.weight"), q_dim, cfg.hidden_size)?;
    let q_norm = tensor_1d(model, &format!("{p}attn_q_norm.weight"), head_dim)?;
    let k_norm = tensor_1d(model, &format!("{p}attn_k_norm.weight"), head_dim)?;
    let indexer_q = tensor_t2(
        model,
        &format!("{p}indexer.q_proj.weight"),
        cfg.hidden_size,
        cfg.indexer_heads * cfg.indexer_head_dim,
    )?;
    let indexer_k = tensor_t2(
        model,
        &format!("{p}indexer.k_proj.weight"),
        cfg.hidden_size,
        cfg.indexer_head_dim,
    )?;
    let indexer_q_norm =
        tensor_1d(model, &format!("{p}indexer.q_norm.weight"), cfg.indexer_head_dim)?;
    let indexer_k_norm =
        tensor_1d(model, &format!("{p}indexer.k_norm.weight"), cfg.indexer_head_dim)?;

    Ok(QsaWeights {
        q,
        k,
        v,
        o,
        q_norm,
        k_norm,
        indexer_q,
        indexer_k,
        indexer_q_norm,
        indexer_k_norm,
    })
}
