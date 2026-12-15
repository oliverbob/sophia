//! GPU-resident Qwen4 runner: weights in VRAM, forward on-device.
//!
//! First increment: MoE FFN block (routed experts + shared expert), loaded
//! from GGUF and executed via the engine-kernels grouped-GEMM path. Blocks
//! are validated against the CPU reference (`engine-forward`) as they land.

use std::path::Path;

use engine_ffi::gpu::{self, DeviceBuf, GemmTask};
use engine_forward::qwen4::config::Qwen4Config;
use engine_gguf::GgufModel;

/// Errors from the GPU runner.
#[derive(Debug)]
pub enum GpuError {
    /// GGUF open/read error.
    Gguf(String),
    /// Config derivation failed.
    Config(String),
    /// A required tensor is absent.
    Unknown(String),
    /// CUDA / kernel error code.
    Cuda(i32),
    /// Out of device memory or allocation failed.
    Oom,
}

impl std::fmt::Display for GpuError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            GpuError::Gguf(e) => write!(f, "gguf: {e}"),
            GpuError::Config(e) => write!(f, "config: {e}"),
            GpuError::Unknown(n) => write!(f, "missing tensor {n:?}"),
            GpuError::Cuda(c) => write!(f, "cuda error {c}"),
            GpuError::Oom => write!(f, "device memory exhausted"),
        }
    }
}

impl std::error::Error for GpuError {}

/// A GPU-resident Qwen4 model. Holds the GGUF (for on-demand weight
/// staging) plus per-layer device buffers as they are loaded.
pub struct GpuRunner {
    /// The mmap'd GGUF shards (source of weights).
    #[allow(dead_code)]
    model: GgufModel,
    /// Resolved architecture config.
    cfg: Qwen4Config,
}

impl GpuRunner {
    /// Open the GGUF shards and resolve the config.
    pub fn open(paths: &[&Path]) -> Result<Self, GpuError> {
        if gpu::device_count() <= 0 {
            return Err(GpuError::Cuda(-1));
        }
        let model = GgufModel::open(paths)
            .map_err(|e| GpuError::Gguf(e.to_string()))?;
        let embd = model
            .find("token_embd.weight")
            .ok_or_else(|| GpuError::Unknown("token_embd.weight".into()))?;
        let vocab = embd.dims[embd.dims.len() - 1] as usize;
        let cfg = Qwen4Config::from_metadata(model.metadata(), vocab)
            .map_err(|e| GpuError::Config(e.to_string()))?;
        Ok(Self { model, cfg })
    }

    /// The resolved config (read-only access for callers / tests).
    pub fn config(&self) -> &Qwen4Config {
        &self.cfg
    }

    /// Load one layer's routed-expert MoE weights into VRAM, transposed
    /// expert-contiguous by the fused-dequant kernel.
    ///
    /// gate/up are IQ4_XS `[hidden, inter, E]` -> `[E, hidden, inter]`;
    /// down is Q4_K `[inter, hidden, E]` -> `[E, inter, hidden]`.
    pub fn load_moe_layer(&self, idx: usize) -> Result<MoeGpu, GpuError> {
        let hidden = self.cfg.hidden_size as i32;
        let inter = self.cfg.moe_intermediate_size as i32;
        let nexp = self.cfg.num_experts as i32;
        let p = format!("blk.{idx}.");

        let gate = self.transpose_experts(
            &self.tensor_bytes(&format!("{p}ffn_gate_exps.weight"))?,
            23,
            hidden,
            inter,
            nexp,
        )?;
        let up = self.transpose_experts(
            &self.tensor_bytes(&format!("{p}ffn_up_exps.weight"))?,
            23,
            hidden,
            inter,
            nexp,
        )?;
        let down = self.transpose_experts(
            &self.tensor_bytes(&format!("{p}ffn_down_exps.weight"))?,
            12,
            inter,
            hidden,
            nexp,
        )?;

        Ok(MoeGpu {
            gate,
            up,
            down,
            hidden,
            inter,
            num_experts: nexp,
        })
    }

    /// Routed-expert MoE FFN (decode path) for one token, on device.
    ///
    /// `x` is `[hidden]` f32, `routed` is `[(expert, weight)]` (top-k),
    /// `out` receives `[hidden]` f32. The shared expert is not included yet.
    pub fn moe_routed_forward(
        &self,
        moe: &MoeGpu,
        x: &[f32],
        routed: &[(usize, f32)],
        out: &mut [f32],
    ) -> Result<(), GpuError> {
        let k = routed.len();
        let hidden = moe.hidden as usize;
        let inter = moe.inter as usize;
        debug_assert_eq!(x.len(), hidden);
        debug_assert_eq!(out.len(), hidden);

        // Replicate the token k times -> [k, hidden] bf16.
        let mut x_rep = Vec::with_capacity(k * hidden * 2);
        for _ in 0..k {
            for &v in x {
                x_rep.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
            }
        }
        let dev_x = DeviceBuf::new(x_rep.len()).ok_or(GpuError::Oom)?;
        gpu::copy_h_to_d(&dev_x, &x_rep).map_err(GpuError::Cuda)?;

        // One task per routed slot: slot i uses expert routed[i].0, row i.
        let tasks: Vec<GemmTask> = routed
            .iter()
            .enumerate()
            .map(|(i, &(e, _))| GemmTask {
                expert: e as i32,
                row_start: i as i32,
                row_count: 1,
            })
            .collect();

        // gate / up: [k, hidden] @ [hidden, inter] -> [k, inter].
        let dev_gate = DeviceBuf::new(k * inter * 2).ok_or(GpuError::Oom)?;
        gpu::moe_grouped_gemm(&moe.gate, &dev_x, &dev_gate, &tasks, moe.hidden, moe.inter)
            .map_err(GpuError::Cuda)?;
        let dev_up = DeviceBuf::new(k * inter * 2).ok_or(GpuError::Oom)?;
        gpu::moe_grouped_gemm(&moe.up, &dev_x, &dev_up, &tasks, moe.hidden, moe.inter)
            .map_err(GpuError::Cuda)?;
        // act = silu(gate) * up.
        let dev_act = DeviceBuf::new(k * inter * 2).ok_or(GpuError::Oom)?;
        gpu::moe_silu_mul(&dev_gate, &dev_up, &dev_act, (k * inter) as i32)
            .map_err(GpuError::Cuda)?;
        // down: [k, inter] @ [inter, hidden] -> [k, hidden].
        let dev_down = DeviceBuf::new(k * hidden * 2).ok_or(GpuError::Oom)?;
        gpu::moe_grouped_gemm(&moe.down, &dev_act, &dev_down, &tasks, moe.inter, moe.hidden)
            .map_err(GpuError::Cuda)?;

        // out = sum_i weight_i * down_i.
        let wbytes: Vec<u8> = routed.iter().flat_map(|&(_, w)| w.to_le_bytes()).collect();
        let dev_w = DeviceBuf::new(wbytes.len()).ok_or(GpuError::Oom)?;
        gpu::copy_h_to_d(&dev_w, &wbytes).map_err(GpuError::Cuda)?;
        let dev_out = DeviceBuf::new(hidden * 2).ok_or(GpuError::Oom)?;
        gpu::moe_accum_weighted(&dev_down, &dev_w, &dev_out, k as i32, moe.hidden)
            .map_err(GpuError::Cuda)?;

        let mut out_bytes = vec![0u8; hidden * 2];
        gpu::copy_d_to_h(&mut out_bytes, &dev_out).map_err(GpuError::Cuda)?;
        for (h, chunk) in out_bytes.chunks(2).enumerate() {
            let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
            out[h] = f32::from_bits((bits as u32) << 16);
        }
        Ok(())
    }

    /// Upload raw quantized expert bytes, transpose to expert-contiguous f32.
    fn transpose_experts(
        &self,
        quant: &[u8],
        type_id: i32,
        dim_in: i32,
        dim_out: i32,
        num_experts: i32,
    ) -> Result<DeviceBuf, GpuError> {
        let dev_q = DeviceBuf::new(quant.len()).ok_or(GpuError::Oom)?;
        gpu::copy_h_to_d(&dev_q, quant).map_err(GpuError::Cuda)?;
        let out_elems = dim_in as usize * dim_out as usize * num_experts as usize;
        let dev_out = DeviceBuf::new(out_elems * 4).ok_or(GpuError::Oom)?;
        gpu::moe_transpose(type_id, &dev_q, &dev_out, dim_in, dim_out, num_experts)
            .map_err(GpuError::Cuda)?;
        Ok(dev_out)
    }

    /// Owned copy of a tensor's raw bytes (Unknown if absent).
    fn tensor_bytes(&self, name: &str) -> Result<Vec<u8>, GpuError> {
        if self.model.find(name).is_none() {
            return Err(GpuError::Unknown(name.to_string()));
        }
        let data = self
            .model
            .tensor_data(name)
            .map_err(|e| GpuError::Gguf(e.to_string()))?;
        Ok(data.to_vec())
    }
}

/// VRAM-resident routed-expert MoE weights for one layer (expert-contiguous f32).
pub struct MoeGpu {
    /// `[num_experts, hidden, inter]` f32.
    gate: DeviceBuf,
    /// `[num_experts, hidden, inter]` f32.
    up: DeviceBuf,
    /// `[num_experts, inter, hidden]` f32.
    down: DeviceBuf,
    pub hidden: i32,
    pub inter: i32,
    pub num_experts: i32,
}

/// Truncate f32 to bf16 bits (round-toward-zero; matches the test refs).
fn f32_to_bf16_bits(f: f32) -> u16 {
    (f.to_bits() >> 16) as u16
}