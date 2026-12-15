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

    /// Load one layer's shared-expert weights. Small tensors: dequantized on
    /// the host and uploaded as f32 in GEMM `[dim_in, dim_out]` order (the
    /// raw GGUF layout already matches, no transpose needed).
    pub fn load_shared_layer(&self, idx: usize) -> Result<SharedGpu, GpuError> {
        let hidden = self.cfg.hidden_size;
        let inter = self.cfg.shared_expert_intermediate_size;
        let p = format!("blk.{idx}.");
        let gate = self
            .upload_f32(&self.dequant_tensor(&format!("{p}ffn_gate_shexp.weight"), hidden * inter)?)?;
        let up = self
            .upload_f32(&self.dequant_tensor(&format!("{p}ffn_up_shexp.weight"), hidden * inter)?)?;
        let down =
            self.upload_f32(&self.dequant_tensor(&format!("{p}ffn_down_shexp.weight"), inter * hidden)?)?;
        let scalar =
            self.dequant_tensor(&format!("{p}ffn_gate_inp_shexp.weight"), hidden)?;
        Ok(SharedGpu {
            gate,
            up,
            down,
            scalar,
            inter: inter as i32,
        })
    }

    /// Full MoE FFN (decode path): routed top-k experts plus the
    /// sigmoid-gated shared expert, in one grouped-GEMM pass.
    ///
    /// Mirrors `engine_forward::qwen4::moe::apply`. `x` is `[hidden]` f32,
    /// `routed` is `[(expert, weight)]` (top-k), `out` receives `[hidden]` f32.
    pub fn moe_forward(
        &self,
        moe: &MoeGpu,
        shared: &SharedGpu,
        x: &[f32],
        routed: &[(usize, f32)],
        out: &mut [f32],
    ) -> Result<(), GpuError> {
        let k = routed.len();
        let hidden = moe.hidden as usize;
        let inter = moe.inter as usize;
        let inter_s = shared.inter as usize;
        debug_assert_eq!(x.len(), hidden);
        debug_assert_eq!(out.len(), hidden);

        // Replicate the token k times -> [k, hidden] bf16. The shared expert
        // reuses row 0's copy.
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

        // Routed gate/up: [k, hidden] @ [hidden, inter] -> [k, inter].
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

        // Shared expert: one row, its own weight buffers.
        let one = [GemmTask {
            expert: 0,
            row_start: 0,
            row_count: 1,
        }];
        let dev_sgate = DeviceBuf::new(inter_s * 2).ok_or(GpuError::Oom)?;
        gpu::moe_grouped_gemm(
            &shared.gate,
            &dev_x,
            &dev_sgate,
            &one,
            moe.hidden,
            shared.inter,
        )
        .map_err(GpuError::Cuda)?;
        let dev_sup = DeviceBuf::new(inter_s * 2).ok_or(GpuError::Oom)?;
        gpu::moe_grouped_gemm(&shared.up, &dev_x, &dev_sup, &one, moe.hidden, shared.inter)
            .map_err(GpuError::Cuda)?;
        let dev_sact = DeviceBuf::new(inter_s * 2).ok_or(GpuError::Oom)?;
        gpu::moe_silu_mul(&dev_sgate, &dev_sup, &dev_sact, inter_s as i32)
            .map_err(GpuError::Cuda)?;

        // Down projections. The grouped-GEMM kernel indexes its input by the
        // output row number, so the shared expert (single input row) gets its
        // own 1-row output buffer instead of a slot inside the routed buffer.
        let dev_down = DeviceBuf::new(k * hidden * 2).ok_or(GpuError::Oom)?;
        gpu::moe_grouped_gemm(&moe.down, &dev_act, &dev_down, &tasks, moe.inter, moe.hidden)
            .map_err(GpuError::Cuda)?;
        let dev_sdown = DeviceBuf::new(hidden * 2).ok_or(GpuError::Oom)?;
        gpu::moe_grouped_gemm(
            &shared.down,
            &dev_sact,
            &dev_sdown,
            &one,
            shared.inter,
            moe.hidden,
        )
        .map_err(GpuError::Cuda)?;

        // Weighted accumulation: routed experts, then the sigmoid-gated
        // shared expert; the two partial sums are added on the host.
        let mut wbytes = Vec::with_capacity(k * 4);
        for &(_, w) in routed {
            wbytes.extend_from_slice(&w.to_le_bytes());
        }
        let dev_w = DeviceBuf::new(wbytes.len()).ok_or(GpuError::Oom)?;
        gpu::copy_h_to_d(&dev_w, &wbytes).map_err(GpuError::Cuda)?;
        let dev_acc_r = DeviceBuf::new(hidden * 2).ok_or(GpuError::Oom)?;
        gpu::moe_accum_weighted(&dev_down, &dev_w, &dev_acc_r, k as i32, moe.hidden)
            .map_err(GpuError::Cuda)?;

        let gate = sigmoid(dot(x, &shared.scalar));
        let dev_ws = DeviceBuf::new(4).ok_or(GpuError::Oom)?;
        gpu::copy_h_to_d(&dev_ws, &gate.to_le_bytes()).map_err(GpuError::Cuda)?;
        let dev_acc_s = DeviceBuf::new(hidden * 2).ok_or(GpuError::Oom)?;
        gpu::moe_accum_weighted(&dev_sdown, &dev_ws, &dev_acc_s, 1, moe.hidden)
            .map_err(GpuError::Cuda)?;

        let mut bytes_r = vec![0u8; hidden * 2];
        gpu::copy_d_to_h(&mut bytes_r, &dev_acc_r).map_err(GpuError::Cuda)?;
        let mut bytes_s = vec![0u8; hidden * 2];
        gpu::copy_d_to_h(&mut bytes_s, &dev_acc_s).map_err(GpuError::Cuda)?;
        for (h, (cr, cs)) in bytes_r.chunks(2).zip(bytes_s.chunks(2)).enumerate() {
            let fr = f32::from_bits((u16::from_le_bytes([cr[0], cr[1]]) as u32) << 16);
            let fs = f32::from_bits((u16::from_le_bytes([cs[0], cs[1]]) as u32) << 16);
            out[h] = fr + fs;
        }
        Ok(())
    }

    /// Load one layer's hyper-connection (gated residual) block. `which` is
    /// `"attn"` or `"ffn"`. Quantized tensors (Q8_0 down_inject, Q6_K up)
    /// are dequantized on the host and relaid out for the fused kernels:
    /// down `[lowrank, hc_width]`, up `[hc_width, lowrank]`, inject
    /// `[hc_count, hc_width]`, all f32.
    pub fn load_hc(&self, idx: usize, which: &str) -> Result<HcGpu, GpuError> {
        let hidden = self.cfg.hidden_size;
        let hc_count = self.cfg.hc_count;
        let lowrank = self.cfg.hc_lowrank;
        let hc_width = hc_count * hidden;
        let p = format!("blk.{idx}.hc_{which}");

        let norm = self.upload_f32(
            &self.dequant_tensor(&format!("{p}_norm.weight"), hc_width)?,
        )?;

        // down_inject: raw [hc_width, lowrank + hc_count] row-major; split
        // the fused columns and transpose into [lowrank|hc_count, hc_width].
        let di = self.dequant_tensor(
            &format!("{p}_down_inject.weight"),
            hc_width * (lowrank + hc_count),
        )?;
        let cols = lowrank + hc_count;
        let mut down = vec![0.0f32; lowrank * hc_width];
        let mut inject = vec![0.0f32; hc_count * hc_width];
        for i in 0..hc_width {
            for r in 0..lowrank {
                down[r * hc_width + i] = di[i * cols + r];
            }
            for g in 0..hc_count {
                inject[g * hc_width + i] = di[i * cols + lowrank + g];
            }
        }
        let down = self.upload_f32(&down)?;
        let inject = self.upload_f32(&inject)?;

        // up: raw [lowrank, hc_width] -> [hc_width, lowrank].
        let up_raw =
            self.dequant_tensor(&format!("{p}_up.weight"), lowrank * hc_width)?;
        let mut up = vec![0.0f32; hc_width * lowrank];
        for r in 0..lowrank {
            for o in 0..hc_width {
                up[o * lowrank + r] = up_raw[r * hc_width + o];
            }
        }
        let up = self.upload_f32(&up)?;

        Ok(HcGpu {
            norm,
            down,
            up,
            inject,
            hidden,
            hc_count,
            hc_width,
            lowrank,
        })
    }

    /// Load the final hyper-connection mixer (norm + down + up, no inject)
    /// that produces the logits-head input from the residual stream. Mirrors
    /// `engine_forward`'s `load_output_hc`: GGUF down `[hc_width, lowrank]` and
    /// up `[lowrank, hc_width]` are transposed to the kernel layouts. The
    /// inject projection is absent, so a zeroed buffer stands in (its output is
    /// ignored by the mix-only path).
    fn load_out_hc(&self) -> Result<HcGpu, GpuError> {
        let hidden = self.cfg.hidden_size;
        let hc_count = self.cfg.hc_count;
        let lowrank = self.cfg.hc_lowrank;
        let hc_width = hc_count * hidden;

        let norm =
            self.upload_f32(&self.dequant_tensor("output_hc_norm.weight", hc_width)?)?;

        let down_raw =
            self.dequant_tensor("output_hc_down.weight", hc_width * lowrank)?;
        let mut down = vec![0.0f32; lowrank * hc_width];
        for i in 0..hc_width {
            for r in 0..lowrank {
                down[r * hc_width + i] = down_raw[i * lowrank + r];
            }
        }
        let down = self.upload_f32(&down)?;

        let up_raw =
            self.dequant_tensor("output_hc_up.weight", lowrank * hc_width)?;
        let mut up = vec![0.0f32; hc_width * lowrank];
        for r in 0..lowrank {
            for o in 0..hc_width {
                up[o * lowrank + r] = up_raw[r * hc_width + o];
            }
        }
        let up = self.upload_f32(&up)?;

        let inject = self.upload_f32(&vec![0.0f32; hc_count * hc_width])?;
        Ok(HcGpu {
            norm,
            down,
            up,
            inject,
            hidden,
            hc_count,
            hc_width,
            lowrank,
        })
    }

    /// One hyper-connection mix on device: stream `[hc_width]` in, sublayer
    /// input `mixed` `[hidden]` + per-stream `inject` `[hc_count]` out.
    pub fn hc_mix(
        &self,
        hc: &HcGpu,
        stream: &[f32],
        mixed: &mut [f32],
        inject: &mut [f32],
    ) -> Result<(), GpuError> {
        debug_assert_eq!(stream.len(), hc.hc_width);
        debug_assert_eq!(mixed.len(), hc.hidden);
        debug_assert_eq!(inject.len(), hc.hc_count);

        let mut sbytes = Vec::with_capacity(hc.hc_width * 4);
        for &v in stream {
            sbytes.extend_from_slice(&v.to_le_bytes());
        }
        let dev_x = DeviceBuf::new(sbytes.len()).ok_or(GpuError::Oom)?;
        gpu::copy_h_to_d(&dev_x, &sbytes).map_err(GpuError::Cuda)?;

        let dev_normed = DeviceBuf::new(hc.hc_width * 4).ok_or(GpuError::Oom)?;
        let dev_low = DeviceBuf::new(hc.lowrank * 4).ok_or(GpuError::Oom)?;
        let dev_inject = DeviceBuf::new(hc.hc_count * 4).ok_or(GpuError::Oom)?;
        let dev_mixed = DeviceBuf::new(hc.hidden * 4).ok_or(GpuError::Oom)?;

        gpu::hc_norm_down(
            &dev_x,
            &hc.norm,
            &hc.down,
            &hc.inject,
            &dev_normed,
            &dev_low,
            &dev_inject,
            hc.hidden as i32,
            hc.hc_count as i32,
            hc.lowrank as i32,
            self.cfg.rms_norm_eps,
            16, // down-GEMV grid; lowrank (256) % 16 == 0
        )
        .map_err(GpuError::Cuda)?;
        gpu::hc_up_mix(
            &dev_normed,
            &dev_low,
            &hc.up,
            &dev_mixed,
            hc.hidden as i32,
            hc.hc_count as i32,
            hc.lowrank as i32,
        )
        .map_err(GpuError::Cuda)?;

        let mut mbytes = vec![0u8; hc.hidden * 4];
        gpu::copy_d_to_h(&mut mbytes, &dev_mixed).map_err(GpuError::Cuda)?;
        for (h, chunk) in mbytes.chunks(4).enumerate() {
            mixed[h] =
                f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        let mut ibytes = vec![0u8; hc.hc_count * 4];
        gpu::copy_d_to_h(&mut ibytes, &dev_inject).map_err(GpuError::Cuda)?;
        for (g, chunk) in ibytes.chunks(4).enumerate() {
            inject[g] =
                f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        Ok(())
    }

    /// Load one Gated DeltaNet mixer's weights (layer `idx`). Per-request
    /// state (conv history, recurrent matrix, workspaces) is allocated
    /// separately via [`GdnWeights::alloc_state`].
    pub fn load_gdn(&self, idx: usize) -> Result<GdnWeights, GpuError> {
        let cfg = &self.cfg;
        let hidden = cfg.hidden_size;
        let key_dim = cfg.linear_key_dim();
        let value_dim = cfg.linear_value_dim();
        let conv_dim = key_dim * 2 + value_dim;
        let k_head_dim = cfg.linear_key_head_dim;
        let v_head_dim = cfg.linear_value_head_dim;
        let num_k_heads = cfg.linear_num_key_heads;
        let num_v_heads = cfg.linear_num_value_heads;
        let kernel = cfg.linear_conv_kernel;
        let ratio = num_v_heads / num_k_heads;
        let qk_scale = 1.0 / (k_head_dim as f32).sqrt();
        let p = format!("blk.{idx}.");

        // Projections: native-quantized [in, out], dequantized in-kernel.
        let qkv_w = self.load_quantized(&format!("{p}attn_qkv_gate.weight"))?;
        let ba_w = self.load_quantized(&format!("{p}ssm_beta_alpha.weight"))?;
        let out_w = self.load_quantized(&format!("{p}ssm_out.weight"))?;

        // Conv weights: GGUF [kernel, conv_dim] -> [conv_dim, kernel].
        let conv_raw =
            self.dequant_tensor(&format!("{p}ssm_conv1d.weight"), kernel * conv_dim)?;
        let mut conv_w = vec![0.0f32; conv_dim * kernel];
        for c in 0..conv_dim {
            for t in 0..kernel {
                conv_w[c * kernel + t] = conv_raw[t * conv_dim + c];
            }
        }
        let conv_w = self.upload_f32(&conv_w)?;

        let a_log =
            self.upload_f32(&self.dequant_tensor(&format!("{p}ssm_a"), num_v_heads)?)?;
        let dt_bias = self.upload_f32(&self.dequant_tensor(
            &format!("{p}ssm_dt.bias"),
            num_v_heads,
        )?)?;
        let norm_w = self.upload_f32(&self.dequant_tensor(
            &format!("{p}ssm_norm.weight"),
            v_head_dim,
        )?)?;

        Ok(GdnWeights {
            qkv_w,
            ba_w,
            conv_w,
            a_log,
            dt_bias,
            norm_w,
            out_w,
            hidden,
            conv_dim,
            value_dim,
            num_v_heads,
            k_head_dim,
            v_head_dim,
            key_dim,
            kernel,
            ratio,
            qk_scale,
            eps: cfg.rms_norm_eps,
        })
    }

    /// Advance one token through a GDN layer: `x` `[hidden]` in, layer
    /// output `[hidden]` out. State updates in place.
    pub fn gdn_step(
        &self,
        w: &GdnWeights,
        s: &mut GdnState,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<(), GpuError> {
        debug_assert_eq!(x.len(), w.hidden);
        debug_assert_eq!(out.len(), w.hidden);

        let mut xbytes = Vec::with_capacity(w.hidden * 4);
        for &v in x {
            xbytes.extend_from_slice(&v.to_le_bytes());
        }
        gpu::copy_h_to_d(&s.dev_x, &xbytes).map_err(GpuError::Cuda)?;

        // Fused qkv|z projection (input-split: zero y first).
        gpu::memset_f32(&s.qkv_y, (w.conv_dim + w.value_dim) as i64)
            .map_err(GpuError::Cuda)?;
        gpu::gemv_inout_q(
            w.qkv_w.type_id,
            &w.qkv_w.buf,
            &s.dev_x,
            &s.qkv_y,
            w.hidden as i32,
            (w.conv_dim + w.value_dim) as i32,
            4,
        )
        .map_err(GpuError::Cuda)?;
        // beta|alpha projection.
        gpu::gemv_inout_q(
            w.ba_w.type_id,
            &w.ba_w.buf,
            &s.dev_x,
            &s.ba_y,
            w.hidden as i32,
            (2 * w.num_v_heads) as i32,
            1,
        )
        .map_err(GpuError::Cuda)?;
        // Conv + SiLU + history shift; head gates.
        gpu::gdn_conv(
            &s.qkv_y,
            &w.conv_w,
            &s.conv_hist,
            &s.conv_out,
            &s.ba_y,
            &w.a_log,
            &w.dt_bias,
            &s.beta,
            &s.d_exp,
            w.conv_dim as i32,
            w.kernel as i32,
            w.num_v_heads as i32,
        )
        .map_err(GpuError::Cuda)?;
        // Recurrence + gated RMS norm.
        gpu::gdn_recur(
            &s.conv_out,
            &s.beta,
            &s.d_exp,
            &w.norm_w,
            &s.qkv_y,
            &s.recurrent,
            &s.core,
            w.conv_dim as i32,
            w.key_dim as i32,
            w.num_v_heads as i32,
            w.k_head_dim as i32,
            w.v_head_dim as i32,
            w.ratio as i32,
            w.qk_scale,
            w.eps,
        )
        .map_err(GpuError::Cuda)?;
        // Output projection (input-split: zero y first).
        gpu::memset_f32(&s.out_y, w.hidden as i64).map_err(GpuError::Cuda)?;
        gpu::gemv_inout_q(
            w.out_w.type_id,
            &w.out_w.buf,
            &s.core,
            &s.out_y,
            w.value_dim as i32,
            w.hidden as i32,
            8,
        )
        .map_err(GpuError::Cuda)?;

        let mut obytes = vec![0u8; w.hidden * 4];
        gpu::copy_d_to_h(&mut obytes, &s.out_y).map_err(GpuError::Cuda)?;
        for (h, chunk) in obytes.chunks(4).enumerate() {
            out[h] = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        Ok(())
    }

    /// Copy a device workspace buffer to the host (validation debugging).
    pub fn gdn_read(&self, s: &GdnState, which: GdnBuf, out: &mut [f32]) {
        let buf = match which {
            GdnBuf::QkvY => &s.qkv_y,
            GdnBuf::ConvOut => &s.conv_out,
            GdnBuf::Beta => &s.beta,
            GdnBuf::DExp => &s.d_exp,
            GdnBuf::Core => &s.core,
            GdnBuf::OutY => &s.out_y,
        };
        let mut bytes = vec![0u8; out.len() * 4];
        engine_ffi::gpu::copy_d_to_h(&mut bytes, buf).expect("copy_d_to_h");
        for (i, chunk) in bytes.chunks(4).enumerate() {
            out[i] = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
    }

    /// Run one token mixer (GDN or QSA): `x` `[hidden]` -> `out` `[hidden]`.
    pub fn mixer_step(
        &self,
        w: &MixerWeights,
        s: &mut MixerState,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<(), GpuError> {
        match (w, s) {
            (MixerWeights::Gdn(gw), MixerState::Gdn(gs)) => self.gdn_step(gw, gs, x, out),
            (MixerWeights::Qsa(qw), MixerState::Qsa(qs)) => self.qsa_step(qw, qs, x, out),
            _ => unreachable!("mixer weights/state variant mismatch"),
        }
    }

    /// Attention sublayer: hc-attn mix -> mixer -> inject into the residual
    /// stream. Mirrors the first half of `Qwen4Layer::forward`.
    pub fn attention_sublayer(
        &self,
        hc: &HcGpu,
        w: &MixerWeights,
        s: &mut MixerState,
        stream: &mut [f32],
    ) -> Result<(), GpuError> {
        let hidden = hc.hidden;
        let hc_count = hc.hc_count;
        let mut mixed = vec![0.0f32; hidden];
        let mut inject = vec![0.0f32; hc_count];
        self.hc_mix(hc, stream, &mut mixed, &mut inject)?;
        let mut mixer_out = vec![0.0f32; hidden];
        self.mixer_step(w, s, &mixed, &mut mixer_out)?;
        inject_streams(stream, &mixer_out, &inject, hidden, hc_count);
        Ok(())
    }

    /// Full decoder layer: attention sublayer + FFN sublayer (hc -> MoE ->
    /// inject). Mirrors `Qwen4Layer::forward`. Weights are shared; state is
    /// per-request.
    pub fn layer_forward(
        &self,
        w: &LayerWeights,
        s: &mut LayerState,
        stream: &mut [f32],
    ) -> Result<(), GpuError> {
        self.attention_sublayer(&w.hc_attn, &w.mixer, &mut s.mixer, stream)?;
        let mut mixed = vec![0.0f32; w.hidden];
        let mut inject = vec![0.0f32; w.hc_count];
        self.hc_mix(&w.hc_ffn, stream, &mut mixed, &mut inject)?;
        let routed = route_router(&w.router, w.hidden, &mixed, w.top_k);
        let mut ffn_out = vec![0.0f32; w.hidden];
        self.moe_forward_quantized(&w.moe, &w.shared, &mixed, &routed, &mut ffn_out)?;
        inject_streams(stream, &ffn_out, &inject, w.hidden, w.hc_count);
        Ok(())
    }

    /// Load every read-only weight for decoder layer `idx`: both
    /// hyper-connection mixers, the token mixer (GDN or QSA per
    /// `layer_types`), the routed + shared MoE, and the host-side router.
    /// Per-request state is allocated separately via [`LayerWeights::alloc_state`].
    pub fn load_layer_weights(&self, idx: usize) -> Result<LayerWeights, GpuError> {
        use engine_forward::qwen4::config::LayerType;
        let mixer = match self.cfg.layer_types[idx] {
            LayerType::Linear => MixerWeights::Gdn(self.load_gdn(idx)?),
            LayerType::Full => MixerWeights::Qsa(self.load_qsa(idx, 4096)?),
        };
        let hc_attn = self.load_hc(idx, "attn")?;
        let hc_ffn = self.load_hc(idx, "ffn")?;
        let moe = self.load_moe_layer_quantized(idx)?;
        let shared = self.load_shared_layer(idx)?;
        // Router stays on the host: routing is a small softmax + top-k.
        // GGUF layout is [hidden, num_experts]; route_router indexes
        // [num_experts, hidden], so transpose (mirrors the CPU's tensor_t2).
        let router_raw = self.dequant_tensor(
            &format!("blk.{idx}.ffn_gate_inp.weight"),
            self.cfg.num_experts * self.cfg.hidden_size,
        )?;
        let nexp = self.cfg.num_experts;
        let hidden = self.cfg.hidden_size;
        let mut router = vec![0.0f32; nexp * hidden];
        for e in 0..nexp {
            for h in 0..hidden {
                router[e * hidden + h] = router_raw[h * nexp + e];
            }
        }
        Ok(LayerWeights {
            hc_attn,
            hc_ffn,
            mixer,
            moe,
            shared,
            router,
            hidden: self.cfg.hidden_size,
            hc_count: self.cfg.hc_count,
            top_k: self.cfg.num_experts_per_tok,
        })
    }

    /// Load one QSA layer's (full-attention mixer) weights. Per-request KV /
    /// indexer caches + workspaces are allocated via [`QsaWeights::alloc_state`].
    /// `cache_cap` is the maximum sequence length the caches will hold.
    pub fn load_qsa(&self, idx: usize, cache_cap: usize) -> Result<QsaWeights, GpuError> {
        let cfg = &self.cfg;
        let hidden = cfg.hidden_size;
        let heads = cfg.num_attention_heads;
        let kv_heads = cfg.num_key_value_heads;
        let head_dim = cfg.head_dim;
        let q_dim = heads * head_dim;
        let kv_dim = kv_heads * head_dim;
        let idx_heads = cfg.indexer_heads;
        let idx_dim = cfg.indexer_head_dim;
        let idx_q_dim = idx_heads * idx_dim;
        let group_size = cfg.indexer_compress_ratio;
        let group_budget = cfg.indexer_budget / group_size;
        let rope_half = cfg.rope_dim / 2;
        let p = format!("blk.{idx}.");

        // inv_freq mirrors engine-forward's inv_freqs() exactly (f64 pow).
        let inv_freq: Vec<f32> = (0..rope_half)
            .map(|i| {
                cfg.rope_theta.powf(-(2.0 * i as f64) / cfg.rope_dim as f64) as f32
            })
            .collect();
        let inv_freq = self.upload_f32(&inv_freq)?;

        let wq = self.load_quantized(&format!("{p}attn_q.weight"))?;
        let wk = self.load_quantized(&format!("{p}attn_k.weight"))?;
        let wv = self.load_quantized(&format!("{p}attn_v.weight"))?;
        let wo = self.load_quantized(&format!("{p}attn_output.weight"))?;
        let wiq = self.upload_f32(&self.dequant_tensor(
            &format!("{p}indexer.q_proj.weight"),
            hidden * idx_q_dim,
        )?)?;
        let wik = self.upload_f32(&self.dequant_tensor(
            &format!("{p}indexer.k_proj.weight"),
            hidden * idx_dim,
        )?)?;
        let q_norm = self.upload_f32(&self.dequant_tensor(
            &format!("{p}attn_q_norm.weight"),
            head_dim,
        )?)?;
        let k_norm = self.upload_f32(&self.dequant_tensor(
            &format!("{p}attn_k_norm.weight"),
            head_dim,
        )?)?;
        let iq_norm = self.upload_f32(&self.dequant_tensor(
            &format!("{p}indexer.q_norm.weight"),
            idx_dim,
        )?)?;
        let ik_norm = self.upload_f32(&self.dequant_tensor(
            &format!("{p}indexer.k_norm.weight"),
            idx_dim,
        )?)?;

        let max_selected = group_budget * group_size + group_size;
        Ok(QsaWeights {
            wq,
            wk,
            wv,
            wo,
            wiq,
            wik,
            q_norm,
            k_norm,
            iq_norm,
            ik_norm,
            inv_freq,
            hidden,
            heads,
            kv_heads,
            head_dim,
            q_dim,
            kv_dim,
            idx_heads,
            idx_dim,
            idx_q_dim,
            rope_half,
            group_size,
            group_budget,
            cache_cap,
            max_selected,
            idx_scale: 1.0 / (idx_dim as f32).sqrt(),
            attn_scale: 1.0 / (head_dim as f32).sqrt(),
            eps: cfg.rms_norm_eps,
        })
    }

    /// One QSA decode step at position `layer.pos`: `x` `[hidden]` in,
    /// layer output `[hidden]` out; caches advance in place.
    pub fn qsa_step(
        &self,
        w: &QsaWeights,
        s: &mut QsaState,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<(), GpuError> {
        let pos = s.pos;
        if pos >= w.cache_cap {
            return Err(GpuError::Unknown("qsa cache exhausted".into()));
        }
        debug_assert_eq!(x.len(), w.hidden);
        debug_assert_eq!(out.len(), w.hidden);

        let mut xbytes = Vec::with_capacity(w.hidden * 4);
        for &v in x {
            xbytes.extend_from_slice(&v.to_le_bytes());
        }
        gpu::copy_h_to_d(&s.dev_x, &xbytes).map_err(GpuError::Cuda)?;

        // Projections: q/k/v/o native-quantized [in, out]; indexer f32.
        gpu::memset_f32(&s.qg, (w.q_dim * 2) as i64).map_err(GpuError::Cuda)?;
        gpu::gemv_inout_q(
            w.wq.type_id, &w.wq.buf, &s.dev_x, &s.qg, w.hidden as i32,
            (w.q_dim * 2) as i32, 4,
        )
        .map_err(GpuError::Cuda)?;
        gpu::gemv_inout_q(
            w.wk.type_id, &w.wk.buf, &s.dev_x, &s.k_buf, w.hidden as i32,
            w.kv_dim as i32, 1,
        )
        .map_err(GpuError::Cuda)?;
        gpu::gemv_inout_q(
            w.wv.type_id, &w.wv.buf, &s.dev_x, &s.v_buf, w.hidden as i32,
            w.kv_dim as i32, 1,
        )
        .map_err(GpuError::Cuda)?;
        gpu::gemv_inout(
            &w.wiq, &s.dev_x, &s.qi, w.hidden as i32, w.idx_q_dim as i32, 1,
        )
        .map_err(GpuError::Cuda)?;
        gpu::gemv_inout(
            &w.wik, &s.dev_x, &s.ki, w.hidden as i32, w.idx_dim as i32, 1,
        )
        .map_err(GpuError::Cuda)?;

        // Norm + rope (q / k / indexer-q).
        gpu::qsa_norm_rope(
            &s.qg, &s.k_buf, &s.qi, &w.q_norm, &w.k_norm, &w.iq_norm,
            &w.inv_freq, pos as i32, &s.q_normed, &s.k_normed, &s.qi_normed,
            w.heads as i32, w.kv_heads as i32, w.idx_heads as i32,
            w.head_dim as i32, w.idx_dim as i32, w.rope_half as i32, w.eps,
        )
        .map_err(GpuError::Cuda)?;

        // KV append + indexer group compression/parking.
        gpu::qsa_cache_idx(
            &s.k_normed, &s.v_buf, &s.ki, &w.ik_norm, &w.inv_freq, &s.k_cache,
            &s.v_cache, &s.compressed, &s.tail_buf, pos as i32,
            w.group_size as i32, w.kv_dim as i32, w.idx_dim as i32,
            w.rope_half as i32, w.eps,
        )
        .map_err(GpuError::Cuda)?;

        // Group scoring + selection (no groups to score before the first
        // completes — a zero-block launch would be invalid).
        let n_groups = (pos + 1) / w.group_size;
        if n_groups > 0 {
            gpu::qsa_score(
                &s.qi_normed, &s.compressed, &s.scores, n_groups as i32,
                w.idx_heads as i32, w.idx_dim as i32, w.idx_scale,
            )
            .map_err(GpuError::Cuda)?;
        }
        gpu::qsa_select(
            &s.scores, n_groups as i32, w.group_budget as i32,
            w.group_size as i32, pos as i32, &s.selected, &s.sel_count,
        )
        .map_err(GpuError::Cuda)?;

        // Sparse attention + gate.
        gpu::qsa_attend(
            &s.q_normed, &s.qg, &s.k_cache, &s.v_cache, &s.selected,
            &s.sel_count, &s.gated, w.heads as i32, w.kv_heads as i32,
            w.head_dim as i32, w.kv_dim as i32, w.attn_scale,
            w.max_selected as i32,
        )
        .map_err(GpuError::Cuda)?;

        // Output projection.
        gpu::memset_f32(&s.out_y, w.hidden as i64).map_err(GpuError::Cuda)?;
        gpu::gemv_inout_q(
            w.wo.type_id, &w.wo.buf, &s.gated, &s.out_y, w.q_dim as i32,
            w.hidden as i32, 4,
        )
        .map_err(GpuError::Cuda)?;

        let mut obytes = vec![0u8; w.hidden * 4];
        gpu::copy_d_to_h(&mut obytes, &s.out_y).map_err(GpuError::Cuda)?;
        for (h, chunk) in obytes.chunks(4).enumerate() {
            out[h] = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        s.pos += 1;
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

    /// Dequantize a tensor to host f32 (Unknown if absent).
    fn dequant_tensor(&self, name: &str, elems: usize) -> Result<Vec<f32>, GpuError> {
        let t = self
            .model
            .find(name)
            .ok_or_else(|| GpuError::Unknown(name.to_string()))?;
        let data = self
            .model
            .tensor_data(name)
            .map_err(|e| GpuError::Gguf(e.to_string()))?;
        let mut out = vec![0.0f32; elems];
        engine_quant::dequant_into(t.dtype.id(), data, &mut out)
            .map_err(|e| GpuError::Gguf(format!("dequant {name}: {e}")))?;
        Ok(out)
    }

    /// Upload host f32 as a device buffer (little-endian).
    fn upload_f32(&self, v: &[f32]) -> Result<DeviceBuf, GpuError> {
        let mut bytes = Vec::with_capacity(v.len() * 4);
        for &x in v {
            bytes.extend_from_slice(&x.to_le_bytes());
        }
        let dev = DeviceBuf::new(bytes.len()).ok_or(GpuError::Oom)?;
        gpu::copy_h_to_d(&dev, &bytes).map_err(GpuError::Cuda)?;
        Ok(dev)
    }

    /// Upload a tensor's raw quantized bytes verbatim (no dequantization) and
    /// report its ggml type id, for kernels that dequantize in-register. This
    /// keeps projection weights at their native quantized footprint.
    fn load_quantized(&self, name: &str) -> Result<QuantWeight, GpuError> {
        let t = self
            .model
            .find(name)
            .ok_or_else(|| GpuError::Unknown(name.to_string()))?;
        let data = self
            .model
            .tensor_data(name)
            .map_err(|e| GpuError::Gguf(e.to_string()))?;
        let dev = DeviceBuf::new(data.len()).ok_or(GpuError::Oom)?;
        gpu::copy_h_to_d(&dev, data).map_err(GpuError::Cuda)?;
        Ok(QuantWeight {
            buf: dev,
            type_id: t.dtype.id() as i32,
        })
    }

    /// Repack interleaved IQ4_XS experts into expert-contiguous codes +
    /// 8-byte per-position headers on the device.
    fn repack_iq4xs(
        &self,
        raw: &[u8],
        npos: usize,
        nexp: usize,
    ) -> Result<(DeviceBuf, DeviceBuf), GpuError> {
        let dev_raw = DeviceBuf::new(raw.len()).ok_or(GpuError::Oom)?;
        gpu::copy_h_to_d(&dev_raw, raw).map_err(GpuError::Cuda)?;
        let codes = DeviceBuf::new(nexp * (npos / 2)).ok_or(GpuError::Oom)?;
        let headers = DeviceBuf::new(npos * 8).ok_or(GpuError::Oom)?;
        gpu::moe_repack_iq4xs(&dev_raw, &codes, &headers, npos as i32, nexp as i32)
            .map_err(GpuError::Cuda)?;
        Ok((codes, headers))
    }

    /// Repack interleaved Q4_K experts (16-byte headers).
    fn repack_q4k(
        &self,
        raw: &[u8],
        npos: usize,
        nexp: usize,
    ) -> Result<(DeviceBuf, DeviceBuf), GpuError> {
        let dev_raw = DeviceBuf::new(raw.len()).ok_or(GpuError::Oom)?;
        gpu::copy_h_to_d(&dev_raw, raw).map_err(GpuError::Cuda)?;
        let codes = DeviceBuf::new(nexp * (npos / 2)).ok_or(GpuError::Oom)?;
        let headers = DeviceBuf::new(npos * 16).ok_or(GpuError::Oom)?;
        gpu::moe_repack_q4k(&dev_raw, &codes, &headers, npos as i32, nexp as i32)
            .map_err(GpuError::Cuda)?;
        Ok((codes, headers))
    }

    /// Load one layer's routed-expert MoE quantization-resident (exact repack:
    /// expert-contiguous codes + headers, no f32 materialization).
    pub fn load_moe_layer_quantized(&self, idx: usize) -> Result<MoeQuantized, GpuError> {
        let hidden = self.cfg.hidden_size;
        let inter = self.cfg.moe_intermediate_size;
        let nexp = self.cfg.num_experts;
        let p = format!("blk.{idx}.");
        let npos_gate = hidden * inter;
        let npos_down = inter * hidden;
        let (gate_codes, gate_headers) = self.repack_iq4xs(
            &self.tensor_bytes(&format!("{p}ffn_gate_exps.weight"))?,
            npos_gate,
            nexp,
        )?;
        let (up_codes, up_headers) = self.repack_iq4xs(
            &self.tensor_bytes(&format!("{p}ffn_up_exps.weight"))?,
            npos_gate,
            nexp,
        )?;
        let (down_codes, down_headers) = self.repack_q4k(
            &self.tensor_bytes(&format!("{p}ffn_down_exps.weight"))?,
            npos_down,
            nexp,
        )?;
        Ok(MoeQuantized {
            gate_codes,
            gate_headers,
            up_codes,
            up_headers,
            down_codes,
            down_headers,
            hidden: hidden as i32,
            inter: inter as i32,
            num_experts: nexp as i32,
            npos_gate,
            npos_down,
        })
    }

    /// Quantization-resident MoE FFN (decode): routed experts via the fused
    /// dequant GEMM + the f32 shared expert. Mirrors `moe_forward`; the only
    /// difference is the routed gate/up/down weight source.
    pub fn moe_forward_quantized(
        &self,
        moe: &MoeQuantized,
        shared: &SharedGpu,
        x: &[f32],
        routed: &[(usize, f32)],
        out: &mut [f32],
    ) -> Result<(), GpuError> {
        let k = routed.len();
        let hidden = moe.hidden as usize;
        let inter = moe.inter as usize;
        let inter_s = shared.inter as usize;
        debug_assert_eq!(x.len(), hidden);
        debug_assert_eq!(out.len(), hidden);

        let mut x_rep = Vec::with_capacity(k * hidden * 2);
        for _ in 0..k {
            for &v in x {
                x_rep.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
            }
        }
        let dev_x = DeviceBuf::new(x_rep.len()).ok_or(GpuError::Oom)?;
        gpu::copy_h_to_d(&dev_x, &x_rep).map_err(GpuError::Cuda)?;

        let tasks: Vec<GemmTask> = routed
            .iter()
            .enumerate()
            .map(|(i, &(e, _))| GemmTask {
                expert: e as i32,
                row_start: i as i32,
                row_count: 1,
            })
            .collect();

        // Routed gate/up (IQ4_XS fused): [k, hidden] @ [hidden, inter].
        let dev_gate = DeviceBuf::new(k * inter * 2).ok_or(GpuError::Oom)?;
        gpu::moe_grouped_gemm_iq4xs(
            &moe.gate_codes,
            &moe.gate_headers,
            &dev_x,
            &dev_gate,
            &tasks,
            moe.hidden,
            moe.inter,
            moe.npos_gate as i32,
        )
        .map_err(GpuError::Cuda)?;
        let dev_up = DeviceBuf::new(k * inter * 2).ok_or(GpuError::Oom)?;
        gpu::moe_grouped_gemm_iq4xs(
            &moe.up_codes,
            &moe.up_headers,
            &dev_x,
            &dev_up,
            &tasks,
            moe.hidden,
            moe.inter,
            moe.npos_gate as i32,
        )
        .map_err(GpuError::Cuda)?;
        let dev_act = DeviceBuf::new(k * inter * 2).ok_or(GpuError::Oom)?;
        gpu::moe_silu_mul(&dev_gate, &dev_up, &dev_act, (k * inter) as i32)
            .map_err(GpuError::Cuda)?;

        // Shared expert (f32), one row.
        let one = [GemmTask {
            expert: 0,
            row_start: 0,
            row_count: 1,
        }];
        let dev_sgate = DeviceBuf::new(inter_s * 2).ok_or(GpuError::Oom)?;
        gpu::moe_grouped_gemm(
            &shared.gate,
            &dev_x,
            &dev_sgate,
            &one,
            moe.hidden,
            shared.inter,
        )
        .map_err(GpuError::Cuda)?;
        let dev_sup = DeviceBuf::new(inter_s * 2).ok_or(GpuError::Oom)?;
        gpu::moe_grouped_gemm(
            &shared.up,
            &dev_x,
            &dev_sup,
            &one,
            moe.hidden,
            shared.inter,
        )
        .map_err(GpuError::Cuda)?;
        let dev_sact = DeviceBuf::new(inter_s * 2).ok_or(GpuError::Oom)?;
        gpu::moe_silu_mul(&dev_sgate, &dev_sup, &dev_sact, inter_s as i32)
            .map_err(GpuError::Cuda)?;

        // Routed down (Q4_K fused): [k, inter] @ [inter, hidden].
        let dev_down = DeviceBuf::new(k * hidden * 2).ok_or(GpuError::Oom)?;
        gpu::moe_grouped_gemm_q4k(
            &moe.down_codes,
            &moe.down_headers,
            &dev_act,
            &dev_down,
            &tasks,
            moe.inter,
            moe.hidden,
            moe.npos_down as i32,
        )
        .map_err(GpuError::Cuda)?;
        let dev_sdown = DeviceBuf::new(hidden * 2).ok_or(GpuError::Oom)?;
        gpu::moe_grouped_gemm(
            &shared.down,
            &dev_sact,
            &dev_sdown,
            &one,
            shared.inter,
            moe.hidden,
        )
        .map_err(GpuError::Cuda)?;

        // Weighted accumulation: routed, then gated shared; added on host.
        let mut wbytes = Vec::with_capacity(k * 4);
        for &(_, w) in routed {
            wbytes.extend_from_slice(&w.to_le_bytes());
        }
        let dev_w = DeviceBuf::new(wbytes.len()).ok_or(GpuError::Oom)?;
        gpu::copy_h_to_d(&dev_w, &wbytes).map_err(GpuError::Cuda)?;
        let dev_acc_r = DeviceBuf::new(hidden * 2).ok_or(GpuError::Oom)?;
        gpu::moe_accum_weighted(&dev_down, &dev_w, &dev_acc_r, k as i32, moe.hidden)
            .map_err(GpuError::Cuda)?;

        let gate = sigmoid(dot(x, &shared.scalar));
        let dev_ws = DeviceBuf::new(4).ok_or(GpuError::Oom)?;
        gpu::copy_h_to_d(&dev_ws, &gate.to_le_bytes()).map_err(GpuError::Cuda)?;
        let dev_acc_s = DeviceBuf::new(hidden * 2).ok_or(GpuError::Oom)?;
        gpu::moe_accum_weighted(&dev_sdown, &dev_ws, &dev_acc_s, 1, moe.hidden)
            .map_err(GpuError::Cuda)?;

        let mut bytes_r = vec![0u8; hidden * 2];
        gpu::copy_d_to_h(&mut bytes_r, &dev_acc_r).map_err(GpuError::Cuda)?;
        let mut bytes_s = vec![0u8; hidden * 2];
        gpu::copy_d_to_h(&mut bytes_s, &dev_acc_s).map_err(GpuError::Cuda)?;
        for (h, (cr, cs)) in bytes_r.chunks(2).zip(bytes_s.chunks(2)).enumerate() {
            let fr = f32::from_bits((u16::from_le_bytes([cr[0], cr[1]]) as u32) << 16);
            let fs = f32::from_bits((u16::from_le_bytes([cs[0], cs[1]]) as u32) << 16);
            out[h] = fr + fs;
        }
        Ok(())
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

/// Quantization-resident routed-expert MoE weights (exact repack:
/// expert-contiguous codes + per-position headers; no f32 materialization).
pub struct MoeQuantized {
    gate_codes: DeviceBuf,
    gate_headers: DeviceBuf,
    up_codes: DeviceBuf,
    up_headers: DeviceBuf,
    down_codes: DeviceBuf,
    down_headers: DeviceBuf,
    pub hidden: i32,
    pub inter: i32,
    pub num_experts: i32,
    npos_gate: usize,
    npos_down: usize,
}

/// Truncate f32 to bf16 bits (round-toward-zero; matches the test refs).
fn f32_to_bf16_bits(f: f32) -> u16 {
    (f.to_bits() >> 16) as u16
}

/// VRAM-resident shared-expert weights for one layer (f32, GEMM
/// `[dim_in, dim_out]` order — no expert interleaving).
pub struct SharedGpu {
    /// `[hidden, inter]` f32.
    gate: DeviceBuf,
    /// `[hidden, inter]` f32.
    up: DeviceBuf,
    /// `[inter, hidden]` f32.
    down: DeviceBuf,
    /// Sigmoid-gate vector `[hidden]` (host copy; dotted per token).
    scalar: Vec<f32>,
    pub inter: i32,
}

/// VRAM-resident hyper-connection (gated residual) block for one sublayer
/// (f32; quantized GGUF tensors dequantized at load).
pub struct HcGpu {
    /// Grouped-RMSNorm weight `[hc_width]`.
    norm: DeviceBuf,
    /// Down projection `[lowrank, hc_width]`.
    down: DeviceBuf,
    /// Up projection `[hc_width, lowrank]`.
    up: DeviceBuf,
    /// Inject projection `[hc_count, hc_width]`.
    inject: DeviceBuf,
    pub hidden: usize,
    pub hc_count: usize,
    pub hc_width: usize,
    pub lowrank: usize,
}

/// Which GDN workspace buffer to read back (validation debugging).
#[derive(Clone, Copy)]
pub enum GdnBuf {
    /// Fused qkv|z projection output.
    QkvY,
    /// Post-conv SiLU output.
    ConvOut,
    /// Per-head sigmoid(beta).
    Beta,
    /// Per-head exp(decay).
    DExp,
    /// Post-recurrence gated core.
    Core,
    /// Output-projection result.
    OutY,
}

/// A projection weight resident in its native GGUF quantized format, plus the
/// ggml type id needed to decode it in-kernel (fused-dequant GEMV). Avoids
/// materializing f32: the bytes stay at their quantized footprint.
pub struct QuantWeight {
    pub buf: DeviceBuf,
    pub type_id: i32,
}

/// GDN layer weights: read-only after load, shared across all concurrent
/// requests. Projections are native-quantized [in, out]; conv/norm/gates f32.
pub struct GdnWeights {
    pub qkv_w: QuantWeight,
    pub ba_w: QuantWeight,
    pub conv_w: DeviceBuf,
    pub a_log: DeviceBuf,
    pub dt_bias: DeviceBuf,
    pub norm_w: DeviceBuf,
    pub out_w: QuantWeight,
    // Dimensions.
    pub hidden: usize,
    pub conv_dim: usize,
    pub value_dim: usize,
    pub num_v_heads: usize,
    pub k_head_dim: usize,
    pub v_head_dim: usize,
    pub key_dim: usize,
    pub kernel: usize,
    pub ratio: usize,
    pub qk_scale: f32,
    pub eps: f32,
}

/// GDN per-request state: the persistent conv history + recurrent matrix, plus
/// scratch workspaces. One of these per concurrent request; never shared.
pub struct GdnState {
    /// Conv history `[conv_dim * (kernel-1)]`, shifted each step.
    pub conv_hist: DeviceBuf,
    /// Recurrent state `[num_v_heads, k_head_dim, v_head_dim]`.
    pub recurrent: DeviceBuf,
    // Scratch workspaces (per-request).
    pub dev_x: DeviceBuf,
    pub qkv_y: DeviceBuf,
    pub ba_y: DeviceBuf,
    pub conv_out: DeviceBuf,
    pub beta: DeviceBuf,
    pub d_exp: DeviceBuf,
    pub core: DeviceBuf,
    pub out_y: DeviceBuf,
}

impl GdnWeights {
    /// Allocate fresh zeroed per-request state for this layer.
    pub fn alloc_state(&self) -> Result<GdnState, GpuError> {
        let conv_hist =
            DeviceBuf::new(self.conv_dim * (self.kernel - 1) * 4).ok_or(GpuError::Oom)?;
        gpu::memset_f32(&conv_hist, (self.conv_dim * (self.kernel - 1)) as i64)
            .map_err(GpuError::Cuda)?;
        let recurrent = DeviceBuf::new(
            self.num_v_heads * self.k_head_dim * self.v_head_dim * 4,
        )
        .ok_or(GpuError::Oom)?;
        gpu::memset_f32(&recurrent, (self.num_v_heads * self.k_head_dim * self.v_head_dim) as i64)
            .map_err(GpuError::Cuda)?;
        let ws = |n: usize| -> Result<DeviceBuf, GpuError> {
            DeviceBuf::new(n * 4).ok_or(GpuError::Oom)
        };
        Ok(GdnState {
            conv_hist,
            recurrent,
            dev_x: ws(self.hidden)?,
            qkv_y: ws(self.conv_dim + self.value_dim)?,
            ba_y: ws(2 * self.num_v_heads)?,
            conv_out: ws(self.conv_dim)?,
            beta: ws(self.num_v_heads)?,
            d_exp: ws(self.num_v_heads)?,
            core: ws(self.value_dim)?,
            out_y: ws(self.hidden)?,
        })
    }
}

/// QSA layer weights: read-only after load, shared across all concurrent
/// requests. q/k/v/o projections are native-quantized [in, out]; the indexer
/// projections (BF16) and norms stay f32.
pub struct QsaWeights {
    wq: QuantWeight,
    wk: QuantWeight,
    wv: QuantWeight,
    wo: QuantWeight,
    wiq: DeviceBuf,
    wik: DeviceBuf,
    q_norm: DeviceBuf,
    k_norm: DeviceBuf,
    iq_norm: DeviceBuf,
    ik_norm: DeviceBuf,
    inv_freq: DeviceBuf,
    // Dimensions / scalars.
    hidden: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    q_dim: usize,
    kv_dim: usize,
    idx_heads: usize,
    idx_dim: usize,
    idx_q_dim: usize,
    rope_half: usize,
    group_size: usize,
    group_budget: usize,
    cache_cap: usize,
    max_selected: usize,
    idx_scale: f32,
    attn_scale: f32,
    eps: f32,
}

/// QSA per-request state: the KV/indexer caches (grown as the sequence does),
/// the decode position, and scratch workspaces. One per concurrent request.
pub struct QsaState {
    k_cache: DeviceBuf,
    v_cache: DeviceBuf,
    compressed: DeviceBuf,
    tail_buf: DeviceBuf,
    /// Decode position (host-side mirror of the cache length).
    pos: usize,
    // Workspaces.
    dev_x: DeviceBuf,
    qg: DeviceBuf,
    k_buf: DeviceBuf,
    v_buf: DeviceBuf,
    qi: DeviceBuf,
    ki: DeviceBuf,
    q_normed: DeviceBuf,
    k_normed: DeviceBuf,
    qi_normed: DeviceBuf,
    scores: DeviceBuf,
    selected: DeviceBuf,
    sel_count: DeviceBuf,
    gated: DeviceBuf,
    out_y: DeviceBuf,
}

impl QsaWeights {
    /// Allocate fresh per-request KV/indexer caches + workspaces.
    pub fn alloc_state(&self) -> Result<QsaState, GpuError> {
        let cap_groups = self.cache_cap / self.group_size + 2;
        let k_cache =
            DeviceBuf::new(self.cache_cap * self.kv_dim * 4).ok_or(GpuError::Oom)?;
        let v_cache =
            DeviceBuf::new(self.cache_cap * self.kv_dim * 4).ok_or(GpuError::Oom)?;
        let compressed =
            DeviceBuf::new(cap_groups * self.idx_dim * 4).ok_or(GpuError::Oom)?;
        let tail_buf =
            DeviceBuf::new(self.group_size * self.idx_dim * 4).ok_or(GpuError::Oom)?;
        let ws = |n: usize| -> Result<DeviceBuf, GpuError> {
            DeviceBuf::new(n * 4).ok_or(GpuError::Oom)
        };
        Ok(QsaState {
            k_cache,
            v_cache,
            compressed,
            tail_buf,
            pos: 0,
            dev_x: ws(self.hidden)?,
            qg: ws(self.q_dim * 2)?,
            k_buf: ws(self.kv_dim)?,
            v_buf: ws(self.kv_dim)?,
            qi: ws(self.idx_q_dim)?,
            ki: ws(self.idx_dim)?,
            q_normed: ws(self.q_dim)?,
            k_normed: ws(self.kv_dim)?,
            qi_normed: ws(self.idx_q_dim)?,
            scores: ws(cap_groups)?,
            gated: ws(self.q_dim)?,
            out_y: ws(self.hidden)?,
            selected: DeviceBuf::new(self.max_selected * 4).ok_or(GpuError::Oom)?,
            sel_count: DeviceBuf::new(4).ok_or(GpuError::Oom)?,
        })
    }
}

/// Per-layer token mixer weights: Gated DeltaNet or Qwen Sparse Attention.
pub enum MixerWeights {
    Gdn(GdnWeights),
    Qsa(QsaWeights),
}

/// Per-layer token mixer state (one per concurrent request).
pub enum MixerState {
    Gdn(GdnState),
    Qsa(QsaState),
}

/// All read-only weights for one decoder layer, shared across requests.
pub struct LayerWeights {
    pub hc_attn: HcGpu,
    pub hc_ffn: HcGpu,
    pub mixer: MixerWeights,
    pub moe: MoeQuantized,
    pub shared: SharedGpu,
    /// Router weights `[num_experts, hidden]` (host; routing is host-side).
    pub router: Vec<f32>,
    pub hidden: usize,
    pub hc_count: usize,
    pub top_k: usize,
}

/// Per-request mutable state for one decoder layer.
pub struct LayerState {
    pub mixer: MixerState,
}

impl LayerWeights {
    /// Allocate fresh per-request state for this layer.
    pub fn alloc_state(&self) -> Result<LayerState, GpuError> {
        let mixer = match &self.mixer {
            MixerWeights::Gdn(w) => MixerState::Gdn(w.alloc_state()?),
            MixerWeights::Qsa(w) => MixerState::Qsa(w.alloc_state()?),
        };
        Ok(LayerState { mixer })
    }
}

/// `stream[g*hidden + h] += out[h] * inject[g]` (mirrors layer.rs).
pub fn inject_streams(
    stream: &mut [f32],
    out: &[f32],
    inject: &[f32],
    hidden: usize,
    hc_count: usize,
) {
    for g in 0..hc_count {
        for h in 0..hidden {
            stream[g * hidden + h] += out[h] * inject[g];
        }
    }
}

/// Host-side MoE routing: softmax over router logits, top-k, renormalized.
/// Mirrors `engine_forward::qwen4::moe::route` exactly (same dot, softmax,
/// stable descending sort, renormalization) so GPU and CPU select alike.
pub fn route_router(
    router: &[f32],
    hidden: usize,
    x: &[f32],
    top_k: usize,
) -> Vec<(usize, f32)> {
    let num_experts = router.len() / hidden;
    let mut probs = vec![0.0f32; num_experts];
    let mut max_logit = f32::NEG_INFINITY;
    for e in 0..num_experts {
        let row = &router[e * hidden..(e + 1) * hidden];
        let d: f32 = row.iter().zip(x).map(|(&a, &b)| a * b).sum();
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
    let k = top_k.min(num_experts);
    let mut order: Vec<usize> = (0..num_experts).collect();
    order.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]));
    let total: f32 = order[..k].iter().map(|&i| probs[i]).sum();
    order[..k]
        .iter()
        .map(|&i| (i, probs[i] / total))
        .collect()
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(&x, &y)| x * y).sum()
}

fn sigmoid(v: f32) -> f32 {
    1.0 / (1.0 + (-v).exp())
}

/// A fully-assembled GPU model: the read-only weights (embedding, native-
/// quantized LM head, final hyper-connection mixer, and all decoder layers),
/// shared across concurrent requests. Per-request mutable state (KV caches,
/// recurrent state, workspaces, residual stream) lives in [`RequestState`],
/// allocated via [`GpuModel::new_request`]. Mirrors `engine_forward::
/// Qwen4Model`, but every layer stays quantization-resident in VRAM.
pub struct GpuModel {
    runner: GpuRunner,
    /// `[hidden, vocab]` f32 embedding table, kept in HOST memory (like
    /// seppia's `--embed-host`): a per-token gather, not a matmul, so it costs
    /// no VRAM.
    embed: Vec<f32>,
    /// Native-quantized `[hidden, vocab]` LM head.
    head: QuantWeight,
    /// Final hyper-connection mixer (mix-only; no inject).
    out_hc: HcGpu,
    /// Read-only decoder-layer weights, shared across all requests.
    layers: Vec<LayerWeights>,
    hidden: usize,
    vocab: usize,
    hc_width: usize,
    hc_count: usize,
}

/// Per-request mutable state for one concurrent generation: the residual stream
/// plus each layer's KV/recurrent caches and workspaces. One per connection;
/// allocated via [`GpuModel::new_request`]. The model weights stay shared.
pub struct RequestState {
    layers: Vec<LayerState>,
    /// Hyper-connection residual stream `[hc_width]`.
    stream: Vec<f32>,
}

impl GpuModel {
    /// Assemble the model weights: embedding, head, final mixer, and the first
    /// `num_layers` decoder layers, all resident in VRAM and shared read-only
    /// across requests.
    pub fn new(runner: GpuRunner, num_layers: usize) -> Result<Self, GpuError> {
        let hidden = runner.cfg.hidden_size;
        let embd = runner
            .model
            .find("token_embd.weight")
            .ok_or_else(|| GpuError::Unknown("token_embd.weight".into()))?;
        let vocab = embd.dims[embd.dims.len() - 1] as usize;
        let embed = runner.dequant_tensor("token_embd.weight", hidden * vocab)?;
        let head = runner.load_quantized("output.weight")?;
        let out_hc = runner.load_out_hc()?;
        let hc_width = runner.cfg.hc_width();
        let hc_count = runner.cfg.hc_count;
        let mut layers = Vec::with_capacity(num_layers);
        for i in 0..num_layers {
            layers.push(runner.load_layer_weights(i)?);
        }
        Ok(Self {
            runner,
            embed,
            head,
            out_hc,
            layers,
            hidden,
            vocab,
            hc_width,
            hc_count,
        })
    }

    /// Allocate fresh per-request state (KV caches, recurrent state,
    /// workspaces, zeroed residual stream) for one concurrent generation.
    pub fn new_request(&self) -> Result<RequestState, GpuError> {
        let mut layers = Vec::with_capacity(self.layers.len());
        for lw in &self.layers {
            layers.push(lw.alloc_state()?);
        }
        Ok(RequestState {
            layers,
            stream: vec![0.0f32; self.hc_width],
        })
    }

    /// Decode one token from `state`, returning next-token logits `[vocab]`.
    /// Weights are shared (`&self`); all mutation is in `state`, so multiple
    /// requests can decode concurrently on separate threads/streams. Mirrors
    /// `Qwen4Model::decode_step`: embedding gather -> hc residual broadcast ->
    /// decoder layers -> final mixer -> LM head.
    pub fn decode_step(
        &self,
        state: &mut RequestState,
        token: u32,
    ) -> Result<Vec<f32>, GpuError> {
        let hidden = self.hidden;
        let vocab = self.vocab;

        // 1. Embedding gather (host-resident table) -> emb[hidden].
        let mut emb = vec![0.0f32; hidden];
        for h in 0..hidden {
            emb[h] = self.embed[h * vocab + token as usize];
        }

        // 2. Broadcast to the hyper-connection residual stream.
        for g in 0..self.hc_count {
            state.stream[g * hidden..(g + 1) * hidden].copy_from_slice(&emb);
        }

        // 3. Decoder layers (attention + FFN sublayers, in place). Weights are
        // shared (`&self`); all mutation is in `state`.
        for i in 0..self.layers.len() {
            self.runner
                .layer_forward(&self.layers[i], &mut state.layers[i], &mut state.stream)?;
        }

        // 4. Final mixer -> hidden (inject output unused; out_hc has none).
        let mut final_hidden = vec![0.0f32; hidden];
        let mut ignored = vec![0.0f32; self.hc_count];
        self.runner
            .hc_mix(&self.out_hc, &state.stream, &mut final_hidden, &mut ignored)?;

        // 5. LM head -> logits[vocab].
        let dev_h = upload_f32(&final_hidden)?;
        let dev_logits = DeviceBuf::new(vocab * 4).ok_or(GpuError::Oom)?;
        gpu::gemv_inout_q(
            self.head.type_id,
            &self.head.buf,
            &dev_h,
            &dev_logits,
            hidden as i32,
            vocab as i32,
            1,
        )
        .map_err(GpuError::Cuda)?;
        let mut logits = vec![0.0f32; vocab];
        download_f32(&dev_logits, &mut logits)?;
        Ok(logits)
    }
}

/// Upload a host f32 slice as a fresh device buffer.
fn upload_f32(v: &[f32]) -> Result<DeviceBuf, GpuError> {
    let mut bytes = Vec::with_capacity(v.len() * 4);
    for &x in v {
        bytes.extend_from_slice(&x.to_le_bytes());
    }
    let dev = DeviceBuf::new(bytes.len()).ok_or(GpuError::Oom)?;
    gpu::copy_h_to_d(&dev, &bytes).map_err(GpuError::Cuda)?;
    Ok(dev)
}

/// Copy a device f32 buffer into a host slice (little-endian).
fn download_f32(dev: &DeviceBuf, out: &mut [f32]) -> Result<(), GpuError> {
    let mut bytes = vec![0u8; out.len() * 4];
    gpu::copy_d_to_h(&mut bytes, dev).map_err(GpuError::Cuda)?;
    for (i, c) in bytes.chunks(4).enumerate() {
        out[i] = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
    }
    Ok(())
}