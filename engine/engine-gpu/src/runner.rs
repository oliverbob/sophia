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

    /// Load one Gated DeltaNet mixer (layer `idx`) with fresh zeroed state.
    pub fn load_gdn(&self, idx: usize) -> Result<GdnLayer, GpuError> {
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

        // Projections: raw GGUF layout is [in, out], matching the kernels.
        let qkv_w = self.upload_f32(&self.dequant_tensor(
            &format!("{p}attn_qkv_gate.weight"),
            hidden * (conv_dim + value_dim),
        )?)?;
        let ba_w = self.upload_f32(&self.dequant_tensor(
            &format!("{p}ssm_beta_alpha.weight"),
            hidden * 2 * num_v_heads,
        )?)?;
        let out_w = self.upload_f32(&self.dequant_tensor(
            &format!("{p}ssm_out.weight"),
            value_dim * hidden,
        )?)?;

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

        // Zeroed state + workspaces.
        let conv_hist = DeviceBuf::new(conv_dim * (kernel - 1) * 4).ok_or(GpuError::Oom)?;
        gpu::memset_f32(&conv_hist, (conv_dim * (kernel - 1)) as i64)
            .map_err(GpuError::Cuda)?;
        let recurrent =
            DeviceBuf::new(num_v_heads * k_head_dim * v_head_dim * 4).ok_or(GpuError::Oom)?;
        gpu::memset_f32(&recurrent, (num_v_heads * k_head_dim * v_head_dim) as i64)
            .map_err(GpuError::Cuda)?;

        let ws = |n: usize| -> Result<DeviceBuf, GpuError> {
            DeviceBuf::new(n * 4).ok_or(GpuError::Oom)
        };
        let dev_x = ws(hidden)?;
        let qkv_y = ws(conv_dim + value_dim)?;
        let ba_y = ws(2 * num_v_heads)?;
        let conv_out = ws(conv_dim)?;
        let beta = ws(num_v_heads)?;
        let d_exp = ws(num_v_heads)?;
        let core = ws(value_dim)?;
        let out_y = ws(hidden)?;

        Ok(GdnLayer {
            qkv_w,
            ba_w,
            conv_w,
            a_log,
            dt_bias,
            norm_w,
            out_w,
            conv_hist,
            recurrent,
            dev_x,
            qkv_y,
            ba_y,
            conv_out,
            beta,
            d_exp,
            core,
            out_y,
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
    pub fn gdn_step(&self, g: &mut GdnLayer, x: &[f32], out: &mut [f32]) -> Result<(), GpuError> {
        debug_assert_eq!(x.len(), g.hidden);
        debug_assert_eq!(out.len(), g.hidden);

        let mut xbytes = Vec::with_capacity(g.hidden * 4);
        for &v in x {
            xbytes.extend_from_slice(&v.to_le_bytes());
        }
        gpu::copy_h_to_d(&g.dev_x, &xbytes).map_err(GpuError::Cuda)?;

        // Fused qkv|z projection (input-split: zero y first).
        gpu::memset_f32(&g.qkv_y, (g.conv_dim + g.value_dim) as i64)
            .map_err(GpuError::Cuda)?;
        gpu::gemv_inout(
            &g.qkv_w,
            &g.dev_x,
            &g.qkv_y,
            g.hidden as i32,
            (g.conv_dim + g.value_dim) as i32,
            4,
        )
        .map_err(GpuError::Cuda)?;
        // beta|alpha projection.
        gpu::gemv_inout(
            &g.ba_w,
            &g.dev_x,
            &g.ba_y,
            g.hidden as i32,
            (2 * g.num_v_heads) as i32,
            1,
        )
        .map_err(GpuError::Cuda)?;
        // Conv + SiLU + history shift; head gates.
        gpu::gdn_conv(
            &g.qkv_y,
            &g.conv_w,
            &g.conv_hist,
            &g.conv_out,
            &g.ba_y,
            &g.a_log,
            &g.dt_bias,
            &g.beta,
            &g.d_exp,
            g.conv_dim as i32,
            g.kernel as i32,
            g.num_v_heads as i32,
        )
        .map_err(GpuError::Cuda)?;
        // Recurrence + gated RMS norm.
        gpu::gdn_recur(
            &g.conv_out,
            &g.beta,
            &g.d_exp,
            &g.norm_w,
            &g.qkv_y,
            &g.recurrent,
            &g.core,
            g.conv_dim as i32,
            g.key_dim as i32,
            g.num_v_heads as i32,
            g.k_head_dim as i32,
            g.v_head_dim as i32,
            g.ratio as i32,
            g.qk_scale,
            g.eps,
        )
        .map_err(GpuError::Cuda)?;
        // Output projection (input-split: zero y first).
        gpu::memset_f32(&g.out_y, g.hidden as i64).map_err(GpuError::Cuda)?;
        gpu::gemv_inout(
            &g.out_w,
            &g.core,
            &g.out_y,
            g.value_dim as i32,
            g.hidden as i32,
            8,
        )
        .map_err(GpuError::Cuda)?;

        let mut obytes = vec![0u8; g.hidden * 4];
        gpu::copy_d_to_h(&mut obytes, &g.out_y).map_err(GpuError::Cuda)?;
        for (h, chunk) in obytes.chunks(4).enumerate() {
            out[h] = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        Ok(())
    }

    /// Copy a device workspace buffer to the host (validation debugging).
    pub fn gdn_read(&self, g: &GdnLayer, which: GdnBuf, out: &mut [f32]) {
        let buf = match which {
            GdnBuf::QkvY => &g.qkv_y,
            GdnBuf::ConvOut => &g.conv_out,
            GdnBuf::Beta => &g.beta,
            GdnBuf::DExp => &g.d_exp,
            GdnBuf::Core => &g.core,
            GdnBuf::OutY => &g.out_y,
        };
        let mut bytes = vec![0u8; out.len() * 4];
        engine_ffi::gpu::copy_d_to_h(&mut bytes, buf).expect("copy_d_to_h");
        for (i, chunk) in bytes.chunks(4).enumerate() {
            out[i] = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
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

/// One Gated DeltaNet layer: weights, persistent recurrent state, and
/// per-step workspaces (all VRAM-resident). Fields are public for
/// validation debugging; orchestration should go through `gdn_step`.
pub struct GdnLayer {
    // Weights (f32, `[in, out]` projection layout except conv).
    pub qkv_w: DeviceBuf,
    pub ba_w: DeviceBuf,
    pub conv_w: DeviceBuf,
    pub a_log: DeviceBuf,
    pub dt_bias: DeviceBuf,
    pub norm_w: DeviceBuf,
    pub out_w: DeviceBuf,
    // Persistent state.
    pub conv_hist: DeviceBuf,
    pub recurrent: DeviceBuf,
    // Workspaces.
    pub dev_x: DeviceBuf,
    pub qkv_y: DeviceBuf,
    pub ba_y: DeviceBuf,
    pub conv_out: DeviceBuf,
    pub beta: DeviceBuf,
    pub d_exp: DeviceBuf,
    pub core: DeviceBuf,
    pub out_y: DeviceBuf,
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

fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(&x, &y)| x * y).sum()
}

fn sigmoid(v: f32) -> f32 {
    1.0 / (1.0 + (-v).exp())
}