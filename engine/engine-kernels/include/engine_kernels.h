/* CUDA kernel library entry points (engine/SPEC.md section 9). */
#ifndef ENGINE_KERNELS_H
#define ENGINE_KERNELS_H

#include <stddef.h>
#include <stdint.h>

/* Status codes (mirrored by engine-ffi's Rust constants). */
#define ENGINE_OK 0
#define ENGINE_UNSUPPORTED (-1)
#define ENGINE_OOM (-2)
#define ENGINE_BAD_ARG (-3)

#ifdef __cplusplus
extern "C" {
#endif

int engine_kernels_version(void);

/* Wave G0: host entry points (ek_ = engine-kernels namespace; the engine_*
 * names belong to the Rust provider surface in engine-ffi). */
int ek_device_count(void);
int ek_smoke(int *out);
unsigned long long ek_mem_alloc(unsigned long long bytes);
void ek_mem_free(unsigned long long p);

/* Wave G1: fused dequant + GEMV. `type_id` is the GGUF ggml type id.
 * w/x/y/out are device pointers unless noted. ek_gemv computes y[out_dim]
 * = W[out_dim, in_dim] * x[in_dim] with W quantized (row-major, one
 * quant-block run per in_dim row). ek_dequant writes numel f32 to `out`.
 * ek_copy_* move raw bytes across the host/device boundary. */
int ek_gemv(int type_id, const void *w, const float *x, float *y, int out_dim,
            int in_dim);
/* Fused-dequant GEMV in the GGUF projection layout: y[o] = sum_i
 * dequant(W)[i, o] * x[i], W quantized [in_dim, out_dim] row-major (blocks
 * along the contiguous out dim). type_id is the ggml type (8=Q8_0, 13=Q5_K,
 * 14=Q6_K). isplit splits the input dim across CTAs (atomic accumulate; zero
 * y first). Bit-identical to dequant-then-GEMV. */
int ek_gemv_inout_q(int type_id, const void *w, const float *x, float *y,
                    int in_dim, int out_dim, int isplit);
int ek_dequant(int type_id, const void *w, float *out, long long numel);
int ek_copy_h_to_d(void *dst, const void *h, size_t bytes);
int ek_copy_d_to_h(void *dst, const void *src, size_t bytes);
/* Synchronize the calling thread's stream (kernels launch async on it; the
 * copy entry points above already sync, so this is only needed to force a
 * drain, e.g. before tearing down or between graph replays). */
int ek_sync(void);

/* Wave G2: MoE (expert-contiguous transpose + grouped GEMM).
 * ek_moe_transpose: dequantize expert-interleaved quantized weights
 * [dim_in, dim_out, num_experts] into expert-contiguous f32
 * [num_experts, dim_in, dim_out] (one-time at load). ek_moe_grouped_gemm:
 * batched GEMM over routed tokens per expert using contiguous f32 weights
 * and bf16 activations (mirrors seppia's bf16 dequant MMA path, but only
 * routed experts' bytes are read). x/y are bf16 (passed as void* for the
 * C ABI); tasks is an array of GemmTask on device. */
int ek_moe_transpose(int type_id, const void *quant_w, float *f32_w,
                     int dim_in, int dim_out, int num_experts);
int ek_moe_grouped_gemm(const float *w_contig, const void *x, void *y,
                        const void *tasks, int num_tasks,
                        int dim_in, int dim_out);
/* MoE FFN decode helpers (bf16 in/out). silu_mul: act = silu(gate)*up over
 * `count` elements. accum_weighted: out[o] = sum_s weights[s]*src[s*hidden+o]
 * (reduces routed experts' down-projections into the residual). */
int ek_moe_silu_mul(const void *gate, const void *up, void *act, int count);
int ek_moe_accum_weighted(const void *src, const float *weights, void *out,
                          int slots, int hidden);

/* Wave G3: hyper-connection (gated residual) mix, decode path. All-f32;
 * ek_hc_norm_down computes the grouped RMSNorm (into `normed_out`), the
 * low-rank gate (`low_out` = silu(down @ normed / hc_count)) and the
 * per-stream inject scales (`inject_out` = 2*sigmoid(inject @ normed /
 * hc_count)). ek_hc_up_mix computes the sublayer input
 * (`mixed_out` = mean_g sigmoid(up @ low) * normed). Weights are
 * [lowrank, hc_width] / [hc_width, lowrank] / [hc_count, hc_width]
 * row-major. */
int ek_hc_norm_down(const float *x, const float *norm_w, const float *down_w,
                    const float *inject_w, float *normed_out, float *low_out,
                    float *inject_out, int hidden, int hc_count, int lowrank,
                    float eps, int nblocks);
int ek_hc_up_mix(const float *normed, const float *low, const float *up_w,
                 float *mixed_out, int hidden, int hc_count, int lowrank);

/* Wave G3: Gated DeltaNet decode. ek_gemv_inout computes y[o] = sum_i
 * W[i, o] * x[i] with W f32 [in_dim, out_dim] row-major (the GGUF
 * projection layout); isplit > 1 splits the input dim across CTAs with
 * atomic accumulation (caller must zero y first, e.g. via ek_memset_f32).
 * ek_gdn_conv: causal depthwise conv + SiLU over [q|k|v] with per-channel
 * history, plus per-head beta / exp(decay) gates. ek_gdn_recur: per value
 * head, the delta-rule state update + gated RMS norm into `core_out`. */
int ek_gemv_inout(const float *w, const float *x, float *y, int in_dim,
                  int out_dim, int isplit);
int ek_gdn_conv(const float *qkv, const float *conv_w, float *hist,
                float *conv_out, const float *ba, const float *a_log,
                const float *dt_bias, float *beta_out, float *d_exp_out,
                int conv_dim, int kernel, int num_v_heads);
int ek_gdn_recur(const float *conv_out, const float *beta,
                 const float *d_exp, const float *norm_w, const float *qkv,
                 float *state, float *core_out, int z_offset, int key_dim,
                 int num_v_heads, int k_head_dim, int v_head_dim, int ratio,
                 float qk_scale, float eps);
int ek_memset_f32(float *ptr, long long count);

/* Wave G3: Qwen Sparse Attention (QSA) decode. Five kernels mirror
 * engine-forward's qsa decode_step; projections use ek_gemv_inout.
 * ek_qsa_norm_rope: per-head RMSNorm(1+w) + partial RoPE on q/k/indexer-q.
 * ek_qsa_cache_idx: append normed k / raw v to the KV cache at `pos`;
 *   complete (mean->norm->rope) or park the indexer key.
 * ek_qsa_score: score each compressed indexer group.
 * ek_qsa_select: stable top-budget groups + tail -> selected positions.
 * ek_qsa_attend: GQA softmax over selected positions + sigmoid gate. */
int ek_qsa_norm_rope(const float *qg, const float *k_buf, const float *qi,
                     const float *q_norm_w, const float *k_norm_w,
                     const float *iq_norm_w, const float *inv_freq, int pos,
                     float *q_out, float *k_out, float *qi_out, int heads,
                     int kv_heads, int idx_heads, int head_dim, int idx_dim,
                     int rope_half, float eps);
int ek_qsa_cache_idx(const float *k_normed, const float *v_buf,
                     const float *ki, const float *ik_norm_w,
                     const float *inv_freq, float *k_cache, float *v_cache,
                     float *compressed, float *tail_buf, int pos,
                     int group_size, int kv_dim, int idx_dim, int rope_half,
                     float eps);
int ek_qsa_score(const float *qi_normed, const float *compressed,
                 float *scores, int n_groups, int idx_heads, int idx_dim,
                 float idx_scale);
int ek_qsa_select(const float *scores, int n_groups, int group_budget,
                  int group_size, int pos, int *selected, int *count_out);
int ek_qsa_attend(const float *q_normed, const float *qg,
                  const float *k_cache, const float *v_cache,
                  const int *selected, const int *count_ptr, float *gated_out,
                  int heads, int kv_heads, int head_dim, int kv_dim, float scale,
                  int max_selected);

/* Wave G3: embedding lookup. `embed` is [hidden, vocab] f32 row-major;
 * writes the token's embedding column to `out` [hidden]. */
int ek_embed_gather(const float *embed, int vocab, int token, float *out,
                    int hidden);

/* Wave G3 (path A): exact-repack fused-dequant MoE grouped GEMM.
 * ek_moe_repack_iq4xs: interleaved IQ4_XS experts ([npos * 136] raw, one block
 * per (hidden,inter) position across all experts) -> expert-contiguous
 * codes[num_experts * npos] (unpacked 4-bit) + headers[npos * 8].
 * ek_moe_grouped_gemm_iq4xs: grouped GEMM dequantizing on the fly from codes +
 * headers; bit-identical to ek_moe_transpose + ek_moe_grouped_gemm. */
int ek_moe_repack_iq4xs(const uint8_t *raw, uint8_t *codes, uint8_t *headers,
                        int npos, int num_experts);
int ek_moe_grouped_gemm_iq4xs(const uint8_t *codes, const uint8_t *headers,
                              const void *x, void *y, const void *tasks,
                              int num_tasks, int dim_in, int dim_out, int npos);
/* Q4_K (down-projection) analogues: 144-byte blocks, 16-byte headers. */
int ek_moe_repack_q4k(const uint8_t *raw, uint8_t *codes, uint8_t *headers,
                      int npos, int num_experts);
int ek_moe_grouped_gemm_q4k(const uint8_t *codes, const uint8_t *headers,
                            const void *x, void *y, const void *tasks,
                            int num_tasks, int dim_in, int dim_out, int npos);

#ifdef __cplusplus
}
#endif

#endif /* ENGINE_KERNELS_H */
