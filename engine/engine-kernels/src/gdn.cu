/* Gated DeltaNet (GDN) decode kernels.
 *
 * Three entry points per token:
 *   ek_gemv_inout:  y[o] = sum_i W[i, o] * x[i], W f32 [in_dim, out_dim]
 *                   row-major (the GGUF projection layout). One thread per
 *                   output; optionally split the input dim across CTAs
 *                   (atomic accumulation — caller must zero y first) for
 *                   bandwidth on wide projections.
 *   ek_gdn_conv:    causal depthwise conv + SiLU over [q|k|v] with the
 *                   per-channel history state, plus the per-head beta and
 *                   exp(decay) gate precompute.
 *   ek_gdn_recur:   per value head: decay state, kv_mem = k^T S,
 *                   delta = (v - kv_mem) * beta, S += k (x) delta,
 *                   out = q^T S, then gated RMS norm (z gate) into core.
 *
 * Math mirrors engine-forward's qwen4::deltanet (public Qwen4 spec).
 */

#include "engine_kernels.h"
#include "stream.cuh"
#include <cuda_runtime.h>

namespace {

/* ---- [in, out] f32 GEMV ---- */

__global__ void gemv_inout_kernel(const float* __restrict__ w,
                                  const float* __restrict__ x,
                                  float* __restrict__ y, int in_dim,
                                  int out_dim, int isplit) {
    const int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= out_dim) return;
    const int chunk = (in_dim + isplit - 1) / isplit;
    const int i0 = blockIdx.y * chunk;
    const int i_end = min(i0 + chunk, in_dim);
    float acc = 0.0f;
    for (int i = i0; i < i_end; ++i) {
        acc += w[static_cast<size_t>(i) * out_dim + o] * x[i];
    }
    if (isplit == 1) {
        y[o] = acc;
    } else {
        atomicAdd(&y[o], acc);
    }
}

/* ---- conv + gate precompute ---- */

__global__ void gdn_conv_kernel(
    const float* __restrict__ qkv,      /* [conv_dim] (first cols of gemv y) */
    const float* __restrict__ conv_w,   /* [conv_dim, kernel] */
    float* __restrict__ hist,           /* [conv_dim * (kernel-1)], shifted */
    float* __restrict__ conv_out,       /* [conv_dim] */
    const float* __restrict__ ba,       /* [2 * num_v_heads] */
    const float* __restrict__ a_log,    /* [num_v_heads] */
    const float* __restrict__ dt_bias,  /* [num_v_heads] */
    float* __restrict__ beta_out,       /* [num_v_heads] */
    float* __restrict__ d_exp_out,      /* [num_v_heads] */
    int conv_dim, int kernel, int num_v_heads) {
    const int hist_len = kernel - 1;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < conv_dim) {
        const float* wrow = conv_w + static_cast<size_t>(c) * kernel;
        float* hrow = hist + static_cast<size_t>(c) * hist_len;
        float acc = qkv[c] * wrow[hist_len];
        for (int t = 0; t < hist_len; ++t) acc += hrow[t] * wrow[t];
        conv_out[c] = acc / (1.0f + expf(-acc)); /* silu */
        for (int t = 0; t < hist_len - 1; ++t) hrow[t] = hrow[t + 1];
        hrow[hist_len - 1] = qkv[c];
    }
    /* Head gates fit in one block's threads (num_v_heads <= blockDim.x). */
    if (blockIdx.x == 0 && threadIdx.x < num_v_heads) {
        const int h = threadIdx.x;
        beta_out[h] = 1.0f / (1.0f + expf(-ba[h]));
        const float a = ba[num_v_heads + h] + dt_bias[h];
        const float sp = (a > 20.0f) ? a : logf(1.0f + expf(a));
        d_exp_out[h] = expf(-expf(a_log[h]) * sp);
    }
}

/* ---- recurrence ----
 *
 * One CTA per value head; blockDim.x == chunks * v_head_dim (chunks = 2 for
 * Qwen4). Thread (v, half) owns state column v over k-range
 * [half * k_head_dim / chunks, ...). Pass 1 decays the state and reduces
 * kv_mem partials; pass 2 applies the outer-product update and reduces q^T S
 * partials; the gated RMS norm finishes in-CTA.
 */

__device__ float block_sum_bcast(float v, float* red) {
    __syncthreads(); /* safe to reuse the scratch across calls */
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    const int wid = threadIdx.x >> 5;
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    v = (threadIdx.x < static_cast<int>(blockDim.x >> 5)) ? red[threadIdx.x] : 0.0f;
    if (wid == 0) {
        for (int off = 16; off > 0; off >>= 1)
            v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (threadIdx.x == 0) red[0] = v;
    }
    __syncthreads();
    return red[0];
}

__global__ void gdn_recur_kernel(
    const float* __restrict__ conv_out, /* [2*key_dim + value_dim] */
    const float* __restrict__ beta,    /* [num_v_heads] */
    const float* __restrict__ d_exp,   /* [num_v_heads] */
    const float* __restrict__ norm_w,  /* [v_head_dim] */
    const float* __restrict__ qkv,     /* fused [qkv | z] gemv output */
    float* __restrict__ state,         /* [num_v_heads * k_dim * v_dim] */
    float* __restrict__ core_out,      /* [num_v_heads * v_dim] */
    int z_offset, int key_dim, int k_head_dim, int v_head_dim, int ratio,
    float qk_scale, float eps) {
    const int h = blockIdx.x;
    const int kh = h / ratio;

    extern __shared__ float sh[];
    float* sh_q = sh;                       /* [k_head_dim] */
    float* sh_k = sh_q + k_head_dim;       /* [k_head_dim] */
    float* sh_v = sh_k + k_head_dim;       /* [v_head_dim] */
    float* sh_delta = sh_v + v_head_dim;   /* [v_head_dim] */
    float* sh_red = sh_delta + v_head_dim; /* [blockDim.x] */
    float* sh_w = sh_red + blockDim.x;     /* [8] warp sums */

    /* q/k L2 normalization (eps inside the sqrt) + v slice. */
    {
        const float* qsrc = conv_out + static_cast<size_t>(kh) * k_head_dim;
        const float* ksrc = conv_out + key_dim + static_cast<size_t>(kh) * k_head_dim;
        float qacc = 0.0f;
        float kacc = 0.0f;
        if (threadIdx.x < k_head_dim) {
            qacc = qsrc[threadIdx.x] * qsrc[threadIdx.x];
            kacc = ksrc[threadIdx.x] * ksrc[threadIdx.x];
        }
        const float qsq = block_sum_bcast(qacc, sh_w);
        const float ksq = block_sum_bcast(kacc, sh_w);
        if (threadIdx.x < k_head_dim) {
            const float qinv = qk_scale / sqrtf(qsq + 1e-6f);
            const float kinv = 1.0f / sqrtf(ksq + 1e-6f);
            sh_q[threadIdx.x] = qsrc[threadIdx.x] * qinv;
            sh_k[threadIdx.x] = ksrc[threadIdx.x] * kinv;
        }
        if (threadIdx.x < v_head_dim) {
            sh_v[threadIdx.x] = conv_out[2 * key_dim +
                                         static_cast<size_t>(h) * v_head_dim +
                                         threadIdx.x];
        }
    }
    __syncthreads();

    const int v = threadIdx.x % v_head_dim;
    const int half = threadIdx.x / v_head_dim;
    const int chunks = static_cast<int>(blockDim.x) / v_head_dim;
    const int kcnt = k_head_dim / chunks;
    const int k0 = half * kcnt;
    float* S = state + static_cast<size_t>(h) * k_head_dim * v_head_dim;

    /* Pass 1: decay, accumulate kv_mem = k^T S partials. */
    {
        const float d = d_exp[h];
        float acc = 0.0f;
        for (int j = 0; j < k_head_dim / chunks; ++j) {
            const int k = k0 + j;
            const float s = S[static_cast<size_t>(k) * v_head_dim + v] * d;
            S[static_cast<size_t>(k) * v_head_dim + v] = s;
            acc += s * sh_k[k];
        }
        sh_red[threadIdx.x] = acc;
    }
    __syncthreads();
    {
        float kv_mem = 0.0f;
        for (int c = 0; c < chunks; ++c) kv_mem += sh_red[c * v_head_dim + v];
        if (half == 0) {
            sh_delta[v] = (sh_v[v] - kv_mem) * beta[h];
        }
    }
    __syncthreads();

    /* Pass 2: S += k (x) delta, accumulate core = q^T S partials. */
    {
        float acc = 0.0f;
        for (int j = 0; j < k_head_dim / chunks; ++j) {
            const int k = k0 + j;
            const float s =
                S[static_cast<size_t>(k) * v_head_dim + v] +
                sh_k[k] * sh_delta[v];
            S[static_cast<size_t>(k) * v_head_dim + v] = s;
            acc += s * sh_q[k];
        }
        sh_red[threadIdx.x] = acc;
    }
    __syncthreads();

    /* Gated RMS norm (z gate) and write-out. */
    float core_v = 0.0f;
    for (int c = 0; c < chunks; ++c) core_v += sh_red[c * v_head_dim + v];
    const float sq = (half == 0) ? core_v * core_v : 0.0f;
    const float ms = block_sum_bcast(sq, sh_w) / static_cast<float>(v_head_dim);
    const float inv = 1.0f / sqrtf(ms + eps);
    if (half == 0) {
        const float zv = qkv[z_offset + static_cast<size_t>(h) * v_head_dim + v];
        const float sig = 1.0f / (1.0f + expf(-zv));
        core_out[static_cast<size_t>(h) * v_head_dim + v] =
            core_v * inv * norm_w[v] * sig;
    }
}

}  // namespace

/* ---- C entry points ---- */

int ek_gemv_inout(const float* w, const float* x, float* y, int in_dim,
                  int out_dim, int isplit) {
    if (w == nullptr || x == nullptr || y == nullptr) return ENGINE_BAD_ARG;
    if (in_dim <= 0 || out_dim <= 0 || isplit < 1) return ENGINE_BAD_ARG;
    const int threads = 256;
    dim3 grid((out_dim + threads - 1) / threads, isplit);
    gemv_inout_kernel<<<grid, threads, 0, ek::stream()>>>(w, x, y, in_dim,
                                                          out_dim, isplit);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return ENGINE_OOM;
    return ENGINE_OK;
}

int ek_gdn_conv(const float* qkv, const float* conv_w, float* hist,
                float* conv_out, const float* ba, const float* a_log,
                const float* dt_bias, float* beta_out, float* d_exp_out,
                int conv_dim, int kernel, int num_v_heads) {
    if (qkv == nullptr || conv_w == nullptr || hist == nullptr ||
        conv_out == nullptr || ba == nullptr || a_log == nullptr ||
        dt_bias == nullptr || beta_out == nullptr || d_exp_out == nullptr) {
        return ENGINE_BAD_ARG;
    }
    if (conv_dim <= 0 || kernel < 2 || num_v_heads <= 0 || num_v_heads > 256) {
        return ENGINE_BAD_ARG;
    }
    const int threads = 256;
    const int blocks = (conv_dim + threads - 1) / threads;
    gdn_conv_kernel<<<blocks, threads, 0, ek::stream()>>>(qkv, conv_w, hist,
                                                           conv_out, ba, a_log,
                                                           dt_bias, beta_out,
                                                           d_exp_out, conv_dim,
                                                           kernel, num_v_heads);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return ENGINE_OOM;
    return ENGINE_OK;
}

int ek_gdn_recur(const float* conv_out, const float* beta,
                 const float* d_exp, const float* norm_w, const float* qkv,
                 float* state, float* core_out, int z_offset, int key_dim,
                 int num_v_heads, int k_head_dim, int v_head_dim, int ratio,
                 float qk_scale, float eps) {
    if (conv_out == nullptr || beta == nullptr || d_exp == nullptr ||
        norm_w == nullptr || qkv == nullptr || state == nullptr ||
        core_out == nullptr) {
        return ENGINE_BAD_ARG;
    }
    if (num_v_heads <= 0 || k_head_dim <= 0 || v_head_dim <= 0 || ratio <= 0) {
        return ENGINE_BAD_ARG;
    }
    const int chunks = 2;
    const int threads = chunks * v_head_dim;
    /* sh_w holds 8 warp sums => blockDim must be <= 256. */
    if (threads > 256 || threads < 32 || k_head_dim % chunks != 0) {
        return ENGINE_BAD_ARG;
    }
    /* shared: q, k, v, delta, red[threads], warp sums[8] */
    const int sh_floats = 2 * k_head_dim + 2 * v_head_dim + threads + 8;
    gdn_recur_kernel<<<num_v_heads, threads, sh_floats * (int)sizeof(float),
                       ek::stream()>>>(conv_out, beta, d_exp, norm_w, qkv,
                                       state, core_out, z_offset, key_dim,
                                       k_head_dim, v_head_dim, ratio, qk_scale,
                                       eps);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return ENGINE_OOM;
    return ENGINE_OK;
}

int ek_memset_f32(float* ptr, long long count) {
    if (ptr == nullptr || count < 0) return ENGINE_BAD_ARG;
    cudaError_t err = cudaMemsetAsync(ptr, 0, (size_t)count * sizeof(float),
                                      ek::stream());
    return err == cudaSuccess ? ENGINE_OK : ENGINE_OOM;
}
