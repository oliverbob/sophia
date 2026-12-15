/* Qwen Sparse Attention (QSA) decode kernels.
 *
 * Per-token pipeline (mirrors engine-forward's qwen4::attention::decode_step):
 *   1. ek_qsa_norm_rope: per-head RMSNorm (1+w) + partial half-split RoPE on
 *      q (head_dim), k (head_dim), indexer-q (idx_dim).
 *   2. ek_qsa_cache_idx: append normed k / raw v to the KV cache at `pos`;
 *      complete an indexer group (mean -> norm -> rope at the group's first
 *      position) when `pos` ends it, else park the raw indexer key in tail.
 *   3. ek_qsa_score: score every compressed group: sum over indexer heads of
 *      max(0, dot(qi, comp_g)), scaled.
 *   4. ek_qsa_select: stable top-`group_budget` groups (ties to lower index),
 *      expanded to member positions, plus the unfinished tail positions.
 *   5. ek_qsa_attend: per-head GQA softmax attention over the selected
 *      positions, sigmoid-gated by the q-projection's gate half.
 *
 * Projections themselves use ek_gemv_inout (weights are [in, out] f32).
 */

#include "engine_kernels.h"
#include "stream.cuh"
#include <cuda_runtime.h>

namespace {

/* Warp reduce, then block reduce through `red` (>= blockDim/32 floats);
 * result broadcast to all threads. The leading __syncthreads makes reuse of
 * `red` across consecutive calls safe. */
__device__ float block_sum(float v, float* red) {
    __syncthreads();
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.0f;
        const int nw = static_cast<int>(blockDim.x) >> 5;
        for (int w = 0; w < nw; ++w) s += red[w];
        red[0] = s;
    }
    __syncthreads();
    return red[0];
}

__global__ void qsa_norm_rope_kernel(
    const float* __restrict__ qg,        /* [heads * head_dim * 2] */
    const float* __restrict__ k_buf,     /* [kv_dim] */
    const float* __restrict__ qi,        /* [idx_heads * idx_dim] */
    const float* __restrict__ q_norm_w,  /* [head_dim] */
    const float* __restrict__ k_norm_w,  /* [head_dim] */
    const float* __restrict__ iq_norm_w, /* [idx_dim] */
    const float* __restrict__ inv_freq,  /* [rope_half] */
    int pos, float* __restrict__ q_out, float* __restrict__ k_out,
    float* __restrict__ qi_out, int heads, int kv_heads, int idx_heads,
    int head_dim, int idx_dim, int rope_half, float eps) {
    extern __shared__ float sh[]; /* [head_dim] row + [8] reduce */
    float* red = sh + head_dim;
    const int tid = threadIdx.x;

    int jidx;
    const float* src;
    const float* w;
    float* dst;
    int len;
    if (blockIdx.x < static_cast<unsigned>(heads)) {
        jidx = blockIdx.x;
        src = qg + static_cast<size_t>(jidx) * head_dim * 2;
        dst = q_out + static_cast<size_t>(jidx) * head_dim;
        len = head_dim;
        w = q_norm_w;
    } else if (blockIdx.x < static_cast<unsigned>(heads + kv_heads)) {
        jidx = blockIdx.x - heads;
        src = k_buf + static_cast<size_t>(jidx) * head_dim;
        dst = k_out + static_cast<size_t>(jidx) * head_dim;
        len = head_dim;
        w = k_norm_w;
    } else {
        jidx = blockIdx.x - heads - kv_heads;
        src = qi + static_cast<size_t>(jidx) * idx_dim;
        dst = qi_out + static_cast<size_t>(jidx) * idx_dim;
        len = idx_dim;
        w = iq_norm_w;
    }

    const float v = (tid < len) ? src[tid] : 0.0f;
    const float ms = block_sum(v * v, red) / static_cast<float>(len);
    const float inv = 1.0f / sqrtf(ms + eps);
    const float wv = (tid < len) ? w[tid] : 0.0f;
    sh[tid] = v * inv * (1.0f + wv);
    __syncthreads();

    if (tid < rope_half) {
        const float angle = static_cast<float>(pos) * inv_freq[tid];
        const float c = cosf(angle);
        const float s = sinf(angle);
        const float a = sh[tid];
        const float b = sh[tid + rope_half];
        sh[tid] = a * c - b * s;
        sh[tid + rope_half] = a * s + b * c;
    }
    __syncthreads();
    if (tid < len) dst[tid] = sh[tid];
}

__global__ void qsa_cache_idx_kernel(
    const float* __restrict__ k_normed,  /* [kv_dim] */
    const float* __restrict__ v_buf,     /* [kv_dim] */
    const float* __restrict__ ki,        /* [idx_dim] */
    const float* __restrict__ ik_norm_w, /* [idx_dim] */
    const float* __restrict__ inv_freq,  /* [rope_half] */
    float* __restrict__ k_cache, float* __restrict__ v_cache,
    float* __restrict__ compressed, float* __restrict__ tail_buf, int pos,
    int group_size, int kv_dim, int idx_dim, int rope_half, float eps) {
    extern __shared__ float sh[]; /* [idx_dim] normed + [8] reduce */
    float* red = sh + idx_dim;
    const int tid = threadIdx.x;

    for (int i = tid; i < kv_dim; i += blockDim.x) {
        k_cache[static_cast<size_t>(pos) * kv_dim + i] = k_normed[i];
        v_cache[static_cast<size_t>(pos) * kv_dim + i] = v_buf[i];
    }
    __syncthreads();

    if (pos % group_size == group_size - 1) {
        const int g = pos / group_size;
        float mean = 0.0f;
        if (tid < idx_dim) {
            for (int s = 0; s < group_size - 1; ++s) {
                mean += tail_buf[static_cast<size_t>(s) * idx_dim + tid];
            }
            mean += ki[tid];
            mean /= static_cast<float>(group_size);
        }
        const float ms =
            block_sum(tid < idx_dim ? mean * mean : 0.0f, red) /
            static_cast<float>(idx_dim);
        const float inv = 1.0f / sqrtf(ms + eps);
        if (tid < idx_dim) {
            sh[tid] = mean * inv * (1.0f + ik_norm_w[tid]);
        }
        __syncthreads();
        if (tid < rope_half) {
            const float angle =
                static_cast<float>(g * group_size) * inv_freq[tid];
            const float c = cosf(angle);
            const float s = sinf(angle);
            const float a = sh[tid];
            const float b = sh[tid + rope_half];
            sh[tid] = a * c - b * s;
            sh[tid + rope_half] = a * s + b * c;
        }
        __syncthreads();
        if (tid < idx_dim) {
            compressed[static_cast<size_t>(g) * idx_dim + tid] = sh[tid];
        }
    } else if (tid < idx_dim) {
        tail_buf[static_cast<size_t>(pos % group_size) * idx_dim + tid] = ki[tid];
    }
}

__global__ void qsa_score_kernel(const float* __restrict__ qi_normed,
                                 const float* __restrict__ compressed,
                                 float* __restrict__ scores, int idx_heads,
                                 int idx_dim, float idx_scale) {
    const int g = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ float red[8];
    float acc = 0.0f;
    for (int h = 0; h < idx_heads; ++h) {
        const float part = (tid < idx_dim)
            ? qi_normed[static_cast<size_t>(h) * idx_dim + tid] *
                  compressed[static_cast<size_t>(g) * idx_dim + tid]
            : 0.0f;
        const float dot = block_sum(part, red);
        if (tid == 0) acc += fmaxf(dot, 0.0f);
    }
    if (tid == 0) scores[g] = acc * idx_scale;
}

/* Single-thread selection: stable top-B groups (ties to lower index),
 * expanded to member positions, plus the unfinished tail positions. */
__global__ void qsa_select_kernel(const float* __restrict__ scores,
                                  int n_groups, int group_budget,
                                  int group_size, int pos, int* __restrict__ selected,
                                  int* __restrict__ count_out) {
    if (threadIdx.x != 0) return;
    int picked[512]; /* group_budget must be <= 512 (host-verified) */
    const int b = n_groups < group_budget ? n_groups : group_budget;
    for (int pick = 0; pick < b; ++pick) {
        int best = -1;
        for (int g = 0; g < n_groups; ++g) {
            bool taken = false;
            for (int p = 0; p < pick; ++p) {
                if (picked[p] == g) {
                    taken = true;
                    break;
                }
            }
            if (taken) continue;
            if (best < 0 || scores[g] > scores[best]) best = g;
        }
        picked[pick] = best;
    }
    /* Ascending (matches the CPU's sort_unstable before expansion). */
    for (int i = 1; i < b; ++i) {
        const int key = picked[i];
        int j = i - 1;
        while (j >= 0 && picked[j] > key) {
            picked[j + 1] = picked[j];
            --j;
        }
        picked[j + 1] = key;
    }
    int n = 0;
    for (int i = 0; i < b; ++i) {
        const int g = picked[i];
        for (int s = 0; s < group_size; ++s) selected[n++] = g * group_size + s;
    }
    for (int p = n_groups * group_size; p <= pos; ++p) selected[n++] = p;
    *count_out = n;
}

__global__ void qsa_attend_kernel(const float* __restrict__ q_normed,
                                  const float* __restrict__ qg,
                                  const float* __restrict__ k_cache,
                                  const float* __restrict__ v_cache,
                                  const int* __restrict__ selected,
                                  const int* __restrict__ count_ptr,
                                  float* __restrict__ gated_out, int heads,
                                  int kv_heads, int head_dim, int kv_dim,
                                  float scale, int max_selected) {
    const int h = blockIdx.x;
    const int tid = threadIdx.x; /* one thread per head_dim lane */
    const int count = *count_ptr;
    const int kv_head = h / (heads / kv_heads);
    extern __shared__ float sh[]; /* [max_selected] scores + [8] reduce */
    float* scores_s = sh;
    float* red = sh + max_selected;
    __shared__ float mx;

    const float qd = q_normed[static_cast<size_t>(h) * head_dim + tid];
    for (int j = 0; j < count; ++j) {
        const int p = selected[j];
        const float kv =
            k_cache[static_cast<size_t>(p) * kv_dim + kv_head * head_dim + tid];
        const float dot = block_sum(qd * kv, red);
        if (tid == 0) scores_s[j] = dot * scale;
    }
    __syncthreads();
    if (tid == 0) {
        float m = scores_s[0];
        for (int j = 1; j < count; ++j) m = fmaxf(m, scores_s[j]);
        mx = m;
    }
    __syncthreads();
    const float maxv = mx;

    float part = 0.0f;
    for (int j = tid; j < count; j += blockDim.x)
        part += expf(scores_s[j] - maxv);
    const float sum = block_sum(part, red);
    for (int j = tid; j < count; j += blockDim.x)
        scores_s[j] = expf(scores_s[j] - maxv) / sum;
    __syncthreads();

    float acc = 0.0f;
    for (int j = 0; j < count; ++j) {
        const int p = selected[j];
        acc += scores_s[j] *
               v_cache[static_cast<size_t>(p) * kv_dim + kv_head * head_dim + tid];
    }
    const float gate =
        qg[static_cast<size_t>(h) * head_dim * 2 + head_dim + tid];
    gated_out[static_cast<size_t>(h) * head_dim + tid] =
        acc / (1.0f + expf(-gate));
}

}  // namespace

/* ---- C entry points ---- */

int ek_qsa_norm_rope(const float* qg, const float* k_buf, const float* qi,
                     const float* q_norm_w, const float* k_norm_w,
                     const float* iq_norm_w, const float* inv_freq, int pos,
                     float* q_out, float* k_out, float* qi_out, int heads,
                     int kv_heads, int idx_heads, int head_dim, int idx_dim,
                     int rope_half, float eps) {
    if (qg == nullptr || k_buf == nullptr || qi == nullptr ||
        q_norm_w == nullptr || k_norm_w == nullptr || iq_norm_w == nullptr ||
        inv_freq == nullptr || q_out == nullptr || k_out == nullptr ||
        qi_out == nullptr) {
        return ENGINE_BAD_ARG;
    }
    if (heads <= 0 || kv_heads <= 0 || idx_heads <= 0 || head_dim <= 0 ||
        idx_dim <= 0 || rope_half <= 0) {
        return ENGINE_BAD_ARG;
    }
    const int threads = head_dim; /* >= idx_dim required */
    if (threads < idx_dim || threads > 1024) return ENGINE_BAD_ARG;
    const int blocks = heads + kv_heads + idx_heads;
    const int sh_floats = head_dim + 8;
    qsa_norm_rope_kernel<<<blocks, threads, sh_floats * (int)sizeof(float),
                           ek::stream()>>>(qg, k_buf, qi, q_norm_w, k_norm_w,
                                           iq_norm_w, inv_freq, pos, q_out,
                                           k_out, qi_out, heads, kv_heads,
                                           idx_heads, head_dim, idx_dim,
                                           rope_half, eps);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return ENGINE_OOM;
    return ENGINE_OK;
}

int ek_qsa_cache_idx(const float* k_normed, const float* v_buf,
                     const float* ki, const float* ik_norm_w,
                     const float* inv_freq, float* k_cache, float* v_cache,
                     float* compressed, float* tail_buf, int pos,
                     int group_size, int kv_dim, int idx_dim, int rope_half,
                     float eps) {
    if (k_normed == nullptr || v_buf == nullptr || ki == nullptr ||
        ik_norm_w == nullptr || inv_freq == nullptr || k_cache == nullptr ||
        v_cache == nullptr || compressed == nullptr || tail_buf == nullptr) {
        return ENGINE_BAD_ARG;
    }
    if (group_size < 2 || kv_dim <= 0 || idx_dim <= 0 || rope_half <= 0) {
        return ENGINE_BAD_ARG;
    }
    const int threads = 256;
    const int sh_floats = idx_dim + 8;
    qsa_cache_idx_kernel<<<1, threads, sh_floats * (int)sizeof(float),
                           ek::stream()>>>(k_normed, v_buf, ki, ik_norm_w,
                                           inv_freq, k_cache, v_cache,
                                           compressed, tail_buf, pos,
                                           group_size, kv_dim, idx_dim,
                                           rope_half, eps);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return ENGINE_OOM;
    return ENGINE_OK;
}

int ek_qsa_score(const float* qi_normed, const float* compressed,
                 float* scores, int n_groups, int idx_heads, int idx_dim,
                 float idx_scale) {
    if (qi_normed == nullptr || compressed == nullptr || scores == nullptr) {
        return ENGINE_BAD_ARG;
    }
    if (n_groups <= 0 || idx_heads <= 0 || idx_dim <= 0) return ENGINE_BAD_ARG;
    const int threads = 256;
    qsa_score_kernel<<<n_groups, threads, 0, ek::stream()>>>(qi_normed,
                                                             compressed, scores,
                                                             idx_heads, idx_dim,
                                                             idx_scale);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return ENGINE_OOM;
    return ENGINE_OK;
}

int ek_qsa_select(const float* scores, int n_groups, int group_budget,
                  int group_size, int pos, int* selected, int* count_out) {
    if (scores == nullptr || selected == nullptr || count_out == nullptr) {
        return ENGINE_BAD_ARG;
    }
    if (n_groups < 0 || group_budget <= 0 || group_budget > 512 ||
        group_size <= 0 || pos < 0) {
        return ENGINE_BAD_ARG;
    }
    qsa_select_kernel<<<1, 32, 0, ek::stream()>>>(scores, n_groups,
                                                  group_budget, group_size, pos,
                                                  selected, count_out);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return ENGINE_OOM;
    return ENGINE_OK;
}

int ek_qsa_attend(const float* q_normed, const float* qg,
                  const float* k_cache, const float* v_cache,
                  const int* selected, const int* count_ptr, float* gated_out,
                  int heads, int kv_heads, int head_dim, int kv_dim, float scale,
                  int max_selected) {
    if (q_normed == nullptr || qg == nullptr || k_cache == nullptr ||
        v_cache == nullptr || selected == nullptr || count_ptr == nullptr ||
        gated_out == nullptr) {
        return ENGINE_BAD_ARG;
    }
    if (heads <= 0 || kv_heads <= 0 || head_dim <= 0 || head_dim > 1024 ||
        kv_dim <= 0 || max_selected <= 0) {
        return ENGINE_BAD_ARG;
    }
    const int sh_floats = max_selected + 8;
    qsa_attend_kernel<<<heads, head_dim, sh_floats * (int)sizeof(float),
                        ek::stream()>>>(q_normed, qg, k_cache, v_cache,
                                        selected, count_ptr, gated_out, heads,
                                        kv_heads, head_dim, kv_dim, scale,
                                        max_selected);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return ENGINE_OOM;
    return ENGINE_OK;
}
