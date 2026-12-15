# ARCH_NOTES — Qwen4-35B-A3B clean-room architecture inventory

Facts below were derived **only** from the GGUF metadata and tensor
shapes in the public shards (per OWN-ENGINE.md's Independence Boundary —
no seppia source reading). This is the planning input for the forward
implementation wave; open questions are listed at the end.

## Verified top-level facts (shard headers + directory)

- 41 blocks (`qwen4exp.block_count`), hidden 2048, vocab 248,320.
- Attention: 16 heads, 2 KV heads (GQA), head_dim 256
  (`attention.key_length` = `value_length` = 256), RoPE base 1e7,
  rope dim 64 with 4-section layout.
- MoE: 256 experts, top-8 routing + 1 shared expert; expert FFN inner
  512 (`expert_feed_forward_length`).
- Hybrid layers: `attention.compress_ratios` = [0,0,0,4, 0,0,0,4, …] —
  every 4th layer (3, 7, 11, …) is full attention; the rest are
  recurrent (linear-attention / delta-rule) layers.
- Hyper-connections: count 4, low_rank 256 → stream width 4×2048 = 8192.
- PLE (per-layer embeddings): ngram 3, 8 heads/ngram, conv kernel 4;
  shard 2 exists solely for `per_layer_token_embd.weight`.
- Sparse-attention indexer on full-attention layers: indexer heads 4,
  key dim 128, top_k 2048.
- MTP: `nextn_predict_layers = 1`.

## Top-level tensors (shard 1)

| Tensor | Dims | Type | Role |
|--------|------|------|------|
| `token_embd.weight` | [2048, 248320] | Q5_K | input embedding |
| `output.weight` | [2048, 248320] | Q6_K | LM head (untied) |
| `output_hc_up.weight` | [256, 8192] | Q8_0 | HC output head up-proj |
| `output_hc_down.weight` | [8192, 256] | Q8_0 | HC output head down-proj |
| `output_hc_norm.weight` | [8192] | F32 | HC output norm |

## Recurrent layer anatomy (e.g. blk.0)

| Tensor | Dims | Type | Notes |
|--------|------|------|-------|
| `attn_qkv_gate.weight` | [2048, 12288] | Q5_K | fused QKV + gate (12288 = 6×2048) |
| `ssm_conv1d.weight` | [4, 8192] | F32 | short conv over 4-stream state (kernel 4) |
| `ssm_a` | [32] | F32 | per-head decay? |
| `ssm_dt.bias` | [32] | F32 | time-step bias |
| `ssm_beta_alpha.weight` | [2048, 64] | Q8_0 | beta/alpha projections |
| `ssm_norm.weight` | [128] | F32 | |
| `ssm_out.weight` | [4096, 2048] | Q8_0 | recurrent output proj (4096 = 2×2048?) |
| `hc_attn_norm/up/down_inject` | see HC | F32/Q6_K/Q8_0 | attention hyper-connection |
| `hc_ffn_norm/up/down_inject` | see HC | F32/Q6_K/Q8_0 | FFN hyper-connection |
| `ffn_gate_inp` / `ffn_gate_inp_shexp` | [2048,256] / [2048] | F32 | MoE router |
| `ffn_{gate,up}_exps` | [2048,512,256] | IQ4_XS | routed experts (gate/up) |
| `ffn_down_exps` | [512,2048,256] | Q4_K | routed experts (down) |
| `ffn_{gate,up,down}_shexp` | [*,512]/[512,*] | Q8_0 | shared expert |
| `ple_*` (conv1d, key, …) | — | F16/BF16 | PLE branch (layer 1 has conv1d) |

## Full-attention layer anatomy (e.g. blk.3)

| Tensor | Dims | Type | Notes |
|--------|------|------|-------|
| `attn_q.weight` | [2048, 8192] | Q8_0 | 8192 = 2×4096 → likely gated Q |
| `attn_k.weight` / `attn_v.weight` | [2048, 512] | Q8_0 | 2 KV heads × 256 |
| `attn_output.weight` | [4096, 2048] | Q8_0 | o_proj from 16×256 |
| `attn_q_norm.weight` / `attn_k_norm.weight` | [256] | F32 | per-head-dim norms |
| `indexer.q_proj.weight` | [2048, 512] | BF16 | sparse-attention indexer |
| `indexer.k_proj.weight` | [2048, 128] | BF16 | indexer key dim 128 |
| `indexer.q_norm/k_norm.weight` | [128] | F32 | |
| (MoE + HC tensors as recurrent layers) | | | |

## Hyper-connection block (per sublayer)

- `hc_*_norm` [8192] F32 — norm over the 4-stream state.
- `hc_*_up` [256, 8192] Q6_K — low-rank (256) up-projection.
- `hc_*_down_inject` [8192, 260] Q8_0 — down-projection + inject
  (260 = 256 + 4? — 256 low-rank + 4 stream scalars, hypothesis).

## Open questions for the forward wave

1. **Gated Q**: is `attn_q` [2048, 8192] two interleaved 4096-halves
   (gate + value), or 32 heads × 256? Decide from output-dim evidence
   (o_proj consumes 4096) — likely gate/value split with the gate applied
   post-norm or post-rope.
2. **Recurrent layer math**: the exact delta-rule/SSM recurrence from
   `ssm_a`, `ssm_dt.bias`, `ssm_beta_alpha`, `ssm_conv1d`, state size
   128, group 16, time_step_rank 32, inner 4096. Public Gated DeltaNet
   literature (Qwen3-Next tech report) is the reference; `attn_qkv_gate`
   12288 = 2048×(q 2048? + k/v + beta/alpha/gate ...) needs a shape-
   driven decomposition.
3. **Hyper-connection composition**: how `hc_*_up`/`down_inject` and the
   4 streams combine into the residual (residual width 8192 vs model
   width 2048).
4. **PLE flow**: where per-layer embeddings inject (input side per
   layer? `embedding_length_per_layer_input = 128`).
5. **Indexer use**: sparse attention selection at prefill vs decode;
   top_k 2048 gating of full attention.
6. **MTP head**: `nextn_predict_layers = 1` — where its weights live
   (not in the blk.N list above; search `nextn`/`mtp` prefixes).
7. **RoPE sections**: 4-section rope over dim 64 — per-section base or
   interleaved? (metadata: `rope.dimension_sections` ARRAY[4].)

## Weight access status

- `engine-quant`: all shard formats decode (see QUANT_NOTES.md — RESOLVED).
- `engine-model::gguf::GgufWeights`: directory + zero-copy raw + f32
  decode + budgeted LRU cache. Full-model f32 (≈140 GB) does not fit
  RAM; the forward implementation must stage per layer (decode → compute
  → drop) or decode per matmul.
