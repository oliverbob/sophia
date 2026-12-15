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

## Status of the open questions (updated)

1. **Gated Q** — RESOLVED: implemented in `attention.rs` (per-head q|gate
   split, sigmoid gate on the attention output) and xval-verified.
2. **Recurrent layer math** — RESOLVED: implemented in
   `engine-forward/src/qwen4/deltanet.rs` and cross-validated against
   the public HF `qwen4_moe` reference (see below).
3. **Hyper-connection composition** — RESOLVED: implemented in
   `gated_residual.rs` (grouped RMSNorm with 1+w, low-rank sigmoid gate,
   2·sigmoid inject) and xval-verified.
4. **PLE flow** — OPEN (layer 1; needs the 20.5B-row table from shard 2 —
   sparse row-gather design required). Public spec: 16 hashed n-gram
   lookups (8 bigram + 8 trigram heads × 128 dim), gated projection +
   dilated depthwise conv.
5. **Indexer use** — RESOLVED: implemented + xval-verified with budget
   pruning exercised (block-4 compression, relu-sum scoring, stable
   top-group selection, unfinished-tail inclusion).
6. **MTP head** — OPEN (MTP wave). Lives in `blk.40.*` (block_count 41 =
   40 decoder + 1 MTP).
7. **RoPE sections** — RESOLVED: partial half-split rotary over the first
   64 dims, 32 frequencies, theta 1e7; xval-verified. Text-only M-RoPE
   grids coincide with the token index.

**Decode path — RESOLVED:** `attention::decode_step` + `QsaState`
(KV cache + incremental indexer compression: compressed group keys +
current unfinished group's raw keys) implement per-token QSA decode;
`Qwen4Layer::forward` dispatches DeltaNet vs QSA. Prefill populates the
decode state for handoff. Equivalence tests prove prefill ≡ decode:
layer 0 bit-exact (0.0), layer 3 max diff 7.2e-6 (fp ordering).

## Model assembly + generation (Wave 2)

`engine-forward/src/qwen4/model.rs` assembles the full pipeline exactly
as the public reference does: token embedding → `hc_count`-wide residual
(4 concatenated embedding copies) → decoder layers → final
hyper-connection mixer (`output_hc_*`, mix-only, no inject) → LM head
(`output.weight`). `Qwen4Model::open` + `prefill`/`decode_step`/
`generate` drive it.

**Memory architecture:** the GGUF shards stay mmap'd (OS page cache);
each layer's weights are dequantized to f32 on demand and dropped after
use, so only one layer (~3.3 GB) is resident plus the embedding/head
(~2 GB each). Peak RSS stays far below the full f32 model (~140 GB),
which would not fit. This is the quantized-resident / dequant-on-demand
design; a follow-up can move to fused quantized matvec to avoid
materializing f32 experts at all.

**End-to-end proof:** `model_end_to_end_greedy` (ignored, ~2 min for a
4-layer subset) assembles the model, prefills a prompt, and greedy-decodes
— finite logits, valid tokens (135133 → 89123) on real weights. A full
40-layer run is the same code path, only slower (scalar dequant is
~14 s/layer visit; a full generate is tens of minutes).

**Known gaps (documented, not silent):**
- **PLE not implemented.** The real model injects hashed n-gram
  embeddings at layer 1; that injection is absent, so layer 1 runs
  without it and outputs are not reference-faithful until PLE lands.
- **Speed.** Per-layer dequant + expert transpose is scalar; quantized
  matvec / SIMD dequant is the follow-up that makes full-model
  generation practical.

## Cross-validation harness (the correctness gate for this wave)

Two harnesses compare the Rust forward against the public HF
`qwen4_moe` reference using real dequantized weights:

- **Layer 0 (Gated DeltaNet):** `cargo test -p engine-forward --test
  qwen4_layer0 dump_layer0 --release` +
  `python3 engine/tools/xval_qwen4_layer0.py` — max abs diff **7.9e-5**
  over 8×8192 stream elements. PASS.
- **Layer 3 (QSA full attention):** `cargo test -p engine-forward --test
  qwen4_layer0 dump_layer3 --release` +
  `python3 engine/tools/xval_qwen4_layer3.py` — max abs diff **3.9e-5**
  over 100×8192 stream elements, with indexer budget reduced to 64 so
  group-selection pruning is exercised. PASS.

Both validate every ordering assumption: `ssm_beta_alpha` = b|a,
`attn_qkv_gate` = q|k|v|z, `attn_q` = per-head q|gate, conv orientation,
the delta-rule recurrence, indexer compression/selection, gated norms,
HC mixing, MoE routing, and the layer compositions.

## Weight access status

- `engine-quant`: all shard formats decode (see QUANT_NOTES.md — RESOLVED).
- `engine-model::gguf::GgufWeights`: directory + zero-copy raw + f32
  decode + budgeted LRU cache. Full-model f32 (≈140 GB) does not fit
  RAM; the forward implementation must stage per layer (decode → compute
  → drop) or decode per matmul.
- `engine-forward/src/qwen4/weights.rs::load_layer` loads one decoder
  layer (DeltaNet + MoE + both hyper-connections) from a `GgufModel`,
  dequantizing and splitting/transposing fused tensors
  (`attn_qkv_gate` → q|k|v|z, `ssm_beta_alpha` → b|a,
  `hc_*_down_inject` → mix-down|inject, expert gate/up fusion).
- Layer-0 forward: `Qwen4Layer::forward` (HC → mixer → inject → HC →
  MoE → inject), proven deterministic/finite on real weights and
  numerically equivalent to the HF reference (xval above).
