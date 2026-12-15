# Engine SPEC (Step 1 — public interface specification)

This is the complete contract the Rust engine implements. Everything here is
derivable from public documentation and public model artifacts; nothing here
was taken from another engine's source (see OWN-ENGINE.md, Independence
Boundary).

## 1. HTTP API (OpenAI-compatible)

All endpoints under `/v1`. JSON bodies, UTF-8.

| Endpoint | Method | Purpose |
|----------|--------|---------|
| `/v1/models` | GET | List loaded models: `{object:"list", data:[{id, object:"model", created, owned_by}]}` |
| `/v1/chat/completions` | POST | Chat completion; `stream:true` switches to SSE |
| `/v1/completions` | POST | Raw completion (same params minus messages) |
| `/v1/embeddings` | GET/POST | Optional, wave 2+ |
| `/healthz` | GET | Liveness: `{status, engine, wave}` (no model required) |
| `/v1/selfmetrics` | GET | Engine metrics + gate state (OWN-ENGINE.md pillar 11) |

Model id = the `general.name` from the GGUF metadata (e.g. `Qwen4-35B-A3B`).

## 2. SSE chunk shape (streaming)

- Content-Type: `text/event-stream`; each event is `data: <json>\n\n`.
- Streamed chunks are `chat.completion.chunk` objects with a single
  `delta` object; the final content chunk carries `finish_reason`
  (`stop` | `length` | content-filter reasons reserved).
- Terminator: a final line `data: [DONE]\n\n`, then close.
- Usage block is sent in the last chunk only when `stream_options.include_usage`
  is true: `{prompt_tokens, completion_tokens, total_tokens}`.

## 3. Generation-parameter semantics

| Param | Default | Semantics |
|-------|---------|-----------|
| `temperature` | 1.0 | Softmax scaling; 0 = greedy (argmax) |
| `top_p` | 1.0 | Nucleus sampling after temperature |
| `top_k` | 0 (off) | Truncate to k logits before top_p |
| `presence_penalty` | 0 | Added to logits of already-seen tokens |
| `frequency_penalty` | 0 | Scaled by token count |
| `repeat_penalty` | 1.0 | Multiplicative (llama.cpp-style); applied before penalties |
| `max_tokens` | model max | Hard cap; `finish_reason:"length"` when hit |
| `stop` | [] | Up to 4 sequences; generation ends when one matches (partial match allowed at token boundary) |
| `seed` | random | Deterministic sampling given same inputs |
| `n` | 1 | Parallel samples share prefill/KV |
| `logprobs` | null | `true`/`int` → per-token logprobs in chunk |

Order of operations per step: logits → repeat_penalty → presence/frequency →
temperature → top_k → top_p → sample.

## 4. Memory / OOM policy

- KV cache is pre-allocated at load from `--kv-size` (blocks × block_size ×
  bytes_per_token); default sized to leave headroom for activations.
- Request admission: reject with 503 + `{"error":{"type":"overloaded_error"}}`
  when free blocks < estimated need. No silent truncation.
- Preemption: when a running request cannot be served, evict lowest-priority
  (shortest-remaining first) and requeue; recompute or swap per policy flag.
- Hard cap: `max_seq_len` from model config (Qwen4: 1,048,576 context, but
  practical cap set by KV budget at load).

## 5. FFI surface (engine-ffi ↔ engine-kernels)

Rust owns all state and control flow; the CUDA library is a set of pure-ish
entry points. Opaque handles only — Rust never touches `CUstream`, `CUgraph`,
or `CUdeviceptr` (they travel as `u64`).

```
engine_version() -> i32
engine_stream_create() -> handle            engine_stream_destroy(handle) -> i32
engine_graph_capture_begin/end/instantiate/launch
engine_mem_alloc(bytes) -> ptr              engine_mem_free(ptr) -> i32
engine_stream_set_l2_evict_first(handle) -> i32
engine_host_pin(bytes) -> i32               engine_host_unpin(bytes) -> i32
```

Error codes: `ENGINE_OK 0`, `ENGINE_UNSUPPORTED -1`, `ENGINE_OOM -2`,
`ENGINE_BAD_ARG -3`. Every entry point is one-to-one with a CUDA call; no
business logic in the shim.

## 6. Model mapping (from public artifacts)

Qwen4-35B-A3B GGUF metadata (read from the shard header, not hardcoded).
All values below were verified against the actual shard-1 header:

Core:
- `qwen4exp.block_count = 41`, `embedding_length = 2048`
- `attention.head_count = 16`, `head_count_kv = 2` (GQA)
- `attention.key_length = 256`, `attention.value_length = 256`
- `rope.freq_base = 1e7`, `rope.dimension_count = 64`,
  `rope.dimension_sections` = ARRAY[4] i32 (multi-section RoPE)
- `expert_count = 256`, `expert_used_count = 8`,
  `expert_feed_forward_length = 512` (+ shared expert, same size)
- `nextn_predict_layers = 1` (MTP head)
- Quant: `UD-IQ4_XS` (`file_type = 30`), 2 shards, 912 tensors per split
  (`split.tensors.count = 912`, `split.count = 2`)

Hybrid attention/SSM (NOT a pure transformer):
- `attention.recurrent_layers` = ARRAY[41] bool — per-layer recurrent flag
- `full_attention_interval = 4` — full attention every 4 layers
- SSM block: `ssm.conv_kernel = 4`, `ssm.state_size = 128`,
  `ssm.group_count = 16`, `ssm.time_step_rank = 32`, `ssm.inner_size = 4096`

Hyper-connections:
- `hyper_connection.count = 4`, `hyper_connection.low_rank = 256`
- Tensor family `blk.N.hc_*` (hc_attn_norm, hc_attn_down_inject,
  hc_ffn_down_inject, ...) carries hyper-connection state

Sparse-attention indexer:
- `attention.indexer.head_count = 4`, `indexer.key_length = 128`,
  `indexer.top_k = 2048`
- `attention.compress_ratios` = ARRAY[41] i32 (per-layer compression)

PLE (per-layer n-gram embeddings):
- `ple.layers = [1]`, `ple.ngram_size = 3`, `ple.heads_per_ngram = 8`,
  `ple.conv_kernel = 4`, `ple.eos_token_id = 248044`,
  `ple.image_token_id = 248056`
- `embedding_length_per_layer_input = 128`
- `ple.layer_multipliers` (3×i64), `ple.head_offsets` (16×i64),
  `ple.head_vocab_sizes` (16×i64)

Tokenizer (`tokenizer.ggml.*`):
- `model = gpt2`, `pre = qwen4` — byte-level BPE
- 248,320 vocab tokens, 247,587 merges
- `eos_token_id = 248046`, `padding_token_id = 248044`
- `add_bos_token = false`, `add_eos_token = false`, `clean_spaces = false`
- `tokenizer.chat_template`: Qwen4 Jinja template with thinking blocks
  (`</think>


DFlash2 drafter (safetensors, 81 tensors, BF16):

- `layers.N.self_attn.{q,k,v,o}_proj` with `k/v` at 256 dim (4 heads × 64),
  `q/o` at 2048; `q_norm`/`k_norm` at 128.
- `layers.N.{attention,mlp}_conv.{base_kernel,kernel_projection}` — short
  convolution state.
- `candidate_selector.{hidden_projection, predecessor_codebook[248320,256],
  successor_codebook[248320,256]}` — tree-attention candidate selection.
- `fc [2048,10240]`, `hidden_norm [2048]`.

## 7. Speculative decoding protocol

1. Drafter proposes `draft_len` tokens (tree or chain, config-selectable).
2. Target verifies in one batched forward.
3. Greedy mode: keep longest argmax-matching prefix. Sampling mode: rejection
   sampling (Leviathan et al.) so output distribution matches the target
   exactly.
4. Accepted tokens append to KV in one commit; rejected draft state rolls back.

## 8. Wave plan (what exists when)

- **Wave 0 (done):** repo skeleton, FFI surface + stubs, HTTP `/healthz`,
  kernel build + ptxas spill gate (`engine/check.sh`).
- **Wave 1a — DONE:** `engine-gguf` crate: GGUF v3 header/KV/tensor
  directory, multi-shard mmap, validated against the real Qwen4 shards.
- **Wave 1b — DONE:** `engine-tokenizer` crate: byte-level BPE (gpt2/qwen4
  pre-tokenization), vocab from GGUF metadata, minimal chat renderer;
  encode/decode round-trips verified against the real 248k vocab.
- **Wave 1c — DONE:** forward-compute core (`engine-forward`) proven by
  property tests; DFlash2 BF16 real-weight layer-0 forward passing
  determinism/finiteness/causality gates. Qwen4 weight dequant — all
  formats implemented in `engine-quant` (see `QUANT_NOTES.md` — RESOLVED,
  incl. type-8 = Q8_0), validated by hand-built block tests, sampled
  real-tensor decodes, and a full shard-1 sweep (911 tensors / 35.9B
  elements, all finite + sane). Qwen4 layer-0 forward (Gated DeltaNet +
  MoE + hyper-connections) implemented in `engine-forward/src/qwen4/`,
  proven on real weights and numerically equivalent to the public HF
  reference (max abs diff 7.9e-5; see `ARCH_NOTES.md`). QSA/PLE/MTP
  layers land with the full-model wave.
- **Wave 2 — PARTIAL:** sampling pipeline (`engine-sampling`) and the
  OpenAI-compatible API surface (`engine-api`: types, SSE framing, decode
  loop) are done and tested; `engine-host` now serves `/healthz`,
  `/v1/models`, and `/v1/chat/completions` (JSON + SSE) end-to-end with a
  clearly-labeled demo backend. The Qwen4 model now assembles and
  generates end-to-end on real weights (`qwen4::model::Qwen4Model`:
  embed → layers → output HC → head; dequant-on-demand, one layer
  resident) — proven on a layer subset with PLE stubbed. Remaining for
  the real backend: PLE (layer-1 n-gram injection), full 40-layer
  throughput (quantized matvec), `engine-host` wiring, continuous
  batching.
- **Wave 3:** paged KV + block tables, SSE streaming, continuous batching.
- **Wave 4:** CUDA Graph capture/replay, L2 hints, pinned staging.
- **Wave 5:** DFlash2 drafter + speculative decoding.
- **Wave 6:** metrics surface, gate evaluator, adaptive controller (RSI
  inner loop), parity run vs. legacy engine recorded in `tools/rsi`.

No wave ships ahead of its correctness test. Legacy C++ engine stays the
default until every Success Criterion in OWN-ENGINE.md passes (Legacy
Coexistence section).