# QUANT_NOTES — Qwen4-35B-A3B quantization landscape

Working notes for the dequant work item. Everything here was measured
against the actual shard files (`Qwen4-35B-A3B/UD-IQ4_XS/*.gguf`), not
assumed.

## Status: RESOLVED (all types)

Every quant format present in the shards is implemented in
`engine/engine-quant` and verified three ways:

1. Hand-built block unit tests (distinct per-subblock scales catch
   nibble/scale-packing errors).
2. Sampled real-tensor decode (engine-gguf `real_dequant` test):
   finite + sane stats per type.
3. Full shard-1 sweep (`sweep_all_shard1_tensors`, `#[ignore]`, ~8 min):
   **911 tensors / 35.9B elements — all finite, all |mean| < 100,
   all std < 100.**

The earlier "type 8 UNRESOLVED" verdict below was a false alarm caused
by a bug in the old probe harness (it scored a correct Q8_0 decode as
garbage). Type 8 is plain **Q8_0** — confirmed by seppia's GGUF type map
(`src/core/gguf.cpp`: `case 8: q8_0`) and by direct decode:
`blk.0.hc_attn_down_inject.weight` (8192×260, type 8) decodes to
mean=0.0001, std=0.044, range ±1.8 — textbook trained-weight stats.

## Tensor census (shard 1, 911 tensors)

| Type ID | Format | B/weight | Tensors | Example tensors |
|---------|--------|----------|---------|-----------------|
| 0  | F32   | 4.0     | 335 | `blk.N.hc_*_norm`, `ffn_gate_inp`, `ssm_*` |
| 1  | F16   | 2.0     | 1   | `blk.1.ple_conv1d` |
| 8  | Q8_0  | 1.0625  | 302 | `blk.N.hc_*_inject`, `ffn_*_shexp`, `ssm_beta_alpha`, `ssm_out` |
| 12 | Q4_K  | 4.5 bpw | 40  | `blk.N.ffn_down_exps` |
| 13 | Q5_K  | 5.5 bpw | 48  | `blk.N.attn_qkv_gate` |
| 14 | Q6_K  | 6.5 bpw | 81  | `blk.N.hc_*_up` |
| 23 | IQ4_XS| 4.25 bpw| 80  | `blk.N.ffn_gate_exps`, `ffn_up_exps` |
| 30 | BF16  | 2.0     | 24  | `blk.N.ple_key`, `indexer.k_proj` |

File-level: `general.file_type = 30` (UD-IQ4_XS), `split.count = 2`,
912 tensors/split. Unsloth *dynamic* quantization: different tensors get
different formats based on sensitivity, which is why five quant types
coexist. Shard 2 contributes exactly one tensor:
`per_layer_token_embd.weight` (PLE).

## Format knowledge sources

Block layouts, scale packing, and codebooks follow the public GGUF/ggml
quant schemes (Q4_K/Q5_K/Q6_K superblocks, IQ4_NL/IQ4_XS lattice
codebooks, Q8_0/Q4_0/Q5_0/MXFP4 32-weight blocks), cross-checked against
the reference engine's `quant_blocks.cuh`/`weight_tile.cuh` for ambiguity
resolution only. All decode math is independently re-derived in Rust
(`engine/engine-quant`), no transliteration.

Key layout facts (verified against real bytes):

- **Q8_0**: 34 B/block = f16 `d` + 32×i8.
- **Q4_K**: 144 B = f16 `d` + f16 `dmin` + 12 B packed scales/mins +
  128 B nibbles. 6-bit sub-block scale/min unpack: `j < 4` direct,
  `j >= 4` split across bytes.
- **Q5_K**: 176 B = Q4_K + 32 B 5th-bit plane.
- **Q6_K**: 210 B = 128 B low-nibble + 64 B 2-bit plane + 16×i8 scales +
  f16 `d` at offset 208. Interleaved `ql`/`qh`/scale indexing per
  32-weight group.
- **IQ4_NL**: 18 B/block = f16 `d` + 16 B codebook indices. Codebook from
  the two lattice words `0xF6EADDCFBFAD9881` / `0x7159453526190D01`.
- **IQ4_XS**: 136 B = f16 `d` + 6 B per-32 6-bit scales (4-bit low field
  in `scales_l`, 2-bit high field in `scales_h`) + 128 B codebook indices.
  `dl = d * (ls - 32)`.
- **MXFP4**: 17 B/block = e8m0 scale + 16 B nibbles.
- **f16 scales** everywhere (K-quants, Q*_0, IQ4): standard IEEE half →
  f32, incl. subnormals.

## Historical note (superseded)

The original notes concluded type 8 was "not among the tested
hypotheses" after scoring H1 (32×i8, f16 scale first — i.e. exactly
Q8_0) as garbage. That scoring was wrong; the hypothesis list did
contain the correct layout. Lesson recorded: validate the probe harness
itself (e.g. against a synthetic block with known values) before
trusting its verdicts on real tensors.
