# QUANT_NOTES — Qwen4-35B-A3B quantization landscape

Working notes for the dequant work item. Everything here was measured
against the actual shard files (`Qwen4-35B-A3B/UD-IQ4_XS/*.gguf`), not
assumed.

## Tensor census (shard 1, 911 tensors)

Bytes-per-weight derived from offset gaps between consecutive tensors:

| Type ID | B/weight | ≈ bpw | Tensors | Example tensors | Likely format |
|---------|----------|-------|---------|-----------------|---------------|
| 0  | 4.0    | 32   | 335 | `blk.N.hc_*_norm`, `ffn_gate_inp` | F32 (verified) |
| 1  | 2.0    | 16   | 1   | `blk.1.ple_conv1d` | F16 |
| 8  | 1.0625 | 8.5  | 302 | `blk.N.hc_*_inject`, `ssm_beta_alpha` | **UNRESOLVED** |
| 12 | 0.5625 | 4.5  | 40  | `blk.N.ffn_down_exps` | ≈ IQ4_NL |
| 13 | 0.6875 | 5.5  | 47  | `blk.N.attn_qkv_gate` | ≈ Q5_K |
| 14 | 0.8203 | 6.5  | 81  | `blk.N.hc_*_up` | ≈ Q6_K |
| 23 | 0.53125| 4.25 | 80  | `blk.N.ffn_gate_exps`, `ffn_up_exps` | IQ4_XS (the headline quant) |
| 30 | 2.0    | 16   | 24  | `blk.N.ple_key`, `indexer.k_proj` | ≈ BF16 |

File-level: `general.file_type = 30`, `split.count = 2`, 912 tensors/split.
This is Unsloth *dynamic* quantization: different tensors get different
formats based on sensitivity, which is why five quant types coexist.

## Type 8 (8.5 bpw, 302 tensors) — UNRESOLVED, do not guess

Tested against `blk.0.hc_attn_down_inject.weight` (8192×260), scored by
dequantized-weight plausibility (mean ≈ 0, small std, sane range):

| Hypothesis | Layout | Result |
|------------|--------|--------|
| H1 | 32×i8, f16 scale FIRST | garbage (std ~6e5) |
| H4 | 32×i8, f16 scale LAST | mean -0.007, std 6.28 — too large |
| H2 | 64×i8, f32 scale FIRST | garbage |
| H5 | 64×i8, f32 scale LAST | mean -0.0002, std 0.23 — best but range ±19 too wide |
| H6 | 32×fp8-e4m3, f16 scale FIRST | garbage |
| H7 | 32×fp8-e4m3, f16 scale LAST | std 5.6, max 641 — rejected |

Scale-sanity discriminator (fraction of scale slots decoding to plausible
magnitudes): H4 ≈ 51%, H5 ≈ 5% — neither is the clean ~100% a correct
layout produces.

**Conclusion:** the true layout is not among the tested hypotheses. Do
NOT ship a guessed layout — a wrong dequant silently corrupts every
weight it touches. Resolve by:
1. Deriving the layout from the public GGUF/GGML format documentation for
   the type id (clean-room source: format specs only).
2. Verifying with the scale-sanity discriminator (must be ~100%) AND
   dequantized-weight statistics AND, eventually, the parity gate
   (perplexity vs. the reference, `tools/rsi`).

## Plan for the other quant types (public format docs only)

- **Q5_K / Q6_K (types 13/14):** superblock formats (256-weight
  superblocks, sub-block scales/mins). Well-documented; implement from
  the public K-quant descriptions, verify with the discriminators above.
- **IQ4_NL (type 12):** 32-weight blocks, small fixed codebook. Small
  codebook is public; verify statistically.
- **IQ4_XS (type 23):** lattice codebook (larger, generated). Highest
  risk; do last, with the full parity gate as the acceptance test.

## Ordering rule

Dequant implementations land one type at a time, each gated by:
1. Scale/structure discriminator ≈ 100%.
2. Dequantized weight statistics plausible (trained-weight-like).
3. End-to-end: once all types used by layer 0 decode, layer-0 forward
   output must be finite and causality-preserving (as the DFlash2 test
   does), and eventually perplexity within tolerance of the reference.