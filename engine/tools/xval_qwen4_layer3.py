#!/usr/bin/env python3
"""Cross-validate the Rust engine's Qwen4 layer-3 (QSA full-attention)
forward against the public HuggingFace transformers reference (Apache 2.0).

Prerequisite — dump artifacts from the Rust side (release build):

    cargo test -p engine-forward --test qwen4_layer0 dump_layer3 --release

then run:

    python3 engine/tools/xval_qwen4_layer3.py

Rebuilds layer 3 (GatedResidual ×2, QSA attention with indexer, MoE) from
the dumped dequantized weights and mirrors the Rust `Qwen4Layer::prefill`
over 100 tokens. The indexer budget is reduced to 64 (matching the dump)
so group selection/pruning is exercised. Exits 0 on success, 1 on mismatch.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from transformers.masking_utils import create_compression_mask
from transformers.models.qwen4_moe.configuration_qwen4_moe import (
    Qwen4MoeTextConfig,
)
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeTextAttention,
    Qwen4MoeTextGatedResidual,
    Qwen4MoeTextRotaryEmbedding,
    Qwen4MoeTextSparseMoeBlock,
)

DUMP = (
    Path(__file__).resolve().parent.parent
    / "engine-forward"
    / "target"
    / "qwen4-xval-l3"
)

HIDDEN = 2048
HC_WIDTH = 8192
T = 100
# Must match the Rust dump test (exercises selection/pruning).
INDEXER_BUDGET = 64


def load(manifest: dict, name: str) -> torch.Tensor:
    entry = manifest[name]
    arr = np.fromfile(DUMP / entry["file"], dtype="<f4")
    return torch.from_numpy(arr.reshape(entry["shape"])).float()


def build_config():
    layer_types = []
    for _ in range(10):
        layer_types += ["linear_attention"] * 3 + ["full_attention"]
    return Qwen4MoeTextConfig(
        vocab_size=248320,
        hidden_size=HIDDEN,
        num_hidden_layers=40,
        num_attention_heads=16,
        num_key_value_heads=2,
        head_dim=256,
        full_attention_interval=4,
        layer_types=layer_types,
        linear_num_key_heads=16,
        linear_key_head_dim=128,
        linear_num_value_heads=32,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        num_experts=256,
        num_experts_per_tok=8,
        moe_intermediate_size=512,
        shared_expert_intermediate_size=512,
        hc_count=4,
        hc_lowrank=256,
        rms_norm_eps=1e-6,
        output_gate_type="sigmoid",
        hidden_act="silu",
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000000.0,
            "partial_rotary_factor": 0.25,
            "mrope_section": [11, 11, 10],
            "mrope_interleaved": True,
        },
        indexer_budget=INDEXER_BUDGET,
        indexer_compress_ratio=4,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=128,
    )


def main() -> int:
    manifest = json.loads((DUMP / "manifest.json").read_text())
    cfg = build_config()
    torch.manual_seed(0)

    attn_hc = Qwen4MoeTextGatedResidual(cfg)
    ffn_hc = Qwen4MoeTextGatedResidual(cfg)
    attn = Qwen4MoeTextAttention(cfg, 3)
    moe = Qwen4MoeTextSparseMoeBlock(cfg)
    rope = Qwen4MoeTextRotaryEmbedding(cfg)

    attn_hc.load_state_dict(
        {
            "hc_norm.weight": load(manifest, "hc_attn.norm.weight"),
            "input_mix_weight_down.weight": load(manifest, "hc_attn.down.weight"),
            "input_mix_weight_up.weight": load(manifest, "hc_attn.up.weight"),
            "block_inject_weight.weight": load(manifest, "hc_attn.inject.weight"),
        },
        strict=True,
    )
    ffn_hc.load_state_dict(
        {
            "hc_norm.weight": load(manifest, "hc_ffn.norm.weight"),
            "input_mix_weight_down.weight": load(manifest, "hc_ffn.down.weight"),
            "input_mix_weight_up.weight": load(manifest, "hc_ffn.up.weight"),
            "block_inject_weight.weight": load(manifest, "hc_ffn.inject.weight"),
        },
        strict=True,
    )
    # HF fuses the indexer q/k projections; GGUF keeps them separate.
    indexer_qk = torch.cat(
        [load(manifest, "qsa.indexer.q_proj.weight"),
         load(manifest, "qsa.indexer.k_proj.weight")],
        dim=0,
    )
    attn.load_state_dict(
        {
            "q_proj.weight": load(manifest, "qsa.q.weight"),
            "k_proj.weight": load(manifest, "qsa.k.weight"),
            "v_proj.weight": load(manifest, "qsa.v.weight"),
            "o_proj.weight": load(manifest, "qsa.o.weight"),
            "q_norm.weight": load(manifest, "qsa.q_norm.weight"),
            "k_norm.weight": load(manifest, "qsa.k_norm.weight"),
            "indexer.index_qk_proj.weight": indexer_qk,
            "indexer.q_layernorm.weight": load(manifest, "qsa.indexer.q_norm.weight"),
            "indexer.k_layernorm.weight": load(manifest, "qsa.indexer.k_norm.weight"),
        },
        strict=True,
    )
    moe.load_state_dict(
        {
            "gate.weight": load(manifest, "moe.router.weight"),
            "experts.gate_up_proj": load(manifest, "moe.gate_up_proj"),
            "experts.down_proj": load(manifest, "moe.down_proj"),
            "shared_expert.gate_proj.weight": load(manifest, "moe.shared_gate.weight"),
            "shared_expert.up_proj.weight": load(manifest, "moe.shared_up.weight"),
            "shared_expert.down_proj.weight": load(manifest, "moe.shared_down.weight"),
            "shared_expert_gate.weight": load(manifest, "moe.shared_scalar.weight"),
        },
        strict=True,
    )

    stream = load(manifest, "input_streams").reshape(1, T, HC_WIDTH)
    positions = torch.arange(T).unsqueeze(0)
    dummy = torch.zeros(1, T, HIDDEN)
    cos, sin = rope(dummy, positions)
    mask = create_compression_mask(
        config=cfg, inputs_embeds=dummy, attention_mask=None, cache=None
    )

    with torch.no_grad():
        mixed, hyper, inj = attn_hc(stream)
        attn_out, _ = attn(
            mixed, position_embeddings=(cos, sin), attention_mask=mask, cache=None
        )
        stream = hyper + (attn_out.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)
        mixed2, hyper2, inj2 = ffn_hc(stream)
        ffn_out = moe(mixed2)
        stream = hyper2 + (ffn_out.unsqueeze(-2) * inj2.unsqueeze(-1)).flatten(-2)

    got = stream.reshape(T, HC_WIDTH).numpy()
    expected = load(manifest, "expected_outputs").numpy()

    diff = np.abs(expected - got)
    print(f"tokens: {T}  width: {HC_WIDTH}  indexer_budget: {INDEXER_BUDGET}")
    print(f"max abs diff: {diff.max():.3e}   mean abs diff: {diff.mean():.3e}")

    if diff.max() < 1e-3:
        print("XVAL PASS: Rust layer-3 (QSA) forward matches the HF reference")
        return 0
    print("XVAL FAIL: outputs diverge beyond tolerance")
    bad = np.argwhere(diff > 1e-3)
    print(f"first bad elements (token, idx): {bad[:5].tolist()}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
