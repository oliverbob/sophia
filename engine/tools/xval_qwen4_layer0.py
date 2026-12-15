#!/usr/bin/env python3
"""Cross-validate the Rust engine's Qwen4 layer-0 forward against the
public HuggingFace transformers reference implementation (Apache 2.0).

Prerequisite — dump artifacts from the Rust side (release build):

    cargo test -p engine-forward --test qwen4_layer0 dump_layer0 --release

then run:

    python3 engine/tools/xval_qwen4_layer0.py

The script rebuilds layer 0 (GatedResidual ×2, GatedDeltaNet, MoE) from
the dumped dequantized weights, mirrors the Rust layer's sequential
forward over 8 tokens using HF's own primitives (causal_conv1d_update,
torch_recurrent_gated_delta_rule), and compares against the Rust
outputs. Exits 0 on success, 1 on mismatch.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from transformers.models.qwen4_moe.configuration_qwen4_moe import (
    Qwen4MoeTextConfig,
)
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeTextGatedDeltaNet,
    Qwen4MoeTextGatedResidual,
    Qwen4MoeTextSparseMoeBlock,
    causal_conv1d_update,
    torch_recurrent_gated_delta_rule,
)

DUMP = Path(__file__).resolve().parent.parent / "engine-forward" / "target" / "qwen4-xval"

# Model constants (public Qwen4-35B-A3B config; verified against GGUF).
HIDDEN = 2048
HC_WIDTH = 8192
NUM_V_HEADS = 32
K_HEAD_DIM = 128
V_HEAD_DIM = 128
NUM_K_HEADS = 16
KEY_DIM = NUM_K_HEADS * K_HEAD_DIM  # 2048
VALUE_DIM = NUM_V_HEADS * V_HEAD_DIM  # 4096
CONV_DIM = KEY_DIM * 2 + VALUE_DIM  # 8192
CONV_KERNEL = 4
NUM_EXPERTS = 256
TOP_K = 8
MOE_INTER = 512
SHARED_INTER = 512
HC_COUNT = 4
LOWRANK = 256
N_TOKENS = 8


def load(manifest: dict, name: str) -> torch.Tensor:
    entry = manifest[name]
    arr = np.fromfile(DUMP / entry["file"], dtype="<f4")
    return torch.from_numpy(arr.reshape(entry["shape"])).float()


def build_config() -> Qwen4MoeTextConfig:
    layer_types = []
    for g in range(10):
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
        linear_num_key_heads=NUM_K_HEADS,
        linear_key_head_dim=K_HEAD_DIM,
        linear_num_value_heads=NUM_V_HEADS,
        linear_value_head_dim=V_HEAD_DIM,
        linear_conv_kernel_dim=CONV_KERNEL,
        num_experts=NUM_EXPERTS,
        num_experts_per_tok=TOP_K,
        moe_intermediate_size=MOE_INTER,
        shared_expert_intermediate_size=SHARED_INTER,
        hc_count=HC_COUNT,
        hc_lowrank=LOWRANK,
        rms_norm_eps=1e-6,
        output_gate_type="sigmoid",
        hidden_act="silu",
    )


def main() -> int:
    manifest = json.loads((DUMP / "manifest.json").read_text())
    cfg = build_config()
    torch.manual_seed(0)

    attn_hc = Qwen4MoeTextGatedResidual(cfg)
    ffn_hc = Qwen4MoeTextGatedResidual(cfg)
    dnet = Qwen4MoeTextGatedDeltaNet(cfg, 0)
    moe = Qwen4MoeTextSparseMoeBlock(cfg)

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
    dnet.load_state_dict(
        {
            "in_proj_qkv.weight": load(manifest, "deltanet.in_proj_qkv.weight"),
            "in_proj_z.weight": load(manifest, "deltanet.in_proj_z.weight"),
            "in_proj_b.weight": load(manifest, "deltanet.in_proj_b.weight"),
            "in_proj_a.weight": load(manifest, "deltanet.in_proj_a.weight"),
            "conv1d.weight": load(manifest, "deltanet.conv1d.weight"),
            "dt_bias": load(manifest, "deltanet.dt_bias"),
            "A_log": load(manifest, "deltanet.A_log"),
            "norm.weight": load(manifest, "deltanet.norm.weight"),
            "out_proj.weight": load(manifest, "deltanet.out_proj.weight"),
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

    stream = load(manifest, "input_stream").reshape(1, 1, HC_WIDTH)
    conv_state = torch.zeros(1, CONV_DIM, CONV_KERNEL - 1)
    rec_state = torch.zeros(1, NUM_V_HEADS, K_HEAD_DIM, V_HEAD_DIM)

    outs = []
    for _ in range(N_TOKENS):
        mixed, hyper_in, inj = attn_hc(stream)

        # DeltaNet step mirroring Qwen4MoeTextGatedDeltaNet.forward.
        qkv = dnet.in_proj_qkv(mixed)
        z = dnet.in_proj_z(mixed)
        b = dnet.in_proj_b(mixed)
        a = dnet.in_proj_a(mixed)
        qkv_c = causal_conv1d_update(
            qkv.transpose(1, 2),
            conv_state,
            dnet.conv1d.weight.squeeze(1),
            None,
            activation="silu",
        ).transpose(1, 2)
        q, k, v = torch.split(qkv_c, [KEY_DIM, KEY_DIM, VALUE_DIM], dim=-1)
        q = q.reshape(1, 1, NUM_K_HEADS, K_HEAD_DIM)
        k = k.reshape(1, 1, NUM_K_HEADS, K_HEAD_DIM)
        v = v.reshape(1, 1, NUM_V_HEADS, V_HEAD_DIM)
        beta = b.sigmoid()
        g = -dnet.A_log.float().exp() * F.softplus(a.float() + dnet.dt_bias)
        core, rec_state = torch_recurrent_gated_delta_rule(
            q,
            k,
            v,
            g=g,
            beta=beta,
            initial_state=rec_state,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
        )
        core = dnet.norm(core.reshape(1, 1, NUM_V_HEADS, V_HEAD_DIM), z.reshape(1, 1, NUM_V_HEADS, V_HEAD_DIM))
        attn_out = dnet.out_proj(core.reshape(1, 1, VALUE_DIM))
        stream = hyper_in + (attn_out.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)

        mixed2, hyper_in2, inj2 = ffn_hc(stream)
        ffn_out = moe(mixed2)
        stream = hyper_in2 + (ffn_out.unsqueeze(-2) * inj2.unsqueeze(-1)).flatten(-2)
        outs.append(stream)

    got = torch.cat(outs, dim=0).reshape(N_TOKENS, HC_WIDTH)
    expected = load(manifest, "expected_outputs").numpy()
    got_np = got.detach().numpy()

    diff = np.abs(expected - got_np)
    denom = np.abs(expected) + 1e-6
    rel = diff / denom
    print(f"tokens: {N_TOKENS}  width: {HC_WIDTH}")
    print(f"max abs diff: {diff.max():.3e}   max rel diff: {rel.max():.3e}")
    print(f"mean abs diff: {diff.mean():.3e}")

    # Absolute tolerance: fp32 accumulation-order noise dominates; relative
    # error is meaningless for near-zero elements.
    ok = diff.max() < 1e-3
    if ok:
        print("XVAL PASS: Rust layer-0 forward matches the HF reference")
        return 0
    print("XVAL FAIL: outputs diverge beyond tolerance")
    # Localize the divergence.
    bad = np.argwhere(diff > 1e-2)
    print(f"first bad elements (token, idx): {bad[:5].tolist()}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
