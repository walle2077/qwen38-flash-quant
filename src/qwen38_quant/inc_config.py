from __future__ import annotations

import copy
from typing import Any

# vLLM v0.35.0 loads MTP layer 0 as `model.layers.48.*` (or aliases `model.layers.0.self_attn.*`
# inside the standalone Qwen4ExpMTP runner). Removing `.*mtp.*` without pinning these non-expert
# submodules back to 16-bit causes INCConfig to expect INT4 `qweight` on BF16 MTP projections.
MTP_BF16_EXTRA_CONFIG_ENTRIES: dict[str, dict[str, Any]] = {
    ".*fc_embedding.*": {"bits": 16, "data_type": "fp"},
    ".*fc_hidden.*": {"bits": 16, "data_type": "fp"},
    "model.fc_embedding": {"bits": 16, "data_type": "fp"},
    "model.fc_hidden": {"bits": 16, "data_type": "fp"},
    "model.hyper_connection_mixer": {"bits": 16, "data_type": "fp"},
    "model.layers.48.attn_hyper_connection": {"bits": 16, "data_type": "fp"},
    "model.layers.48.mlp.gate": {"bits": 16, "data_type": "fp"},
    "model.layers.48.mlp.shared_expert": {"bits": 16, "data_type": "fp"},
    "model.layers.48.mlp.shared_expert.down_proj": {"bits": 16, "data_type": "fp"},
    "model.layers.48.mlp.shared_expert.gate_up_proj": {"bits": 16, "data_type": "fp"},
    "model.layers.48.mlp.shared_expert_gate": {"bits": 16, "data_type": "fp"},
    "model.layers.48.mlp_hyper_connection": {"bits": 16, "data_type": "fp"},
    "model.layers.48.self_attn": {"bits": 16, "data_type": "fp"},
    "model.layers.48.self_attn.o_proj": {"bits": 16, "data_type": "fp"},
    "model.layers.48.self_attn.qkv_proj": {"bits": 16, "data_type": "fp"},
}


def patch_mtp_extra_config(extra_config: dict[str, Any]) -> dict[str, Any]:
    updated = copy.deepcopy(extra_config)
    updated.pop(".*mtp.*", None)
    for key, val in MTP_BF16_EXTRA_CONFIG_ENTRIES.items():
        updated[key] = dict(val)
    return updated


def build_vllm_inc_extra_config(
    base_extra: dict[str, Any],
    all_attn_prefixes: list[str],
    quantized_w8_prefixes: set[str],
    qsa_layer_ids: list[int],
) -> dict[str, Any]:
    ec = patch_mtp_extra_config(base_extra)
    # Upstream AutoRound puts `.*linear_attn.*` and `.*self_attn.*` at 16-bit. In vLLM v0.35.0,
    # regex matching runs before exact fused-name lookup, forcing `MergedColumnParallelLinear`
    # (`in_proj_qkvz`, `qkv_proj`) into `UnquantizedLinearMethod` and crashing weight loading
    # with `AttributeError: 'MergedColumnParallelLinear' object has no attribute 'data'`.
    ec.pop(".*linear_attn.*", None)
    ec.pop(".*self_attn.*", None)

    w8_entry = {"bits": 8, "group_size": 128, "sym": True, "data_type": "int"}
    bf16_fp = {"bits": 16, "data_type": "fp"}
    bf16_float = {"bits": 16, "data_type": "float"}

    # `in_proj_a/b` control GatedDeltaNet exponential state decay and write strength (11.25 MiB total);
    # `indexer` selects top-k sparse KV blocks in QSA (40.55 MiB total). Both stay in BF16.
    for rx, val in (
        (".*in_proj_a.*", bf16_float),
        (".*in_proj_b.*", bf16_float),
        (".*in_proj_ba.*", bf16_float),
        (".*indexer.*", bf16_float),
        (".*mtp\\.layers\\.0\\.self_attn.*", bf16_fp),
        ("mtp\\..*self_attn.*", bf16_fp),
    ):
        ec[rx] = dict(val)

    # Main model layer 0 is always GatedDeltaNet (`linear_attn`), never `self_attn`; any `layers.0.self_attn`
    # lookup inside vLLM belongs to the single-layer `Qwen4ExpMTP` draft model, whose attention remains BF16.
    for mtp_base in (
        "mtp.layers.0.self_attn",
        "language_model.model.layers.48.self_attn",
        "model.layers.48.self_attn",
        "language_model.model.layers.0.self_attn",
        "model.layers.0.self_attn",
        "model.language_model.layers.0.self_attn",
    ):
        for sfx in (
            "",
            ".indexer",
            ".indexer.index_qk_proj",
            ".q_proj",
            ".k_proj",
            ".v_proj",
            ".qkv_proj",
            ".o_proj",
        ):
            ec[f"{mtp_base}{sfx}"] = dict(bf16_fp)

    for lid in range(48):
        if lid in qsa_layer_ids:
            for root in ("model.language_model.layers", "language_model.model.layers"):
                ec[f"{root}.{lid}.self_attn.indexer"] = dict(bf16_fp)
                ec[f"{root}.{lid}.self_attn.indexer.index_qk_proj"] = dict(bf16_fp)
        else:
            for root in ("model.language_model.layers", "language_model.model.layers"):
                ec[f"{root}.{lid}.linear_attn.in_proj_a"] = dict(bf16_fp)
                ec[f"{root}.{lid}.linear_attn.in_proj_b"] = dict(bf16_fp)
                ec[f"{root}.{lid}.linear_attn.in_proj_ba"] = dict(bf16_fp)

    for pref in all_attn_prefixes:
        alt_pref = pref.replace("model.language_model.", "language_model.model.", 1)
        entry = w8_entry if pref in quantized_w8_prefixes else bf16_float
        ec[pref] = dict(entry)
        ec[alt_pref] = dict(entry)
        if pref.endswith(".linear_attn.in_proj_qkv"):
            fused_p = pref[: -len("in_proj_qkv")] + "in_proj_qkvz"
            ec[fused_p] = dict(entry)
            ec[fused_p.replace("model.language_model.", "language_model.model.", 1)] = (
                dict(entry)
            )
        elif pref.endswith(".self_attn.q_proj"):
            fused_q = pref[: -len("q_proj")] + "qkv_proj"
            ec[fused_q] = dict(entry)
            ec[fused_q.replace("model.language_model.", "language_model.model.", 1)] = (
                dict(entry)
            )

    return ec
