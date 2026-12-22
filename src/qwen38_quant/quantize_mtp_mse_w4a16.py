#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Quantize only the 512 MTP routed experts of Intel/Qwen3.8-Flash-Next-W4A16-AutoRound
into AutoRound/GPTQ-Marlin compatible symmetric W4A16 (g128) using per-group 25-point
full-range [-8, +7] MSE clipping.

All 48 main model layers remain untouched, and all non-expert MTP modules
(attention, norms, gates, shared expert, embeddings, hyper-connection mixers)
stay in BF16. Because speculative decoding verifies every drafted token against
the unchanged target model, the output token distribution is mathematically lossless.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file

MTP_EXPERT_WEIGHT_RE = re.compile(
    r"^(mtp\.layers\.0\.mlp\.experts\.\d+\.(?:gate|up|down)_proj)\.weight$"
)
GPTQ_SYMMETRIC_QZERO_WORD = 0x77777777
MIN_SCALE = 1e-7

# Non-expert MTP modules kept in BF16 when removing the broad `.*mtp.*` exclusion.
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


def quantize_linear_mse_gptq(
    weight_out_in: torch.Tensor,
    *,
    group_size: int = 128,
    alpha_min: float = 0.64,
    alpha_max: float = 1.00,
    alpha_steps: int = 25,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, float]]:
    """Quantize a [out_features, in_features] weight into GPTQ symmetric INT4.

    Per group of `group_size` input elements, searches `alpha_steps` clipping factors
    over the full 16-level signed INT4 range [-8, +7] (base scale = amax(|w|) / 7.5)
    and selects the FP16-quantized scale minimizing L2 reconstruction error.
    """
    out_features, in_features = weight_out_in.shape
    if in_features % group_size != 0:
        raise ValueError(
            f"in_features={in_features} is not divisible by group_size={group_size}"
        )
    if out_features % 8 != 0:
        raise ValueError(f"out_features={out_features} is not divisible by 8")

    # GPTQ layout transposes [out, in] -> [in, out] = [K, N].
    w = weight_out_in.to(device=device, dtype=torch.float32).T.contiguous()
    k_dim, n_dim = w.shape
    num_groups = k_dim // group_size
    g = w.view(num_groups, group_size, n_dim)

    # Full 16-level signed INT4 [-8, +7] base scale = amax(|w|) / 7.5.
    max_abs = g.abs().amax(dim=1)
    best_err = torch.full((num_groups, n_dim), float("inf"), device=device)
    best_scales = (max_abs / 7.5).clamp(min=MIN_SCALE).to(torch.float16)

    step = (alpha_max - alpha_min) / max(alpha_steps - 1, 1)
    alphas = [alpha_min + step * i for i in range(alpha_steps)]
    for alpha in alphas:
        cand_scales_fp16 = (
            (max_abs * alpha / 7.5).clamp(min=MIN_SCALE).to(torch.float16)
        )
        cand_scales = cand_scales_fp16.to(torch.float32)
        q = torch.round(g / cand_scales.unsqueeze(1)).clamp(-8.0, 7.0)
        recon = q * cand_scales.unsqueeze(1)
        err = (recon - g).square().mean(dim=1)
        improved = err < best_err
        best_err = torch.where(improved, err, best_err)
        best_scales = torch.where(improved, cand_scales_fp16, best_scales)

    scales_f32 = best_scales.to(torch.float32)
    signed_q = torch.round(g / scales_f32.unsqueeze(1)).clamp(-8.0, 7.0)
    recon = signed_q * scales_f32.unsqueeze(1)

    diff = recon - g
    metrics = {
        "sq_err": float(diff.square().sum().item()),
        "sq_ref": float(g.square().sum().item()),
        "abs_err": float(diff.abs().sum().item()),
        "abs_ref": float(g.abs().sum().item()),
        "dot": float((g * recon).sum().item()),
        "sq_hat": float(recon.square().sum().item()),
        "max_abs": float(diff.abs().max().item()),
    }

    # Pack unsigned 4-bit codes (signed + 8 in [0..15]) along K into int32 [K//8, N].
    u4 = (signed_q.to(torch.int32) + 8).reshape(k_dim, n_dim)
    u4_blocks = u4.view(k_dim // 8, 8, n_dim)
    shifts = torch.arange(0, 32, 4, device=device, dtype=torch.int32).view(1, 8, 1)
    qweight = (u4_blocks << shifts).sum(dim=1, dtype=torch.int32).contiguous()

    # GPTQ symmetric qzeros: 8 packed nibbles of 7 (vLLM/Marlin adds +1 -> zero=8).
    qzeros = torch.full(
        (num_groups, n_dim // 8),
        GPTQ_SYMMETRIC_QZERO_WORD,
        dtype=torch.int32,
        device=device,
    )

    return qweight.cpu(), best_scales.contiguous().cpu(), qzeros.cpu(), metrics


def patch_extra_config(extra_config: dict[str, Any]) -> dict[str, Any]:
    updated = copy.deepcopy(extra_config)
    updated.pop(".*mtp.*", None)
    for key, val in MTP_BF16_EXTRA_CONFIG_ENTRIES.items():
        updated[key] = dict(val)
    return updated


def validate_mtp_quantize_paths(
    source_dir: Path,
    delta_dir: Path,
    overlay_dir: Path | None,
    group_size: int,
) -> None:
    if group_size != 128:
        raise ValueError(
            f"Only group_size=128 matches Intel AutoRound metadata, got {group_size}"
        )
    src_r = source_dir.resolve()
    dlt_r = delta_dir.resolve()
    dirs = [("source_dir", src_r), ("delta_dir", dlt_r)]
    if overlay_dir is not None:
        dirs.append(("overlay_dir", overlay_dir.resolve()))
    for i in range(len(dirs)):
        for j in range(i + 1, len(dirs)):
            n1, p1 = dirs[i]
            n2, p2 = dirs[j]
            if p1 == p2 or p1 in p2.parents or p2 in p1.parents:
                raise ValueError(
                    f"{n1} ({p1}) and {n2} ({p2}) must be distinct, non-nested paths"
                )


def _link_or_copy(src: Path, dst: Path, *, use_symlinks: bool = False) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if use_symlinks:
        os.symlink(src.resolve(), dst)
        return
    try:
        os.link(src.resolve(), dst)
    except OSError:
        import shutil

        shutil.copy2(src.resolve(), dst)


def build_delta_and_overlay(
    source_dir: Path,
    delta_dir: Path,
    *,
    overlay_dir: Path | None = None,
    use_symlinks: bool = False,
    group_size: int = 128,
    alpha_min: float = 0.64,
    alpha_max: float = 1.00,
    alpha_steps: int = 25,
    device_str: str = "auto",
) -> None:
    validate_mtp_quantize_paths(source_dir, delta_dir, overlay_dir, group_size)
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu")
        if device_str == "auto"
        else device_str
    )
    delta_dir.mkdir(parents=True, exist_ok=True)

    src_sidecar = source_dir / "model_extra_tensors.safetensors"
    dst_sidecar = delta_dir / "model_extra_tensors.safetensors"

    t0 = time.perf_counter()
    new_tensors: dict[str, torch.Tensor] = {}
    quantized_prefixes: list[str] = []
    agg = {
        "sq_err": 0.0,
        "sq_ref": 0.0,
        "abs_err": 0.0,
        "abs_ref": 0.0,
        "dot": 0.0,
        "sq_hat": 0.0,
        "max_abs": 0.0,
    }

    with safe_open(str(src_sidecar), framework="pt", device="cpu") as f:
        keys = list(f.keys())
        for key in keys:
            tensor = f.get_tensor(key)
            match = MTP_EXPERT_WEIGHT_RE.match(key)
            if match is None:
                new_tensors[key] = tensor
                continue
            prefix = match.group(1)
            qweight, scales, qzeros, m = quantize_linear_mse_gptq(
                tensor,
                group_size=group_size,
                alpha_min=alpha_min,
                alpha_max=alpha_max,
                alpha_steps=alpha_steps,
                device=device,
            )
            new_tensors[f"{prefix}.qweight"] = qweight
            new_tensors[f"{prefix}.scales"] = scales
            new_tensors[f"{prefix}.qzeros"] = qzeros
            quantized_prefixes.append(prefix)
            for k in ("sq_err", "sq_ref", "abs_err", "abs_ref", "dot", "sq_hat"):
                agg[k] += m[k]
            agg["max_abs"] = max(agg["max_abs"], m["max_abs"])

    if len(quantized_prefixes) != 1536:
        raise RuntimeError(
            f"Expected 1,536 MTP expert matrices (512 experts x 3), got {len(quantized_prefixes)}"
        )

    save_file(new_tensors, str(dst_sidecar))
    elapsed = time.perf_counter() - t0
    src_bytes = src_sidecar.stat().st_size
    dst_bytes = dst_sidecar.stat().st_size

    # Patch config.json
    cfg = json.loads((source_dir / "config.json").read_text(encoding="utf-8"))
    cfg["quantization_config"]["extra_config"] = patch_extra_config(
        cfg["quantization_config"]["extra_config"]
    )
    (delta_dir / "config.json").write_text(
        json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # Patch quantization_config.json if present
    src_qcfg = source_dir / "quantization_config.json"
    if src_qcfg.exists():
        qcfg = json.loads(src_qcfg.read_text(encoding="utf-8"))
        qcfg["extra_config"] = patch_extra_config(qcfg["extra_config"])
        (delta_dir / "quantization_config.json").write_text(
            json.dumps(qcfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    # Patch model.safetensors.index.json
    idx = json.loads(
        (source_dir / "model.safetensors.index.json").read_text(encoding="utf-8")
    )
    weight_map: dict[str, str] = idx["weight_map"]
    for prefix in quantized_prefixes:
        weight_map.pop(f"{prefix}.weight", None)
        weight_map[f"{prefix}.qweight"] = "model_extra_tensors.safetensors"
        weight_map[f"{prefix}.scales"] = "model_extra_tensors.safetensors"
        weight_map[f"{prefix}.qzeros"] = "model_extra_tensors.safetensors"
    meta = idx.get("metadata")
    if isinstance(meta, dict) and isinstance(meta.get("total_size"), int):
        meta["total_size"] = max(0, int(meta["total_size"]) + (dst_bytes - src_bytes))
    (delta_dir / "model.safetensors.index.json").write_text(
        json.dumps(idx, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    if overlay_dir is not None:
        overlay_dir.mkdir(parents=True, exist_ok=True)
        delta_names = {
            "model_extra_tensors.safetensors",
            "config.json",
            "quantization_config.json",
            "model.safetensors.index.json",
        }
        for item in sorted(source_dir.iterdir()):
            target = overlay_dir / item.name
            chosen = (
                (delta_dir / item.name)
                if (item.name in delta_names and (delta_dir / item.name).exists())
                else item
            )
            _link_or_copy(chosen, target, use_symlinks=use_symlinks)

    nrmse = math.sqrt(agg["sq_err"] / agg["sq_ref"])
    snr_db = 10.0 * math.log10(agg["sq_ref"] / agg["sq_err"])
    cosine = agg["dot"] / math.sqrt(agg["sq_ref"] * agg["sq_hat"])
    rel_mae = agg["abs_err"] / agg["abs_ref"]

    print(
        json.dumps(
            {
                "quantized_tensors": len(quantized_prefixes),
                "elapsed_seconds": round(elapsed, 2),
                "source_sidecar_bytes": src_bytes,
                "derived_sidecar_bytes": dst_bytes,
                "saved_gib": round((src_bytes - dst_bytes) / (1024**3), 3),
                "nrmse": round(nrmse, 6),
                "snr_db": round(snr_db, 3),
                "cosine_similarity": round(cosine, 6),
                "rel_mae": round(rel_mae, 6),
                "max_abs_error": round(agg["max_abs"], 6),
            },
            indent=2,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Quantize Qwen3.8-Flash-Next AutoRound MTP routed experts with MSE W4A16."
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        required=True,
        help="Path to Intel/Qwen3.8-Flash-Next-W4A16-AutoRound checkpoint directory.",
    )
    parser.add_argument(
        "--delta-dir",
        type=Path,
        required=True,
        help="Output directory for the 1.39 GiB delta files.",
    )
    parser.add_argument(
        "--overlay-dir",
        type=Path,
        default=None,
        help="Optional output directory for a self-contained hardlink/copy overlay ready for Docker/vLLM.",
    )
    parser.add_argument(
        "--symlink-overlay",
        action="store_true",
        help="Use symlinks instead of hardlinks/copies when building --overlay-dir.",
    )
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--alpha-min", type=float, default=0.64)
    parser.add_argument("--alpha-max", type=float, default=1.00)
    parser.add_argument("--alpha-steps", type=int, default=25)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    build_delta_and_overlay(
        source_dir=args.source_dir,
        delta_dir=args.delta_dir,
        overlay_dir=args.overlay_dir,
        use_symlinks=args.symlink_overlay,
        group_size=args.group_size,
        alpha_min=args.alpha_min,
        alpha_max=args.alpha_max,
        alpha_steps=args.alpha_steps,
        device_str=args.device,
    )


if __name__ == "__main__":
    main()
