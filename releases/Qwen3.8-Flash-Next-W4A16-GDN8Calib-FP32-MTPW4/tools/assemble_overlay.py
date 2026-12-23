#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Selective upstream download and Docker-safe hardlink overlay assembly for
Qwen3.8-Flash-Next delta checkpoints (`GDN8Calib-FP32-MTPW4`, `MTP-INT4-MSE`,
and optional `FP8` / `NVFP4` N-gram embedding `model-00016-of-00017.safetensors` overlays).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any

UPSTREAM_BASE_HF_REPO = "Intel/Qwen3.8-Flash-Next-W4A16-AutoRound"
UPSTREAM_BASE_MS_REPO = "Intel/Qwen3.8-Flash-Next-W4A16-AutoRound"
UPSTREAM_BASE_REVISION = "4c67bf686b7f7fd386bae6b07ab59e8ff1d5b897"

PRESETS: dict[str, dict[str, Any]] = {
    "gdn8calib-mtpw4": {
        "hf_delta_repo": "nh567/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4",
        "ms_delta_repo": "QoHpKY/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4",
        "base_allow_patterns_with_ple": [
            "model-00016-of-00017.safetensors",
            "model-00017-of-00017.safetensors",
            "*.json",
            "*.jinja",
            "*.tiktoken",
            "*.txt",
            "LICENSE*",
        ],
        "base_allow_patterns_without_ple": [
            "model-00017-of-00017.safetensors",
            "*.json",
            "*.jinja",
            "*.tiktoken",
            "*.txt",
            "LICENSE*",
        ],
        "base_ignore_patterns": [
            "model-00001-of-00017.safetensors",
            "model-0000[3-9]-of-00017.safetensors",
            "model-0001[0-5]-of-00017.safetensors",
            "model_extra_tensors.safetensors",
        ],
    },
    "mtp-int4-mse": {
        "hf_delta_repo": "nh567/Qwen3.8-Flash-Next-W4A16-AutoRound-MTP-INT4-MSE",
        "ms_delta_repo": "QoHpKY/Qwen3.8-Flash-Next-W4A16-AutoRound-MTP-INT4-MSE",
        "base_allow_patterns_with_ple": None,
        "base_allow_patterns_without_ple": None,
        "base_ignore_patterns": [
            "model_extra_tensors.safetensors",
        ],
    },
}

SKIP_OVERLAY_FILENAMES = {
    "SHA256SUMS",
    "DERIVATION.txt",
    "upload_release.py",
    "README.md",
    "README_zh.md",
}

REQUIRED_CHECKPOINT_FILES = (
    "config.json",
    "model.safetensors.index.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
)


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_sha256sums_file(directory: Path) -> list[str]:
    manifest = directory / "SHA256SUMS"
    if not manifest.is_file():
        return []
    verified: list[str] = []
    for raw_line in manifest.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            raise ValueError(f"Malformed SHA256SUMS line in {manifest}: {raw_line!r}")
        expected_hex, rel_str = parts[0], parts[1].lstrip("*").strip()
        target = directory / rel_str
        if not target.is_file():
            raise FileNotFoundError(
                f"Missing file listed in {manifest}: {rel_str} ({target})"
            )
        actual_hex = compute_sha256(target)
        if actual_hex != expected_hex:
            raise RuntimeError(
                f"SHA-256 mismatch for {target}: expected {expected_hex}, got {actual_hex}"
            )
        verified.append(rel_str)
    return verified


def validate_distinct_directories(
    named_dirs: list[tuple[str, Path]],
    *,
    allow_child_pairs: set[tuple[str, str]] | None = None,
) -> None:
    allowed = allow_child_pairs or set()
    resolved = [(label, p.resolve()) for label, p in named_dirs]
    for i in range(len(resolved)):
        for j in range(i + 1, len(resolved)):
            n1, p1 = resolved[i]
            n2, p2 = resolved[j]
            if p1 == p2:
                raise ValueError(
                    f"{n1} ({p1}) and {n2} ({p2}) must be distinct, non-nested directories"
                )
            if p1 in p2.parents and (n1, n2) in allowed:
                continue
            if p2 in p1.parents and (n2, n1) in allowed:
                continue
            if p1 in p2.parents or p2 in p1.parents:
                raise ValueError(
                    f"{n1} ({p1}) and {n2} ({p2}) must be distinct, non-nested directories"
                )


def hardlink_or_copy_regular(src: Path, dst: Path) -> str:
    real_src = src.resolve(strict=True)
    if not real_src.is_file():
        raise FileNotFoundError(
            f"Expected regular file source, got: {src} -> {real_src}"
        )
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.link(real_src, dst)
        return "hardlink"
    except OSError:
        shutil.copy2(real_src, dst)
        return "copy"


def _eligible_checkpoint_files(directory: Path) -> list[Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Directory does not exist: {directory}")
    selected: list[Path] = []
    for entry in sorted(directory.iterdir(), key=lambda p: p.name):
        name = entry.name
        if (
            name.startswith(".")
            or name.endswith(".bak")
            or name in SKIP_OVERLAY_FILENAMES
        ):
            continue
        if entry.is_dir() and not entry.is_symlink():
            continue
        real = entry.resolve(strict=True)
        if real.is_file():
            selected.append(entry)
    return selected


def verify_assembled_checkpoint(output_dir: Path) -> dict[str, Any]:
    for req in REQUIRED_CHECKPOINT_FILES:
        p = output_dir / req
        if p.is_symlink():
            raise RuntimeError(
                f"Assembled checkpoint file {p} is a symlink (breaks Docker single-dir mounts)"
            )
        if not p.is_file():
            raise FileNotFoundError(f"Assembled checkpoint missing required file: {p}")

    cfg = json.loads((output_dir / "config.json").read_text(encoding="utf-8"))
    idx = json.loads(
        (output_dir / "model.safetensors.index.json").read_text(encoding="utf-8")
    )
    weight_map: dict[str, str] = idx.get("weight_map", {})
    if not weight_map:
        raise RuntimeError("model.safetensors.index.json contains an empty weight_map")

    referenced_shards = sorted(set(weight_map.values()))
    total_shard_bytes = 0
    for shard_name in referenced_shards:
        sp = output_dir / shard_name
        if sp.is_symlink():
            raise RuntimeError(
                f"Referenced weight shard {sp} is a symlink (breaks Docker single-dir mounts)"
            )
        if not sp.is_file():
            raise FileNotFoundError(
                f"Referenced weight shard {shard_name} missing in {output_dir}"
            )
        sz = sp.stat().st_size
        if sz <= 0:
            raise RuntimeError(f"Referenced weight shard {sp} is empty (0 bytes)")
        total_shard_bytes += sz

    text_cfg = cfg.get("text_config", cfg)
    ple_dtype = text_cfg.get("ple_embedding_dtype")
    ple_prefix = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
    if ple_dtype == "float8_e4m3fn":
        req_key = f"{ple_prefix}.weight_scale"
        if req_key not in weight_map:
            raise RuntimeError(
                f"config.json sets ple_embedding_dtype='float8_e4m3fn' but {req_key} is missing from weight_map"
            )
    elif ple_dtype == "nvfp4":
        req_global = f"{ple_prefix}.weight_scale_2"
        req_block = f"{ple_prefix}.shard_0.weight_scale"
        if req_global not in weight_map or req_block not in weight_map:
            raise RuntimeError(
                f"config.json sets ple_embedding_dtype='nvfp4' but {req_global} or {req_block} is missing from weight_map"
            )

    return {
        "output_dir": str(output_dir),
        "referenced_shards": len(referenced_shards),
        "total_shard_bytes": total_shard_bytes,
        "total_shard_gib": round(total_shard_bytes / (1024**3), 3),
        "ple_embedding_dtype": ple_dtype or "bfloat16",
    }


def selective_download(
    *,
    source: str,
    preset: str,
    base_dir: Path,
    delta_dir: Path,
    skip_base_ple: bool = False,
    include_optional_fp8_ple: bool = False,
    base_repo_override: str | None = None,
    delta_repo_override: str | None = None,
    base_revision: str = UPSTREAM_BASE_REVISION,
) -> None:
    if preset not in PRESETS:
        raise ValueError(f"Unknown preset {preset!r}; choose from {sorted(PRESETS)}")
    pinfo = PRESETS[preset]
    allow_key = (
        "base_allow_patterns_without_ple"
        if skip_base_ple
        else "base_allow_patterns_with_ple"
    )
    allow_patterns: list[str] | None = pinfo[allow_key]
    ignore_patterns: list[str] = list(pinfo["base_ignore_patterns"])
    if skip_base_ple and "model-00016-of-00017.safetensors" not in ignore_patterns:
        ignore_patterns.append("model-00016-of-00017.safetensors")
    delta_ignore_patterns: list[str] | None = (
        None if include_optional_fp8_ple else ["optional_ple_fp8/*"]
    )

    base_dir.mkdir(parents=True, exist_ok=True)
    delta_dir.mkdir(parents=True, exist_ok=True)

    if source == "hf":
        from huggingface_hub import snapshot_download

        base_repo = base_repo_override or UPSTREAM_BASE_HF_REPO
        delta_repo = delta_repo_override or pinfo["hf_delta_repo"]
        snapshot_download(
            repo_id=base_repo,
            revision=base_revision,
            local_dir=str(base_dir),
            allow_patterns=allow_patterns,
            ignore_patterns=ignore_patterns,
        )
        snapshot_download(
            repo_id=delta_repo,
            local_dir=str(delta_dir),
            ignore_patterns=delta_ignore_patterns,
        )
    elif source == "modelscope":
        from modelscope.hub.snapshot_download import (
            snapshot_download as ms_snapshot_download,
        )

        base_repo = base_repo_override or UPSTREAM_BASE_MS_REPO
        delta_repo = delta_repo_override or pinfo["ms_delta_repo"]
        ms_snapshot_download(
            model_id=base_repo,
            local_dir=str(base_dir),
            allow_file_pattern=allow_patterns,
            ignore_file_pattern=ignore_patterns,
        )
        ms_snapshot_download(
            model_id=delta_repo,
            local_dir=str(delta_dir),
            ignore_file_pattern=delta_ignore_patterns,
        )
    else:
        raise ValueError(
            f"Unsupported download source {source!r}; expected 'hf' or 'modelscope'"
        )


def assemble_checkpoint_overlay(
    *,
    base_dir: Path,
    delta_dir: Path,
    output_dir: Path,
    ple_dir: Path | None = None,
    verify_sha256: bool = True,
) -> dict[str, Any]:
    named_dirs = [
        ("base_dir", base_dir),
        ("delta_dir", delta_dir),
        ("output_dir", output_dir),
    ]
    if ple_dir is not None:
        named_dirs.append(("ple_dir", ple_dir))
    validate_distinct_directories(
        named_dirs,
        allow_child_pairs={("delta_dir", "ple_dir")},
    )

    verified_delta_files: list[str] = []
    verified_ple_files: list[str] = []
    if verify_sha256:
        verified_delta_files = verify_sha256sums_file(delta_dir)
        if ple_dir is not None:
            verified_ple_files = verify_sha256sums_file(ple_dir)

    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    counts = {"hardlink": 0, "copy": 0}
    layers: list[Path] = [base_dir, delta_dir]
    if ple_dir is not None:
        layers.append(ple_dir)

    for layer_dir in layers:
        for src_entry in _eligible_checkpoint_files(layer_dir):
            mode = hardlink_or_copy_regular(src_entry, output_dir / src_entry.name)
            counts[mode] += 1

    summary = verify_assembled_checkpoint(output_dir)
    summary["link_counts"] = counts
    summary["verified_delta_sha256_count"] = len(verified_delta_files)
    summary["verified_ple_sha256_count"] = len(verified_ple_files)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Selectively download unchanged upstream shards and assemble a Docker-safe "
            "hardlink checkpoint directory for vLLM v0.35.0."
        )
    )
    parser.add_argument(
        "--preset",
        choices=sorted(PRESETS),
        default="gdn8calib-mtpw4",
        help="Delta preset controlling selective upstream allow/ignore patterns.",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Shorthand for `--download-source hf` when `--download-source` is not explicitly set.",
    )
    parser.add_argument(
        "--download-source",
        choices=("none", "hf", "modelscope"),
        default="none",
        help="Optionally download missing base/delta files from HuggingFace ('hf') or ModelScope ('modelscope').",
    )
    parser.add_argument(
        "--fp8-ple",
        action="store_true",
        help=(
            "Use the pre-converted FP8 N-gram embedding table under `<delta-dir>/optional_ple_fp8` "
            "(47.68 GiB) and skip downloading upstream 95.37 GiB 16-bit model-00016-of-00017.safetensors."
        ),
    )
    parser.add_argument(
        "--base-dir",
        type=Path,
        required=True,
        help="Local directory holding Intel/Qwen3.8-Flash-Next-W4A16-AutoRound files.",
    )
    parser.add_argument(
        "--delta-dir",
        type=Path,
        required=True,
        help="Local directory holding the downloaded delta overlay repository.",
    )
    parser.add_argument(
        "--ple-dir",
        type=Path,
        default=None,
        help="Optional directory holding quantized FP8 or NVFP4 model-00016-of-00017.safetensors + config/index overrides.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Target self-contained checkpoint directory to assemble with hardlinks.",
    )
    parser.add_argument(
        "--skip-sha256",
        action="store_true",
        help="Skip SHA256SUMS digest verification when re-assembling an already verified local directory.",
    )
    args = parser.parse_args()

    if args.fp8_ple and args.ple_dir is not None:
        parser.error("--fp8-ple and --ple-dir are mutually exclusive")

    download_source = args.download_source
    if args.download and download_source == "none":
        download_source = "hf"

    ple_dir = args.delta_dir / "optional_ple_fp8" if args.fp8_ple else args.ple_dir
    include_optional_fp8_ple = args.fp8_ple or (
        ple_dir is not None
        and ple_dir.resolve() == (args.delta_dir / "optional_ple_fp8").resolve()
    )

    if download_source != "none":
        selective_download(
            source=download_source,
            preset=args.preset,
            base_dir=args.base_dir,
            delta_dir=args.delta_dir,
            skip_base_ple=(ple_dir is not None),
            include_optional_fp8_ple=include_optional_fp8_ple,
        )

    summary = assemble_checkpoint_overlay(
        base_dir=args.base_dir,
        delta_dir=args.delta_dir,
        ple_dir=ple_dir,
        output_dir=args.output_dir,
        verify_sha256=not args.skip_sha256,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
