#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Streaming FP8 (`float8_e4m3fn`) and NVFP4 (`nvfp4`) exporter for the 51.20B
Layer-2 N-gram `per_layer_embeddings` (PLE) file (`model-00016-of-00017.safetensors`)
of Qwen3.8-Flash-Next on stock `vLLM v0.35.0` (`SM80+` Ampere/Hopper/Blackwell;
zero hardware FP8/FP4 required).

Serialized tensor layout matches `vllm/models/qwen4_exp/{common,nvidia}/ngram_embedding.py`:
- `--format fp8` (`text_config.ple_embedding_dtype = "float8_e4m3fn"`, 47.68 GiB):
  * `...ngram_embedding.shard_{0..127}.weight`: `torch.float8_e4m3fn` `[rows, 160]`
  * `...ngram_embedding.weight_scale`: `torch.float32` `[1]` (global decode multiplier)
- `--format nvfp4` (`text_config.ple_embedding_dtype = "nvfp4"`, 26.82 GiB):
  * `...ngram_embedding.shard_{0..127}.weight`: `torch.uint8` `[rows, 80]` (packed E2M1:
    low nibble = even column, high nibble = odd column)
  * `...ngram_embedding.shard_{0..127}.weight_scale`: `torch.float8_e4m3fn` `[rows, 10]`
    (per-16-element E4M3FN block scale selected via MSE grid search)
  * `...ngram_embedding.weight_scale_2`: `torch.float32` `[1]` (ModelOpt decode multiplier
    `global_amax / (6.0 * 448.0)` multiplied in `_lookup_nvfp4_ple_embedding_kernel`)

Uses an 8-byte-aligned streaming `safetensors` writer so converting the 95.37 GiB
BF16 shard requires < 2.5 GiB peak host RAM.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import re
import struct
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

try:
    from qwen38_quant.assemble_overlay import (
        assemble_checkpoint_overlay,
        compute_sha256,
        validate_distinct_directories,
    )
except ModuleNotFoundError:
    import sys

    _script_dir = str(Path(__file__).resolve().parent)
    if _script_dir not in sys.path:
        sys.path.insert(0, _script_dir)
    from assemble_overlay import (  # type: ignore[import-not-found]
        assemble_checkpoint_overlay,
        compute_sha256,
        validate_distinct_directories,
    )

if TYPE_CHECKING:
    from typing import Self

    import torch

PLE_SHARD_FILENAME = "model-00016-of-00017.safetensors"
PLE_EMBED_PREFIX = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
PLE_SHARD_KEY_RE = re.compile(
    r"^model\.language_model\.layers\.1\.ple\.ple_embedding\.ngram_embedding\.shard_(\d+)\.weight$"
)

FP8_E4M3_MAX = 448.0
FP4_E2M1_MAX = 6.0
NVFP4_BLOCK_SIZE = 16
NVFP4_VALUES_PER_BYTE = 2

SAFETENSORS_DTYPE_BYTES: dict[str, int] = {
    "F8_E4M3": 1,
    "U8": 1,
    "BF16": 2,
    "F16": 2,
    "F32": 4,
}


@dataclass(frozen=True)
class TensorSpec:
    name: str
    dtype_str: str
    shape: tuple[int, ...]

    @property
    def num_bytes(self) -> int:
        n = 1
        for d in self.shape:
            n *= d
        return n * SAFETENSORS_DTYPE_BYTES[self.dtype_str]


def build_safetensors_header_bytes(
    specs: list[TensorSpec], metadata: dict[str, str] | None = None
) -> tuple[bytes, list[tuple[int, int]]]:
    """Build an 8-byte-aligned safetensors header (`<Q` length prefix + padded UTF-8 JSON)."""
    header_obj: dict[str, Any] = {}
    if metadata:
        header_obj["__metadata__"] = dict(metadata)
    offsets: list[tuple[int, int]] = []
    cursor = 0
    for spec in specs:
        if spec.name in header_obj:
            raise ValueError(
                f"Duplicate tensor name in safetensors header: {spec.name}"
            )
        end = cursor + spec.num_bytes
        header_obj[spec.name] = {
            "dtype": spec.dtype_str,
            "shape": list(spec.shape),
            "data_offsets": [cursor, end],
        }
        offsets.append((cursor, end))
        cursor = end

    raw_json = json.dumps(header_obj, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )
    pad_len = (-len(raw_json)) % 8
    padded_json = raw_json + (b" " * pad_len)
    prefix = struct.pack("<Q", len(padded_json))
    return prefix + padded_json, offsets


def patch_ple_config_and_index(
    config_obj: dict[str, Any],
    index_obj: dict[str, Any],
    *,
    ple_format: str,
    num_shards: int,
    src_shard_bytes: int | None = None,
    dst_shard_bytes: int | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return updated copies of `config.json` and `model.safetensors.index.json`."""
    if ple_format == "fp8":
        ple_dtype = "float8_e4m3fn"
    elif ple_format == "nvfp4":
        ple_dtype = "nvfp4"
    else:
        raise ValueError(
            f"Unsupported ple_format={ple_format!r}; expected 'fp8' or 'nvfp4'"
        )

    if num_shards <= 0:
        raise ValueError(f"num_shards must be positive, got {num_shards}")

    cfg = copy.deepcopy(config_obj)
    if isinstance(cfg.get("text_config"), dict):
        cfg["text_config"]["ple_embedding_dtype"] = ple_dtype
    else:
        cfg["ple_embedding_dtype"] = ple_dtype

    idx = copy.deepcopy(index_obj)
    weight_map: dict[str, str] = idx.setdefault("weight_map", {})

    # Remove any prior PLE scale keys so repeated conversions remain idempotent
    stale_keys = [
        k
        for k in weight_map
        if k
        in (
            f"{PLE_EMBED_PREFIX}.weight_scale",
            f"{PLE_EMBED_PREFIX}.weight_scale_2",
        )
        or (k.startswith(f"{PLE_EMBED_PREFIX}.shard_") and k.endswith(".weight_scale"))
    ]
    for k in stale_keys:
        weight_map.pop(k, None)

    for shard_id in range(num_shards):
        weight_map[f"{PLE_EMBED_PREFIX}.shard_{shard_id}.weight"] = PLE_SHARD_FILENAME
        if ple_format == "nvfp4":
            weight_map[f"{PLE_EMBED_PREFIX}.shard_{shard_id}.weight_scale"] = (
                PLE_SHARD_FILENAME
            )

    if ple_format == "fp8":
        weight_map[f"{PLE_EMBED_PREFIX}.weight_scale"] = PLE_SHARD_FILENAME
    else:
        weight_map[f"{PLE_EMBED_PREFIX}.weight_scale_2"] = PLE_SHARD_FILENAME

    meta = idx.get("metadata")
    if (
        isinstance(meta, dict)
        and isinstance(meta.get("total_size"), int)
        and src_shard_bytes is not None
        and dst_shard_bytes is not None
    ):
        meta["total_size"] = max(
            0, int(meta["total_size"]) + (dst_shard_bytes - src_shard_bytes)
        )

    return cfg, idx


def _encode_e2m1_codes_and_values(
    u: torch.Tensor, e2m1_lut: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Round scaled float32 tensor `u` (already clamped to [-6, 6]) to E2M1 codes & float values.

    Matches `vllm.model_executor.layers.quantization.utils.nvfp4_emulation_utils._round_to_fp4`
    and `_e2m1_inline` bit-for-bit.
    """
    import torch

    abs_u = u.abs()
    mag = torch.zeros_like(abs_u, dtype=torch.uint8)
    mag = torch.where((abs_u > 0.25) & (abs_u < 0.75), 1, mag)
    mag = torch.where((abs_u >= 0.75) & (abs_u <= 1.25), 2, mag)
    mag = torch.where((abs_u > 1.25) & (abs_u < 1.75), 3, mag)
    mag = torch.where((abs_u >= 1.75) & (abs_u <= 2.5), 4, mag)
    mag = torch.where((abs_u > 2.5) & (abs_u < 3.5), 5, mag)
    mag = torch.where((abs_u >= 3.5) & (abs_u <= 5.0), 6, mag)
    mag = torch.where(abs_u > 5.0, 7, mag)

    vals = e2m1_lut[mag.to(torch.long)]
    neg = (u < 0.0) & (mag > 0)
    vals = torch.where(neg, -vals, vals)
    sign_bit = torch.where(neg, 8, 0).to(torch.uint8)
    codes = mag | sign_bit
    return codes, vals


def dequantize_nvfp4_ple_rows_reference(
    packed_weight: torch.Tensor,
    block_scale_fp8: torch.Tensor,
    weight_scale_2_f32: torch.Tensor,
) -> torch.Tensor:
    """Pure-PyTorch mirror of `_lookup_nvfp4_ple_embedding_kernel` in vLLM v0.35.0."""
    import torch

    if packed_weight.dtype != torch.uint8:
        raise ValueError(f"Expected uint8 packed_weight, got {packed_weight.dtype}")
    if block_scale_fp8.dtype != torch.float8_e4m3fn:
        raise ValueError(
            f"Expected float8_e4m3fn block_scale_fp8, got {block_scale_fp8.dtype}"
        )
    rows, half_cols = packed_weight.shape
    cols = half_cols * 2
    if cols % NVFP4_BLOCK_SIZE != 0:
        raise ValueError(f"cols={cols} must be divisible by {NVFP4_BLOCK_SIZE}")

    low = packed_weight & 0x0F
    high = (packed_weight >> 4) & 0x0F
    codes = torch.stack((low, high), dim=-1).reshape(rows, cols)

    lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
        dtype=torch.float32,
        device=packed_weight.device,
    )
    vals = lut[(codes & 0x07).to(torch.long)]
    vals = torch.where((codes & 0x08) != 0, -vals, vals)

    scales_f32 = block_scale_fp8.to(torch.float32) * weight_scale_2_f32.to(
        torch.float32
    ).reshape(1, 1)
    out = (
        vals.reshape(rows, cols // NVFP4_BLOCK_SIZE, NVFP4_BLOCK_SIZE)
        * scales_f32.unsqueeze(-1)
    ).reshape(rows, cols)
    return out


def quantize_nvfp4_block16_mse(
    weight_2d: torch.Tensor,
    *,
    global_decode_scale: float,
    alpha_min: float = 0.72,
    alpha_max: float = 1.08,
    alpha_steps: int = 13,
    row_chunk_size: int = 250_000,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Quantize `[rows, cols]` weight into NVFP4 (`packed_u8 [rows, cols//2]`, `scale_fp8 [rows, cols//16]`)."""
    import torch

    rows, cols = weight_2d.shape
    if cols % NVFP4_BLOCK_SIZE != 0:
        raise ValueError(
            f"PLE embedding dim {cols} is not divisible by {NVFP4_BLOCK_SIZE}"
        )
    if global_decode_scale <= 0.0:
        raise ValueError(f"global_decode_scale must be > 0, got {global_decode_scale}")

    num_blocks = cols // NVFP4_BLOCK_SIZE
    packed_cpu = torch.empty((rows, cols // 2), dtype=torch.uint8, device="cpu")
    scales_cpu = torch.empty(
        (rows, num_blocks), dtype=torch.float8_e4m3fn, device="cpu"
    )

    e2m1_lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32, device=device
    )
    if alpha_steps <= 1:
        alphas = [1.0]
    else:
        step_a = (alpha_max - alpha_min) / (alpha_steps - 1)
        alphas = [alpha_min + step_a * i for i in range(alpha_steps)]
        if all(abs(a - 1.0) > 1e-6 for a in alphas):
            alphas.append(1.0)

    agg = {
        "sq_err": 0.0,
        "sq_ref": 0.0,
        "abs_err": 0.0,
        "abs_ref": 0.0,
        "dot": 0.0,
        "sq_hat": 0.0,
        "max_abs": 0.0,
    }
    inv_6_g = 1.0 / (FP4_E2M1_MAX * global_decode_scale)

    for start in range(0, rows, row_chunk_size):
        end = min(rows, start + row_chunk_size)
        x = weight_2d[start:end].to(device=device, dtype=torch.float32)
        m = end - start
        xb = x.view(m, num_blocks, NVFP4_BLOCK_SIZE)
        vec_max = xb.abs().amax(dim=-1)
        base_raw_scale = vec_max * inv_6_g

        best_err = torch.full(
            (m, num_blocks), float("inf"), dtype=torch.float32, device=device
        )
        best_scale_fp8 = base_raw_scale.clamp(0.0, FP8_E4M3_MAX).to(torch.float8_e4m3fn)

        for alpha in alphas:
            cand_fp8 = (
                (base_raw_scale * alpha)
                .clamp(0.0, FP8_E4M3_MAX)
                .to(torch.float8_e4m3fn)
            )
            eff_step = cand_fp8.to(torch.float32) * global_decode_scale
            inv_step = torch.where(
                eff_step > 0.0, 1.0 / eff_step, torch.zeros_like(eff_step)
            )
            scaled = (xb * inv_step.unsqueeze(-1)).clamp(-FP4_E2M1_MAX, FP4_E2M1_MAX)
            _, q_vals = _encode_e2m1_codes_and_values(scaled, e2m1_lut)
            recon = q_vals * eff_step.unsqueeze(-1)
            err = (recon - xb).square().mean(dim=-1)
            improved = err < best_err
            best_err = torch.where(improved, err, best_err)
            best_scale_fp8 = torch.where(improved, cand_fp8, best_scale_fp8)

        final_step = best_scale_fp8.to(torch.float32) * global_decode_scale
        final_inv = torch.where(
            final_step > 0.0, 1.0 / final_step, torch.zeros_like(final_step)
        )
        final_scaled = (xb * final_inv.unsqueeze(-1)).clamp(-FP4_E2M1_MAX, FP4_E2M1_MAX)
        codes, q_vals = _encode_e2m1_codes_and_values(final_scaled, e2m1_lut)
        recon_flat = (q_vals * final_step.unsqueeze(-1)).reshape(m, cols)

        diff = recon_flat - x
        agg["sq_err"] += float(diff.square().sum().item())
        agg["sq_ref"] += float(x.square().sum().item())
        agg["abs_err"] += float(diff.abs().sum().item())
        agg["abs_ref"] += float(x.abs().sum().item())
        agg["dot"] += float((x * recon_flat).sum().item())
        agg["sq_hat"] += float(recon_flat.square().sum().item())
        agg["max_abs"] = max(agg["max_abs"], float(diff.abs().max().item()))

        codes_2 = codes.reshape(m, cols // 2, 2)
        packed = (codes_2[:, :, 0] & 0x0F) | ((codes_2[:, :, 1] & 0x0F) << 4)
        packed_cpu[start:end].copy_(packed.cpu())
        scales_cpu[start:end].copy_(best_scale_fp8.cpu())

    return packed_cpu, scales_cpu, agg


def calibrate_fp8_global_scale_mse(
    sample_f32: torch.Tensor,
    *,
    global_amax: float,
    alpha_min: float = 0.60,
    alpha_max: float = 1.00,
    alpha_steps: int = 41,
    device: torch.device,
) -> float:
    """Select global FP32 decode scale `weight_scale` minimizing FP8 E4M3FN MSE on `sample_f32`."""
    import torch

    eff_amax = max(global_amax, 1e-12)
    if alpha_steps <= 1:
        return float(torch.tensor(eff_amax / FP8_E4M3_MAX, dtype=torch.float32).item())

    x = sample_f32.to(device=device, dtype=torch.float32)
    step_a = (alpha_max - alpha_min) / (alpha_steps - 1)
    alphas = [alpha_min + step_a * i for i in range(alpha_steps)]
    if all(abs(a - 1.0) > 1e-6 for a in alphas):
        alphas.append(1.0)

    best_err = float("inf")
    best_scale = float(
        torch.tensor(eff_amax / FP8_E4M3_MAX, dtype=torch.float32).item()
    )
    for alpha in alphas:
        cand_s = float(
            torch.tensor((eff_amax * alpha) / FP8_E4M3_MAX, dtype=torch.float32).item()
        )
        if cand_s <= 0.0:
            continue
        q_fp8 = (x / cand_s).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
        recon = q_fp8.to(torch.float32) * cand_s
        err = float((recon - x).square().mean().item())
        if err < best_err:
            best_err = err
            best_scale = cand_s
    return best_scale


def quantize_fp8_shard(
    weight_2d: torch.Tensor,
    *,
    global_scale: float,
    row_chunk_size: int = 500_000,
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Quantize `[rows, cols]` weight into `torch.float8_e4m3fn` with global `weight_scale`."""
    import torch

    rows, cols = weight_2d.shape
    out_cpu = torch.empty((rows, cols), dtype=torch.float8_e4m3fn, device="cpu")
    inv_scale = 1.0 / global_scale
    agg = {
        "sq_err": 0.0,
        "sq_ref": 0.0,
        "abs_err": 0.0,
        "abs_ref": 0.0,
        "dot": 0.0,
        "sq_hat": 0.0,
        "max_abs": 0.0,
    }
    for start in range(0, rows, row_chunk_size):
        end = min(rows, start + row_chunk_size)
        x = weight_2d[start:end].to(device=device, dtype=torch.float32)
        q_fp8 = (
            (x * inv_scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
        )
        recon = q_fp8.to(torch.float32) * global_scale
        diff = recon - x
        agg["sq_err"] += float(diff.square().sum().item())
        agg["sq_ref"] += float(x.square().sum().item())
        agg["abs_err"] += float(diff.abs().sum().item())
        agg["abs_ref"] += float(x.abs().sum().item())
        agg["dot"] += float((x * recon).sum().item())
        agg["sq_hat"] += float(recon.square().sum().item())
        agg["max_abs"] = max(agg["max_abs"], float(diff.abs().max().item()))
        out_cpu[start:end].copy_(q_fp8.cpu())
    return out_cpu, agg


def _write_tensor_raw_bytes(fp: Any, tensor_cpu: torch.Tensor) -> int:
    import torch

    raw_u8 = tensor_cpu.contiguous().cpu().view(torch.uint8).reshape(-1)
    mv = memoryview(raw_u8.numpy())
    written = fp.write(mv)
    if written != raw_u8.numel():
        raise OSError(f"Short write: expected {raw_u8.numel()} bytes, wrote {written}")
    return written


class _StreamingSafetensorsReader:
    """Zero-mmap streaming reader for large `.safetensors` files (>100 GiB safe on <32 GiB RAM hosts)."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._fp: Any = None
        self._header: dict[str, Any] = {}
        self._data_base: int = 0

    def __enter__(self) -> Self:
        self._fp = self._path.open("rb")
        raw_len = self._fp.read(8)
        if len(raw_len) != 8:
            raise RuntimeError(f"Truncated safetensors header length in {self._path}")
        (header_len,) = struct.unpack("<Q", raw_len)
        raw_hdr = self._fp.read(header_len)
        if len(raw_hdr) != header_len:
            raise RuntimeError(f"Truncated safetensors header JSON in {self._path}")
        self._header = json.loads(raw_hdr.decode("utf-8"))
        self._data_base = 8 + header_len
        file_size = self._path.stat().st_size
        max_end = max(
            (
                int(meta["data_offsets"][1])
                for k, meta in self._header.items()
                if k != "__metadata__"
            ),
            default=0,
        )
        if file_size < self._data_base + max_end:
            raise RuntimeError(
                f"Truncated safetensors payload in {self._path}: "
                f"size={file_size} < expected={self._data_base + max_end}"
            )
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        if self._fp is not None:
            self._fp.close()
            self._fp = None

    def keys(self) -> list[str]:
        return [k for k in self._header if k != "__metadata__"]

    def get_shape(self, key: str) -> tuple[int, ...]:
        return tuple(int(d) for d in self._header[key]["shape"])

    def get_tensor(self, key: str) -> torch.Tensor:
        import torch

        dtype_map = {
            "BF16": torch.bfloat16,
            "F32": torch.float32,
            "F16": torch.float16,
            "F8_E4M3": torch.float8_e4m3fn,
            "U8": torch.uint8,
            "I8": torch.int8,
            "I32": torch.int32,
            "I64": torch.int64,
        }
        meta = self._header[key]
        dtype_tag = meta["dtype"]
        if dtype_tag not in dtype_map:
            raise ValueError(f"Unsupported safetensors dtype {dtype_tag!r} for {key}")
        dtype = dtype_map[dtype_tag]
        shape = tuple(int(d) for d in meta["shape"])
        off0, off1 = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
        nbytes = off1 - off0
        out = torch.empty(shape, dtype=dtype, device="cpu")
        flat_u8 = out.view(torch.uint8).reshape(-1)
        if flat_u8.numel() != nbytes:
            raise RuntimeError(
                f"Byte-length mismatch for {key}: header={nbytes}, shape*dtype={flat_u8.numel()}"
            )
        mv = memoryview(flat_u8.numpy())
        self._fp.seek(self._data_base + off0)
        pos = 0
        while pos < nbytes:
            n = self._fp.readinto(mv[pos:])
            if not n:
                raise EOFError(f"Unexpected EOF reading {key} from {self._path}")
            pos += n
        return out


def export_ple_shard16(
    *,
    source_dir: Path,
    output_dir: Path,
    ple_format: str,
    config_dir: Path | None = None,
    overlay_dir: Path | None = None,
    alpha_steps: int | None = None,
    sample_rows_per_shard: int = 8192,
    device_str: str = "auto",
) -> dict[str, Any]:
    import torch

    cfg_source = config_dir if config_dir is not None else source_dir
    named_dirs = [("source_dir", source_dir), ("output_dir", output_dir)]
    if config_dir is not None and config_dir.resolve() != source_dir.resolve():
        named_dirs.append(("config_dir", config_dir))
    if overlay_dir is not None:
        named_dirs.append(("overlay_dir", overlay_dir))
    validate_distinct_directories(named_dirs)

    src_shard_path = source_dir / PLE_SHARD_FILENAME
    if not src_shard_path.is_file():
        raise FileNotFoundError(f"Missing PLE shard {src_shard_path}")

    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu")
        if device_str == "auto"
        else device_str
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    dst_shard_path = output_dir / PLE_SHARD_FILENAME
    tmp_shard_path = output_dir / f".{PLE_SHARD_FILENAME}.tmp"

    t0 = time.perf_counter()
    global_amax = 0.0
    total_params = 0
    shard_entries: list[tuple[int, str, tuple[int, int]]] = []
    fp8_samples: list[torch.Tensor] = []

    with _StreamingSafetensorsReader(src_shard_path) as sf:
        raw_keys = sf.keys()
        for k in raw_keys:
            m = PLE_SHARD_KEY_RE.match(k)
            if m is None:
                raise ValueError(
                    f"Unexpected non-PLE tensor {k!r} in {src_shard_path}; "
                    f"expected only {PLE_EMBED_PREFIX}.shard_<i>.weight"
                )
            shp = sf.get_shape(k)
            if len(shp) != 2:
                raise ValueError(f"Expected 2D PLE shard for {k}, got shape {shp}")
            shard_entries.append((int(m.group(1)), k, (shp[0], shp[1])))

        shard_entries.sort(key=lambda item: item[0])
        expected_ids = list(range(len(shard_entries)))
        actual_ids = [item[0] for item in shard_entries]
        if actual_ids != expected_ids:
            raise ValueError(
                f"Expected contiguous shard indices 0..{len(shard_entries) - 1}, got {actual_ids[:5]}..{actual_ids[-5:]}"
            )

        # Pass 1: exact global amax across all 51.20B parameters (+ deterministic sample for FP8 MSE)
        for shard_id, key, (rows, cols) in shard_entries:
            t = sf.get_tensor(key)
            if t.dtype != torch.bfloat16:
                raise ValueError(
                    f"Expected bfloat16 source tensor {key}, got {t.dtype}"
                )
            total_params += rows * cols
            # Compute amax on target device in chunks to minimize host memory traffic
            for s in range(0, rows, 500_000):
                chunk = t[s : min(rows, s + 500_000)].to(device=device)
                c_max = float(chunk.abs().max().item())
                global_amax = max(global_amax, c_max)
            if ple_format == "fp8" and sample_rows_per_shard > 0:
                stride = max(1, rows // sample_rows_per_shard)
                fp8_samples.append(
                    t[::stride][:sample_rows_per_shard].to(torch.float32).cpu()
                )
            del t

    eff_amax = max(global_amax, 1e-12)
    specs: list[TensorSpec] = []
    if ple_format == "fp8":
        steps = 41 if alpha_steps is None else alpha_steps
        sample_cat = (
            torch.cat(fp8_samples, dim=0)
            if fp8_samples
            else torch.tensor([[eff_amax]], dtype=torch.float32)
        )
        global_scale_val = calibrate_fp8_global_scale_mse(
            sample_cat,
            global_amax=eff_amax,
            alpha_steps=steps,
            device=device,
        )
        del fp8_samples, sample_cat
        for _, key, (rows, cols) in shard_entries:
            specs.append(TensorSpec(name=key, dtype_str="F8_E4M3", shape=(rows, cols)))
        scale_key = f"{PLE_EMBED_PREFIX}.weight_scale"
        specs.append(TensorSpec(name=scale_key, dtype_str="F32", shape=(1,)))
    elif ple_format == "nvfp4":
        steps = 13 if alpha_steps is None else alpha_steps
        global_scale_val = float(
            torch.tensor(
                eff_amax / (FP4_E2M1_MAX * FP8_E4M3_MAX), dtype=torch.float32
            ).item()
        )
        for shard_id, key, (rows, cols) in shard_entries:
            if cols % NVFP4_BLOCK_SIZE != 0:
                raise ValueError(
                    f"Shard {key} cols={cols} is not divisible by {NVFP4_BLOCK_SIZE}"
                )
            specs.append(TensorSpec(name=key, dtype_str="U8", shape=(rows, cols // 2)))
            specs.append(
                TensorSpec(
                    name=f"{PLE_EMBED_PREFIX}.shard_{shard_id}.weight_scale",
                    dtype_str="F8_E4M3",
                    shape=(rows, cols // NVFP4_BLOCK_SIZE),
                )
            )
        scale_key = f"{PLE_EMBED_PREFIX}.weight_scale_2"
        specs.append(TensorSpec(name=scale_key, dtype_str="F32", shape=(1,)))
    else:
        raise ValueError(f"Unsupported ple_format={ple_format!r}")

    header_bytes, _ = build_safetensors_header_bytes(
        specs,
        metadata={
            "format": "pt",
            "ple_quant_format": ple_format,
        },
    )

    agg = {
        "sq_err": 0.0,
        "sq_ref": 0.0,
        "abs_err": 0.0,
        "abs_ref": 0.0,
        "dot": 0.0,
        "sq_hat": 0.0,
        "max_abs": 0.0,
    }

    # Pass 2: stream quantized tensors directly to disk (zero mmap)
    with (
        _StreamingSafetensorsReader(src_shard_path) as sf,
        tmp_shard_path.open("wb") as out_fp,
    ):
        out_fp.write(header_bytes)
        for shard_id, key, _ in shard_entries:
            src_t = sf.get_tensor(key)
            if ple_format == "fp8":
                q_fp8, m = quantize_fp8_shard(
                    src_t, global_scale=global_scale_val, device=device
                )
                _write_tensor_raw_bytes(out_fp, q_fp8)
                del q_fp8
            else:
                packed_u8, scale_fp8, m = quantize_nvfp4_block16_mse(
                    src_t,
                    global_decode_scale=global_scale_val,
                    alpha_steps=steps,
                    device=device,
                )
                _write_tensor_raw_bytes(out_fp, packed_u8)
                _write_tensor_raw_bytes(out_fp, scale_fp8)
                del packed_u8, scale_fp8
            del src_t
            for k_agg in ("sq_err", "sq_ref", "abs_err", "abs_ref", "dot", "sq_hat"):
                agg[k_agg] += m[k_agg]
            agg["max_abs"] = max(agg["max_abs"], m["max_abs"])

        global_scale_tensor = torch.tensor([global_scale_val], dtype=torch.float32)
        _write_tensor_raw_bytes(out_fp, global_scale_tensor)
        out_fp.flush()
        os.fsync(out_fp.fileno())

    os.replace(tmp_shard_path, dst_shard_path)

    # Read back header + global scale via zero-mmap streaming reader to verify structural integrity
    with _StreamingSafetensorsReader(dst_shard_path) as verify_sf:
        loaded_keys = set(verify_sf.keys())
        expected_keys = {s.name for s in specs}
        if loaded_keys != expected_keys:
            raise RuntimeError(
                f"Exported safetensors keys mismatch: got {len(loaded_keys)}, expected {len(expected_keys)}"
            )
        loaded_scale = verify_sf.get_tensor(scale_key)
        if loaded_scale.dtype != torch.float32 or tuple(loaded_scale.shape) != (1,):
            raise RuntimeError(
                f"Invalid global scale tensor {scale_key}: dtype={loaded_scale.dtype}, shape={tuple(loaded_scale.shape)}"
            )

    src_bytes = src_shard_path.stat().st_size
    dst_bytes = dst_shard_path.stat().st_size

    cfg_in = json.loads((cfg_source / "config.json").read_text(encoding="utf-8"))
    idx_in = json.loads(
        (cfg_source / "model.safetensors.index.json").read_text(encoding="utf-8")
    )
    cfg_out, idx_out = patch_ple_config_and_index(
        cfg_in,
        idx_in,
        ple_format=ple_format,
        num_shards=len(shard_entries),
        src_shard_bytes=src_bytes,
        dst_shard_bytes=dst_bytes,
    )
    (output_dir / "config.json").write_text(
        json.dumps(cfg_out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (output_dir / "model.safetensors.index.json").write_text(
        json.dumps(idx_out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    elapsed = time.perf_counter() - t0
    nrmse = math.sqrt(agg["sq_err"] / max(agg["sq_ref"], 1e-30))
    snr_db = 10.0 * math.log10(max(agg["sq_ref"], 1e-30) / max(agg["sq_err"], 1e-30))
    cosine = agg["dot"] / max(math.sqrt(agg["sq_ref"] * agg["sq_hat"]), 1e-30)
    rel_mae = agg["abs_err"] / max(agg["abs_ref"], 1e-30)

    report: dict[str, Any] = {
        "ple_format": ple_format,
        "ple_embedding_dtype": "float8_e4m3fn" if ple_format == "fp8" else "nvfp4",
        "num_shards": len(shard_entries),
        "total_parameters": total_params,
        "global_amax": round(global_amax, 8),
        "global_decode_scale": global_scale_val,
        "alpha_steps": steps,
        "source_shard_bytes": src_bytes,
        "derived_shard_bytes": dst_bytes,
        "source_shard_gib": round(src_bytes / (1024**3), 3),
        "derived_shard_gib": round(dst_bytes / (1024**3), 3),
        "saved_host_ram_gib": round((src_bytes - dst_bytes) / (1024**3), 3),
        "nrmse": round(nrmse, 6),
        "snr_db": round(snr_db, 3),
        "cosine_similarity": round(cosine, 6),
        "rel_mae": round(rel_mae, 6),
        "max_abs_error": round(agg["max_abs"], 8),
        "elapsed_seconds": round(elapsed, 2),
    }
    (output_dir / "ple_quant_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    if overlay_dir is not None:
        overlay_summary = assemble_checkpoint_overlay(
            base_dir=source_dir,
            delta_dir=cfg_source
            if cfg_source.resolve() != source_dir.resolve()
            else output_dir,
            ple_dir=output_dir
            if cfg_source.resolve() != source_dir.resolve()
            else None,
            output_dir=overlay_dir,
            verify_sha256=False,
        )
        report["overlay_summary"] = overlay_summary

    return report


def run_self_test() -> dict[str, Any]:
    """Synthetic positive + negative-control verification of FP8 and NVFP4 PLE export."""
    import tempfile

    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    torch.manual_seed(20261222)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        src_dir = tmp_path / "src"
        fp8_dir = tmp_path / "fp8"
        nvfp4_rtn_dir = tmp_path / "nvfp4_rtn"
        nvfp4_mse_dir = tmp_path / "nvfp4_mse"
        src_dir.mkdir()

        # Match realistic Qwen3.8 PLE scale (rms ~ 0.0075, heavy-tailed blocks up to ~0.065)
        s0 = (torch.randn(512, 160) * 0.0075).to(torch.bfloat16)
        s1 = (
            (torch.randn(512, 160) * 0.0075 + (torch.randn(512, 160) ** 3) * 0.0012)
            .clamp(-0.068, 0.068)
            .to(torch.bfloat16)
        )
        save_file(
            {
                f"{PLE_EMBED_PREFIX}.shard_0.weight": s0,
                f"{PLE_EMBED_PREFIX}.shard_1.weight": s1,
            },
            str(src_dir / PLE_SHARD_FILENAME),
        )
        (src_dir / "config.json").write_text(
            json.dumps({"text_config": {"ple_layer_ids": [2], "split_ngram_parts": 2}})
            + "\n",
            encoding="utf-8",
        )
        (src_dir / "model.safetensors.index.json").write_text(
            json.dumps(
                {
                    "metadata": {"total_size": 1_000_000},
                    "weight_map": {
                        f"{PLE_EMBED_PREFIX}.shard_0.weight": PLE_SHARD_FILENAME,
                        f"{PLE_EMBED_PREFIX}.shard_1.weight": PLE_SHARD_FILENAME,
                    },
                }
            )
            + "\n",
            encoding="utf-8",
        )

        rep_fp8 = export_ple_shard16(
            source_dir=src_dir,
            output_dir=fp8_dir,
            ple_format="fp8",
            sample_rows_per_shard=512,
            device_str=str(device),
        )
        assert rep_fp8["snr_db"] > 24.0, f"FP8 SNR too low: {rep_fp8}"

        rep_rtn = export_ple_shard16(
            source_dir=src_dir,
            output_dir=nvfp4_rtn_dir,
            ple_format="nvfp4",
            alpha_steps=1,
            device_str=str(device),
        )
        rep_mse = export_ple_shard16(
            source_dir=src_dir,
            output_dir=nvfp4_mse_dir,
            ple_format="nvfp4",
            alpha_steps=13,
            device_str=str(device),
        )
        assert rep_mse["snr_db"] > rep_rtn["snr_db"], (
            f"13-point MSE NVFP4 ({rep_mse['snr_db']} dB) failed to beat RTN ({rep_rtn['snr_db']} dB)"
        )
        assert rep_mse["snr_db"] > 18.0, f"NVFP4 SNR too low: {rep_mse}"

        # Bit-exact decode verification against vLLM's nibble & scale equation
        with safe_open(
            str(nvfp4_mse_dir / PLE_SHARD_FILENAME), framework="pt", device="cpu"
        ) as sf:
            w0 = sf.get_tensor(f"{PLE_EMBED_PREFIX}.shard_0.weight")
            sc0 = sf.get_tensor(f"{PLE_EMBED_PREFIX}.shard_0.weight_scale")
            g2 = sf.get_tensor(f"{PLE_EMBED_PREFIX}.weight_scale_2")
            dq0 = dequantize_nvfp4_ple_rows_reference(w0, sc0, g2)
            rel_err = float((dq0 - s0.float()).norm().item() / s0.float().norm().item())
            assert rel_err < 0.13, f"Unexpected dequant rel_err={rel_err}"

            # Negative control: inverted encode global scale (1 / decode_scale) must fail badly
            wrong_dq0 = dequantize_nvfp4_ple_rows_reference(w0, sc0, 1.0 / g2)
            wrong_rel_err = float(
                (wrong_dq0 - s0.float()).norm().item() / s0.float().norm().item()
            )
            assert wrong_rel_err > 100.0, (
                f"Negative control (inverted global scale) failed to trigger: {wrong_rel_err}"
            )

        # Also cross-check against vLLM's `dequantize_to_dtype(..., swizzle=False)` if installed
        vllm_max_diff: float | None = None
        try:
            from vllm.model_executor.layers.quantization.utils.nvfp4_emulation_utils import (
                dequantize_to_dtype,
            )

            vllm_dq0 = dequantize_to_dtype(
                w0, sc0, g2, torch.float32, block_size=16, swizzle=False
            )
            vllm_max_diff = float((vllm_dq0 - dq0).abs().max().item())
            assert vllm_max_diff == 0.0, (
                f"Mismatch vs vLLM dequantize_to_dtype: max_diff={vllm_max_diff}"
            )
        except ImportError:
            pass

        return {
            "status": "PASS",
            "fp8_snr_db": rep_fp8["snr_db"],
            "nvfp4_rtn_snr_db": rep_rtn["snr_db"],
            "nvfp4_mse_snr_db": rep_mse["snr_db"],
            "vllm_dequant_max_diff": vllm_max_diff,
        }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Quantize the 51.20B N-gram embedding file (model-00016-of-00017.safetensors) "
            "of Qwen3.8-Flash-Next into stock vLLM v0.35.0 FP8 (47.68 GiB) or NVFP4 (26.82 GiB)."
        )
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run synthetic positive and negative-control self-tests and exit.",
    )
    parser.add_argument(
        "--format",
        choices=("fp8", "nvfp4"),
        default="nvfp4",
        help="Target PLE serialization format ('fp8' -> float8_e4m3fn, 'nvfp4' -> packed E2M1 + E4M3 block scale).",
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=None,
        help="Directory containing BF16 model-00016-of-00017.safetensors.",
    )
    parser.add_argument(
        "--config-dir",
        type=Path,
        default=None,
        help="Optional directory from which to read base config.json and model.safetensors.index.json (defaults to --source-dir).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for quantized model-00016-of-00017.safetensors, config.json, index, and report.",
    )
    parser.add_argument(
        "--overlay-dir",
        type=Path,
        default=None,
        help="Optional output directory to assemble a complete Docker-safe hardlink checkpoint.",
    )
    parser.add_argument(
        "--alpha-steps",
        type=int,
        default=None,
        help="Override MSE scale grid steps (defaults: 41 for fp8, 13 for nvfp4).",
    )
    parser.add_argument(
        "--write-sha256sums",
        action="store_true",
        help="Compute and write SHA256SUMS inside --output-dir after export.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="PyTorch device ('auto', 'cuda', 'cpu').",
    )
    args = parser.parse_args()

    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return

    if args.source_dir is None or args.output_dir is None:
        parser.error(
            "--source-dir and --output-dir are required unless --self-test is passed"
        )

    report = export_ple_shard16(
        source_dir=args.source_dir,
        output_dir=args.output_dir,
        ple_format=args.format,
        config_dir=args.config_dir,
        overlay_dir=args.overlay_dir,
        alpha_steps=args.alpha_steps,
        device_str=args.device,
    )
    if args.write_sha256sums:
        lines = []
        for fname in (
            "config.json",
            "model.safetensors.index.json",
            "ple_quant_report.json",
            PLE_SHARD_FILENAME,
        ):
            fpath = args.output_dir / fname
            if fpath.is_file():
                lines.append(f"{compute_sha256(fpath)}  {fname}")
        (args.output_dir / "SHA256SUMS").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
