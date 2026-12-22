---
license: other
license_name: qwen-community-1.0
license_link: https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/LICENSE
library_name: vllm
pipeline_tag: text-generation
base_model:
  - Intel/Qwen3.8-Flash-Next-W4A16-AutoRound
base_model_relation: quantized
tags:
  - qwen3.8
  - mtp
  - speculative-decoding
  - w4a16
  - auto-round
  - int4
  - mse-clipping
  - gptq
  - marlin
  - delta
  - requires-base-model
  - vllm
---

# Qwen3.8-Flash-Next-W4A16-AutoRound-MTP-INT4-MSE (`1.39 GiB` Delta)

**English** | [简体中文](README_zh.md)

> **Delta overlay**: Requires [`Intel/Qwen3.8-Flash-Next-W4A16-AutoRound`](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound) (`revision 4c67bf686b7f7fd386bae6b07ab59e8ff1d5b897`). Replaces `model_extra_tensors.safetensors` (`4.86 → 1.39 GiB`, **`-3.47 GiB` VRAM**) plus 3 JSON metadata files while keeping all 48 target model layers (`16` upstream shards) untouched. With CPU N-gram offload (`95.37 GiB`) + `128 GiB` host CPU KV offload, provision `>= 262 GiB` active host RAM (`320–384 GiB` recommended, or reduce `--kv-offloading-size`).

## Overview

- **Method**: Quantizes only the `512` `MTP-3` routed draft experts (`1,536` matrices, `2.52B` params, `4.69 → 1.22 GiB`) to GPTQ-Marlin symmetric `W4A16 g128` using a 25-point full-range `[-8, +7]` MSE clipping search (`alpha in [0.64, 1.00]`). Target model weights remain untouched.
- **Target Hardware**: Single `94–96 GB` GPUs (`H20 96GB` / `H100 NVL 94GB`, `128K` multimodal, freeing `~65K` extra BF16 KV tokens) or single `80 GB` GPUs (`A100` / `H800`, `64K` pure-text `0`-offload `MTP-3`). For `128K` multimodal on a single `80 GB` GPU, use [`Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4`](https://huggingface.co/nh567/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4).

## Benchmarks (Single NVIDIA A100 80GB PCIe, `vLLM v0.35.0`)

### 1. Weight Reconstruction (`512` MTP Experts, `2.52B` Parameters)

| Method (`W4A16 g128`) | NRMSE ↓ | SNR (dB) ↑ | Cosine Sim ↑ | Rel MAE ↓ |
|---|---:|---:|---:|---:|
| Naive RTN (`absmax / 7.0`) | 0.127314 | 17.902 | 0.991997 | 13.50% |
| **25-pt `[-8, +7]` MSE (this release)** | **0.109306 (-14.1%)** | **19.227 (+1.33 dB)** | **0.994008** | **11.16% (-17.4%)** |

### 2. End-to-End Throughput & Speculative Acceptance

| Configuration | Sidecar | Offload | Context | MTP-3 Accept (`tau`) | Python Coding (`3`-task range) | `sharegpt_c1` (TPOT) | `sharegpt_c16` (TPOT) |
|---|---:|---:|---:|---:|---:|---:|---:|
| No MTP baseline (text) | — | 0 GiB | 128K | — (`1.00`) | 79.6 tok/s | 75.6 (`12.2 ms`) | 190.6 (`54.4 ms`) |
| BF16 MTP-3 (min offload to boot) | 4.86 GiB | 5 GiB UVA | 128K | 53.7% (`2.61`) | 76.6 tok/s | — | 116.7 |
| Naive RTN INT4 MTP-3 | 1.39 GiB | 0 GiB | 64K | 47.2% (`2.41`) | 131.2 (`121.6–147.1`) | 115.9 (`8.1 ms`) | 234.7 (`11.6 ms`) |
| **MSE-25pt INT4 MTP-3 (ours)** | **1.39 GiB** | **0 GiB** | **64K** | **54.0% (`2.62`)** | **140.4 (`133.7–160.5`)** | **116.1 (`8.1 ms`)** | **230.0 (`10.9 ms`)** |

## Quick Start

```bash
set -euo pipefail
BASE=/models/qwen38-base
DELTA=/models/qwen38-mtp-int4-mse-delta
MODEL=/models/qwen38-w4a16-mtpmse

# 1. Download (or use `modelscope download --model QoHpKY/Qwen3.8-Flash-Next-W4A16-AutoRound-MTP-INT4-MSE`)
hf download Intel/Qwen3.8-Flash-Next-W4A16-AutoRound --revision 4c67bf686b7f7fd386bae6b07ab59e8ff1d5b897 --local-dir "$BASE"
hf download "${QWEN38_MTP_DELTA_REPO:-nh567/Qwen3.8-Flash-Next-W4A16-AutoRound-MTP-INT4-MSE}" --local-dir "$DELTA"
(cd "$DELTA" && sha256sum -c SHA256SUMS)

# 2. Assemble Docker-safe hardlink overlay (zero extra disk on same filesystem)
rm -rf "$MODEL" && mkdir -p "$MODEL"
for f in "$BASE"/*; do [ -f "$f" ] && (ln -f "$f" "$MODEL/$(basename "$f")" 2>/dev/null || cp -p "$f" "$MODEL/$(basename "$f")"); done
for name in model_extra_tensors.safetensors config.json quantization_config.json model.safetensors.index.json; do
  rm -f "$MODEL/$name" && (ln -f "$DELTA/$name" "$MODEL/$name" 2>/dev/null || cp -p "$DELTA/$name" "$MODEL/$name")
done

# 3. Serve on single 80 GB GPU (64K text; omit --language-model-only on 94-96 GB GPUs for 128K multimodal)
numactl --cpunodebind=1 --membind=1 \
vllm serve "$MODEL" \
  --served-model-name Qwen3.8-Flash-Next-W4A16-AutoRound \
  --language-model-only --max-model-len 65536 --gpu-memory-utilization 0.99 --max-num-seqs 16 \
  --enable-prefix-caching \
  --engram-config '{"cpu_offload":true,"dp_shared_memory":false,"use_thp":true}' \
  --kv-offloading-backend native --kv-offloading-size 128 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}' \
  --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder
```

## Reproducibility & License

- Regenerate from base (~15 s on 1 GPU): `python3 tools/quantize_mtp_mse_w4a16.py --source-dir "$BASE" --delta-dir "$DELTA" --overlay-dir "$MODEL"`. Checksums: [`SHA256SUMS`](SHA256SUMS) · Provenance: [`DERIVATION.txt`](DERIVATION.txt) · Error & benchmark logs: [`evidence/`](evidence/).
- **License**: Weights and configuration files inherit **[Qwen Community License 1.0](LICENSE)** from [`Qwen/Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) and [`Intel/Qwen3.8-Flash-Next-W4A16-AutoRound`](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound). `tools/quantize_mtp_mse_w4a16.py` is licensed under **[Apache-2.0](tools/LICENSE-Apache-2.0)**.
