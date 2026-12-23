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

**English** | [简体中文](README_zh.md) · **Code & Scripts**: [GitHub (`walle2077/qwen38-flash-quant`)](https://github.com/walle2077/qwen38-flash-quant) · **Mirrors**: [HuggingFace](https://huggingface.co/nh567/Qwen3.8-Flash-Next-W4A16-AutoRound-MTP-INT4-MSE) · [ModelScope](https://modelscope.cn/models/QoHpKY/Qwen3.8-Flash-Next-W4A16-AutoRound-MTP-INT4-MSE)

> **Delta overlay**: Requires [`Intel/Qwen3.8-Flash-Next-W4A16-AutoRound`](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound) (`revision 4c67bf686b7f7fd386bae6b07ab59e8ff1d5b897`). Replaces `model_extra_tensors.safetensors` (`4.86 → 1.39 GiB`, **`-3.47 GiB` VRAM**) plus 3 JSON metadata files while keeping all 48 target model layers (`16` numbered upstream shards) unchanged. Supports `>= 262 GiB` host RAM (default BF16 CPU N-gram offload + `128 GiB` host KV), local `tools/quantize_ngram_ple.py` conversion (`FP8` `47.68 GiB` for `>= 192 GiB` hosts to halve table RAM and free `~48 GiB` for host KV with matched per-step decode latency; `NVFP4` `26.82 GiB` for `128 GiB` hosts without fast NVMe), or NVMe `--engram-config '{"disk_offload":true}' --safetensors-load-strategy lazy` (`~41 GiB` container RAM).

## Overview

- **Quantization Scheme**: Quantizes only the `512` `MTP-3` routed draft experts (`1,536` matrices, `2.52B` parameters, `4.69 → 1.22 GiB`) to GPTQ-Marlin symmetric `W4A16` (`group_size=128`) via a 25-point full-range `[-8, +7]` MSE clipping search (`alpha in [0.64, 1.00]`). Target model weights remain unchanged.
- **Target Hardware**: Single `94–96 GB` GPUs (`H20 96GB` / `H100 NVL 94GB` running `128K` multimodal context, freeing `~65K` extra BF16 KV tokens) or single `80 GB` GPUs (`A100` / `H800` running `64K` text-only context with `0 GiB` expert offload). For `128K` multimodal serving on a single `80 GB` GPU, see [`Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4`](https://huggingface.co/nh567/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4).

## Benchmarks (Single NVIDIA A100 80GB PCIe, `vLLM v0.35.0`)

### 1. Weight Reconstruction (`512` MTP Experts, `2,516,582,400` Parameters)

| Quantization Method (`W4A16`, `group_size=128`) | NRMSE (%) ↓ | SNR (dB) ↑ | Cosine Similarity ↑ | Relative MAE (%) ↓ |
|---|---:|---:|---:|---:|
| Unclipped RTN (`scale = amax(|w|) / 7.0`) | `12.73%` | `17.90` | `0.9920` | `13.50%` |
| **25-Point `[-8, +7]` MSE Clipping (this checkpoint)** | **`10.93%` (`-14.1%`)** | **`19.23` (`+1.33`)** | **`0.9940`** | **`11.16%` (`-17.4%`)** |

### 2. End-to-End Throughput & Speculative Acceptance (`--language-model-only`)

Coding/SQL/refactoring columns use 3 fixed prompts under default thinking mode with greedy decoding (`temperature=0.0`, `max_tokens=600`); `sharegpt` columns use `vllm bench serve` at concurrency `1` and `16` ([`evidence/a100_80gb_benchmarks.md`](evidence/a100_80gb_benchmarks.md)):

| Configuration | `model_extra_tensors` | Expert Offload | Context | MTP-3 Accept (`τ`) | Python Coding (`tok/s`, 3-task range) | `sharegpt` `c=1` (`tok/s`, TPOT) | `sharegpt` `c=16` (`tok/s`, TPOT) |
|---|---:|---:|---:|---:|---:|---:|---:|
| No MTP baseline (text-only) | — | `0 GiB` | `128K` | — (`1.00`) | `79.6` | `75.6` (`12.2 ms`) | `190.6` (`54.4 ms`) |
| BF16 MTP-3 (minimum offload to boot) | `4.86 GiB` | `5 GiB` UVA | `128K` | `53.7%` (`2.61`) | `76.6` | — | `116.7` |
| Unclipped RTN INT4 MTP-3 (`absmax / 7.0`) | `1.39 GiB` | `0 GiB` | `64K` | `47.2%` (`2.41`) | `131.2` (`121.6–147.1`) | `115.9` (`8.1 ms`) | `234.7` (`11.6 ms`) |
| **25-Point MSE INT4 MTP-3 (this checkpoint)** | **`1.39 GiB`** | **`0 GiB`** | **`64K`** | **`54.0%` (`2.62`)** | **`140.4` (`133.7–160.5`)** | **`116.1` (`8.1 ms`)** | **`230.0` (`10.9 ms`)** |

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

# 2. Assemble Docker-safe hardlink overlay (or add `--download` above to skip upstream model_extra_tensors.safetensors)
python3 "$DELTA/tools/assemble_overlay.py" --preset mtp-int4-mse --base-dir "$BASE" --delta-dir "$DELTA" --output-dir "$MODEL"

# 3. Serve on single 80 GB GPU (64K text-only; omit --language-model-only on 94-96 GB GPUs for 128K multimodal)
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

## Reproducibility, License & Contact

- Regenerate from base (~15 s on 1 GPU): `python3 tools/quantize_mtp_mse_w4a16.py --source-dir "$BASE" --delta-dir "$DELTA" --overlay-dir "$MODEL"`. Checksums: [`SHA256SUMS`](SHA256SUMS) · Provenance: [`DERIVATION.txt`](DERIVATION.txt) · Benchmark details: [`evidence/`](evidence/).
- **License**: Weights and configuration derivatives inherit **[Qwen Community License 1.0](LICENSE)** from [`Qwen/Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) and [`Intel/Qwen3.8-Flash-Next-W4A16-AutoRound`](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound). `tools/quantize_mtp_mse_w4a16.py` and companion tooling at [`walle2077/qwen38-flash-quant`](https://github.com/walle2077/qwen38-flash-quant) are licensed under **[Apache-2.0](tools/LICENSE-Apache-2.0)**.
- **Contact**: [hel978961@gmail.com](mailto:hel978961@gmail.com).
