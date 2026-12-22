---
license: other
license_name: qwen-community-1.0
license_link: LICENSE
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
  - autoround
  - int4
  - mse-clipping
  - gptq
  - marlin
  - vllm
---

# Qwen3.8-Flash-Next-W4A16-AutoRound — MSE-Clipped INT4 MTP Experts Delta (1.39 GiB)

> **Delta overlay only / 仅含增量补丁（约 1.39 GiB）**：This repository is **NOT** a standalone full checkpoint. It provides the quantized MTP sidecar (`model_extra_tensors.safetensors`) plus updated metadata (`config.json`, `quantization_config.json`, `model.safetensors.index.json`) to overlay on top of [`Intel/Qwen3.8-Flash-Next-W4A16-AutoRound`](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound).

---

## Highlights / 核心亮点

- **Saves 3.47 GiB GPU VRAM (4.86 GiB → 1.39 GiB)**: Quantizes **only** the 512 routed experts (`1,536` tensors, 96.5% of the MTP sidecar) in `model_extra_tensors.safetensors` to GPTQ-Marlin symmetric W4A16 (`group_size=128`). All 48 main model layers and all non-expert MTP layers (attention, norms, gates, shared expert, embeddings, hyper-connection mixers) remain untouched.
- **100% Mathematically Lossless Output Distribution**: Because speculative decoding verifies every drafted token against the unchanged target model, quantizing only the MTP draft experts **never degrades output quality**.
- **Full BF16 MTP-3 Acceptance Parity via 25-Point `[-8, +7]` MSE Clipping**: Prior community W4A16 MTP deltas (such as naive `absmax / 7.0` RTN) suffer from weight outliers in the 512 MTP experts, dropping MTP-3 acceptance rate by **-6.5 percentage points** (`53.7% → 47.2%`). Our per-group **25-point full-range `[-8, +7]` MSE clipping** cuts weight NRMSE by **14.1%** (`+1.33 dB` SNR across all 2.52B MTP expert weights) and **fully recovers BF16 MTP-3 acceptance (`54.0%`, `2.62 tok/step`)**.
- **Unlocks Zero-Offload MTP-3 on Single 80 GB GPUs (A100 / H100) & Larger KV on 96 GB GPUs (H20)**: On a single NVIDIA A100 80GB PCIe (`vLLM v0.35.0`), the 4.86 GiB BF16 MTP sidecar cannot boot at 0 offload even at 32K context; this 1.39 GiB delta runs **0-offload lossless 64K context + MTP-3**, lifting real coding decode from **79.6 → 140.4–160.5 tok/s** and `sharegpt_c16` TPOT from **52.1 ms → 10.9 ms**.
- **Drop-In Native `vLLM` Marlin Support**: Runs natively on stock `vLLM` (`MarlinExperts [w=int4, a=none]`) with zero engine patches required.

---

## Why Per-Group MSE Clipping Beats Naive RTN / 为什么用 25 点 MSE 裁剪替代朴素 RTN

In [`Intel/Qwen3.8-Flash-Next-W4A16-AutoRound`](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound), `.*mtp.*` was placed in `ignore_layers`, leaving the 512 MTP routed experts in BF16 (`4.86 GiB`). Earlier community deltas (`hampsonw/Qwen3.8-Flash-Next-W4A16-AutoRound-MTP-INT4-Experts`, `Saren/Qwen3.8-Flash-Next-W4A16-AutoRound-hybrid-MTP_int4RTN`) quantized these experts with standard symmetric RTN (`scale = amax(|w|) / 7.0`).

However, MoE expert weights contain heavy per-group outliers. Setting `scale = amax(|w|) / 7.0` wastes quantization resolution across the bulk of the distribution and ignores the `-8` code in two's-complement 4-bit integers.

Our script (`tools/quantize_mtp_mse_w4a16.py`) instead:
1. Uses the full 16-level signed INT4 range `[-8, +7]` with base scale `s0 = amax(|w|) / 7.5` per 128-element group.
2. Searches a 25-point clipping grid `alpha = 0.64 + 0.015 * i` (`i = 0..24`, covering `[0.64, 1.00]`) using FP16-rounded scales, picking the per-group scale that minimizes exact L2 reconstruction error `||dequant(quant(w)) - w||_2^2`.
3. Packs the resulting weights into standard AutoRound/GPTQ INT4 layout (`qweight` int32, `scales` float16, `qzeros = 0x77777777`), requiring zero calibration data and running in ~15 seconds on one GPU.

### 1. Weight Reconstruction Accuracy (All 512 MTP Experts — 2,516,582,400 Parameters)

| Scope | Method | NRMSE ↓ | SNR (dB) ↑ | Cosine Similarity ↑ | Relative MAE ↓ |
|---|---|---:|---:|---:|---:|
| 15 sampled experts (45 tensors, 73.7M params)* | Naive RTN (`absmax / 7.0`) | 0.126146 | 17.983 | 0.992141 | 13.40% |
| 15 sampled experts (45 tensors, 73.7M params)* | **25-pt `[-8,+7]` MSE (ours)** | **0.108306** | **19.307** | **0.994118** | **11.08%** |
| **All 512 experts (1,536 tensors, 2.52B params)** | Naive RTN (`absmax / 7.0`) | 0.127314 | 17.902 | 0.991997 | 13.50% |
| **All 512 experts (1,536 tensors, 2.52B params)** | **25-pt `[-8,+7]` MSE (ours)** | **0.109306 (-14.1%)** | **19.227 (+1.33 dB)** | **0.994008** | **11.16% (-17.4%)** |

*\*Exact same 15 expert indices `[0,1,2,3,15,31,63,95,127,191,255,319,383,447,511]` reported in prior RTN error benchmarks.*

### 2. End-to-End `vLLM v0.35.0` Benchmarks (Single NVIDIA A100 80GB PCIe)

Measured on identical real Python coding, PostgreSQL analytical SQL, and async refactoring prompts (`max_tokens=600`, `temperature=0.0`) plus `vllm bench serve` concurrency suites (full details in [`evidence/a100_80gb_benchmarks.md`](evidence/a100_80gb_benchmarks.md)):

| Configuration | Sidecar | Offload | Context | MTP-3 Accept | Tok / Step | Coding Decode | `sharegpt_c1` (TPOT) | `sharegpt_c16` (TPOT) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| No MTP baseline (pure text) | — | 0 GiB | 128K | — | 1.00 | 79.6 tok/s | 75.6 (12.2ms) | 190.6 (54.4ms) |
| Original BF16 MTP-3 | 4.86 GiB | 5 GiB UVA | 128K | 53.7% | 2.61 | 76.6 (e2e) | — | 116.7 |
| Naive RTN INT4 MTP-3 | 1.39 GiB | 0 GiB | 64K | 47.2% | 2.41 | 131.2 tok/s | 115.9 (8.1ms) | 234.7 (11.6ms) |
| **MSE-25pt INT4 MTP-3 (ours)** | **1.39 GiB** | **0 GiB** | **64K** | **54.0%** | **2.62** | **140.4–160.5 tok/s** | **116.1 (8.1ms)** | **230.0 (10.9ms)** |

Per-position MTP-3 acceptance on real tasks: **`p0 = 72.0%`, `p1 = 51.5%`, `p2 = 38.6%`** (vs BF16 original `p0 = 71.4%`, `p1 = 51.6%`, `p2 = 38.2%`).

---

## Quick Start / 快速使用

### Step 1: Download the Base Checkpoint & This Delta / 下载基座模型与本补丁

**From HuggingFace:**
```bash
hf download Intel/Qwen3.8-Flash-Next-W4A16-AutoRound --local-dir /models/qwen38-base
hf download <YOUR_HF_REPO_ID> --local-dir /models/qwen38-mtp-int4-mse-delta
```

**From ModelScope / 从魔搭社区下载：**
```bash
modelscope download --model Intel/Qwen3.8-Flash-Next-W4A16-AutoRound --local_dir /models/qwen38-base
modelscope download --model <YOUR_MS_REPO_ID> --local_dir /models/qwen38-mtp-int4-mse-delta
```

### Step 2: Build a Zero-Copy Symlink Overlay / 构建零拷贝软链目录

```bash
BASE=/models/qwen38-base
DELTA=/models/qwen38-mtp-int4-mse-delta
MODEL=/models/qwen38-w4a16-mtpmse

mkdir -p "$MODEL"
for f in "$BASE"/*; do
  ln -s "$f" "$MODEL/$(basename "$f")"
done

rm -f "$MODEL/model_extra_tensors.safetensors" \
      "$MODEL/config.json" \
      "$MODEL/quantization_config.json" \
      "$MODEL/model.safetensors.index.json"

cp "$DELTA/model_extra_tensors.safetensors" \
   "$DELTA/config.json" \
   "$DELTA/quantization_config.json" \
   "$DELTA/model.safetensors.index.json" \
   "$MODEL/"
```

### Step 3: Serve with Stock `vLLM v0.35.0` / 使用原生 vLLM 启动

Example for a single **NVIDIA A100 80GB** (0 expert offload, lossless 64K context, 128 GiB host CPU KV cache):

```bash
vllm serve /models/qwen38-w4a16-mtpmse \
  --served-model-name Qwen3.8-Flash-Next-W4A16-AutoRound \
  --language-model-only \
  --max-model-len 65536 \
  --gpu-memory-utilization 0.99 \
  --max-num-seqs 16 \
  --enable-prefix-caching \
  --kv-offloading-backend native \
  --kv-offloading-size 128 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  --reasoning-parser qwen3 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder
```

> **Tip for 96 GB Hopper GPUs (H20 / H100)**: You can keep `--max-model-len 262144` (or `131072`) and optionally add `--kv-cache-dtype fp8` + multimodal inputs; saving 3.47 GiB VRAM directly adds ~250K–300K extra GPU KV tokens on 96 GB cards.
>
> **Need 128K full multimodal + 32-bit `GatedDeltaNet` state + 4-bit `MTP-3` on a single 80 GB GPU (A100 / H800)?** See our companion release [`Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4`](../Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4/MODEL_CARD.md), which adds activation-calibrated `W8A16` hybrid attention (`-2.43 GiB` extra VRAM) with verified zero degradation across 2,725 paired items (`p = 0.8380`).

---

## Reproducibility / 从零复现

You can regenerate the exact `model_extra_tensors.safetensors` and JSON metadata directly from `Intel/Qwen3.8-Flash-Next-W4A16-AutoRound` in ~15 seconds on any PyTorch GPU:

```bash
python3 tools/quantize_mtp_mse_w4a16.py \
  --source-dir /models/qwen38-base \
  --delta-dir /models/qwen38-mtp-int4-mse-delta \
  --overlay-dir /models/qwen38-w4a16-mtpmse
```

Integrity hashes for all files are provided in [`SHA256SUMS`](SHA256SUMS) and source provenance is documented in [`DERIVATION.txt`](DERIVATION.txt).

---

## Credits & License / 致谢与许可

- **Upstream Base Model**: [`Qwen/Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) (Qwen Community License 1.0)
- **W4A16 AutoRound Checkpoint**: [`Intel/Qwen3.8-Flash-Next-W4A16-AutoRound`](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound)
- **Prior Community RTN MTP Deltas**: Credit to earlier community efforts demonstrating GPTQ-Marlin INT4 packing for Qwen3.8 MTP routed experts (`hampsonw/Qwen3.8-Flash-Next-W4A16-AutoRound-MTP-INT4-Experts`, `Saren/Qwen3.8-Flash-Next-W4A16-AutoRound-hybrid-MTP_int4RTN`). This release extends that pattern with per-group 25-point full-range `[-8, +7]` MSE clipping to eliminate RTN's acceptance-rate degradation.
- **License**: Model weights and metadata follow the upstream **Qwen Community License 1.0** ([`LICENSE`](LICENSE)). The standalone quantization script in `tools/` is released under **Apache-2.0** ([`tools/LICENSE-Apache-2.0`](tools/LICENSE-Apache-2.0)).
