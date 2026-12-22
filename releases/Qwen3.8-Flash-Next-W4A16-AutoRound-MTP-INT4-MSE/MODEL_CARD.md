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

# Qwen3.8-Flash-Next-W4A16-AutoRound — MSE-Clipped INT4 MTP Experts Delta (1.39 GiB)

> **Delta overlay only / 仅含增量补丁（`1.39 GiB`）**：This repository is **NOT** a standalone full checkpoint. It provides the quantized MTP sidecar (`model_extra_tensors.safetensors`) plus updated metadata (`config.json`, `quantization_config.json`, `model.safetensors.index.json`) to overlay on top of [`Intel/Qwen3.8-Flash-Next-W4A16-AutoRound`](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound) (`revision 4c67bf686b7f7fd386bae6b07ab59e8ff1d5b897`).
>
> **Host System RAM Prerequisite**: With `--engram-config '{"cpu_offload":true,"use_thp":true}'` (`95.37 GiB` CPU-resident N-gram embeddings) and `--kv-offloading-size 128` (`128 GiB` host CPU KV cache), active host memory reaches `~262 GiB` (`320–384 GiB` system RAM recommended; reduce `--kv-offloading-size` proportionally on hosts with less RAM).

---

## Highlights / 核心亮点

- **Saves 3.47 GiB GPU VRAM (Sidecar `4.86 GiB → 1.39 GiB`)**: Quantizes **only** the `512` routed experts (`1,536` tensors, `4.69 GiB → 1.22 GiB`) inside `model_extra_tensors.safetensors` to GPTQ-Marlin symmetric `W4A16` (`group_size=128`), leaving `~173 MiB` of non-expert MTP tensors/headers and all `48` main model layers (`16` numbered upstream shards `00001`, `00003`–`00017`) completely untouched.
- **Unchanged Target Model Weights**: Because speculative decoding verifies every drafted token against the unmodified target model via rejection sampling (Leviathan et al., ICML 2023, `arXiv:2211.17192`, Appendix A.1), quantizing only the MTP draft experts preserves the target sampling distribution in theory (subject to standard floating-point and batching numerics in `vLLM v0.35.0`).
- **Full BF16 MTP-3 Acceptance Parity via 25-Point `[-8, +7]` MSE Clipping**: In our controlled single-A100 reproduction, naive symmetric `absmax / 7.0` RTN on the 512 MTP experts drops coding MTP-3 acceptance by **-6.5 percentage points** (`53.7% → 47.2%`). Per-group **25-point full-range `[-8, +7]` MSE clipping** cuts weight NRMSE by **14.1%** (`+1.33 dB` SNR across all `2.52B` MTP expert parameters) and **recovers BF16 MTP-3 acceptance on coding workloads (`54.0%`, `2.62 tok/step`)**.
- **Unlocks Zero-Offload MTP-3 on Single 80 GB GPUs (A100 / H800) & Extra KV on 94–96 GB GPUs (H20 / H100 NVL)**: On a single NVIDIA A100 80GB PCIe (`vLLM v0.35.0`), the `4.86 GiB` BF16 MTP sidecar cannot boot at 0 offload even at 32K context; this `1.39 GiB` delta runs **0-offload 64K pure-text context + MTP-3**, lifting Python coding decode from **`79.6 → 140.4 tok/s`** (`133.7–160.5 tok/s` across SQL/coding/refactoring tasks) and cutting pure-text `sharegpt_c16` TPOT p50 from **`54.4 ms → 10.9 ms`**.
- **Drop-In Native `vLLM v0.35.0` Marlin Support**: Runs natively on stock `vLLM` (`MarlinExperts [w=int4, a=none]`) with zero engine patches.

---

## Why Per-Group MSE Clipping Beats Naive RTN / 为什么用 25 点 MSE 裁剪替代朴素 RTN

In [`Intel/Qwen3.8-Flash-Next-W4A16-AutoRound`](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound), `.*mtp.*` was placed in `ignore_layers`, leaving the 512 MTP routed experts in BF16 (`4.69 GiB` expert payload inside the `4.86 GiB` sidecar). MoE expert weights contain heavy per-group outliers: setting `scale = amax(|w|) / 7.0` wastes quantization resolution across the bulk of the distribution and ignores the `-8` code in signed 4-bit integers.

Our script (`tools/quantize_mtp_mse_w4a16.py`):
1. Uses the full 16-level signed INT4 range `[-8, +7]` with base scale `s0 = amax(|w|) / 7.5` per 128-element group.
2. Searches a 25-point clipping grid `alpha = 0.64 + 0.015 * i` (`i = 0..24`, covering `[0.64, 1.00]`) using FP16-rounded scales, picking the per-group scale that minimizes L2 reconstruction error `||dequant(quant(w)) - w||_2^2` (trading higher tail clipping `max_abs_error` `0.0718 → 0.1370` on extreme outliers for lower bulk error across all `2.52B` weights).
3. Packs weights into AutoRound/GPTQ INT4 layout (`qweight` int32, `scales` float16, `qzeros = 0x77777777`) in ~15 seconds on one GPU.

### 1. Weight Reconstruction Accuracy (All 512 MTP Experts — 2,516,582,400 Parameters)

| Scope | Method | NRMSE ↓ | SNR (dB) ↑ | Cosine Similarity ↑ | Relative MAE ↓ | Max Abs Error |
|---|---|---:|---:|---:|---:|---:|
| 15 sampled experts (45 tensors, 73.7M params)* | Local RTN (`absmax / 7.0`) | 0.126146 | 17.983 | 0.992141 | 13.40% | 0.0693 |
| 15 sampled experts (45 tensors, 73.7M params)* | **25-pt `[-8,+7]` MSE (ours)** | **0.108306** | **19.307** | **0.994118** | **11.08%** | 0.0867 |
| **All 512 experts (1,536 tensors, 2.52B params)** | Local RTN (`absmax / 7.0`) | 0.127314 | 17.902 | 0.991997 | 13.50% | 0.0718 |
| **All 512 experts (1,536 tensors, 2.52B params)** | **25-pt `[-8,+7]` MSE (ours)** | **0.109306 (-14.1%)** | **19.227 (+1.33 dB)** | **0.994008** | **11.16% (-17.4%)** | 0.1370 |

*\*Same 15 expert indices `[0,1,2,3,15,31,63,95,127,191,255,319,383,447,511]` used in prior community error checks ([`evidence/quantization_error_comparison.json`](evidence/quantization_error_comparison.json)).*

### 2. End-to-End `vLLM v0.35.0` Benchmarks (Single NVIDIA A100 80GB PCIe)

Measured on identical Python coding, PostgreSQL analytical SQL, and async refactoring prompts (`max_tokens=600`, `temperature=0.0`) plus `vllm bench serve` suites ([`evidence/a100_80gb_benchmarks.md`](evidence/a100_80gb_benchmarks.md)):

| Configuration | Sidecar | Offload | Context | MTP-3 Accept | Tok / Step | Python Coding (`3`-task range) | `sharegpt_c1` (TPOT p50) | `sharegpt_c16` (TPOT p50) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| No MTP baseline (pure text) | — | 0 GiB | 128K | — | 1.00 | 79.6 tok/s | 75.6 (12.2ms) | 190.6 (54.4ms) |
| Original BF16 MTP-3 | 4.86 GiB | 5 GiB UVA | 128K | 53.7% | 2.61 | 76.6 (e2e) | — | 116.7 |
| Local RTN INT4 MTP-3 (`absmax/7`) | 1.39 GiB | 0 GiB | 64K | 47.2% | 2.41 | 131.2 (`121.6–147.1`) | 115.9 (8.1ms) | 234.7 (11.6ms) |
| **MSE-25pt INT4 MTP-3 (ours)** | **1.39 GiB** | **0 GiB** | **64K** | **54.0%** | **2.62** | **140.4 (`133.7–160.5`)** | **116.1 (8.1ms)** | **230.0 (10.9ms)** |

Per-position MTP-3 acceptance on coding tasks: **`p0 = 72.0%`, `p1 = 51.5%`, `p2 = 38.6%`** (vs BF16 original `p0 = 71.4%`, `p1 = 51.6%`, `p2 = 38.2%`).

---

## Quick Start / 快速使用

### Step 1: Download Pinned Base Checkpoint & Verify This Delta

**From HuggingFace (`huggingface-hub >= 0.34.0`):**
```bash
BASE=/models/qwen38-base
DELTA=/models/qwen38-mtp-int4-mse-delta

hf download Intel/Qwen3.8-Flash-Next-W4A16-AutoRound \
  --revision 4c67bf686b7f7fd386bae6b07ab59e8ff1d5b897 \
  --local-dir "$BASE"

hf download "${QWEN38_MTP_DELTA_REPO:?set HuggingFace repo ID}" \
  --local-dir "$DELTA"

(cd "$DELTA" && sha256sum -c SHA256SUMS)
```

**From ModelScope / 从魔搭社区下载：**
```bash
modelscope download --model Intel/Qwen3.8-Flash-Next-W4A16-AutoRound --local_dir /models/qwen38-base
modelscope download --model "${QWEN38_MTP_DELTA_MS_REPO:?set ModelScope repo ID}" --local_dir /models/qwen38-mtp-int4-mse-delta
(cd /models/qwen38-mtp-int4-mse-delta && sha256sum -c SHA256SUMS)
```

### Step 2: Assemble Self-Contained Overlay Directory (Hardlink / Copy, Docker-Safe)

Using hardlinks on the same filesystem avoids extra disk usage while ensuring every file resolves inside Docker containers without external symlink mounts:

```bash
set -euo pipefail
BASE=/models/qwen38-base
DELTA=/models/qwen38-mtp-int4-mse-delta
MODEL=/models/qwen38-w4a16-mtpmse

rm -rf "$MODEL" && mkdir -p "$MODEL"
for f in "$BASE"/*; do
  [ -f "$f" ] || continue
  ln -f "$f" "$MODEL/$(basename "$f")" 2>/dev/null || cp -p "$f" "$MODEL/$(basename "$f")"
done

for name in model_extra_tensors.safetensors config.json quantization_config.json model.safetensors.index.json; do
  test -s "$DELTA/$name"
  rm -f "$MODEL/$name"
  ln -f "$DELTA/$name" "$MODEL/$name" 2>/dev/null || cp -p "$DELTA/$name" "$MODEL/$name"
done
```

### Step 3: Serve with Stock `vLLM v0.35.0`

Single **NVIDIA A100 80GB** (0 expert offload, 64K pure-text context, `128 GiB` host CPU KV cache; pin to the GPU's local NUMA node on dual-socket servers):

```bash
numactl --cpunodebind=1 --membind=1 \
vllm serve /models/qwen38-w4a16-mtpmse \
  --served-model-name Qwen3.8-Flash-Next-W4A16-AutoRound \
  --language-model-only \
  --max-model-len 65536 \
  --gpu-memory-utilization 0.99 \
  --max-num-seqs 16 \
  --enable-prefix-caching \
  --engram-config '{"cpu_offload":true,"dp_shared_memory":false,"use_thp":true}' \
  --kv-offloading-backend native \
  --kv-offloading-size 128 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}' \
  --reasoning-parser qwen3 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder
```

> **Tip for 94–96 GB Hopper GPUs (H20 96GB / H100 NVL 94GB)**: Omit `--language-model-only` to run full 128K–256K multimodal inputs; freeing `3.47 GiB` VRAM adds `~65K` extra BF16 GPU KV tokens at `56.1 KB/tok` (or `~130K` under `--kv-cache-dtype fp8`).
>
> **Need 128K full multimodal + 32-bit `GatedDeltaNet` state + 4-bit `MTP-3` on a single 80 GB GPU (A100 / H800)?** See our companion release `Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4`, which adds activation-calibrated `W8A16` hybrid attention (`-2.43 GiB` extra VRAM) and matches untouched-attention `Intel` W4A16 across 2,725 paired evaluations (`86.35%` vs `86.20%`, `+0.15 pp`, 95% Wald CI `[-0.91, +1.20] pp`, exact McNemar `p = 0.8376`).

---

## Reproducibility / 从零复现

Regenerate `model_extra_tensors.safetensors` and JSON metadata from `Intel/Qwen3.8-Flash-Next-W4A16-AutoRound` (`source_sidecar_sha256 = e9e4786a8ef584c9cb112b0a2ce7063cb72db8e002694888d2a36d440edad83d`):

```bash
python3 tools/quantize_mtp_mse_w4a16.py \
  --source-dir /models/qwen38-base \
  --delta-dir /models/qwen38-mtp-int4-mse-delta \
  --overlay-dir /models/qwen38-w4a16-mtpmse
```

Integrity hashes are listed in [`SHA256SUMS`](SHA256SUMS) and provenance in [`DERIVATION.txt`](DERIVATION.txt).

---

## Credits & License / 致谢与许可

- **Upstream Base Model**: [`Qwen/Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) (Qwen Community License 1.0)
- **W4A16 AutoRound Checkpoint**: [`Intel/Qwen3.8-Flash-Next-W4A16-AutoRound`](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound) (`revision 4c67bf686b7f7fd386bae6b07ab59e8ff1d5b897`)
- **Prior Community RTN MTP Deltas**: Credit to earlier community efforts demonstrating GPTQ-Marlin INT4 packing for Qwen3.8 MTP routed experts (`hampsonw/Qwen3.8-Flash-Next-W4A16-AutoRound-MTP-INT4-Experts`, `Saren/Qwen3.8-Flash-Next-W4A16-AutoRound-hybrid-MTP_int4RTN`).
- **License**: Model weights and configuration derivatives inherit the **Qwen Community License 1.0** ([`LICENSE`](LICENSE), including its commercial attribution and MaaS/AI-Assistant licensing clauses). The quantization script in `tools/` is licensed under **Apache-2.0** ([`tools/LICENSE-Apache-2.0`](tools/LICENSE-Apache-2.0)).
