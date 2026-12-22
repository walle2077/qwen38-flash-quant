---
license: other
license_name: qwen-community-1.0
license_link: https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/LICENSE
library_name: vllm
pipeline_tag: image-text-to-text
base_model:
  - Intel/Qwen3.8-Flash-Next-W4A16-AutoRound
base_model_relation: quantized
tags:
  - qwen3.8
  - multimodal
  - gated-deltanet
  - auto-round
  - gptq
  - w8a16
  - w4a16
  - mtp
  - speculative-decoding
  - marlin
  - delta
  - requires-base-model
  - vllm
---

# Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4

**English** | [简体中文](README_zh.md) · **Code & Benchmarks**: [GitHub (`walle2077/qwen38-flash-quant`)](https://github.com/walle2077/qwen38-flash-quant) · **Mirrors**: [HuggingFace](https://huggingface.co/nh567/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4) · [ModelScope](https://modelscope.cn/models/QoHpKY/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4)

> **Delta overlay for 80 GB GPU `128K` multimodal serving**: Requires only the two unchanged upstream files `model-00016-of-00017.safetensors` (`51.2B` N-gram embedding table) and `model-00017-of-00017.safetensors` (`embed_tokens`, `lm_head`, `visual.*`) plus tokenizer files from [`Intel/Qwen3.8-Flash-Next-W4A16-AutoRound`](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound) (`revision 4c67bf686b7f7fd386bae6b07ab59e8ff1d5b897`), saving `78.4 GiB` of redundant downloads.
> - **VRAM**: `67.80 GiB` loaded (`7.10–7.33 GiB` = `135,971–143,321` GPU KV tokens, `0 GiB` PCIe expert offload; fits inside A100 80GB `79.25 GiB` usable VRAM with `0` overflow).
> - **Host RAM**: Supports **`40.9 GiB`** (NVMe `disk_offload`), **`93.5 GiB`** (`NVFP4` N-gram table), **`170.2 GiB`** (`FP8` N-gram table), or `266.6 GiB` (default BF16 N-gram table + `128 GiB` host KV).

## Quantization Summary & Host RAM Configurations

- **4-bit `MTP-3` Draft Experts (`-3.47 GiB`, `4.86 → 1.39 GiB`)**: 25-point `[-8, +7]` MSE symmetric `W4A16` (`group_size=128`) across `512` routed MTP experts (`19.23 dB` weight SNR, `54.0%` coding acceptance).
- **Calibrated 8-bit Hybrid Attention (`-2.43 GiB`, `4.98 → 2.55 GiB`)**: Cholesky GPTQ symmetric `W8A16` (`group_size=128`, `bfloat16`-snapped scales, `50.42 dB` mean held-out layer SNR) across `108` `GatedDeltaNet` and `48` `QSA` projections, calibrated on `256` deduplicated public `train`-split multimodal samples; `GatedDeltaNet` decay gates, QSA `indexer`, `visual.*`, `shared_expert`, `hyper_connection*`, `embed_tokens`, and `lm_head` stay in 16/32-bit with `--mamba-ssm-cache-dtype float32`.

Measured under identical conditions (`1 × NVIDIA A100 80GB PCIe`, stock `vLLM v0.35.0`, `GDN8Calib-FP32-MTPW4`, `128K` multimodal + 4-bit `MTP-3`, `0 GiB` expert offload):

| Host RAM Tier & 51.2B N-gram Table Mode | N-gram Table (`Host KV`) | Container RAM | GPU KV Tokens | `768`-tok `xhigh` `bs=1` / `bs=8` | `80K` PPL (`191,902` tok, Top-1) | `306`-Item Paired Acc (McNemar `p`)§ |
|---|---|---|---|---|---|---|
| **≥ 262 GiB RAM** (320–384 GiB rec.): Default BF16 (`cpu_offload`) | `95.37 GiB` (`128 GiB`) | `266.6 GiB` | `135,971` | `136.5` / `349.5 tok/s` | `3.51009` (baseline) | `258/306` (84.31%, baseline) |
| **192–256 GiB RAM**: Local `FP8` (`tools/quantize_ngram_ple.py`) | `47.68 GiB` (`64 GiB`) | **`170.2 GiB`** | `139,646` | **`150.0`** / **`367.4 tok/s`** | **`3.51167`** (`+0.045%`, `96.18%`) | `251/306` (82.03%, `p=0.31`) |
| **128 GiB RAM (no fast NVMe)**: Local `NVFP4` (`tools/quantize_ngram_ple.py`) | `26.82 GiB` (`32 GiB`) | **`93.5 GiB`** | `140,871` | `145.1` / `365.8 tok/s` | `3.52623` (`+0.46%`, `95.31%`) | `256/306` (83.66%, `p=0.84`) |
| **64–96 GiB RAM + NVMe**: BF16 on SSD (`disk_offload` + `lazy`) | `95.37 GiB` SSD (`32 GiB`) | **`40.9 GiB`** | **`143,321`** | `131.7` / `340.1 tok/s` (evicted cache) | `3.51009` (bit-identical) | `258/306` (84.31%, bit-identical) |

*§Paired `pass@1` across `BFCL v4 Live` (`76`), `IFBench` (`50`), `GPQA Diamond` (`40`), `LiveCodeBench v6` (`40`), and `AIME 2026` (`30`) at `medium` plus `RULER 32K/64K/112K` (`36`), `LongBench-v2 short` (`30`), and `Video MP4` (`4`) at `xhigh`.*

## Paired Accuracy Evaluation (`128K` Context Window, `0` Truncations)

- **8 Official Full-Set Benchmarks (`reasoning_effort="xhigh"`, `2,343` items)**: **`2,037/2,343 (86.94%)`** vs untouched-attention `Intel/Qwen3.8-Flash-Next-W4A16-AutoRound` **`2,036/2,343 (86.90%)`** (`+0.04 pp`, 95% CI `[-1.03, +1.12] pp`, McNemar `p = 1.0000`).
- **All Paired Evaluations (`2,725` evaluations = `2,489` `xhigh` + `236` `medium`)**: **`2,353/2,725 (86.35%)`** vs **`2,349/2,725 (86.20%)`** (`+0.15 pp`, 95% CI `[-0.91, +1.20] pp`, McNemar `p = 0.8376`); `191,902`-token `80K` PPL `3.51496 → 3.51009` (`96.31%` top-1 agreement).

| Benchmark (`N`) | Reasoning Effort | `Qwen3.8-Flash-Next` Official BF16* | `Intel` W4A16 (`128K`) | **`GDN8Calib-FP32-MTPW4` (`128K` + `MTP-3`)** | McNemar `p` |
|---|---|---:|---:|---:|---:|
| `IFBench` (`300`, strict / loose) | `xhigh` | 81.3% | `223/300` (74.33%) / `244/300` (81.33%) | **`222/300` (74.00%) / `244/300` (81.33%)** | `1.0000` |
| `GPQA Diamond` (`198`) | `xhigh` | 91.7% | `181/198` (91.41%) | **`182/198` (91.92%)** | `1.0000` |
| `LiveCodeBench v6` (`175`) | `xhigh` | 91.9% | `155/175` (88.57%) | **`157/175` (89.71%)** | `0.7266` |
| `RealWorldQA` (`765`) | `xhigh` | 88.5% | `661/765` (86.41%) | **`663/765` (86.67%)** | `0.8877` |
| `MathVision testmini` (`304`, without Code Interpreter) | `xhigh` | 90.6%† | `264/304` (86.84%) | **`261/304` (85.86%)** | `0.7011` |
| `AIME 2025` / `AIME 2026` (`30` each) | `xhigh` | — | `30/30` (100.00%) / `30/30` (100.00%) | **`30/30` (100.00%) / `29/30` (96.67%)** | `1.0000` |
| `IFEval` (`541`, strict / loose) | `xhigh` | — | `492/541` (90.94%) / `509/541` (94.09%) | **`493/541` (91.13%) / `505/541` (93.35%)** | `1.0000` |
| `BFCL v4 Live` (`76`) | `xhigh` | — | `58/76` (76.32%) | **`55/76` (72.37%)** | `0.6291` |
| `LongBench-v2` (`30`, `short` subset) | `xhigh` | — | `16/30` (53.33%) | **`20/30` (66.67%)** | `0.2188` |
| `RULER` (`32K / 64K / 112K`, `36`) | `xhigh` | — | `32/36` (88.89%) | **`33/36` (91.67%)** | `1.0000` |
| `Video MP4 Temporal` (`4`) | `xhigh` | — | `3/4` (75.00%) | **`3/4` (75.00%)** | `1.0000` |
| 5-Suite `medium` Evaluation (`236`)‡ | `medium` | — | `204/236` (86.44%) | **`205/236` (86.86%)** | `1.0000` |

*\*Official BF16 figures are from [`Qwen/Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) (multi-trial `avg@K`; `—` = unpublished). Both W4A16 columns are single-pass `pass@1` paired runs. †Official `90.6%` is on full `MathVision` without Code Interpreter. ‡`BFCL v4 Live` (`62/76` vs `62/76`), `IFBench` strict (`42/50` vs `41/50`), `GPQA Diamond` (`35/40` vs `37/40`), `LiveCodeBench` (`39/40` vs `39/40`), `AIME 2026` (`27/30` vs `25/30`).*

## Matched-Concurrency Throughput, TPOT & GPU Energy

**Measured Hardware & Runtime Config**: `1 × NVIDIA A100-PCIE-80GB` (NVML hardware energy), dual-socket Xeon 8358P with local NUMA RAM binding (`95.37 GiB` BF16 N-gram table in pinned host RAM + `128 GiB` host KV cache), stock `vLLM v0.35.0`, `128K` multimodal enabled, `--mamba-ssm-cache-dtype float32`, `0 GiB` expert offload, `reasoning_effort="xhigh"`. Every row uses identical client concurrency (`bs`) and identical prompts on both models:

| Workload & Matched Concurrency (`xhigh`) | `Intel` W4A16 (No MTP: `tok/s` · `TPOT` · `J/tok`) | **`GDN8Calib-FP32-MTPW4` (4-bit MTP-3: `tok/s` · `TPOT` · `J/tok`)** | Relative Delta (`Δ tok/s` / `Δ TPOT` / `Δ J/tok`) |
|---|---|---|---|
| `RULER` (`32K / 64K / 112K`, `bs=1`, `36`)¶ | `71.7 tok/s` · `—` · `—` (`73.8 min`) | **`140.2 tok/s` · `—` · `2.03 J/tok`** (`33.5 min`) | **`+95.5%` / `—` / `—`** |
| `IFBench` real prompts (`bs=1`) | `78.7` · `12.55 ms` · `3.32 J/tok` | **`138.7` · `7.07 ms` · `2.06 J/tok`** | **`+76.2%` / `-43.7%` / `-38.0%`** |
| `STEM` reasoning (`bs=1` / `bs=4` / `bs=6`) | `78.3` / `233.8` / `332.1 tok/s` | **`124.5` / `333.4` / `423.1 tok/s`** | **`+59.1%` / `+42.6%` / `+27.4%`** |
| `IFBench` real prompts (`bs=4`) | `247.1` · `15.89 ms` · `1.16 J/tok` | **`335.8` · `10.55 ms` · `0.883 J/tok`** | **`+35.9%` / `-33.6%` / `-24.1%`** |
| `IFBench` real prompts (`bs=8`) | `372.4` · `19.67 ms` · `0.770 J/tok` | **`404.0` · `12.48 ms` · `0.729 J/tok`** | **`+8.5%` / `-36.6%` / `-5.3%`** |
| `RealWorldQA` (`bs=8`, `765` items) | `380.1` · `17.5 ms` · `0.778 J/tok` | `373.3` · **`10.7 ms`** · `0.795 J/tok` | `-1.8%` / **`-38.8%`** / `+2.2%` |
| `STEM` reasoning (`bs=8`) | `410.2` · `19.08 ms` · `0.726 J/tok` | `394.7` · **`13.66 ms`** · `0.737 J/tok` | `-3.8%` / **`-28.4%`** / `+1.4%` |
| `IFBench` real prompts (`bs=10`)‖ | `444.1` · `20.25 ms` · `0.670 J/tok` | `424.5` · **`12.48 ms`** · `0.696 J/tok` | `-4.4%` / **`-38.4%`** / `+3.8%` |
| `STEM` reasoning (`bs=10`)‖ | `481.5` · `20.34 ms` · `0.623 J/tok` | `384.0` · **`12.90 ms`** · `0.771 J/tok` | `-20.2%` / **`-36.6%`** / `+23.8%` |

## Quick Start

```bash
set -euo pipefail
BASE=/models/qwen38-base DELTA=/models/qwen38-gdn8calib-delta MODEL=/models/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4

# 1. Download delta + ONLY unchanged upstream files model-00016/00017-of-00017.safetensors & tokenizer (-78.4 GiB saved)
hf download "${QWEN38_GDN8_DELTA_REPO:-nh567/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4}" --local-dir "$DELTA"
(cd "$DELTA" && sha256sum -c SHA256SUMS)
python3 "$DELTA/tools/assemble_overlay.py" --download --preset gdn8calib-mtpw4 --base-dir "$BASE" --delta-dir "$DELTA" --output-dir "$MODEL"

# 2. Optional for 128-256 GiB RAM hosts without fast NVMe: convert N-gram embedding file to FP8 (47.68 GiB) or NVFP4 (26.82 GiB)
# python3 "$DELTA/tools/quantize_ngram_ple.py" --source-dir "$MODEL" --output-dir /models/ple-fp8 --format fp8 --patch-overlay-dir "$MODEL"

# 3. Serve via Docker Compose (for 41 GiB NVMe disk_offload, export QWEN38_ENGRAM_CONFIG='{"disk_offload":true}' QWEN38_LOAD_STRATEGY=lazy QWEN38_KV_OFFLOAD_GB=32 QWEN38_SHM_SIZE=48g QWEN38_MEM_LIMIT=96g)
export QWEN38_MODEL_DIR="$MODEL" QWEN38_NUMA_MEM_NODE=1
docker compose -f "$DELTA/deploy/compose.a100_80gb_128k_mm_gdn8calib_mtpw4.yaml" up --no-start
docker update --cpuset-mems "$QWEN38_NUMA_MEM_NODE" qwen38-vllm && docker start qwen38-vllm
```

- **Notes & License**: ¶`RULER` baseline ran before 1 Hz NVML attach. ‖At `bs=10`, no-MTP `Intel` runs `--max-num-seqs 16` vs `--max-num-seqs 8` for `MTP-3`. `FP8` N-gram table and NUMA-local CPU KV offloading follow `Qwen/Qwen3.8-Flash-Next-FP8`, `llm-compressor#3469`, and `vLLM` docs. Keep static `MTP-3` for `1–8` streams (dynamic `num_speculative_tokens_per_batch_size` regressed throughput `45.9%–56.1%` on 80 GB VRAM); omit `tools` or pass `tool_choice="none"` on doc-only turns (`vLLM` [#57541](https://github.com/vllm-project/vllm/issues/57541)). Checksums: [`SHA256SUMS`](SHA256SUMS) · Lineage: [`DERIVATION.txt`](DERIVATION.txt). Weights: **[Qwen Community License 1.0](LICENSE)** · Tooling (`tools/`, [`walle2077/qwen38-flash-quant`](https://github.com/walle2077/qwen38-flash-quant)): **[Apache-2.0](tools/LICENSE-Apache-2.0)** · Contact: [hel978961@gmail.com](mailto:hel978961@gmail.com).
