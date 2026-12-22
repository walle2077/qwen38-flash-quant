# qwen38-flash-quant

[![Code License: Apache-2.0](https://img.shields.io/badge/Code-Apache--2.0-blue.svg)](LICENSE)
[![Weights License: Qwen Community 1.0](https://img.shields.io/badge/Weights-Qwen%20Community%201.0-green.svg)](releases/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4/LICENSE)
[![Engine: vLLM v0.35.0](https://img.shields.io/badge/vLLM-v0.35.0-orange.svg)](deploy/)

**English** | [简体中文](README_zh.md)

Quantization exporters, selective overlay assembler, Docker Compose templates, and 2,725-evaluation paired benchmarks for [`Intel/Qwen3.8-Flash-Next-W4A16-AutoRound`](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound) on `vLLM v0.35.0`. Module byte breakdown, literature verification, and `vLLM` key-mapping notes are in [`docs/quantization_rationale_and_pitfalls.md`](docs/quantization_rationale_and_pitfalls.md).

## Released Weight Deltas

On a single 80 GB GPU (`79.25 GiB` usable CUDA VRAM with ECC enabled), loading [`Intel/Qwen3.8-Flash-Next-W4A16-AutoRound`](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound) (`revision 4c67bf686b7f7fd386bae6b07ab59e8ff1d5b897`) with the vision encoder, `128K` context, `float32` `GatedDeltaNet` recurrent state, and the `4.86 GiB` BF16 `MTP-3` draft weights requires `73.70 GiB` for weights plus `4.35 GiB` runtime overhead and `7.10 GiB` for 128K GPU KV cache (`85.15 GiB` total, overflowing `79.25 GiB` by `+5.90 GiB`). Enabling the minimum `5 GiB` PCIe UVA expert offload cuts `vllm bench serve` `len8k` (`c=8`) throughput from `150.8` to `55.7 tok/s`.

| Target GPU & Serving Condition | Weight Delta Repository | Quantization Scheme Relative to `Intel` W4A16 | GPU Weight Memory |
|---|---|---|---|
| **94–96 GB GPU** (`128K` multimodal) or **80 GB GPU** (`64K` text-only) | [`Qwen3.8-Flash-Next-W4A16-AutoRound-MTP-INT4-MSE`](releases/Qwen3.8-Flash-Next-W4A16-AutoRound-MTP-INT4-MSE/README.md) ([HF](https://huggingface.co/nh567/Qwen3.8-Flash-Next-W4A16-AutoRound-MTP-INT4-MSE) · [ModelScope](https://modelscope.cn/models/QoHpKY/Qwen3.8-Flash-Next-W4A16-AutoRound-MTP-INT4-MSE)) | 25-point `[-8, +7]` MSE symmetric `W4A16` (`group_size=128`) on `512` `MTP-3` draft experts; target model weights unchanged | **`-3.47 GiB`** (`model_extra_tensors.safetensors` `4.86 → 1.39 GiB`) |
| **80 GB GPU** (`128K` multimodal + `float32` GDN state + `MTP-3`) | [`Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4`](releases/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4/README.md) ([HF](https://huggingface.co/nh567/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4) · [ModelScope](https://modelscope.cn/models/QoHpKY/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4)) | Combines the 4-bit `MTP-3` delta with 256-sample activation-calibrated `bfloat16`-scale Cholesky GPTQ `W8A16` (`group_size=128`) across `36` `GatedDeltaNet` + `12` `QSA` layers | **`-5.90 GiB` total** (`67.80 GiB` loaded, `0 GiB` expert offload) |

## Host RAM Configurations for the 51.2B N-gram Embedding Table

File `model-00016-of-00017.safetensors` stores the `51.20B` Layer-2 N-gram `per_layer_embeddings` (PLE) table (`95.37 GiB` in BF16). All 4 configurations below were measured under identical serving conditions (`1 × NVIDIA A100 80GB PCIe`, stock `vLLM v0.35.0`, `GDN8Calib-FP32-MTPW4`, `128K` multimodal + 4-bit `MTP-3` + `float32` GDN state, `0 GiB` expert offload; full JSON in [`results/ngram_ple_and_runtime/ple_and_runtime_summary.json`](results/ngram_ple_and_runtime/ple_and_runtime_summary.json)):

| Host RAM Tier & N-gram Table Mode | N-gram Table (`Host KV`) | Measured Container RAM | GPU KV Tokens | `768`-tok `xhigh` `bs=1` / `bs=8` | `80K` PPL (`191,902` tok, Top-1) | `306`-Item Paired Acc (McNemar `p`)§ |
|---|---|---|---|---|---|---|
| **≥ 262 GiB RAM** (320–384 GiB rec.): Default BF16 (`cpu_offload`) | `95.37 GiB` (`128 GiB`) | `266.6 GiB` | `135,971` | `136.5` / `349.5 tok/s` | `3.51009` (baseline) | `258/306` (84.31%, baseline) |
| **192–256 GiB RAM**: Local `FP8` (`31.56 dB` SNR) | `47.68 GiB` (`64 GiB`) | **`170.2 GiB`** | `139,646` | **`150.0`** / **`367.4 tok/s`** | **`3.51167`** (`+0.045%`, `96.18%`) | `251/306` (82.03%, `p=0.31`) |
| **128 GiB RAM (no fast NVMe)**: Local `NVFP4` (`21.30 dB` SNR) | `26.82 GiB` (`32 GiB`) | **`93.5 GiB`** | `140,871` | `145.1` / `365.8 tok/s` | `3.52623` (`+0.46%`, `95.31%`) | `256/306` (83.66%, `p=0.84`) |
| **64–96 GiB RAM + NVMe**: BF16 on SSD (`disk_offload` + `lazy`) | `95.37 GiB` SSD (`32 GiB`) | **`40.9 GiB`** | **`143,321`** | `131.7` / `340.1 tok/s` (evicted cache) | `3.51009` (bit-identical) | `258/306` (84.31%, bit-identical) |

*§Paired `pass@1` across `BFCL v4 Live` (`76`), `IFBench` (`50`), `GPQA Diamond` (`40`), `LiveCodeBench v6` (`40`), and `AIME 2026` (`30`) at `reasoning_effort="medium"` plus `RULER 32K/64K/112K` (`36`), `LongBench-v2 short` (`30`), and `Video MP4 Temporal` (`4`) at `reasoning_effort="xhigh"`. `FP8` N-gram table and NUMA-local host KV offloading follow [`Qwen/Qwen3.8-Flash-Next-FP8`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next-FP8), `llm-compressor#3469`, and `vLLM` CPU KV offload docs.*

## Paired Accuracy Evaluation (`128K` Context Window, `0` Truncations)

- **8 Official Full-Set Benchmarks (`reasoning_effort="xhigh"`, `2,343` distinct items)**: **`2,037/2,343 (86.94%)`** vs untouched-attention `Intel/Qwen3.8-Flash-Next-W4A16-AutoRound` **`2,036/2,343 (86.90%)`** (`+0.04 pp`, 95% paired Wald CI `[-1.03, +1.12] pp`, exact McNemar `p = 1.0000`).
- **All Paired Evaluations (`2,725` evaluations = `2,489` `xhigh` items + `236` `medium` items)**: **`2,353/2,725 (86.35%)`** vs **`2,349/2,725 (86.20%)`** (`+0.15 pp`, 95% paired Wald CI `[-0.91, +1.20] pp`, exact McNemar `p = 0.8376`).
- **80K Teacher-Forced Logprob Evaluation (`191,902` tokens)**: Perplexity `3.51496 → 3.51009` (`-0.14%`), top-1 token agreement `96.31%` (`184,826/191,902`).

| Benchmark (`N`) | Reasoning Effort | `Qwen3.8-Flash-Next` Official BF16* | `Intel` W4A16 (`128K`) | **`GDN8Calib-FP32-MTPW4` (Ours)** | McNemar `p` |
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

*\*Official BF16 scores are from [`Qwen/Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) (multi-trial `avg@K`; `—` = unpublished). Both W4A16 columns are single-pass `pass@1` paired runs under identical `EvalScope` settings. †Official `90.6%` is on full `MathVision` without Code Interpreter (`95.7%` with Code Interpreter). ‡Comprises `BFCL v4 Live` (`62/76` vs `62/76`), `IFBench` strict (`42/50` vs `41/50`), `GPQA Diamond` (`35/40` vs `37/40`), `LiveCodeBench` (`39/40` vs `39/40`), and `AIME 2026` (`27/30` vs `25/30`); full metrics in [`results/paired_2725_eval/full_paired_eval_and_telemetry.json`](results/paired_2725_eval/full_paired_eval_and_telemetry.json).*

## Matched-Concurrency Throughput, TPOT & GPU Energy

**Measured Hardware & Runtime Config**: `1 × NVIDIA A100-PCIE-80GB` (NVML hardware energy), dual-socket Xeon 8358P with local NUMA RAM binding (`95.37 GiB` BF16 N-gram table in pinned host RAM + `128 GiB` host KV cache), stock `vLLM v0.35.0`, `128K` multimodal enabled, `--mamba-ssm-cache-dtype float32`, `0 GiB` expert offload, `reasoning_effort="xhigh"`. Every row uses **identical client concurrency (`bs`) and identical prompts** on both models (full JSON in [`results/ngram_ple_and_runtime/matched_concurrency_ab_summary.json`](results/ngram_ple_and_runtime/matched_concurrency_ab_summary.json)):

| Workload & Matched Concurrency (`xhigh`) | `Intel` W4A16 (No MTP: `tok/s` · `TPOT` · `J/tok`) | **`GDN8Calib-FP32-MTPW4` (4-bit MTP-3: `tok/s` · `TPOT` · `J/tok`)** | Relative Delta (`Δ tok/s` / `Δ TPOT` / `Δ J/tok`) |
|---|---|---|---|
| `RULER` (`32K / 64K / 112K`, `bs=1`, `36` items)¶ | `71.7 tok/s` · `—` · `—` (`73.8 min`) | **`140.2 tok/s` · `—` · `2.03 J/tok`** (`33.5 min`) | **`+95.5%` / `—` / `—`** |
| `IFBench` real prompts (`bs=1`, `1024`-tok cap) | `78.7` · `12.55 ms` · `3.32 J/tok` | **`138.7` · `7.07 ms` · `2.06 J/tok`** | **`+76.2%` / `-43.7%` / `-38.0%`** |
| `STEM` reasoning (`bs=1`, `768`-tok cap) | `78.3` · `12.54 ms` · `2.93 J/tok` | **`124.5` · `7.99 ms` · `1.91 J/tok`** | **`+59.1%` / `-36.3%` / `-34.7%`** |
| `STEM` reasoning (`bs=2`, `768`-tok cap) | `132.9` · `13.87 ms` · `1.78 J/tok` | **`207.7` · `8.56 ms` · `1.25 J/tok`** | **`+56.3%` / `-38.3%` / `-29.4%`** |
| `STEM` reasoning (`bs=4`, `768`-tok cap) | `233.8` · `15.90 ms` · `1.14 J/tok` | **`333.4` · `11.36 ms` · `0.876 J/tok`** | **`+42.6%` / `-28.6%` / `-22.9%`** |
| `IFBench` real prompts (`bs=4`, `1024`-tok cap) | `247.1` · `15.89 ms` · `1.16 J/tok` | **`335.8` · `10.55 ms` · `0.883 J/tok`** | **`+35.9%` / `-33.6%` / `-24.1%`** |
| `STEM` reasoning (`bs=6`, `768`-tok cap) | `332.1` · `17.65 ms` · `0.894 J/tok` | **`423.1` · `13.32 ms` · `0.690 J/tok`** | **`+27.4%` / `-24.5%` / `-22.8%`** |
| `IFBench` real prompts (`bs=8`, `1024`-tok cap) | `372.4` · `19.67 ms` · `0.770 J/tok` | **`404.0` · `12.48 ms` · `0.729 J/tok`** | **`+8.5%` / `-36.6%` / `-5.3%`** |
| `RealWorldQA` multimodal (`bs=8`, `765` items) | `380.1` · `17.5 ms` · `0.778 J/tok` | `373.3` · **`10.7 ms`** · `0.795 J/tok` | `-1.8%` / **`-38.8%`** / `+2.2%` |
| `STEM` reasoning (`bs=8`, `768`-tok cap) | `410.2` · `19.08 ms` · `0.726 J/tok` | `394.7` · **`13.66 ms`** · `0.737 J/tok` | `-3.8%` / **`-28.4%`** / `+1.4%` |
| `IFBench` real prompts (`bs=10`, `1024`-tok cap)‖ | `444.1` · `20.25 ms` · `0.670 J/tok` | `424.5` · **`12.48 ms`** · `0.696 J/tok` | `-4.4%` / **`-38.4%`** / `+3.8%` |
| `STEM` reasoning (`bs=10`, `768`-tok cap)‖ | `481.5` · `20.34 ms` · `0.623 J/tok` | `384.0` · **`12.90 ms`** · `0.771 J/tok` | `-20.2%` / **`-36.6%`** / `+23.8%` |

*¶The standalone `RULER` client does not emit per-token `TPOT`, and its baseline run predated 1 Hz NVML attach. ‖At `bs=10`, no-MTP `Intel` runs `--max-num-seqs 16` (`10` active requests) while 4-bit `MTP-3` caps active slots at `--max-num-seqs 8` on 80 GB VRAM (`2` queued). Full 2,725-evaluation campaign energy (`17.02` active hours, `17,458,319` tokens): mean `285.0 tok/s`, `4.997 kWh` GPU (`1.030 J/tok`), `4.050 kWh` dual-socket Xeon CPU, `1.079 kWh` DRAM. Disable `--speculative-config` for `>= 10` offline throughput batches; dynamic `num_speculative_tokens_per_batch_size` regressed throughput by `45.9%–56.1%`, so static `MTP-3` stays default.*

## Quick Start

```bash
uv sync --locked && uv run --locked pytest -q

# 1. Selective download (-78.4 GiB saved) + Docker-safe hardlink overlay assembly
uv run --locked python src/qwen38_quant/assemble_overlay.py --download --preset gdn8calib-mtpw4 \
  --base-dir /models/qwen38-base --delta-dir /models/qwen38-delta \
  --output-dir /models/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4

# 2. Optional: convert N-gram table (model-00016-of-00017.safetensors) to FP8 (47.68 GiB, ~2 min) or NVFP4 (26.82 GiB, ~4 min)
uv run --locked --extra quant python src/qwen38_quant/quantize_ngram_ple.py \
  --source-dir /models/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4 --output-dir /models/ple-fp8 --format fp8 --patch-overlay-dir /models/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4

# 3. Serve 80GB 128K multimodal container (see compose header for 41 GiB NVMe disk_offload / 94 GiB NVFP4 env presets)
export QWEN38_MODEL_DIR=/models/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4 QWEN38_NUMA_MEM_NODE=1
docker compose -f deploy/compose.a100_80gb_128k_mm_gdn8calib_mtpw4.yaml up --no-start
docker update --cpuset-mems "$QWEN38_NUMA_MEM_NODE" qwen38-vllm && docker start qwen38-vllm
```

- **Layout & License**: `src/qwen38_quant/` · `deploy/` · `eval/` · `releases/` · `results/`. Code: [Apache-2.0](LICENSE); weight derivatives: [Qwen Community License 1.0](releases/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4/LICENSE). Contact: [hel978961@gmail.com](mailto:hel978961@gmail.com).
