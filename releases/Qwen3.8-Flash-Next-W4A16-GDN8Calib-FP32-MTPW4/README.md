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

> **Delta overlay for 80 GB GPU `128K` multimodal serving**: Default assembly pairs this delta with the upstream BF16 `model-00016-of-00017.safetensors` / `model-00017-of-00017.safetensors` from [`Intel/Qwen3.8-Flash-Next-W4A16-AutoRound`](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound) (`revision 4c67bf686b7f7fd386bae6b07ab59e8ff1d5b897`, `162.9 GiB` total, saving `72.2 GiB` vs full upstream download) and matches the `2,725`-evaluation accuracy table (`>= 262 GiB` host RAM or `64–96 GiB` NVMe `disk_offload`). For `192–256 GiB` hosts or a smaller `115.2 GiB` download, the repo also bundles an optional script-converted `FP8` N-gram table (`optional_ple_fp8/`, `47.68 GiB`, needing only `1.24 GiB` from Intel; verified on `191,902`-token 80K PPL and `306`-item subset).
> - **VRAM**: `67.80 GiB` loaded (`7.10–7.33 GiB` = `135,971–143,321` GPU KV tokens, `0 GiB` PCIe expert offload; fits inside A100 80GB `79.25 GiB` usable VRAM with `0` overflow).
> - **Host RAM**: Supports **`40.9 GiB`** (NVMe `disk_offload`), **`93.5 GiB`** (`NVFP4` N-gram table), **`170.2 GiB`** (`FP8` N-gram table), or `266.6 GiB` (default BF16 N-gram table + `128 GiB` host KV).

## Quantization Summary & Host RAM Configurations

- **4-bit `MTP-3` Draft Experts (`-3.47 GiB`, `4.86 → 1.39 GiB`)**: 25-point `[-8, +7]` MSE symmetric `W4A16` (`group_size=128`) across `512` routed MTP experts (`19.23 dB` weight SNR, `54.0%` coding acceptance).
- **Calibrated 8-bit Hybrid Attention (`-2.43 GiB`, `4.98 → 2.55 GiB`)**: Cholesky GPTQ symmetric `W8A16` (`group_size=128`, `bfloat16`-snapped scales, `50.42 dB` mean held-out layer SNR) across `108` `GatedDeltaNet` and `48` `QSA` projections, calibrated on `256` deduplicated public `train`-split multimodal samples; `GatedDeltaNet` decay gates, QSA `indexer`, `visual.*`, `shared_expert`, `hyper_connection*`, `embed_tokens`, and `lm_head` stay in 16/32-bit with `--mamba-ssm-cache-dtype float32`.

Measured under identical serving conditions (`1 × NVIDIA A100 80GB PCIe`, stock `vLLM v0.35.0`, `GDN8Calib-FP32-MTPW4`, `128K` multimodal + 4-bit `MTP-3`, `0 GiB` expert offload):

| Host RAM Tier | 51.2B N-gram Table Mode | Table + Host KV | Container RAM | GPU KV Tokens | `bs=1` (`tok/s`) | `bs=8` (`tok/s`) | `80K` PPL (`Δ`) | `306`-Item Acc§ | McNemar `p` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **≥ 262 GiB** (320–384 rec., 2,725-eval base) | Default BF16 (`cpu_offload`) | `95.4 + 128 GiB` | `266.6 GiB` | `135,971` | `136.5` | `349.5` | `3.5101` (base) | `84.31%` | baseline |
| **≥ 192 GiB** (half table RAM / larger KV) | Optional `optional_ple_fp8/` or local `FP8` | `47.7 + 64 GiB` | **`170.2 GiB`** | `139,646` | `150.0` | `367.4` | `3.5117` (`+0.04%`) | `82.03%` | `0.3105` |
| **128 GiB** (no fast NVMe) | Local `NVFP4` (`tools/quantize_ngram_ple.py`) | `26.8 + 32 GiB` | **`93.5 GiB`** | `140,871` | `145.1` | `365.8` | `3.5262` (`+0.46%`) | `83.66%` | `0.8450` |
| **64–96 GiB** + NVMe | BF16 on SSD (`disk_offload` + `lazy`) | `95.4 SSD + 32 GiB` | **`40.9 GiB`** | **`143,321`** | `131.7`¶ | `340.1`¶ | `3.5101` (`0.00%`) | `84.31%` | identical |

*§Throughput columns run the first `bs` prompts from `16` preset technical prompts (`BENCH_PROMPTS_16` in `eval/run_ple_and_runtime_matrix.py`, `max_tokens=768`, `xhigh`; `bs=1` is a single request). Mean per-step decode latency is unchanged between BF16 and `FP8` (`bs=1`: `16.48` vs `16.49 ms/step`; `bs=8`: `25.58` vs `25.98 ms/step`); higher raw `tok/s` on `FP8`/`NVFP4` reflects single-run `MTP-3` acceptance variance (`45.4% → 54.2%` at `bs=1`), and on the 20-prompt `medium` batch (`90%–91%` acceptance) `FP8` is slightly below BF16 (`619.9` vs `635.7 tok/s` at `bs=8`). ¶SSD `disk_offload` measured after `POSIX_FADV_DONTNEED` cache eviction. `80K` PPL covers `191,902` tokens (`96.18%` / `95.31%` top-1 agreement for `FP8` / `NVFP4`). `306`-item paired `pass@1` covers `BFCL v4 Live` (`76`), `IFBench` (`50`), `GPQA Diamond` (`40`), `LiveCodeBench v6` (`40`), and `AIME 2026` (`30`) at `medium`, plus `RULER 32K/64K/112K` (`36`), `LongBench-v2 short` (`30`), and `Video MP4 Temporal` (`4`) at `xhigh` (`258`, `251`, and `256` correct out of `306` for BF16, `FP8`, and `NVFP4`). The `2,725`-evaluation accuracy table below uses the default BF16 table; `optional_ple_fp8/` is converted from the upstream `Intel` BF16 shard with a 41-point MSE global scale in the native `vLLM` `F8_E4M3` layout also used by [`Qwen/Qwen3.8-Flash-Next-FP8`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next-FP8) (`amax/448`). Consistent with `llm-compressor#3469`, table compression lowers host RAM without speeding up decode steps.*

## Paired Accuracy Evaluation (`128K` Context Window, `0` Truncations)

All accuracy columns below are reported on a uniform **0–100% scale** (`pass@1` paired evaluation under identical `EvalScope` settings for both `W4A16` models; `N` = evaluated items):
- **8 Official Full-Set Benchmarks (`xhigh`, `N = 2,343`)**: **`86.94%`** vs untouched-attention `Intel` W4A16 **`86.90%`** (`+0.04 pp`, 95% CI `[-1.03, +1.12] pp`, McNemar `p = 1.0000`).
- **All Paired Evaluations (`N = 2,725`: `2,489` `xhigh` + `236` `medium`)**: **`86.35%`** vs **`86.20%`** (`+0.15 pp`, 95% CI `[-0.91, +1.20] pp`, McNemar `p = 0.8376`); `191,902`-token `80K` PPL `3.5150 → 3.5101` (`96.31%` top-1 agreement).

| Benchmark | Effort | `N` | `Qwen3.8` BF16* | `Intel` W4A16 | **`GDN8Calib-FP32-MTPW4`** | `Δ` (pp) | McNemar `p` |
|---|---|---:|---:|---:|---:|---:|---:|
| `IFBench` (strict) | `xhigh` | `300` | — | `74.33%` | **`74.00%`** | `-0.33` | `1.0000` |
| `IFBench` (loose) | `xhigh` | `300` | `81.3%` | `81.33%` | **`81.33%`** | `0.00` | — |
| `GPQA Diamond` | `xhigh` | `198` | `91.7%` | `91.41%` | **`91.92%`** | `+0.51` | `1.0000` |
| `LiveCodeBench v6` | `xhigh` | `175` | `91.9%` | `88.57%` | **`89.71%`** | `+1.14` | `0.7266` |
| `RealWorldQA` | `xhigh` | `765` | `88.5%` | `86.41%` | **`86.67%`** | `+0.26` | `0.8877` |
| `MathVision testmini` (no CI) | `xhigh` | `304` | `90.6%`† | `86.84%` | **`85.86%`** | `-0.99` | `0.7011` |
| `AIME 2025` | `xhigh` | `30` | — | `100.00%` | **`100.00%`** | `0.00` | `1.0000` |
| `AIME 2026` | `xhigh` | `30` | — | `100.00%` | **`96.67%`** | `-3.33` | `1.0000` |
| `IFEval` (strict) | `xhigh` | `541` | — | `90.94%` | **`91.13%`** | `+0.18` | `1.0000` |
| `IFEval` (loose) | `xhigh` | `541` | — | `94.09%` | **`93.35%`** | `-0.74` | — |
| `BFCL v4 Live` | `xhigh` | `76` | — | `76.32%` | **`72.37%`** | `-3.95` | `0.6291` |
| `LongBench-v2` (`short`) | `xhigh` | `30` | — | `53.33%` | **`66.67%`** | `+13.33` | `0.2188` |
| `RULER` (`32K / 64K / 112K`) | `xhigh` | `36` | — | `88.89%` | **`91.67%`** | `+2.78` | `1.0000` |
| `Video MP4 Temporal` | `xhigh` | `4` | — | `75.00%` | **`75.00%`** | `0.00` | `1.0000` |
| 5-Suite `medium` Subset‡ | `medium` | `236` | — | `86.44%` | **`86.86%`** | `+0.42` | `1.0000` |
| **8 Official Full Sets (`xhigh`)** | **`xhigh`** | **`2,343`** | — | **`86.90%`** | **`86.94%`** | **`+0.04`** | **`1.0000`** |
| **All Paired Evaluations** | **pooled** | **`2,725`** | — | **`86.20%`** | **`86.35%`** | **`+0.15`** | **`0.8376`** |

*\*Official BF16 figures are from [`Qwen/Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) (multi-trial `avg@K`, reported to 1 decimal place; `—` = unpublished). Primary paired McNemar tests for `IFBench` and `IFEval` use the `strict` metric. †Official `90.6%` is on full `MathVision` without Code Interpreter. ‡`Intel → GDN8Calib`: `BFCL v4 Live` `81.58% → 81.58%` (`N=76`), `IFBench` strict `82.00% → 84.00%` (`N=50`), `GPQA Diamond` `92.50% → 87.50%` (`N=40`), `LiveCodeBench v6` `97.50% → 97.50%` (`N=40`), `AIME 2026` `83.33% → 90.00%` (`N=30`).*

<details>
<summary>Exact paired item counts (correct / N) and 95% confidence intervals</summary>

- **8 Official Full Sets (`N = 2,343`)**: `Intel` `2,036` vs `GDN8Calib` `2,037` (`95% CI [-1.03, +1.12] pp`).
- **All Paired Evaluations (`N = 2,725`)**: `Intel` `2,349` vs `GDN8Calib` `2,353` (`95% CI [-0.91, +1.20] pp`).
- **Per-suite `Intel` vs `GDN8Calib` hits**: `IFBench` strict `223` vs `222` (`300`), loose `244` vs `244` (`300`); `GPQA Diamond` `181` vs `182` (`198`); `LiveCodeBench v6` `155` vs `157` (`175`); `RealWorldQA` `661` vs `663` (`765`); `MathVision testmini` `264` vs `261` (`304`); `AIME 2025` `30` vs `30` (`30`); `AIME 2026` `30` vs `29` (`30`); `IFEval` strict `492` vs `493` (`541`), loose `509` vs `505` (`541`); `BFCL v4 Live` `58` vs `55` (`76`); `LongBench-v2 short` `16` vs `20` (`30`); `RULER` `32` vs `33` (`36`); `Video MP4` `3` vs `3` (`4`); 5-suite `medium` `204` vs `205` (`236`). Full JSON: [`walle2077/qwen38-flash-quant`](https://github.com/walle2077/qwen38-flash-quant/blob/main/results/paired_2725_eval/full_paired_eval_and_telemetry.json).

</details>

## Matched-Concurrency Throughput, TPOT & GPU Energy

**Measured Hardware & Runtime Config**: `1 × NVIDIA A100-PCIE-80GB` (NVML hardware energy), dual-socket Xeon 8358P with local NUMA RAM binding (`95.37 GiB` BF16 N-gram table in pinned host RAM + `128 GiB` host KV cache), stock `vLLM v0.35.0`, `128K` multimodal enabled, `--mamba-ssm-cache-dtype float32`, `0 GiB` expert offload, `reasoning_effort="xhigh"`. Every row uses identical client concurrency (`bs`) and identical prompts on both models:

| Workload (`xhigh`) | `bs` | `Intel` (`tok/s`) | `GDN8+MTPW4` (`tok/s`) | `Δ` Speed | `Intel` TPOT (`ms`) | `GDN8+MTPW4` TPOT (`ms`) | `Intel` (`J/tok`) | `GDN8+MTPW4` (`J/tok`) | `Δ` Energy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `RULER` (`32K–112K`, `N=36`)¶ | `1` | `71.7` | **`140.2`** | **`+95.5%`** | — | — | — | **`2.03`** | — |
| `IFBench` real prompts | `1` | `78.7` | **`138.7`** | **`+76.2%`** | `12.55` | **`7.07`** | `3.32` | **`2.06`** | **`-38.0%`** |
| Synthetic Decode (`768 tok`) | `1` | `78.3` | **`124.5`** | **`+59.1%`** | `12.54` | **`7.99`** | `2.93` | **`1.91`** | **`-34.7%`** |
| Synthetic Decode (`768 tok`) | `4` | `233.8` | **`333.4`** | **`+42.6%`** | `15.90` | **`11.36`** | `1.14` | **`0.88`** | **`-22.9%`** |
| `IFBench` real prompts | `4` | `247.1` | **`335.8`** | **`+35.9%`** | `15.89` | **`10.55`** | `1.16` | **`0.88`** | **`-24.1%`** |
| Synthetic Decode (`768 tok`) | `6` | `332.1` | **`423.1`** | **`+27.4%`** | `17.65` | **`13.32`** | `0.89` | **`0.69`** | **`-22.8%`** |
| `IFBench` real prompts | `8` | `372.4` | **`404.0`** | **`+8.5%`** | `19.67` | **`12.48`** | `0.77` | **`0.73`** | **`-5.3%`** |
| `RealWorldQA` (`N=765`) | `8` | `380.1` | `373.3` | `-1.8%` | `17.50` | **`10.70`** | `0.78` | `0.80` | `+2.2%` |
| Synthetic Decode (`768 tok`) | `8` | `410.2` | `394.7` | `-3.8%` | `19.08` | **`13.66`** | `0.73` | `0.74` | `+1.4%` |
| `IFBench` real prompts‖ | `10` | `444.1` | `424.5` | `-4.4%` | `20.25` | **`12.48`** | `0.67` | `0.70` | `+3.8%` |
| Synthetic Decode (`768 tok`)‖ | `10` | `481.5` | `384.0` | `-20.2%` | `20.34` | **`12.90`** | `0.62` | `0.77` | `+23.8%` |

## Quick Start

```bash
set -euo pipefail
BASE=/models/qwen38-base DELTA=/models/qwen38-gdn8calib-delta MODEL=/models/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4

# 1. Default BF16 N-gram table (>= 262 GiB RAM, matches the 2,725-eval table; also supports 64-96 GiB NVMe disk_offload; 162.9 GiB total, -72.2 GiB vs full download)
hf download "${QWEN38_GDN8_DELTA_REPO:-nh567/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4}" --exclude 'optional_ple_fp8/*' --local-dir "$DELTA"
(cd "$DELTA" && sha256sum -c SHA256SUMS)
hf download Intel/Qwen3.8-Flash-Next-W4A16-AutoRound --revision 4c67bf686b7f7fd386bae6b07ab59e8ff1d5b897 \
  --include 'model-00016*' 'model-00017*' '*.json' '*.jinja' '*.txt' 'merges*' 'vocab*' 'LICENSE*' --local-dir "$BASE"
python3 "$DELTA/tools/assemble_overlay.py" --preset gdn8calib-mtpw4 --base-dir "$BASE" --delta-dir "$DELTA" --output-dir "$MODEL"

# 2. Optional low-RAM FP8 (192-256 GiB RAM, 115.2 GiB total, verified on 80K PPL + 306-item subset):
# Omit `--exclude 'optional_ple_fp8/*'` and `'model-00016*'` above, verify `(cd "$DELTA/optional_ple_fp8" && sha256sum -c SHA256SUMS)`, and pass `--fp8-ple` to `assemble_overlay.py`;
# for 128 GiB hosts without fast NVMe, convert locally to NVFP4 (26.82 GiB, requires torch + safetensors):
# python3 "$DELTA/tools/quantize_ngram_ple.py" --source-dir "$MODEL" --output-dir /models/ple-nvfp4 --format nvfp4 --patch-overlay-dir "$MODEL"

# 3. Serve via Docker Compose (for 41 GiB NVMe disk_offload, export QWEN38_ENGRAM_CONFIG='{"disk_offload":true}' QWEN38_LOAD_STRATEGY=lazy QWEN38_KV_OFFLOAD_GB=32 QWEN38_SHM_SIZE=48g QWEN38_MEM_LIMIT=96g)
export QWEN38_MODEL_DIR="$MODEL" QWEN38_NUMA_MEM_NODE=1
docker compose -f "$DELTA/deploy/compose.a100_80gb_128k_mm_gdn8calib_mtpw4.yaml" up --no-start
docker update --cpuset-mems "$QWEN38_NUMA_MEM_NODE" qwen38-vllm && docker start qwen38-vllm
```

- **Notes & License**: `Synthetic Decode (768 tok)` runs the first `bs` prompts from `BENCH_PROMPTS_16` (`eval/run_ple_and_runtime_matrix.py`, `max_tokens=768`, `xhigh`); `RULER`, `IFBench`, and `RealWorldQA` use public benchmark prompts. ¶`RULER` baseline ran before 1 Hz NVML attach (`73.8 → 33.5 min`). ‖At `bs=10`, no-MTP `Intel` runs `--max-num-seqs 16` vs `--max-num-seqs 8` for `MTP-3`. Keep static `MTP-3` for `1–8` streams (dynamic `num_speculative_tokens_per_batch_size` regressed throughput `45.9%–56.1%` on 80 GB VRAM); omit `tools` or pass `tool_choice="none"` on doc-only turns (`vLLM` [#57541](https://github.com/vllm-project/vllm/issues/57541)). Checksums: [`SHA256SUMS`](SHA256SUMS) · Lineage: [`DERIVATION.txt`](DERIVATION.txt). Weights: **[Qwen Community License 1.0](LICENSE)** · Tooling (`tools/`, [`walle2077/qwen38-flash-quant`](https://github.com/walle2077/qwen38-flash-quant)): **[Apache-2.0](tools/LICENSE-Apache-2.0)** · Contact: [hel978961@gmail.com](mailto:hel978961@gmail.com).
