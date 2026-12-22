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

# Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4 (Single 80 GB GPU 128K Multimodal Delta Release)

> **Delta overlay requiring `Intel/Qwen3.8-Flash-Next-W4A16-AutoRound` (`revision 4c67bf686b7f7fd386bae6b07ab59e8ff1d5b897`)**: This repository is **not** a standalone checkpoint. It provides the **14 modified `W8A16` hybrid-attention shards** (`model-00001` and `model-00003`–`00015` of `00017`), **`model_extra_tensors.safetensors`** (MSE INT4 MTP-3), 3 updated JSON metadata files (`config.json`, `quantization_config.json`, `model.safetensors.index.json`), and `deploy/compose.a100_80gb_128k_mm_gdn8calib_mtpw4.yaml`. At runtime it reuses the two unchanged upstream shards `model-00016-of-00017.safetensors` (`95.37 GiB` N-gram `per_layer_embeddings`) and `model-00017-of-00017.safetensors` (`embed_tokens`, `lm_head`, `visual.*`) plus upstream tokenizer/processor files (`shard 00002` does not exist upstream).
>
> **Hardware & Host RAM Prerequisites**:
> - **GPU**: `1 × 80 GB` GPU (`NVIDIA A100 80GB` / `H800 80GB`), `67.80 GiB` loaded weights + `7.10 GiB` GPU KV (`135,971` tokens) at `0` PCIe expert offload.
> - **Host System RAM**: **`>= 262 GiB` active host memory** (`95.37 GiB` CPU-offloaded N-gram embeddings + `128 GiB` native host CPU KV buffer; `261.75 GiB` measured container RSS). Provision **`320–384 GiB` host RAM** (with local NUMA node capacity on dual-socket servers), or lower `--kv-offloading-size` proportionally on hosts with smaller RAM.

---

## Highlights

- **Single 80 GB GPU 128K Full Multimodal + 32-bit Recurrent State + 0 Expert Offload**: Reduces GPU weight footprint from `~74.5 GiB` (OOM before KV cache at 128K) to **`67.80 GiB`**, fitting `135,971` GPU KV tokens + `128 GiB` host CPU KV cache (`99.83%`–`100.0%` local NUMA RAM residency) without PCIe expert offloading.
- **512 MTP-3 Draft Experts (`4.69 → 1.22 GiB` payload; sidecar `4.86 → 1.39 GiB`, `-3.47 GiB`)**: Symmetric `W4A16 g128` via per-group 25-point full-range `[-8, +7]` MSE clipping (`19.23 dB` weight SNR across `2.52B` parameters; `54.0%` coding MTP-3 acceptance vs `47.2%` local `absmax/7` RTN).
- **48-Layer Hybrid Attention Projections (`4.98 → 2.55 GiB`, `-2.43 GiB`)**: `108` `GatedDeltaNet` (`in_proj_qkv`, `in_proj_z`, `out_proj`) and `48` `Qwen Sparse Attention` (`q/k/v/o_proj`) matrices quantized to symmetric `W8A16 g128` via **activation-calibrated Cholesky GPTQ** (`desc_act=False`, within-group static activation ordering) with **native `bfloat16`-snapped scales** (mean held-out dev output SNR **`50.423 dB`**, min `42.549 dB`).
  - Calibration corpus: `256` public `train`-split text, code, tool-calling, natural photo, chart, and science diagram samples (`13`-gram + SHA-256 + perceptual image hash checked against all evaluation suites; `13` candidate overlaps dropped).
- **Sensitive Modules Protected in 16-bit / 32-bit**: `GatedDeltaNet` decay/write gates (`in_proj_a`, `in_proj_b`, `A_log`, `dt_bias`, `conv1d`), QSA sparse `indexer`, `embed_tokens`, `lm_head`, `visual.*`, `shared_expert`, `hyper_connection*`, MoE routers, and non-expert MTP layers stay in 16-bit/FP32, while runtime recurrent SSM cache uses **`--mamba-ssm-cache-dtype float32`**. Together with calibrated `BF16`-scale GPTQ, `48K–80K+` long-context PPL drift drops `6.56×` (`+0.00715 → +0.00109`) compared with an early uncalibrated `FP16`-scale + `16-bit`-SSM-state prototype.
- **Statistical Parity Across 2,725 Paired Evaluations**: **`2,037 / 2,343 (86.94%)`** vs untouched-attention `Intel/Qwen3.8-Flash-Next-W4A16-AutoRound` **`2,036 / 2,343 (86.90%)`** across all 8 official full-set `xhigh` benchmarks (`+0.04 pp`, 95% paired Wald CI `[-1.03, +1.12] pp`, exact McNemar **`p = 1.0000`**, `0` truncations); **`2,353 / 2,725 (86.35%)`** vs **`2,349 / 2,725 (86.20%)`** across all `2,725` paired evaluations (`2,489` distinct questions + `236` `medium`-effort paired re-evaluations; `+0.15 pp`, 95% paired Wald CI **`[-0.91, +1.20] pp`**, exact McNemar **`p = 0.8376`**).

---

## Comparable Token Throughput & GPU Energy (Single NVIDIA A100 80GB PCIe, `vLLM v0.35.0`)

All measurements below ran on the **same single NVIDIA A100 80GB PCIe** (`vLLM v0.35.0`, `Engram use_thp=true`, `128 GiB` native host CPU KV cache). Because `Intel` W4A16 cannot fit `128K` multimodal + BF16 `MTP-3` at `0` offload on 80 GB VRAM, the tables separate workload conditions, concurrency (`bs`), `MTP-3`, and `NUMA` placement explicitly.

### 1. Fixed-Concurrency Serving Benchmarks (`0` Offload vs Minimum-Boot `5 GiB` UVA Offload)

| Configuration (Single A100 80GB PCIe) | Context & Modality | Offload | Workload | `c=1` Client tok/s (TPOT) | `c=4` Client tok/s (`per-stream`) | `c=8` Client tok/s (`per-stream`) | `sharegpt_c16` (TPOT p50) | Hardware-Window GPU `J/tok` (`c=1 / 4 / 8`) |
|---|---|---:|---|---:|---:|---:|---:|---:|
| `Intel` AutoRound (No MTP) | 128K Multimodal | 0 GiB | `vllm bench` (`len1k` / `len8k` / `sharegpt`) | `75.4 tok/s` (`12.6 ms`) | — | `150.8 tok/s`* (`len8k`) | `201.7 tok/s` (`52.1 ms`) | — |
| `Intel` AutoRound (BF16 MTP-3) | 128K Multimodal | 5 GiB UVA† | Coding (`c=1`) / `len8k` / `sharegpt` | `76.6 tok/s` (coding) | — | `55.7 tok/s`* (`len8k`) | `116.7 tok/s` | — |
| **MSE INT4 MTP-3 Delta** (Release 1) | 64K Pure Text | 0 GiB | Coding (`c=1`) / `sharegpt` | **`140.4 tok/s`** (Py) / `116.1` (`8.1 ms`) | — | `101.3 tok/s`* (`len8k`) | **`230.0 tok/s` (`10.9 ms`)** | — |
| **This Checkpoint (`GDN8Calib-FP32-MTPW4`)** | **128K Multimodal** | **0 GiB** | Fixed-768-tok `xhigh` trial‡ | **`147.01 tok/s` (`6.55 ms`)** | **`305.92 tok/s`** (`87.44`, `11.26 ms`) | **`355.58 tok/s`** (`68.87`, `11.67 ms`) | — | **`2.12 / 1.03 / 0.872 J/tok`** |

*\*On synthetic random-token `len8k_c8` prompts, draft-target agreement is low by construction; natural-language, coding, and reasoning tasks achieve `42.8%–75.5%` MTP-3 acceptance (`2.29–3.27 tok/step`).*
*†On an 80 GB A100, the `4.86 GiB` BF16 MTP sidecar requires at least `5 GiB` UVA expert offload to boot, cutting `len8k_c8` throughput by `63.1%` (`150.8 → 55.7 tok/s`) and `sharegpt_c16` by `42.1%` (`201.7 → 116.7 tok/s`).*
*‡Client `tok/s` and median client `TPOT` measure request start-to-finish over fixed 768-token continuations; `GPU J/tok` integrates the slightly wider 1 Hz NVML hardware monitoring window (`7.96 / 12.74 / 20.09 s`, yielding `96.4 / 241.1 / 305.9 tok/s` window-averaged rates including pre/post-request idle padding).*

### 2. End-to-End `xhigh` Evaluation Campaign Throughput, Latency & GPU Energy (Same A100 80GB PCIe)

Observed deployment comparison between untouched-attention `Intel/Qwen3.8-Flash-Next-W4A16-AutoRound` (`128K` multimodal, **No MTP**, `~33.7%–34.1%` remote NUMA pages; non-`MathVision`/`RULER` rows cover the initial non-cached delta pass before 128K truncation top-up) and **this checkpoint** (`128K` multimodal, **4-bit MTP-3**, `0.0%` remote NUMA pages, full `1 Hz` unwrapped hardware active windows). Speed gains reflect the combined deployment enabled by VRAM reduction (`4-bit MTP-3` + `0` offload + local NUMA binding):

| `xhigh` Evaluation Stage | `Intel` 128K No-MTP (`bs`, window reqs) | `Intel` Throughput / `TPOT p50` / GPU `J/tok` | **This Checkpoint** (`bs`, window reqs) | **This Checkpoint** Throughput / `TPOT p50` / GPU `J/tok` | MTP-3 Accept (`tau`) | Observed Deployment Delta |
|---|---:|---:|---:|---:|---:|---|
| **`RULER 32K/64K/112K`** (matched `c=1`) | `c=1` (`36/36`) | `71.73 tok/s` (`73.8 min` wall) | **`c=1` (`36/36`)** | **`140.2 tok/s` (`33.5 min` active)** / `2.028 J/tok` | — | **`+95.5%` tok/s** (`-54.6%` wall time) |
| **`MathVision testmini`** (full-stage both) | `bs=5` (`304/304`) | `285.51 tok/s` / `17.50 ms` / `1.016 J/tok` | **`bs=6` (`304/304`)** | **`418.5 tok/s` / `8.59 ms` / `0.710 J/tok`** | `52.11%` (`2.563`) | **`+46.6%` tok/s**, **`-50.9%` TPOT**, **`-30.1%` J/tok** |
| **`IFEval`** | `bs=6` (`491/541`) | `297.26 tok/s` / `17.50 ms` / `0.981 J/tok` | **`bs=8` (`541/541`)** | **`416.9 tok/s` / `16.20 ms` / `0.707 J/tok`** | `49.47%` (`2.484`) | **`+40.2%` tok/s**, **`-27.9%` J/tok** |
| **`AIME 2025 + 2026`** | `bs=6` (`30/60`) | `232.98 tok/s` / `17.50 ms` / `1.207 J/tok` | **`bs=3` (`60/60`)** | **`276.0 tok/s` / `5.77 ms` / `1.069 J/tok`** | `47.79%` (`2.434`) | **`+18.5%` tok/s at half `bs`**, **`-67.0%` TPOT** |
| **`GPQA + LiveCodeBench v6`** | `bs=4` (`175/373`) | `241.12 tok/s` / `17.50 ms` / `1.184 J/tok` | **`bs=3` (`373/373` active§)** | **`244.0 tok/s` / `10.38 ms`§ / `1.199 J/tok`** | `42.84%` (`2.285`) | **`-40.7%` TPOT** at lower `bs` |
| **`RealWorldQA`** (matched `bs=8`) | `bs=8` (`725/765`) | `380.13 tok/s` / `17.50 ms` / `0.778 J/tok` | **`bs=8` (`765/765`)** | **`373.3 tok/s` / `10.71 ms` / `0.795 J/tok`** | `49.19%` (`2.476`) | `-1.8%` aggregate tok/s, **`-38.8%` TPOT** |
| **`IFBench`** *(high-`bs` No-MTP vs `bs=5` MTP)* | `bs=10` (`250/300`) | **`445.74 tok/s`** / `17.75 ms` / **`0.664 J/tok`** | **`bs=5` (`300/300`)** | `364.0 tok/s` / `15.79 ms` / `0.814 J/tok` | `46.92%` (`2.408`) | High-concurrency short-prompt batch regime |
| **`LongBench-v2`** (`30`) | — | — | **`bs=2` (`30/30`)** | **`167.9 tok/s` / `7.50 ms` / `1.745 J/tok`** | `52.78%` (`2.583`) | `10.5 min` active window |
| **`medium` Tier Suites (`236` items)** | — | — | **`bs=6..8`** | **`350.8–498.4 tok/s` / `0.582–0.794 J/tok`** | `69.2%–75.5%` (`3.08–3.27`) | Highest MTP-3 acceptance on concise reasoning |

*§For `GPQA + LiveCodeBench v6`, `244.0 tok/s`, `42.84%` acceptance, and `1.199 J/tok` divide the `8,639,380` server-generated tokens (`8,421,174` final scored tokens + `218,206` tokens from 3 in-flight `LiveCodeBench` requests interrupted by an `08:36 UTC` client disconnect prior to resume) by the `590.2 min` active hardware window (excluding the `104.21 min` idle disconnect gap); `TPOT p50 = 10.38 ms` is from the `vLLM` histogram delta of the final `86`-item `LiveCodeBench v6` sub-window.*

> **High-Concurrency Batch Guidance**: Keep `MTP-3` enabled for `1–6` concurrent interactive/agent streams, long-context `RULER`/`LongBench` queries, and `medium`-effort workloads (`39%–67%` lower TPOT). For `>= 8–10` concurrent short-prompt `xhigh` (`temp=1.0`) offline batch jobs, removing `--speculative-config` frees the 13th MTP draft QSA KV layer (`56.1 → 38.4 KB/tok`) and reaches `~445.7 tok/s` at `--max-num-seqs 12..16`.

> **Stage 5 Total Chip-Level Hardware Energy (`1 Hz` NVML + Rollover-Unwrapped Xeon RAPL)**: Across `17.02` active hours (`5,054,636` input tokens, `17,458,319` server-generated output tokens): **average `285.0 tok/s`**, **GPU board energy `4.997 kWh` (`1.030 J/tok`)**, whole-host dual-socket CPU package `4.050 kWh`, DRAM `1.079 kWh` (excludes fans, storage, and PSU conversion losses).

---

## Distributional Fidelity & Paired Accuracy Evaluation

### 1. 80K Teacher-Forced Top-15 Logprob Fidelity (`191,902` Tokens) & 570K System Gate

| Slice | Untouched-Attention Intel Baseline PPL | This Checkpoint PPL (`Delta`) | Top-15 KL Estimate / Lower Bound (nats)* | Mean JS (nats) | Top-1 Token Agreement |
|---|---:|---:|---:|---:|---:|
| Overall (`191,902` tok) | `3.51496` | **`3.51009` (`-0.00487`, `-0.14%`)** | `0.03299` / `0.01000` | `0.00381` | **`96.31%`** (`184,826 / 191,902`) |
| `longctx_wt103` `0–8K` | `2.52317` | `2.51760` (`-0.00557`) | `0.02933` / `0.01228` | `0.00394` | `96.89%` |
| `longctx_wt103` `8K–24K` | `3.50728` | `3.50191` (`-0.00537`) | `0.02682` / `0.00777` | `0.00309` | `96.71%` |
| `longctx_wt103` `24K–48K` | `3.55024` | `3.54560` (`-0.00463`) | `0.02867` / `0.00691` | `0.00304` | `96.67%` |
| `longctx_wt103` `48K–80K+` | `4.16050` | **`4.16159` (`+0.00109`)** | `0.03013` / `0.00588` | `0.00293` | `96.52%` |

*\*PPL is computed from exact teacher-forced target-token logprobs; KL (`KL(P_base || P_cand)`) and JS are evaluated from `vLLM` top-15 token logprobs per position (reporting both the tail-redistributed estimate and the strict truncated-support lower bound).*

- **570K Multi-Session CPU KV Eviction & 16/16 Agent Gate**: `40,608`-token session evicted from GPU VRAM by `570,920` filler tokens; follow-up turn recalled `40,000` cached prefix tokens (`98.45%` of `40,630` follow-up prompt tokens, `0.73 s` end-to-end request time with `1,273.96 MB` reported H2D KV transfer, exact greedy continuation match under `max_tokens=512`, and `16/16` multi-turn agent & multimodal gates passed).

### 2. `xhigh` Full-Dataset & Long-Context Benchmarks (`128K` Full Window, `0` Truncations)

- **Pooled 8 Official Full-Set Benchmarks (`2,343` distinct items)**: **`2,037 / 2,343 (86.94%)`** vs untouched-attention `Intel` AutoRound **`2,036 / 2,343 (86.90%)`** (`+0.04 pp`, `both_ok=1,954`, `intel_only=82`, `ours_only=83`, exact McNemar **`p = 1.0000`**, 95% paired Wald CI `[-1.03, +1.12] pp`, `0 / 2,343` truncations).
- **Grand Total Across All Paired Evaluations (`2,725` paired evaluations = `2,489` distinct items + `236` `medium`-tier paired items)**: **`2,353 / 2,725 (86.35%)`** vs **`2,349 / 2,725 (86.20%)`** (`+0.15 pp`, exact McNemar **`p = 0.8376`**, 95% paired Wald CI `[-0.91, +1.20] pp`).

| Benchmark (`N`) | `Qwen3.8-Flash-Next` Official BF16 Card* | Untouched-Attention `Intel` W4A16 (`128K`) | **This Checkpoint (`128K` + `MTP-3`)** | McNemar `p` | Median Output Tokens (Ours vs Intel) |
|---|---:|---:|---:|---:|---:|
| `IFBench` (`300`, strict / loose) | **81.3%** | `223 / 300` (74.33%) / `244 / 300` (81.33%) | **`222 / 300` (74.00%) / `244 / 300` (81.33%)** | `1.0000` | `4,810` vs `5,113` (`0.971×` total) |
| `GPQA Diamond` (`198`) | **91.7%** | `181 / 198` (91.41%) | **`182 / 198` (91.92%)** | `1.0000` | `7,376` vs `6,483` (`1.125×` total) |
| `LiveCodeBench v6` (`175`) | **91.9%** | `155 / 175` (88.57%) | **`157 / 175` (89.71%)** | `0.7266` | `20,242` vs `20,454` (`0.984×` total) |
| `RealWorldQA` (`765`) | **88.5%** | `661 / 765` (86.41%) | **`663 / 765` (86.67%)** | `0.8877` | `770` vs `765` (`1.221×` total‡) |
| `MathVision testmini` (`304`, without Code Interpreter) | **90.6%**† (full set, without Code Interpreter) | `264 / 304` (86.84%) | **`261 / 304` (85.86%)** | `0.7011` | `2,739` vs `2,664` (`1.006×` total) |
| `AIME 2025` (`30`) | — | `30 / 30` (100.00%) | **`30 / 30` (100.00%)** | `1.0000` | `10,087` vs `15,436` (`0.993×` total) |
| `AIME 2026` (`30`) | — | `30 / 30` (100.00%) | **`29 / 30` (96.67%)** | `1.0000` | `17,182` vs `18,289` (`1.141×` total) |
| `IFEval` (`541`, strict / loose) | — | `492 / 541` (90.94%) / `509 / 541` (94.09%) | **`493 / 541` (91.13%) / `505 / 541` (93.35%)** | `1.0000` | `842` vs `807` (`0.962×` total) |
| `BFCL v4 Live` (`76`, `xhigh`) | — | `58 / 76` (76.32%) | **`55 / 76` (72.37%)** | `0.6291` | — |
| `LongBench-v2` (`30`, `short`) | — | `16 / 30` (53.33%) | **`20 / 30` (66.67%)** | `0.2188` | `1,578` vs `2,445` (`0.723×` total) |
| `RULER 32K/64K/112K` (`36`, strict) | — | `32 / 36` (88.89%) | **`33 / 36` (91.67%)** (`32K 12/12`, `64K 12/12`, `112K 9/12`) | `1.0000` | `7,835` vs `8,826` (mean) |
| `Video MP4 Temporal` (`4`) | — | `3 / 4` (75.00%) | **`3 / 4` (75.00%)** | `1.0000` | `612` vs `303` (mean) |

*\*Official BF16 figures are taken verbatim from [`Qwen/Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) README tables (`—` = not published on that card; `IFBench` is reported as `81.3` without specifying strict vs loose). Official BF16 evaluations use Qwen's internal multi-trial harness, whereas both `Intel` W4A16 and this checkpoint are evaluated single-pass under identical stock `EvalScope` settings (`max_pixels=4194304`).*
*†Official `Qwen/Qwen3.8-Flash-Next` reports `90.6%` without Code Interpreter (`95.7%` with Code Interpreter) on the full `MathVision` set after manual ground-truth corrections; our paired run evaluates the standard `304`-item `MathVision testmini` split without Code Interpreter.*
*‡On `RealWorldQA`, median output lengths are close (`770` vs `765` tokens); `92.6%` (`+342,273 / +369,648` tokens) of the total output difference comes from the top-20 longest tail responses out of 765, with `0` truncations.*

### 3. `medium` Reasoning Tier Paired Evaluation (`236` Items Complete)

- **Pooled `medium` (`236` items)**: **`205 / 236 (86.86%)`** vs untouched-attention `Intel` AutoRound **`204 / 236 (86.44%)`** (`+0.42 pp`, 95% paired Wald CI `[-3.73, +4.58] pp`, exact McNemar `p = 1.0000`, `0` truncations):
  - `BFCL v4 Live` (`76`): `62/76 (81.58%)` vs `62/76 (81.58%)`
  - `AIME 2026` (`30`): `27/30 (90.00%)` vs `25/30 (83.33%)` (`avg <think>`: `9,303` vs `10,704` tok)
  - `LiveCodeBench v6` (`40`): `39/40 (97.50%)` vs `39/40 (97.50%)` (`avg <think>`: `865` vs `882` tok)
  - `GPQA Diamond` (`40`): `35/40 (87.50%)` vs `37/40 (92.50%)` (`avg <think>`: `2,357` vs `2,821` tok)
  - `IFBench` (`50`, strict): `42/50 (84.00%)` vs `41/50 (82.00%)`

---

## Quick Start

### Step 1: Download Pinned Base Checkpoint & Verify This Delta

**From HuggingFace (`huggingface-hub >= 0.34.0`):**
```bash
BASE=/models/qwen38-base
DELTA=/models/qwen38-gdn8calib-delta

hf download Intel/Qwen3.8-Flash-Next-W4A16-AutoRound \
  --revision 4c67bf686b7f7fd386bae6b07ab59e8ff1d5b897 \
  --local-dir "$BASE"

hf download "${QWEN38_GDN8_DELTA_REPO:-nh567/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4}" \
  --local-dir "$DELTA"

(cd "$DELTA" && sha256sum -c SHA256SUMS)
```

**From ModelScope:**
```bash
modelscope download --model Intel/Qwen3.8-Flash-Next-W4A16-AutoRound --local_dir /models/qwen38-base
modelscope download --model "${QWEN38_GDN8_DELTA_MS_REPO:-QoHpKY/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4}" --local_dir /models/qwen38-gdn8calib-delta
(cd /models/qwen38-gdn8calib-delta && sha256sum -c SHA256SUMS)
```

### Step 2: Assemble Self-Contained Checkpoint Directory (Hardlink / Copy, Docker-Safe)

Assembling with hardlinks on the same filesystem uses **zero extra disk space** while avoiding external symlinks that fail inside Docker container bind mounts, and explicitly verifies all 14 replacement shards (`00001` and `00003`–`00015`):

```bash
set -euo pipefail
BASE=/models/qwen38-base
DELTA=/models/qwen38-gdn8calib-delta
MODEL=/models/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4

rm -rf "$MODEL" && mkdir -p "$MODEL"
for f in "$BASE"/*; do
  [ -f "$f" ] || continue
  ln -f "$f" "$MODEL/$(basename "$f")" 2>/dev/null || cp -p "$f" "$MODEL/$(basename "$f")"
done

for id in 00001 {00003..00015}; do
  name="model-${id}-of-00017.safetensors"
  test -s "$DELTA/$name"
  rm -f "$MODEL/$name"
  ln -f "$DELTA/$name" "$MODEL/$name" 2>/dev/null || cp -p "$DELTA/$name" "$MODEL/$name"
done

for name in config.json quantization_config.json model.safetensors.index.json model_extra_tensors.safetensors; do
  test -s "$DELTA/$name"
  rm -f "$MODEL/$name"
  ln -f "$DELTA/$name" "$MODEL/$name" 2>/dev/null || cp -p "$DELTA/$name" "$MODEL/$name"
done
```

### Step 3: Serve with Stock `vLLM v0.35.0` (Single 80 GB A100 / H800, 128K Multimodal)

On dual-socket servers, **bind NUMA memory to the GPU's local node before `vLLM` starts** (the `95.37 GiB` N-gram table and `128 GiB` host CPU KV pool fault pages during engine initialization; changing `cpuset.mems` mid-run triggers costly and potentially incomplete page migration):

```bash
# Option A: Docker Compose (bundled in $DELTA/deploy/, binds 127.0.0.1:6004 by default)
export QWEN38_MODEL_DIR=/models/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4
export QWEN38_NUMA_MEM_NODE=1   # set to your GPU's local NUMA node

docker compose -f "$DELTA/deploy/compose.a100_80gb_128k_mm_gdn8calib_mtpw4.yaml" up --no-start
docker update --cpuset-mems "$QWEN38_NUMA_MEM_NODE" qwen38-vllm
docker start qwen38-vllm

# Option B: Direct CLI (with numactl pinning to GPU's local NUMA node)
numactl --cpunodebind=1 --membind=1 \
vllm serve /models/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4 \
  --served-model-name Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4 \
  --dtype bfloat16 \
  --limit-mm-per-prompt '{"image":4,"video":1}' \
  --mm-processor-kwargs '{"images_kwargs":{"max_pixels":4194304}}' \
  --mamba-ssm-cache-dtype float32 \
  --compilation-config '{"max_prefill_cudagraph_capture_tokens":64,"max_decode_cudagraph_capture_requests":8}' \
  --engram-config '{"cpu_offload":true,"dp_shared_memory":false,"use_thp":true}' \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}' \
  --max-model-len 131072 \
  --max-num-seqs 8 \
  --max-num-batched-tokens 4096 \
  --enable-prefix-caching \
  --kv-offloading-backend native \
  --kv-offloading-size 128 \
  --reasoning-parser qwen3 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder
```

Quick smoke request against the local endpoint:
```bash
curl -sS http://127.0.0.1:6004/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4","messages":[{"role":"user","content":"Reply with OK."}],"max_tokens":32}'
```

---

## Known Upstream `vLLM v0.35.0` Tool-Parser Caveat

When `tools` are passed with `tool_choice="auto"`, `vLLM v0.35.0`'s `--tool-call-parser qwen3_coder` extracts verbatim closed `<tool_call><function=...></function></tool_call>` blocks even inside Markdown code fences (upstream `vLLM` Issues [#57541](https://github.com/vllm-project/vllm/issues/57541) and [#58147](https://github.com/vllm-project/vllm/issues/58147)). Omit `tools` or pass `tool_choice="none"` on documentation-only turns.

## Provenance, Integrity & License

- Integrity checksums for all 22 release files: [`SHA256SUMS`](SHA256SUMS) | Provenance, base shard hashes & calibration SHA-256: [`DERIVATION.txt`](DERIVATION.txt).
- **Upstream Models**: [`Qwen/Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) (Qwen Community License 1.0) and [`Intel/Qwen3.8-Flash-Next-W4A16-AutoRound`](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound) (`revision 4c67bf686b7f7fd386bae6b07ab59e8ff1d5b897`).
- **License**: Model weights and configuration derivatives inherit the **Qwen Community License 1.0** ([`LICENSE`](LICENSE), including its commercial attribution and MaaS/AI-Assistant licensing clauses). Companion quantization, deployment, and evaluation scripts are licensed under **Apache-2.0**.
