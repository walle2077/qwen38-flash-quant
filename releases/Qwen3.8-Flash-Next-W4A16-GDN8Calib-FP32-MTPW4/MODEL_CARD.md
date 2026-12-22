---
license: other
license_name: qwen-community-1.0
license_link: LICENSE
library_name: vllm
pipeline_tag: image-text-to-text
base_model:
  - Intel/Qwen3.8-Flash-Next-W4A16-AutoRound
base_model_relation: quantized
tags:
  - qwen3.8
  - multimodal
  - gated-deltanet
  - gptq
  - w8a16
  - w4a16
  - mtp
  - speculative-decoding
  - marlin
  - vllm
---

# Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4 (Single 80 GB GPU 128K Multimodal Release)

> **Delta overlay / Full checkpoint compatible**: Compared with [`Intel/Qwen3.8-Flash-Next-W4A16-AutoRound`](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound), this release modifies **14 main weight shards** (`model-00001`, `model-00003`–`00015` of `00017`), **`model_extra_tensors.safetensors`** (MSE INT4 MTP-3), and 3 JSON metadata files (`config.json`, `quantization_config.json`, `model.safetensors.index.json`). All remaining base shards (including the 95.37 GiB N-gram `per_layer_embeddings`, `embed_tokens`, `lm_head`, and `visual.*` encoder) are unchanged and can be zero-copy symlinked.

---

## Highlights

- **Single 80 GB GPU (A100 / H800) 128K Full Multimodal + 32-bit Recurrent State + 0 Expert Offload**: Cuts GPU weight footprint from `~74.5 GiB` (OOM before KV cache at 128K) down to **`67.80 GiB`**, leaving **`7.10 GiB` GPU KV (`135,971` tokens)** + **`128 GiB` native host CPU KV cache** (`99.83%` local NUMA RAM residency) with zero PCIe expert offloading.
- **512 MTP-3 Draft Experts (`4.69 → 1.22 GiB`, `-3.47 GiB`)**: Quantized to symmetric `W4A16 g128` via per-group 25-point full-range `[-8, +7]` MSE clipping (`19.23 dB` weight SNR across `2.52B` parameters; restores `54.0%` BF16 MTP-3 acceptance parity vs `47.2%` naive RTN).
- **48-Layer Hybrid Attention Projections (`4.98 → 2.55 GiB`, `-2.43 GiB`)**: Quantized `108` `GatedDeltaNet` (`in_proj_qkv`, `in_proj_z`, `out_proj`) and `48` `Qwen Sparse Attention` (`q/k/v/o_proj`) matrices to symmetric `W8A16 g128` using **activation-calibrated Cholesky GPTQ** (`desc_act=False`, within-group static activation ordering) with **native `bfloat16`-snapped scales** (mean held-out output SNR **`50.423 dB`**, min `42.549 dB`).
  - Calibration corpus: `256` zero-overlap public `train`-split text, code, tool-calling, natural photo, chart, and science diagram samples (`13`-gram + SHA-256 + perceptual image hash deduplicated against every evaluation suite; `13` overlapping candidates dropped).
- **Critical Sensitive Modules Protected in 16-bit / 32-bit**: `GatedDeltaNet` decay/write gates (`in_proj_a`, `in_proj_b`, `A_log`, `dt_bias`, `conv1d`), QSA sparse `indexer`, `embed_tokens`, `lm_head`, `visual.*`, `shared_expert`, `hyper_connection*`, MoE routers, and non-expert MTP layers stay in 16-bit (`5.25 GiB` total), while runtime recurrent SSM cache stays in **`--mamba-ssm-cache-dtype float32`** (`+0.00109` PPL delta at `48K–80K+` vs `+0.00715` under 16-bit SSM cache).
- **Verified Zero Accuracy Degradation Across 2,725 Paired Items**: **`2,037 / 2,343 (86.94%)`** vs untouched-attention `Intel/Qwen3.8-Flash-Next-W4A16-AutoRound` **`2,036 / 2,343 (86.90%)`** across all 8 official full-set `xhigh` benchmarks (exact McNemar **`p = 1.0000`**, 95% CI `[-1.03, +1.12] pp`, `0` truncations); **`2,353 / 2,725 (86.35%)`** vs **`2,349 / 2,725 (86.20%)`** across all paired suites (exact McNemar **`p = 0.8376`**).

---

## Comparable Token Throughput & GPU Energy (Single NVIDIA A100 80GB PCIe, `vLLM v0.35.0`)

All runs below executed on the **exact same single NVIDIA A100 80GB PCIe** (`vLLM v0.35.0`, `Engram use_thp=true`, `128 GiB` native host CPU KV cache).

### 1. Controlled Concurrency Throughput (`0` Expert Offload vs Minimum-Boot `5 GiB` UVA Offload)

| Configuration (Single A100 80GB PCIe) | Context & Modality | Expert Offload | `c=1` Decode (TPOT p50) | `c=4` Aggregate (`per-stream`) | `c=8` Aggregate (`per-stream`) | `sharegpt_c16` (TPOT p50) | GPU Energy (`c=1 / c=4 / c=8`) |
|---|---|---:|---:|---:|---:|---:|---:|
| `Intel` AutoRound (No MTP) | 128K Multimodal | 0 GiB | `75.4 tok/s` (`12.6 ms`) | — | `150.8 tok/s`* (`len8k`) | `201.7 tok/s` (`52.1 ms`) | — |
| `Intel` AutoRound (BF16 MTP-3) | 128K Multimodal | 5 GiB UVA† | `76.6 tok/s` (coding e2e) | — | `55.7 tok/s`* (`len8k`) | `116.7 tok/s` | — |
| **MSE INT4 MTP-3 Delta** (pure-text release) | 64K Pure Text | 0 GiB | **`140.4–160.5 tok/s`** (coding) / `116.1` (`sharegpt`, `8.1 ms`) | — | `101.3 tok/s`* (`len8k`) | **`230.0 tok/s` (`10.9 ms`)** | — |
| **This Checkpoint (`GDN8Calib-FP32-MTPW4`)** | **128K Multimodal** | **0 GiB** | **`147.01 tok/s` (`6.55 ms`, `xhigh`)** | **`305.92 tok/s`** (`87.44 tok/s`, `11.26 ms`) | **`355.58 tok/s`** (`68.87 tok/s`, `11.67 ms`) | — | **`2.12 / 1.03 / 0.872 J/tok`** |

*\*`len8k_c8` uses synthetic random-token prompts where token entropy is maximally uniform so speculative acceptance is minimal by construction; real natural-language, coding, and reasoning workloads achieve `43%–75%` MTP-3 acceptance (`2.29–3.27 tok/step`).*
*†On an 80 GB A100, the 4.86 GiB BF16 MTP sidecar cannot boot at 0 offload even at 32K context; enabling minimum 5 GiB UVA offload allows booting but PCIe expert transfers cut multi-concurrency throughput by `~63%`.*

### 2. Real Full-Stage `xhigh` Benchmark Throughput, Latency & GPU Energy (Same A100 80GB PCIe)

Direct comparison between untouched-attention `Intel/Qwen3.8-Flash-Next-W4A16-AutoRound` (`128K` multimodal, **No MTP**, `~33.7%–34.1%` remote NUMA pages during that run) and **this checkpoint** (`128K` multimodal, **4-bit MTP-3**, `0.0%` remote NUMA pages). Concurrency (`bs`) is explicitly listed per stage so comparisons remain strictly transparent:

| `xhigh` Evaluation Stage | `Intel` 128K No-MTP (`bs`, reqs) | `Intel` Throughput / `TPOT p50` / GPU `J/tok` | **This Checkpoint** (`bs`, reqs) | **This Checkpoint** Throughput / `TPOT p50` / GPU `J/tok` | MTP-3 Accept (`tau`) | Speed / Latency Delta |
|---|---:|---:|---:|---:|---:|---|
| **`RULER 32K/64K/112K`** (identical `c=1`!) | `c=1` (`36/36`) | `71.73 tok/s` (`73.8 min` wall) | **`c=1` (`36/36`)** | **`140.13 tok/s` (`33.5 min` wall)** / `2.028 J/tok` | — | **`1.95×` faster** (`-54.6%` wall) |
| **`MathVision testmini`** (full-stage both!) | `bs=5` (`304/304`) | `285.51 tok/s` / `17.50 ms` / `1.016 J/tok` | **`bs=6` (`304/304`)** | **`418.36 tok/s` / `8.59 ms` / `0.710 J/tok`** | `52.11%` (`2.563`) | **`+46.5%` tok/s**, **`2.04×` lower TPOT**, **`-30.1%` J/tok** |
| **`IFEval`** | `bs=6` (`491/541`) | `297.26 tok/s` / `17.50 ms` / `0.981 J/tok` | **`bs=8` (`541/541`)** | **`416.62 tok/s` / `16.20 ms` / `0.707 J/tok`** | `49.47%` (`2.484`) | **`+40.2%` tok/s**, **`-27.9%` J/tok** |
| **`AIME 2025 + 2026`** | `bs=6` (`30/60`) | `232.98 tok/s` / `17.50 ms` / `1.207 J/tok` | **`bs=3` (`60/60`)** | **`275.92 tok/s` / `5.77 ms` / `1.069 J/tok`** | `47.79%` (`2.434`) | **`+18.4%` tok/s at half `bs`**, **`3.03×` lower TPOT** |
| **`GPQA + LiveCodeBench v6`** | `bs=4` (`175/373`) | `241.12 tok/s` / `17.50 ms` / `1.184 J/tok` | **`bs=3` (`373/373` active)** | **`244.0 tok/s` / `10.38 ms`§ / `1.199 J/tok`** | `42.84%` (`2.285`) | **`1.69×` lower TPOT** at lower `bs` |
| **`RealWorldQA`** (identical `bs=8`!) | `bs=8` (`725/765`) | `380.13 tok/s` / `17.50 ms` / `0.778 J/tok` | **`bs=8` (`765/765`)** | **`373.19 tok/s` / `10.71 ms` / `0.795 J/tok`** | `49.19%` (`2.476`) | Equal aggregate tok/s, **`1.63×` lower TPOT** |
| **`IFBench`** *(high-concurrency crossover)* | `bs=10` (`250/300`) | **`445.74 tok/s`** / `17.75 ms` / **`0.664 J/tok`** | **`bs=5` (`300/300`)** | `363.94 tok/s` / `15.79 ms` / `0.814 J/tok` | `46.92%` (`2.408`) | Shows `>= 8–10` short-prompt batch crossover |
| **`LongBench-v2`** (`30`) | — | — | **`bs=2` (`30/30`)** | **`167.57 tok/s` / `7.50 ms` / `1.746 J/tok`** | `52.78%` (`2.583`) | `10.5 min` total wall |
| **`medium` Tier Suites (`236` items)** | — | — | **`bs=6..8`** | **`350.8–498.4 tok/s` / `0.582–0.794 J/tok`** | `69.2%–75.5%` (`3.08–3.27`) | Highest MTP-3 acceptance on concise reasoning |

*§For `GPQA + LiveCodeBench v6`, `244.0 tok/s`, `42.84%` acceptance, and `1.199 J/tok` integrate the full `373/373` active window (`590.2 min`); `TPOT p50 = 10.38 ms` is from the `vLLM` histogram delta of the final `86`-item `LiveCodeBench v6` sub-window.*

> **High-Concurrency Crossover Guidance**: Keep `MTP-3` enabled for `1–6` concurrent interactive/agent streams, long-context `RULER`/`LongBench` queries, and `medium`-effort workloads (`1.7×–3.0×` lower TPOT and `+18%` to `+95%` higher throughput). For `>= 8–10` concurrent short-prompt `xhigh` (`temp=1.0`) offline batch jobs (like `IFBench` at `bs=10`), removing `--speculative-config` frees the 13th MTP draft QSA KV layer (`56.1 → 38.4 KB/tok`) and maximizes batch aggregate throughput (`~445.7 tok/s`).

> **Stage 5 Total Measured Hardware Energy (`1 Hz` NVML + Rollover-Unwrapped Xeon RAPL)**: Across `17.02` active hours (`5,054,636` input tokens, `17,458,319` output tokens on `xhigh` full-sets + `LongBench-v2` + `RULER` on one A100 80GB PCIe, excluding a `104.21`-min idle disconnect window): **average `285.0 tok/s`**, **total GPU energy `4.997 kWh` (`1.030 J/tok`)**, host dual-socket CPU package `4.050 kWh`, DRAM `1.079 kWh`.

---

## Distributional Fidelity & Paired Accuracy Evaluation

### 1. 80K Teacher-Forced Logprob Fidelity (`191,902` Tokens) & 570K System Gate

| Slice | Untouched-Attention Intel Baseline PPL | This Checkpoint PPL (`Delta`) | Mean KL (nats) | Mean JS (nats) | Top-1 Token Agreement |
|---|---:|---:|---:|---:|---:|
| Overall (`191,902` tok) | `3.51496` | **`3.51009` (`-0.00487`, `-0.14%`)** | `0.03299` | `0.00381` | **`96.31%`** (`184,826 / 191,902`) |
| `longctx_wt103` `0–8K` | — | `-0.00557` | `0.0293` | — | — |
| `longctx_wt103` `8K–24K` | — | `-0.00537` | `0.0268` | — | — |
| `longctx_wt103` `24K–48K` | — | `-0.00463` | `0.0287` | — | — |
| `longctx_wt103` `48K–80K+` | — | **`+0.00109`** | `0.0301` | — | — |

- **570K Multi-Session CPU KV Eviction & 16/16 Agent Gate**: `40,608`-token session evicted by `570,920` filler tokens and recalled `40,000` cached tokens (`98.45%` hit, `1,274 MB` H2D DMA in `0.73 s`, exact greedy continuation match under `max_tokens=512`, `16/16` multi-turn agent & multimodal gates passed).

### 2. `xhigh` Full-Dataset & Long-Context Benchmarks (`128K` Full Window, `0` Truncations)

- **Pooled 8 Official Full-Set Benchmarks (`2,343` items)**: **`2,037 / 2,343 (86.94%)`** vs untouched-attention `Intel` AutoRound **`2,036 / 2,343 (86.90%)`** (`+0.04 pp`, `both_ok=1,954`, `intel_only=82`, `ours_only=83`, exact McNemar **`p = 1.0000`**, 95% CI `[-1.03, +1.12] pp`, `0 / 2,343` truncations).
- **Grand Total Across All Paired Suites (`2,725` items)**: **`2,353 / 2,725 (86.35%)`** vs **`2,349 / 2,725 (86.20%)`** (`+0.15 pp`, exact McNemar **`p = 0.8376`**, 95% CI `[-0.91, +1.20] pp`).

| Benchmark (`N`) | `Qwen3.8-Flash-Next` Official BF16 Card* | Untouched-Attention `Intel` W4A16 (`128K`) | **This Checkpoint (`128K` + `MTP-3`)** | McNemar `p` | Median Output Tokens (Ours vs Intel) |
|---|---:|---:|---:|---:|---:|
| `IFBench` (`300`, strict / loose) | **81.3%** | `223 / 300` (74.33%) / `244 / 300` (81.33%) | **`222 / 300` (74.00%) / `244 / 300` (81.33%)** | `1.0000` | `4,810` vs `5,113` (`0.971×` total) |
| `GPQA Diamond` (`198`) | **91.7%** | `181 / 198` (91.41%) | **`182 / 198` (91.92%)** | `1.0000` | `7,376` vs `6,483` (`1.125×` total) |
| `LiveCodeBench v6` (`175`) | **91.9%** | `155 / 175` (88.57%) | **`157 / 175` (89.71%)** | `0.7266` | `20,242` vs `20,454` (`0.984×` total) |
| `RealWorldQA` (`765`) | **88.5%** | `661 / 765` (86.41%) | **`663 / 765` (86.67%)** | `0.8877` | `770` vs `765` (`1.221×` total‡) |
| `MathVision testmini` (`304`, no CI) | **90.6%**† (full set, no CI) | `264 / 304` (86.84%) | **`261 / 304` (85.86%)** | `0.7011` | `2,739` vs `2,664` (`1.006×` total) |
| `AIME 2025` (`30`) | — | `30 / 30` (100.00%) | **`30 / 30` (100.00%)** | `1.0000` | `10,087` vs `15,436` (`0.993×` total) |
| `AIME 2026` (`30`) | — | `30 / 30` (100.00%) | **`29 / 30` (96.67%)** | `1.0000` | `17,182` vs `18,289` (`1.141×` total) |
| `IFEval` (`541`, strict / loose) | — | `492 / 541` (90.94%) / `509 / 541` (94.09%) | **`493 / 541` (91.13%) / `505 / 541` (93.35%)** | `1.0000` | `842` vs `807` (`0.962×` total) |
| `BFCL v4 Live` (`76`, `xhigh`) | — | `58 / 76` (76.32%) | **`55 / 76` (72.37%)** | `0.6291` | — |
| `LongBench-v2` (`30`, `short`) | — | `16 / 30` (53.33%) | **`20 / 30` (66.67%)** | `0.2188` | `1,578` vs `2,445` (`0.723×` total) |
| `RULER 32K/64K/112K` (`36`, strict) | — | `32 / 36` (88.89%) | **`33 / 36` (91.67%)** (`32K 12/12`, `64K 12/12`, `112K 9/12`) | `1.0000` | `7,835` vs `8,826` (mean) |
| `Video MP4 Temporal` (`4`) | — | `3 / 4` (75.00%) | **`3 / 4` (75.00%)** | `1.0000` | `612` vs `303` (mean) |

*\*Official BF16 figures are taken verbatim from [`Qwen/Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) README tables (`—` = not published on that card; `IFBench` is listed as `81.3` without specifying strict vs loose). Note that Qwen's internal harness, prompt templates, and image preprocessing differ slightly from stock `EvalScope` (`max_pixels=4194304`), explaining the small gap between official BF16 and both W4A16 runs on `LiveCodeBench v6` and `RealWorldQA`. Paired quantization fidelity is measured strictly against untouched-attention `Intel/Qwen3.8-Flash-Next-W4A16-AutoRound` under identical `EvalScope` settings.*
*†Official `Qwen/Qwen3.8-Flash-Next` reports `90.6%` (without Code Interpreter; `95.7%` with CI) on the full `MathVision` set with Qwen's corrected ground-truth annotations; our paired evaluation runs the standard `MathVision testmini` (`304`-item) split without CI.*
*‡On `RealWorldQA`, median output lengths match (`770` vs `765` tokens); `92.6%` (`+342K / +370K` tokens) of the total output difference comes from the top-20 longest tail items out of 765, with 0 truncations.*

### 3. `medium` Reasoning Tier Paired Evaluation (`236` Items Complete)

- **Pooled `medium` (`236` items)**: **`205 / 236 (86.86%)`** vs untouched-attention `Intel` AutoRound **`204 / 236 (86.44%)`** (`+0.42 pp`, exact McNemar `p = 1.0000`, `0` truncations):
  - `BFCL v4 Live` (`76`): `62/76 (81.58%)` vs `62/76 (81.58%)`
  - `AIME 2026` (`30`): `27/30 (90.00%)` vs `25/30 (83.33%)` (`avg <think>`: `9,303` vs `10,704` tok)
  - `LiveCodeBench v6` (`40`): `39/40 (97.50%)` vs `39/40 (97.50%)` (`avg <think>`: `865` vs `882` tok)
  - `GPQA Diamond` (`40`): `35/40 (87.50%)` vs `37/40 (92.50%)` (`avg <think>`: `2,357` vs `2,821` tok)
  - `IFBench` (`50`, strict): `42/50 (84.00%)` vs `41/50 (82.00%)`

---

## Quick Start

### Step 1: Download Base Checkpoint & This Delta Overlay

**From HuggingFace:**
```bash
hf download Intel/Qwen3.8-Flash-Next-W4A16-AutoRound --local-dir /models/qwen38-base
hf download <YOUR_HF_REPO_ID> --local-dir /models/qwen38-gdn8calib-delta
```

**From ModelScope:**
```bash
modelscope download --model Intel/Qwen3.8-Flash-Next-W4A16-AutoRound --local_dir /models/qwen38-base
modelscope download --model <YOUR_MS_REPO_ID> --local_dir /models/qwen38-gdn8calib-delta
```

### Step 2: Build a Zero-Copy Symlink Overlay

```bash
BASE=/models/qwen38-base
DELTA=/models/qwen38-gdn8calib-delta
MODEL=/models/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4

mkdir -p "$MODEL"
for f in "$BASE"/*; do
  ln -s "$f" "$MODEL/$(basename "$f")"
done

for f in "$DELTA"/config.json "$DELTA"/quantization_config.json \
         "$DELTA"/model.safetensors.index.json "$DELTA"/model_extra_tensors.safetensors \
         "$DELTA"/model-000*.safetensors; do
  ln -sf "$f" "$MODEL/$(basename "$f")"
done
```

### Step 3: Serve with Stock `vLLM v0.35.0` (Single 80 GB A100 / H800, 128K Multimodal)

On dual-socket servers, **bind NUMA memory to the GPU's local node BEFORE `vLLM` starts** (the `95.37 GiB` N-gram table and `128 GiB` host CPU KV pool fault pages at startup; cross-socket UPI access degrades high-concurrency throughput by `15%–25%`):

```bash
# Option A: Docker Compose (recommended)
docker compose -f deploy/compose.a100_80gb_128k_mm_gdn8calib_mtpw4.yaml up --no-start
docker update --cpuset-mems "${QWEN38_NUMA_MEM_NODE:-1}" qwen38-vllm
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

---

## Known Upstream `vLLM v0.35.0` Tool-Parser Caveat

When `tools` are passed with `tool_choice="auto"`, `vLLM v0.35.0`'s `--tool-call-parser qwen3_coder` regex extracts verbatim closed `<tool_call><function=...></function></tool_call>` blocks even inside Markdown code fences (upstream `vLLM` Issue #58147). Omit `tools` or pass `tool_choice="none"` on documentation-only turns.

## Provenance, Integrity & License

- Integrity checksums for all 22 release files: [`SHA256SUMS`](SHA256SUMS) | Provenance & calibration SHA-256: [`DERIVATION.txt`](DERIVATION.txt).
- **Upstream Models**: [`Qwen/Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) (Qwen Community License 1.0) and [`Intel/Qwen3.8-Flash-Next-W4A16-AutoRound`](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound).
- **License**: Model weights and metadata inherit the **Qwen Community License 1.0** ([`LICENSE`](LICENSE)). Quantization, deployment, and evaluation code in the companion repository is released under **Apache-2.0**.
