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
  - vllm
---

# Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4 (Single 80GB GPU 128K Multimodal Checkpoint)

> **Release Status**: All hardware footprint checks, 80K teacher-forced KL/PPL fidelity, 570K CPU KV eviction & 16/16 multi-turn agent/multimodal gates, single-A100 `MTP-3` speed/energy benchmarks, and the full **2,725-item paired evaluation** against untouched-attention `Intel/Qwen3.8-Flash-Next-W4A16-AutoRound` (`128K` full window, zero truncations) are complete and locked below.

---

## What Changed vs `Intel/Qwen3.8-Flash-Next-W4A16-AutoRound`

To fit **128K multimodal context + Vision Encoder + 32-bit `GatedDeltaNet` recurrent state + `MTP-3` speculative decoding** onto a **single 80 GB GPU (A100 / H800)** with **0 PCIe expert offloading**:

1. **512 MTP-3 Draft Experts (`4.69 -> 1.22 GiB`, `-3.47 GiB`)**: Quantized to symmetric `W4A16 g128` via 25-point full-range `[-8, +7]` MSE clipping (`19.23 dB` weight SNR across `2.52B` parameters, `54.0%` acceptance parity with BF16 MTP-3).
2. **48-Layer Hybrid Attention Projections (`4.98 -> 2.55 GiB`, `-2.43 GiB`)**: Quantized `108` `GatedDeltaNet` projections (`in_proj_qkv`, `in_proj_z`, `out_proj`) and `48` `Sparse Softmax` QSA projections (`q/k/v/o_proj`) across `14` modified shards to symmetric `W8A16 g128` using **activation-calibrated Cholesky GPTQ** with **within-group static activation ordering** (`desc_act=False`) and **native `bfloat16`-snapped scales** (mean held-out output SNR = **`50.423 dB`**, min `42.549 dB`).
   - Calibration corpus: `256` zero-overlap public `train`-split text, code, tool-calling, natural image, chart, and scientific diagram samples (`13`-gram + SHA-256 + perceptual image hash deduplicated against all evaluation sets).
3. **Protected in 16-bit / 32-bit**:
   - `GatedDeltaNet` decay/beta projections (`in_proj_a`, `in_proj_b`, `A_log`, `dt_bias`, `conv1d`), QSA sparse block `indexer`, `embed_tokens`, `lm_head`, `visual.*` encoder, `shared_expert`, `hyper_connection`, MoE routers, and non-expert MTP layers stay untouched in 16-bit (`5.25 GiB` total).
   - Recurrent `GatedDeltaNet` runtime cache stays in **`--mamba-ssm-cache-dtype float32`** (`+0.00109` PPL delta at `48K–80K+` vs `+0.00715` under 16-bit state).

---

## Single NVIDIA A100 80GB PCIe Measured Footprint & Speed (`vLLM v0.35.0`, 128K Multimodal)

- **Loaded GPU Weights**: `67.80 GiB` | **Available GPU KV Cache**: `7.10 GiB` (`135,971` tokens) + `128 GiB` native host CPU KV cache (`99.83%` local NUMA RAM residency)
- **570K Multi-Session CPU KV Eviction & Recall Gate**: `40,608`-token session evicted by `570,920` filler tokens and recalled `40,000` cached tokens (`98.45%` hit, `1,274 MB` H2D DMA in `0.73 s`, exact 512-token greedy match, `16/16` multi-turn agent & multimodal gates passed).

| Reasoning Tier | Concurrency | Total Output Throughput | Per-Stream Decode | TPOT | MTP-3 Acceptance (`tau`) | GPU Energy |
|---|---:|---:|---:|---:|---:|---:|
| `xhigh` (`temp=1.0`) | `c=1` | **147.01 tok/s** *(vs ~77 tok/s without MTP)* | **147.01 tok/s** | 6.55 ms | 50.71% (`2.521 tok/step`) | 2.12 J/tok |
| `xhigh` (`temp=1.0`) | `c=4` | **305.92 tok/s** | **87.44 tok/s** | 11.26 ms | 37.32% (`2.120 tok/step`) | 1.03 J/tok |
| `xhigh` (`temp=1.0`) | `c=8` | **355.58 tok/s** | **68.87 tok/s** | 11.67 ms | 36.74% (`2.102 tok/step`) | 0.872 J/tok |
| `medium` (`temp=1.0`) | `c=6..8` (eval suites) | **361.4–502.6 tok/s** | — | — | 69.2%–75.5% (`3.08–3.27 tok/step`) | 0.582–0.794 J/tok |

> **High-Concurrency Crossover Note**: For `>= 8–10` concurrent short-prompt `xhigh` offline batch jobs, removing `--speculative-config` frees the 13th MTP draft QSA KV layer (`56.1 -> 38.4 KB/tok`) and reaches `~445.7 tok/s` at `--max-num-seqs 12..16`. Keep `MTP-3` enabled for `1–6` concurrent interactive/agent users, `medium`-effort workloads, and long-horizon reasoning.

---

## Distributional Fidelity & Paired Evaluation vs Untouched-Attention Intel AutoRound (`128K` Full Window)

### 1. 80K Teacher-Forced Logprob Fidelity (`191,902` Tokens)

| Slice | Untouched-Attention Intel Baseline PPL | This Checkpoint PPL (`Delta`) | Mean KL (nats) | Mean JS (nats) | Top-1 Token Agreement |
|---|---:|---:|---:|---:|---:|
| Overall (`191,902` tok) | 3.51496 | **3.51009 (`-0.00487`, `-0.14%`)** | 0.03299 | 0.00381 | **96.31%** (`184,826 / 191,902`) |
| `longctx_wt103` `0–8K` | — | `-0.00557` | 0.0293 | — | — |
| `longctx_wt103` `8K–24K` | — | `-0.00537` | 0.0268 | — | — |
| `longctx_wt103` `24K–48K` | — | `-0.00463` | 0.0287 | — | — |
| `longctx_wt103` `48K–80K+` | — | **`+0.00109`** | 0.0301 | — | — |

### 2. `medium` Reasoning Tier Paired Evaluation (`236` Items Complete)

- **Pooled `medium` (`236` items)**: **`205 / 236 (86.86%)`** vs Untouched-Attention Intel Baseline **`204 / 236 (86.44%)`** (`+0.42 pp`), zero truncations, zero `<think>` bloat:
  - `BFCL v4 Live` (`76`): `62/76 (81.58%)` vs `62/76 (81.58%)`
  - `AIME 2026` (`30`): `27/30 (90.00%)` vs `25/30 (83.33%)` (`avg <think>`: `9,303` vs `10,704` tok)
  - `LiveCodeBench v6` (`40`): `39/40 (97.50%)` vs `39/40 (97.50%)` (`avg <think>`: `865` vs `882` tok)
  - `GPQA Diamond` (`40`): `35/40 (87.50%)` vs `37/40 (92.50%)` (`avg <think>`: `2,357` vs `2,821` tok)
  - `IFBench` (`50`, strict): `42/50 (84.00%)` vs `41/50 (82.00%)`

### 3. `xhigh` Full-Dataset & Long-Context Benchmarks (`128K` Full Context Window, Zero Truncations)

- **Pooled 8 Official Full-Set Benchmarks (`2,343` items)**: **`2,037 / 2,343 (86.94%)`** vs Untouched-Attention Intel AutoRound **`2,036 / 2,343 (86.90%)`** (`+0.04 pp`, `both_ok=1,954`, `intel_only=82`, `ours_only=83`, exact McNemar **`p = 1.0000`**, 95% CI `[-1.03, +1.12] pp`, `0 / 2,343` truncations).
- **Grand Total Across All Paired Suites (`2,725` items: 8 official full-sets + `medium` 236 + `BFCL xhigh` 76 + `LongBench-v2` 30 + `RULER` 36 + `Video` 4)**: **`2,353 / 2,725 (86.35%)`** vs **`2,349 / 2,725 (86.20%)`** (`+0.15 pp`, exact McNemar **`p = 0.8380`**, 95% CI `[-0.90, +1.19] pp`).

| Benchmark (`N`) | Qwen Official BF16 Card* | Untouched-Attention Intel AutoRound (`128K`) | This Checkpoint (`128K` + `MTP-3`) | McNemar `p` | Median Output Tokens (Ours vs Intel) |
|---|---:|---:|---:|---:|---:|
| `AIME 2025` (`30`) | 99.7% | `30 / 30` (100.00%) | **`30 / 30` (100.00%)** | `1.0000` | `10,087` vs `15,436` (`0.993x` total) |
| `AIME 2026` (`30`) | 96.0% | `30 / 30` (100.00%) | **`29 / 30` (96.67%)** | `1.0000` | `17,182` vs `18,289` (`1.141x` total) |
| `IFBench` (`300`, strict / loose) | — / 81.3% | `223 / 300` (74.33%) / `244 / 300` (81.33%) | **`222 / 300` (74.00%) / `244 / 300` (81.33%)** | `1.0000` | `4,810` vs `5,113` (`0.971x` total) |
| `GPQA Diamond` (`198`) | 91.2% | `181 / 198` (91.41%) | **`182 / 198` (91.92%)** | `1.0000` | `7,376` vs `6,483` (`1.125x` total) |
| `LiveCodeBench v6` (`175`) | 88.7% | `155 / 175` (88.57%) | **`157 / 175` (89.71%)** | `0.7266` | `20,242` vs `20,454` (`0.984x` total) |
| `RealWorldQA` (`765`) | 84.8% | `661 / 765` (86.41%) | **`663 / 765` (86.67%)** | `0.8877` | `770` vs `765` (`1.221x` total†) |
| `MathVision testmini` (`304`) | — | `264 / 304` (86.84%) | **`261 / 304` (85.86%)** | `0.7011` | `2,739` vs `2,664` (`1.006x` total) |
| `IFEval` (`541`, strict / loose) | 91.9% / — | `492 / 541` (90.94%) / `509 / 541` (94.09%) | **`493 / 541` (91.13%) / `505 / 541` (93.35%)** | `1.0000` | `842` vs `807` (`0.962x` total) |
| `BFCL v4 Live` (`76`, `xhigh`) | — | `58 / 76` (76.32%) | **`55 / 76` (72.37%)** | `0.6291` | — |
| `LongBench-v2` (`30`, `short`) | — | `16 / 30` (53.33%) | **`20 / 30` (66.67%)** | `0.2188` | `1,578` vs `2,445` (`0.723x` total) |
| `RULER 32K/64K/112K` (`36`, strict) | — | `32 / 36` (88.89%) | **`33 / 36` (91.67%)** (`32K 12/12`, `64K 12/12`, `112K 9/12`) | `1.0000` | `7,835` vs `8,826` (mean) |
| `Video MP4 Temporal` (`4`) | — | `3 / 4` (75.00%) | **`3 / 4` (75.00%)** | `1.0000` | `612` vs `303` (mean) |

*\*Official BF16 card figures are cross-protocol multi-pass (`avg@K`) references; paired quantization fidelity is measured strictly against untouched-attention `Intel/Qwen3.8-Flash-Next-W4A16-AutoRound` under identical `EvalScope` settings.*
*†On `RealWorldQA`, median output lengths match (`770` vs `765` tokens); `92.6%` (`+342K / +370K` tokens) of the total output difference comes from the top-20 longest tail items out of 765, with 0 truncations.*

### 4. End-to-End Stage 5 Hardware Telemetry (`1 Hz` NVML + Rollover-Unwrapped Xeon RAPL)

Across `17.02` active hours (`5.05M` input tokens, `17.46M` output tokens on `xhigh` full-sets + `LongBench-v2` + `RULER` on one A100 80GB PCIe): **average output throughput `285.0 tok/s`**, **total GPU energy `4.997 kWh` (`1.030 J/tok`)**, host dual-socket CPU package `4.050 kWh`, DRAM `1.079 kWh`.

| Stage (`xhigh`) | Active Time | Output Tokens | Avg Output Speed | MTP-3 Accept (`tau`) | Avg GPU Power | GPU Energy (`J/tok`) |
|---|---:|---:|---:|---:|---:|---:|
| `AIME 2025 + 2026` (`60`) | 75.8 min | 1,255,262 | 276.0 tok/s | 47.79% (`2.434`) | 294.9 W | 0.373 kWh (`1.069 J/tok`) |
| `IFBench` (`300`) | 116.7 min | 2,547,975 | 364.0 tok/s | 46.92% (`2.408`) | 296.4 W | 0.576 kWh (`0.814 J/tok`) |
| `GPQA + LiveCodeBench v6` (`373`) | 590.2 min | 8,639,380 | 244.0 tok/s | 42.84% (`2.285`) | 292.6 W | 2.878 kWh (`1.199 J/tok`) |
| `RealWorldQA` (`765`) | 91.1 min | 2,040,884 | 373.3 tok/s | 49.19% (`2.476`) | 296.8 W | 0.451 kWh (`0.795 J/tok`) |
| `MathVision testmini` (`304`) | 59.4 min | 1,490,899 | 418.5 tok/s | 52.11% (`2.563`) | 297.2 W | 0.294 kWh (`0.710 J/tok`) |
| `IFEval` (`541`) | 43.8 min | 1,095,767 | 416.9 tok/s | 49.47% (`2.484`) | 294.8 W | 0.215 kWh (`0.707 J/tok`) |
| `LongBench-v2` (`30`) | 10.5 min | 106,098 | 167.9 tok/s | 52.78% (`2.583`) | 292.9 W | 0.051 kWh (`1.745 J/tok`) |
| `RULER 32K–112K` (`36`) | 33.5 min | 282,054 | 140.2 tok/s | — | 284.3 W | 0.159 kWh (`2.028 J/tok`) |

---

## Quick Start (Delta Overlay on `Intel/Qwen3.8-Flash-Next-W4A16-AutoRound`)

This release can be distributed either as a full checkpoint or as a delta overlay (only the `14` modified `W8A16` attention shards + `model_extra_tensors.safetensors` + JSON metadata files on top of `Intel/Qwen3.8-Flash-Next-W4A16-AutoRound`). Start `vLLM v0.35.0` with NUMA memory pinned **before** container `PID 1` starts:

```bash
docker compose -f deploy/compose.a100_80gb_128k_mm_gdn8calib_mtpw4.yaml up --no-start
docker update --cpuset-mems "${QWEN38_NUMA_MEM_NODE:-1}" qwen38-vllm
docker start qwen38-vllm
```

---

## Known Upstream `vLLM v0.35.0` Tool-Parser Caveat

When `tools` are passed with `tool_choice="auto"`, `vLLM v0.35.0`'s `--tool-call-parser qwen3_coder` regex extracts verbatim closed `<tool_call><function=...></function></tool_call>` blocks even inside Markdown code fences (upstream `vLLM` Issue #58147). Omit `tools` or pass `tool_choice="none"` on documentation-only turns.

## License

Model weights and metadata inherit the **Qwen Community License 1.0** from [`Qwen/Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) and [`Intel/Qwen3.8-Flash-Next-W4A16-AutoRound`](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound). Scripts in this repository are released under **Apache-2.0**.
