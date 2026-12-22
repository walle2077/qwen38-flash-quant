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

**English** | [简体中文](README_zh.md)

> **Delta overlay for single-80GB-GPU `128K` multimodal serving**: Requires [`Intel/Qwen3.8-Flash-Next-W4A16-AutoRound`](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound) (`revision 4c67bf686b7f7fd386bae6b07ab59e8ff1d5b897`), reusing unchanged upstream shards `00016` (N-gram table) and `00017` (`embed_tokens`, `lm_head`, `visual.*`) plus tokenizer files (`00002` is absent upstream).
> - **VRAM**: `67.80 GiB` loaded (`7.10 GiB` = `135,971` GPU KV tokens, `0` PCIe expert offload).
> - **Host RAM**: `>= 262 GiB` active RAM with `95.37 GiB` CPU N-gram offload + `--kv-offloading-size 128` (`320–384 GiB` recommended, or lower `--kv-offloading-size` proportionally).

## What Changed

- **4-bit `MTP-3` Draft Experts (`-3.47 GiB`, sidecar `4.86 → 1.39 GiB`)**: 25-point `[-8, +7]` MSE `W4A16 g128` across `512` routed MTP experts (`19.23 dB` SNR, `54.0%` coding acceptance).
- **Calibrated 8-bit Hybrid Attention (`-2.43 GiB`, `4.98 → 2.55 GiB`)**: Cholesky GPTQ `W8A16 g128` with native `bfloat16`-snapped scales across `108` `GatedDeltaNet` (`in_proj_qkv`, `in_proj_z`, `out_proj`) and `48` `QSA` (`q/k/v/o_proj`) matrices (`50.42 dB` mean dev output SNR), calibrated on `256` deduplicated public `train`-split multimodal samples.
- **Protected Modules**: `GatedDeltaNet` recurrence gates (`in_proj_a/b`, `A_log`, `dt_bias`, `conv1d`), QSA sparse `indexer`, `visual.*`, `shared_expert`, `hyper_connection*`, `embed_tokens`, and `lm_head` stay in 16/32-bit with `--mamba-ssm-cache-dtype float32`.

## Accuracy (`128K` Full Window, `0` Truncations)

- **8 Official `xhigh` Suites (`2,343` items)**: **`2,037/2,343 (86.94%)`** vs untouched-attention `Intel` W4A16 **`2,036/2,343 (86.90%)`** (`+0.04 pp`, 95% Wald CI `[-1.03, +1.12] pp`, exact McNemar `p = 1.0000`).
- **All Paired Evaluations (`2,725` items, incl. `medium` tier)**: **`2,353/2,725 (86.35%)`** vs **`2,349/2,725 (86.20%)`** (`+0.15 pp`, 95% Wald CI `[-0.91, +1.20] pp`, exact McNemar `p = 0.8376`).
- **80K Teacher-Forced Fidelity (`191,902` tokens)**: PPL `3.51496 → 3.51009` (`-0.14%`), `48K–80K+` PPL `4.16050 → 4.16159`, top-1 agreement `96.31%` (`184,826/191,902`).

| Benchmark (`xhigh`, `N`) | `Qwen3.8-Flash-Next` Official BF16* | `Intel` W4A16 (`128K`) | **This Checkpoint (`128K` + `MTP-3`)** | McNemar `p` |
|---|---:|---:|---:|---:|
| `IFBench` (`300`, strict / loose) | 81.3% | `223/300` (74.3%) / `244/300` (81.3%) | **`222/300` (74.0%) / `244/300` (81.3%)** | `1.0000` |
| `GPQA Diamond` (`198`) | 91.7% | `181/198` (91.41%) | **`182/198` (91.92%)** | `1.0000` |
| `LiveCodeBench v6` (`175`) | 91.9% | `155/175` (88.57%) | **`157/175` (89.71%)** | `0.7266` |
| `RealWorldQA` (`765`) | 88.5% | `661/765` (86.41%) | **`663/765` (86.67%)** | `0.8877` |
| `MathVision` (`304` `testmini`, no CI) | 90.6%† | `264/304` (86.84%) | **`261/304` (85.86%)** | `0.7011` |
| `AIME 2025` / `AIME 2026` (`30` each) | — | `30/30` (100%) / `30/30` (100%) | **`30/30` (100%) / `29/30` (96.67%)** | `1.0000` |
| `IFEval` (`541`, strict / loose) | — | `492/541` (90.9%) / `509/541` (94.1%) | **`493/541` (91.1%) / `505/541` (93.4%)** | `1.0000` |
| `BFCL v4 Live` (`76`) | — | `58/76` (76.32%) | **`55/76` (72.37%)** | `0.6291` |
| `LongBench-v2` (`30`, `short`) | — | `16/30` (53.33%) | **`20/30` (66.67%)** | `0.2188` |
| `RULER 32K/64K/112K` (`36`) | — | `32/36` (88.89%) | **`33/36` (91.67%)** | `1.0000` |
| `medium` Tier Pooled (`236`) | — | `204/236` (86.44%) | **`205/236` (86.86%)** | `1.0000` |

*\*Official BF16 figures are from [`Qwen/Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) (multi-trial official harness; `—` = unpublished). Both W4A16 columns run single-pass under identical `EvalScope` settings. †Official `90.6%` is on full `MathVision` without Code Interpreter (`95.7%` with CI).*

## Single-A100-80GB Throughput & GPU Energy (`vLLM v0.35.0`)

Measured on the same NVIDIA A100 80GB PCIe (`128 GiB` native host CPU KV). `Intel` W4A16 cannot load `128K` multimodal + BF16 `MTP-3` at `0` offload on 80 GB VRAM (`5 GiB` UVA offload drops `len8k_c8` from `150.8 → 55.7 tok/s`):

| Workload | `Intel` 128K (No MTP, `0` Offload) | **This Checkpoint (4-bit MTP-3, `0` Offload)** | MTP Accept (`tau`) | Gain |
|---|---|---|---:|---|
| Single stream (`c=1`) | `75.4 tok/s` (`TPOT 12.6 ms`, `len1k`) | **`147.0 tok/s`** (`TPOT 6.55 ms`, 768-tok `xhigh`, `2.12 J/tok`) | `50.7%` (`2.52`) | **`1.95×` tok/s** |
| Controlled batch (`c=4` / `c=8`) | `150.8 tok/s` (`c=8`, `len8k`) | **`305.9 tok/s`** (`c=4`, `1.03 J/tok`) / **`355.6 tok/s`** (`c=8`, `0.872 J/tok`) | `37.3% / 36.7%` | `0` PCIe offload |
| `RULER 32K–112K` (`c=1`, `36/36`) | `71.7 tok/s` (`73.8 min`) | **`140.2 tok/s`** (`33.5 min`, `2.03 J/tok`) | — | **`+95.5%` tok/s** |
| `MathVision` (`304/304`) | `285.5 tok/s` / `17.5 ms` / `1.02 J/tok` (`bs=5`) | **`418.5 tok/s` / `8.59 ms` / `0.710 J/tok`** (`bs=6`) | `52.1%` (`2.56`) | **`+46.6%` tok/s, `-30.1%` J/tok** |
| `IFEval` (`xhigh`) | `297.3 tok/s` / `17.5 ms` / `0.98 J/tok` (`bs=6`) | **`416.9 tok/s` / `16.2 ms` / `0.707 J/tok`** (`bs=8`) | `49.5%` (`2.48`) | **`+40.2%` tok/s, `-27.9%` J/tok** |
| `AIME 2025+2026` (`xhigh`) | `233.0 tok/s` / `17.5 ms` / `1.21 J/tok` (`bs=6`) | **`276.0 tok/s` / `5.77 ms` / `1.07 J/tok`** (`bs=3`) | `47.8%` (`2.43`) | **`+18.5%` tok/s at half `bs`** |
| `RealWorldQA` (matched `bs=8`) | `380.1 tok/s` / `17.5 ms` / `0.78 J/tok` | **`373.3 tok/s` / `10.7 ms` / `0.795 J/tok`** | `49.2%` (`2.48`) | **`-38.8%` TPOT** |
| `IFBench` (high-`bs` No-MTP vs `bs=5`) | **`445.7 tok/s`** / `17.8 ms` / **`0.664 J/tok`** (`bs=10`) | `364.0 tok/s` / `15.8 ms` / `0.814 J/tok` (`bs=5`) | `46.9%` (`2.41`) | Disable MTP for `>=8–10` short-prompt batch |

*Across the `17.02` active hours of Stage 5 (`17.46M` generated tokens): mean `285.0 tok/s`, GPU energy `4.997 kWh` (`1.030 J/tok`).*

## Quick Start

```bash
set -euo pipefail
BASE=/models/qwen38-base
DELTA=/models/qwen38-gdn8calib-delta
MODEL=/models/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4

# 1. Download (or use `modelscope download --model QoHpKY/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4`)
hf download Intel/Qwen3.8-Flash-Next-W4A16-AutoRound --revision 4c67bf686b7f7fd386bae6b07ab59e8ff1d5b897 --local-dir "$BASE"
hf download "${QWEN38_GDN8_DELTA_REPO:-nh567/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4}" --local-dir "$DELTA"
(cd "$DELTA" && sha256sum -c SHA256SUMS)

# 2. Assemble Docker-safe hardlink overlay (zero extra disk on same filesystem)
rm -rf "$MODEL" && mkdir -p "$MODEL"
for f in "$BASE"/*; do [ -f "$f" ] && (ln -f "$f" "$MODEL/$(basename "$f")" 2>/dev/null || cp -p "$f" "$MODEL/$(basename "$f")"); done
for id in 00001 {00003..00015}; do
  name="model-${id}-of-00017.safetensors"; test -s "$DELTA/$name"; rm -f "$MODEL/$name"
  ln -f "$DELTA/$name" "$MODEL/$name" 2>/dev/null || cp -p "$DELTA/$name" "$MODEL/$name"
done
for name in config.json quantization_config.json model.safetensors.index.json model_extra_tensors.safetensors; do
  test -s "$DELTA/$name"; rm -f "$MODEL/$name"
  ln -f "$DELTA/$name" "$MODEL/$name" 2>/dev/null || cp -p "$DELTA/$name" "$MODEL/$name"
done

# 3. Serve via Docker Compose (binds 127.0.0.1:6004; pre-bind GPU's local NUMA node before start)
export QWEN38_MODEL_DIR="$MODEL"
export QWEN38_NUMA_MEM_NODE=1
docker compose -f "$DELTA/deploy/compose.a100_80gb_128k_mm_gdn8calib_mtpw4.yaml" up --no-start
docker update --cpuset-mems "$QWEN38_NUMA_MEM_NODE" qwen38-vllm
docker start qwen38-vllm
```

- **Notes**: (1) Keep `MTP-3` for `1–6` interactive/agent streams or long context; remove `--speculative-config` only for `>=8–10` concurrent short-prompt batch jobs. (2) Omit `tools` or pass `tool_choice="none"` on documentation-only turns (`vLLM` [#57541](https://github.com/vllm-project/vllm/issues/57541)).
- **Provenance & License**: Checksums in [`SHA256SUMS`](SHA256SUMS) · Lineage in [`DERIVATION.txt`](DERIVATION.txt). Weights inherit **[Qwen Community License 1.0](LICENSE)**; companion tooling/configs at [`walle2077/qwen38-flash-quant`](https://github.com/walle2077/qwen38-flash-quant) are under **Apache-2.0**.
