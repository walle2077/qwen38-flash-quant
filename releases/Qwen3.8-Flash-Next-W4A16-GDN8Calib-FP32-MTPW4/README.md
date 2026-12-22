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

> **Delta overlay for single-80GB-GPU `128K` multimodal serving**: Requires [`Intel/Qwen3.8-Flash-Next-W4A16-AutoRound`](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound) (`revision 4c67bf686b7f7fd386bae6b07ab59e8ff1d5b897`), reusing unchanged upstream shards `00016` (N-gram embedding table) and `00017` (`embed_tokens`, `lm_head`, `visual.*`) plus tokenizer files (`00002` is absent upstream).
> - **VRAM**: `67.80 GiB` loaded (`7.10 GiB` = `135,971` GPU KV tokens, `0 GiB` PCIe expert offload).
> - **Host RAM**: `>= 262 GiB` active RAM with `95.37 GiB` CPU N-gram offload + `--kv-offloading-size 128` (`320–384 GiB` recommended, or reduce `--kv-offloading-size` proportionally).

## Quantization Summary

- **4-bit `MTP-3` Draft Experts (`-3.47 GiB`, `model_extra_tensors.safetensors` `4.86 → 1.39 GiB`)**: 25-point `[-8, +7]` MSE symmetric `W4A16` (`group_size=128`) across `512` routed MTP experts (`19.23 dB` weight SNR, `54.0%` coding acceptance).
- **Calibrated 8-bit Hybrid Attention (`-2.43 GiB`, `4.98 → 2.55 GiB`)**: Cholesky GPTQ symmetric `W8A16` (`group_size=128`) with native `bfloat16`-snapped scales across `108` `GatedDeltaNet` (`in_proj_qkv`, `in_proj_z`, `out_proj`) and `48` `QSA` (`q/k/v/o_proj`) matrices (`50.42 dB` mean held-out layer output SNR), calibrated on `256` deduplicated public `train`-split multimodal samples.
- **Unquantized Modules**: `GatedDeltaNet` recurrence gates (`in_proj_a/b`, `A_log`, `dt_bias`, `conv1d`), QSA sparse `indexer`, `visual.*`, `shared_expert`, `hyper_connection*`, `embed_tokens`, and `lm_head` remain in 16/32-bit with `--mamba-ssm-cache-dtype float32`.

## Paired Accuracy Evaluation (`128K` Context Window, `0` Truncations)

- **8 Official Full-Set Benchmarks (`reasoning_effort="xhigh"`, `2,343` distinct items)**: **`2,037/2,343 (86.94%)`** vs untouched-attention `Intel/Qwen3.8-Flash-Next-W4A16-AutoRound` **`2,036/2,343 (86.90%)`** (`+0.04 pp`, 95% paired Wald CI `[-1.03, +1.12] pp`, exact McNemar `p = 1.0000`).
- **All Paired Evaluations (`2,725` evaluations = `2,489` `xhigh` items + `236` `medium` items)**: **`2,353/2,725 (86.35%)`** vs **`2,349/2,725 (86.20%)`** (`+0.15 pp`, 95% paired Wald CI `[-0.91, +1.20] pp`, exact McNemar `p = 0.8376`).
- **80K Teacher-Forced Logprob Evaluation (`191,902` tokens)**: Perplexity `3.51496 → 3.51009` (`-0.14%`), `48K–80K+` perplexity `4.16050 → 4.16159`, top-1 token agreement `96.31%` (`184,826/191,902`).

| Benchmark (`N`) | Reasoning Effort | `Qwen3.8-Flash-Next` Official BF16* | `Intel` W4A16 (`128K`) | **This Checkpoint (`128K` + `MTP-3`)** | McNemar `p` |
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

*\*Official BF16 figures are from [`Qwen/Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) (official multi-trial harness; `—` = unpublished on that card). Both W4A16 columns are single-pass paired runs under identical `EvalScope` settings. †Official `90.6%` is on the full `MathVision` set without Code Interpreter (`95.7%` with Code Interpreter). ‡Comprises `BFCL v4 Live` (`62/76` vs `62/76`), `IFBench` strict (`42/50` vs `41/50`), `GPQA Diamond` (`35/40` vs `37/40`), `LiveCodeBench v6` (`39/40` vs `39/40`), and `AIME 2026` (`27/30` vs `25/30`).*

## Single-A100-80GB Throughput & GPU Energy (`vLLM v0.35.0`)

Paired benchmark runs below compare `Intel/Qwen3.8-Flash-Next-W4A16-AutoRound` (`128K` multimodal, no MTP, `0 GiB` offload) against this checkpoint (`128K` multimodal, 4-bit `MTP-3`, `0 GiB` offload, local NUMA memory binding) on the same NVIDIA A100 80GB PCIe under **`reasoning_effort="xhigh"`** (`128 GiB` native host CPU KV; `Intel` with BF16 `MTP-3` requires `>= 5 GiB` UVA expert offload to boot, dropping `vllm bench serve` `len8k` `c=8` from `150.8` to `55.7 tok/s`):

| Benchmark (`reasoning_effort="xhigh"`) | `Intel` W4A16 (No MTP, `bs`, items) | **This Checkpoint (4-bit MTP-3, `bs`, items)** | MTP Accept (`tau`) | Observed Deployment Difference |
|---|---|---|---:|---|
| `RULER` (`32K / 64K / 112K`) | `71.7 tok/s` (`bs=1`, `36/36`, `73.8 min`) | **`140.2 tok/s`** (`bs=1`, `36/36`, `33.5 min`, `2.03 J/tok`) | — | **`+95.5%` tok/s** at matched `bs=1` |
| `MathVision testmini` | `285.5 tok/s` / `17.5 ms` / `1.02 J/tok` (`bs=5`, `304/304`) | **`418.5 tok/s` / `8.59 ms` / `0.710 J/tok`** (`bs=6`, `304/304`) | `52.1%` (`2.56`) | **`+46.6%` tok/s, `-30.1%` J/tok** |
| `IFEval` | `297.3 tok/s` / `17.5 ms` / `0.98 J/tok` (`bs=6`, `491/541`) | **`416.9 tok/s` / `16.2 ms` / `0.707 J/tok`** (`bs=8`, `541/541`) | `49.5%` (`2.48`) | **`+40.2%` tok/s, `-27.9%` J/tok** |
| `AIME 2025 + AIME 2026` | `233.0 tok/s` / `17.5 ms` / `1.21 J/tok` (`bs=6`, `30/60`) | **`276.0 tok/s` / `5.77 ms` / `1.07 J/tok`** (`bs=3`, `60/60`) | `47.8%` (`2.43`) | **`+18.5%` tok/s** at `bs=3` vs `bs=6` |
| `GPQA Diamond + LiveCodeBench v6` | `241.1 tok/s` / `17.5 ms` / `1.18 J/tok` (`bs=4`, `175/373`) | **`244.0 tok/s` / `10.4 ms` / `1.20 J/tok`** (`bs=3`, `373/373`) | `42.8%` (`2.29`) | **`-40.7%` median TPOT** at `bs=3` |
| `RealWorldQA` | `380.1 tok/s` / `17.5 ms` / `0.78 J/tok` (`bs=8`, `725/765`) | **`373.3 tok/s` / `10.7 ms` / `0.795 J/tok`** (`bs=8`, `765/765`) | `49.2%` (`2.48`) | `-1.8%` tok/s, **`-38.8%` median TPOT** |
| `IFBench` | **`445.7 tok/s`** / `17.8 ms` / **`0.664 J/tok`** (`bs=10`, `250/300`) | `364.0 tok/s` / `15.8 ms` / `0.814 J/tok` (`bs=5`, `300/300`) | `46.9%` (`2.41`) | Disable MTP for `>= 8–10` short-prompt batch |

- **Fixed-768-Token `xhigh` Concurrency Scaling (this checkpoint)**: `bs=1`: `147.01 tok/s` (`TPOT 6.55 ms`, `50.71%` MTP-3 acceptance, `2.12 J/tok`) · `bs=4`: `305.92 tok/s` (`TPOT 11.26 ms`, `37.32%`, `1.03 J/tok`) · `bs=8`: `355.58 tok/s` (`TPOT 11.67 ms`, `36.74%`, `0.872 J/tok`).
- **2,725-Evaluation Run Hardware Energy (`17.02` active hours, `17,458,319` generated tokens)**: Mean `285.0 tok/s`, GPU energy `4.997 kWh` (`1.030 J/tok`).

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

- **Notes**: (1) Keep `MTP-3` for `1–6` interactive/agent streams or long context; remove `--speculative-config` only for `>= 8–10` concurrent short-prompt offline batch jobs. (2) Omit `tools` or pass `tool_choice="none"` on documentation-only turns (`vLLM` [#57541](https://github.com/vllm-project/vllm/issues/57541)).
- **Provenance, License & Contact**: Checksums in [`SHA256SUMS`](SHA256SUMS) · Lineage in [`DERIVATION.txt`](DERIVATION.txt). Weights inherit **[Qwen Community License 1.0](LICENSE)**; companion tooling/configs at [`walle2077/qwen38-flash-quant`](https://github.com/walle2077/qwen38-flash-quant) are under **Apache-2.0** · Contact: [hel978961@gmail.com](mailto:hel978961@gmail.com).
