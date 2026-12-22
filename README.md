# qwen38-flash-quant

[![Code License: Apache-2.0](https://img.shields.io/badge/Code-Apache--2.0-blue.svg)](LICENSE)
[![Weights License: Qwen Community 1.0](https://img.shields.io/badge/Weights-Qwen%20Community%201.0-green.svg)](releases/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4/LICENSE)
[![Engine: vLLM v0.35.0](https://img.shields.io/badge/vLLM-v0.35.0-orange.svg)](deploy/)

**English** | [简体中文](README_zh.md)

Quantization tools, Docker deployment templates, and 2,725-evaluation paired benchmarks for [`Intel/Qwen3.8-Flash-Next-W4A16-AutoRound`](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound) on `vLLM v0.35.0`. Design proofs and runtime pitfalls are documented in [`docs/quantization_rationale_and_pitfalls.md`](docs/quantization_rationale_and_pitfalls.md).

## Released Weight Deltas

Both releases overlay on [`Intel/Qwen3.8-Flash-Next-W4A16-AutoRound`](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound) (`revision 4c67bf686b7f7fd386bae6b07ab59e8ff1d5b897`) and assume CPU N-gram offload (`95.37 GiB`) + `128 GiB` host CPU KV offload (`>= 262 GiB` active host RAM; `320–384 GiB` recommended, or scale down `--kv-offloading-size`).

| Target GPU & Context | Weight Delta | What Changed | VRAM Saved |
|---|---|---|---:|
| **94–96 GB GPU** (`128K` multimodal) or **80 GB GPU** (`64K` text) | [`Qwen3.8-Flash-Next-W4A16-AutoRound-MTP-INT4-MSE`](releases/Qwen3.8-Flash-Next-W4A16-AutoRound-MTP-INT4-MSE/README.md) ([HF](https://huggingface.co/nh567/Qwen3.8-Flash-Next-W4A16-AutoRound-MTP-INT4-MSE) · [ModelScope](https://modelscope.cn/models/QoHpKY/Qwen3.8-Flash-Next-W4A16-AutoRound-MTP-INT4-MSE)) | 25-pt `[-8,+7]` MSE `W4A16 g128` on `512` `MTP-3` draft experts; target weights untouched | **`-3.47 GiB`** (`4.86 → 1.39 GiB` sidecar) |
| **Single 80 GB GPU** (`128K` multimodal + `FP32` GDN state + `MTP-3`) | [`Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4`](releases/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4/README.md) ([HF](https://huggingface.co/nh567/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4) · [ModelScope](https://modelscope.cn/models/QoHpKY/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4)) | Adds 256-sample calibrated `BF16`-scale GPTQ `W8A16 g128` on `36` `GatedDeltaNet` + `12` `QSA` layers | **`-5.90 GiB` total** (`67.80 GiB` loaded, `0` offload) |

## Accuracy (`128K` Full Window, `0` Truncations)

- **8 Official `xhigh` Suites (`2,343` items)**: **`2,037/2,343 (86.94%)`** vs untouched-attention `Intel` W4A16 **`2,036/2,343 (86.90%)`** (`+0.04 pp`, 95% Wald CI `[-1.03, +1.12] pp`, exact McNemar `p = 1.0000`).
- **All Paired Evaluations (`2,725` items, incl. `medium` tier)**: **`2,353/2,725 (86.35%)`** vs **`2,349/2,725 (86.20%)`** (`+0.15 pp`, 95% Wald CI `[-0.91, +1.20] pp`, exact McNemar `p = 0.8376`).
- **80K Teacher-Forced PPL (`191,902` tokens)**: `3.51496 → 3.51009` (`-0.14%`), top-1 agreement `96.31%` (`184,826/191,902`).

| Benchmark (`xhigh`, `N`) | `Qwen3.8-Flash-Next` Official BF16* | `Intel` W4A16 (`128K`) | **`GDN8Calib-FP32-MTPW4` (Ours)** | McNemar `p` |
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

*\*Official BF16 scores are from [`Qwen/Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) (multi-trial official harness; `—` = unpublished). Both W4A16 columns run single-pass under identical `EvalScope` settings. †Official `90.6%` is on full `MathVision` without Code Interpreter (`95.7%` with CI). Full per-suite breakdowns and token counts: [`results/stage5_final/full_paired_eval_and_telemetry.json`](results/stage5_final/full_paired_eval_and_telemetry.json).*

## Single-A100-80GB Throughput & GPU Energy (`vLLM v0.35.0`)

On an 80 GB A100, `Intel` W4A16 cannot load `128K` multimodal + BF16 `MTP-3` at `0` offload (`5 GiB` UVA offload drops `len8k_c8` from `150.8 → 55.7 tok/s`). Freeing `5.90 GiB` enables `0`-offload 4-bit `MTP-3` with local NUMA pinning:

| Workload (Same A100 80GB PCIe) | `Intel` 128K (No MTP, `0` Offload) | **`GDN8Calib-FP32-MTPW4` (4-bit MTP-3, `0` Offload)** | Gain |
|---|---|---|---|
| Single stream (`c=1`) | `75.4 tok/s` (`TPOT 12.6 ms`, `len1k`) | **`147.0 tok/s`** (`TPOT 6.55 ms`, 768-tok `xhigh`, `2.12 J/tok`) | **`1.95×` tok/s** |
| Controlled batch (`c=4` / `c=8`) | `150.8 tok/s` (`c=8`, `len8k`) | **`305.9 tok/s`** (`c=4`, `1.03 J/tok`) / **`355.6 tok/s`** (`c=8`, `0.872 J/tok`) | `0` PCIe offload |
| `RULER 32K–112K` (`c=1`, `36/36`) | `71.7 tok/s` (`73.8 min`) | **`140.2 tok/s`** (`33.5 min`, `2.03 J/tok`) | **`+95.5%` tok/s** |
| `MathVision` (`304/304`) | `285.5 tok/s` / `17.5 ms` / `1.02 J/tok` (`bs=5`) | **`418.5 tok/s` / `8.59 ms` / `0.710 J/tok`** (`bs=6`) | **`+46.6%` tok/s, `-30.1%` J/tok** |
| `IFEval` (`xhigh`) | `297.3 tok/s` / `17.5 ms` / `0.98 J/tok` (`bs=6`) | **`416.9 tok/s` / `16.2 ms` / `0.707 J/tok`** (`bs=8`) | **`+40.2%` tok/s, `-27.9%` J/tok** |
| `RealWorldQA` (matched `bs=8`) | `380.1 tok/s` / `17.5 ms` / `0.78 J/tok` | **`373.3 tok/s` / `10.7 ms` / `0.795 J/tok`** | **`-38.8%` TPOT** |
| `IFBench` (high-`bs` No-MTP vs `bs=5`) | **`445.7 tok/s`** / `17.8 ms` / **`0.664 J/tok`** (`bs=10`) | `364.0 tok/s` / `15.8 ms` / `0.814 J/tok` (`bs=5`) | Disable MTP for `>=8–10` short-prompt batch |

## Quick Start

```bash
uv sync --locked && uv run --locked pytest -q

# Option A: Regenerate 1.39 GiB 4-bit MTP-3 delta from Intel base (~15 s on 1 GPU)
uv run --locked --extra quant python src/qwen38_quant/quantize_mtp_mse_w4a16.py \
  --source-dir /models/Qwen3.8-Flash-Next-W4A16-AutoRound \
  --delta-dir /models/qwen38-mtp-int4-mse-delta \
  --overlay-dir /models/qwen38-w4a16-mtpmse

# Option B: Serve assembled 80GB 128K multimodal checkpoint (binds 127.0.0.1:6004; pre-bind local NUMA)
export QWEN38_MODEL_DIR=/models/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4
export QWEN38_NUMA_MEM_NODE=1
docker compose -f deploy/compose.a100_80gb_128k_mm_gdn8calib_mtpw4.yaml up --no-start
docker update --cpuset-mems "$QWEN38_NUMA_MEM_NODE" qwen38-vllm
docker start qwen38-vllm
```

- **Repository Layout**: `src/qwen38_quant/` (MSE MTP-4 & BF16-scale GPTQ W8 exporters) · `deploy/` (A100 80GB & H20/H100-NVL Compose files) · `eval/` (80K logprob, 570K KV-eviction gate, 1Hz telemetry & McNemar scripts) · `releases/` (model cards, `SHA256SUMS`, uploader) · `results/` (benchmark JSONs).
- **Operational Notes**: (1) Assemble overlays with hardlinks (`ln -f`), not external symlinks, and bind NUMA before `docker start`; (2) turn off `--speculative-config` only for `>=8–10` concurrent short-prompt batch jobs; (3) omit `tools` or set `tool_choice="none"` on documentation-only turns (`vLLM` [#57541](https://github.com/vllm-project/vllm/issues/57541)).

## License

Code and scripts: [Apache-2.0](LICENSE). Quantized weight derivatives: [Qwen Community License 1.0](releases/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4/LICENSE).
