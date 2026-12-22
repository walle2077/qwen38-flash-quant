# qwen38-flash-quant

[![Code License: Apache-2.0](https://img.shields.io/badge/Code-Apache--2.0-blue.svg)](LICENSE)
[![Weights License: Qwen Community 1.0](https://img.shields.io/badge/Weights-Qwen%20Community%201.0-green.svg)](releases/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4/LICENSE)
[![Engine: vLLM v0.35.0](https://img.shields.io/badge/vLLM-v0.35.0-orange.svg)](deploy/)

**English** | [简体中文](README_zh.md)

Quantization exporters, Docker Compose configurations, and 2,725-evaluation paired benchmarks for [`Intel/Qwen3.8-Flash-Next-W4A16-AutoRound`](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound) on `vLLM v0.35.0`. Byte-level module breakdown, literature verification, and `vLLM` key-mapping notes are in [`docs/quantization_rationale_and_pitfalls.md`](docs/quantization_rationale_and_pitfalls.md).

## Released Weight Deltas

On a single 80 GB GPU, loading [`Intel/Qwen3.8-Flash-Next-W4A16-AutoRound`](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound) (`revision 4c67bf686b7f7fd386bae6b07ab59e8ff1d5b897`) with the vision encoder, `128K` context, `float32` `GatedDeltaNet` recurrent state, and the `4.86 GiB` BF16 `MTP-3` draft checkpoint consumes `~74.5 GiB` before KV cache allocation (forcing `>= 5 GiB` PCIe UVA expert offload, which cuts `vllm bench serve` `len8k` `c=8` throughput from `150.8` to `55.7 tok/s`).

Both delta releases below keep the `95.37 GiB` N-gram embedding table in host CPU RAM and assume `--kv-offloading-size 128` (`>= 262 GiB` active host RAM; `320–384 GiB` recommended, or reduce `--kv-offloading-size` proportionally).

| Target GPU & Serving Condition | Weight Delta Repository | Quantization Scheme Relative to `Intel` W4A16 | GPU Weight Memory |
|---|---|---|---:|
| **94–96 GB GPU** (`128K` multimodal) or **80 GB GPU** (`64K` text-only) | [`Qwen3.8-Flash-Next-W4A16-AutoRound-MTP-INT4-MSE`](releases/Qwen3.8-Flash-Next-W4A16-AutoRound-MTP-INT4-MSE/README.md) ([HF](https://huggingface.co/nh567/Qwen3.8-Flash-Next-W4A16-AutoRound-MTP-INT4-MSE) · [ModelScope](https://modelscope.cn/models/QoHpKY/Qwen3.8-Flash-Next-W4A16-AutoRound-MTP-INT4-MSE)) | 25-point `[-8, +7]` MSE symmetric `W4A16` (`group_size=128`) on `512` `MTP-3` draft experts; target model weights unchanged | **`-3.47 GiB`** (`model_extra_tensors.safetensors` `4.86 → 1.39 GiB`) |
| **Single 80 GB GPU** (`128K` multimodal + `float32` GDN state + `MTP-3`) | [`Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4`](releases/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4/README.md) ([HF](https://huggingface.co/nh567/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4) · [ModelScope](https://modelscope.cn/models/QoHpKY/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4)) | Combines the 4-bit `MTP-3` delta with 256-sample activation-calibrated `bfloat16`-scale Cholesky GPTQ `W8A16` (`group_size=128`) across `36` `GatedDeltaNet` + `12` `QSA` layers | **`-5.90 GiB` total** (`67.80 GiB` loaded, `0 GiB` expert offload) |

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

*\*Official BF16 scores are from [`Qwen/Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) (official multi-trial harness; `—` = unpublished on that model card). Both W4A16 columns are single-pass paired runs under identical `EvalScope` settings. †Official `90.6%` is on the full `MathVision` set without Code Interpreter (`95.7%` with Code Interpreter). ‡Comprises `BFCL v4 Live` (`62/76` vs `62/76`), `IFBench` strict (`42/50` vs `41/50`), `GPQA Diamond` (`35/40` vs `37/40`), `LiveCodeBench v6` (`39/40` vs `39/40`), and `AIME 2026` (`27/30` vs `25/30`). Full metrics: [`results/stage5_final/full_paired_eval_and_telemetry.json`](results/stage5_final/full_paired_eval_and_telemetry.json).*

## Single-A100-80GB Throughput & GPU Energy (`vLLM v0.35.0`)

Paired benchmark runs below compare `Intel/Qwen3.8-Flash-Next-W4A16-AutoRound` (`128K` multimodal, no MTP, `0 GiB` offload) against `GDN8Calib-FP32-MTPW4` (`128K` multimodal, 4-bit `MTP-3`, `0 GiB` offload, local NUMA memory binding) on the same NVIDIA A100 80GB PCIe under **`reasoning_effort="xhigh"`**:

| Benchmark (`reasoning_effort="xhigh"`) | `Intel` W4A16 (No MTP, `bs`, items) | **`GDN8Calib-FP32-MTPW4` (4-bit MTP-3, `bs`, items)** | Observed Deployment Difference |
|---|---|---|---|
| `RULER` (`32K / 64K / 112K`) | `71.7 tok/s` (`bs=1`, `36/36`, `73.8 min`) | **`140.2 tok/s`** (`bs=1`, `36/36`, `33.5 min`, `2.03 J/tok`) | **`+95.5%` tok/s** at matched `bs=1` |
| `MathVision testmini` | `285.5 tok/s` / `TPOT 17.5 ms` / `1.02 J/tok` (`bs=5`, `304/304`) | **`418.5 tok/s` / `TPOT 8.59 ms` / `0.710 J/tok`** (`bs=6`, `304/304`) | **`+46.6%` tok/s, `-30.1%` J/tok** |
| `IFEval` | `297.3 tok/s` / `TPOT 17.5 ms` / `0.98 J/tok` (`bs=6`, `491/541`) | **`416.9 tok/s` / `TPOT 16.2 ms` / `0.707 J/tok`** (`bs=8`, `541/541`) | **`+40.2%` tok/s, `-27.9%` J/tok** |
| `AIME 2025 + AIME 2026` | `233.0 tok/s` / `TPOT 17.5 ms` / `1.21 J/tok` (`bs=6`, `30/60`) | **`276.0 tok/s` / `TPOT 5.77 ms` / `1.07 J/tok`** (`bs=3`, `60/60`) | **`+18.5%` tok/s** at `bs=3` vs `bs=6` |
| `GPQA Diamond + LiveCodeBench v6` | `241.1 tok/s` / `TPOT 17.5 ms` / `1.18 J/tok` (`bs=4`, `175/373`) | **`244.0 tok/s` / `TPOT 10.4 ms` / `1.20 J/tok`** (`bs=3`, `373/373`) | **`-40.7%` median TPOT** at `bs=3` |
| `RealWorldQA` | `380.1 tok/s` / `TPOT 17.5 ms` / `0.78 J/tok` (`bs=8`, `725/765`) | **`373.3 tok/s` / `TPOT 10.7 ms` / `0.795 J/tok`** (`bs=8`, `765/765`) | `-1.8%` tok/s, **`-38.8%` median TPOT** |
| `IFBench` | **`445.7 tok/s`** / `TPOT 17.8 ms` / **`0.664 J/tok`** (`bs=10`, `250/300`) | `364.0 tok/s` / `TPOT 15.8 ms` / `0.814 J/tok` (`bs=5`, `300/300`) | Disable MTP for `>= 8–10` short-prompt batch |

- **Fixed-768-Token `xhigh` Concurrency Scaling on `GDN8Calib-FP32-MTPW4`**: `bs=1` reaches `147.01 tok/s` (`TPOT 6.55 ms`, `50.71%` MTP-3 acceptance, `2.12 J/tok`); `bs=4` reaches `305.92 tok/s` (`TPOT 11.26 ms`, `1.03 J/tok`); `bs=8` reaches `355.58 tok/s` (`TPOT 11.67 ms`, `0.872 J/tok`).
- **Total Hardware Energy Across the 2,725-Evaluation Run (`17.02` active hours, `17,458,319` generated tokens)**: Mean `285.0 tok/s`, `4.997 kWh` GPU (`1.030 J/tok`), `4.050 kWh` dual-socket Xeon CPU package, `1.079 kWh` DRAM.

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

- **Layout**: `src/qwen38_quant/` (MSE MTP-4 & BF16-scale GPTQ W8 exporters) · `deploy/` (A100 80GB & H20/H100-NVL Compose files) · `eval/` (80K logprob, 570K KV-eviction check, 1Hz telemetry & McNemar scripts) · `releases/` (bilingual model cards, `SHA256SUMS`, uploader) · `results/` (benchmark JSONs).
- **Deployment Notes**: (1) Assemble overlays with hardlinks (`ln -f`), not external symlinks, and bind NUMA memory before `docker start`; (2) disable `--speculative-config` only for `>= 8–10` concurrent short-prompt offline batch jobs; (3) omit `tools` or pass `tool_choice="none"` on documentation-only turns (`vLLM` [#57541](https://github.com/vllm-project/vllm/issues/57541)).

## License & Contact

Code and scripts: [Apache-2.0](LICENSE). Quantized weight derivatives: [Qwen Community License 1.0](releases/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4/LICENSE). Contact: [hel978961@gmail.com](mailto:hel978961@gmail.com).
