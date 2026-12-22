# qwen38-flash-quant

[![Code License: Apache-2.0](https://img.shields.io/badge/Code-Apache--2.0-blue.svg)](LICENSE)
[![Weights License: Qwen Community 1.0](https://img.shields.io/badge/Weights-Qwen%20Community%201.0-green.svg)](releases/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4/LICENSE)
[![Engine: vLLM v0.35.0](https://img.shields.io/badge/vLLM-v0.35.0-orange.svg)](deploy/)

[English](README.md) | **简体中文**

面向 [`Intel/Qwen3.8-Flash-Next-W4A16-AutoRound`](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound)（`vLLM v0.35.0`）的权重量化导出脚本、按需过滤硬链接组装工具、Docker Compose 配置与 `2,725` 题次逐题配对评测工具。模块字节分布、文献核查与 `vLLM` 键名映射说明见 [`docs/quantization_rationale_and_pitfalls.md`](docs/quantization_rationale_and_pitfalls.md)。

## 两套增量权重与显卡门槛

在单张 80 GB 显卡（开启 ECC 后实测 CUDA 可用显存上限 `79.25 GiB`）上，直接加载 [`Intel/Qwen3.8-Flash-Next-W4A16-AutoRound`](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound)（提交 `4c67bf686b7f7fd386bae6b07ab59e8ff1d5b897`）并同时启用视觉编码器、`128K` 上下文、`float32` `GatedDeltaNet` 循环状态与 `4.86 GiB` 16 位 `MTP-3` 草稿权重，权重占用 `73.70 GiB`、运行时开销占 `4.35 GiB`、128K GPU 键值缓存需 `7.10 GiB`（总需求 `85.15 GiB`，超出 `79.25 GiB` 上限 `5.90 GiB`）；启用最低 `5 GiB` PCIe UVA 专家卸载后，`vllm bench serve` `len8k`（`8` 并发）吞吐会从 `150.8` 降至 `55.7 tok/s`。

| 适用显卡与部署条件 | 增量权重仓库 | 相对 `Intel` W4A16 上游的权重量化方案 | 显卡权重占用变化 |
|---|---|---|---|
| **94–96 GB 显卡**（`128K` 多模态）或 **80 GB 显卡**（`64K` 纯文本） | [`Qwen3.8-Flash-Next-W4A16-AutoRound-MTP-INT4-MSE`](releases/Qwen3.8-Flash-Next-W4A16-AutoRound-MTP-INT4-MSE/README_zh.md)（[HF](https://huggingface.co/nh567/Qwen3.8-Flash-Next-W4A16-AutoRound-MTP-INT4-MSE) · [ModelScope](https://modelscope.cn/models/QoHpKY/Qwen3.8-Flash-Next-W4A16-AutoRound-MTP-INT4-MSE)） | 对 `512` 个 `MTP-3` 草稿路由专家做 `[-8, +7]` 范围内的 25 点均方误差裁剪 4 位对称量化（`W4A16`，`group_size=128`），主干 48 层权重保持不变 | **`-3.47 GiB`**（`model_extra_tensors.safetensors` 从 `4.86` 降至 `1.39 GiB`） |
| **80 GB 显卡**（`128K` 多模态 + `float32` 循环状态 + `MTP-3`） | [`Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4`](releases/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4/README_zh.md)（[HF](https://huggingface.co/nh567/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4) · [ModelScope](https://modelscope.cn/models/QoHpKY/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4)） | 合并上述 4 位 `MTP-3` 权重，并用 `256` 条公开训练集多模态样本校准量化 `36` 层 `GatedDeltaNet` 与 `12` 层 `QSA`（`bfloat16` 比例尺 Cholesky GPTQ `W8A16`，`group_size=128`） | **合计 `-5.90 GiB`**（加载后 `67.80 GiB`，`0 GiB` 专家卸载） |

## 51.2B N-gram 嵌入表的四档主机内存配置

文件 `model-00016-of-00017.safetensors` 单独存放第 2 层的 `51.20B` N-gram 嵌入表（`per_layer_embeddings`，16 位下为 `95.37 GiB`）。下表 4 档配置均在统一条件下实测（单张 A100 80GB PCIe、原生 `vLLM v0.35.0`、`GDN8Calib-FP32-MTPW4`、`128K` 多模态、4 位 `MTP-3`、`float32` 循环状态、`0 GiB` 专家卸载；详表见 [`results/ngram_ple_and_runtime/ple_and_runtime_summary.json`](results/ngram_ple_and_runtime/ple_and_runtime_summary.json)）：

| 适用主机内存与 N-gram 嵌入表加载方式 | N-gram 表体积（主机键值缓存） | 容器实测内存 | GPU 键值词元数 | `768` 词元 `xhigh` `bs=1` / `bs=8` | `80K` 困惑度（`191,902` 词元，Top-1） | `306` 题配对准确率（McNemar `p`）§ |
|---|---|---|---|---|---|---|
| **≥ 262 GiB 内存**（推荐 320–384 GiB）：默认 16 位常驻内存（`cpu_offload`） | `95.37 GiB`（`128 GiB`） | `266.6 GiB` | `135,971` | `136.5` / `349.5 tok/s` | `3.51009`（基线） | `258/306`（84.31%，基线） |
| **192–256 GiB 内存**：本地导出 `FP8` 嵌入表（信噪比 `31.56 dB`） | `47.68 GiB`（`64 GiB`） | **`170.2 GiB`** | `139,646` | **`150.0`** / **`367.4 tok/s`** | **`3.51167`**（`+0.045%`，`96.18%`） | `251/306`（82.03%，`p=0.31`） |
| **128 GiB 内存（无本地高速 NVMe）**：本地导出 `NVFP4` 嵌入表（信噪比 `21.30 dB`） | `26.82 GiB`（`32 GiB`） | **`93.5 GiB`** | `140,871` | `145.1` / `365.8 tok/s` | `3.52623`（`+0.46%`，`95.31%`） | `256/306`（83.66%，`p=0.84`） |
| **64–96 GiB 内存 + NVMe**：16 位留存固态盘按需读取（`disk_offload` + `lazy`） | `95.37 GiB` 存固态盘（`32 GiB`） | **`40.9 GiB`** | **`143,321`** | `131.7` / `340.1 tok/s`（清空页缓存实测） | `3.51009`（权重逐位未改） | `258/306`（84.31%，权重逐位未改） |

*§单遍 `pass@1` 逐题配对，含 `medium` 档 `BFCL v4 Live`（`76`）、`IFBench`（`50`）、`GPQA Diamond`（`40`）、`LiveCodeBench v6`（`40`）、`AIME 2026`（`30`）与 `xhigh` 档 `RULER 32K/64K/112K`（`36`）、`LongBench-v2 short`（`30`）、`Video MP4 Temporal`（`4`）。`FP8` 嵌入表与本地 NUMA 主机 KV 配置参考 [`Qwen/Qwen3.8-Flash-Next-FP8`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next-FP8)、`llm-compressor#3469` 及 `vLLM` 官方 CPU KV 卸载文档。*

## 逐题配对精度评测（`128K` 上下文窗口，`0` 截断）

- **8 套官方全集基准（`reasoning_effort="xhigh"`，`2,343` 道独立题目）**：`GDN8Calib-FP32-MTPW4` 答对 **`2,037/2,343 (86.94%)`**，保留 16 位注意力的 `Intel/Qwen3.8-Flash-Next-W4A16-AutoRound` 答对 **`2,036/2,343 (86.90%)`**（差 `+0.04` 个百分点，95% 配对 Wald 置信区间 `[-1.03, +1.12]` 个百分点，精确 McNemar `p = 1.0000`，差异不显著）。
- **全部配对评测（`2,725` 题次 = `2,489` 道 `xhigh` 档题目 + `236` 道 `medium` 档题目）**：`GDN8Calib-FP32-MTPW4` 答对 **`2,353/2,725 (86.35%)`**，上游 `Intel` W4A16 答对 **`2,349/2,725 (86.20%)`**（差 `+0.15` 个百分点，95% 配对 Wald 置信区间 `[-0.91, +1.20]` 个百分点，精确 McNemar `p = 0.8376`，差异不显著）。
- **80K 教师强制对数概率评测（`191,902` 个词元）**：困惑度从 `3.51496` 变为 `3.51009`（`-0.14%`），最大概率词元（top-1 token）一致率为 `96.31%`（`184,826/191,902`）。

| 评测集（题数 `N`） | 推理档位 | `Qwen3.8-Flash-Next` 官方 16 位浮点* | `Intel` W4A16 上游（`128K`） | **`GDN8Calib-FP32-MTPW4`** | McNemar `p` |
|---|---|---:|---:|---:|---:|
| `IFBench`（`300`，严格 / 宽松） | `xhigh` | 81.3% | `223/300` (74.33%) / `244/300` (81.33%) | **`222/300` (74.00%) / `244/300` (81.33%)** | `1.0000` |
| `GPQA Diamond`（`198`） | `xhigh` | 91.7% | `181/198` (91.41%) | **`182/198` (91.92%)** | `1.0000` |
| `LiveCodeBench v6`（`175`） | `xhigh` | 91.9% | `155/175` (88.57%) | **`157/175` (89.71%)** | `0.7266` |
| `RealWorldQA`（`765`） | `xhigh` | 88.5% | `661/765` (86.41%) | **`663/765` (86.67%)** | `0.8877` |
| `MathVision testmini`（`304`，无代码解释器） | `xhigh` | 90.6%† | `264/304` (86.84%) | **`261/304` (85.86%)** | `0.7011` |
| `AIME 2025` / `AIME 2026`（各 `30`） | `xhigh` | — | `30/30` (100.00%) / `30/30` (100.00%) | **`30/30` (100.00%) / `29/30` (96.67%)** | `1.0000` |
| `IFEval`（`541`，严格 / 宽松） | `xhigh` | — | `492/541` (90.94%) / `509/541` (94.09%) | **`493/541` (91.13%) / `505/541` (93.35%)** | `1.0000` |
| `BFCL v4 Live`（`76`） | `xhigh` | — | `58/76` (76.32%) | **`55/76` (72.37%)** | `0.6291` |
| `LongBench-v2`（`30`，`short` 子集） | `xhigh` | — | `16/30` (53.33%) | **`20/30` (66.67%)** | `0.2188` |
| `RULER`（`32K / 64K / 112K`，`36`） | `xhigh` | — | `32/36` (88.89%) | **`33/36` (91.67%)** | `1.0000` |
| `Video MP4 Temporal`（`4`） | `xhigh` | — | `3/4` (75.00%) | **`3/4` (75.00%)** | `1.0000` |
| 5 套基准 `medium` 档配对汇总（`236`）‡ | `medium` | — | `204/236` (86.44%) | **`205/236` (86.86%)** | `1.0000` |

*\*官方 16 位浮点得分引自 [`Qwen/Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) 模型卡（多遍均值 `avg@K`；`—` 为未公布）。两列 W4A16 均在相同 `EvalScope` 单遍 `pass@1` 设置下逐题配对评测。†官方 `90.6%` 为全量 `MathVision` 无代码解释器得分（启用代码解释器为 `95.7%`）。‡含 `BFCL v4 Live`（`62/76` 对 `62/76`）、`IFBench` 严格口径（`42/50` 对 `41/50`）、`GPQA Diamond`（`35/40` 对 `37/40`）、`LiveCodeBench`（`39/40` 对 `39/40`）与 `AIME 2026`（`27/30` 对 `25/30`）；分项数据见 [`results/paired_2725_eval/full_paired_eval_and_telemetry.json`](results/paired_2725_eval/full_paired_eval_and_telemetry.json)。*

## 严格同并发下的吞吐、TPOT 与 GPU 能耗实测

**实测硬件与运行配置**：`1 × NVIDIA A100-PCIE-80GB`（NVML 硬件累积能耗）、双路 Xeon 8358P（绑定本地 NUMA 内存，`95.37 GiB` 16 位 N-gram 嵌入表驻留主机锁页内存 + `128 GiB` 主机键值缓存）、原生 `vLLM v0.35.0`、`128K` 多模态开启、`--mamba-ssm-cache-dtype float32`、`0 GiB` 专家卸载、`reasoning_effort="xhigh"`。下表每一行均采用**完全相同的客户端并发 `bs` 与相同提示词**实测（完整 JSON 见 [`results/ngram_ple_and_runtime/matched_concurrency_ab_summary.json`](results/ngram_ple_and_runtime/matched_concurrency_ab_summary.json)）：

| 负载与相同并发（`reasoning_effort="xhigh"`） | `Intel` W4A16（无 MTP：`tok/s` · `TPOT` · `J/tok`） | **`GDN8Calib-FP32-MTPW4`（4 位 MTP-3：`tok/s` · `TPOT` · `J/tok`）** | 同并发变化（吞吐 / TPOT / 能耗） |
|---|---|---|---|
| `RULER`（`32K / 64K / 112K`，`bs=1`，`36` 题）¶ | `71.7 tok/s` · `—` · `—`（耗时 `73.8 min`） | **`140.2 tok/s` · `—` · `2.03 J/tok`**（耗时 `33.5 min`） | **`+95.5%` / `—` / `—`** |
| `IFBench` 真实题（`bs=1`，上限 `1024` 词元） | `78.7` · `12.55 ms` · `3.32 J/tok` | **`138.7` · `7.07 ms` · `2.06 J/tok`** | **`+76.2%` / `-43.7%` / `-38.0%`** |
| `STEM` 推理（`bs=1`，上限 `768` 词元） | `78.3` · `12.54 ms` · `2.93 J/tok` | **`124.5` · `7.99 ms` · `1.91 J/tok`** | **`+59.1%` / `-36.3%` / `-34.7%`** |
| `STEM` 推理（`bs=2`，上限 `768` 词元） | `132.9` · `13.87 ms` · `1.78 J/tok` | **`207.7` · `8.56 ms` · `1.25 J/tok`** | **`+56.3%` / `-38.3%` / `-29.4%`** |
| `STEM` 推理（`bs=4`，上限 `768` 词元） | `233.8` · `15.90 ms` · `1.14 J/tok` | **`333.4` · `11.36 ms` · `0.876 J/tok`** | **`+42.6%` / `-28.6%` / `-22.9%`** |
| `IFBench` 真实题（`bs=4`，上限 `1024` 词元） | `247.1` · `15.89 ms` · `1.16 J/tok` | **`335.8` · `10.55 ms` · `0.883 J/tok`** | **`+35.9%` / `-33.6%` / `-24.1%`** |
| `STEM` 推理（`bs=6`，上限 `768` 词元） | `332.1` · `17.65 ms` · `0.894 J/tok` | **`423.1` · `13.32 ms` · `0.690 J/tok`** | **`+27.4%` / `-24.5%` / `-22.8%`** |
| `IFBench` 真实题（`bs=8`，上限 `1024` 词元） | `372.4` · `19.67 ms` · `0.770 J/tok` | **`404.0` · `12.48 ms` · `0.729 J/tok`** | **`+8.5%` / `-36.6%` / `-5.3%`** |
| `RealWorldQA` 多模态（`bs=8`，`765` 题） | `380.1` · `17.5 ms` · `0.778 J/tok` | `373.3` · **`10.7 ms`** · `0.795 J/tok` | `-1.8%` / **`-38.8%`** / `+2.2%` |
| `STEM` 推理（`bs=8`，上限 `768` 词元） | `410.2` · `19.08 ms` · `0.726 J/tok` | `394.7` · **`13.66 ms`** · `0.737 J/tok` | `-3.8%` / **`-28.4%`** / `+1.4%` |
| `IFBench` 真实题（`bs=10`，上限 `1024` 词元）‖ | `444.1` · `20.25 ms` · `0.670 J/tok` | `424.5` · **`12.48 ms`** · `0.696 J/tok` | `-4.4%` / **`-38.4%`** / `+3.8%` |
| `STEM` 推理（`bs=10`，上限 `768` 词元）‖ | `481.5` · `20.34 ms` · `0.623 J/tok` | `384.0` · **`12.90 ms`** · `0.771 J/tok` | `-20.2%` / **`-36.6%`** / `+23.8%` |

*¶`RULER` 独立脚本不输出逐词元 `TPOT`，且对照组运行于 `1 Hz` NVML 采集接入前。‖`bs=10` 下无 MTP 的 `Intel` 启用 `--max-num-seqs 16`（10 路全并发），4 位 `MTP-3` 受 80 GB 显存限制为 `--max-num-seqs 8`（2 路短排队）。`2,725` 题次全程芯片级能耗（`17.02` 活跃小时，生成 `17,458,319` 个词元）：平均输出吞吐 `285.0 tok/s`，GPU 能耗 `4.997 kWh`（`1.030 J/tok`），双路 Xeon 处理器封装能耗 `4.050 kWh`，DRAM 能耗 `1.079 kWh`。`>= 10` 路离线批处理追求纯总吞吐时建议移除 `--speculative-config`；在 80 GB 显存下开启 `num_speculative_tokens_per_batch_size` 动态步数表会使吞吐下降 `45.9%–56.1%`，因此默认保持静态 `MTP-3`。*

## 快速开始

```bash
uv sync --locked && uv run --locked pytest -q

# 1. 按需过滤下载上游未改动权重文件（节省 78.4 GiB 下载流量）并用硬链接组装模型目录
uv run --locked python src/qwen38_quant/assemble_overlay.py --download --preset gdn8calib-mtpw4 \
  --base-dir /models/qwen38-base --delta-dir /models/qwen38-delta \
  --output-dir /models/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4

# 2. 可选：将 N-gram 嵌入表文件（model-00016-of-00017.safetensors）转换为 FP8（47.68 GiB，约 2 分钟）或 NVFP4（26.82 GiB，约 4 分钟）
uv run --locked --extra quant python src/qwen38_quant/quantize_ngram_ple.py \
  --source-dir /models/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4 --output-dir /models/ple-fp8 --format fp8 --patch-overlay-dir /models/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4

# 3. 启动 80GB 128K 多模态容器（41 GiB NVMe 按需读取或 94 GiB NVFP4 环境变量预设见 compose 文件头部注释）
export QWEN38_MODEL_DIR=/models/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4 QWEN38_NUMA_MEM_NODE=1
docker compose -f deploy/compose.a100_80gb_128k_mm_gdn8calib_mtpw4.yaml up --no-start
docker update --cpuset-mems "$QWEN38_NUMA_MEM_NODE" qwen38-vllm && docker start qwen38-vllm
```

- **目录与许可协议**：`src/qwen38_quant/` · `deploy/` · `eval/` · `releases/` · `results/`。代码采用 [Apache-2.0](LICENSE) 许可，量化衍生权重遵循 [Qwen Community License 1.0](releases/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4/LICENSE)；联系邮箱：[hel978961@gmail.com](mailto:hel978961@gmail.com)。
