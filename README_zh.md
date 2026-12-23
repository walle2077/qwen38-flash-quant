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

| 适用主机内存 | 51.2B N-gram 嵌入表加载方式 | 嵌入表 + 主机 KV | 容器内存 | GPU KV 词元 | `bs=1` (`tok/s`) | `bs=8` (`tok/s`) | `80K` 困惑度 (`Δ`) | `306` 题准确率§ | McNemar `p` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **≥ 262 GiB**（推荐 320–384，2,725 题主表） | 默认 16 位常驻内存（`cpu_offload`） | `95.4 + 128 GiB` | `266.6 GiB` | `135,971` | `136.5` | `349.5` | `3.5101`（基线） | `84.31%` | 基线 |
| **≥ 192 GiB**（嵌入表内存减半 / 扩主机 KV） | 可选预转换 / 本地导出 `FP8`（信噪比 `31.56 dB`） | `47.7 + 64 GiB` | **`170.2 GiB`** | `139,646` | `150.0` | `367.4` | `3.5117`（`+0.04%`） | `82.03%` | `0.3105` |
| **128 GiB**（无高速 NVMe） | 本地导出 `NVFP4`（信噪比 `21.30 dB`） | `26.8 + 32 GiB` | **`93.5 GiB`** | `140,871` | `145.1` | `365.8` | `3.5262`（`+0.46%`） | `83.66%` | `0.8450` |
| **64–96 GiB** + NVMe | 16 位留存固态盘（`disk_offload` + `lazy`） | `95.4 SSD + 32 GiB` | **`40.9 GiB`** | **`143,321`** | `131.7`¶ | `340.1`¶ | `3.5101`（`0.00%`） | `84.31%` | 权重未改 |

*§吞吐列按并发数从 16 条预设数理与编程提示词（`BENCH_PROMPTS_16`，见 [`eval/run_ple_and_runtime_matrix.py`](eval/run_ple_and_runtime_matrix.py)）中取前 `bs` 条执行合成解码压测（`max_tokens=768`，`xhigh` 档；`bs=1` 为单条请求）。`FP8` 与 16 位配置的单步解码耗时基本持平（`bs=1` 为 `16.49` 对 `16.48 ms/步`，`bs=8` 为 `25.98` 对 `25.58 ms/步`）；表内 `FP8` 与 `NVFP4` 标称吞吐偏高源于单轮少数请求下的 `MTP-3` 接受率波动（`bs=1` 为 `54.2%` 对 `45.4%`），在接受率稳定于 `90%–91%` 的 20 题短提示词 `medium` 档中，`FP8` 在 `bs=8` 下为 `619.9` 对 `635.7 tok/s`。¶固态盘按需读取在调用 `POSIX_FADV_DONTNEED` 清空页缓存后测得。`80K` 困惑度覆盖 `191,902` 个词元（`FP8` / `NVFP4` 的 top-1 一致率为 `96.18%` / `95.31%`）。`306` 题单遍 `pass@1` 逐题配对含 `medium` 档 `BFCL v4 Live`（`76`）、`IFBench`（`50`）、`GPQA Diamond`（`40`）、`LiveCodeBench v6`（`40`）、`AIME 2026`（`30`）与 `xhigh` 档 `RULER 32K/64K/112K`（`36`）、`LongBench-v2 short`（`30`）、`Video MP4 Temporal`（`4`），三组答对题数分别为 `258`、`251` 与 `256` 题。下方 `2,725` 题主评测表基于默认 16 位嵌入表；`optional_ple_fp8/` 由本仓脚本基于上游 `Intel` 16 位分片按 41 点均方误差裁剪导出，沿用 `vLLM` 原生及 [`Qwen/Qwen3.8-Flash-Next-FP8`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next-FP8) 采用的 `F8_E4M3` 加全局比例尺格式（官方版采用无裁剪 `amax / 448`）。结合 `llm-compressor#3469` 与本仓单步耗时数据，压缩嵌入表主要降低主机内存与下载体积，不缩短单步解码耗时。*

## 逐题配对精度评测（`128K` 上下文窗口，`0` 截断）

下表全部准确率列统一采用 **0–100% 百分数口径**（两列 `W4A16` 均在相同 `EvalScope` 单遍 `pass@1` 设置下逐题配对，`N` 为评测题数）：
- **8 套官方全集基准（`xhigh` 档，`N = 2,343`）**：`GDN8Calib-FP32-MTPW4` 为 **`86.94%`**，保留 16 位注意力的 `Intel` W4A16 为 **`86.90%`**（差 `+0.04` 个百分点，95% 配对 Wald 置信区间 `[-1.03, +1.12]` 个百分点，精确 McNemar `p = 1.0000`，差异不显著）。
- **全部配对评测（`N = 2,725`：`2,489` 道 `xhigh` + `236` 道 `medium`）**：`GDN8Calib-FP32-MTPW4` 为 **`86.35%`**，上游 `Intel` W4A16 为 **`86.20%`**（差 `+0.15` 个百分点，95% 配对 Wald 置信区间 `[-0.91, +1.20]` 个百分点，精确 McNemar `p = 0.8376`，差异不显著）。
- **80K 教师强制对数概率评测（`191,902` 个词元）**：困惑度从 `3.5150` 变为 `3.5101`（`-0.14%`），最大概率词元（top-1 token）一致率为 `96.31%`。

| 评测基准 | 推理档位 | 题数 `N` | `Qwen3.8` 官方 BF16* | `Intel` W4A16 | **`GDN8Calib-FP32-MTPW4`** | 差值 (pp) | McNemar `p` |
|---|---|---:|---:|---:|---:|---:|---:|
| `IFBench`（严格） | `xhigh` | `300` | — | `74.33%` | **`74.00%`** | `-0.33` | `1.0000` |
| `IFBench`（宽松） | `xhigh` | `300` | `81.3%` | `81.33%` | **`81.33%`** | `0.00` | — |
| `GPQA Diamond` | `xhigh` | `198` | `91.7%` | `91.41%` | **`91.92%`** | `+0.51` | `1.0000` |
| `LiveCodeBench v6` | `xhigh` | `175` | `91.9%` | `88.57%` | **`89.71%`** | `+1.14` | `0.7266` |
| `RealWorldQA` | `xhigh` | `765` | `88.5%` | `86.41%` | **`86.67%`** | `+0.26` | `0.8877` |
| `MathVision testmini`（无代码解释器） | `xhigh` | `304` | `90.6%`† | `86.84%` | **`85.86%`** | `-0.99` | `0.7011` |
| `AIME 2025` | `xhigh` | `30` | — | `100.00%` | **`100.00%`** | `0.00` | `1.0000` |
| `AIME 2026` | `xhigh` | `30` | — | `100.00%` | **`96.67%`** | `-3.33` | `1.0000` |
| `IFEval`（严格） | `xhigh` | `541` | — | `90.94%` | **`91.13%`** | `+0.18` | `1.0000` |
| `IFEval`（宽松） | `xhigh` | `541` | — | `94.09%` | **`93.35%`** | `-0.74` | — |
| `BFCL v4 Live` | `xhigh` | `76` | — | `76.32%` | **`72.37%`** | `-3.95` | `0.6291` |
| `LongBench-v2`（`short` 子集） | `xhigh` | `30` | — | `53.33%` | **`66.67%`** | `+13.33` | `0.2188` |
| `RULER`（`32K / 64K / 112K`） | `xhigh` | `36` | — | `88.89%` | **`91.67%`** | `+2.78` | `1.0000` |
| `Video MP4 Temporal` | `xhigh` | `4` | — | `75.00%` | **`75.00%`** | `0.00` | `1.0000` |
| 5 套基准 `medium` 档子集‡ | `medium` | `236` | — | `86.44%` | **`86.86%`** | `+0.42` | `1.0000` |
| **8 套官方全集汇总（`xhigh`）** | **`xhigh`** | **`2,343`** | — | **`86.90%`** | **`86.94%`** | **`+0.04`** | **`1.0000`** |
| **全部配对评测汇总** | **汇总** | **`2,725`** | — | **`86.20%`** | **`86.35%`** | **`+0.15`** | **`0.8376`** |

*\*官方 BF16 得分引自 [`Qwen/Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) 模型卡（多遍均值 `avg@K`，保留 1 位小数；`—` 为未公布）。`IFBench` 与 `IFEval` 的主配对 McNemar 检验按严格口径计算。†官方 `90.6%` 为全量 `MathVision` 无代码解释器得分（启用代码解释器为 `95.7%`）。‡`Intel → GDN8Calib`：`BFCL v4 Live` `81.58% → 81.58%`（`N=76`）、`IFBench` 严格口径 `82.00% → 84.00%`（`N=50`）、`GPQA Diamond` `92.50% → 87.50%`（`N=40`）、`LiveCodeBench v6` `97.50% → 97.50%`（`N=40`）、`AIME 2026` `83.33% → 90.00%`（`N=30`）。*

<details>
<summary>展开查看各评测集精确答对题数与 95% 置信区间</summary>

- **8 套官方全集（`N = 2,343`）**：`Intel` 答对 `2,036` 题，`GDN8Calib` 答对 `2,037` 题（95% 置信区间 `[-1.03, +1.12]` 个百分点）。
- **全部配对评测（`N = 2,725`）**：`Intel` 答对 `2,349` 题次，`GDN8Calib` 答对 `2,353` 题次（95% 置信区间 `[-0.91, +1.20]` 个百分点）。
- **分项答对题数（`Intel` 对 `GDN8Calib`）**：`IFBench` 严格 `223` 对 `222`（`300`）、宽松 `244` 对 `244`（`300`）；`GPQA Diamond` `181` 对 `182`（`198`）；`LiveCodeBench v6` `155` 对 `157`（`175`）；`RealWorldQA` `661` 对 `663`（`765`）；`MathVision testmini` `264` 对 `261`（`304`）；`AIME 2025` `30` 对 `30`（`30`）；`AIME 2026` `30` 对 `29`（`30`）；`IFEval` 严格 `492` 对 `493`（`541`）、宽松 `509` 对 `505`（`541`）；`BFCL v4 Live` `58` 对 `55`（`76`）；`LongBench-v2 short` `16` 对 `20`（`30`）；`RULER` `32` 对 `33`（`36`）；`Video MP4` `3` 对 `3`（`4`）；5 套 `medium` 子集 `204` 对 `205`（`236`）。完整数据见 [`results/paired_2725_eval/full_paired_eval_and_telemetry.json`](results/paired_2725_eval/full_paired_eval_and_telemetry.json)。

</details>

## 相同并发下的吞吐、TPOT 与 GPU 能耗实测

**实测硬件与运行配置**：`1 × NVIDIA A100-PCIE-80GB`（NVML 硬件累积能耗）、双路 Xeon 8358P（绑定本地 NUMA 内存，`95.37 GiB` 16 位 N-gram 嵌入表驻留主机锁页内存 + `128 GiB` 主机键值缓存）、原生 `vLLM v0.35.0`、`128K` 多模态开启、`--mamba-ssm-cache-dtype float32`、`0 GiB` 专家卸载、`reasoning_effort="xhigh"`。下表每一行均采用**完全相同的客户端并发 `bs` 与相同提示词**实测（完整 JSON 见 [`results/ngram_ple_and_runtime/matched_concurrency_ab_summary.json`](results/ngram_ple_and_runtime/matched_concurrency_ab_summary.json)）：

| 负载（`xhigh`） | `bs` | `Intel` (`tok/s`) | `GDN8+MTPW4` (`tok/s`) | 吞吐变化 | `Intel` TPOT (`ms`) | `GDN8+MTPW4` TPOT (`ms`) | `Intel` (`J/tok`) | `GDN8+MTPW4` (`J/tok`) | 能耗变化 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `RULER`（`32K–112K`，`N=36`）¶ | `1` | `71.7` | **`140.2`** | **`+95.5%`** | — | — | — | **`2.03`** | — |
| `IFBench` 真实题（上限 `1024` 词元） | `1` | `78.7` | **`138.7`** | **`+76.2%`** | `12.55` | **`7.07`** | `3.32` | **`2.06`** | **`-38.0%`** |
| 合成解码压测（`768` 词元） | `1` | `78.3` | **`124.5`** | **`+59.1%`** | `12.54` | **`7.99`** | `2.93` | **`1.91`** | **`-34.7%`** |
| 合成解码压测（`768` 词元） | `2` | `132.9` | **`207.7`** | **`+56.3%`** | `13.87` | **`8.56`** | `1.78` | **`1.25`** | **`-29.4%`** |
| 合成解码压测（`768` 词元） | `4` | `233.8` | **`333.4`** | **`+42.6%`** | `15.90` | **`11.36`** | `1.14` | **`0.88`** | **`-22.9%`** |
| `IFBench` 真实题（上限 `1024` 词元） | `4` | `247.1` | **`335.8`** | **`+35.9%`** | `15.89` | **`10.55`** | `1.16` | **`0.88`** | **`-24.1%`** |
| 合成解码压测（`768` 词元） | `6` | `332.1` | **`423.1`** | **`+27.4%`** | `17.65` | **`13.32`** | `0.89` | **`0.69`** | **`-22.8%`** |
| `IFBench` 真实题（上限 `1024` 词元） | `8` | `372.4` | **`404.0`** | **`+8.5%`** | `19.67` | **`12.48`** | `0.77` | **`0.73`** | **`-5.3%`** |
| `RealWorldQA` 多模态（`N=765`） | `8` | `380.1` | `373.3` | `-1.8%` | `17.50` | **`10.70`** | `0.78` | `0.80` | `+2.2%` |
| 合成解码压测（`768` 词元） | `8` | `410.2` | `394.7` | `-3.8%` | `19.08` | **`13.66`** | `0.73` | `0.74` | `+1.4%` |
| `IFBench` 真实题（上限 `1024` 词元）‖ | `10` | `444.1` | `424.5` | `-4.4%` | `20.25` | **`12.48`** | `0.67` | `0.70` | `+3.8%` |
| 合成解码压测（`768` 词元）‖ | `10` | `481.5` | `384.0` | `-20.2%` | `20.34` | **`12.90`** | `0.62` | `0.77` | `+23.8%` |

*合成解码压测（`768` 词元）使用 [`eval/run_ple_and_runtime_matrix.py`](eval/run_ple_and_runtime_matrix.py) 中的 16 条预设数理与编程提示词（`BENCH_PROMPTS_16`，固定 `max_tokens=768`，`xhigh` 档）；`RULER`、`IFBench` 与 `RealWorldQA` 均取自公开真实题集。¶`RULER` 独立脚本不输出逐词元 `TPOT`，且对照组运行于 `1 Hz` NVML 采集接入前（耗时 `73.8 → 33.5 min`）。‖`bs=10` 下无 MTP 的 `Intel` 启用 `--max-num-seqs 16`（10 路全并发），4 位 `MTP-3` 受 80 GB 显存限制为 `--max-num-seqs 8`（2 路短排队）。`2,725` 题次全程独占 GPU 能耗（NVML 硬件积分，`17.02` 活跃小时，生成 `17,458,319` 个词元）：平均输出吞吐 `285.0 tok/s`，GPU 均功耗 `293.6 W`，累计 `4.997 kWh`（`1.030 J/tok`；整机 CPU 与 DRAM 的 RAPL 原始读数含宿主机底噪及同节点其他 CPU/内存作业，不计作单容器推理能耗）。`>= 10` 路离线批处理追求纯总吞吐时建议移除 `--speculative-config`；在 80 GB 显存下开启 `num_speculative_tokens_per_batch_size` 动态步数表会使吞吐下降 `45.9%–56.1%`，因此默认保持静态 `MTP-3`。*

## 快速开始

```bash
uv sync --locked && uv run --locked pytest -q

# 1. 默认 16 位嵌入表（>= 262 GiB 内存，与下方 2,725 题评测一致；亦支持 64-96 GiB NVMe 按需读取；总计 162.9 GiB，比全量少下 72.2 GiB）
uv run --locked python src/qwen38_quant/assemble_overlay.py --download --preset gdn8calib-mtpw4 \
  --base-dir /models/qwen38-base --delta-dir /models/qwen38-delta \
  --output-dir /models/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4

# 2. 可选省内存 FP8（192-256 GiB 内存，总计 115.2 GiB，拉取 optional_ple_fp8/ + 仅从 Intel 拉取 1.24 GiB；经 80K 困惑度与 306 题子集检验）：
# 在第 1 步加上 `--fp8-ple`；128 GiB 无高速 NVMe 主机可再本地转为 NVFP4（26.82 GiB，约 4 分钟）：
# uv run --locked --extra quant python src/qwen38_quant/quantize_ngram_ple.py \
#   --source-dir /models/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4 --output-dir /models/ple-nvfp4 --format nvfp4 --patch-overlay-dir /models/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4

# 3. 启动 80GB 128K 多模态容器（41 GiB NVMe 按需读取或 94 GiB NVFP4 环境变量预设见 compose 文件头部注释）
export QWEN38_MODEL_DIR=/models/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4 QWEN38_NUMA_MEM_NODE=1
docker compose -f deploy/compose.a100_80gb_128k_mm_gdn8calib_mtpw4.yaml up --no-start
docker update --cpuset-mems "$QWEN38_NUMA_MEM_NODE" qwen38-vllm && docker start qwen38-vllm
```

- **目录与许可协议**：`src/qwen38_quant/` · `deploy/` · `eval/` · `releases/` · `results/`。代码采用 [Apache-2.0](LICENSE) 许可，量化衍生权重遵循 [Qwen Community License 1.0](releases/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4/LICENSE)；联系邮箱：[hel978961@gmail.com](mailto:hel978961@gmail.com)。
