# qwen38-flash-quant

[![Code License: Apache-2.0](https://img.shields.io/badge/Code-Apache--2.0-blue.svg)](LICENSE)
[![Weights License: Qwen Community 1.0](https://img.shields.io/badge/Weights-Qwen%20Community%201.0-green.svg)](releases/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4/LICENSE)
[![Engine: vLLM v0.35.0](https://img.shields.io/badge/vLLM-v0.35.0-orange.svg)](deploy/)

[English](README.md) | **简体中文**

面向 [`Intel/Qwen3.8-Flash-Next-W4A16-AutoRound`](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound)（`vLLM v0.35.0`）的权重量化导出脚本、Docker Compose 部署配置与 `2,725` 题次逐题配对评测工具。模块字节分布、文献核查与 `vLLM` 权重键名说明见 [`docs/quantization_rationale_and_pitfalls.md`](docs/quantization_rationale_and_pitfalls.md)。

## 两套增量权重与硬件门槛

在单张 80 GB 显卡上，直接加载 [`Intel/Qwen3.8-Flash-Next-W4A16-AutoRound`](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound)（提交 `4c67bf686b7f7fd386bae6b07ab59e8ff1d5b897`）并同时启用视觉编码器、`128K` 上下文、`float32` `GatedDeltaNet` 循环状态与 `4.86 GiB` 16 位 `MTP-3` 草稿权重，在分配键值缓存前即占用约 `74.5 GiB` 显存；启用最低 `5 GiB` PCIe UVA 专家卸载后，`vllm bench serve` `len8k`（`8` 并发）吞吐会从 `150.8` 降至 `55.7 tok/s`。

下表两套增量权重均将 `95.37 GiB` 的 N-gram 嵌入表卸载至处理器内存，并默认在处理器内存中分配 `128 GiB` 键值缓存（`--kv-offloading-size 128`），活跃物理内存需 `>= 262 GiB`（建议配备 `320–384 GiB`；物理内存较小的机器请按比例调低 `--kv-offloading-size`）。

| 适用显卡与部署条件 | 增量权重仓库 | 相对 `Intel` W4A16 基线的权重量化方案 | 显卡权重占用变化 |
|---|---|---|---:|
| **94–96 GB 显卡**（`128K` 多模态）或 **80 GB 显卡**（`64K` 纯文本） | [`Qwen3.8-Flash-Next-W4A16-AutoRound-MTP-INT4-MSE`](releases/Qwen3.8-Flash-Next-W4A16-AutoRound-MTP-INT4-MSE/README_zh.md)（[HF](https://huggingface.co/nh567/Qwen3.8-Flash-Next-W4A16-AutoRound-MTP-INT4-MSE) · [魔搭](https://modelscope.cn/models/QoHpKY/Qwen3.8-Flash-Next-W4A16-AutoRound-MTP-INT4-MSE)） | 对 `512` 个 `MTP-3` 草稿路由专家做 `[-8, +7]` 范围内的 25 点均方误差裁剪 4 位对称量化（`W4A16`，`group_size=128`），主干 48 层权重保持不变 | **`-3.47 GiB`**（`model_extra_tensors.safetensors` 从 `4.86` 降至 `1.39 GiB`） |
| **单张 80 GB 显卡**（`128K` 多模态 + `float32` 循环状态 + `MTP-3`） | [`Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4`](releases/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4/README_zh.md)（[HF](https://huggingface.co/nh567/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4) · [魔搭](https://modelscope.cn/models/QoHpKY/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4)） | 合并上述 4 位 `MTP-3` 权重，并用 `256` 条公开训练集多模态样本校准量化 `36` 层 `GatedDeltaNet` 与 `12` 层 `QSA`（`bfloat16` 比例尺 Cholesky GPTQ `W8A16`，`group_size=128`） | **合计 `-5.90 GiB`**（加载后 `67.80 GiB`，`0 GiB` 专家卸载） |

## 逐题配对精度评测（`128K` 上下文窗口，`0` 截断）

- **8 套官方全集基准（`reasoning_effort="xhigh"`，`2,343` 道独立题目）**：本模型答对 **`2,037/2,343 (86.94%)`**，保留 16 位注意力的 `Intel/Qwen3.8-Flash-Next-W4A16-AutoRound` 基线答对 **`2,036/2,343 (86.90%)`**（差 `+0.04` 个百分点，95% 配对 Wald 置信区间 `[-1.03, +1.12]` 个百分点，精确 McNemar `p = 1.0000`，差异不显著）。
- **全部配对评测（`2,725` 题次 = `2,489` 道 `xhigh` 档题目 + `236` 道 `medium` 档题目）**：本模型答对 **`2,353/2,725 (86.35%)`**，基线答对 **`2,349/2,725 (86.20%)`**（差 `+0.15` 个百分点，95% 配对 Wald 置信区间 `[-0.91, +1.20]` 个百分点，精确 McNemar `p = 0.8376`，差异不显著）。
- **80K 教师强制对数概率评测（`191,902` 个词元）**：困惑度从 `3.51496` 变为 `3.51009`（`-0.14%`），最大概率词元（top-1 token）一致率为 `96.31%`（`184,826/191,902`）。

| 评测集（题数 `N`） | 推理档位 | `Qwen3.8-Flash-Next` 官方 16 位浮点* | `Intel` W4A16 基线（`128K`） | **`GDN8Calib-FP32-MTPW4`（本模型）** | McNemar `p` |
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

*\*官方 16 位浮点得分引自 [`Qwen/Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) 模型卡（官方多轮评测框架；`—` 为该模型卡未公布）。两列 W4A16 均在相同 `EvalScope` 单遍设置下逐题配对评测。†官方 `90.6%` 为全量 `MathVision` 无代码解释器得分（启用代码解释器为 `95.7%`）。‡含 `BFCL v4 Live`（`62/76` 对 `62/76`）、`IFBench` 严格口径（`42/50` 对 `41/50`）、`GPQA Diamond`（`35/40` 对 `37/40`）、`LiveCodeBench v6`（`39/40` 对 `39/40`）与 `AIME 2026`（`27/30` 对 `25/30`）。分项统计见 [`results/stage5_final/full_paired_eval_and_telemetry.json`](results/stage5_final/full_paired_eval_and_telemetry.json)。*

## 单张 A100 80GB 吞吐与 GPU 能耗实测（`vLLM v0.35.0`）

下表在同一张 NVIDIA A100 80GB PCIe 上，对比 `Intel/Qwen3.8-Flash-Next-W4A16-AutoRound`（`128K` 多模态、未启用 MTP、`0 GiB` 卸载）与 `GDN8Calib-FP32-MTPW4`（`128K` 多模态、启用 4 位 `MTP-3`、`0 GiB` 卸载并绑定本地 NUMA 内存）在 **`reasoning_effort="xhigh"`** 同题集评测中的实测表现（`TPOT` 为每输出词元中位耗时）：

| 评测集（`reasoning_effort="xhigh"`） | `Intel` W4A16 基线（无 MTP，并发 `bs`，窗口题数） | **`GDN8Calib-FP32-MTPW4`（4 位 MTP-3，并发 `bs`，窗口题数）** | 实测部署差异 |
|---|---|---|---|
| `RULER`（`32K / 64K / 112K`） | `71.7 tok/s`（`bs=1`，`36/36`，耗时 `73.8 min`） | **`140.2 tok/s`**（`bs=1`，`36/36`，耗时 `33.5 min`，`2.03 J/tok`） | 同为 `bs=1` 下 **`+95.5%` 吞吐** |
| `MathVision testmini` | `285.5 tok/s` / `TPOT 17.5 ms` / `1.02 J/tok`（`bs=5`，`304/304`） | **`418.5 tok/s` / `TPOT 8.59 ms` / `0.710 J/tok`**（`bs=6`，`304/304`） | **`+46.6%` 吞吐，`-30.1%` J/tok** |
| `IFEval` | `297.3 tok/s` / `TPOT 17.5 ms` / `0.98 J/tok`（`bs=6`，`491/541`） | **`416.9 tok/s` / `TPOT 16.2 ms` / `0.707 J/tok`**（`bs=8`，`541/541`） | **`+40.2%` 吞吐，`-27.9%` J/tok** |
| `AIME 2025 + AIME 2026` | `233.0 tok/s` / `TPOT 17.5 ms` / `1.21 J/tok`（`bs=6`，`30/60`） | **`276.0 tok/s` / `TPOT 5.77 ms` / `1.07 J/tok`**（`bs=3`，`60/60`） | `bs=3` 对比 `bs=6` **`+18.5%` 吞吐** |
| `GPQA Diamond + LiveCodeBench v6` | `241.1 tok/s` / `TPOT 17.5 ms` / `1.18 J/tok`（`bs=4`，`175/373`） | **`244.0 tok/s` / `TPOT 10.4 ms` / `1.20 J/tok`**（`bs=3`，`373/373`） | `bs=3` 下 **TPOT 降低 `40.7%`** |
| `RealWorldQA` | `380.1 tok/s` / `TPOT 17.5 ms` / `0.78 J/tok`（`bs=8`，`725/765`） | **`373.3 tok/s` / `TPOT 10.7 ms` / `0.795 J/tok`**（`bs=8`，`765/765`） | 吞吐差 `-1.8%`，**TPOT 降低 `38.8%`** |
| `IFBench` | **`445.7 tok/s`** / `TPOT 17.8 ms` / **`0.664 J/tok`**（`bs=10`，`250/300`） | `364.0 tok/s` / `TPOT 15.8 ms` / `0.814 J/tok`（`bs=5`，`300/300`） | `>= 8–10` 并发短提示词批处理建议关闭 MTP |

- **`GDN8Calib-FP32-MTPW4` 固定 768 输出词元（`reasoning_effort="xhigh"`）并发扩展实测**：`bs=1` 为 `147.01 tok/s`（客户端 `TPOT 6.55 ms`，`MTP-3` 接受率 `50.71%`，`2.12 J/tok`）；`bs=4` 为 `305.92 tok/s`（`TPOT 11.26 ms`，`1.03 J/tok`）；`bs=8` 为 `355.58 tok/s`（`TPOT 11.67 ms`，`0.872 J/tok`）。
- **2,725 题次配对评测全程芯片级能耗（`17.02` 活跃小时，服务端生成 `17,458,319` 个词元）**：平均输出吞吐 `285.0 tok/s`，GPU 能耗 `4.997 kWh`（`1.030 J/tok`），双插槽 Xeon 处理器封装能耗 `4.050 kWh`，DRAM 能耗 `1.079 kWh`。

## 快速开始

```bash
uv sync --locked && uv run --locked pytest -q

# 方案 A：从 Intel 基础权重在约 15 秒内导出 1.39 GiB 4 位 MTP-3 增量包并用硬链接组装目录
uv run --locked --extra quant python src/qwen38_quant/quantize_mtp_mse_w4a16.py \
  --source-dir /models/Qwen3.8-Flash-Next-W4A16-AutoRound \
  --delta-dir /models/qwen38-mtp-int4-mse-delta \
  --overlay-dir /models/qwen38-w4a16-mtpmse

# 方案 B：启动单张 80GB 128K 多模态容器（默认绑定 127.0.0.1:6004，启动前先绑定 GPU 所属本地 NUMA 节点）
export QWEN38_MODEL_DIR=/models/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4
export QWEN38_NUMA_MEM_NODE=1
docker compose -f deploy/compose.a100_80gb_128k_mm_gdn8calib_mtpw4.yaml up --no-start
docker update --cpuset-mems "$QWEN38_NUMA_MEM_NODE" qwen38-vllm
docker start qwen38-vllm
```

- **仓库目录**：`src/qwen38_quant/`（4 位 MTP 与 `bfloat16` 比例尺 GPTQ 8 位混合注意力导出）· `deploy/`（A100 80GB 与 H20/H100-NVL Docker Compose 配置）· `eval/`（80K 对数概率、570K 词元键值缓存换出召回校验、1 Hz 遥测与 McNemar 统计）· `releases/`（双语模型卡、`SHA256SUMS` 与上传脚本）· `results/`（评测结果 JSON）。
- **部署注意事项**：(1) 使用硬链接（`ln -f`）而非指向容器挂载目录外部的软链接组装模型目录，并在 `docker start` 前绑定本地 NUMA 内存节点；(2) 仅在 `>= 8–10` 并发短提示词离线批处理时移除 `--speculative-config`；(3) 纯文档问答轮次请不传 `tools` 或传入 `tool_choice="none"`（上游 `vLLM` [#57541](https://github.com/vllm-project/vllm/issues/57541)）。

## 许可协议与联系方式

本仓代码与脚本采用 [Apache-2.0](LICENSE) 许可；量化衍生权重遵循上游 [Qwen Community License 1.0](releases/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4/LICENSE)。联系邮箱：[hel978961@gmail.com](mailto:hel978961@gmail.com)。
