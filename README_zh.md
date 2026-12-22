# qwen38-flash-quant

[![Code License: Apache-2.0](https://img.shields.io/badge/Code-Apache--2.0-blue.svg)](LICENSE)
[![Weights License: Qwen Community 1.0](https://img.shields.io/badge/Weights-Qwen%20Community%201.0-green.svg)](releases/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4/LICENSE)
[![Engine: vLLM v0.35.0](https://img.shields.io/badge/vLLM-v0.35.0-orange.svg)](deploy/)

[English](README.md) | **简体中文**

面向 [`Intel/Qwen3.8-Flash-Next-W4A16-AutoRound`](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound)（`vLLM v0.35.0`）的量化脚本、Docker 部署模板与 `2,725` 次逐题配对评测工具。模块字节账目、文献依据与引擎边界说明见 [`docs/quantization_rationale_and_pitfalls.md`](docs/quantization_rationale_and_pitfalls.md)。

## 两套增量权重选型

两套权重均叠加于 [`Intel/Qwen3.8-Flash-Next-W4A16-AutoRound`](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound)（提交 `4c67bf686b7f7fd386bae6b07ab59e8ff1d5b897`）之上；默认开启 CPU N-gram 词表卸载（`95.37 GiB`）与 `128 GiB` 主机内存键值卸载，活跃物理内存需 `>= 262 GiB`（建议配备 `320–384 GiB`，内存较小者请按比例调低 `--kv-offloading-size`）。

| 目标显卡与场景 | 增量权重仓库 | 改动范围 | 显存缩减 |
|---|---|---|---:|
| **94–96 GB 显卡**（`128K` 多模态）或 **80 GB 显卡**（`64K` 纯文本） | [`Qwen3.8-Flash-Next-W4A16-AutoRound-MTP-INT4-MSE`](releases/Qwen3.8-Flash-Next-W4A16-AutoRound-MTP-INT4-MSE/README_zh.md)（[HF](https://huggingface.co/nh567/Qwen3.8-Flash-Next-W4A16-AutoRound-MTP-INT4-MSE) · [魔搭](https://modelscope.cn/models/QoHpKY/Qwen3.8-Flash-Next-W4A16-AutoRound-MTP-INT4-MSE)） | 仅将 `512` 个 `MTP-3` 草稿专家量化为 25 点 `[-8,+7]` 均方误差裁剪 `W4A16 g128`，主干权重未改动 | **`-3.47 GiB`**（侧车 `4.86 → 1.39 GiB`） |
| **单张 80 GB 显卡**（`128K` 多模态 + `FP32` 循环状态 + `MTP-3`） | [`Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4`](releases/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4/README_zh.md)（[HF](https://huggingface.co/nh567/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4) · [魔搭](https://modelscope.cn/models/QoHpKY/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4)） | 叠加上述 4 位 `MTP-3`，并用 `256` 条公开训练集样本校准量化 `36` 层 `GatedDeltaNet` 与 `12` 层 `QSA`（`BF16` 比例尺 GPTQ `W8A16 g128`） | **合计 `-5.90 GiB`**（加载后 `67.80 GiB`，`0` 卸载） |

## 精度对比（`128K` 完整窗口，`0` 截断）

- **8 套官方 `xhigh` 全集（`2,343` 题）**：本模型 **`2,037/2,343 (86.94%)`** 对比未压注意力 `Intel` W4A16 基线 **`2,036/2,343 (86.90%)`**（差 `+0.04` 个百分点，95% 配对 Wald 置信区间 `[-1.03, +1.12]` 个百分点，精确 McNemar `p = 1.0000`）。
- **全部配对评测（`2,725` 题次，含 `medium` 档）**：**`2,353/2,725 (86.35%)`** 对比 **`2,349/2,725 (86.20%)`**（差 `+0.15` 个百分点，95% 配对 Wald 置信区间 `[-0.91, +1.20]` 个百分点，精确 McNemar `p = 0.8376`）。
- **80K 教师强制困惑度（`191,902` 词元）**：`3.51496 → 3.51009`（`-0.14%`），首选词元一致率 `96.31%`（`184,826/191,902`）。

| 评测集（`xhigh`，`N`） | `Qwen3.8-Flash-Next` 官方 16 位浮点* | `Intel` W4A16 基线（`128K`） | **`GDN8Calib-FP32-MTPW4`（本模型）** | McNemar `p` |
|---|---:|---:|---:|---:|
| `IFBench`（`300`，严格 / 宽松） | 81.3% | `223/300` (74.3%) / `244/300` (81.3%) | **`222/300` (74.0%) / `244/300` (81.3%)** | `1.0000` |
| `GPQA Diamond`（`198`） | 91.7% | `181/198` (91.41%) | **`182/198` (91.92%)** | `1.0000` |
| `LiveCodeBench v6`（`175`） | 91.9% | `155/175` (88.57%) | **`157/175` (89.71%)** | `0.7266` |
| `RealWorldQA`（`765`） | 88.5% | `661/765` (86.41%) | **`663/765` (86.67%)** | `0.8877` |
| `MathVision`（`304` `testmini`，无代码解释器） | 90.6%† | `264/304` (86.84%) | **`261/304` (85.86%)** | `0.7011` |
| `AIME 2025` / `AIME 2026`（各 `30`） | — | `30/30` (100%) / `30/30` (100%) | **`30/30` (100%) / `29/30` (96.67%)** | `1.0000` |
| `IFEval`（`541`，严格 / 宽松） | — | `492/541` (90.9%) / `509/541` (94.1%) | **`493/541` (91.1%) / `505/541` (93.4%)** | `1.0000` |
| `BFCL v4 Live`（`76`） | — | `58/76` (76.32%) | **`55/76` (72.37%)** | `0.6291` |
| `LongBench-v2`（`30`，`short`） | — | `16/30` (53.33%) | **`20/30` (66.67%)** | `0.2188` |
| `RULER 32K/64K/112K`（`36`） | — | `32/36` (88.89%) | **`33/36` (91.67%)** | `1.0000` |
| `medium` 档 5 项合计（`236`） | — | `204/236` (86.44%) | **`205/236` (86.86%)** | `1.0000` |

*\*官方 16 位浮点分数引自 [`Qwen/Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) 模型卡（官方多轮评测口径；`—` 为未公布）。两列 W4A16 均按相同 `EvalScope` 单遍设置逐题配对实测。†官方 `90.6%` 为全量 `MathVision` 无代码解释器得分（含代码解释器为 `95.7%`）。完整统计与词元账目见 [`results/stage5_final/full_paired_eval_and_telemetry.json`](results/stage5_final/full_paired_eval_and_telemetry.json)。*

## 单张 A100 80GB 吞吐与能耗实测（`vLLM v0.35.0`）

在 80 GB 显存上，`Intel` W4A16 零卸载无法同时装入 `128K` 多模态与 16 位 `MTP-3`（开启最低 `5 GiB` UVA 专家卸载会使 `len8k_c8` 吞吐从 `150.8` 跌至 `55.7 tok/s`）。释放 `5.90 GiB` 显存后可零卸载启用 4 位 `MTP-3` 并绑定本地 NUMA：

| 负载场景（同一张 A100 80GB PCIe） | `Intel` 128K 基线（无 MTP，`0` 卸载） | **`GDN8Calib-FP32-MTPW4`（4 位 MTP-3，`0` 卸载）** | 实测变化 |
|---|---|---|---|
| 单流解码（`c=1`） | `75.4 tok/s`（`TPOT 12.6 ms`，`len1k`） | **`147.0 tok/s`**（`TPOT 6.55 ms`，768 词元 `xhigh`，`2.12 J/tok`） | **`1.95×` 吞吐** |
| 固定并发（`c=4` / `c=8`） | `150.8 tok/s`（`c=8`，`len8k`） | **`305.9 tok/s`**（`c=4`，`1.03 J/tok`）/ **`355.6 tok/s`**（`c=8`，`0.872 J/tok`） | 免除 PCIe 专家卸载 |
| `RULER 32K–112K`（`c=1`，`36/36`） | `71.7 tok/s`（`73.8 min`） | **`140.2 tok/s`**（`33.5 min`，`2.03 J/tok`） | **`+95.5%` 吞吐** |
| `MathVision`（`304/304`） | `285.5 tok/s` / `17.5 ms` / `1.02 J/tok`（`bs=5`） | **`418.5 tok/s` / `8.59 ms` / `0.710 J/tok`**（`bs=6`） | **`+46.6%` 吞吐，`-30.1%` 单词元能耗** |
| `IFEval`（`xhigh`） | `297.3 tok/s` / `17.5 ms` / `0.98 J/tok`（`bs=6`） | **`416.9 tok/s` / `16.2 ms` / `0.707 J/tok`**（`bs=8`） | **`+40.2%` 吞吐，`-27.9%` 单词元能耗** |
| `RealWorldQA`（同为 `bs=8`） | `380.1 tok/s` / `17.5 ms` / `0.78 J/tok` | **`373.3 tok/s` / `10.7 ms` / `0.795 J/tok`** | **`-38.8%` 单步延迟** |
| `IFBench`（高并发无 MTP 对比 `bs=5`） | **`445.7 tok/s`** / `17.8 ms` / **`0.664 J/tok`**（`bs=10`） | `364.0 tok/s` / `15.8 ms` / `0.814 J/tok`（`bs=5`） | `>=8–10` 路短提示词批处理建议关 MTP |

## 快速开始

```bash
uv sync --locked && uv run --locked pytest -q

# 方案 A：从 Intel 基础权重在 ~15 秒内生成 1.39 GiB 4 位 MTP-3 补丁与硬链接拼装目录
uv run --locked --extra quant python src/qwen38_quant/quantize_mtp_mse_w4a16.py \
  --source-dir /models/Qwen3.8-Flash-Next-W4A16-AutoRound \
  --delta-dir /models/qwen38-mtp-int4-mse-delta \
  --overlay-dir /models/qwen38-w4a16-mtpmse

# 方案 B：启动单张 80GB 128K 多模态容器（默认绑定 127.0.0.1:6004，启动前先绑定本地 NUMA 节点）
export QWEN38_MODEL_DIR=/models/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4
export QWEN38_NUMA_MEM_NODE=1
docker compose -f deploy/compose.a100_80gb_128k_mm_gdn8calib_mtpw4.yaml up --no-start
docker update --cpuset-mems "$QWEN38_NUMA_MEM_NODE" qwen38-vllm
docker start qwen38-vllm
```

- **目录结构**：`src/qwen38_quant/`（4 位 MTP 与 8 位混合注意力导出）· `deploy/`（Docker Compose 模板）· `eval/`（对数概率、570K 缓存逐出门禁、1Hz 遥测与配对统计）· `releases/`（双语模型卡、`SHA256SUMS` 与上传脚本）· `results/`（评测结果 JSON）。
- **部署注意**：(1) 用硬链接（`ln -f`）拼装目录并在 `docker start` 前绑定 GPU 所属本地 NUMA 节点；(2) `>=8–10` 路短提示词离线批处理可去掉 `--speculative-config` 换取更高总吞吐；(3) 纯文档轮次请不传 `tools` 或设 `tool_choice="none"`（上游 `vLLM` [#57541](https://github.com/vllm-project/vllm/issues/57541)）。

## 许可协议

本仓代码与脚本采用 [Apache-2.0](LICENSE) 许可；衍生量化权重遵循上游 [Qwen Community License 1.0](releases/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4/LICENSE)。
