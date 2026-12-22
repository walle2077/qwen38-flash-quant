# qwen38-flash-quant

[![Code License: Apache-2.0](https://img.shields.io/badge/Code%20License-Apache--2.0-blue.svg)](LICENSE)
[![Weights License: Qwen Community 1.0](https://img.shields.io/badge/Weights%20License-Qwen%20Community%201.0-green.svg)](releases/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4/LICENSE)
[![Engine: vLLM v0.35.0](https://img.shields.io/badge/vLLM-v0.35.0-orange.svg)](deploy/)

> **English Quick Navigation**: Open-source quantization, Docker deployment templates, and 2,725-evaluation paired benchmarking suite for [`Intel/Qwen3.8-Flash-Next-W4A16-AutoRound`](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound) on `vLLM v0.35.0`. Full English documentation, download/overlay instructions, and hardware tables are available in the two standalone model cards:
> 1. **[`Qwen3.8-Flash-Next-W4A16-AutoRound-MTP-INT4-MSE` (`1.39 GiB` delta)](releases/Qwen3.8-Flash-Next-W4A16-AutoRound-MTP-INT4-MSE/MODEL_CARD.md)** — 25-point MSE `W4A16` `MTP-3` draft experts (`-3.47 GiB` VRAM, target weights untouched, `54.0%` coding acceptance) for `94–96 GB` GPUs (`128K` multimodal) or `80 GB` GPUs (`64K` pure text).
> 2. **[`Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4` (Single-80GB-GPU `128K` multimodal delta)](releases/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4/MODEL_CARD.md)** — Adds activation-calibrated `BF16`-scale Cholesky GPTQ `W8A16` across `36` `GatedDeltaNet` + `12` `QSA` layers (`-2.43 GiB` extra VRAM → `67.80 GiB` loaded) with `--mamba-ssm-cache-dtype float32` (`86.35%` vs `86.20%` across `2,725` paired evaluations, `McNemar p = 0.8376`; requires `>= 262 GiB` active host RAM, `320–384 GiB` recommended).

[Intel/Qwen3.8-Flash-Next-W4A16-AutoRound](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound)（基于 [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)）在 `vLLM v0.35.0` 上面向 80GB 与 94–96GB 显卡的开源量化工具链、部署配置、配对评测代码与两套公开发布的量化增量权重说明。逐模块字节账本、文献核查与引擎踩坑记录见 [`docs/quantization_rationale_and_pitfalls.md`](docs/quantization_rationale_and_pitfalls.md)。

---

## 1. 硬件门槛与两套量化权重选型

[Intel/Qwen3.8-Flash-Next-W4A16-AutoRound](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound) 全库 `168.74 GiB`：其中 `95.37 GiB` 的 N-gram `per_layer_embeddings` 驻留主机内存，`58.45 GiB` 主干 4 位专家与 `14.92 GiB` 16 位/32 位模块驻留显存。
- **显卡侧瓶颈**：单张 80GB 显卡同时开启视觉编码器、`128K` 上下文、`float32` 循环记忆与 `4.86 GiB` 16 位 `MTP-3` 附加分片时冷启动显存约 `74.5 GiB`，零专家卸载下无法留出 `128K` KV 空间；一旦开启最低 `5 GiB` UVA 专家卸载，`len8k_c8` 吞吐下降 `63.1%`（`150.8 -> 55.7 tok/s`）。
- **主机内存门槛（两套配置通用）**：默认开启 CPU N-gram 词表卸载（`95.37 GiB`）与 `--kv-offloading-size 128`（`128 GiB` 主机内存 KV 缓冲），实测容器活跃本地内存为 **`261.75 GiB`**。推荐配备 **`320–384 GiB` 主机内存**（双路服务器须确认 GPU 所属本地 NUMA 节点容量充足）；主机内存较小者须按比例调低 `--kv-offloading-size`。

| 目标硬件与场景 | 选用权重方案 | 改动范围与显存节省 | 单张 GPU 实测表现 |
|---|---|---|---|
| **94–96GB 显卡（H20 96GB / H100 NVL 94GB）128K 多模态**，或 **80GB A100 64K 纯文本** | **4 位 MTP-3 草稿头加速补丁**（[`releases/Qwen3.8-Flash-Next-W4A16-AutoRound-MTP-INT4-MSE/`](releases/Qwen3.8-Flash-Next-W4A16-AutoRound-MTP-INT4-MSE/MODEL_CARD.md)，`1.39 GiB` 增量） | 主干 `125B` 与视觉编码器零改动；仅将 `MTP-3` 的 `512` 个路由专家压为 25 点 `[-8,+7]` 均方误差裁剪 `W4A16 g128`（专家载荷 `4.69 -> 1.22 GiB`，整份附加分片 `4.86 -> 1.39 GiB`，省 `3.47 GiB`），精确投机拒绝采样下理论保持原目标分布 | 代码任务 `MTP-3` 接受率恢复至 `54.0%`（本机 `absmax / 7` RTN 对照为 `47.2%`）；单张 A100 64K 纯文本零卸载 Python 代码解码从 `79.6` 提至 **`140.4 tok/s`**（三项编程/SQL 任务 `133.7–160.5 tok/s`） |
| **单张 80GB 显卡（A100 / H800 80GB）128K 全多模态 + 32 位循环记忆** | **单张 A100 80GB 128K 多模态 8 位注意力校准模型**（[`releases/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4/`](releases/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4/MODEL_CARD.md)） | 叠加上述 4 位 `MTP-3` 补丁，并用 `256` 条经去重核查的公开训练集多模态样本采集激活海森矩阵，将 `36` 层 `GatedDeltaNet`（`108` 矩阵）与 `12` 层稀疏注意力（`48` 矩阵）压为原生 `bfloat16` 比例尺 Cholesky GPTQ `W8A16 g128`（`4.98 -> 2.55 GiB`，再省 `2.43 GiB`），保持 `--mamba-ssm-cache-dtype float32` | 加载显存 **`67.80 GiB`**，留出 `7.10 GiB` GPU KV（`135,971` 词元）+ `128 GiB` 主机内存 KV；`80K` 困惑度 `3.51496 -> 3.51009`（`-0.14%`）；`2,725` 次配对评测 `2,353/2,725`（`86.35%`）对未压注意力对照 `2,349/2,725`（`86.20%`，`+0.15 pp`，95% Wald 区间 `[-0.91, +1.20] pp`，`McNemar p = 0.8376`） |

---

## 2. 精度核验：官方未量化 BF16、未压注意力 Intel W4A16 与 8 位注意力校准模型对比

- **8 套官方 `xhigh` 全量集汇总（`2,343` 道独立题目，`128K` 完整窗口，`0` 截断）**：`单张 A100 80GB 128K 多模态 8 位注意力校准模型` **`2,037/2,343`（`86.94%`）** 对 `Intel 未压注意力对照模型` **`2,036/2,343`（`86.90%`）**（差 `+0.04` 个百分点，95% 配对 Wald 置信区间 `[-1.03, +1.12]` 个百分点，精确 McNemar `p = 1.0000`）。
- **全量 2,725 次配对评测汇总**（`2,489` 道独立题目 + `medium` 档 `236` 次配对重测）：**`2,353/2,725`（`86.35%`）** 对 **`2,349/2,725`（`86.20%`）**（差 `+0.15` 个百分点，95% 配对 Wald 置信区间 `[-0.91, +1.20]` 个百分点，精确 McNemar `p = 0.8376`）。

| 评测集（`xhigh`，`N`） | `Qwen/Qwen3.8-Flash-Next` 官方未量化 BF16* | `Intel 未压注意力对照模型`（`128K`） | **8 位注意力校准模型（`128K` + `MTP-3`）** | McNemar `p` | 中位输出词元（新 vs 对照） |
|---|---:|---:|---:|---:|---:|
| `IFBench`（`300`，严 / 宽） | **81.3%** | `223/300` (74.33%) / `244/300` (81.33%) | **`222/300` (74.00%) / `244/300` (81.33%)** | `1.0000` | `4,810` vs `5,113` |
| `GPQA Diamond`（`198`） | **91.7%** | `181/198` (91.41%) | **`182/198` (91.92%)** | `1.0000` | `7,376` vs `6,483` |
| `LiveCodeBench v6`（`175`） | **91.9%** | `155/175` (88.57%) | **`157/175` (89.71%)** | `0.7266` | `20,242` vs `20,454` |
| `RealWorldQA`（`765`） | **88.5%** | `661/765` (86.41%) | **`663/765` (86.67%)** | `0.8877` | `770` vs `765` |
| `MathVision testmini`（`304`，无代码解释器） | **90.6%**†（全量集，无代码解释器） | `264/304` (86.84%) | **`261/304` (85.86%)** | `0.7011` | `2,739` vs `2,664` |
| `AIME 2025`（`30`） | — | `30/30` (100.00%) | **`30/30` (100.00%)** | `1.0000` | `10,087` vs `15,436` |
| `AIME 2026`（`30`） | — | `30/30` (100.00%) | **`29/30` (96.67%)** | `1.0000` | `17,182` vs `18,289` |
| `IFEval`（`541`，严 / 宽） | — | `492/541` (90.94%) / `509/541` (94.09%) | **`493/541` (91.13%) / `505/541` (93.35%)** | `1.0000` | `842` vs `807` |
| `BFCL v4 Live`（`76`） | — | `58/76` (76.32%) | **`55/76` (72.37%)** | `0.6291` | — |
| `LongBench-v2`（`30`，`short`） | — | `16/30` (53.33%) | **`20/30` (66.67%)** | `0.2188` | `1,578` vs `2,445` |
| `RULER 32K/64K/112K`（`36`） | — | `32/36` (88.89%) | **`33/36` (91.67%)** | `1.0000` | `7,835` vs `8,826`（均值） |
| `medium` 档 5 项合计（`236`） | — | `204/236` (86.44%) | **`205/236` (86.86%)** | `1.0000` | — |

*\*官方未量化 BF16 数字直接取自 [`Qwen/Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) 官方 `README.md` 基准表（`—` 表示该官方主表未列出，`IFBench` 官方主表仅列 `81.3` 未注明严格或宽松口径）；量化保真度以同框架单次评测逐题配对的 `Intel 未压注意力对照模型` 为准。†官方 `90.6%` 为修正标注后的全量 `MathVision` 无代码解释器成绩（含代码解释器为 `95.7%`），本项目配对评测运行标准 `MathVision testmini`（304 题，无代码解释器）。*

---

## 3. 同一张 GPU 部署吞吐与能耗实测对比（NVIDIA A100 80GB PCIe，`vLLM v0.35.0`）

下表均在同一张 A100 80GB PCIe 上实测。由于未压注意力的 `Intel` 权重在单张 80GB 显卡零卸载下无法同时装入 16 位 `MTP-3` 与 `128K` 多模态，下表反映**显存减负后得以启用 `4 位 MTP-3` + 本地 `NUMA` 绑定的端到端部署对比**，并逐行注明各自负载、并发度（`bs`）与统计窗口样本数（对照基线运行期间含 `~33.7%–34.1%` 跨 NUMA 页，校准模型为 `0.0%`）：

| 实测场景（单张 A100 80GB PCIe） | `Intel` 128K 基线（无 MTP，`0` 卸载*） | **8 位注意力校准模型（128K + 4 位 MTP-3，`0` 卸载）** | 观测到的部署差异 |
|---|---|---|---|
| **固定长度单流压测（`c=1`）** | `75.4 tok/s`（`len1k_c1`，`TPOT p50 12.6 ms`） | **`147.01 tok/s`**（768 词元 `xhigh`，客户端 `TPOT 6.55 ms`，硬件窗 `2.12 J/tok`） | 单流生成速率接近翻倍 |
| **固定长度多并发（`c=4` / `c=8`）** | `150.8 tok/s`（无 MTP `len8k_c8`）/ `55.7 tok/s`*（16 位 MTP `5GiB` 卸载） | **`305.92 tok/s`**（`c=4`，`1.03 J/tok`）/ **`355.58 tok/s`**（`c=8`，`0.872 J/tok`） | 避免 `5 GiB` PCIe 卸载拖慢 |
| **`RULER 32K–112K`（同为 `c=1`，`36/36`）** | `71.73 tok/s`（`36/36`，总耗时 `73.8 min`） | **`140.2 tok/s`**（`36/36`，活跃窗 **`33.5 min`**，`2.028 J/tok`） | **`+95.5%` 吞吐**（耗时减 `54.6%`） |
| **`MathVision testmini`（全量 `304/304`）** | `285.51 tok/s` / `17.50 ms` / `1.016 J/tok`（`bs=5`，`304/304`） | **`418.5 tok/s` / `8.59 ms` / `0.710 J/tok`**（`bs=6`，`304/304`） | **`+46.6%` 吞吐，TPOT 降 `50.9%`，省电 `30.1%`** |
| **`IFEval`（`xhigh`）** | `297.26 tok/s` / `17.50 ms` / `0.981 J/tok`（`bs=6`，`491/541`） | **`416.9 tok/s` / `16.20 ms` / `0.707 J/tok`**（`bs=8`，`541/541`） | **`+40.2%` 吞吐，省电 `27.9%`** |
| **`AIME 2025+2026`（`xhigh`）** | `232.98 tok/s` / `17.50 ms` / `1.207 J/tok`（`bs=6`，`30/60`） | **`276.0 tok/s` / `5.77 ms` / `1.069 J/tok`**（`bs=3`，`60/60`） | 半并发下 **`+18.5%` 吞吐，TPOT 降 `67.0%`** |
| **`RealWorldQA`（同为 `bs=8`）** | `380.13 tok/s` / `17.50 ms` / `0.778 J/tok`（`725/765`） | **`373.3 tok/s` / `10.71 ms` / `0.795 J/tok`**（`765/765`） | 总吞吐差 `-1.8%`，**TPOT 降 `38.8%`** |
| **`IFBench`（高并发无 MTP vs `bs=5` MTP）** | **`445.74 tok/s`** / `17.75 ms` / **`0.664 J/tok`**（`bs=10`，`250/300`） | `364.0 tok/s` / `15.79 ms` / `0.814 J/tok`（`bs=5`，`300/300`） | 短提示词 `>= 8–10` 路离线批处理可关 MTP |

阶段 5 全程 `17.02` 活跃小时、1Hz NVML + 双路 Xeon RAPL 回绕展开能耗与对账明细见 [`results/stage5_final/full_paired_eval_and_telemetry.json`](results/stage5_final/full_paired_eval_and_telemetry.json)。

---

## 4. 快速开始与仓库结构

```bash
# 1. 安装基础环境并运行单元测试
uv sync --locked
uv run --locked pytest -q

# 2A. 路线一：从 Intel 基座在 ~15 秒内构建 1.39 GiB 4 位 MTP-3 补丁及自包含硬链接目录（64K 纯文本 / 96GB 多模态）
uv run --locked --extra quant python src/qwen38_quant/quantize_mtp_mse_w4a16.py \
  --source-dir /models/Qwen3.8-Flash-Next-W4A16-AutoRound \
  --delta-dir /models/qwen38-mtp-int4-mse-delta \
  --overlay-dir /models/qwen38-w4a16-mtpmse

# 2B. 路线二：按 releases/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4/MODEL_CARD.md 组装单张 80GB 128K 多模态目录后启动服务
#     （默认仅绑定本机 127.0.0.1:6004；双路机器务必在引擎初始化前绑定 GPU 所属本地 NUMA 节点）
export QWEN38_MODEL_DIR=/models/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4
export QWEN38_NUMA_MEM_NODE=1
docker compose -f deploy/compose.a100_80gb_128k_mm_gdn8calib_mtpw4.yaml up --no-start
docker update --cpuset-mems "$QWEN38_NUMA_MEM_NODE" qwen38-vllm
docker start qwen38-vllm
```

- `src/qwen38_quant/`：25 点 MSE 4 位 MTP 量化、公开校准语料构建、原生 `bfloat16` 比例尺 Cholesky GPTQ `W8A16` 导出、`vLLM v0.35.0` `inc_config` 生成与双路 Xeon RAPL 回绕展开。
- `deploy/`：A100 80GB（128K 多模态 / 64K 纯文本）与 H20 96GB / H100 NVL 94GB（128K 多模态）Docker Compose 模板（默认绑定 `127.0.0.1:6004`）。
- `eval/`：80K 教师强制 KLD/PPL 探针、570K 缓存逐出与 16 项多轮 Agent 门禁、1Hz/5s 遥测采集与全量配对统计脚本。
- `releases/`：两套量化增量发布的英文模型卡、`DERIVATION.txt`、`SHA256SUMS`（针对独立下载的权重发布包执行 `sha256sum -c`）、`LICENSE` 与校验上传脚本。
- `results/`：校准清单、导出信噪比、80K 对数概率、门禁、吞吐与 2,725 次配对评测脱敏 JSON。

---

## 5. 部署时读配置看不出来的三项运行约束

1. **在引擎初始化前绑定 GPU 所属本地 NUMA 内存节点**：`95.37 GiB` N-gram 词表与 `128 GiB` 主机 KV 缓存在 `EngineCore` 启动阶段完成缺页分配；在 cgroup v2 下运行中修改 `cpuset.mems` 会触发高开销且可能不完整的页迁移，因此应在 `docker start` 前完成绑定（并使用硬链接而非指向挂载目录外部的软链接组装模型目录）。
2. **`MTP-3` 在单张 GPU MoE 上的并发取舍**：开启 `MTP-3` 会增加第 `13` 层草稿 KV（每词元 KV 从 `38.4 KB` 增至 `56.1 KB`）。在 `1–6` 路交互/Agent、长上下文与 `medium` 负载上单流延迟降低 `39%–67%`；在 `>= 8–10` 路短提示词 `xhigh` 离线批处理上，去掉 `--speculative-config` 并把 `--max-num-seqs` 调至 `12–16` 批总吞吐更高（实测 `~445.7 tok/s`）。
3. **上游 `vLLM v0.35.0` `--tool-call-parser qwen3_coder` 的文本误提取边界（[#57541](https://github.com/vllm-project/vllm/issues/57541)、[#58147](https://github.com/vllm-project/vllm/issues/58147)）**：当请求携带 `tools` 且 `tool_choice="auto"` 时，解析器会把 Markdown 代码块内闭合的 `<tool_call><function=...></function></tool_call>` 字面量提取为工具调用；纯文档解释轮次请不传 `tools` 或传 `tool_choice="none"`。

---

## 6. 许可与商用条款说明

- **本仓库开源代码与脚本**：采用 [Apache-2.0](LICENSE) 许可。
- **公开发布的量化模型权重与配置派生件**：继承上游 [`Qwen/Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) 与 [`Intel/Qwen3.8-Flash-Next-W4A16-AutoRound`](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound) 的 **[Qwen Community License 1.0](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/LICENSE)**（包含对月活超 1 亿或月营收超 2,000 万美元产品的署名要求，以及对商业 Model-as-a-Service / AI Work Assistant 服务的单独商业授权条款，详见 `releases/*/LICENSE` 原文）。
