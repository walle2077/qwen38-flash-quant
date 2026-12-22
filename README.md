# qwen38-flash-quant

[![License: Apache-2.0 (Code)](https://img.shields.io/badge/Code%20License-Apache--2.0-blue.svg)](LICENSE)
[![Model License: Qwen Community 1.0](https://img.shields.io/badge/Model%20License-Qwen%20Community%201.0-green.svg)](releases/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4/LICENSE)
[![Engine: vLLM v0.35.0](https://img.shields.io/badge/vLLM-v0.35.0-orange.svg)](deploy/)

[Intel/Qwen3.8-Flash-Next-W4A16-AutoRound](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound)（基于 [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)）在 `vLLM v0.35.0` 上面向单卡 80GB 与 96GB 显卡的两套开源量化模型、部署配置与配对评测工具。逐模块字节账本、文献核查与引擎踩坑记录见 [`docs/quantization_rationale_and_pitfalls.md`](docs/quantization_rationale_and_pitfalls.md)。

---

## 1. 硬件选型与两套开源模型

[Intel/Qwen3.8-Flash-Next-W4A16-AutoRound](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound) 全量权重 `168.74 GiB`：其中 `95.37 GiB` 的 N-gram `per_layer_embeddings` 驻留主机内存，`58.45 GiB` 主干 4 位专家与 `14.92 GiB` 16 位模块驻留显存。单张 80GB 显卡同时开启视觉编码器、`128K` 上下文、`float32` 循环记忆与 `4.69 GiB` 16 位 `MTP-3` 草稿头时冷启动权重约 `74.5 GiB`，零专家卸载下无法留出 `128K` KV 空间；一旦开启 `5 GiB` PCIe 专家卸载，多路吞吐下降约 `63%`。

| 目标硬件与场景 | 开源模型 | 改动范围与显存节省 | 单卡实测核心表现 |
|---|---|---|---|
| **96GB 显卡（`1×H20` / `2×H20`）128K 多模态**，或 **80GB A100 64K 纯文本** | **无损 4 位 MTP-3 草稿头加速补丁模型**（[`releases/Qwen3.8-Flash-Next-W4A16-AutoRound-MTP-INT4-MSE/`](releases/Qwen3.8-Flash-Next-W4A16-AutoRound-MTP-INT4-MSE/MODEL_CARD.md)，`1.39 GiB` 增量补丁） | 主干 `125B` 与视觉编码器零改动；仅将 `MTP-3` 的 `512` 个路由专家压为 25 点 `[-8,+7]` 均方误差裁剪 `W4A16 g128`（`4.69 -> 1.22 GiB`，省 `3.47 GiB`），经标准拒绝采样验证后与原模型输出分布数学一致 | `MTP-3` 接受率恢复至 16 位水平（`54.0%`，朴素 `absmax / 7` RTN 为 `47.2%`）；单卡 A100 64K 纯文本零卸载代码解码从 `79.6` 提至 **`140.4–160.5 tok/s`** |
| **单卡 80GB 显卡（A100 / H800 80GB）128K 全多模态 + 32 位循环记忆** | **单卡 A100 80GB 128K 多模态 8 位注意力校准模型**（[`releases/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4/`](releases/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4/MODEL_CARD.md)） | 叠加上述 4 位 `MTP-3` 补丁，并用 `256` 条零重叠公开训练集多模态样本采集激活海森矩阵，将 `36` 层 `GatedDeltaNet`（`108` 矩阵）与 `12` 层稀疏注意力（`48` 矩阵）压为原生 `bfloat16` 比例尺 Cholesky GPTQ `W8A16 g128`（`4.98 -> 2.55 GiB`，再省 `2.43 GiB`），同时保持 `--mamba-ssm-cache-dtype float32` | 加载显存 **`67.80 GiB`**，留出 `7.10 GiB` GPU KV（`135,971` 词元）+ `128 GiB` 主机内存 KV；`80K` 教师强制困惑度 `3.51496 -> 3.51009`（`-0.138%`）；`2,725` 题全量配对 `2,353/2,725`（`86.35%`）对未压注意力对照 `2,349/2,725`（`86.20%`，`McNemar p = 0.8376`，`0` 截断） |

---

## 2. 精度核验：官方未量化 BF16、未压注意力 Intel W4A16 与 8 位注意力校准模型对比

- **8 套官方 `xhigh` 全量集汇总（`2,343` 题，`128K` 完整窗口，`0` 截断）**：`单卡 A100 80GB 128K 多模态 8 位注意力校准模型` **`2,037/2,343`（`86.94%`）** 对 `Intel 未压注意力对照模型` **`2,036/2,343`（`86.90%`）**（差 `+0.04` 个百分点，精确 McNemar `p = 1.0000`，95% 置信区间 `[-1.03, +1.12]` 个百分点）。
- **全量 2,725 题汇总**（含 `medium` 档 `236` 题、`BFCL v4 Live xhigh` `76` 题、`LongBench-v2` `30` 题、`RULER` `36` 题、`Video MP4` `4` 题）：**`2,353/2,725`（`86.35%`）** 对 **`2,349/2,725`（`86.20%`）**（精确 McNemar `p = 0.8376`，95% 置信区间 `[-0.91, +1.20]` 个百分点）。

| 评测集（`xhigh`，`N`） | `Qwen/Qwen3.8-Flash-Next` 官方未量化 BF16* | `Intel 未压注意力对照模型`（`128K`） | **8 位注意力校准模型（`128K` + `MTP-3`）** | McNemar `p` | 中位输出词元（新 vs 对照） |
|---|---:|---:|---:|---:|---:|
| `IFBench`（`300`，严 / 宽） | **81.3%** | `223/300` (74.33%) / `244/300` (81.33%) | **`222/300` (74.00%) / `244/300` (81.33%)** | `1.0000` | `4,810` vs `5,113` |
| `GPQA Diamond`（`198`） | **91.7%** | `181/198` (91.41%) | **`182/198` (91.92%)** | `1.0000` | `7,376` vs `6,483` |
| `LiveCodeBench v6`（`175`） | **91.9%** | `155/175` (88.57%) | **`157/175` (89.71%)** | `0.7266` | `20,242` vs `20,454` |
| `RealWorldQA`（`765`） | **88.5%** | `661/765` (86.41%) | **`663/765` (86.67%)** | `0.8877` | `770` vs `765` |
| `MathVision testmini`（`304`，无 CI） | **90.6%**†（全量集，无 CI） | `264/304` (86.84%) | **`261/304` (85.86%)** | `0.7011` | `2,739` vs `2,664` |
| `AIME 2025`（`30`） | — | `30/30` (100.00%) | **`30/30` (100.00%)** | `1.0000` | `10,087` vs `15,436` |
| `AIME 2026`（`30`） | — | `30/30` (100.00%) | **`29/30` (96.67%)** | `1.0000` | `17,182` vs `18,289` |
| `IFEval`（`541`，严 / 宽） | — | `492/541` (90.94%) / `509/541` (94.09%) | **`493/541` (91.13%) / `505/541` (93.35%)** | `1.0000` | `842` vs `807` |
| `BFCL v4 Live`（`76`） | — | `58/76` (76.32%) | **`55/76` (72.37%)** | `0.6291` | — |
| `LongBench-v2`（`30`，`short`） | — | `16/30` (53.33%) | **`20/30` (66.67%)** | `0.2188` | `1,578` vs `2,445` |
| `RULER 32K/64K/112K`（`36`） | — | `32/36` (88.89%) | **`33/36` (91.67%)** | `1.0000` | `7,835` vs `8,826`（均值） |
| `medium` 档 5 项合计（`236`） | — | `204/236` (86.44%) | **`205/236` (86.86%)** | `1.0000` | — |

*\*官方未量化 BF16 数字直接取自 [`Qwen/Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) 官方 `README.md` 基准表（`—` 表示该官方主表未列出，`IFBench` 官方主表仅列 `81.3` 未注明严格或宽松口径）；跨框架模板与图像预处理口径存在细微差异，本项目的量化保真度以同框架逐题配对的 `Intel 未压注意力对照模型` 为准。†官方卡 `90.6%` 为修正标注后的全量 `MathVision` 无代码解释器成绩，本项目配对评测运行标准 `MathVision testmini`（304 题）。*

---

## 3. 同一张 GPU 可比词元吞吐与 GPU 能耗（单张 NVIDIA A100 80GB PCIe，`vLLM v0.35.0`）

下表均在同一张 A100 80GB PCIe（`128 GiB` 主机内存 KV 缓存）上实测；阶段对比已注明各自 `batch_size` 与 `NUMA` 状态（对照基线运行期间 `~33.7%–34.1%` 跨 NUMA 页，校准模型为 `0.0%` 跨 NUMA 页）：

| 对比场景（单卡 A100 80GB PCIe） | `Intel` 128K 无 MTP（`0` 卸载） | **8 位注意力校准模型（128K + 4 位 MTP-3，`0` 卸载）** | 关键差异 |
|---|---|---|---|
| **受控单流解码（`c=1`）** | `75.4 tok/s`（`TPOT p50 12.6 ms`） | **`147.01 tok/s`**（`TPOT 6.55 ms`，`2.12 J/tok`） | **`~1.95×` 单流速度** |
| **受控并发（`c=4` / `c=8`）** | `55.7 tok/s`（16 位 MTP 5GiB 卸载 `len8k_c8`） | **`305.92 tok/s`**（`c=4`，`1.03 J/tok`） / **`355.58 tok/s`**（`c=8`，`0.872 J/tok`） | 零卸载下兼顾高吞吐与低延迟 |
| **`RULER 32K–112K`（同为 `c=1`，`36/36`）** | `71.73 tok/s`（耗时 `73.8 min`） | **`140.13 tok/s`**（耗时 **`33.5 min`**，`2.028 J/tok`） | **`1.95×` 提速**（总耗时减半） |
| **`MathVision testmini`（全段 `304/304`）** | `285.51 tok/s` / `17.50 ms` / `1.016 J/tok`（`bs=5`） | **`418.36 tok/s` / `8.59 ms` / `0.710 J/tok`**（`bs=6`） | **`+46.5%` 吞吐，`2.04×` 低延迟，`-30.1%` 能耗** |
| **`IFEval`（`xhigh`）** | `297.26 tok/s` / `17.50 ms` / `0.981 J/tok`（`bs=6`） | **`416.62 tok/s` / `16.20 ms` / `0.707 J/tok`**（`bs=8`） | **`+40.2%` 吞吐，`-27.9%` 能耗** |
| **`AIME 2025+2026`（`xhigh`）** | `232.98 tok/s` / `17.50 ms` / `1.207 J/tok`（`bs=6`） | **`275.92 tok/s` / `5.77 ms` / `1.069 J/tok`**（`bs=3`） | 半并发下仍 **`+18.4%` 吞吐，`3.03×` 低延迟** |
| **`RealWorldQA`（同为 `bs=8`）** | `380.13 tok/s` / `17.50 ms` / `0.778 J/tok` | **`373.19 tok/s` / `10.71 ms` / `0.795 J/tok`** | 总吞吐持平，**单路延迟降 `1.63×`** |
| **`IFBench`（高并发交叉点）** | **`445.74 tok/s`** / `17.75 ms` / **`0.664 J/tok`**（`bs=10`） | `363.94 tok/s` / `15.79 ms` / `0.814 J/tok`（`bs=5`） | 短提示词 `>= 8–10` 路离线批处理可关 MTP |

完整逐阶段实测与 1Hz/RAPL 回绕展开能耗汇总见 [`results/stage5_final/full_paired_eval_and_telemetry.json`](results/stage5_final/full_paired_eval_and_telemetry.json)。

---

## 4. 快速开始与仓库结构

```bash
# 安装开发环境并运行单元测试
uv sync --locked
uv run --locked pytest -q

# 仅量化 MTP-3 草稿头（1.39 GiB 增量补丁，~15 秒）
python3 src/qwen38_quant/quantize_mtp_mse_w4a16.py \
  --source-dir /models/Qwen3.8-Flash-Next-W4A16-AutoRound \
  --delta-dir /models/qwen38-mtp-int4-mse-delta \
  --overlay-dir /models/qwen38-w4a16-mtpmse

# 启动单卡 80GB 128K 多模态服务（务必在 PID 1 启动前锁死 GPU 所属 NUMA 节点）
docker compose -f deploy/compose.a100_80gb_128k_mm_gdn8calib_mtpw4.yaml up --no-start
docker update --cpuset-mems "${QWEN38_NUMA_MEM_NODE:-1}" qwen38-vllm
docker start qwen38-vllm
```

- `src/qwen38_quant/`：25 点 MSE 4 位 MTP 量化、零重叠多模态校准语料构建、原生 `bfloat16` 比例尺 Cholesky GPTQ `W8A16` 导出、`vLLM v0.35.0` `inc_config` 生成与双路 Xeon RAPL 回绕展开。
- `deploy/`：A100 80GB（128K 多模态 / 64K 纯文本）与 H20 96GB（128K 多模态）Docker Compose 模板。
- `eval/`：80K 教师强制 KLD/PPL 探针、570K 缓存逐出与 16 项多轮 Agent 门禁、1Hz/5s 遥测采集与全量配对统计脚本。
- `releases/`：两套开源模型的完整模型卡、`DERIVATION.txt`、`SHA256SUMS`、`LICENSE` 与上传脚本。
- `results/`：校准清单、导出信噪比、80K 对数概率、门禁、吞吐与 2,725 题阶段 5 最终脱敏 JSON。

---

## 5. 部署时读配置看不出来的三项运行约束

1. **必须在容器 `PID 1` 启动前锁死 GPU 所属的本地 NUMA 内存节点**：`95.37 GiB` N-gram 词表与 `128 GiB` 主机 KV 缓存在 `EngineCore` 初始化时完成缺页分配；事后修改 `cpuset` 不会迁移已分配页，跨插槽 UPI 访问会把高并发吞吐拖慢 `15%–25%`。
2. **`MTP-3` 在单卡 MoE 上的并发交叉点**：开启 `MTP-3` 会增加第 `13` 层草稿 KV（每词元 KV 从 `38.4 KB` 增至 `56.1 KB`）。在 `1–6` 路交互/Agent、长上下文与 `medium` 负载上收益显著（`1.7×–3.0×` 更低 TPOT）；在 `>= 8–10` 路短提示词 `xhigh` 离线批处理上，去掉 `--speculative-config` 并把 `--max-num-seqs` 放到 `12–16` 吞吐更高（`~445.7 tok/s`）。
3. **上游 `vLLM v0.35.0` `--tool-call-parser qwen3_coder` 的文本误提取边界（Issue #58147）**：当请求携带 `tools` 且 `tool_choice="auto"` 时，正则解析器会把 Markdown 代码块内闭合的 `<tool_call><function=...></function></tool_call>` 误提取为工具调用；纯文档解释轮次请不传 `tools` 或传 `tool_choice="none"`。

---

## 6. 许可与致谢

- **代码与脚本**：采用 [Apache-2.0](LICENSE) 许可。
- **模型权重与元数据**：继承 [`Qwen/Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) 与 [`Intel/Qwen3.8-Flash-Next-W4A16-AutoRound`](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound) 的 **Qwen Community License 1.0**。
