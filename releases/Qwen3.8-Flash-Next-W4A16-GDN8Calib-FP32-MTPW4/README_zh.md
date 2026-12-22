# Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4

[English](README.md) | **简体中文** · **代码与评测**：[GitHub（`walle2077/qwen38-flash-quant`）](https://github.com/walle2077/qwen38-flash-quant) · **权重仓库**：[HuggingFace](https://huggingface.co/nh567/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4) · [ModelScope](https://modelscope.cn/models/QoHpKY/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4)

> **面向 80 GB 显卡 `128K` 多模态部署的增量权重**：仅需从 [`Intel/Qwen3.8-Flash-Next-W4A16-AutoRound`](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound)（提交 `4c67bf686b7f7fd386bae6b07ab59e8ff1d5b897`）按需拉取未改动的两个权重文件 `model-00016-of-00017.safetensors`（51.2B N-gram 嵌入表）与 `model-00017-of-00017.safetensors`（输入词嵌入、输出词表投影与视觉编码器）及分词器文件，免去 `78.4 GiB` 重复下载。
> - **显存占用**：加载权重后占 `67.80 GiB`（在单张 A100 80GB 实测可用上限 `79.25 GiB` 内留出 `7.10–7.33 GiB` 即 `135,971–143,321` 个 GPU 键值词元，`0 GiB` 专家卸载）。
> - **主机物理内存**：支持 **`40.9 GiB`**（NVMe 固态盘按需读取）、**`93.5 GiB`**（`NVFP4` N-gram 嵌入表）、**`170.2 GiB`**（`FP8` N-gram 嵌入表）及 `266.6 GiB`（默认 16 位 N-gram 嵌入表 + `128 GiB` 主机键值缓存）四档配置。

## 权重量化摘要与四档主机内存配置

- **4 位 `MTP-3` 草稿专家（缩减 `3.47 GiB`，从 `4.86` 降至 `1.39 GiB`）**：在 `[-8, +7]` 范围内采用 25 点均方误差裁剪 4 位对称量化（`W4A16`，`group_size=128`）量化 `512` 个路由草稿专家（权重信噪比 `19.23 dB`，编程任务接受率 `54.0%`）。
- **激活校准 8 位混合注意力（缩减 `2.43 GiB`，从 `4.98` 降至 `2.55 GiB`）**：使用 `256` 条去重公开训练集多模态样本，对 `108` 个 `GatedDeltaNet` 与 `48` 个 `QSA` 投影矩阵执行 `bfloat16` 比例尺 Cholesky GPTQ 8 位对称量化（`W8A16`，`group_size=128`，留出集层输出均信噪比 `50.42 dB`）；衰减门控、稀疏检索器 `indexer`、`visual.*`、`shared_expert`、`hyper_connection*`、`embed_tokens` 与 `lm_head` 保持 16/32 位浮点，运行期启用 `--mamba-ssm-cache-dtype float32`。

下表 4 档配置均在统一条件下实测（单张 A100 80GB PCIe、原生 `vLLM v0.35.0`、`GDN8Calib-FP32-MTPW4`、`128K` 多模态 + 4 位 `MTP-3`、`0 GiB` 专家卸载）：

| 适用主机内存与 51.2B N-gram 嵌入表加载方式 | N-gram 表体积（主机键值缓存） | 容器实测内存 | GPU 键值词元数 | `768` 词元 `xhigh` `bs=1` / `bs=8` | `80K` 困惑度（`191,902` 词元，Top-1） | `306` 题配对准确率（McNemar `p`）§ |
|---|---|---|---|---|---|---|
| **≥ 262 GiB 内存**（推荐 320–384 GiB）：默认 16 位常驻内存（`cpu_offload`） | `95.37 GiB`（`128 GiB`） | `266.6 GiB` | `135,971` | `136.5` / `349.5 tok/s` | `3.51009`（基线） | `258/306`（84.31%，基线） |
| **192–256 GiB 内存**：本地转 `FP8`（`tools/quantize_ngram_ple.py`） | `47.68 GiB`（`64 GiB`） | **`170.2 GiB`** | `139,646` | **`150.0`** / **`367.4 tok/s`** | **`3.51167`**（`+0.045%`，`96.18%`） | `251/306`（82.03%，`p=0.31`） |
| **128 GiB 内存（无本地高速 NVMe）**：本地转 `NVFP4`（`tools/quantize_ngram_ple.py`） | `26.82 GiB`（`32 GiB`） | **`93.5 GiB`** | `140,871` | `145.1` / `365.8 tok/s` | `3.52623`（`+0.46%`，`95.31%`） | `256/306`（83.66%，`p=0.84`） |
| **64–96 GiB 内存 + NVMe**：16 位留存固态盘按需读取（`disk_offload` + `lazy`） | `95.37 GiB` 存固态盘（`32 GiB`） | **`40.9 GiB`** | **`143,321`** | `131.7` / `340.1 tok/s`（清空页缓存实测） | `3.51009`（权重逐位未改） | `258/306`（84.31%，权重逐位未改） |

*§单遍 `pass@1` 逐题配对，含 `medium` 档 `BFCL v4 Live`（`76`）、`IFBench`（`50`）、`GPQA Diamond`（`40`）、`LiveCodeBench v6`（`40`）、`AIME 2026`（`30`）与 `xhigh` 档 `RULER 32K/64K/112K`（`36`）、`LongBench-v2 short`（`30`）、`Video MP4 Temporal`（`4`）。`FP8` 嵌入表与本地 NUMA 主机 KV 配置参考 [`Qwen/Qwen3.8-Flash-Next-FP8`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next-FP8)、`llm-compressor#3469` 及 `vLLM` 官方 CPU KV 卸载文档。*

## 逐题配对精度评测（`128K` 上下文窗口，`0` 截断）

- **8 套官方全集基准（`reasoning_effort="xhigh"`，`2,343` 道独立题目）**：`GDN8Calib-FP32-MTPW4` 答对 **`2,037/2,343 (86.94%)`**，保留 16 位注意力的 `Intel/Qwen3.8-Flash-Next-W4A16-AutoRound` 答对 **`2,036/2,343 (86.90%)`**（差 `+0.04` 个百分点，95% 配对置信区间 `[-1.03, +1.12]` 个百分点，精确 McNemar `p = 1.0000`，差异不显著）。
- **全部配对评测（`2,725` 题次 = `2,489` 道 `xhigh` 档 + `236` 道 `medium` 档）**：`GDN8Calib-FP32-MTPW4` 答对 **`2,353/2,725 (86.35%)`**，上游 `Intel` W4A16 答对 **`2,349/2,725 (86.20%)`**（差 `+0.15` 个百分点，95% 配对置信区间 `[-0.91, +1.20]` 个百分点，精确 McNemar `p = 0.8376`，差异不显著）；`191,902` 词元 `80K` 困惑度 `3.51496 → 3.51009`（top-1 一致率 `96.31%`）。

| 评测集（题数 `N`） | 推理档位 | `Qwen3.8-Flash-Next` 官方 16 位浮点* | `Intel` W4A16 上游（`128K`） | **`GDN8Calib-FP32-MTPW4`（`128K` + `MTP-3`）** | McNemar `p` |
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

*\*官方 16 位浮点得分引自 [`Qwen/Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) 模型卡（多遍均值 `avg@K`；`—` 为未公布）。两列 W4A16 均在相同 `EvalScope` 单遍 `pass@1` 设置下逐题配对评测。†官方 `90.6%` 为全量 `MathVision` 无代码解释器得分。‡含 `BFCL v4 Live`（`62/76` 对 `62/76`）、`IFBench` 严格口径（`42/50` 对 `41/50`）、`GPQA Diamond`（`35/40` 对 `37/40`）、`LiveCodeBench`（`39/40` 对 `39/40`）与 `AIME 2026`（`27/30` 对 `25/30`）。*

## 严格同并发下的吞吐、TPOT 与 GPU 能耗实测

**实测硬件与运行配置**：`1 × NVIDIA A100-PCIE-80GB`（NVML 硬件累积能耗）、双路 Xeon 8358P（绑定本地 NUMA 内存，`95.37 GiB` 16 位 N-gram 嵌入表驻留主机锁页内存 + `128 GiB` 主机键值缓存）、原生 `vLLM v0.35.0`、`128K` 多模态开启、`--mamba-ssm-cache-dtype float32`、`0 GiB` 专家卸载、`reasoning_effort="xhigh"`。每行左右两侧客户端并发 `bs` 与提示词完全相同：

| 负载与相同并发（`reasoning_effort="xhigh"`） | `Intel` W4A16（无 MTP：`tok/s` · `TPOT` · `J/tok`） | **`GDN8Calib-FP32-MTPW4`（4 位 MTP-3：`tok/s` · `TPOT` · `J/tok`）** | 同并发变化（吞吐 / TPOT / 能耗） |
|---|---|---|---|
| `RULER`（`32K / 64K / 112K`，`bs=1`，`36`）¶ | `71.7 tok/s` · `—` · `—`（耗时 `73.8 min`） | **`140.2 tok/s` · `—` · `2.03 J/tok`**（耗时 `33.5 min`） | **`+95.5%` / `—` / `—`** |
| `IFBench` 真实题（`bs=1`） | `78.7` · `12.55 ms` · `3.32 J/tok` | **`138.7` · `7.07 ms` · `2.06 J/tok`** | **`+76.2%` / `-43.7%` / `-38.0%`** |
| `STEM` 推理（`bs=1` / `bs=4` / `bs=6`） | `78.3` / `233.8` / `332.1 tok/s` | **`124.5` / `333.4` / `423.1 tok/s`** | **`+59.1%` / `+42.6%` / `+27.4%`** |
| `IFBench` 真实题（`bs=4`） | `247.1` · `15.89 ms` · `1.16 J/tok` | **`335.8` · `10.55 ms` · `0.883 J/tok`** | **`+35.9%` / `-33.6%` / `-24.1%`** |
| `IFBench` 真实题（`bs=8`） | `372.4` · `19.67 ms` · `0.770 J/tok` | **`404.0` · `12.48 ms` · `0.729 J/tok`** | **`+8.5%` / `-36.6%` / `-5.3%`** |
| `RealWorldQA`（`bs=8`，`765` 题） | `380.1` · `17.5 ms` · `0.778 J/tok` | `373.3` · **`10.7 ms`** · `0.795 J/tok` | `-1.8%` / **`-38.8%`** / `+2.2%` |
| `STEM` 推理（`bs=8`） | `410.2` · `19.08 ms` · `0.726 J/tok` | `394.7` · **`13.66 ms`** · `0.737 J/tok` | `-3.8%` / **`-28.4%`** / `+1.4%` |
| `IFBench` 真实题（`bs=10`）‖ | `444.1` · `20.25 ms` · `0.670 J/tok` | `424.5` · **`12.48 ms`** · `0.696 J/tok` | `-4.4%` / **`-38.4%`** / `+3.8%` |
| `STEM` 推理（`bs=10`）‖ | `481.5` · `20.34 ms` · `0.623 J/tok` | `384.0` · **`12.90 ms`** · `0.771 J/tok` | `-20.2%` / **`-36.6%`** / `+23.8%` |

## 快速开始

```bash
set -euo pipefail
BASE=/models/qwen38-base DELTA=/models/qwen38-gdn8calib-delta MODEL=/models/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4

# 1. 下载本增量权重并仅按需拉取上游未改动的两个文件（model-00016/00017-of-00017.safetensors）与分词器（节省 78.4 GiB 流量）
modelscope download --model "${QWEN38_GDN8_DELTA_MS_REPO:-QoHpKY/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4}" --local_dir "$DELTA"
(cd "$DELTA" && sha256sum -c SHA256SUMS)
modelscope download --model Intel/Qwen3.8-Flash-Next-W4A16-AutoRound --include 'model-00016*' 'model-00017*' '*.json' '*.jinja' '*.txt' 'merges*' 'vocab*' --local_dir "$BASE"
python3 "$DELTA/tools/assemble_overlay.py" --preset gdn8calib-mtpw4 --base-dir "$BASE" --delta-dir "$DELTA" --output-dir "$MODEL"

# 2. 可选（128-256 GiB 内存且无本地高速 NVMe）：将 N-gram 嵌入表文件就地转为 FP8（47.68 GiB）或 NVFP4（26.82 GiB）
# python3 "$DELTA/tools/quantize_ngram_ple.py" --source-dir "$MODEL" --output-dir /models/ple-fp8 --format fp8 --patch-overlay-dir "$MODEL"

# 3. 启动容器（如需 41 GiB NVMe 按需读取模式，先 export QWEN38_ENGRAM_CONFIG='{"disk_offload":true}' QWEN38_LOAD_STRATEGY=lazy QWEN38_KV_OFFLOAD_GB=32 QWEN38_SHM_SIZE=48g QWEN38_MEM_LIMIT=96g）
export QWEN38_MODEL_DIR="$MODEL" QWEN38_NUMA_MEM_NODE=1
docker compose -f "$DELTA/deploy/compose.a100_80gb_128k_mm_gdn8calib_mtpw4.yaml" up --no-start
docker update --cpuset-mems "$QWEN38_NUMA_MEM_NODE" qwen38-vllm && docker start qwen38-vllm
```

- **使用提示与许可协议**：¶`RULER` 对照组运行于 `1 Hz` NVML 采集接入前。‖`bs=10` 下无 MTP 的 `Intel` 启用 `--max-num-seqs 16`，4 位 `MTP-3` 为 `--max-num-seqs 8`。`FP8` 嵌入表与本地 NUMA 主机 KV 实践参考 `Qwen/Qwen3.8-Flash-Next-FP8`、`llm-compressor#3469` 与 `vLLM` 文档。`1–8` 路并发保持静态 `MTP-3`（动态步数表在 80 GB 显存下实测降速 `45.9%–56.1%`）；纯文档问答轮次请不传 `tools` 或传入 `tool_choice="none"`（上游 `vLLM` [#57541](https://github.com/vllm-project/vllm/issues/57541)）。校验见 [`SHA256SUMS`](SHA256SUMS)，溯源见 [`DERIVATION.txt`](DERIVATION.txt)。权重遵循 **[Qwen Community License 1.0](LICENSE)**，`tools/` 与 [`walle2077/qwen38-flash-quant`](https://github.com/walle2077/qwen38-flash-quant) 采用 **[Apache-2.0](tools/LICENSE-Apache-2.0)** 许可；联系邮箱：[hel978961@gmail.com](mailto:hel978961@gmail.com)。
