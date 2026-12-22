# Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4

[English](README.md) | **简体中文**

> **面向单张 80GB 显卡 `128K` 多模态部署的增量权重**：需配合 [`Intel/Qwen3.8-Flash-Next-W4A16-AutoRound`](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound)（提交 `4c67bf686b7f7fd386bae6b07ab59e8ff1d5b897`）使用，运行时复用上游未改动的 `00016`（N-gram 词表）与 `00017`（词嵌入、输出头与视觉编码器）分片及分词器文件（上游无 `00002` 号分片）。
> - **显存占用**：加载后 `67.80 GiB`（留出 `7.10 GiB` 即 `135,971` 个 GPU 键值词元，`0` 专家卸载）。
> - **主机物理内存**：开启 `95.37 GiB` CPU N-gram 词表卸载与 `--kv-offloading-size 128` 时活跃物理内存需 `>= 262 GiB`（建议 `320–384 GiB`，内存较小者请按比例调低 `--kv-offloading-size`）。

## 量化改动摘要

- **4 位 `MTP-3` 草稿专家（省 `3.47 GiB`，侧车 `4.86 → 1.39 GiB`）**：对 `512` 个路由草稿专家采用 25 点 `[-8, +7]` 均方误差裁剪 `W4A16 g128`（信噪比 `19.23 dB`，代码任务接受率 `54.0%`）。
- **校准 8 位混合注意力（省 `2.43 GiB`，`4.98 → 2.55 GiB`）**：使用 `256` 条经去重核查的公开训练集多模态样本，对 `108` 个 `GatedDeltaNet`（`in_proj_qkv`、`in_proj_z`、`out_proj`）与 `48` 个 `QSA`（`q/k/v/o_proj`）矩阵执行原生 `bfloat16` 比例尺 Cholesky GPTQ `W8A16 g128`（开发集输出均信噪比 `50.42 dB`）。
- **保留高精度模块**：`GatedDeltaNet` 衰减与写入门控（`in_proj_a/b`、`A_log`、`dt_bias`、`conv1d`）、稀疏 `indexer`、`visual.*`、`shared_expert`、`hyper_connection*`、`embed_tokens` 与 `lm_head` 保持 16/32 位精度，运行期启用 `--mamba-ssm-cache-dtype float32`。

## 精度对比（`128K` 完整窗口，`0` 截断）

- **8 套官方 `xhigh` 全集（`2,343` 题）**：本模型 **`2,037/2,343 (86.94%)`** 对比未压注意力 `Intel` W4A16 基线 **`2,036/2,343 (86.90%)`**（差 `+0.04` 个百分点，95% 配对 Wald 置信区间 `[-1.03, +1.12]` 个百分点，精确 McNemar `p = 1.0000`）。
- **全部配对评测（`2,725` 题次，含 `medium` 档）**：**`2,353/2,725 (86.35%)`** 对比 **`2,349/2,725 (86.20%)`**（差 `+0.15` 个百分点，95% 配对 Wald 置信区间 `[-0.91, +1.20]` 个百分点，精确 McNemar `p = 0.8376`）。
- **80K 教师强制保真度（`191,902` 词元）**：总体困惑度 `3.51496 → 3.51009`（`-0.14%`），`48K–80K+` 段困惑度 `4.16050 → 4.16159`，首选词元一致率 `96.31%`（`184,826/191,902`）。

| 评测集（`xhigh`，`N`） | `Qwen3.8-Flash-Next` 官方 16 位浮点* | `Intel` W4A16 基线（`128K`） | **本模型（`128K` + `MTP-3`）** | McNemar `p` |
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

*\*官方 16 位浮点分数引自 [`Qwen/Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) 模型卡（官方多轮评测口径；`—` 为未公布）。两列 W4A16 均按相同 `EvalScope` 单遍设置逐题配对实测。†官方 `90.6%` 为全量 `MathVision` 无代码解释器得分（含代码解释器为 `95.7%`）。*

## 单张 A100 80GB 吞吐与能耗实测（`vLLM v0.35.0`）

同一张 NVIDIA A100 80GB PCIe（`128 GiB` 主机内存键值缓冲）实测。`Intel` W4A16 在 80 GB 显存零卸载下无法同时装入 `128K` 多模态与 16 位 `MTP-3`（开启最低 `5 GiB` UVA 卸载会使 `len8k_c8` 吞吐从 `150.8` 跌至 `55.7 tok/s`）：

| 负载场景 | `Intel` 128K 基线（无 MTP，`0` 卸载） | **本模型（4 位 MTP-3，`0` 卸载）** | MTP 接受率（`tau`） | 实测变化 |
|---|---|---|---:|---|
| 单流解码（`c=1`） | `75.4 tok/s`（`TPOT 12.6 ms`，`len1k`） | **`147.0 tok/s`**（`TPOT 6.55 ms`，768 词元 `xhigh`，`2.12 J/tok`） | `50.7%` (`2.52`) | **`1.95×` 吞吐** |
| 固定并发（`c=4` / `c=8`） | `150.8 tok/s`（`c=8`，`len8k`） | **`305.9 tok/s`**（`c=4`，`1.03 J/tok`）/ **`355.6 tok/s`**（`c=8`，`0.872 J/tok`） | `37.3% / 36.7%` | 免除 PCIe 专家卸载 |
| `RULER 32K–112K`（`c=1`，`36/36`） | `71.7 tok/s`（`73.8 min`） | **`140.2 tok/s`**（`33.5 min`，`2.03 J/tok`） | — | **`+95.5%` 吞吐** |
| `MathVision`（`304/304`） | `285.5 tok/s` / `17.5 ms` / `1.02 J/tok`（`bs=5`） | **`418.5 tok/s` / `8.59 ms` / `0.710 J/tok`**（`bs=6`） | `52.1%` (`2.56`) | **`+46.6%` 吞吐，`-30.1%` 单词元能耗** |
| `IFEval`（`xhigh`） | `297.3 tok/s` / `17.5 ms` / `0.98 J/tok`（`bs=6`） | **`416.9 tok/s` / `16.2 ms` / `0.707 J/tok`**（`bs=8`） | `49.5%` (`2.48`) | **`+40.2%` 吞吐，`-27.9%` 单词元能耗** |
| `AIME 2025+2026`（`xhigh`） | `233.0 tok/s` / `17.5 ms` / `1.21 J/tok`（`bs=6`） | **`276.0 tok/s` / `5.77 ms` / `1.07 J/tok`**（`bs=3`） | `47.8%` (`2.43`) | 半并发下 **`+18.5%` 吞吐** |
| `RealWorldQA`（同为 `bs=8`） | `380.1 tok/s` / `17.5 ms` / `0.78 J/tok` | **`373.3 tok/s` / `10.7 ms` / `0.795 J/tok`** | `49.2%` (`2.48`) | **`-38.8%` 单步延迟** |
| `IFBench`（高并发无 MTP 对比 `bs=5`） | **`445.7 tok/s`** / `17.8 ms` / **`0.664 J/tok`**（`bs=10`） | `364.0 tok/s` / `15.8 ms` / `0.814 J/tok` (`bs=5`) | `46.9%` (`2.41`) | `>=8–10` 路短提示词批处理建议关 MTP |

*阶段 5 全程 `17.02` 活跃小时（生成 `1,746 万` 词元）：平均吞吐 `285.0 tok/s`，GPU 总能耗 `4.997 kWh`（`1.030 J/tok`）。*

## 快速开始

```bash
set -euo pipefail
BASE=/models/qwen38-base
DELTA=/models/qwen38-gdn8calib-delta
MODEL=/models/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4

# 1. 下载基础权重与本增量包（HuggingFace 用户可改用 hf download nh567/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4）
modelscope download --model Intel/Qwen3.8-Flash-Next-W4A16-AutoRound --local_dir "$BASE"
modelscope download --model "${QWEN38_GDN8_DELTA_MS_REPO:-QoHpKY/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4}" --local_dir "$DELTA"
(cd "$DELTA" && sha256sum -c SHA256SUMS)

# 2. 硬链接拼装（同一文件系统零额外占用，兼容 Docker 单目录挂载）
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

# 3. 通过 Docker Compose 启动（默认绑定 127.0.0.1:6004，启动前先绑定 GPU 所属本地 NUMA 节点）
export QWEN38_MODEL_DIR="$MODEL"
export QWEN38_NUMA_MEM_NODE=1
docker compose -f "$DELTA/deploy/compose.a100_80gb_128k_mm_gdn8calib_mtpw4.yaml" up --no-start
docker update --cpuset-mems "$QWEN38_NUMA_MEM_NODE" qwen38-vllm
docker start qwen38-vllm
```

- **使用提示**：(1) `1–6` 路交互/Agent 与长上下文负载保持开启 `MTP-3`；仅在 `>=8–10` 路短提示词离线批处理时去掉 `--speculative-config`。(2) 纯文档解释轮次请不传 `tools` 或传 `tool_choice="none"`（上游 `vLLM` [#57541](https://github.com/vllm-project/vllm/issues/57541)）。
- **校验与许可**：文件校验见 [`SHA256SUMS`](SHA256SUMS)，派生溯源见 [`DERIVATION.txt`](DERIVATION.txt)。权重遵循 **[Qwen Community License 1.0](LICENSE)**，配套代码仓库 [`walle2077/qwen38-flash-quant`](https://github.com/walle2077/qwen38-flash-quant) 采用 **Apache-2.0** 许可。
