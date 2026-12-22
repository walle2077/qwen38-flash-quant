# Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4

[English](README.md) | **简体中文** · **代码与评测**：[GitHub（`walle2077/qwen38-flash-quant`）](https://github.com/walle2077/qwen38-flash-quant) · **权重仓库**：[HuggingFace](https://huggingface.co/nh567/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4) · [魔搭 ModelScope](https://modelscope.cn/models/QoHpKY/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4)

> **面向单张 80 GB 显卡 `128K` 多模态部署的增量权重**：需叠加于 [`Intel/Qwen3.8-Flash-Next-W4A16-AutoRound`](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound)（提交 `4c67bf686b7f7fd386bae6b07ab59e8ff1d5b897`）之上使用，运行期复用上游未改动的 `00016`（N-gram 嵌入表）与 `00017`（词嵌入、输出头与视觉编码器）分片及分词器文件（上游无 `00002` 号分片）。
> - **显存占用**：加载权重后占 `67.80 GiB`（留出 `7.10 GiB` 即 `135,971` 个 GPU 键值词元，`0 GiB` 专家卸载）。
> - **主机物理内存**：将 `95.37 GiB` N-gram 嵌入表卸载至处理器内存并启用 `--kv-offloading-size 128` 时，活跃物理内存需 `>= 262 GiB`（建议配备 `320–384 GiB`，物理内存较小者请按比例调低 `--kv-offloading-size`）。

## 权重量化摘要

- **4 位 `MTP-3` 草稿专家（缩减 `3.47 GiB`，`model_extra_tensors.safetensors` 从 `4.86` 降至 `1.39 GiB`）**：在 `[-8, +7]` 范围内采用 25 点均方误差裁剪 4 位对称量化（`W4A16`，`group_size=128`）量化 `512` 个路由草稿专家（权重信噪比 `19.23 dB`，编程任务接受率 `54.0%`）。
- **激活校准 8 位混合注意力（缩减 `2.43 GiB`，从 `4.98` 降至 `2.55 GiB`）**：使用 `256` 条经去重核查的公开训练集多模态样本，对 `108` 个 `GatedDeltaNet`（`in_proj_qkv`、`in_proj_z`、`out_proj`）与 `48` 个 `QSA`（`q/k/v/o_proj`）投影矩阵执行比例尺直接对齐 `bfloat16` 的 Cholesky GPTQ 8 位对称量化（`W8A16`，`group_size=128`；在 `32` 条留出校验样本上的层输出平均信噪比为 `50.42 dB`）。
- **保留原位宽模块**：`GatedDeltaNet` 衰减与写入步长门控（`in_proj_a/b`、`A_log`、`dt_bias`、`conv1d`）、稀疏注意力检索器 `indexer`、`visual.*`、`shared_expert`、`hyper_connection*`、`embed_tokens` 与 `lm_head` 保持 16/32 位浮点，运行期启用 `--mamba-ssm-cache-dtype float32`。

## 逐题配对精度评测（`128K` 上下文窗口，`0` 截断）

- **8 套官方全集基准（`reasoning_effort="xhigh"`，`2,343` 道独立题目）**：本模型答对 **`2,037/2,343 (86.94%)`**，保留 16 位注意力的 `Intel/Qwen3.8-Flash-Next-W4A16-AutoRound` 基线答对 **`2,036/2,343 (86.90%)`**（差 `+0.04` 个百分点，95% 配对 Wald 置信区间 `[-1.03, +1.12]` 个百分点，精确 McNemar `p = 1.0000`，差异不显著）。
- **全部配对评测（`2,725` 题次 = `2,489` 道 `xhigh` 档题目 + `236` 道 `medium` 档题目）**：本模型答对 **`2,353/2,725 (86.35%)`**，基线答对 **`2,349/2,725 (86.20%)`**（差 `+0.15` 个百分点，95% 配对 Wald 置信区间 `[-0.91, +1.20]` 个百分点，精确 McNemar `p = 0.8376`，差异不显著）。
- **80K 教师强制对数概率评测（`191,902` 个词元）**：总体困惑度从 `3.51496` 变为 `3.51009`（`-0.14%`），`48K–80K+` 区段困惑度从 `4.16050` 变为 `4.16159`，最大概率词元（top-1 token）一致率为 `96.31%`（`184,826/191,902`）。

| 评测集（题数 `N`） | 推理档位 | `Qwen3.8-Flash-Next` 官方 16 位浮点* | `Intel` W4A16 基线（`128K`） | **本模型（`128K` + `MTP-3`）** | McNemar `p` |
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

*\*官方 16 位浮点得分引自 [`Qwen/Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) 模型卡（官方多轮评测框架；`—` 为该模型卡未公布）。两列 W4A16 均在相同 `EvalScope` 单遍设置下逐题配对评测。†官方 `90.6%` 为全量 `MathVision` 无代码解释器得分（启用代码解释器为 `95.7%`）。‡含 `BFCL v4 Live`（`62/76` 对 `62/76`）、`IFBench` 严格口径（`42/50` 对 `41/50`）、`GPQA Diamond`（`35/40` 对 `37/40`）、`LiveCodeBench v6`（`39/40` 对 `39/40`）与 `AIME 2026`（`27/30` 对 `25/30`）。*

## 单张 A100 80GB 吞吐与 GPU 能耗实测（`vLLM v0.35.0`）

下表在同一张 NVIDIA A100 80GB PCIe 上，对比 `Intel/Qwen3.8-Flash-Next-W4A16-AutoRound`（`128K` 多模态、未启用 MTP、`0 GiB` 卸载）与本模型（`128K` 多模态、启用 4 位 `MTP-3`、`0 GiB` 卸载并绑定本地 NUMA 内存）在 **`reasoning_effort="xhigh"`** 同题集评测中的实测表现（`128 GiB` 主机内存键值缓存；`Intel` 若启用 16 位 `MTP-3` 需至少开启 `5 GiB` UVA 专家卸载，`vllm bench serve` `len8k` `8` 并发吞吐会从 `150.8` 降至 `55.7 tok/s`）：

| 评测集（`reasoning_effort="xhigh"`） | `Intel` W4A16 基线（无 MTP，并发 `bs`，窗口题数） | **本模型（4 位 MTP-3，并发 `bs`，窗口题数）** | MTP 接受率（`tau`） | 实测部署差异 |
|---|---|---|---:|---|
| `RULER`（`32K / 64K / 112K`） | `71.7 tok/s`（`bs=1`，`36/36`，耗时 `73.8 min`） | **`140.2 tok/s`**（`bs=1`，`36/36`，耗时 `33.5 min`，`2.03 J/tok`） | — | 同为 `bs=1` 下 **`+95.5%` 吞吐** |
| `MathVision testmini` | `285.5 tok/s` / `17.5 ms` / `1.02 J/tok`（`bs=5`，`304/304`） | **`418.5 tok/s` / `8.59 ms` / `0.710 J/tok`**（`bs=6`，`304/304`） | `52.1%` (`2.56`) | **`+46.6%` 吞吐，`-30.1%` J/tok** |
| `IFEval` | `297.3 tok/s` / `17.5 ms` / `0.98 J/tok`（`bs=6`，`491/541`） | **`416.9 tok/s` / `16.2 ms` / `0.707 J/tok`**（`bs=8`，`541/541`） | `49.5%` (`2.48`) | **`+40.2%` 吞吐，`-27.9%` J/tok** |
| `AIME 2025 + AIME 2026` | `233.0 tok/s` / `17.5 ms` / `1.21 J/tok`（`bs=6`，`30/60`） | **`276.0 tok/s` / `5.77 ms` / `1.07 J/tok`**（`bs=3`，`60/60`） | `47.8%` (`2.43`) | `bs=3` 对比 `bs=6` **`+18.5%` 吞吐** |
| `GPQA Diamond + LiveCodeBench v6` | `241.1 tok/s` / `17.5 ms` / `1.18 J/tok` (`bs=4`，`175/373`) | **`244.0 tok/s` / `10.4 ms` / `1.20 J/tok`** (`bs=3`，`373/373`) | `42.8%` (`2.29`) | `bs=3` 下 **中位 TPOT 降低 `40.7%`** |
| `RealWorldQA` | `380.1 tok/s` / `17.5 ms` / `0.78 J/tok` (`bs=8`，`725/765`) | **`373.3 tok/s` / `10.7 ms` / `0.795 J/tok`** (`bs=8`，`765/765`) | `49.2%` (`2.48`) | 吞吐差 `-1.8%`，**中位 TPOT 降低 `38.8%`** |
| `IFBench` | **`445.7 tok/s`** / `17.8 ms` / **`0.664 J/tok`** (`bs=10`，`250/300`) | `364.0 tok/s` / `15.8 ms` / `0.814 J/tok` (`bs=5`，`300/300`) | `46.9%` (`2.41`) | `>= 8–10` 并发短提示词批处理建议关闭 MTP |

- **固定 768 输出词元（`reasoning_effort="xhigh"`）并发扩展实测（本模型）**：`bs=1` 为 `147.01 tok/s`（客户端 `TPOT 6.55 ms`，`MTP-3` 接受率 `50.71%`，`2.12 J/tok`）· `bs=4` 为 `305.92 tok/s`（`TPOT 11.26 ms`，`37.32%`，`1.03 J/tok`）· `bs=8` 为 `355.58 tok/s`（`TPOT 11.67 ms`，`36.74%`，`0.872 J/tok`）。
- **2,725 题次配对评测全程硬件能耗（`17.02` 活跃小时，服务端生成 `17,458,319` 个词元）**：平均输出吞吐 `285.0 tok/s`，GPU 能耗 `4.997 kWh`（`1.030 J/tok`）。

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

# 2. 用硬链接组装完整目录（同一文件系统无额外占用，兼容 Docker 单目录挂载）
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

- **使用提示**：(1) `1–6` 路交互/Agent 与长上下文负载保持开启 `MTP-3`；仅在 `>= 8–10` 并发短提示词离线批处理时移除 `--speculative-config`。(2) 纯文档问答轮次请不传 `tools` 或传入 `tool_choice="none"`（上游 `vLLM` [#57541](https://github.com/vllm-project/vllm/issues/57541)）。
- **校验、许可与联系方式**：文件校验见 [`SHA256SUMS`](SHA256SUMS)，派生溯源见 [`DERIVATION.txt`](DERIVATION.txt)。权重遵循 **[Qwen Community License 1.0](LICENSE)**，配套代码仓库 [`walle2077/qwen38-flash-quant`](https://github.com/walle2077/qwen38-flash-quant) 采用 **Apache-2.0** 许可；联系邮箱：[hel978961@gmail.com](mailto:hel978961@gmail.com)。
