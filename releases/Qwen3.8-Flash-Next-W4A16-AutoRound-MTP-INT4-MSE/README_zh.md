# Qwen3.8-Flash-Next-W4A16-AutoRound-MTP-INT4-MSE（`1.39 GiB` 增量权重）

[English](README.md) | **简体中文** · **代码与脚本**：[GitHub（`walle2077/qwen38-flash-quant`）](https://github.com/walle2077/qwen38-flash-quant) · **权重仓库**：[HuggingFace](https://huggingface.co/nh567/Qwen3.8-Flash-Next-W4A16-AutoRound-MTP-INT4-MSE) · [魔搭 ModelScope](https://modelscope.cn/models/QoHpKY/Qwen3.8-Flash-Next-W4A16-AutoRound-MTP-INT4-MSE)

> **增量权重说明**：需叠加于 [`Intel/Qwen3.8-Flash-Next-W4A16-AutoRound`](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound)（提交 `4c67bf686b7f7fd386bae6b07ab59e8ff1d5b897`）之上使用。本包替换 `model_extra_tensors.safetensors`（从 `4.86` 降至 `1.39 GiB`，**缩减 `3.47 GiB` 显存**）与 3 个 JSON 元数据文件，主干 48 层权重保持不变。将 `95.37 GiB` 的 N-gram 嵌入表卸载至处理器内存并在处理器内存中分配 `128 GiB` 键值缓存时，活跃物理内存需 `>= 262 GiB`（建议配备 `320–384 GiB`，物理内存较小者请按比例调低 `--kv-offloading-size`）。

## 方案简介

- **量化方法**：在 `[-8, +7]` 满量程上执行 25 点均方误差（MSE）裁剪搜索（`alpha in [0.64, 1.00]`），仅将 `512` 个 `MTP-3` 草稿路由专家（`1,536` 个矩阵，`2.52B` 参数，`4.69 → 1.22 GiB`）量化为 GPTQ-Marlin 4 位对称格式（`W4A16`，`group_size=128`），目标主干模型权重未改动。
- **适用硬件**：单张 `94–96 GB` 显卡（`H20 96GB` / `H100 NVL 94GB` 运行 `128K` 多模态，额外释放约 `65K` 个 BF16 键值词元）或单张 `80 GB` 显卡（`A100` / `H800` 在 `0 GiB` 专家卸载下运行 `64K` 纯文本 `MTP-3`）。如需在单张 `80 GB` 显卡上运行 `128K` 多模态，请使用 [`Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4`](https://modelscope.cn/models/QoHpKY/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4)。

## 实测结果（单张 NVIDIA A100 80GB PCIe，`vLLM v0.35.0`）

### 1. 权重重构精度（全部 `512` 个 MTP 专家，`2,516,582,400` 个参数）

| 量化方法（`W4A16`，`group_size=128`） | 归一化均方根误差 NRMSE ↓ | 信噪比 SNR (dB) ↑ | 余弦相似度 ↑ | 相对平均绝对误差 ↓ |
|---|---:|---:|---:|---:|
| 无裁剪就近取整（RTN，`scale = amax(|w|) / 7.0`） | 0.127314 | 17.902 | 0.991997 | 13.50% |
| **25 点 `[-8, +7]` 均方误差裁剪（本仓库权重）** | **0.109306 (-14.1%)** | **19.227 (+1.33 dB)** | **0.994008** | **11.16% (-17.4%)** |

### 2. 端到端吞吐与投机接受率（`--language-model-only`）

编程、SQL 与重构任务采用默认思考模式与贪婪解码（`temperature=0.0`，`max_tokens=600`）；`sharegpt` 列为 `vllm bench serve` 在并发 `1` 与 `16` 下的实测值（详见 [`evidence/a100_80gb_benchmarks.md`](evidence/a100_80gb_benchmarks.md)）：

| 配置 | `model_extra_tensors` | 专家卸载 | 上下文 | MTP-3 接受率（`tau`） | Python 编程（3 项范围） | `sharegpt` `c=1`（`TPOT p50`） | `sharegpt` `c=16`（`TPOT p50`） |
|---|---:|---:|---:|---:|---:|---:|---:|
| 无 MTP 基线（纯文本） | — | 0 GiB | 128K | — (`1.00`) | 79.6 tok/s | 75.6 (`12.2 ms`) | 190.6 (`54.4 ms`) |
| 16 位浮点 MTP-3（最低可启动卸载） | 4.86 GiB | 5 GiB UVA | 128K | 53.7% (`2.61`) | 76.6 tok/s | — | 116.7 |
| 无裁剪 RTN INT4 MTP-3（`absmax / 7.0`） | 1.39 GiB | 0 GiB | 64K | 47.2% (`2.41`) | 131.2 (`121.6–147.1`) | 115.9 (`8.1 ms`) | 234.7 (`11.6 ms`) |
| **25 点均方误差 INT4 MTP-3（本仓库权重）** | **1.39 GiB** | **0 GiB** | **64K** | **54.0% (`2.62`)** | **140.4 (`133.7–160.5`)** | **116.1 (`8.1 ms`)** | **230.0 (`10.9 ms`)** |

## 快速开始

```bash
set -euo pipefail
BASE=/models/qwen38-base
DELTA=/models/qwen38-mtp-int4-mse-delta
MODEL=/models/qwen38-w4a16-mtpmse

# 1. 下载基础权重与本增量包（HuggingFace 用户可改用 hf download nh567/Qwen3.8-Flash-Next-W4A16-AutoRound-MTP-INT4-MSE）
modelscope download --model Intel/Qwen3.8-Flash-Next-W4A16-AutoRound --local_dir "$BASE"
modelscope download --model "${QWEN38_MTP_DELTA_MS_REPO:-QoHpKY/Qwen3.8-Flash-Next-W4A16-AutoRound-MTP-INT4-MSE}" --local_dir "$DELTA"
(cd "$DELTA" && sha256sum -c SHA256SUMS)

# 2. 用硬链接组装完整目录（同一文件系统无额外占用，兼容 Docker 单目录挂载）
rm -rf "$MODEL" && mkdir -p "$MODEL"
for f in "$BASE"/*; do [ -f "$f" ] && (ln -f "$f" "$MODEL/$(basename "$f")" 2>/dev/null || cp -p "$f" "$MODEL/$(basename "$f")"); done
for name in model_extra_tensors.safetensors config.json quantization_config.json model.safetensors.index.json; do
  rm -f "$MODEL/$name" && (ln -f "$DELTA/$name" "$MODEL/$name" 2>/dev/null || cp -p "$DELTA/$name" "$MODEL/$name")
done

# 3. 启动 vLLM v0.35.0（80 GB 显卡 64K 纯文本；94-96 GB 显卡去掉 --language-model-only 可开 128K 多模态）
numactl --cpunodebind=1 --membind=1 \
vllm serve "$MODEL" \
  --served-model-name Qwen3.8-Flash-Next-W4A16-AutoRound \
  --language-model-only --max-model-len 65536 --gpu-memory-utilization 0.99 --max-num-seqs 16 \
  --enable-prefix-caching \
  --engram-config '{"cpu_offload":true,"dp_shared_memory":false,"use_thp":true}' \
  --kv-offloading-backend native --kv-offloading-size 128 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}' \
  --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder
```

## 复现、许可与联系方式

- 从基础权重重新导出（单张 GPU 约 15 秒）：`python3 tools/quantize_mtp_mse_w4a16.py --source-dir "$BASE" --delta-dir "$DELTA" --overlay-dir "$MODEL"`。校验清单见 [`SHA256SUMS`](SHA256SUMS)，派生记录见 [`DERIVATION.txt`](DERIVATION.txt)，分项基准记录见 [`evidence/`](evidence/)。
- **许可协议**：权重与配置文件继承上游 **[Qwen Community License 1.0](LICENSE)**；`tools/quantize_mtp_mse_w4a16.py` 及配套代码仓库 [`walle2077/qwen38-flash-quant`](https://github.com/walle2077/qwen38-flash-quant) 采用 **[Apache-2.0](tools/LICENSE-Apache-2.0)** 许可。
- **联系邮箱**：[hel978961@gmail.com](mailto:hel978961@gmail.com)。
