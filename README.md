# qwen38-flash-quant

[Intel/Qwen3.8-Flash-Next-W4A16-AutoRound](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound) 在 `vLLM v0.35.0` 上面向 80GB 与 96GB 显卡的两套量化产出、硬件部署配置与配对评测工具。设计依据、算子限制与踩坑记录见 [`docs/quantization_rationale_and_pitfalls.md`](docs/quantization_rationale_and_pitfalls.md)。

## 硬件选型与两套开源产出

[Intel/Qwen3.8-Flash-Next-W4A16-AutoRound](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound) 原始权重共 `168.74 GiB`：其中 `95.37 GiB` 的 N-gram `per_layer_embeddings` 驻留主机内存，`58.45 GiB` 的主干 4 位专家与 `14.92 GiB` 的 16 位模块驻留显存。在单张 80GB 显卡上同时开启多模态视觉编码器、`128K` 上下文、`float32` 循环记忆与 `4.69 GiB` 16 位 `MTP-3` 草稿头时，冷启动权重达 `~74.5 GiB`，零专家卸载下无法留出 `128K` 所需的 KV 空间；一旦开启 `5 GiB` PCIe 专家卸载，多路吞吐下降约 `63%`。

| 目标硬件与场景 | 选用模型 | 改动范围与显存变化 | 单卡 A100 80GB / H20 96GB 实测表现 |
|---|---|---|---|
| **96GB 显卡（`1×H20` / `2×H20`）128K 多模态**，或 **80GB A100 64K 纯文本** | **无损 4 位 MTP-3 草稿头加速补丁模型**（[`releases/Qwen3.8-Flash-Next-W4A16-AutoRound-MTP-INT4-MSE/`](releases/Qwen3.8-Flash-Next-W4A16-AutoRound-MTP-INT4-MSE/)，`1.39 GiB` 增量补丁） | 主干 `125B` 权重与视觉编码器零改动；仅把 `MTP-3` 的 `512` 个路由专家从 16 位压为 25 点均方误差裁剪 `W4A16 g128`（`4.69 -> 1.22 GiB`，省 `3.47 GiB`），经标准拒绝采样验证后输出分布与原模型数学一致 | `MTP-3` 接受率恢复至 16 位水平（`54.0%`，朴素 `absmax / 7` RTN 为 `47.2%`）；A100 64K 纯文本零卸载单流代码生成从 `79.6` 升至 `140.4~160.5 tok/s` |
| **单卡 80GB 显卡（A100 / H800 80GB）128K 全多模态 + 32 位循环记忆** | **单卡 A100 80GB 128K 多模态 8 位注意力校准模型**（[`releases/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4/`](releases/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4/)） | 叠加上述 4 位 `MTP-3` 补丁，并用 `256` 条与评测集零重叠的公开训练集多模态样本采集激活海森矩阵，把 `36` 层 `GatedDeltaNet`（`108` 个投影矩阵）与 `12` 层稀疏注意力（`48` 个投影矩阵）压为原生 `bfloat16` 比例尺 Cholesky GPTQ `W8A16 g128`（`4.98 -> 2.55 GiB`，再省 `2.43 GiB`），同时保持 `--mamba-ssm-cache-dtype float32` | 加载显存 `67.80 GiB`，留出 `7.10 GiB` GPU KV（`135,971` 词元）+ `128 GiB` 主机内存 KV；`80K` 困惑度 `3.51496 -> 3.51009`（`-0.138%`）；`2,725` 题全量配对评测 `2,353/2,725`（`86.35%`）对未压注意力对照 `2,349/2,725`（`86.20%`，`McNemar p = 0.8380`，`0` 截断）；`xhigh` 流式吞吐 `c=1: 147.0`、`c=4: 305.9`、`c=8: 355.6 tok/s`，`17.02h` 全量实测均速 `285.0 tok/s`（`1.030 J/tok` GPU） |

## 部署时读配置看不出来的三项运行约束

1. **必须在容器 `PID 1` 启动前锁死 GPU 所属的本地 NUMA 内存节点**：`95.37 GiB` 的 N-gram 词表与 `128 GiB` 的主机 KV 缓存在 `EngineCore` 初始化时完成缺页分配。事后修改 `cpuset` 不会迁移已分配页，跨插槽 UPI 访问会把高并发吞吐拖慢 `15%–25%`。启动顺序：
   ```bash
   docker compose -f deploy/compose.a100_80gb_128k_mm_gdn8calib_mtpw4.yaml up --no-start
   docker update --cpuset-mems "${QWEN38_NUMA_MEM_NODE:-1}" qwen38-vllm
   docker start qwen38-vllm
   ```
2. **`MTP-3` 在单卡 MoE 上的并发交叉点**：开启 `MTP-3` 会增加第 `13` 层稀疏注意力草稿 KV（每词元 KV 占用从 `38.4 KB` 增至 `56.1 KB`），并在每步验证 `4` 个词元时激活更多专家。在 `1` 至 `4` 路交互/Agent 负载及长思考 `xhigh` 任务上，`MTP-3` 把单流速度从 `~77 tok/s` 提至 `147.0 tok/s`（`+91%`）、`4` 路提至 `305.9 tok/s`；但在 `8` 至 `10` 路及以上的短提示词 `xhigh`（`temperature=1.0`）离线批处理时，关闭 `--speculative-config` 并把 `--max-num-seqs` 放到 `12` 至 `16` 吞吐更高（实测 `~445.7 tok/s` 对比开启 `MTP-3` 的 `~364 tok/s`）。
3. **上游 `vLLM v0.35.0` `--tool-call-parser qwen3_coder` 的文本误提取边界（Issue #58147）**：当请求携带 `tools` 且 `tool_choice="auto"` 时，`qwen3_coder` 的正则解析器会把正文中完整闭合的 `<tool_call><function=...></function></tool_call>` 字面量当作真实工具调用提取，即使该片段位于 Markdown 代码块内。不需要工具调用的纯解释轮次不要传 `tools`，或传入 `tool_choice="none"`。
