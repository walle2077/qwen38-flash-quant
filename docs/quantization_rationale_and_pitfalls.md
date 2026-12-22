# 权重压缩选型依据、文献核查与 `vLLM v0.35.0` 算子限制

本文件只记录无法从本仓源码直接读出的三类事实：[Intel/Qwen3.8-Flash-Next-W4A16-AutoRound](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound) 原始 `safetensors` 的逐模块字节分布与取舍原因、外部文献与引擎源码依据的可靠性甄别，以及实测踩到的 `vLLM v0.35.0` 与双路服务器遥测陷阱。

---

## 1. 逐模块字节账本与压缩取舍（基于原始 `safetensors` 头部统计）

[Intel/Qwen3.8-Flash-Next-W4A16-AutoRound](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound)（共 16 个编号分片 `00001`、`00003`..`00017` 加 `model_extra_tensors.safetensors`，上游无 `00002` 分片）全库磁盘体积为 `168.74 GiB`：
- **主机内存驻留**：`model.language_model.per_layer_embeddings`（51B N-gram 词表，16 位），`95.37 GiB`，开启 `--engram-config '{"cpu_offload":true,"use_thp":true}'` 后不占显存。
- **已为 4 位的显存权重**：主干 `48` 层路由专家 `W4A16`（`58.45 GiB`）。
- **剩余 `14.92 GiB` 的 16 位/32 位显存权重与元数据**拆为以下 `12` 项；本项目只压缩前 `2` 项（合计省下 **`5.90 GiB`**），其余 `10` 项（约 `5.19 GiB` 张量载荷，连同分片头部与辅助参数共约 `5.25 GiB`）全部保留原位宽：

| 序号 | 模块（`Qwen4ExpForConditionalGeneration`） | 原始位宽与体积 | 处置 | 不压或必压的物理/源码依据 |
|---:|---|---:|---|---|
| 1 | `mtp.layers.0.mlp.experts.*`（`MTP-3` 草稿头 `512` 个路由专家，`1,536` 个张量；整份 `model_extra_tensors.safetensors` 为 `4.86 GiB`） | BF16 `4.69 GiB` | **压至 25 点 MSE `W4A16 g128`（专家载荷 `1.22 GiB`，整份附加分片 `1.39 GiB`，省 `3.47 GiB`）** | 精确投机拒绝采样在理论上由未改动的目标模型决定采样分布（Leviathan et al., ICML 2023, `arXiv:2211.17192`, Appendix A.1, p. 11；实际推理受浮点与批处理算术精度影响）；25 点全范围 `[-8,+7]` 均方误差裁剪把全量 `2.52B` 参数的重建信噪比从朴素 `absmax / 7` RTN 的 `17.90 dB` 提至 `19.23 dB`，使代码任务上 `MTP-3` 接受率从 `47.2%` 恢复到 `54.0%`。 |
| 2 | 主干 `36` 层 `GatedDeltaNet`（`in_proj_qkv`、`in_proj_z`、`out_proj`，`108` 个矩阵 `3.87 GiB`）+ `12` 层稀疏注意力 `QSA`（`q_proj`、`k_proj`、`v_proj`、`o_proj`，`48` 个矩阵 `1.11 GiB`） | BF16 `4.98 GiB` | **单卡 80GB 128K 多模态版压至激活校准 Cholesky GPTQ `W8A16 g128`（`2.55 GiB`，省 `2.43 GiB`）；96GB 卡版不压** | 占主干剩余可量化 16 位权重的大头，压至 8 位后单卡 A100 加载显存降至 `67.80 GiB`，跨过 `128K` 满窗零专家卸载阈值（留出 `7.10 GiB` GPU KV = `135,971` 词元）。留出集 `32` 条样本实测激活加权输出信噪比均值达 `50.42 dB`（最低 `42.55 dB`）。 |
| 3 | `embed_tokens`（输入词表，`248,320 × 2,560`） | BF16 `1.184 GiB` | 不压 | 词表查找与跨层语义锚点；`W8` 仅省 `0.59 GiB`，无需动它即可满足 `135,971` 词元 GPU KV。 |
| 4 | `lm_head`（输出词表，`248,320 × 2,560`） | BF16 `1.184 GiB` | 不压 | 直接决定 `248,320` 词表对数概率排序与拒绝采样目标分布；保留 16 位避免尾部分布翻转，上游 Intel AutoRound 亦默认保留 16 位。 |
| 5 | `attn_hyper_connection` + `mlp_hyper_connection` + `hyper_connection_mixer`（4 流动态残差混合） | FP32/BF16 `1.193 GiB` | **引擎硬编码不可量化** | `vLLM v0.35.0` 标签源码 `vllm/models/qwen4_exp/nvidia/hyperconnection.py:98-135` 在构造 `ReplicatedLinear` 时显式传入 `quant_config=None`。 |
| 6 | `model.visual.*`（27 层多模态视觉编码器 + Merger） | BF16 `0.840 GiB` | 不压 | 仅在含图/视频请求的预填充阶段运行一次，`W8` 仅省 `0.42 GiB`，保留 16 位维持图表与文字识别细粒度特征。 |
| 7 | `48` 层常驻共享专家 `mlp.shared_expert` | BF16 `450.0 MiB` | 不压 | 每个词元 `100%` 必经的稠密通路（Dai et al., ACL 2024 *DeepSeekMoE* `arXiv:2401.06066`；Rajbhandari et al., ICML 2022 *DeepSpeed-MoE* `arXiv:2201.05596`），上游 Intel AutoRound 亦显式排除；压 `W8` 仅省 `225 MiB`。 |
| 8 | `MTP-3` 非专家层与头部开销（`mtp.fc_*`、`mtp.layers.0.self_attn`、`shared_expert`、门控） | BF16 `~173 MiB` | 不压 | 单层草稿头的注意力与隐藏态对齐层，占 `MTP` 体积约 `3.5%`，保留 16 位维持草稿接受率。 |
| 9 | `48` 层路由门控 `mlp.gate` + `shared_expert_gate` | BF16 `122.7 MiB` | **引擎硬编码不可量化** | `vLLM v0.35.0` 标签源码 `vllm/models/qwen4_exp/nvidia/mega_moe.py:334-341` 使用未接量化算子的 `GateLinear`（路由门控）与不带 `quant_config` 的 `ReplicatedLinear`（共享专家门控）；门控 Top-K 翻转亦会触发整专家级路由偏移（Kim, Fahim & Awadalla, 2023 *MoQE* `arXiv:2310.02410`）。 |
| 10 | `12` 层稀疏注意力块检索器 `self_attn.indexer`（`index_qk_proj` + `weights_proj`） | BF16 `40.55 MiB` | 不压 | 决定 `128K` 长上下文中哪些历史 KV 块进入稀疏注意力计算，体积仅 `40.6 MiB`。 |
| 11 | `36` 层 `GatedDeltaNet` 衰减与写入步长门（`in_proj_a`、`in_proj_b`、`A_log`、`dt_bias`、`conv1d`） | FP32/BF16 `19.65 MiB` | 不压 | `in_proj_a` 经双指数映射控制长序列记忆衰减率（Yang et al., ICLR 2025 *Gated Delta Networks* `arXiv:2412.06464`, p. 5；Pierro & Abreu, 2024 *Mamba-PTQ* `arXiv:2407.12397`），总大小不足 `20 MiB`。 |
| 12 | 全模型 RMSNorm / LayerNorm 缩放向量 | FP32/BF16 `< 5 MiB` | 不压 | 体积可忽略，承载激活通道离群尺度（Xiao et al., ICML 2023 *SmoothQuant* `arXiv:2211.10438`）。 |

---

## 2. 文献依据、源码依据与可靠性甄别

| 技术命题 | 文献依据 / 源码依据 / 本项目实测记录 | 可靠性判定与边界说明 |
|---|---|---|
| **只量化 `MTP-3` 草稿头保持目标模型权重不变，理论上保持目标采样分布** | Leviathan et al., ICML 2023 (`arXiv:2211.17192`) Appendix A.1, p. 11；Chen et al., 2023 (`arXiv:2302.01318`, p. 6)；`vLLM v0.35.0` 投机解码文档 | **理论分布保持成立，工程上须注明浮点与批处理边界**。精确拒绝采样下目标分布由原模型决定，但有限精度浮点运算、不同批大小及引擎图执行路径仍会让单条生成序列出现个体差异。 |
| **`hyper_connection` 与 `mlp.gate` 在 `vLLM v0.35.0` 中无法走量化算子** | `vllm/models/qwen4_exp/nvidia/hyperconnection.py:98-135`（`quant_config=None`）；`vllm/models/qwen4_exp/nvidia/mega_moe.py:334-341`（`GateLinear` / 无 `quant_config` `ReplicatedLinear`） | **可靠（`v0.35.0` 标签源码确定性行为）**。强行量化这些层会导致权重加载失败。 |
| **多模态激活校准 `BF16` 比例尺 GPTQ + `float32` `GatedDeltaNet` 循环记忆联合消除了早先探路版的长程漂移** | Yang et al., ICLR 2025 (`arXiv:2412.06464`, p. 5 矩阵递推 $S_t = S_{t-1}(\alpha_t(I-\beta_t k_t k_t^\top)) + \beta_t v_t k_t^\top$）；Gu & Dao, 2023 *Mamba* (`arXiv:2312.00752`)；**本项目同模型对照实测**：`2026-12-19` 无校准 `FP16` 比例尺 + 16 位循环记忆探路模型在 `48K–80K+` 区段困惑度漂移 `+0.00715`、`AIME/GPQA` 出现思考链拉长；改为激活校准 `BF16` 比例尺 GPTQ 并保持 `--mamba-ssm-cache-dtype float32` 后，`48K–80K+` 困惑度漂移降至 `+0.00109`（缩小 `6.56` 倍），2,725 题配对评测输出长度与对照基线一致 | **联合方案实测可靠（注：探路版到定型版同时变更了校准算法与状态位宽，该 `6.56` 倍改善反映两者联合作用）**。36 层循环状态在 `8` 路并发槽位下原始张量约 `0.84 GiB`（降为 16 位仅省约 `0.42 GiB`，不足以解决单卡 80GB 的 `~6 GiB` 缺口），因此直接保留 `float32`。 |
| **有激活海森矩阵的 Cholesky GPTQ `W8A16` 优于无数据 `absmax` RTN + `FP16->BF16` 二次比例尺截断** | Frantar et al., ICLR 2023 *GPTQ* (`arXiv:2210.17323`)；Dettmers et al., NeurIPS 2022 *LLM.int8()* (`arXiv:2208.07339`)；**本项目实测**：`gptq_w8_bf16scale.py --self-test`（含 `6/512` 通道 `50×` 激活离群值阴性对照）验证留出集输出信噪比显著高于无数据 `absmax` RTN + `FP16->BF16` 截断；在 `Qwen3.8-Flash-Next` 全部 `156` 个注意力投影矩阵的 `32` 条留出集上实测输出信噪比均值达 `50.423 dB`（最低 `42.549 dB`），`80K` 教师强制顶层词元一致率从探路版的 `96.09%` 升至 `96.31%` | **可靠（算法推导 + 单元测试阴性对照 + 19.2 万词元实测一致）**。 |
| **社区常见说法：「注意力层压 `W8A16` 永远无损，不需要校准数据，直接 RTN 即可」** | 稠密纯 Softmax 模型短文本经验不可直接外推到含 `36` 层带门控线性注意力 `GatedDeltaNet` + 多模态视觉输入 + `vLLM` `bfloat16` 运行时比例尺的混合架构 | **不可未经验证跨架构照搬**。配合多模态激活校准与原生 `bfloat16` 比例尺搜索可在不增加推理开销的前提下消除二次比例尺截断误差。 |
| **社区常见说法：「MoE 共享专家或路由器压到 8 位有跨模型固定掉点百分比」** | DeepSeekMoE (`arXiv:2401.06066`) 与 MoQE (Kim et al., 2023, `arXiv:2310.02410`) 证明了路由器与共享专家的敏感方向，但未给出 `Qwen4Exp` 架构下的普适定量常数 | **定性方向可靠，定量常数不可直接套用**。本项目直接基于字节账本排除：`shared_expert` 压 `W8` 仅省 `225 MiB`、`indexer` 仅省 `20 MiB`，收益远小于风险。 |

---

## 3. 读代码不易察觉的 `vLLM v0.35.0` 与遥测硬件陷阱

1. **`quantization_config.json` 中残留 `.*linear_attn.*` / `.*self_attn.*` 通配符导致融合层分发冲突**
   - `vLLM v0.35.0` 在 `vllm/models/qwen4_exp/nvidia/model.py` 与 `mtp.py` 中把 `GatedDeltaNet` 子层融合为 `in_proj_qkvz`（`MergedColumnParallelLinear`）、把稀疏注意力融合为 `qkv_proj`，并重映射草稿头层号。
   - 解法见 `src/qwen38_quant/inc_config.py`：移除宽泛通配符，显式注册融合键名 `in_proj_qkvz` / `qkv_proj` 为 8 位，同时把 `model.layers.0.self_attn.*` 与 `model.layers.48.self_attn.*` 显式钉在 16 位（主干第 0 层是 `GatedDeltaNet`，`layers.0.self_attn` 查询来自单层 `Qwen4ExpMTP` 草稿头）。
2. **`AutoGPTQ` 序列化格式的 `qzeros - 1` 偏移约定与 `qweight` 行打包方向**
   - `AutoGPTQ` 序列化约定存储 `zero_point - 1`（参见 `vLLM v0.35.0` `vllm/model_executor/layers/quantization/auto_gptq.py`）：因此对称 `W8`（零点 `128`）写为每字节 `127`（`0x7f7f7f7f`），对称 `W4`（零点 `8`）写为每半字节 `7`（`0x77777777`）。
   - `qweight` 的形状是 `[K // pack_factor, N]`（沿输入通道维 `K` 压缩，而非输出维 `N`）。
3. **双路 Intel Xeon 的 RAPL 32 位微焦耳计数器周期性回绕**
   - 实测双路 Xeon 单颗 CPU 的 `/sys/class/powercap/intel-rapl/intel-rapl:{0,1}/max_energy_range_uj` 为 `262,143,328,850 uJ`（`262.143 kJ`，按单路 `120–240 W` 负载约 `18–37` 分钟回绕一次），单路 DRAM 为 `65,712,999,613 uJ`（`65.713 kJ`）。
   - 长评测阶段若只用首尾两个快照做差会严重漏计 CPU 与内存能耗；须用 `src/qwen38_quant/rapl_unwrap.py` 对 `fast_1hz_energy_clocks.tsv` 的 `1Hz` 序列逐秒解回绕积分（NVML 的 `gpu_energy_mj` 为 64 位单调累积**毫焦耳** `millijoules`；`system_total_energy_j` 为 GPU + CPU 封装 + DRAM 芯片级三项之和，不含风扇、存储与电源转换损耗）。
