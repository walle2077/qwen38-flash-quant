# 权重压缩选型依据、文献核查与 `vLLM v0.35.0` 算子限制

本文件只记录无法从本仓源码直接读出的三类事实：[Intel/Qwen3.8-Flash-Next-W4A16-AutoRound](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound) 原始 `safetensors` 的逐模块字节分布与取舍原因、外部文献与引擎源码依据的可靠性甄别，以及实测踩到的 `vLLM v0.35.0` 与双路服务器遥测陷阱。

---

## 1. 逐模块字节账本与压缩取舍（基于原始 `safetensors` 头部精确统计）

[Intel/Qwen3.8-Flash-Next-W4A16-AutoRound](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound) 全库磁盘体积为 `168.74 GiB`：
- **主机内存驻留**：`model.language_model.per_layer_embeddings`（51B N-gram 词表，16 位），`95.37 GiB`，开启 `--engram-config '{"cpu_offload":true,"use_thp":true}'` 后不占显存。
- **已为 4 位的显存权重**：主干 `48` 层路由专家 `W4A16`（`58.45 GiB`）。
- **剩余 `14.92 GiB` 的 16 位显存权重**拆为以下 `12` 项；本项目只压缩前 `2` 项（合计省下 **`5.90 GiB`**），其余 `10` 项（共 `5.25 GiB`）全部保留原 16 位：

| 序号 | 模块（`Qwen4ExpForConditionalGeneration`） | 原始位宽与体积 | 处置 | 不压或必压的物理/源码依据 |
|---:|---|---:|---|---|
| 1 | `mtp.layers.0.mlp.experts.*`（`MTP-3` 草稿头 `512` 个路由专家，`1,536` 个张量） | BF16 `4.69 GiB` | **压至 25 点 MSE `W4A16 g128`（`1.22 GiB`，省 `3.47 GiB`）** | 投机解码对草稿词元执行精确拒绝采样验证（Leviathan et al., ICML 2023, `arXiv:2211.17192`），只压草稿头在数学上严格保持目标模型输出分布；25 点全范围 `[-8,+7]` 均方误差裁剪把全量 `2.52B` 参数的重建信噪比从朴素 `absmax / 7` RTN 的 `17.90 dB` 提至 `19.23 dB`，使 `MTP-3` 接受率从 `47.2%` 恢复到 16 位原值 `54.0%`。 |
| 2 | 主干 `36` 层 `GatedDeltaNet`（`in_proj_qkv`、`in_proj_z`、`out_proj`，`108` 个矩阵 `3.87 GiB`）+ `12` 层稀疏注意力 `QSA`（`q_proj`、`k_proj`、`v_proj`、`o_proj`，`48` 个矩阵 `1.11 GiB`） | BF16 `4.98 GiB` | **单卡 80GB 128K 多模态版压至激活校准 Cholesky GPTQ `W8A16 g128`（`2.55 GiB`，省 `2.43 GiB`）；96GB 卡版不压** | 占主干剩余可量化 16 位权重的大头，压至 8 位后单卡 A100 加载显存降至 `67.80 GiB`，跨过 `128K` 满窗零专家卸载阈值（留出 `7.10 GiB` GPU KV = `135,971` 词元）。留出集 `32` 条样本实测激活加权输出信噪比均值达 `50.42 dB`（最低 `42.55 dB`）。 |
| 3 | `embed_tokens`（输入词表，`248,320 × 2,560`） | BF16 `1.184 GiB` | 不压 | 词表查找与跨层语义锚点；`W8` 仅省 `0.59 GiB`，且无需动它即可满足 `135,971` 词元 GPU KV。 |
| 4 | `lm_head`（输出词表，`248,320 × 2,560`） | BF16 `1.184 GiB` | 不压 | 直接决定 `248,320` 词表对数概率排序与拒绝采样目标分布；保留 16 位避免尾部分布翻转（Ashkboos et al., NeurIPS 2024 *QuaRot* 亦固定保留 `lm_head` 16 位）。 |
| 5 | `attn_hyper_connection` + `mlp_hyper_connection` + `hyper_connection_mixer`（4 流动态残差混合） | FP32/BF16 `1.193 GiB` | **引擎硬编码不可量化** | `vLLM v0.35.0` 的 `vllm/model_executor/models/qwen4_exp/nvidia/hyperconnection.py:114,136,145` 在构造 `ReplicatedLinear` 时写死 `quant_config=None`。 |
| 6 | `model.visual.*`（27 层多模态视觉编码器 + Merger） | BF16 `0.840 GiB` | 不压 | 仅在含图/视频请求的预填充阶段运行一次，`W8` 仅省 `0.42 GiB`，却影响高分辨率图表与 OCR 细粒度特征。 |
| 7 | `48` 层常驻共享专家 `mlp.shared_expert` | BF16 `450.0 MiB` | 不压 | 每个词元 `100%` 必经的稠密通路（Dai et al., ACL 2024 *DeepSeekMoE* `arXiv:2401.06066`；Rajbhandari et al., ICML 2022 *DeepSpeed-MoE* `arXiv:2201.05596`），上游 Intel AutoRound 亦显式排除；压 `W8` 仅省 `225 MiB`。 |
| 8 | `MTP-3` 非专家层（`mtp.fc_*`、`mtp.layers.0.self_attn`、`shared_expert`、门控） | BF16 `174.0 MiB` | 不压 | 单层草稿头的注意力与隐藏态对齐层，占 `MTP` 体积不足 `3.6%`，保留 16 位维持草稿接受率。 |
| 9 | `48` 层路由门控 `mlp.gate` + `shared_expert_gate` | BF16 `122.7 MiB` | **引擎硬编码不可量化** | `vllm/model_executor/models/qwen4_exp/nvidia/mega_moe.py:356-363` 构造路由器 `ReplicatedLinear` 时未传 `quant_config`；且门控 Top-K 翻转会触发整专家级偏差（Li et al., ICML 2025 *MoQE* `arXiv:2310.02410`）。 |
| 10 | `12` 层稀疏注意力块检索器 `self_attn.indexer`（`index_qk_proj` + `weights_proj`） | BF16 `40.55 MiB` | 不压 | 决定 `128K` 长上下文中哪些历史 KV 块进入稀疏注意力计算，误选块即丢失长文证据，且体积仅 `40.6 MiB`。 |
| 11 | `36` 层 `GatedDeltaNet` 衰减与写入步长门（`in_proj_a`、`in_proj_b`、`A_log`、`dt_bias`、`conv1d`） | FP32/BF16 `19.65 MiB` | 不压 | `in_proj_a` 经双指数映射控制数万词元跨度上的记忆遗忘率 $g_t = \exp(-\exp(A_{\log})\,\mathrm{softplus}(a_t + dt_{\mathrm{bias}}))$，微小量化偏置在长序列连乘中呈指数放大（Yang et al., ICLR 2025 *Gated Delta Networks* `arXiv:2412.06464`；Pierro & Abreu, 2024 *Mamba-PTQ* `arXiv:2407.12397`），且总大小不足 `20 MiB`。 |
| 12 | 全模型 RMSNorm / LayerNorm 缩放向量 | FP32/BF16 `< 5 MiB` | 不压 | 体积可忽略，承载激活通道离群尺度（Xiao et al., ICML 2023 *SmoothQuant* `arXiv:2211.10438`）。 |

---

## 2. 文献依据、源码依据与可靠性甄别

下表把本项目引用过的外部结论与社区经验按验证强度分为「可靠（有严格数学定理、引擎源码行号或同模型配对实测支撑）」与「不直接可靠（仅属跨架构经验或社区口耳相传，不可未经本模型实测直接照搬）」两类：

| 技术命题 | 文献依据 / 源码依据 / 本项目实测记录 | 可靠性判定与边界说明 |
|---|---|---|
| **只量化 `MTP-3` 草稿头在数学上不改变输出分布** | Leviathan et al., ICML 2023 (`arXiv:2211.17192`) Theorem 1；Chen et al., 2023 (`arXiv:2302.01318`)；`vLLM` 拒绝采样校验器对每个草稿词元按 $\min(1, p_{\text{target}}(x)/q_{\text{draft}}(x))$ 采样并以残差分布 $(p-q)_+$ 修正拒绝位 | **可靠（数学严格成立，仅受浮点舍入影响）**。无论草稿头压到何种位宽，影响都局限在接受率（即速度），不会系统性改变目标模型词元分布。 |
| **`hyper_connection` 与 `mlp.gate` 在 `vLLM v0.35.0` 中无法走量化算子** | `vllm/model_executor/models/qwen4_exp/nvidia/hyperconnection.py:114,136,145`（`quant_config=None`）；`mega_moe.py:356-363`（路由器未传 `quant_config`） | **可靠（当前引擎源码确定性行为）**。强行修改权重文件只会触发加载键名报错。 |
| **`GatedDeltaNet` 滚动记忆状态（SSM cache）从 `float32` 降为 `bfloat16` 会在长上下文与长推理链产生累积漂移** | Yang et al., ICLR 2025 (`arXiv:2412.06464`) Section 3.3（矩阵递推 $S_t = S_{t-1}(\alpha_t(I-\beta_t k_t k_t^\top)) + \beta_t v_t k_t^\top$ 明确以 `FP32` 维护状态）；Gu & Dao, 2023 *Mamba* (`arXiv:2312.00752`)；**本项目同模型实测**：昨晚的 16 位循环记忆探路旧模型在 `48K–80K+` 区段困惑度漂移 `+0.00715`、`AIME/GPQA` 出现 `2–3` 倍思考词元膨胀，恢复 `--mamba-ssm-cache-dtype float32` 后 `48K–80K+` 困惑度漂移降至 `+0.00109`（缩小 `6.5` 倍），`AIME 2025/2026` 与 `IFBench` 思考长度与 `Intel 未压注意力对照模型` 一致 | **可靠（原论文设计规范 + 本项目同模型对照实测双重印证）**。`GatedDeltaNet` 的 36 层循环状态在 `max_num_seqs=8` 下仅占约 `0.58 GiB` 显存，降为 16 位省不下显存却破坏长程递推数值稳定性。 |
| **有激活海森矩阵的 Cholesky GPTQ `W8A16` 显著优于无数据权重均方误差裁剪 + `FP16->BF16` 二次比例尺舍入** | Frantar et al., ICLR 2023 *GPTQ* (`arXiv:2210.17323`)；Dettmers et al., NeurIPS 2022 *LLM.int8()* (`arXiv:2208.07339`，激活离群通道）；**本项目实测**：在含 `50×` 离群激活通道的留出集测试中输出信噪比提升 `> +9 dB`，在 `Qwen3.8-Flash-Next` 全部 `156` 个主干注意力投影矩阵上的 `32` 条留出集实测输出信噪比均值达 `50.423 dB`，`80K` 教师强制顶层词元一致率从 `96.09%` 升至 `96.31%`（95% Wilson 置信区间无重叠） | **可靠（经典算法推导 + 本模型留出集与 19.2 万词元对数概率实测验证）**。 |
| **社区常见说法：「注意力层压 `W8A16` 永远无损，不需要校准数据，直接 RTN 即可」** | `llama.cpp` / HuggingFace 社区经验帖常在 7B–70B 纯 Softmax 稠密模型、短文本任务上得出该经验；但 `Qwen3.8-Flash-Next` 含 `36` 层带卷积与门控的线性注意力 `GatedDeltaNet` + 多模态高动态范围视觉投影，且 `vLLM` 加载 `AutoRound` 权重时若 `scales` 存为 `float16` 会二次截断为 `bfloat16` | **不直接可靠（跨架构外推失效）**。本项目在昨晚的 16 位循环记忆探路旧模型上实测过「无校准数据 + `FP16` 比例尺」的 8 位注意力，与 16 位状态叠加后出现了长文困惑度抬升与思考链啰嗦；必须配合真实多模态激活校准与原生 `bfloat16` 比例尺搜索。 |
| **社区常见说法：「MoE 共享专家或路由器压到 8 位对精度影响多大有统一固定百分比」** | DeepSeekMoE (`arXiv:2401.06066`) 与 MoQE (`arXiv:2310.02410`) 证明了路由器与共享专家的敏感方向，但并未给出 `Qwen4Exp` 架构下的普适定量损失常数 | **定性方向可靠，跨模型定量数字不可直接套用**。本项目的取舍不依赖猜测具体掉点百分比，而是直接基于字节账本：`shared_expert`（`450 MiB`）压 `W8` 仅省 `225 MiB`、`indexer` 仅省 `20 MiB`，收益远小于风险，而 `mlp.gate` 在 `vLLM v0.35.0` 中本就未接入量化算子。 |

---

## 3. 读代码不易察觉的 `vLLM v0.35.0` 与遥测硬件陷阱

1. **`quantization_config.json` 中残留 `.*linear_attn.*` / `.*self_attn.*` 通配符导致融合层启动崩溃**
   - `vLLM v0.35.0` 在构造 `GatedDeltaNet` 的融合投影 `in_proj_qkvz`（`MergedColumnParallelLinear`）与稀疏注意力的 `qkv_proj` 时，若 `extra_config` 里仍保留上游的 `".*linear_attn.*": {"bits": 16}`，正则匹配会覆盖具体子层，将融合层派发给 `UnquantizedLinearMethod`，随后加载 8 位 `qweight` 时抛出 `AttributeError: 'MergedColumnParallelLinear' object has no attribute 'data'`。
   - 解法见 `src/qwen38_quant/inc_config.py`：删去宽泛通配符，显式注册融合键名 `in_proj_qkvz` / `qkv_proj` 为 8 位，同时把 `model.layers.0.self_attn.*` 与 `model.layers.48.self_attn.*` 显式钉在 16 位（主干第 0 层是 `GatedDeltaNet`，任何 `layers.0.self_attn` 查询在 `vLLM` 内都来自单层 `Qwen4ExpMTP` 草稿头）。
2. **`AutoGPTQ` / `Marlin` 对称量化的 `qzeros` 偏移约定与 `qweight` 行打包方向**
   - `vLLM` 的 `GPTQMarlin` 内核在解包 `qzeros` 时会对每个打包整数加 `+1`：因此对称 `W8`（零点 `128`）必须写成每字节 `127`（即 `0x7f7f7f7f`），对称 `W4`（零点 `8`）必须写成每半字节 `7`（即 `0x77777777`）。
   - `qweight` 的形状是 `[K // pack_factor, N]`（沿输入通道维 `K` 压缩，而非输出维 `N`）；验收探针若误沿 `dim=1` 解包会产生看似随机的余弦相似度告警。
3. **双路 Intel Xeon 的 RAPL 32 位微焦耳计数器约 18 分钟回绕一次**
   - 实测双路 Xeon 上单颗 CPU 的 `/sys/class/powercap/intel-rapl/intel-rapl:{0,1}/max_energy_range_uj` 为 `262,143,328,850 uJ`（`262.143 kJ`），单路 DRAM 为 `65,712,999,613 uJ`（`65.713 kJ`）。
   - 持续超过 `18` 分钟的评测阶段（如 `AIME`、`IFBench`、`GPQA + LiveCodeBench`）若只对阶段首尾两个快照做差（或只加一次回绕上限），CPU 与内存能耗会被严重低估；必须用 `src/qwen38_quant/rapl_unwrap.py` 对 `fast_1hz_energy_clocks.tsv` 的 `1Hz` 序列逐秒解回绕积分（NVML 的 `gpu_energy_mj` 为 64 位单调累积毫秒焦耳，不受此回绕影响）。
