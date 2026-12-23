# 权重量化选型依据、文献核查与 `vLLM v0.35.0` 兼容性说明

本文件记录三类源码之外的工程依据：[Intel/Qwen3.8-Flash-Next-W4A16-AutoRound](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound) 各模块的字节分布与量化取舍、外部文献与引擎源码的适用边界，以及 `vLLM v0.35.0` 权重键名映射与双插槽服务器能耗计数注意事项。

---

## 1. 逐模块字节分布与量化取舍（按 `safetensors` 头部统计）

[Intel/Qwen3.8-Flash-Next-W4A16-AutoRound](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound)（提交 `4c67bf686b7f7fd386bae6b07ab59e8ff1d5b897`，含 `model-00001-of-00017.safetensors`、`model-00003-of-00017.safetensors` 至 `model-00017-of-00017.safetensors` 共 16 个主模型分片文件及 `model_extra_tensors.safetensors`；上游仓库不含 `model-00002-of-00017.safetensors`）磁盘总体积为 `168.74 GiB`：
- **卸载至处理器内存的模块**：`model.language_model.per_layer_embeddings`（51B N-gram 嵌入表，16 位浮点），占 `95.37 GiB`，启用 `--engram-config '{"cpu_offload":true,"use_thp":true}'` 后不占用 GPU 显存。
- **已为 4 位整型的显存权重**：主干 `48` 层路由专家 `W4A16`（`58.45 GiB`）。
- **其余 `14.92 GiB` 的 16 位/32 位显存权重与元数据**分为以下 `12` 项；本仓库仅量化前 `2` 项（合计缩减显存 **`5.90 GiB`**），其余 `10` 项（张量载荷约 `5.19 GiB`，连同分片头部与辅助参数约 `5.25 GiB`）均保留原始位宽：

| 序号 | 模块（`Qwen4ExpForConditionalGeneration`） | 原始位宽与体积 | 量化处置 | 保留原位宽或执行量化的依据 |
|---:|---|---:|---|---|
| 1 | `mtp.layers.0.mlp.experts.*`（`MTP-3` 草稿模块 `512` 个路由专家，`1,536` 个张量；整份 `model_extra_tensors.safetensors` 为 `4.86 GiB`） | BF16 `4.69 GiB` | **量化为 25 点均方误差裁剪 `W4A16`（`group_size=128`，专家载荷 `1.22 GiB`，整份附加权重文件 `1.39 GiB`，缩减 `3.47 GiB`）** | 精确投机拒绝采样在理论上由未改动的目标模型决定输出分布（Leviathan et al., ICML 2023, `arXiv:2211.17192`, Appendix A.1, p. 11；实际推理仍受有限精度浮点与批处理算术影响）；在 `[-8, +7]` 满量程上做 25 点均方误差裁剪可将全部 `2.52B` 参数的重建信噪比从无裁剪 `absmax / 7` 就近取整（RTN）的 `17.90 dB` 提高到 `19.23 dB`，使编程任务的 `MTP-3` 接受率从 `47.2%` 提高到 `54.0%`。 |
| 2 | 主干 `36` 层 `GatedDeltaNet`（`in_proj_qkv`、`in_proj_z`、`out_proj`，`108` 个矩阵 `3.87 GiB`）与 `12` 层稀疏注意力 `QSA`（`q_proj`、`k_proj`、`v_proj`、`o_proj`，`48` 个矩阵 `1.11 GiB`） | BF16 `4.98 GiB` | **面向单张 80 GB 显卡 128K 多模态部署的权重量化为激活校准 Cholesky GPTQ `W8A16`（`group_size=128`，`2.55 GiB`，缩减 `2.43 GiB`）；面向 94–96 GB 显卡的权重保留 BF16** | 该部分占主干剩余可量化 16 位权重的 `49.0%`（`4.98 / 10.17 GiB`）；量化为 8 位后，单张 A100 80GB 加载权重的显存降至 `67.80 GiB`，在不启用 PCIe 专家卸载的前提下留出 `7.10 GiB` GPU 键值缓存（`135,971` 个词元）。在 `32` 条留出校验样本上，层输出平均信噪比为 `50.42 dB`（最低 `42.55 dB`）。 |
| 3 | `embed_tokens`（输入词嵌入表，`248,320 × 2,560`） | BF16 `1.184 GiB` | 保留 BF16 | 作为词表查找与跨层语义基准，量化至 8 位仅缩减 `0.59 GiB`，保持 16 位已满足 `135,971` 个 GPU 键值词元容量。 |
| 4 | `lm_head`（输出词表投影，`248,320 × 2,560`） | BF16 `1.184 GiB` | 保留 BF16 | 直接决定 `248,320` 词表的对数概率排序与投机拒绝采样目标分布；上游 Intel AutoRound 同样保留 16 位。 |
| 5 | `attn_hyper_connection`、`mlp_hyper_connection` 与 `hyper_connection_mixer`（4 流动态残差混合） | FP32/BF16 `1.193 GiB` | **引擎未接入量化算子** | `vLLM v0.35.0` 标签源码 `vllm/models/qwen4_exp/nvidia/hyperconnection.py:98-135` 在构造 `ReplicatedLinear` 时显式传入 `quant_config=None`。 |
| 6 | `model.visual.*`（27 层多模态视觉编码器与 Merger） | BF16 `0.840 GiB` | 保留 BF16 | 仅在含图像或视频请求的预填充阶段执行一次，量化至 8 位仅缩减 `0.42 GiB`，保留 16 位以维持图表与文字识别精度。 |
| 7 | `48` 层常驻共享专家 `mlp.shared_expert` | BF16 `450.0 MiB` | 保留 BF16 | 每个词元均经过该稠密通路（Dai et al., ACL 2024 *DeepSeekMoE* `arXiv:2401.06066`；Rajbhandari et al., ICML 2022 *DeepSpeed-MoE* `arXiv:2201.05596`），上游 Intel AutoRound 同样排除该层；量化至 8 位仅缩减 `225 MiB`。 |
| 8 | `MTP-3` 非专家层与投影参数（`mtp.fc_*`、`mtp.layers.0.self_attn`、`shared_expert`、门控） | BF16 `~173 MiB` | 保留 BF16 | 单层草稿模块的注意力与隐藏状态对齐层仅占 `model_extra_tensors.safetensors` 原体积的 `3.5%`，保留 16 位以维持草稿接受率。 |
| 9 | `48` 层路由门控 `mlp.gate` 与 `shared_expert_gate` | BF16 `122.7 MiB` | **引擎未接入量化算子** | `vLLM v0.35.0` 标签源码 `vllm/models/qwen4_exp/nvidia/mega_moe.py:334-341` 使用未接入量化算子的 `GateLinear` 与不带 `quant_config` 的 `ReplicatedLinear`；门控排序翻转也会改变整专家路由选择（Kim, Fahim & Awadalla, 2023 *MoQE* `arXiv:2310.02410`）。 |
| 10 | `12` 层稀疏注意力块检索器 `self_attn.indexer`（`index_qk_proj` 与 `weights_proj`） | BF16 `40.55 MiB` | 保留 BF16 | 负责在 `128K` 长上下文中筛选进入稀疏注意力计算的历史键值块，总体积仅 `40.6 MiB`。 |
| 11 | `36` 层 `GatedDeltaNet` 衰减与写入步长门控（`in_proj_a`、`in_proj_b`、`A_log`、`dt_bias`、`conv1d`） | FP32/BF16 `19.65 MiB` | 保留 FP32/BF16 | `in_proj_a` 经指数映射控制长序列循环记忆衰减率（Yang et al., ICLR 2025 *Gated Delta Networks* `arXiv:2412.06464`, p. 5；Pierro & Abreu, 2024 *Mamba-PTQ* `arXiv:2407.12397`），总体积不足 `20 MiB`。 |
| 12 | 全模型 RMSNorm / LayerNorm 缩放向量 | FP32/BF16 `< 5 MiB` | 保留 FP32/BF16 | 体积小于 `5 MiB`，直接承载激活通道尺度（Xiao et al., ICML 2023 *SmoothQuant* `arXiv:2211.10438`）。 |

---

## 2. 文献依据、引擎源码依据与实测适用边界

| 技术判断 | 文献、源码与本仓实测依据 | 适用范围说明 |
|---|---|---|
| **仅量化 `MTP-3` 草稿专家且保持目标模型权重不变，在精确拒绝采样下保持目标采样分布** | Leviathan et al., ICML 2023 (`arXiv:2211.17192`) Appendix A.1, p. 11；Chen et al., 2023 (`arXiv:2302.01318`, p. 6) | 精确拒绝采样理论保证输出服从目标模型分布；工程运行中，有限精度浮点归约与不同批大小仍会使单条采样轨迹出现数值差异。 |
| **`hyper_connection` 与 `mlp.gate` 在 `vLLM v0.35.0` 中不支持权重量化加载** | `vllm/models/qwen4_exp/nvidia/hyperconnection.py:98-135`（`quant_config=None`）；`vllm/models/qwen4_exp/nvidia/mega_moe.py:334-341` | 由 `vLLM v0.35.0` 源码直接决定；量化上述层会在加载权重时报错退出。 |
| **多模态激活校准 `bfloat16` 比例尺 GPTQ 配合 `float32` 循环状态消除长上下文困惑度漂移** | Yang et al., ICLR 2025 (`arXiv:2412.06464`, p. 5 状态递推 $S_t = S_{t-1}(\alpha_t(I-\beta_t k_t k_t^\top)) + \beta_t v_t k_t^\top$）；Gu & Dao, 2023 *Mamba* (`arXiv:2312.00752`)；**本仓对照实测**：未用激活数据校准的 `FP16` 比例尺 `W8A16` + 16 位循环状态对照组在 `48K–80K+` 区段相对 `Intel` 基线的困惑度偏移为 `+0.00715`；改用多模态激活校准 `bfloat16` 比例尺 GPTQ 并启用 `--mamba-ssm-cache-dtype float32` 后，`48K–80K+` 困惑度偏移降至 `+0.00109`（缩小至 `1/6.56`） | 对照组与发布权重同时改变了量化校准方式与循环状态位宽，`6.56` 倍降幅反映两项改动的联合效果。36 层循环状态在 `8` 个并发序列槽位下原始 `float32` 张量体积约为 `0.84 GiB`（降为 16 位仅省约 `0.42 GiB`），因此运行期直接保留 `float32`。 |
| **含激活海森矩阵的 Cholesky GPTQ `W8A16`（`bfloat16` 比例尺）优于无数据 `absmax` RTN（`FP16→BF16` 比例尺截断）** | Frantar et al., ICLR 2023 *GPTQ* (`arXiv:2210.17323`)；Dettmers et al., NeurIPS 2022 *LLM.int8()* (`arXiv:2208.07339`)；**本仓实测**：`gptq_w8_bf16scale.py --self-test`（含 `6/512 [1.17%]` 通道 `50×` 激活异常值阴性对照）验证激活校准 GPTQ 输出信噪比高于无数据 RTN；在全部 `156` 个注意力投影矩阵的 `32` 条留出样本上平均输出信噪比为 `50.423 dB`（最低 `42.549 dB`），`191,902` 词元上的最大概率词元（top-1 token）一致率从无校准对照组的 `96.09%`（`184,398/191,902`）提高到 `96.31%`（`184,826/191,902`） | 同时有算法推导、合成阴性对照与 `191,902` 词元教师强制对数概率实测支持。 |
| **将稠密 Softmax 模型的短文本无校准 `W8A16` 经验直接套用到混合线性注意力多模态架构** | `Qwen3.8-Flash-Next` 含 `36` 层带门控线性注意力 `GatedDeltaNet`、多模态视觉输入以及 `vLLM` 运行期 `bfloat16` 比例尺转换 | 跨架构外推前需做长上下文对数概率核验；使用多模态激活校准与 `bfloat16` 比例尺网格搜索可在不增加推理开销的前提下避免 `FP16→BF16` 二次比例尺舍入。 |
| **跨模型引用固定百分比的 MoE 共享专家或路由器量化退化幅度** | DeepSeekMoE (`arXiv:2401.06066`) 与 MoQE (Kim et al., 2023, `arXiv:2310.02410`) 讨论了路由器与共享专家对扰动的敏感性，未给出 `Qwen4Exp` 架构下的固定退化常数 | 仅引用定性结论；本仓依据字节占比直接保留 `shared_expert`（压至 8 位仅省 `225 MiB`）与 `indexer`（仅省 `20 MiB`）的 16 位精度。 |

---

## 3. `vLLM v0.35.0` 键名映射与双插槽服务器能耗计数注意事项

1. **`quantization_config.json` 中宽泛的 `.*linear_attn.*` / `.*self_attn.*` 正则会引发融合层与草稿模块匹配冲突**
   - `vLLM v0.35.0` 在 `vllm/models/qwen4_exp/nvidia/model.py` 与 `mtp.py` 中将 `GatedDeltaNet` 输入投影融合为 `in_proj_qkvz`（`MergedColumnParallelLinear`），将稀疏注意力输入投影融合为 `qkv_proj`，并重映射草稿模块层号。
   - `src/qwen38_quant/inc_config.py` 移除宽泛通配符，显式将融合键名 `in_proj_qkvz` 与 `qkv_proj` 登记为 8 位，同时把 `model.layers.0.self_attn.*` 与 `model.layers.48.self_attn.*` 显式保留为 16 位（主干第 0 层为 `GatedDeltaNet`，`layers.0.self_attn` 查询来自单层 `Qwen4ExpMTP` 草稿模块）。
2. **`AutoGPTQ` 序列化格式的 `zero_point - 1` 偏移与 `qweight` 输入维打包**
   - `AutoGPTQ` 序列化格式存储 `zero_point - 1`（见 `vLLM v0.35.0` `vllm/model_executor/layers/quantization/auto_gptq.py`）：对称 `W8`（零点 `128`）写为每字节 `127`（`0x7f7f7f7f`），对称 `W4`（零点 `8`）写为每半字节 `7`（`0x77777777`）。
   - `qweight` 张量形状为 `[K // pack_factor, N]`，沿输入通道维 `K` 打包。
3. **双插槽 Intel Xeon 的 RAPL 32 位微焦耳计数器周期性回绕**
   - 实测双插槽 Xeon 单颗 CPU 的 `/sys/class/powercap/intel-rapl/intel-rapl:{0,1}/max_energy_range_uj` 上限为 `262,143,328,850 uJ`（`262.143 kJ`，在单颗 `120–240 W` 功耗下每 `18–37` 分钟归零回绕一次），单路 DRAM 上限为 `65,712,999,613 uJ`（`65.713 kJ`）。
   - 长时间评测若仅用首尾两个读数相减会漏计回绕次数；`src/qwen38_quant/rapl_unwrap.py` 对 `fast_1hz_energy_clocks.tsv` 的 `1 Hz` 采样序列逐秒解回绕积分（NVML 的 `gpu_energy_mj` 为 64 位单调累加**毫焦耳** `millijoules`，仅计量独占的 GPU 0；`cpu_pkg_energy_j`、`dram_energy_j` 与 `system_total_energy_j` 为整机双插槽 RAPL 原始读数，包含两颗插槽的空闲底噪以及共享节点上同期的其他 CPU/内存作业，不可直接归因给单个推理容器，也不含机箱风扇、硬盘与电源转换损耗）。

---

## 4. 第 2 层 51.20B N-gram 嵌入表低内存配置与动态投机步数实测

1. **NVMe 固态盘按需读取（`disk_offload: true`）须配合延迟加载且释放显卡锁页页表**
   - `vLLM v0.35.0` 默认的 `prefetch` 加载策略在启动阶段会将 `model-00016-of-00017.safetensors`（`95.37 GiB`）读入内存，在 `96 GiB` 内存上限下会触发 cgroup 内存超限退出；配合 `--safetensors-load-strategy lazy` 后，容器内存降至 `40.41–40.90 GiB`（含 `32 GiB` 主机键值缓存）。在调用 `POSIX_FADV_DONTNEED` 清空宿主机页缓存后的 NVMe 固态盘读取实测中，`768` 词元 `xhigh` 生成在 `bs=1` 与 `bs=8` 下分别保持内存常驻配置的 `96.5%`（`131.71` 对 `136.52 tok/s`）与 `97.3%`（`340.08` 对 `349.52 tok/s`）。
   - 同时，减少或取消主机 N-gram 嵌入表的 CUDA 锁页注册（`pinned=True`）可释放显卡驱动侧的 DMA 页表显存，使 GPU 键值缓存容量从 16 位锁页配置的 `135,971` 个词元依次升至 `FP8` 配置的 `139,646` 个、`NVFP4` 配置的 `140,871` 个及 NVMe 固态盘按需读取模式的 `143,321` 个。
2. **`vLLM` 原生 `FP8` / `NVFP4` 嵌入表序列化、`ModelOpt` 解码比例尺极性与社区参考**
   - `vllm/models/qwen4_exp/nvidia/ngram_embedding.py` 与 `common/ngram_embedding.py` 在读取 `INCConfig` 之前优先检查 `text_config.ple_embedding_dtype`（`"float8_e4m3fn"` 或 `"nvfp4"`），并在 GPU 上还原所取嵌入行，因此无需硬件 FP8/FP4 张量核心即可在 A100（`SM80`）上原生运行。经核对 Hugging Face 仓库的 `safetensors` 头部，官方 `Qwen/Qwen3.8-Flash-Next-FP8` 的 51.2B N-gram 嵌入表本身采用 `F8_E4M3` 与单个全局 `weight_scale`（`0.00019932`，即无裁剪 `amax / 448`），而本仓 `quantize_ngram_ple.py` 基于上游 `Intel` 16 位分片以 41 点均方误差裁剪导出同布局权重（全局比例尺 `0.00015956`，即 `0.80 × amax / 448`）。`vllm-project/llm-compressor#3469` 指出，由于每词元仅查表读取 16 行×160 维（16 位 `5.1 KB`、FP8 `2.5 KB`），压缩嵌入表主要节省主机内存，对单步解码速度无实质提升。
   - `_lookup_nvfp4_ple_embedding_kernel` 将每字节解包出的两个 E2M1 半字节直接**乘以** `block_scale_fp8.to(float32) * weight_scale_2`，故 `weight_scale_2` 必须存储 `ModelOpt` 解码乘数 `global_amax / (6.0 * 448.0) = global_amax / 2688.0`（而非 `compressed-tensors` 的编码倒数 `2688.0 / global_amax`）。
   - 在 `191,902` 词元 `80K` 教师强制对数概率与 `306` 题逐题配对验证中：`FP8` N-gram 嵌入表（`47.68 GiB`，信噪比 `31.56 dB`）整体困惑度为 `3.5117`（相对 16 位配置 `3.5101` 仅 `+0.04%`，top-1 一致率 `96.18%`），`306` 题准确率为 `82.03%`（基线 `84.31%`，`p = 0.3105`；其中 `LiveCodeBench v6` 双方均为 `90.00%`）。单步解码耗时与 16 位基本持平（`bs=1` 下 `16.49` 对 `16.48 ms/步`，`bs=8` 下 `25.98` 对 `25.58 ms/步`）；合成解码压测按并发数从 `BENCH_PROMPTS_16` 取前 `bs` 条提示词，`FP8` 标称吞吐偏高（`150.04` / `367.35` 对 `136.52` / `349.52 tok/s`）来自单轮少数请求下的 `MTP-3` 接受率波动（`bs=1` 为 `54.22%` 对 `45.40%`，`bs=8` 为 `39.17%` 对 `35.24%`）；在接受率稳定于 `90%–91%` 的 20 题短提示词 `medium` 档中，`FP8` 在 `bs=4` 与 `bs=8` 下分别为 `528.46` 与 `619.87 tok/s`（16 位为 `579.43` 与 `635.70 tok/s`），印证 `FP8` 嵌入表的主要收益在于将主机锁页内存由 `95.37` 降至 `47.68 GiB`、减少 `47.7 GiB` 下载量并多留 `3,675` 个 GPU 键值词元，而非加速单步解码。`NVFP4` N-gram 嵌入表（`26.82 GiB`，信噪比 `21.30 dB`，容器总内存 `93.54 GiB`）整体困惑度为 `3.5262`（`+0.46%`，`48K–80K+` 区段 `+0.21%`），`306` 题准确率为 `83.66%`（`p = 0.8450`；其中 `LiveCodeBench v6` 为 `87.50%` 对 `90.00%`，`p = 1.0000`；两边共同答错的 2 题中含 `idx=33` 精确分数 `1/13` 输出 15 位小数被 12 位字符串比对判错的评分器限制，公开统计保留原自动判分结果）。
3. **80 GB 显存预算下动态投机步数表（`num_speculative_tokens_per_batch_size`）的实测退步**
   - 在单张 A100 80GB 上开启多步数切换表时，`SpeculatorCudaGraphManager` 需为多档步数额外捕获运行图，`max_num_seqs=10` 与 `12` 均因显存不足无法启动；在可启动的 `max_num_seqs=8`（`[[1,3,3],[4,5,1],[6,8,0]]`）下，步数切换开销以及并发达到 `4–8` 路时把草稿接受率较高的结构化推理任务也降为 1 步或 0 步投机，导致 `768` 词元 `xhigh` 档（`bs=4`）吞吐从 `305.80` 降至 `165.53 tok/s`（`-45.9%`）、20 题短提示词 `medium` 档（`bs=8`）从 `635.70` 降至 `279.37 tok/s`（`-56.1%`），因此默认部署保持静态 `MTP-3`。
