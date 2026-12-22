# AGENTS.md — Qwen3.8-Flash-Next Quantization, Deployment & Evaluation (`qwen38-flash-quant`)

本仓库维护 `Intel/Qwen3.8-Flash-Next-W4A16-AutoRound` 在 `vLLM v0.35.0` 上的两套量化权重导出脚本、Docker 部署配置与逐题配对评测工具。

## 命令

- 安装依赖（使用 `uv`，`pyproject.toml` 与 `uv.lock` 入库）：`uv sync --locked`；如需运行量化、评测或上传脚本，按需附加 `--extra quant`、`--extra eval` 或 `--extra upload`。可选启用本地提交前检查：`git config core.hooksPath scripts/hooks`。
- 快速全量单元测试（`< 2s`）：`uv run --locked pytest -q`；单文件测试：`uv run --locked pytest -q tests/test_invariants.py`。
- 激活异常值合成阴性对照自检（需在装有 `torch` 的环境执行）：`uv run --locked --extra quant python src/qwen38_quant/gptq_w8_bf16scale.py --self-test`。
- 代码检查与格式化：`uv run --locked ruff check src eval tests releases` 与 `uv run --locked ruff format --check src eval tests releases`。

## 边界与非显式约束

- 禁止向版本库提交私有机器地址、个人用户名、本机绝对路径、二进制权重文件（`*.safetensors`、`*.pt`、`*.bin`、`*.gguf`）或任何访问令牌；上传脚本 `releases/Qwen3.8-Flash-Next-W4A16-AutoRound-MTP-INT4-MSE/upload_release.py` 仅读取环境变量 `HF_TOKEN` / `MODELSCOPE_API_TOKEN` 或本地交互登录凭据，且上传会话不额外落盘保存口令。
- 跨网上传 `69.53 GiB` 多分片增量权重包时，实测跨境单流拉取速率为 `3.76 MB/s`、本地宽带上行速率为 `2.58 MB/s`（全量直接传输预计耗时约 `12.6 小时`）；应仅提取并传输 `2.55 GiB` 变更张量与分片头，在境外云端节点从 HuggingFace CDN 拉取上游未改动的基础张量，按原始字节偏移逐分片局部重建并校验 `SHA256SUMS` 后调用 `HfApi.preupload_lfs_files` 预上传并即时释放分片（峰值磁盘占用 `< 11 GiB`，全流程实测耗时降至 `1,865.8 秒` 即 `31.1 分钟`）。
- 服务健康与 `570K` 词元键值缓存换出召回测试须在独占评测实例上执行，禁止压测正在承载其他任务的共享端口。
- 修改 `src/qwen38_quant/inc_config.py` 时，须保持 `vLLM v0.35.0` 的 `MergedColumnParallelLinear` 融合键名（`in_proj_qkvz`、`qkv_proj`）与 `Qwen4ExpMTP` 草稿头注意力别名映射通过单元测试，原因见 `docs/quantization_rationale_and_pitfalls.md`。
- 脱敏后的校准样本清单、导出信噪比、对数概率、系统校验、吞吐与 `2,725` 题次配对评测统计 JSON 保存在 `results/`；体积较大的逐题预测输出与 `1 Hz` / `5 s` 硬件遥测放在 `.gitignore` 排除的 `records/` 下。
