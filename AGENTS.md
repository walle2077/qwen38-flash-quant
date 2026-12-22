# AGENTS.md — Qwen3.8-Flash-Next Quantization, Deployment & Evaluation (`qwen38-flash-quant`)

本仓库维护 `Intel/Qwen3.8-Flash-Next-W4A16-AutoRound` 在 `vLLM v0.35.0` 上的两套公开发布量化模型配置、导出脚本、部署模板与逐题配对评测工具。

## 命令

- 安装依赖（使用 `uv`，`pyproject.toml` 与 `uv.lock` 入库）：`uv sync --locked`；如需运行量化或评测脚本，按需附加 `--extra quant`、`--extra eval` 或 `--extra upload`。可选启用本地提交前检查：`git config core.hooksPath scripts/hooks`。
- 快速全量单元测试（`< 2s`）：`uv run --locked pytest -q`；单文件测试：`uv run --locked pytest -q tests/test_invariants.py`。
- 激活离群值合成阴性对照自检（需在装有 `torch` 的环境执行）：`uv run --locked --extra quant python src/qwen38_quant/gptq_w8_bf16scale.py --self-test`。
- 代码检查与格式化：`uv run --locked ruff check src eval tests releases` 与 `uv run --locked ruff format --check src eval tests releases`。

## 边界与非显式约束

- 禁止向版本库提交私有机器地址、个人用户名、本机绝对路径、二进制权重文件（`*.safetensors`、`*.pt`、`*.bin`、`*.gguf`）或任何访问令牌；上传脚本 `releases/Qwen3.8-Flash-Next-W4A16-AutoRound-MTP-INT4-MSE/upload_release.py` 仅从环境变量 `HF_TOKEN` / `MODELSCOPE_API_TOKEN` 读取凭据且不落盘保存。
- 服务门禁与 `570K` 缓存逐出测试须在独占评测实例上执行，禁止直接压测正在承载其他任务的共享端口。
- 修改 `src/qwen38_quant/inc_config.py` 时，须保持 `vLLM v0.35.0` 的 `MergedColumnParallelLinear` 融合键名（`in_proj_qkvz`、`qkv_proj`）与 `Qwen4ExpMTP` 草稿头注意力别名映射通过单元测试，原因见 `docs/quantization_rationale_and_pitfalls.md`。
- 脱敏后的校准清单、导出信噪比、对数概率、系统门禁、吞吐与阶段 5 配对统计 JSON 保存在 `results/`；体积较大的原始预测与 1Hz/5s 遥测放在 `.gitignore` 排除的 `records/` 下。
