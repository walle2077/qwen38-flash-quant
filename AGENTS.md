# AGENTS.md — Qwen3.8-Flash-Next 量化、部署与评测（qwen38-flash-quant）

先读工作区根目录的 `AGENTS.md`；用词遵守 `writing-norms/术语对照表.md` 与 `writing-norms/rejected_wording.tsv`。本仓登记在工作区 `agent-config/CONTEXT-MAP.md`「并行项目」一节，用于产出并维护 `Qwen3.8-Flash-Next` 在 `vLLM v0.35.0` 上的两套开源量化模型、部署模板与配对评测工具；跨项目规则以工作区 `AGENTS.md` 为准，本仓内部约定以本文件 `AGENTS.md` 为准。

## 命令

- 环境用 `uv`：`pyproject.toml` 与 `uv.lock` 入库，`.venv/` 不入库；新检出后执行 `uv sync --locked` 与 `git config core.hooksPath scripts/hooks`。
- 快速全量单元测试（`< 2s`）：`uv run --locked pytest -q`；单文件测试：`uv run --locked pytest -q tests/test_invariants.py`。
- GPU 合成激活离群值测试（在装有 `torch` 的环境或 `vllm/vllm-openai:v0.35.0` 容器内执行）：`python3 src/qwen38_quant/gptq_w8_bf16scale.py --self-test`。
- 代码检查与格式化：`uv run --locked ruff check .` 与 `uv run --locked ruff format .`。

## 边界与非显式约束

- 本仓准备随开源模型卡公开：禁止提交本机个人用户名、私有机器路径、权重分片（`*.safetensors`、`*.pt`）或任何令牌；发布脚本只从环境变量 `HF_TOKEN` / `MODELSCOPE_API_TOKEN` 读取凭据。
- 实机服务门禁与全量评测禁止针对正在承载外部任务的服务端口直接压测；评测与 `570K` 逐出测试须在独占评测实例上运行。
- 修改 `src/qwen38_quant/inc_config.py` 时，必须同步验证 `vLLM v0.35.0` 的 `MergedColumnParallelLinear` 融合键名（`in_proj_qkvz`、`qkv_proj`）与 `Qwen4ExpMTP` 草稿头注意力别名，原因见 `docs/quantization_rationale_and_pitfalls.md`。
- 脱敏后的阶段量化、门禁与配对统计 JSON 汇总随仓保存在 `results/`；体积较大的评测原始回答、判分明细、外审原文、冻结测试集、公开校准样本与 `1Hz` / `5s` 硬件遥测用 `scripts/sync_campaign_records.sh` 只读同步到 `records/<批次>/`（不进版本库，随工作区自动备份保存）。
