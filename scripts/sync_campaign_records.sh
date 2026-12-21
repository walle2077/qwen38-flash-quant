#!/usr/bin/env bash
# Read-only rsync of live evaluation scratch data and remote 1Hz/5s hardware telemetry into
# workspace-backed `records/<campaign>/` without moving or locking files written by active jobs.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd -P)"
SCRATCH_DIR="${QWEN38_SCRATCH_DIR:?set QWEN38_SCRATCH_DIR}"
GPU_HOST="${QWEN38_GPU_HOST:?set QWEN38_GPU_HOST}"
REMOTE_OPS_DIR="${QWEN38_REMOTE_OPS_DIR:?set QWEN38_REMOTE_OPS_DIR}"
REMOTE_MODEL_REPORT="${QWEN38_REMOTE_MODEL_REPORT:-}"
CAMPAIGN_NAME="${1:-campaign_20261219_20261221}"

DEST="$REPO_ROOT/records/$CAMPAIGN_NAME"
mkdir -p "$DEST"/{test_and_calib_data,eval_passes,telemetry_and_logs,reviews_verbatim}

rsync -a "$SCRATCH_DIR/data" "$SCRATCH_DIR/calib_public_v2" "$SCRATCH_DIR/chat_template.jinja" \
  "$DEST/test_and_calib_data/"

rsync -a "$SCRATCH_DIR/passes" "$SCRATCH_DIR/passes_fullset" "$SCRATCH_DIR/comparison" \
  "$DEST/eval_passes/"

rsync -a "$SCRATCH_DIR/"*_gpt63_astra.md "$DEST/reviews_verbatim/"

if [ -d "$SCRATCH_DIR/resources" ]; then
  rsync -a "$SCRATCH_DIR/resources" "$DEST/telemetry_and_logs/"
fi
if [ -d "$SCRATCH_DIR/patrol" ]; then
  rsync -a "$SCRATCH_DIR/patrol" "$DEST/telemetry_and_logs/"
fi

rsync -a "$GPU_HOST:$REMOTE_OPS_DIR/telemetry_20261219/" "$DEST/telemetry_and_logs/telemetry_20261219/"
rsync -a \
  "$GPU_HOST:$REMOTE_OPS_DIR/attn8_convert_resources.log" \
  "$GPU_HOST:$REMOTE_OPS_DIR/intel_lossless_container_20261220.log" \
  "$GPU_HOST:$REMOTE_OPS_DIR/g001_data_disk_audit_20261219.md" \
  "$DEST/telemetry_and_logs/"

if [ -n "$REMOTE_MODEL_REPORT" ]; then
  rsync -a "$GPU_HOST:$REMOTE_MODEL_REPORT" "$DEST/telemetry_and_logs/gptq_v2_export_report.json"
fi

date -u '+%Y-%m-%dT%H:%M:%SZ' > "$DEST/LAST_SYNC_UTC.txt"
