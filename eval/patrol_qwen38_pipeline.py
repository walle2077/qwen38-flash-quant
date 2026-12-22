#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import httpx


def fetch_metrics(base_url: str) -> dict[str, float]:
    root = base_url.rstrip("/")
    root = root.removesuffix("/v1")
    out: dict[str, float] = {}
    try:
        r = httpx.get(f"{root}/metrics", timeout=8.0)
        r.raise_for_status()
        for ln in r.text.split("\n"):
            if not ln or ln.startswith("#"):
                continue
            parts = ln.split()
            if len(parts) >= 2:
                try:
                    out[parts[0]] = float(parts[-1])
                except ValueError:
                    pass
    except (httpx.HTTPError, OSError, ValueError):
        return {}
    return out


def sum_metric(m: dict[str, float], substr: str) -> float:
    return sum(v for k, v in m.items() if substr in k)


def count_completed_rows(root_dir: Path, tag: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for base in (root_dir / "passes_fullset" / tag, root_dir / "passes" / tag):
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("predictions/**/*.jsonl")):
            n = sum(1 for ln in p.read_text(encoding="utf-8").split("\n") if ln.strip())
            counts[f"{base.parent.name}/{p.parent.parent.parent.name}/{p.name}"] = n
        for custom in ("ruler_36_xhigh.jsonl", "video_temporal_xhigh.jsonl"):
            cp = base / custom
            if cp.is_file():
                counts[f"{base.parent.name}/{custom}"] = sum(
                    1 for ln in cp.read_text(encoding="utf-8").split("\n") if ln.strip()
                )
    return counts


def probe_gpu_host(
    gpu_host: str,
    data_mount: str = "/data",
    container_name: str = "qwen38-chat-ssd",
) -> dict[str, Any]:
    if not gpu_host:
        return {"ssh_ok": False, "error": "gpu_host not configured"}
    cmd = (
        f"df -BG {data_mount} | tail -n 1; "
        "echo '---'; "
        "pgrep -fc '[g]001_fine_telemetry.py daemon' || true; "
        "echo '---'; "
        "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,power.draw --format=csv,noheader,nounits; "
        "echo '---'; "
        f"docker ps --filter name={container_name} --format '{{{{.Names}}}}|{{{{.Status}}}}'"
    )
    try:
        raw = subprocess.check_output(
            ["ssh", "-o", "ConnectTimeout=8", gpu_host, cmd],
            text=True,
            timeout=15.0,
        )
        blocks = [b.strip() for b in raw.split("---")]
        df_parts = blocks[0].split() if blocks[0] else []
        avail_gib = int(df_parts[3].rstrip("G")) if len(df_parts) >= 4 else -1
        telem_procs = int(blocks[1]) if blocks[1].isdigit() else 0
        gpu_parts = [x.strip() for x in blocks[2].split(",")] if len(blocks) > 2 else []
        return {
            "ssh_ok": True,
            "data_avail_gib": avail_gib,
            "telemetry_daemon_procs": telem_procs,
            "gpu_util_pct": float(gpu_parts[0]) if len(gpu_parts) >= 4 else None,
            "gpu_mem_used_mib": float(gpu_parts[1]) if len(gpu_parts) >= 4 else None,
            "gpu_power_w": float(gpu_parts[3]) if len(gpu_parts) >= 4 else None,
            "container_status": blocks[3] if len(blocks) > 3 else "",
        }
    except (subprocess.SubprocessError, OSError, ValueError) as exc:
        return {"ssh_ok": False, "error": str(exc)}


def compute_patrol_deltas(
    prev: dict[str, Any],
    now: float,
    gen_tok: float,
    preempt: float,
    total_rows: int,
) -> dict[str, float | int | None]:
    prev_vllm = prev.get("vllm_live") or {}
    prev_eval = prev.get("eval_progress") or {}
    prev_ts = float(prev.get("timestamp", now))
    prev_gen = float(prev_vllm.get("gen_tok_total", prev.get("gen_tok", gen_tok)))
    prev_pre = float(prev_vllm.get("preemptions_total", prev.get("preempt", preempt)))
    prev_rows = int(prev_eval.get("total_rows", prev.get("total_rows", total_rows)))

    dt = now - prev_ts
    gen_delta = gen_tok - prev_gen
    preempt_delta = preempt - prev_pre
    rows_delta = total_rows - prev_rows
    avg_tps = round(gen_delta / dt, 2) if (dt > 5.0 and gen_delta >= 0) else None
    return {
        "dt": dt,
        "gen_delta": gen_delta,
        "preempt_delta": preempt_delta,
        "rows_delta": rows_delta,
        "avg_tps": avg_tps,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root-dir", type=Path, required=True)
    parser.add_argument("--active-tag", type=str, default="v2_gdn8calib_fp32state")
    parser.add_argument("--base-url", type=str, default="http://127.0.0.1:8000/v1")
    parser.add_argument(
        "--gpu-host",
        type=str,
        default=os.environ.get("QWEN38_GPU_HOST", "localhost"),
    )
    parser.add_argument("--stage-budget-min", type=float, default=0.0)
    parser.add_argument("--stage-start-epoch", type=float, default=0.0)
    args = parser.parse_args()

    patrol_dir = args.root_dir / "patrol"
    patrol_dir.mkdir(parents=True, exist_ok=True)
    state_path = patrol_dir / "patrol_state.json"
    ledger_path = patrol_dir / "patrol_ledger.jsonl"

    now = time.time()
    prev = (
        json.loads(state_path.read_text(encoding="utf-8"))
        if state_path.is_file()
        else {}
    )

    host = probe_gpu_host(args.gpu_host)
    m = fetch_metrics(args.base_url)
    gen_tok = sum_metric(m, "generation_tokens_total")
    prompt_tok = sum_metric(m, "prompt_tokens_total")
    preempt = sum_metric(m, "num_preemptions_total")
    running_req = sum_metric(m, "num_requests_running")
    waiting_req = sum_metric(m, "num_requests_waiting")

    row_counts = count_completed_rows(args.root_dir, args.active_tag)
    total_rows = sum(row_counts.values())

    d = compute_patrol_deltas(prev, now, gen_tok, preempt, total_rows)
    dt = float(d["dt"] or 0.0)
    gen_delta = float(d["gen_delta"] or 0.0)
    preempt_delta = float(d["preempt_delta"] or 0.0)
    rows_delta = int(d["rows_delta"] or 0)
    avg_tps = d["avg_tps"]

    signals: list[str] = []
    if not host.get("ssh_ok"):
        signals.append("ALERT_SSH_HOST_FAILED")
    else:
        if int(host.get("data_avail_gib", 999)) < 25:
            signals.append("ALERT_DISK_LOW_LT_25G")
        if int(host.get("telemetry_daemon_procs", 0)) == 0:
            signals.append("ALERT_TELEMETRY_DAEMON_DOWN")
    if preempt_delta > 0:
        signals.append(f"ALERT_KV_PREEMPTIONS_DELTA_{int(preempt_delta)}")
    if dt > 300.0 and m and gen_delta <= 0 and rows_delta <= 0 and running_req == 0:
        signals.append("ALERT_IDLE_OR_STAGE_TRANSITION")
    if (
        args.stage_budget_min > 0
        and args.stage_start_epoch > 0
        and ((now - args.stage_start_epoch) / 60.0) > 1.5 * args.stage_budget_min
    ):
        signals.append("ALERT_STAGE_EXCEEDED_1_5X_BUDGET")

    cur = {
        "timestamp": round(now, 2),
        "iso_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)),
        "active_tag": args.active_tag,
        "window_s": round(dt, 1),
        "signals": signals or ["OK_HEALTHY"],
        "host": host,
        "vllm_live": {
            "metrics_reachable": bool(m),
            "running_requests": running_req,
            "waiting_requests": waiting_req,
            "gen_tok_total": int(gen_tok),
            "prompt_tok_total": int(prompt_tok),
            "gen_tok_delta": int(gen_delta),
            "window_avg_gen_tok_per_s": avg_tps,
            "preemptions_total": int(preempt),
            "preemptions_delta": int(preempt_delta),
        },
        "eval_progress": {
            "total_rows": total_rows,
            "rows_delta": rows_delta,
            "by_file": row_counts,
        },
    }
    state_path.write_text(
        json.dumps(cur, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    with ledger_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(cur, ensure_ascii=False) + "\n")
    print(json.dumps(cur, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
