#!/usr/bin/env python3
# EvalScope `use_cache` reuses existing `predictions/` + `reviews/` rows by item index, evaluating
# only unsampled items while keeping prompt prefix and judge rubric identical across the full split.
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import httpx
from run_tier2_pass import (
    OFFICIAL_THINKING_SAMPLING,
    diff_spec_metrics,
    fetch_vllm_metrics,
)


def seed_cache_from_tier2(
    src_es_dir: Path, dst_es_dir: Path, dataset_prefix: str | None = None
) -> None:
    """Copy existing predictions/ and reviews/ JSONL files into dst_es_dir if not yet present."""
    if not src_es_dir.exists():
        return
    for sub in ("predictions", "reviews"):
        src_sub = src_es_dir / sub
        if not src_sub.exists():
            continue
        for p in src_sub.rglob("*.jsonl"):
            if dataset_prefix and not p.name.startswith(dataset_prefix):
                continue
            rel = p.relative_to(src_es_dir)
            target = dst_es_dir / rel
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, target)


def remote_host_snapshot(out_json: Path) -> None:
    gpu_host = os.environ.get("QWEN38_GPU_HOST", "")
    remote_script = os.environ.get("QWEN38_REMOTE_TELEMETRY_PY", "")
    if not gpu_host or not remote_script:
        return
    out_json.parent.mkdir(parents=True, exist_ok=True)
    remote_tmp = f"/tmp/qwen38_snap_{out_json.stem}_{int(time.time() * 1000)}.json"
    try:
        raw = subprocess.check_output(
            [
                "ssh",
                gpu_host,
                f"python3 {remote_script} snapshot --out {remote_tmp} >/dev/null && cat {remote_tmp} && rm -f {remote_tmp}",
            ],
            timeout=20.0,
        )
        out_json.write_bytes(raw)
    except (subprocess.SubprocessError, OSError) as exc:
        print(f"[warn] remote_host_snapshot failed: {exc}", flush=True)


def local_diff_snapshots(
    s0_path: Path, s1_path: Path, out_diff: Path
) -> dict[str, Any]:
    if not (s0_path.exists() and s1_path.exists()):
        return {}
    from fine_telemetry import diff_snapshots

    s0 = json.loads(s0_path.read_text(encoding="utf-8"))
    s1 = json.loads(s1_path.read_text(encoding="utf-8"))
    res = diff_snapshots(s0, s1)
    out_diff.write_text(
        json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return res


def run_cached_full_benchmark(
    group_name: str,
    base_url: str,
    model_id: str,
    work_dir: Path,
    datasets: list[str],
    dataset_args: dict[str, Any],
    batch_size: int,
    max_tokens: int,
) -> dict[str, Any]:
    from evalscope import TaskConfig, run_task
    from evalscope.constants import EvalType

    work_dir.mkdir(parents=True, exist_ok=True)
    snap0 = work_dir / "telemetry_t0.json"
    snap1 = work_dir / "telemetry_t1.json"
    diff_out = work_dir / "telemetry_fine_diff.json"
    if diff_out.exists() and list((work_dir / "reports").rglob("*.json")):
        fine_diff = json.loads(diff_out.read_text(encoding="utf-8"))
        print(
            f"=== SKIPPING ALREADY-COMPLETED STAGE {group_name} (preserving telemetry) ===",
            flush=True,
        )
        return {
            "group": group_name,
            "effort": "xhigh",
            "datasets": datasets,
            "batch_size": batch_size,
            "max_tokens": max_tokens,
            "skipped_already_completed": True,
            "fine_hardware_and_engine_telemetry": fine_diff,
        }
    for stale_rerun in (work_dir / "reviews").rglob("*.rerun-*"):
        stale_rerun.unlink(missing_ok=True)
    remote_host_snapshot(snap0)
    t0 = time.time()
    m_before = fetch_vllm_metrics(base_url)
    cfg = TaskConfig(
        model=model_id,
        api_url=base_url,
        api_key="EMPTY",
        eval_type=EvalType.OPENAI_API,
        datasets=datasets,
        dataset_args=dataset_args,
        generation_config={
            **OFFICIAL_THINKING_SAMPLING,
            "max_tokens": max_tokens,
            "reasoning_effort": "xhigh",
            "extra_body": {
                "min_p": 0.0,
                "chat_template_kwargs": {
                    "enable_thinking": True,
                    "reasoning_effort": "xhigh",
                },
            },
            "batch_size": batch_size,
            "timeout": 2400,
        },
        eval_batch_size=batch_size,
        limit=None,  # 100% FULL OFFICIAL DATASET!
        use_cache=str(work_dir),
        rerun_review=True,
        seed=42,
        work_dir=str(work_dir),
        no_timestamp=True,
    )
    run_task(task_cfg=cfg)
    dt = time.time() - t0
    m_after = fetch_vllm_metrics(base_url)
    remote_host_snapshot(snap1)
    fine_diff = local_diff_snapshots(snap0, snap1, diff_out)
    spec_delta = diff_spec_metrics(m_before, m_after)
    gen_tok = spec_delta["generation_tokens_delta"]
    eff_tps = round(gen_tok / dt, 2) if dt > 0 else 0.0
    info = {
        "group": group_name,
        "effort": "xhigh",
        "datasets": datasets,
        "batch_size": batch_size,
        "max_tokens": max_tokens,
        "elapsed_s": round(dt, 2),
        "effective_gen_tok_per_s": eff_tps,
        "vllm_metrics_delta": spec_delta,
        "fine_hardware_and_engine_telemetry": fine_diff,
    }
    print(
        f"=== FULLSET FINISHED {group_name} in {dt:.1f}s ({eff_tps} gen tok/s) ===",
        flush=True,
    )
    print(json.dumps(info, ensure_ascii=False), flush=True)
    return info


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tag", type=str, required=True, help="intel_lossless or attn8_mtpw4"
    )
    parser.add_argument("--base-url", type=str, default="http://127.0.0.1:8000/v1")
    parser.add_argument("--root-dir", type=Path, required=True)
    parser.add_argument("--include-mathvision-3040", action="store_true")
    args = parser.parse_args()

    tier2_dir = args.root_dir / "passes" / args.tag
    full_dir = args.root_dir / "passes_fullset" / args.tag
    full_dir.mkdir(parents=True, exist_ok=True)

    client = httpx.Client(base_url=args.base_url.rstrip("/"), timeout=30.0)
    model_id = client.get("/models").json()["data"][0]["id"]
    print(
        f"Starting Full-Set Delta Run `{args.tag}` against {args.base_url} (model={model_id})",
        flush=True,
    )

    t_all = time.time()
    m_start = fetch_vllm_metrics(args.base_url)
    stages: list[dict[str, Any]] = []

    # 1. AIME 2026 (30/30, 100% cached from Tier-2) + AIME 2025 (30/30 delta)
    seed_cache_from_tier2(
        tier2_dir / "es_aime_xhigh", full_dir / "es_aime_full_xhigh", "aime26_"
    )
    stages.append(
        run_cached_full_benchmark(
            group_name="full_aime25_26_xhigh",
            base_url=args.base_url,
            model_id=model_id,
            work_dir=full_dir / "es_aime_full_xhigh",
            datasets=["aime26", "aime25"],
            dataset_args={},
            batch_size=6,
            max_tokens=65536,
        )
    )

    # 2. IFBench (300/300: 50 cached + 250 delta — Qwen3.8 Official Model Card benchmark)
    seed_cache_from_tier2(
        tier2_dir / "es_if_xhigh", full_dir / "es_ifbench_full_xhigh", "ifbench_"
    )
    stages.append(
        run_cached_full_benchmark(
            group_name="full_ifbench300_xhigh",
            base_url=args.base_url,
            model_id=model_id,
            work_dir=full_dir / "es_ifbench_full_xhigh",
            datasets=["ifbench"],
            dataset_args={},
            batch_size=10,
            max_tokens=32768,
        )
    )

    # 3. GPQA Diamond (198/198: 40 cached + 158 delta) & LiveCodeBench v6 (subset 'v6', exact 175/175 official window)
    seed_cache_from_tier2(
        tier2_dir / "es_gpqa_lcb_xhigh", full_dir / "es_gpqa_lcb_full_xhigh", "gpqa_"
    )
    stages.append(
        run_cached_full_benchmark(
            group_name="full_gpqa198_lcb175_xhigh",
            base_url=args.base_url,
            model_id=model_id,
            work_dir=full_dir / "es_gpqa_lcb_full_xhigh",
            datasets=["gpqa_diamond", "live_code_bench"],
            dataset_args={"live_code_bench": {"subset_list": ["v6"]}},
            batch_size=4,
            max_tokens=49152,
        )
    )

    # 4. RealWorldQA (765/765: 40 cached + 725 delta)
    seed_cache_from_tier2(
        tier2_dir / "es_realworldqa_xhigh", full_dir / "es_realworldqa_full_xhigh"
    )
    stages.append(
        run_cached_full_benchmark(
            group_name="full_realworldqa765_xhigh",
            base_url=args.base_url,
            model_id=model_id,
            work_dir=full_dir / "es_realworldqa_full_xhigh",
            datasets=["real_world_qa"],
            dataset_args={},
            batch_size=8,
            max_tokens=16384,
        )
    )

    # 5. MathVision official natural-distribution testmini (304/304)
    stages.append(
        run_cached_full_benchmark(
            group_name="full_mathvision_testmini304_xhigh",
            base_url=args.base_url,
            model_id=model_id,
            work_dir=full_dir / "es_mathvision_testmini304_xhigh",
            datasets=["math_vision"],
            dataset_args={"math_vision": {"eval_split": "testmini"}},
            batch_size=5,
            max_tokens=32768,
        )
    )

    # 6. IFEval (541/541: 50 cached + 491 delta — placed after all Qwen Official Card benchmarks)
    seed_cache_from_tier2(
        tier2_dir / "es_if_xhigh", full_dir / "es_ifeval_full_xhigh", "ifeval_"
    )
    stages.append(
        run_cached_full_benchmark(
            group_name="full_ifeval541_xhigh",
            base_url=args.base_url,
            model_id=model_id,
            work_dir=full_dir / "es_ifeval_full_xhigh",
            datasets=["ifeval"],
            dataset_args={},
            batch_size=6,
            max_tokens=32768,
        )
    )

    # 6. Optional full 3,040-item MathVision test split (50 cached + 2,990 delta)
    if args.include_mathvision_3040:
        seed_cache_from_tier2(
            tier2_dir / "es_mathvision_xhigh", full_dir / "es_mathvision_full3040_xhigh"
        )
        stages.append(
            run_cached_full_benchmark(
                group_name="full_mathvision3040_xhigh",
                base_url=args.base_url,
                model_id=model_id,
                work_dir=full_dir / "es_mathvision_full3040_xhigh",
                datasets=["math_vision"],
                dataset_args={},
                batch_size=8,
                max_tokens=32768,
            )
        )

    total_dt = time.time() - t_all
    manifest = {
        "tag": args.tag,
        "model_id": model_id,
        "total_elapsed_s": round(total_dt, 2),
        "overall_vllm_metrics_delta": diff_spec_metrics(
            m_start, fetch_vllm_metrics(args.base_url)
        ),
        "stages": stages,
    }
    (full_dir / "fullset_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"ALL FULL-SET STAGES COMPLETE FOR `{args.tag}` IN {total_dt / 60.0:.2f} MIN!",
        flush=True,
    )


if __name__ == "__main__":
    main()
