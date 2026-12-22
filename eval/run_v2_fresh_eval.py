#!/usr/bin/env python3
# Passing `max_tokens=None` lets vLLM v0.35.0 allocate the full remaining `131,072 - input_tokens`
# budget dynamically; EvalScope v1.16.0 `use_cache` must only be enabled when `configs/task_config.yaml`
# already exists from an interrupted run, otherwise EvalScope fails looking for prior config metadata.
from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx
from probe_ruler_stateful import eval_dataset
from run_fullset_delta import local_diff_snapshots, remote_host_snapshot
from run_tier2_pass import (
    OFFICIAL_THINKING_SAMPLING,
    diff_spec_metrics,
    fetch_vllm_metrics,
    run_video_probe,
)

BFCL_DATASET_ARGS: dict[str, Any] = {
    "bfcl_v4": {
        "subset_list": [
            "live_simple",
            "live_multiple",
            "live_parallel",
            "live_irrelevance",
        ],
        "extra_params": {
            "is_fc_model": True,
            "underscore_to_dot": True,
        },
    }
}


OFFLINE_ARROW_MAP: dict[tuple[str, str], str] = {
    (
        "evalscope/aime26",
        "test",
    ): "evalscope_aime26-7289c1d8c783b6430e64a70de92eb1fd",
    (
        "allenai/IFBench_test",
        "train",
    ): "allenai_IFBench_test-9546961cd36b6677d333b99d7d162d11",
    (
        "AI-ModelScope/gpqa_diamond",
        "train",
    ): "AI-ModelScope_gpqa_diamond-90b43b6c3a7b2ed31bfb52f32ae2b2bd",
    (
        "evalscope/livecodebench_code_generation_lite_parquet",
        "test",
    ): "evalscope_livecodebench_code_generation_lite_parquet-319d35f7303b06941e24d6eacc61f799",
    (
        "lmms-lab/RealWorldQA",
        "test",
    ): "lmms-lab_RealWorldQA-60dae81c42ac7812cab25d3b0d68df1a",
    (
        "evalscope/MathVision",
        "testmini",
    ): "evalscope_MathVision-4d0e24d47d00ddd3938a01390daffb6f",
    (
        "opencompass/ifeval",
        "train",
    ): "opencompass_ifeval-c21bb6cf358a0b734cc646b63c38f9dc",
    (
        "ZhipuAI/LongBench-v2",
        "train",
    ): "ZhipuAI_LongBench-v2-0054213697ccd4bf1ad9e9638671bcf6",
}


def install_offline_arrow_loader(arrow_dir: Path) -> None:
    import datasets
    from evalscope.api.dataset.hub import DatasetHub

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"

    def _offline_load(
        self: Any,
        split: str,
        subset: str = "default",
        *,
        _snapshot_cache_dir: Any = None,
        **kwargs: Any,
    ) -> Any:
        key = (self.data_id_or_path, split)
        folder = OFFLINE_ARROW_MAP.get(key)
        if not folder:
            raise FileNotFoundError(
                f"Offline Arrow cache missing for dataset={self.data_id_or_path!r} split={split!r} subset={subset!r}"
            )
        target = arrow_dir / folder
        if not target.is_dir():
            raise FileNotFoundError(f"Offline Arrow directory not found: {target}")
        return datasets.load_from_disk(str(target))

    DatasetHub.load = _offline_load  # type: ignore[method-assign]


def capture_telemetry_snapshot(
    out_json: Path, local_telemetry_script: Path | None
) -> None:
    eff_local = local_telemetry_script
    if eff_local is None and os.environ.get("QWEN38_LOCAL_TELEMETRY_SCRIPT"):
        eff_local = Path(os.environ["QWEN38_LOCAL_TELEMETRY_SCRIPT"])
    if eff_local is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                sys.executable,
                str(eff_local),
                "snapshot",
                "--out",
                str(out_json),
            ],
            check=False,
            timeout=25.0,
        )
    else:
        remote_host_snapshot(out_json)


def run_evalscope_stage(
    group_name: str,
    effort: str,
    base_url: str,
    model_id: str,
    work_dir: Path,
    datasets: list[str],
    dataset_args: dict[str, Any],
    batch_size: int,
    max_tokens: int | None = None,
    limit: int | None = None,
    local_telemetry_script: Path | None = None,
) -> dict[str, Any]:
    from evalscope import TaskConfig, run_task
    from evalscope.constants import EvalType

    work_dir.mkdir(parents=True, exist_ok=True)
    snap0 = work_dir / "telemetry_t0.json"
    snap1 = work_dir / "telemetry_t1.json"
    diff_out = work_dir / "telemetry_fine_diff.json"
    report_files = list((work_dir / "reports").rglob("*.json"))
    if diff_out.exists() and len(report_files) >= len(datasets):
        fine_diff = json.loads(diff_out.read_text(encoding="utf-8"))
        print(
            f"=== SKIPPING ALREADY-COMPLETED STAGE {group_name} ({effort}) ===",
            flush=True,
        )
        return {
            "group": group_name,
            "effort": effort,
            "datasets": datasets,
            "limit": limit,
            "batch_size": batch_size,
            "max_tokens": max_tokens or "AUTO_FULL_128K",
            "skipped_already_completed": True,
            "fine_hardware_and_engine_telemetry": fine_diff,
        }

    # P0-1 fix: EvalScope 1.16.0 requires configs/task_config.yaml when use_cache is set with rerun_review=False
    snapshot_yaml = work_dir / "configs" / "task_config.yaml"
    resume_cache = str(work_dir) if snapshot_yaml.is_file() else None

    if snap0.exists() and not (work_dir / "telemetry_t0_initial.json").exists():
        (work_dir / "telemetry_t0_initial.json").write_bytes(snap0.read_bytes())
    capture_telemetry_snapshot(snap0, local_telemetry_script)
    t0 = time.time()
    m_before = fetch_vllm_metrics(base_url)

    clean_sampling = {
        k: v
        for k, v in OFFICIAL_THINKING_SAMPLING.items()
        if k not in ("max_tokens", "max_completion_tokens")
    }
    gen_cfg: dict[str, Any] = {
        **clean_sampling,
        "reasoning_effort": effort,
        "extra_body": {
            "min_p": 0.0,
            "chat_template_kwargs": {
                "enable_thinking": True,
                "reasoning_effort": effort,
            },
        },
        "batch_size": batch_size,
        "timeout": 7200,
    }
    if max_tokens is not None:
        gen_cfg["max_tokens"] = max_tokens

    cfg = TaskConfig(
        model=model_id,
        api_url=base_url,
        api_key="EMPTY",
        eval_type=EvalType.OPENAI_API,
        datasets=datasets,
        dataset_args=dataset_args,
        generation_config=gen_cfg,
        eval_batch_size=batch_size,
        limit=limit,
        use_cache=resume_cache,
        rerun_review=bool(resume_cache),
        seed=42,
        work_dir=str(work_dir),
        no_timestamp=True,
    )
    run_task(task_cfg=cfg)
    dt = time.time() - t0
    m_after = fetch_vllm_metrics(base_url)
    capture_telemetry_snapshot(snap1, local_telemetry_script)
    fine_diff = local_diff_snapshots(snap0, snap1, diff_out)
    spec_delta = diff_spec_metrics(m_before, m_after)
    gen_tok = spec_delta["generation_tokens_delta"]
    eff_tps = round(gen_tok / dt, 2) if dt > 0 else 0.0
    info = {
        "group": group_name,
        "effort": effort,
        "datasets": datasets,
        "limit": limit,
        "batch_size": batch_size,
        "max_tokens": max_tokens or "AUTO_FULL_128K",
        "elapsed_s": round(dt, 2),
        "effective_gen_tok_per_s": eff_tps,
        "vllm_metrics_delta": spec_delta,
        "fine_hardware_and_engine_telemetry": fine_diff,
    }
    print(
        f"=== FORMAL EVAL FINISHED {group_name} ({effort}) in {dt:.1f}s ({eff_tps} gen tok/s) ===",
        flush=True,
    )
    print(json.dumps(info, ensure_ascii=False), flush=True)
    return info


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", type=str, default="v2_gdn8calib_fp32state")
    parser.add_argument("--base-url", type=str, default="http://127.0.0.1:8000/v1")
    parser.add_argument("--root-dir", type=Path, required=True)
    parser.add_argument(
        "--expected-model",
        type=str,
        default="Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4",
        help="Strict primary served model ID check (P1-3) so we never evaluate a stale container.",
    )
    parser.add_argument(
        "--offline-arrow-dir",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--local-telemetry-script",
        type=Path,
        default=None,
    )
    args = parser.parse_args()

    if args.offline_arrow_dir is not None:
        install_offline_arrow_loader(args.offline_arrow_dir)
    if args.local_telemetry_script is not None:
        os.environ["QWEN38_LOCAL_TELEMETRY_SCRIPT"] = str(args.local_telemetry_script)

    full_dir = args.root_dir / "passes_fullset" / args.tag
    med_dir = args.root_dir / "passes" / args.tag
    full_dir.mkdir(parents=True, exist_ok=True)
    med_dir.mkdir(parents=True, exist_ok=True)

    client = httpx.Client(base_url=args.base_url.rstrip("/"), timeout=30.0)
    models_data = client.get("/models").json()["data"]
    model_id = models_data[0]["id"]
    if args.expected_model and model_id != args.expected_model:
        raise RuntimeError(
            f"Primary served model mismatch! Expected `{args.expected_model}`, got `{model_id}` (all={models_data})"
        )
    print(
        f"Starting Formal Full-128K Evaluation `{args.tag}` against {args.base_url} (verified model={model_id})",
        flush=True,
    )

    # Hard pre-flight assertion: verify MTP-3 speculative decoding is actively drafting tokens!
    m_pre_probe = fetch_vllm_metrics(args.base_url)
    probe_resp = client.post(
        "/chat/completions",
        json={
            "model": model_id,
            "messages": [
                {"role": "user", "content": "Count from 1 to 15 separated by commas."}
            ],
            "temperature": 0.0,
            "max_tokens": 48,
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )
    probe_resp.raise_for_status()
    mtp_probe_delta = diff_spec_metrics(m_pre_probe, fetch_vllm_metrics(args.base_url))
    if int(mtp_probe_delta.get("draft_tokens") or 0) <= 0:
        raise RuntimeError(
            f"CRITICAL: MTP-3 speculative decoding is NOT active on {args.base_url}! Probe delta: {mtp_probe_delta}"
        )
    print(
        f"Verified MTP-3 speculative decoding ACTIVE: {mtp_probe_delta}",
        flush=True,
    )

    t_all = time.time()
    m_start = fetch_vllm_metrics(args.base_url)
    stages: list[dict[str, Any]] = []

    # --- PART A: Fast Multimodal Video (4) + BFCL xhigh (76) + Medium-Tier Matched 236 Items ---
    vid_manifest = json.loads(
        (args.root_dir / "data" / "frozen_videos" / "video_manifest.json").read_text()
    )
    vid_out = med_dir / "video_temporal_xhigh.jsonl"
    if not vid_out.is_file():
        t_v0 = time.time()
        vid_res = run_video_probe(args.base_url, vid_manifest, vid_out)
        stages.append(
            {
                "group": "video_mp4_xhigh",
                "elapsed_s": round(time.time() - t_v0, 2),
                "video_summary": vid_res,
            }
        )

    stages.append(
        run_evalscope_stage(
            "xhigh_bfcl76",
            "xhigh",
            args.base_url,
            model_id,
            med_dir / "es_bfcl_xhigh",
            ["bfcl_v4"],
            BFCL_DATASET_ARGS,
            batch_size=8,
            max_tokens=None,
            limit=20,
        )
    )
    stages.append(
        run_evalscope_stage(
            "med_bfcl76",
            "medium",
            args.base_url,
            model_id,
            med_dir / "es_bfcl_medium",
            ["bfcl_v4"],
            BFCL_DATASET_ARGS,
            batch_size=8,
            max_tokens=None,
            limit=20,
        )
    )
    stages.append(
        run_evalscope_stage(
            "med_aime26_30",
            "medium",
            args.base_url,
            model_id,
            med_dir / "es_aime_medium",
            ["aime26"],
            {},
            batch_size=6,
            max_tokens=None,
            limit=None,
        )
    )
    stages.append(
        run_evalscope_stage(
            "med_gpqa40_lcb40",
            "medium",
            args.base_url,
            model_id,
            med_dir / "es_gpqa_lcb_medium",
            ["gpqa_diamond", "live_code_bench"],
            {"live_code_bench": {"subset_list": ["release_v6"]}},
            batch_size=8,
            max_tokens=None,
            limit=40,
        )
    )
    stages.append(
        run_evalscope_stage(
            "med_ifbench50",
            "medium",
            args.base_url,
            model_id,
            med_dir / "es_if_medium",
            ["ifbench"],
            {},
            batch_size=8,
            max_tokens=None,
            limit=50,
        )
    )

    # --- PART B: 100% Full Official Model Card Benchmarks @ xhigh (2,343 items, full 128K window) ---
    stages.append(
        run_evalscope_stage(
            "full_aime25_26_xhigh",
            "xhigh",
            args.base_url,
            model_id,
            full_dir / "es_aime_full_xhigh",
            ["aime26", "aime25"],
            {},
            batch_size=3,
            max_tokens=None,
            limit=None,
        )
    )
    stages.append(
        run_evalscope_stage(
            "full_ifbench300_xhigh",
            "xhigh",
            args.base_url,
            model_id,
            full_dir / "es_ifbench_full_xhigh",
            ["ifbench"],
            {},
            batch_size=5,
            max_tokens=None,
            limit=None,
        )
    )
    stages.append(
        run_evalscope_stage(
            "full_gpqa198_lcb175_xhigh",
            "xhigh",
            args.base_url,
            model_id,
            full_dir / "es_gpqa_lcb_full_xhigh",
            ["gpqa_diamond", "live_code_bench"],
            {"live_code_bench": {"subset_list": ["v6"]}},
            batch_size=3,
            max_tokens=None,
            limit=None,
        )
    )
    stages.append(
        run_evalscope_stage(
            "full_realworldqa765_xhigh",
            "xhigh",
            args.base_url,
            model_id,
            full_dir / "es_realworldqa_full_xhigh",
            ["real_world_qa"],
            {},
            batch_size=8,
            max_tokens=None,
            limit=None,
        )
    )
    stages.append(
        run_evalscope_stage(
            "full_mathvision_testmini304_xhigh",
            "xhigh",
            args.base_url,
            model_id,
            full_dir / "es_mathvision_testmini304_xhigh",
            ["math_vision"],
            {"math_vision": {"eval_split": "testmini"}},
            batch_size=6,
            max_tokens=None,
            limit=None,
        )
    )
    stages.append(
        run_evalscope_stage(
            "full_ifeval541_xhigh",
            "xhigh",
            args.base_url,
            model_id,
            full_dir / "es_ifeval_full_xhigh",
            ["ifeval"],
            {},
            batch_size=8,
            max_tokens=None,
            limit=None,
        )
    )

    # --- PART C: Long-Context LongBench-v2 (30 items) + RULER 32K/64K/112K (36 items) ---
    stages.append(
        run_evalscope_stage(
            "longctx_longbench_v2_xhigh",
            "xhigh",
            args.base_url,
            model_id,
            med_dir / "es_longbench_v2_xhigh",
            ["longbench_v2"],
            {"longbench_v2": {"subset_list": ["short"]}},
            batch_size=2,
            max_tokens=None,
            limit=30,
        )
    )
    t_r0 = time.time()
    asyncio.run(
        eval_dataset(
            args.root_dir / "data" / "frozen_ruler_36.jsonl",
            med_dir / "ruler_36_xhigh.jsonl",
            args.base_url,
            "xhigh",
            concurrency=1,
        )
    )
    stages.append(
        {"group": "ruler_36_xhigh", "elapsed_s": round(time.time() - t_r0, 2)}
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
    print(f"ALL FORMAL STAGES COMPLETE IN {total_dt / 60.0:.2f} MIN!", flush=True)


if __name__ == "__main__":
    main()
