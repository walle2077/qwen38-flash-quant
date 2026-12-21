#!/usr/bin/env python3
# Re-sampling only truncated items from scratch introduces selective-restart bias `p(1-p)(mu_s - mu_l)`.
# For text tasks we eliminate that bias by continuing from the exact prior token prefix via `/v1/completions`
# (`P(x_{1:T}) = P(x_{1:L}) P(x_{L+1:T} | x_{1:L})`). OpenAI `/v1/completions` cannot carry image tensors,
# so image tasks fall back to full-window resample of truncated rows and mark `multimodal_selective_resample`.
from __future__ import annotations

import argparse
import asyncio
import copy
import json
import shutil
import time
from pathlib import Path
from typing import Any

import httpx
from evalscope import TaskConfig, run_task
from evalscope.constants import EvalType
from probe_ruler_stateful import eval_dataset
from run_fullset_delta import local_diff_snapshots, remote_g001_snapshot
from run_tier2_pass import (
    OFFICIAL_THINKING_SAMPLING,
    diff_spec_metrics,
    fetch_vllm_metrics,
    run_video_probe,
)

MAX_MODEL_LEN = 131072

STAGE_SPECS: list[dict[str, Any]] = [
    {
        "group": "full_aime25_26_xhigh",
        "subdir": "es_aime_full_xhigh",
        "datasets": ["aime26", "aime25"],
        "dataset_args": {},
        "valid_prefixes": ("aime26_", "aime25_"),
        "expected_total": 60,
        "is_multimodal": False,
        "batch_size": 2,
    },
    {
        "group": "full_ifbench300_xhigh",
        "subdir": "es_ifbench_full_xhigh",
        "datasets": ["ifbench"],
        "dataset_args": {},
        "valid_prefixes": ("ifbench_",),
        "expected_total": 300,
        "is_multimodal": False,
        "batch_size": 3,
    },
    {
        "group": "full_gpqa198_lcb175_xhigh",
        "subdir": "es_gpqa_lcb_full_xhigh",
        "datasets": ["gpqa_diamond", "live_code_bench"],
        "dataset_args": {"live_code_bench": {"subset_list": ["v6"]}},
        "valid_prefixes": ("gpqa_diamond_", "live_code_bench_v6."),
        "expected_total": 373,
        "is_multimodal": False,
        "batch_size": 3,
    },
    {
        "group": "full_realworldqa765_xhigh",
        "subdir": "es_realworldqa_full_xhigh",
        "datasets": ["real_world_qa"],
        "dataset_args": {},
        "valid_prefixes": ("real_world_qa_",),
        "expected_total": 765,
        "is_multimodal": True,
        "batch_size": 3,
    },
    {
        "group": "full_mathvision_testmini304_xhigh",
        "subdir": "es_mathvision_testmini304_xhigh",
        "datasets": ["math_vision"],
        "dataset_args": {"math_vision": {"eval_split": "testmini"}},
        "valid_prefixes": ("math_vision_",),
        "expected_total": 304,
        "is_multimodal": True,
        "batch_size": 3,
    },
    {
        "group": "full_ifeval541_xhigh",
        "subdir": "es_ifeval_full_xhigh",
        "datasets": ["ifeval"],
        "dataset_args": {},
        "valid_prefixes": ("ifeval_",),
        "expected_total": 541,
        "is_multimodal": False,
        "batch_size": 3,
    },
]


def extract_stop_reason(row: dict[str, Any]) -> str:
    mo = row.get("model_output") or {}
    choices = mo.get("choices") or []
    if choices and isinstance(choices[0], dict):
        sr = choices[0].get("stop_reason") or choices[0].get("finish_reason")
        if sr:
            return str(sr)
    return str(mo.get("stop_reason") or row.get("stop_reason") or "")


async def continue_text_row_exact_prefix(
    root_client: httpx.AsyncClient,
    v1_client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    model_id: str,
    row: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Continue a truncated text trajectory from its exact generated token prefix via /v1/completions."""
    async with sem:
        t0 = time.time()
        in_msgs = [
            {"role": m["role"], "content": m["content"]} for m in row["messages"][:-1]
        ]
        t_in_resp = await root_client.post(
            "/tokenize",
            json={
                "model": model_id,
                "messages": in_msgs,
                "add_generation_prompt": True,
                "chat_template_kwargs": {
                    "enable_thinking": True,
                    "reasoning_effort": "xhigh",
                },
            },
        )
        t_in_resp.raise_for_status()
        t_in = t_in_resp.json()

        detok_resp = await root_client.post(
            "/detokenize",
            json={"model": model_id, "tokens": t_in["tokens"]},
        )
        detok_resp.raise_for_status()
        base_str: str = detok_resp.json()["prompt"]

        ch0 = row["model_output"]["choices"][0]
        parts = ch0["message"]["content"]
        reas = ""
        txt = ""
        if isinstance(parts, list):
            for x in parts:
                if isinstance(x, dict) and x.get("type") == "reasoning":
                    reas = str(x.get("reasoning") or "")
                elif isinstance(x, dict) and x.get("type") == "text":
                    txt = str(x.get("text") or "")
        elif isinstance(parts, str):
            txt = parts

        usage_old = row["model_output"].get("usage") or {}
        old_in = int(usage_old.get("input_tokens") or t_in["count"])
        old_out = int(usage_old.get("output_tokens") or 0)
        old_reas_tok = int(usage_old.get("reasoning_tokens") or 0)
        closed_think = bool(txt) or (0 < old_reas_tok < old_out)

        gen_prefix_str = reas + ("</think>" + txt if closed_think else "")
        full_prefix_str = base_str + gen_prefix_str
        t_full_resp = await root_client.post(
            "/tokenize",
            json={
                "model": model_id,
                "prompt": full_prefix_str,
                "add_special_tokens": False,
            },
        )
        t_full_resp.raise_for_status()
        prefix_ids: list[int] = t_full_resp.json()["tokens"]
        recorded_tot = int(usage_old.get("total_tokens") or (old_in + old_out))
        max_bpe_drift = max(32, int(0.002 * max(1, old_out)))
        if (
            prefix_ids[: len(t_in["tokens"])] != t_in["tokens"]
            or abs(len(prefix_ids) - recorded_tot) > max_bpe_drift
        ):
            raise RuntimeError(
                f"Prefix token mismatch on index={row.get('index')}: "
                f"prompt_match={prefix_ids[: len(t_in['tokens'])] == t_in['tokens']}, "
                f"reconstructed={len(prefix_ids)} vs recorded={recorded_tot} (max_drift={max_bpe_drift})"
            )

        rem_budget = MAX_MODEL_LEN - len(prefix_ids)
        if rem_budget <= 16:
            raise RuntimeError(
                f"Insufficient remaining 128K window ({rem_budget} tokens) on index={row.get('index')}"
            )

        comp_resp = await v1_client.post(
            "/completions",
            json={
                "model": model_id,
                "prompt": prefix_ids,
                "temperature": 1.0,
                "top_p": 0.95,
                "top_k": 20,
                "min_p": 0.0,
                "presence_penalty": 0.0,
                "repetition_penalty": 1.0,
                "max_tokens": rem_budget,
            },
        )
        comp_resp.raise_for_status()
        comp_data = comp_resp.json()
        dt = time.time() - t0

        c_ch = comp_data["choices"][0]
        cont_text: str = c_ch.get("text") or ""
        raw_finish = str(c_ch.get("finish_reason") or "stop")
        new_stop_reason = "max_tokens" if raw_finish == "length" else raw_finish
        cont_toks = int((comp_data.get("usage") or {}).get("completion_tokens") or 0)

        combined_gen = gen_prefix_str + cont_text
        if "</think>" in combined_gen:
            new_reas, new_txt = combined_gen.split("</think>", 1)
            # Estimate new reasoning tokens cleanly via /tokenize on new_reas (clamped to total output tokens)
            raw_t_reas = int(
                (
                    await root_client.post(
                        "/tokenize",
                        json={
                            "model": model_id,
                            "prompt": new_reas,
                            "add_special_tokens": False,
                        },
                    )
                ).json()["count"]
            )
            t_reas = min(old_out + cont_toks, raw_t_reas)
        else:
            new_reas = combined_gen
            new_txt = ""
            t_reas = old_out + cont_toks

        new_out_toks = old_out + cont_toks
        new_row = copy.deepcopy(row)
        new_content_blocks = [
            {
                "internal": None,
                "type": "reasoning",
                "reasoning": new_reas,
                "signature": None,
                "redacted": False,
                "reasoning_tokens": t_reas,
            },
            {
                "internal": None,
                "type": "text",
                "text": new_txt,
                "refusal": None,
            },
        ]
        new_row["model_output"]["choices"][0]["stop_reason"] = new_stop_reason
        new_row["model_output"]["choices"][0]["message"]["content"] = new_content_blocks
        if (
            new_row.get("messages")
            and new_row["messages"][-1].get("role") == "assistant"
        ):
            new_row["messages"][-1]["content"] = copy.deepcopy(new_content_blocks)
        new_row["model_output"]["usage"]["output_tokens"] = new_out_toks
        new_row["model_output"]["usage"]["total_tokens"] = old_in + new_out_toks
        new_row["model_output"]["usage"]["reasoning_tokens"] = t_reas

        audit_item = {
            "index": row.get("index"),
            "method": "exact_token_prefix_continuation",
            "old_output_tokens": old_out,
            "added_continuation_tokens": cont_toks,
            "final_output_tokens": new_out_toks,
            "new_stop_reason": new_stop_reason,
            "has_final_answer_text": bool(new_txt.strip()),
            "elapsed_s": round(dt, 2),
        }
        print(
            f"  [continued] idx={row.get('index')} +{cont_toks} tok -> total_out={new_out_toks} "
            f"stop={new_stop_reason} has_text={bool(new_txt.strip())} ({dt:.1f}s)",
            flush=True,
        )
        return new_row, audit_item


async def prepare_stage_predictions(
    src_stage: Path,
    dst_stage: Path,
    valid_prefixes: tuple[str, ...],
    expected_total: int,
    is_multimodal: bool,
    base_url: str,
    model_id: str,
    batch_size: int,
) -> dict[str, Any]:
    """Validate source rows, continue text truncations via exact prefix, or drop multimodal truncations."""
    pred_root = src_stage / "predictions"
    if not pred_root.exists():
        raise FileNotFoundError(f"Missing predictions dir: {pred_root}")

    matched_files = [
        p
        for p in sorted(pred_root.rglob("*.jsonl"))
        if p.name.startswith(valid_prefixes)
    ]
    if not matched_files:
        raise FileNotFoundError(
            f"Zero JSONL files matched {valid_prefixes} in {pred_root}"
        )

    root_http_url = base_url.rstrip("/")
    root_http_url = root_http_url.removesuffix("/v1")

    kept_total = 0
    trunc_records: list[dict[str, Any]] = []
    seen_global_keys: set[str] = set()

    async with (
        httpx.AsyncClient(base_url=root_http_url, timeout=7200.0) as root_client,
        httpx.AsyncClient(base_url=base_url.rstrip("/"), timeout=7200.0) as v1_client,
    ):
        sem = asyncio.Semaphore(batch_size)
        for p in matched_files:
            rel = p.relative_to(src_stage)
            dst_p = dst_stage / rel
            dst_p.parent.mkdir(parents=True, exist_ok=True)

            kept_rows: list[tuple[int, str]] = []
            to_continue: list[tuple[int, dict[str, Any]]] = []

            for line_no, raw in enumerate(p.read_text(encoding="utf-8").split("\n"), 1):
                if not raw.strip():
                    continue
                row = json.loads(raw)
                idx = row.get("index")
                g_key = f"{p.name}::{idx}"
                if g_key in seen_global_keys:
                    raise ValueError(f"Duplicate index `{g_key}` in {p}")
                seen_global_keys.add(g_key)

                sr = extract_stop_reason(row)
                usage = (row.get("model_output") or {}).get("usage") or {}
                if sr in ("stop", "tool_calls"):
                    kept_rows.append((line_no, raw))
                    kept_total += 1
                elif sr in ("max_tokens", "length"):
                    if is_multimodal:
                        trunc_records.append(
                            {
                                "file": p.name,
                                "index": idx,
                                "method": "multimodal_selective_resample",
                                "old_stop_reason": sr,
                                "old_output_tokens": usage.get("output_tokens"),
                            }
                        )
                    else:
                        to_continue.append((line_no, row))
                else:
                    raise RuntimeError(
                        f"Unexpected/error stop_reason `{sr}` in {p.name} index={idx}"
                    )

            if to_continue:
                tasks = [
                    continue_text_row_exact_prefix(
                        root_client, v1_client, sem, model_id, r_obj
                    )
                    for _, r_obj in to_continue
                ]
                cont_results = await asyncio.gather(*tasks)
                for (line_no, _), (upd_row, aud) in zip(
                    to_continue, cont_results, strict=True
                ):
                    aud["file"] = p.name
                    trunc_records.append(aud)
                    kept_rows.append((line_no, json.dumps(upd_row, ensure_ascii=False)))

            kept_rows.sort(key=lambda x: x[0])
            dst_p.write_text(
                ("\n".join(line for _, line in kept_rows) + "\n") if kept_rows else "",
                encoding="utf-8",
            )

    if len(seen_global_keys) != expected_total:
        raise RuntimeError(
            f"Expected {expected_total} unique items in {src_stage.name}, found {len(seen_global_keys)}"
        )

    return {
        "source_total": len(seen_global_keys),
        "kept_nontruncated": kept_total,
        "num_truncated_handled": len(trunc_records),
        "continuation_mode": (
            "multimodal_selective_resample"
            if is_multimodal
            else "exact_token_prefix_continuation"
        ),
        "truncated_items": trunc_records,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src-tag", type=str, default="intel_lossless")
    parser.add_argument("--dst-tag", type=str, default="intel_lossless_128k")
    parser.add_argument("--base-url", type=str, default="http://172.28.0.1:6004/v1")
    parser.add_argument("--root-dir", type=Path, required=True)
    parser.add_argument(
        "--expected-model",
        type=str,
        default="Qwen3.8-Flash-Next-W4A16-AutoRound",
    )
    args = parser.parse_args()

    src_root = args.root_dir / "passes_fullset" / args.src_tag
    dst_root = args.root_dir / "passes_fullset" / args.dst_tag
    src_med = args.root_dir / "passes" / args.src_tag
    dst_med = args.root_dir / "passes" / args.dst_tag
    if dst_root.exists() or dst_med.exists():
        raise FileExistsError(
            f"Destination `{dst_root}` or `{dst_med}` already exists; refusing to overwrite."
        )
    dst_root.mkdir(parents=True, exist_ok=False)
    dst_med.mkdir(parents=True, exist_ok=False)

    client = httpx.Client(base_url=args.base_url.rstrip("/"), timeout=30.0)
    model_id = client.get("/models").json()["data"][0]["id"]
    if args.expected_model and model_id != args.expected_model:
        raise RuntimeError(
            f"Served model mismatch! Expected `{args.expected_model}`, got `{model_id}`"
        )
    print(
        f"Starting Exact-Prefix Continuation & Full-128K Top-Up `{args.src_tag}` -> `{args.dst_tag}` "
        f"(verified model={model_id})",
        flush=True,
    )

    t_all = time.time()
    m_start = fetch_vllm_metrics(args.base_url)
    stage_records: list[dict[str, Any]] = []

    clean_sampling = {
        k: v
        for k, v in OFFICIAL_THINKING_SAMPLING.items()
        if k not in ("max_tokens", "max_completion_tokens")
    }

    for spec in STAGE_SPECS:
        src_stage = src_root / spec["subdir"]
        dst_stage = dst_root / spec["subdir"]

        # Preserve original full-pass telemetry and EvalScope snapshot provenance (P0-1 / P1-1)
        orig_diff = src_stage / "telemetry_fine_diff.json"
        dst_stage.mkdir(parents=True, exist_ok=True)
        if orig_diff.is_file():
            shutil.copy2(orig_diff, dst_stage / "telemetry_original_full.json")
        if (src_stage / "configs").is_dir():
            shutil.copytree(
                src_stage / "configs", dst_stage / "configs", dirs_exist_ok=True
            )

        snap0 = dst_stage / "telemetry_topup_t0.json"
        snap1 = dst_stage / "telemetry_topup_t1.json"
        delta_diff_out = dst_stage / "telemetry_topup_delta.json"
        remote_g001_snapshot(snap0)
        t0 = time.time()
        m_before = fetch_vllm_metrics(args.base_url)

        audit = asyncio.run(
            prepare_stage_predictions(
                src_stage=src_stage,
                dst_stage=dst_stage,
                valid_prefixes=spec["valid_prefixes"],
                expected_total=spec["expected_total"],
                is_multimodal=spec["is_multimodal"],
                base_url=args.base_url,
                model_id=model_id,
                batch_size=spec["batch_size"],
            )
        )
        n_trunc = audit["num_truncated_handled"]
        print(
            f"[{spec['group']}] kept={audit['kept_nontruncated']}/{audit['source_total']}, "
            f"handled={n_trunc} ({audit['continuation_mode']})",
            flush=True,
        )

        if n_trunc == 0:
            for sub in ("reviews", "reports"):
                if (src_stage / sub).exists():
                    shutil.copytree(
                        src_stage / sub, dst_stage / sub, dirs_exist_ok=True
                    )
            if orig_diff.is_file():
                shutil.copy2(orig_diff, dst_stage / "telemetry_fine_diff.json")
            stage_records.append(
                {
                    "group": spec["group"],
                    "audit": audit,
                    "skipped_zero_truncations": True,
                }
            )
            continue

        # Run EvalScope to generate any missing multimodal items & re-score all N predictions!
        cfg = TaskConfig(
            model=model_id,
            api_url=args.base_url,
            api_key="EMPTY",
            eval_type=EvalType.OPENAI_API,
            datasets=spec["datasets"],
            dataset_args=spec["dataset_args"],
            generation_config={
                **clean_sampling,
                "reasoning_effort": "xhigh",
                "extra_body": {
                    "min_p": 0.0,
                    "chat_template_kwargs": {
                        "enable_thinking": True,
                        "reasoning_effort": "xhigh",
                    },
                },
                "batch_size": spec["batch_size"],
                "timeout": 7200,
            },
            eval_batch_size=spec["batch_size"],
            limit=None,
            use_cache=str(dst_stage),
            rerun_review=True,
            seed=42,
            work_dir=str(dst_stage),
            no_timestamp=True,
        )
        run_task(task_cfg=cfg)
        dt = time.time() - t0
        m_after = fetch_vllm_metrics(args.base_url)
        remote_g001_snapshot(snap1)
        fine_delta = local_diff_snapshots(snap0, snap1, delta_diff_out)
        spec_delta = diff_spec_metrics(m_before, m_after)

        # Post-run completeness assertion (P0-3 / P1-2)
        final_count = 0
        still_trunc = 0
        for p in sorted((dst_stage / "predictions").rglob("*.jsonl")):
            if not p.name.startswith(spec["valid_prefixes"]):
                continue
            for line in p.read_text(encoding="utf-8").split("\n"):
                if not line.strip():
                    continue
                r_fin = json.loads(line)
                final_count += 1
                if extract_stop_reason(r_fin) in ("max_tokens", "length"):
                    still_trunc += 1
        if final_count != spec["expected_total"]:
            raise RuntimeError(
                f"Post-topup row count mismatch in {spec['group']}: {final_count} != {spec['expected_total']}"
            )

        rec = {
            "group": spec["group"],
            "batch_size": spec["batch_size"],
            "elapsed_s": round(dt, 2),
            "post_topup_total_rows": final_count,
            "post_topup_remaining_128k_truncations": still_trunc,
            "audit": audit,
            "vllm_metrics_delta": spec_delta,
            "topup_delta_telemetry": fine_delta,
        }
        stage_records.append(rec)
        print(
            f"=== TOPUP FINISHED {spec['group']} ({n_trunc} items, remaining_128k_trunc={still_trunc}) in {dt:.1f}s ===",
            flush=True,
        )

    # Copy verified zero-truncation medium/BFCL/KLD files to passes/<dst_tag>
    for zero_trunc_sub in (
        "es_aime_medium",
        "es_bfcl_medium",
        "es_bfcl_xhigh",
        "es_gpqa_lcb_medium",
        "es_if_medium",
        "logprobs_top15.jsonl.gz",
        "logprobs_top15.jsonl.summary.json",
    ):
        s_p = src_med / zero_trunc_sub
        d_p = dst_med / zero_trunc_sub
        if s_p.is_dir():
            for p_chk in s_p.glob("predictions/**/*.jsonl"):
                for raw in p_chk.read_text(encoding="utf-8").split("\n"):
                    if raw.strip() and extract_stop_reason(json.loads(raw)) in (
                        "max_tokens",
                        "length",
                    ):
                        raise RuntimeError(
                            f"Found unexpected truncation in medium/BFCL dir {p_chk}"
                        )
            shutil.copytree(s_p, d_p, dirs_exist_ok=True)
        elif s_p.is_file():
            shutil.copy2(s_p, d_p)

    # Re-evaluate 4-clip video smoke test without the old 4,096-token cap (P1-1 fix!)
    vid_manifest_path = args.root_dir / "data" / "frozen_videos" / "video_manifest.json"
    if vid_manifest_path.is_file():
        t_v0 = time.time()
        vid_res = run_video_probe(
            args.base_url,
            json.loads(vid_manifest_path.read_text(encoding="utf-8")),
            dst_med / "video_temporal_xhigh.jsonl",
        )
        stage_records.append(
            {
                "group": "video_mp4_xhigh_full_window",
                "elapsed_s": round(time.time() - t_v0, 2),
                "video_summary": vid_res,
            }
        )

    # Exact prefix continuation for LongBench-v2 (2 truncated items out of 30)
    if (src_med / "es_longbench_v2_xhigh").exists():
        lb_src = src_med / "es_longbench_v2_xhigh"
        lb_dst = dst_med / "es_longbench_v2_xhigh"
        lb_audit = asyncio.run(
            prepare_stage_predictions(
                src_stage=lb_src,
                dst_stage=lb_dst,
                valid_prefixes=("longbench_v2_",),
                expected_total=30,
                is_multimodal=False,
                base_url=args.base_url,
                model_id=model_id,
                batch_size=1,
            )
        )
        lb_cfg = TaskConfig(
            model=model_id,
            api_url=args.base_url,
            api_key="EMPTY",
            eval_type=EvalType.OPENAI_API,
            datasets=["longbench_v2"],
            dataset_args={"longbench_v2": {"subset_list": ["short"]}},
            generation_config={
                **clean_sampling,
                "reasoning_effort": "xhigh",
                "extra_body": {
                    "min_p": 0.0,
                    "chat_template_kwargs": {
                        "enable_thinking": True,
                        "reasoning_effort": "xhigh",
                    },
                },
                "batch_size": 1,
                "timeout": 7200,
            },
            eval_batch_size=1,
            limit=30,
            use_cache=str(lb_dst),
            rerun_review=True,
            seed=42,
            work_dir=str(lb_dst),
            no_timestamp=True,
        )
        run_task(task_cfg=lb_cfg)
        stage_records.append({"group": "longctx_longbench_v2_xhigh", "audit": lb_audit})

    # RULER 32K-112K: run all 36 items fresh under full 128K window (takes ~6-7 min, eliminates P0-2/P2-1 selective-restart asymmetry!)
    if (src_med / "ruler_36_xhigh.jsonl").exists():
        t_r0 = time.time()
        asyncio.run(
            eval_dataset(
                args.root_dir / "data" / "frozen_ruler_36.jsonl",
                dst_med / "ruler_36_xhigh.jsonl",
                args.base_url,
                "xhigh",
                concurrency=1,
                seed_nontruncated_from=None,
            )
        )
        stage_records.append(
            {
                "group": "ruler_36_xhigh_fresh_full_128k",
                "continuation_mode": "fresh_full_128k_all_36",
                "elapsed_s": round(time.time() - t_r0, 2),
            }
        )

    total_dt = time.time() - t_all
    manifest = {
        "src_tag": args.src_tag,
        "dst_tag": args.dst_tag,
        "model_id": model_id,
        "total_elapsed_s": round(total_dt, 2),
        "overall_vllm_metrics_delta": diff_spec_metrics(
            m_start, fetch_vllm_metrics(args.base_url)
        ),
        "stages": stage_records,
    }
    (dst_root / "topup_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"ALL CONTINUATION & FULL-128K TOP-UPS COMPLETE FOR `{args.dst_tag}` IN {total_dt / 60.0:.2f} MIN!",
        flush=True,
    )


if __name__ == "__main__":
    main()
