#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Unified runtime benchmark (dynamic batch-size MTP schedule & NVMe PLE disk_offload)
and two-stage PLE quantization evaluator (`80K` 191,902-token logprobs + 306 paired
generative items + 16-episode multimodal/tool gate) on stock `vLLM v0.35.0`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx

BENCH_PROMPTS_16: list[str] = [
    "Derive the closed-form recurrence of a gated delta rule linear attention layer and compare its state update rank against Mamba-2 selective state spaces.",
    "Design a lock-free ring buffer in C++20 with acquire-release memory ordering for single-producer single-consumer telemetry events, proving absence of torn reads.",
    "Explain why Benjamini-Hochberg controls expected false discovery rate under positive regression dependency and construct a 4-hypothesis counterexample under negative correlation.",
    "Write a self-contained Python algorithm computing exact two-sided McNemar binomial p-values and Agresti-Min 95% confidence intervals for paired binary classifications.",
    "Analyze the thermodynamic efficiency limits of a regenerative Brayton cycle with intercooling and derive the optimal intermediate pressure ratio.",
    "Prove that Cholesky inverse-Hessian error compensation in post-training quantization minimizes layerwise quadratic output reconstruction error sequential column by column.",
    "Compare unified virtual addressing pinned-memory PCIe Gen4 lookups against Linux io_uring preadv direct NVMe reads for 320-byte embedding rows at batch sizes 1 through 16.",
    "Derive the mixed linear model Henderson equations incorporating an additive genomic relationship matrix and explain how proximal contamination biases locus effect estimates.",
    "Implement a deterministic Hopcroft-Karp maximum bipartite matching solver in Python and prove its O(E * sqrt(V)) worst-case time complexity.",
    "Explain how speculative decoding rejection sampling preserves the exact target model token distribution even when the draft head uses 4-bit quantized routed experts.",
    "Analyze how 32-bit Intel RAPL energy counters wrap around on dual-socket Xeon servers and derive an unwrapping condition at 1 Hz sampling.",
    "Derive the asymptotic variance of the Kaplan-Meier survival estimator via Greenwood's formula and explain log-minus-log confidence interval transformation.",
    "Write a SQL query using recursive common table expressions to detect cycles and compute longest ancestral paths in a directed acyclic pedigree graph.",
    "Compare IEEE-754 float8_e4m3fn and block-scaled E2M1 NVFP4 quantization signal-to-noise ratios on zero-mean Gaussian weights with heavy-tailed channel outliers.",
    "Prove the Eckart-Young-Mirsky theorem for Frobenius norm low-rank matrix approximation using the singular value decomposition.",
    "Design an HTTP/2 server-sent events parser handling multi-byte UTF-8 boundaries, escaped JSON tool-call fragments, and graceful upstream socket timeouts.",
]

SHORT_BATCH_PROMPTS_20: list[str] = [
    f"Task #{idx + 1}: List exactly five distinct prime numbers greater than {40 + idx * 10}, format them as a JSON array under key `primes`, and append one sentence verifying their sum."
    for idx in range(20)
]


def summarize_stream_timings(
    records: list[dict[str, Any]], wall_s: float
) -> dict[str, Any]:
    """Aggregate per-request SSE streaming records into throughput and median TTFT/TPOT."""
    if wall_s <= 0.0:
        raise ValueError(f"wall_s must be positive, got {wall_s}")
    if not records:
        raise ValueError("records must not be empty")

    total_comp = sum(int(r["comp_tokens"]) for r in records)
    ttfts_ms = [
        float(r["ttft_s"]) * 1000.0 for r in records if r.get("ttft_s") is not None
    ]
    tpots_ms = [
        float(r["tpot_s"]) * 1000.0 for r in records if r.get("tpot_s") is not None
    ]
    per_stream_tps = [
        float(r["comp_tokens"]) / max(float(r["elapsed_s"]), 1e-6) for r in records
    ]
    return {
        "num_requests": len(records),
        "wall_s": round(wall_s, 3),
        "total_comp_tokens": total_comp,
        "aggregate_gen_tok_per_s": round(total_comp / wall_s, 2),
        "mean_per_stream_tok_per_s": round(statistics.mean(per_stream_tps), 2),
        "median_ttft_ms": round(statistics.median(ttfts_ms), 2) if ttfts_ms else None,
        "median_tpot_ms": round(statistics.median(tpots_ms), 2) if tpots_ms else None,
    }


async def _stream_one_chat(
    client: httpx.AsyncClient,
    model_id: str,
    prompt: str,
    max_tokens: int,
    effort: str,
    sem: asyncio.Semaphore,
) -> dict[str, Any]:
    from run_tier2_pass import OFFICIAL_THINKING_SAMPLING

    payload = {
        "model": model_id,
        "messages": [{"role": "user", "content": prompt}],
        **OFFICIAL_THINKING_SAMPLING,
        "max_tokens": max_tokens,
        "reasoning_effort": effort,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {
            "enable_thinking": True,
            "reasoning_effort": effort,
        },
    }
    async with sem:
        t0 = time.perf_counter()
        t_first: float | None = None
        t_last: float | None = None
        chunk_events = 0
        comp_tokens = 0
        async with client.stream("POST", "/chat/completions", json=payload) as resp:
            resp.raise_for_status()
            async for raw_line in resp.aiter_lines():
                line = raw_line.strip()
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if not data_str or data_str == "[DONE]":
                    continue
                obj = json.loads(data_str)
                now = time.perf_counter()
                choices = obj.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    if (
                        delta.get("content")
                        or delta.get("reasoning_content")
                        or delta.get("reasoning")
                    ):
                        if t_first is None:
                            t_first = now
                        t_last = now
                        chunk_events += 1
                usage = obj.get("usage")
                if isinstance(usage, dict) and usage.get("completion_tokens"):
                    comp_tokens = int(usage["completion_tokens"])
        elapsed = time.perf_counter() - t0
        if comp_tokens <= 0:
            comp_tokens = chunk_events
        ttft_s = (t_first - t0) if t_first is not None else None
        tpot_s = (
            ((t_last - t_first) / (comp_tokens - 1))
            if (t_first is not None and t_last is not None and comp_tokens > 1)
            else None
        )
        return {
            "comp_tokens": comp_tokens,
            "chunk_events": chunk_events,
            "elapsed_s": elapsed,
            "ttft_s": ttft_s,
            "tpot_s": tpot_s,
        }


async def _run_concurrency_cell(
    base_url: str,
    model_id: str,
    prompts: list[str],
    concurrency: int,
    max_tokens: int,
    effort: str,
) -> tuple[list[dict[str, Any]], float]:
    sem = asyncio.Semaphore(concurrency)
    limits = httpx.Limits(
        max_connections=max(32, concurrency * 2),
        max_keepalive_connections=max(32, concurrency * 2),
    )
    async with httpx.AsyncClient(
        base_url=base_url.rstrip("/"), timeout=1200.0, limits=limits
    ) as client:
        t0 = time.perf_counter()
        tasks = [
            _stream_one_chat(client, model_id, p, max_tokens, effort, sem)
            for p in prompts
        ]
        records = await asyncio.gather(*tasks)
        wall_s = time.perf_counter() - t0
    return list(records), wall_s


def _take_local_snapshot(telemetry_script: Path | None, out_path: Path) -> None:
    if telemetry_script is None or not telemetry_script.is_file():
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [sys.executable, str(telemetry_script), "snapshot", "--out", str(out_path)],
        check=False,
        timeout=30.0,
    )


def _diff_local_snapshots(
    telemetry_script: Path | None, s0_path: Path, s1_path: Path, out_path: Path
) -> dict[str, Any]:
    if not (s0_path.is_file() and s1_path.is_file()):
        return {}
    if telemetry_script is not None and telemetry_script.is_file():
        subprocess.run(
            [
                sys.executable,
                str(telemetry_script),
                "diff",
                "--s0",
                str(s0_path),
                "--s1",
                str(s1_path),
                "--out",
                str(out_path),
            ],
            check=False,
            timeout=30.0,
        )
        if out_path.is_file():
            return json.loads(out_path.read_text(encoding="utf-8"))
    from run_fullset_delta import local_diff_snapshots

    return local_diff_snapshots(s0_path, s1_path, out_path)


def run_concurrency_benchmark(
    *,
    base_url: str,
    expected_model: str,
    concurrencies: list[int],
    max_tokens: int,
    effort: str,
    include_short_batch: bool,
    telemetry_script: Path | None,
    out_json: Path,
) -> dict[str, Any]:
    from run_tier2_pass import diff_spec_metrics, fetch_vllm_metrics

    sync_client = httpx.Client(base_url=base_url.rstrip("/"), timeout=60.0)
    models = sync_client.get("/models").json()["data"]
    model_id = models[0]["id"]
    if expected_model and model_id != expected_model:
        raise RuntimeError(
            f"Primary served model mismatch: expected {expected_model!r}, got {model_id!r}"
        )

    # Warmup request so JIT and CUDA graphs do not contaminate timed cells
    sync_client.post(
        "/chat/completions",
        json={
            "model": model_id,
            "messages": [{"role": "user", "content": "Reply with OK."}],
            "temperature": 0.0,
            "max_tokens": 16,
            "chat_template_kwargs": {"enable_thinking": False},
        },
    ).raise_for_status()

    work_dir = out_json.parent
    work_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "model_id": model_id,
        "base_url": base_url,
        "fixed_generation": {},
        "short_prompt_batch_20": {},
    }

    for c in concurrencies:
        prompts = [BENCH_PROMPTS_16[i % len(BENCH_PROMPTS_16)] for i in range(c)]
        s0 = work_dir / f"_snap_fixed_c{c}_t0.json"
        s1 = work_dir / f"_snap_fixed_c{c}_t1.json"
        sd = work_dir / f"_snap_fixed_c{c}_diff.json"
        _take_local_snapshot(telemetry_script, s0)
        m0 = fetch_vllm_metrics(base_url)
        records, wall_s = asyncio.run(
            _run_concurrency_cell(base_url, model_id, prompts, c, max_tokens, effort)
        )
        m1 = fetch_vllm_metrics(base_url)
        _take_local_snapshot(telemetry_script, s1)
        hw = _diff_local_snapshots(telemetry_script, s0, s1, sd)
        spec_d = diff_spec_metrics(m0, m1)
        cell = summarize_stream_timings(records, wall_s)
        cell["concurrency"] = c
        cell["effort"] = effort
        cell["max_tokens"] = max_tokens
        cell["mtp_metrics"] = spec_d
        cell["hardware_telemetry"] = hw
        report["fixed_generation"][f"c={c}"] = cell
        print(
            f"[fixed_{effort}] c={c}: {cell['aggregate_gen_tok_per_s']} tok/s "
            f"(TPOT={cell['median_tpot_ms']} ms, draft_tok={spec_d['draft_tokens']}, "
            f"acc={spec_d['mtp_acceptance_pct']}%)",
            flush=True,
        )

    if include_short_batch:
        for c in concurrencies:
            if c < 4:
                continue
            s0 = work_dir / f"_snap_short20_c{c}_t0.json"
            s1 = work_dir / f"_snap_short20_c{c}_t1.json"
            sd = work_dir / f"_snap_short20_c{c}_diff.json"
            _take_local_snapshot(telemetry_script, s0)
            m0 = fetch_vllm_metrics(base_url)
            records, wall_s = asyncio.run(
                _run_concurrency_cell(
                    base_url, model_id, SHORT_BATCH_PROMPTS_20, c, 384, "medium"
                )
            )
            m1 = fetch_vllm_metrics(base_url)
            _take_local_snapshot(telemetry_script, s1)
            hw = _diff_local_snapshots(telemetry_script, s0, s1, sd)
            spec_d = diff_spec_metrics(m0, m1)
            cell = summarize_stream_timings(records, wall_s)
            cell["concurrency"] = c
            cell["effort"] = "medium"
            cell["max_tokens"] = 384
            cell["mtp_metrics"] = spec_d
            cell["hardware_telemetry"] = hw
            report["short_prompt_batch_20"][f"c={c}"] = cell
            print(
                f"[short20_medium] c={c}: {cell['aggregate_gen_tok_per_s']} tok/s "
                f"(TPOT={cell['median_tpot_ms']} ms, draft_tok={spec_d['draft_tokens']}, "
                f"acc={spec_d['mtp_acceptance_pct']}%)",
                flush=True,
            )

    out_json.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return report


def compare_ple_pass_against_baseline(
    base_pass_dir: Path, cand_pass_dir: Path, out_json: Path
) -> dict[str, Any]:
    """Compare all 306 paired items (`236` medium + `30` LongBench-v2 + `36` RULER + `4` Video) against baseline."""
    from compare_tier2_passes import (
        compare_item_maps,
        exact_mcnemar_p,
        load_evalscope_subdir,
        paired_diff_95ci,
    )

    suites_cfg = [
        ("es_bfcl_medium", "medium", "bfcl_v4_live_medium"),
        ("es_aime_medium", "medium", "aime26_medium"),
        ("es_gpqa_lcb_medium", "medium", "gpqa_lcb_medium"),
        ("es_if_medium", "medium", "ifbench_medium"),
        ("es_longbench_v2_xhigh", "xhigh", "longbench_v2_short_xhigh"),
    ]
    suite_summaries: list[dict[str, Any]] = []
    all_discordant: list[dict[str, Any]] = []

    tot_n = 0
    tot_base = 0
    tot_cand = 0
    tot_b = 0
    tot_c = 0

    med_n = 0
    med_base = 0
    med_cand = 0
    med_b = 0
    med_c = 0

    for sub_name, effort, group_label in suites_cfg:
        b_map_all = load_evalscope_subdir(base_pass_dir / sub_name)
        if (
            sub_name == "es_gpqa_lcb_medium"
            and (base_pass_dir / "es_lcb_v6_2025_40_medium").is_dir()
        ):
            b_map_all.update(
                load_evalscope_subdir(base_pass_dir / "es_lcb_v6_2025_40_medium")
            )
        c_map_all = load_evalscope_subdir(cand_pass_dir / sub_name)
        if sub_name == "es_bfcl_medium":
            # Pool the 4 BFCL v4 live subsets (76 items total)
            pooled_b: dict[str, dict[str, Any]] = {}
            pooled_c: dict[str, dict[str, Any]] = {}
            for stem in sorted(b_map_all):
                for k, v in b_map_all[stem].items():
                    pooled_b[f"{stem}:{k}"] = v
                for k, v in c_map_all[stem].items():
                    pooled_c[f"{stem}:{k}"] = v
            s_sum, disc = compare_item_maps(group_label, effort, pooled_b, pooled_c)
            suite_summaries.append(s_sum)
            all_discordant.extend(disc)
            pairs_list = [s_sum]
        else:
            pairs_list = []
            for stem in sorted(b_map_all):
                s_sum, disc = compare_item_maps(
                    stem, effort, b_map_all[stem], c_map_all[stem]
                )
                suite_summaries.append(s_sum)
                all_discordant.extend(disc)
                pairs_list.append(s_sum)

        for s_sum in pairs_list:
            n_i = int(s_sum["n"])
            b_hits = round(s_sum["base_hits_or_sum"])
            c_hits = round(s_sum["cand_hits_or_sum"])
            b_only = int(s_sum["base_only_correct"])
            c_only = int(s_sum["cand_only_correct"])
            tot_n += n_i
            tot_base += b_hits
            tot_cand += c_hits
            tot_b += b_only
            tot_c += c_only
            if effort == "medium":
                med_n += n_i
                med_base += b_hits
                med_cand += c_hits
                med_b += b_only
                med_c += c_only

    # Add RULER 36 xhigh + Video 4 xhigh JSONL paired items
    for fname, id_field, hit_field, label in (
        ("ruler_36_xhigh.jsonl", "id", "strict_exact", "ruler_32k_64k_112k_strict"),
        ("video_temporal_xhigh.jsonl", "id", "correct", "video_mp4_temporal"),
    ):
        b_rows = {
            json.loads(line)[id_field]: json.loads(line)
            for line in (base_pass_dir / fname).read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        c_rows = {
            json.loads(line)[id_field]: json.loads(line)
            for line in (cand_pass_dir / fname).read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        b_items = {
            str(k): {
                "index": str(k),
                "score": 1.0 if bool(v[hit_field]) else 0.0,
                "output_tokens": int(
                    v.get("completion_tokens")
                    or (v.get("usage") or {}).get("completion_tokens")
                    or 0
                ),
                "reasoning_tokens": 0,
            }
            for k, v in b_rows.items()
        }
        c_items = {
            str(k): {
                "index": str(k),
                "score": 1.0 if bool(v[hit_field]) else 0.0,
                "output_tokens": int(
                    v.get("completion_tokens")
                    or (v.get("usage") or {}).get("completion_tokens")
                    or 0
                ),
                "reasoning_tokens": 0,
            }
            for k, v in c_rows.items()
        }
        s_sum, disc = compare_item_maps(label, "xhigh", b_items, c_items)
        suite_summaries.append(s_sum)
        all_discordant.extend(disc)
        tot_n += int(s_sum["n"])
        tot_base += round(s_sum["base_hits_or_sum"])
        tot_cand += round(s_sum["cand_hits_or_sum"])
        tot_b += int(s_sum["base_only_correct"])
        tot_c += int(s_sum["cand_only_correct"])

    med_ci = paired_diff_95ci(med_n, med_b, med_c)
    tot_ci = paired_diff_95ci(tot_n, tot_b, tot_c)
    result = {
        "base_pass_dir": str(base_pass_dir),
        "cand_pass_dir": str(cand_pass_dir),
        "pooled_medium_236": {
            "n": med_n,
            "base_hits": med_base,
            "cand_hits": med_cand,
            "base_pct": round(100.0 * med_base / max(1, med_n), 2),
            "cand_pct": round(100.0 * med_cand / max(1, med_n), 2),
            "delta_pp": round(100.0 * (med_cand - med_base) / max(1, med_n), 2),
            "base_only_correct": med_b,
            "cand_only_correct": med_c,
            "mcnemar_p": round(exact_mcnemar_p(med_b, med_c), 4),
            "wald_95ci_pp": [round(100.0 * med_ci[0], 2), round(100.0 * med_ci[1], 2)],
        },
        "pooled_all_paired_items": {
            "n": tot_n,
            "base_hits": tot_base,
            "cand_hits": tot_cand,
            "base_pct": round(100.0 * tot_base / max(1, tot_n), 2),
            "cand_pct": round(100.0 * tot_cand / max(1, tot_n), 2),
            "delta_pp": round(100.0 * (tot_cand - tot_base) / max(1, tot_n), 2),
            "base_only_correct": tot_b,
            "cand_only_correct": tot_c,
            "mcnemar_p": round(exact_mcnemar_p(tot_b, tot_c), 4),
            "wald_95ci_pp": [round(100.0 * tot_ci[0], 2), round(100.0 * tot_ci[1], 2)],
        },
        "suites": suite_summaries,
        "discordant_count": len(all_discordant),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return result


def run_ple_two_stage_pass(args: argparse.Namespace) -> None:
    from probe_kld_logprobs import collect_logprobs, compare_logprobs
    from probe_ruler_stateful import eval_dataset
    from run_tier2_pass import diff_spec_metrics, fetch_vllm_metrics, run_video_probe
    from run_v2_fresh_eval import (
        BFCL_DATASET_ARGS,
        install_offline_arrow_loader,
        run_evalscope_stage,
    )

    if args.offline_arrow_dir is not None:
        install_offline_arrow_loader(args.offline_arrow_dir)
    if args.telemetry_script is not None:
        os.environ["QWEN38_LOCAL_TELEMETRY_SCRIPT"] = str(args.telemetry_script)

    pass_dir = args.root_dir / "passes" / args.tag
    pass_dir.mkdir(parents=True, exist_ok=True)
    base_pass_dir = args.root_dir / "passes" / args.baseline_tag

    client = httpx.Client(base_url=args.base_url.rstrip("/"), timeout=30.0)
    model_id = client.get("/models").json()["data"][0]["id"]
    if args.expected_model and model_id != args.expected_model:
        raise RuntimeError(
            f"Primary served model mismatch: expected {args.expected_model!r}, got {model_id!r}"
        )

    t_all = time.time()
    m_start = fetch_vllm_metrics(args.base_url)
    stages: list[dict[str, Any]] = []

    # 0A. Multimodal + Tool-Call Serving Gate (16 episodes across medium & xhigh; matched vid_man[0] as in baseline)
    gate_out = pass_dir / "serving_and_agent_gate.json"
    gate_already_ok = False
    if gate_out.is_file():
        try:
            gate_already_ok = bool(
                json.loads(gate_out.read_text(encoding="utf-8")).get(
                    "overall_gate_passed"
                )
            )
        except ValueError:
            gate_already_ok = False
    if not gate_already_ok:
        vid_man = json.loads(
            (
                args.root_dir / "data" / "frozen_videos" / "video_manifest.json"
            ).read_text(encoding="utf-8")
        )
        t_g0 = time.time()
        subprocess.run(
            [
                sys.executable,
                str(
                    Path(__file__).resolve().parent / "verify_serving_and_agent_gate.py"
                ),
                "--base-url",
                args.base_url,
                "--expected-model",
                model_id,
                "--video-mp4",
                str(vid_man[0]["mp4_path"]),
                "--skip-eviction",
                "--out",
                str(gate_out),
            ],
            check=True,
        )
        stages.append(
            {
                "group": "serving_and_agent_gate_16ep",
                "elapsed_s": round(time.time() - t_g0, 2),
            }
        )

    # 0B. Concurrency, MTP & NUMA Host RAM Footprint Benchmark
    speed_out = pass_dir / "speed_and_mtp_benchmark.json"
    if not speed_out.is_file():
        concs = [int(x) for x in args.concurrencies.split(",") if x.strip()]
        run_concurrency_benchmark(
            base_url=args.base_url,
            expected_model=model_id,
            concurrencies=concs,
            max_tokens=768,
            effort="xhigh",
            include_short_batch=True,
            telemetry_script=args.telemetry_script,
            out_json=speed_out,
        )

    # Stage 1: 80K Teacher-Forced Logprob Evaluation (191,902 tokens)
    lp_gz = pass_dir / "logprobs_top15.jsonl.gz"
    kld_vs_bf16ple = pass_dir / f"kld_vs_{args.baseline_tag}.json"
    if not lp_gz.is_file():
        t_lp0 = time.time()
        collect_logprobs(
            args.root_dir / "data" / "frozen_logprob_corpus.jsonl",
            lp_gz,
            args.base_url,
            top_k=15,
        )
        stages.append(
            {
                "group": "logprobs_191902_tokens",
                "elapsed_s": round(time.time() - t_lp0, 2),
            }
        )
    if (base_pass_dir / "logprobs_top15.jsonl.gz").is_file():
        compare_logprobs(
            base_pass_dir / "logprobs_top15.jsonl.gz",
            lp_gz,
            kld_vs_bf16ple,
        )

    # Stage 2: 306 Paired Generative Evaluations (236 medium + 30 LongBench-v2 + 36 RULER + 4 Video)
    vid_manifest = json.loads(
        (args.root_dir / "data" / "frozen_videos" / "video_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    vid_out = pass_dir / "video_temporal_xhigh.jsonl"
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
            "med_bfcl76",
            "medium",
            args.base_url,
            model_id,
            pass_dir / "es_bfcl_medium",
            ["bfcl_v4"],
            BFCL_DATASET_ARGS,
            batch_size=8,
            max_tokens=None,
            limit=20,
            local_telemetry_script=args.telemetry_script,
        )
    )
    stages.append(
        run_evalscope_stage(
            "med_aime26_30",
            "medium",
            args.base_url,
            model_id,
            pass_dir / "es_aime_medium",
            ["aime26"],
            {},
            batch_size=6,
            max_tokens=None,
            limit=None,
            local_telemetry_script=args.telemetry_script,
        )
    )
    stages.append(
        run_evalscope_stage(
            "med_gpqa40_lcb40",
            "medium",
            args.base_url,
            model_id,
            pass_dir / "es_gpqa_lcb_medium",
            ["gpqa_diamond", "live_code_bench"],
            {"live_code_bench": {"subset_list": ["release_v6"]}},
            batch_size=8,
            max_tokens=None,
            limit=40,
            local_telemetry_script=args.telemetry_script,
        )
    )
    stages.append(
        run_evalscope_stage(
            "med_ifbench50",
            "medium",
            args.base_url,
            model_id,
            pass_dir / "es_if_medium",
            ["ifbench"],
            {},
            batch_size=8,
            max_tokens=None,
            limit=50,
            local_telemetry_script=args.telemetry_script,
        )
    )
    stages.append(
        run_evalscope_stage(
            "longctx_longbench_v2_xhigh",
            "xhigh",
            args.base_url,
            model_id,
            pass_dir / "es_longbench_v2_xhigh",
            ["longbench_v2"],
            {"longbench_v2": {"subset_list": ["short"]}},
            batch_size=2,
            max_tokens=None,
            limit=30,
            local_telemetry_script=args.telemetry_script,
        )
    )

    ruler_out = pass_dir / "ruler_36_xhigh.jsonl"
    if not ruler_out.is_file():
        t_r0 = time.time()
        asyncio.run(
            eval_dataset(
                args.root_dir / "data" / "frozen_ruler_36.jsonl",
                ruler_out,
                args.base_url,
                "xhigh",
                concurrency=1,
            )
        )
        stages.append(
            {"group": "ruler_36_xhigh", "elapsed_s": round(time.time() - t_r0, 2)}
        )

    paired_cmp = compare_ple_pass_against_baseline(
        base_pass_dir,
        pass_dir,
        pass_dir / f"paired_306_vs_{args.baseline_tag}.json",
    )

    manifest = {
        "tag": args.tag,
        "model_id": model_id,
        "total_elapsed_s": round(time.time() - t_all, 2),
        "overall_vllm_metrics_delta": diff_spec_metrics(
            m_start, fetch_vllm_metrics(args.base_url)
        ),
        "paired_306_summary": paired_cmp["pooled_all_paired_items"],
        "stages": stages,
    }
    (pass_dir / "ple_pass_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark dynamic MTP / disk_offload and run two-stage PLE quantization validation."
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_bench = sub.add_parser("bench-concurrency")
    p_bench.add_argument("--base-url", default="http://127.0.0.1:6004/v1")
    p_bench.add_argument("--expected-model", default="")
    p_bench.add_argument("--concurrencies", default="1,4,8,10")
    p_bench.add_argument("--max-tokens", type=int, default=768)
    p_bench.add_argument("--effort", default="xhigh")
    p_bench.add_argument("--include-short-batch", action="store_true")
    p_bench.add_argument("--telemetry-script", type=Path, default=None)
    p_bench.add_argument("--out", type=Path, required=True)

    p_eval = sub.add_parser("eval-ple-pass")
    p_eval.add_argument("--tag", required=True)
    p_eval.add_argument("--baseline-tag", default="v2_gdn8calib_fp32state")
    p_eval.add_argument("--base-url", default="http://127.0.0.1:6004/v1")
    p_eval.add_argument("--expected-model", required=True)
    p_eval.add_argument("--root-dir", type=Path, required=True)
    p_eval.add_argument("--offline-arrow-dir", type=Path, default=None)
    p_eval.add_argument("--telemetry-script", type=Path, default=None)
    p_eval.add_argument("--concurrencies", default="1,4,8,10")

    p_cmp = sub.add_parser("compare-ple-pass")
    p_cmp.add_argument("--base-dir", type=Path, required=True)
    p_cmp.add_argument("--cand-dir", type=Path, required=True)
    p_cmp.add_argument("--out", type=Path, required=True)

    args = parser.parse_args()
    if args.cmd == "bench-concurrency":
        concs = [int(x) for x in args.concurrencies.split(",") if x.strip()]
        run_concurrency_benchmark(
            base_url=args.base_url,
            expected_model=args.expected_model,
            concurrencies=concs,
            max_tokens=args.max_tokens,
            effort=args.effort,
            include_short_batch=args.include_short_batch,
            telemetry_script=args.telemetry_script,
            out_json=args.out,
        )
    elif args.cmd == "eval-ple-pass":
        run_ple_two_stage_pass(args)
    elif args.cmd == "compare-ple-pass":
        res = compare_ple_pass_against_baseline(args.base_dir, args.cand_dir, args.out)
        print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
