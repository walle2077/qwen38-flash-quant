#!/usr/bin/env python3
# Stages run strictly sequentially on one GPU so stage-level NVML/Prometheus deltas are unmixed.
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx

OFFICIAL_THINKING_SAMPLING: dict[str, Any] = {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "presence_penalty": 0.0,
    "repetition_penalty": 1.0,
}


def fetch_vllm_metrics(base_url: str) -> dict[str, float]:
    """Scrape vLLM Prometheus /metrics counters for speculative decoding & cache hits."""
    metrics_url = base_url.rstrip("/")
    metrics_url = metrics_url.removesuffix("/v1")
    metrics_url += "/metrics"
    out: dict[str, float] = {}
    try:
        r = httpx.get(metrics_url, timeout=15.0)
        if r.status_code != 200:
            return out
        for line in r.text.splitlines():
            if not line or line.startswith("#"):
                continue
            if any(
                k in line
                for k in (
                    "spec_decode",
                    "prefix_cache",
                    "kv_offload",
                    "generation_tokens_total",
                    "prompt_tokens_total",
                    "num_preemptions_total",
                )
            ):
                parts = line.rsplit(" ", 1)
                if len(parts) == 2:
                    try:
                        out[parts[0].strip()] = float(parts[1].strip())
                    except ValueError:
                        pass
    except (httpx.HTTPError, OSError, ValueError):
        return out
    return out


def diff_spec_metrics(
    m_before: dict[str, float], m_after: dict[str, float]
) -> dict[str, Any]:
    """Compute MTP speculative decoding acceptance delta between two Prometheus snapshots."""

    def sum_matching(d: dict[str, float], substr: str) -> float:
        return sum(v for k, v in d.items() if substr in k)

    draft_d = sum_matching(m_after, "spec_decode_num_draft_tokens") - sum_matching(
        m_before, "spec_decode_num_draft_tokens"
    )
    acc_d = sum_matching(
        m_after, "spec_decode_num_accepted_tokens_total"
    ) - sum_matching(m_before, "spec_decode_num_accepted_tokens_total")
    drafts_n = sum_matching(m_after, "spec_decode_num_drafts") - sum_matching(
        m_before, "spec_decode_num_drafts"
    )
    pos_acc: dict[str, float] = {}
    for pos in ("0", "1", "2"):
        k_pat = f'pos="{pos}"'
        v = sum(
            val
            for key, val in m_after.items()
            if "accepted_tokens_per_pos" in key and k_pat in key
        ) - sum(
            val
            for key, val in m_before.items()
            if "accepted_tokens_per_pos" in key and k_pat in key
        )
        if drafts_n > 0:
            pos_acc[f"p{pos}_pct"] = round(100.0 * v / drafts_n, 2)

    gen_tok = sum_matching(m_after, "generation_tokens_total") - sum_matching(
        m_before, "generation_tokens_total"
    )
    prompt_tok = sum_matching(m_after, "prompt_tokens_total") - sum_matching(
        m_before, "prompt_tokens_total"
    )
    preempt = sum_matching(m_after, "num_preemptions_total") - sum_matching(
        m_before, "num_preemptions_total"
    )
    acc_rate = round(100.0 * acc_d / draft_d, 2) if draft_d > 0 else None
    mean_tok_per_step = round(1.0 + (acc_d / drafts_n), 3) if drafts_n > 0 else None
    return {
        "prompt_tokens_delta": round(prompt_tok),
        "generation_tokens_delta": round(gen_tok),
        "num_preemptions_delta": round(preempt),
        "draft_steps": round(drafts_n),
        "draft_tokens": round(draft_d),
        "accepted_tokens": round(acc_d),
        "mtp_acceptance_pct": acc_rate,
        "mtp_tokens_per_step": mean_tok_per_step,
        "per_position": pos_acc,
    }


def ensure_frozen_videos(video_dir: Path) -> list[dict[str, Any]]:
    """Create 4 deterministic synthetic MP4 temporal-reasoning clips with ffmpeg if absent."""
    video_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = video_dir / "video_manifest.json"
    if manifest_path.exists():
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    from PIL import Image, ImageDraw

    specs = [
        {
            "id": "vid_color_seq_01",
            "colors": [
                ("RED", (220, 30, 30)),
                ("BLUE", (30, 80, 220)),
                ("GREEN", (30, 180, 60)),
            ],
            "question": (
                "Watch the video carefully from beginning to end. The full-screen solid color changes "
                "across three distinct phases (each displaying a color and a large center label). "
                "What is the exact sequence of the 3 colors in chronological order? "
                "Reply with `SEQUENCE: COLOR1 -> COLOR2 -> COLOR3`."
            ),
            "expected": "RED -> BLUE -> GREEN",
        },
        {
            "id": "vid_digit_seq_02",
            "colors": [
                ("4", (40, 40, 40)),
                ("9", (40, 40, 40)),
                ("2", (40, 40, 40)),
                ("7", (40, 40, 40)),
            ],
            "question": (
                "Watch the video from start to finish. Four single-digit numbers appear one after another "
                "in the center of the frame. What 4-digit code do they form in chronological order? "
                "Reply with `CODE: NNNN`."
            ),
            "expected": "4927",
        },
        {
            "id": "vid_color_seq_03",
            "colors": [
                ("YELLOW", (235, 200, 20)),
                ("PURPLE", (140, 40, 190)),
                ("WHITE", (240, 240, 240)),
            ],
            "question": (
                "Watch the video from start to finish. Three distinct background colors with center labels "
                "appear sequentially. What is the chronological order of the 3 colors? "
                "Reply with `SEQUENCE: COLOR1 -> COLOR2 -> COLOR3`."
            ),
            "expected": "YELLOW -> PURPLE -> WHITE",
        },
        {
            "id": "vid_digit_seq_04",
            "colors": [
                ("8", (25, 55, 95)),
                ("3", (25, 55, 95)),
                ("6", (25, 55, 95)),
                ("1", (25, 55, 95)),
            ],
            "question": (
                "Watch the video carefully. Four digits appear sequentially in the center of the screen. "
                "What is the exact 4-digit number formed in chronological order? Reply with `CODE: NNNN`."
            ),
            "expected": "8361",
        },
    ]

    manifest: list[dict[str, Any]] = []
    for sp in specs:
        mp4_path = video_dir / f"{sp['id']}.mp4"
        frames_dir = video_dir / f"_frames_{sp['id']}"
        frames_dir.mkdir(parents=True, exist_ok=True)
        f_idx = 0
        # 2 fps video, 4 frames (2 seconds) per phase -> 6 to 8 seconds total
        for label, rgb in sp["colors"]:
            fg = (20, 20, 20) if sum(rgb) > 500 else (245, 245, 245)
            for _ in range(4):
                img = Image.new("RGB", (480, 360), color=rgb)
                draw = ImageDraw.Draw(img)
                # Draw thick block letters / digits scaled cleanly
                small = Image.new("RGBA", (120, 60), (0, 0, 0, 0))
                sdraw = ImageDraw.Draw(small)
                sdraw.text((15, 20), label, fill=fg + (255,))
                big = small.resize((360, 180), resample=Image.Resampling.NEAREST)
                img.paste(big, (60, 90), big)
                draw.rectangle([(12, 12), (468, 348)], outline=fg, width=4)
                img.save(frames_dir / f"frame_{f_idx:03d}.png")
                f_idx += 1

        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-framerate",
                "2",
                "-i",
                str(frames_dir / "frame_%03d.png"),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                str(mp4_path),
            ],
            check=True,
        )
        h = hashlib.sha256(mp4_path.read_bytes()).hexdigest()
        manifest.append(
            {
                "id": sp["id"],
                "mp4_path": str(mp4_path),
                "sha256": h,
                "question": sp["question"],
                "expected": sp["expected"],
            }
        )

    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return manifest


def score_video_answer(expected: str, content: str) -> int:
    """Strictly grade the final SEQUENCE: or CODE: line while accepting Unicode arrows (`→`)."""
    if not content or not content.strip():
        return 0
    up = content.upper().replace("→", "->").replace("-->", "->").replace("=>", "->")
    if "->" in expected.upper():
        exp_tokens = [t.strip() for t in expected.upper().split("->") if t.strip()]
        matches = list(re.finditer(r"SEQUENCE[*`\s]*:[*`\s]*([^\n]+)", up))
        zone = matches[-1].group(1) if matches else up.strip().split("\n")[-1]
        got_tokens = re.findall(r"[A-Z]+", zone)
        return 1 if got_tokens == exp_tokens else 0
    exp_digits = "".join(re.findall(r"\d", expected))
    matches = list(re.finditer(r"CODE[*`\s]*:[*`\s]*([^\n]+)", up))
    zone = matches[-1].group(1) if matches else up.strip().split("\n")[-1]
    got_digits = "".join(re.findall(r"\d", zone))
    return 1 if got_digits == exp_digits else 0


def run_video_probe(
    base_url: str, video_manifest: list[dict[str, Any]], out_jsonl: Path
) -> dict[str, Any]:
    client = httpx.Client(
        base_url=base_url.rstrip("/"),
        timeout=1800.0,
        limits=httpx.Limits(max_keepalive_connections=0, max_connections=8),
    )
    model_id = client.get("/models").json()["data"][0]["id"]
    rows: list[dict[str, Any]] = []
    hits = 0
    for item in video_manifest:
        b64 = base64.b64encode(Path(item["mp4_path"]).read_bytes()).decode("ascii")
        t0 = time.time()
        resp: httpx.Response | None = None
        for attempt in range(3):
            try:
                resp = client.post(
                    "/chat/completions",
                    json={
                        "model": model_id,
                        "messages": [
                            {
                                "role": "user",
                                "content": [
                                    {
                                        "type": "video_url",
                                        "video_url": {
                                            "url": f"data:video/mp4;base64,{b64}"
                                        },
                                    },
                                    {"type": "text", "text": item["question"]},
                                ],
                            }
                        ],
                        **OFFICIAL_THINKING_SAMPLING,
                        "reasoning_effort": "xhigh",
                        "chat_template_kwargs": {
                            "enable_thinking": True,
                            "reasoning_effort": "xhigh",
                        },
                    },
                )
                resp.raise_for_status()
                break
            except httpx.TransportError:
                if attempt == 2:
                    raise
                time.sleep(2.0 * (attempt + 1))
        assert resp is not None
        dt = time.time() - t0
        payload = resp.json()
        msg = payload["choices"][0]["message"]
        content = msg.get("content") or ""
        ok = score_video_answer(item["expected"], content)
        hits += ok
        rows.append(
            {
                "id": item["id"],
                "expected": item["expected"],
                "correct": ok,
                "elapsed_s": round(dt, 3),
                "usage": payload.get("usage", {}),
                "content": content,
            }
        )
        print(
            f"[video] {item['id']}: correct={ok} dt={dt:.2f}s ans={content[-80:]!r}",
            flush=True,
        )

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return {
        "n": len(rows),
        "hits": hits,
        "accuracy_pct": round(100.0 * hits / max(1, len(rows)), 2),
    }


def run_evalscope_group(
    group_name: str,
    base_url: str,
    model_id: str,
    work_dir: Path,
    datasets: list[str],
    dataset_args: dict[str, Any],
    effort: str,
    limit: int | None,
    batch_size: int,
    max_tokens: int,
    dataset_hub: str | None = None,
) -> dict[str, Any]:
    from evalscope import TaskConfig, run_task
    from evalscope.constants import EvalType, HubType

    if dataset_hub is None:
        dataset_hub = HubType.MODELSCOPE
    t0 = time.time()
    m_before = fetch_vllm_metrics(base_url)
    cfg = TaskConfig(
        model=model_id,
        api_url=base_url,
        api_key="EMPTY",
        eval_type=EvalType.OPENAI_API,
        dataset_hub=dataset_hub,
        datasets=datasets,
        dataset_args=dataset_args,
        generation_config={
            **OFFICIAL_THINKING_SAMPLING,
            "max_tokens": max_tokens,
            "reasoning_effort": effort,
            "extra_body": {
                "min_p": 0.0,
                "chat_template_kwargs": {
                    "enable_thinking": True,
                    "reasoning_effort": effort,
                },
            },
            "batch_size": batch_size,
            "timeout": 900,
        },
        eval_batch_size=batch_size,
        limit=limit,
        seed=42,
        work_dir=str(work_dir),
        no_timestamp=True,
    )
    run_task(task_cfg=cfg)
    dt = time.time() - t0
    m_after = fetch_vllm_metrics(base_url)
    spec_delta = diff_spec_metrics(m_before, m_after)
    gen_tok = spec_delta["generation_tokens_delta"]
    eff_tps = round(gen_tok / dt, 2) if dt > 0 else 0.0
    info = {
        "group": group_name,
        "effort": effort,
        "datasets": datasets,
        "limit": limit,
        "batch_size": batch_size,
        "max_tokens": max_tokens,
        "elapsed_s": round(dt, 2),
        "effective_gen_tok_per_s": eff_tps,
        "vllm_metrics_delta": spec_delta,
    }
    print(
        f"=== FINISHED {group_name} in {dt:.1f}s ({eff_tps} gen tok/s) ===", flush=True
    )
    print(json.dumps(info, ensure_ascii=False), flush=True)
    return info


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tag",
        type=str,
        required=True,
        help="Pass tag, e.g. attn8_mtpw4 or intel_lossless",
    )
    parser.add_argument("--base-url", type=str, default="http://127.0.0.1:8000/v1")
    parser.add_argument("--root-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=12)
    args = parser.parse_args()

    pass_dir = args.root_dir / "passes" / args.tag
    pass_dir.mkdir(parents=True, exist_ok=True)
    scripts_dir = args.root_dir / "scripts"
    data_dir = args.root_dir / "data"

    client = httpx.Client(base_url=args.base_url.rstrip("/"), timeout=30.0)
    model_id = client.get("/models").json()["data"][0]["id"]
    print(
        f"Starting Tier-2 Pass `{args.tag}` against {args.base_url} (model={model_id})",
        flush=True,
    )

    pass_t0 = time.time()
    pass_m_start = fetch_vllm_metrics(args.base_url)
    stage_logs: list[dict[str, Any]] = []

    # 1. Teacher-forced Distributional Micro-Fidelity (WikiText-2 + 80K Long Context)
    t0 = time.time()
    m0 = fetch_vllm_metrics(args.base_url)
    subprocess.run(
        [
            sys.executable,
            str(scripts_dir / "probe_kld_logprobs.py"),
            "collect",
            "--corpus",
            str(data_dir / "frozen_logprob_corpus.jsonl"),
            "--out",
            str(pass_dir / "logprobs_top15.jsonl.gz"),
            "--base-url",
            args.base_url,
            "--top-k",
            "15",
        ],
        check=True,
    )
    stage_logs.append(
        {
            "group": "axis1_kld_logprobs",
            "effort": "teacher_forced",
            "elapsed_s": round(time.time() - t0, 2),
            "vllm_metrics_delta": diff_spec_metrics(
                m0, fetch_vllm_metrics(args.base_url)
            ),
        }
    )

    # 2. Full Olympiad AIME 2026 (full 30 problems, newest Feb 2026 uncontaminated set) @ xhigh AND medium
    #    Use official 64K (65,536) output budget so xhigh deep <think> trajectories never prematurely clip!
    for effort in ("xhigh", "medium"):
        stage_logs.append(
            run_evalscope_group(
                group_name=f"aime26_{effort}",
                base_url=args.base_url,
                model_id=model_id,
                work_dir=pass_dir / f"es_aime_{effort}",
                datasets=["aime26"],
                dataset_args={},
                effort=effort,
                limit=None,  # Full 30 AIME 2026 Olympiad problems!
                batch_size=6,
                max_tokens=65536,
            )
        )

    # 3. Core Scientific Reasoning & Competitive Coding @ xhigh AND medium (48K output budget)
    for effort in ("xhigh", "medium"):
        stage_logs.append(
            run_evalscope_group(
                group_name=f"gpqa_lcb_{effort}",
                base_url=args.base_url,
                model_id=model_id,
                work_dir=pass_dir / f"es_gpqa_lcb_{effort}",
                datasets=["gpqa_diamond", "live_code_bench"],
                dataset_args={
                    "live_code_bench": {"subset_list": ["release_v6"]},
                },
                effort=effort,
                limit=40,
                batch_size=8,
                max_tokens=49152,
            )
        )

    # 4. Strict Verifiable Instruction Following: IFBench @ xhigh & medium + IFEval @ xhigh (32K output budget)
    stage_logs.append(
        run_evalscope_group(
            group_name="ifbench_ifeval_xhigh",
            base_url=args.base_url,
            model_id=model_id,
            work_dir=pass_dir / "es_if_xhigh",
            datasets=["ifbench", "ifeval"],
            dataset_args={},
            effort="xhigh",
            limit=50,
            batch_size=10,
            max_tokens=32768,
        )
    )
    stage_logs.append(
        run_evalscope_group(
            group_name="ifbench_medium",
            base_url=args.base_url,
            model_id=model_id,
            work_dir=pass_dir / "es_if_medium",
            datasets=["ifbench"],
            dataset_args={},
            effort="medium",
            limit=50,
            batch_size=10,
            max_tokens=32768,
        )
    )

    # 5. BFCL v4 Agentic Function Calling + Negative Control (live_irrelevance) @ xhigh AND medium
    for effort in ("xhigh", "medium"):
        stage_logs.append(
            run_evalscope_group(
                group_name=f"bfcl_v4_live_{effort}",
                base_url=args.base_url,
                model_id=model_id,
                work_dir=pass_dir / f"es_bfcl_{effort}",
                datasets=["bfcl_v4"],
                dataset_args={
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
                },
                effort=effort,
                limit=20,  # 20 + 20 + 16 + 20 = 76 prompts per tier
                batch_size=args.batch_size,
                max_tokens=16384,
            )
        )

    # 6. Long-Context Stress Test: LongBench-v2 (ICLR 2025, 12K-55K tokens, 30 items)
    #    + NVIDIA RULER Stateful (32K/64K/112K x niah_multivalue, vt_5hop, cwe_freq = 36 items) @ xhigh
    stage_logs.append(
        run_evalscope_group(
            group_name="longctx_longbench_v2_xhigh",
            base_url=args.base_url,
            model_id=model_id,
            work_dir=pass_dir / "es_longbench_v2_xhigh",
            datasets=["longbench_v2"],
            dataset_args={
                "longbench_v2": {
                    "subset_list": ["short"],
                }
            },
            effort="xhigh",
            limit=30,
            batch_size=2,
            max_tokens=16384,
        )
    )

    t0 = time.time()
    m0 = fetch_vllm_metrics(args.base_url)
    subprocess.run(
        [
            sys.executable,
            str(scripts_dir / "probe_ruler_stateful.py"),
            "eval",
            "--dataset",
            str(data_dir / "frozen_ruler_36.jsonl"),
            "--out",
            str(pass_dir / "ruler_36_xhigh.jsonl"),
            "--base-url",
            args.base_url,
            "--effort",
            "xhigh",
            "--concurrency",
            "1",
        ],
        check=True,
    )
    stage_logs.append(
        {
            "group": "longctx_ruler_32k_64k_112k_xhigh",
            "effort": "xhigh",
            "elapsed_s": round(time.time() - t0, 2),
            "vllm_metrics_delta": diff_spec_metrics(
                m0, fetch_vllm_metrics(args.base_url)
            ),
        }
    )

    # 7. Multimodal Vision (MathVision 50 stratified across Levels 1-5 + RealWorldQA 40) & Video MP4 @ xhigh
    stage_logs.append(
        run_evalscope_group(
            group_name="multimodal_mathvision_xhigh",
            base_url=args.base_url,
            model_id=model_id,
            work_dir=pass_dir / "es_mathvision_xhigh",
            datasets=["math_vision"],
            dataset_args={},
            effort="xhigh",
            limit=10,  # 10 per level x 5 levels = 50 visual math problems
            batch_size=6,
            max_tokens=32768,
        )
    )
    stage_logs.append(
        run_evalscope_group(
            group_name="multimodal_realworldqa_xhigh",
            base_url=args.base_url,
            model_id=model_id,
            work_dir=pass_dir / "es_realworldqa_xhigh",
            datasets=["real_world_qa"],
            dataset_args={},
            effort="xhigh",
            limit=40,
            batch_size=8,
            max_tokens=16384,
        )
    )

    t0 = time.time()
    m0 = fetch_vllm_metrics(args.base_url)
    video_manifest = ensure_frozen_videos(data_dir / "frozen_videos")
    vid_res = run_video_probe(
        args.base_url, video_manifest, pass_dir / "video_temporal_xhigh.jsonl"
    )
    stage_logs.append(
        {
            "group": "multimodal_video_mp4_xhigh",
            "effort": "xhigh",
            "elapsed_s": round(time.time() - t0, 2),
            "video_summary": vid_res,
            "vllm_metrics_delta": diff_spec_metrics(
                m0, fetch_vllm_metrics(args.base_url)
            ),
        }
    )

    total_dt = time.time() - pass_t0
    pass_m_end = fetch_vllm_metrics(args.base_url)
    manifest_out = {
        "tag": args.tag,
        "model_id": model_id,
        "base_url": args.base_url,
        "batch_size": args.batch_size,
        "total_elapsed_s": round(total_dt, 2),
        "overall_vllm_metrics_delta": diff_spec_metrics(pass_m_start, pass_m_end),
        "stages": stage_logs,
    }
    (pass_dir / "pass_manifest.json").write_text(
        json.dumps(manifest_out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"ALL STAGES COMPLETE FOR `{args.tag}` IN {total_dt / 60.0:.2f} MIN!",
        flush=True,
    )


if __name__ == "__main__":
    main()
