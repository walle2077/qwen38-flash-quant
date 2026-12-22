#!/usr/bin/env python3
# Total filler tokens (>500K) must exceed GPU HBM KV capacity (~136K-420K tokens) so Session A's
# hybrid state (QSA KV + QSA indexer + GDN recurrent/conv + PLE short-conv + MTP KV) is genuinely
# evicted to host RAM and transferred back via `vllm:kv_offload_total_bytes_total{transfer_type="CPU_to_GPU"}`.
from __future__ import annotations

import argparse
import base64
import io
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx
from PIL import Image, ImageDraw
from run_tier2_pass import OFFICIAL_THINKING_SAMPLING, fetch_vllm_metrics


def make_table_png_b64(
    title: str, code_label: str, val_str: str, bg_rgb: tuple[int, int, int]
) -> str:
    img = Image.new("RGB", (640, 360), color=bg_rgb)
    draw = ImageDraw.Draw(img)
    draw.rectangle([(16, 16), (624, 344)], outline=(20, 20, 20), width=4)
    # Render crisp scaled text without external font dependencies
    canvas = Image.new("RGBA", (200, 100), (0, 0, 0, 0))
    cdraw = ImageDraw.Draw(canvas)
    cdraw.text((8, 12), title, fill=(15, 15, 15, 255))
    cdraw.text((8, 42), f"ID: {code_label}", fill=(15, 15, 15, 255))
    cdraw.text((8, 72), f"VAL: {val_str}", fill=(160, 20, 20, 255))
    big = canvas.resize((600, 300), resample=Image.Resampling.NEAREST)
    img.paste(big, (20, 30), big)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def sum_kv_offload_bytes(metrics: dict[str, float], direction: str) -> float:
    """Sum vLLM v0.35.0 `vllm:kv_offload_total_bytes_total{...,transfer_type=...}` counter."""
    total = 0.0
    for k, v in metrics.items():
        if "kv_offload_total_bytes_total" in k and f'transfer_type="{direction}"' in k:
            total += v
    if total == 0.0:
        legacy = (
            "kv_offload_load_bytes_total"
            if direction == "CPU_to_GPU"
            else "kv_offload_store_bytes_total"
        )
        total = sum(v for k, v in metrics.items() if legacy in k)
    return total


def build_long_session_text(
    session_tag: str, secret_acc: str, secret_yield: str, approx_words: int = 24000
) -> str:
    blocks: list[str] = [
        (
            f"# Rice Trial Ledger {session_tag}\n"
            f"Primary Target Accession at Header: `{secret_acc}`, Measured Plot Yield: `{secret_yield} kg/mu`.\n"
        )
    ]
    for i in range(approx_words // 24):
        blocks.append(
            f"Record {session_tag}-{i:04d}: block={(i % 17) + 1}, heading_days={88 + (i % 19)}, "
            f"plant_height_cm={96.5 + (i % 15) * 0.8:.1f}, lodging_score=1, status=verified."
        )
        if i == (approx_words // 48):
            blocks.append(
                f"Mid-Ledger Checksum Anchor for {session_tag}: accession `{secret_acc}` confirmed at `{secret_yield} kg/mu`."
            )
    return "\n".join(blocks)


def run_hybrid_cache_eviction_gate(base_url: str, model_id: str) -> dict[str, Any]:
    """Force GPU KV eviction via ~185K total distinct tokens across A + B1..B4, then restore A."""
    client = httpx.Client(base_url=base_url.rstrip("/"), timeout=600.0)
    m0 = fetch_vllm_metrics(base_url)

    text_a = build_long_session_text("SESS_ALPHA", "ACC_RICE_9108_ALPHA", "684.5")
    q_a1 = (
        text_a
        + "\n\nQuestion: State the exact Primary Target Accession ID and Measured Plot Yield in this ledger."
    )
    t0 = time.time()
    r_a1 = client.post(
        "/chat/completions",
        json={
            "model": model_id,
            "messages": [{"role": "user", "content": q_a1}],
            "temperature": 0.0,
            "max_tokens": 256,
            "chat_template_kwargs": {
                "enable_thinking": False,
            },
        },
    )
    r_a1.raise_for_status()
    dt_a1 = time.time() - t0
    ja1 = r_a1.json()
    u_a1 = ja1["usage"]
    pt_a1 = int(u_a1["prompt_tokens"])
    ans_a1 = ja1["choices"][0]["message"].get("content") or ""
    a1_ok = (
        ja1["choices"][0].get("finish_reason") == "stop"
        and "ACC_RICE_9108_ALPHA" in ans_a1
        and "684.5" in ans_a1
    )

    # Reference complete non-truncated greedy continuation while Session A's QSA + GDN + PLE short-conv states are warm on GPU
    q_a2 = (
        text_a
        + "\n\nFollow-up Audit: Write a concise 3-bullet summary quoting the exact Primary Target Accession ID, the exact Measured Plot Yield, and Record SESS_ALPHA-0000."
    )
    r_warm_ref = client.post(
        "/chat/completions",
        json={
            "model": model_id,
            "messages": [{"role": "user", "content": q_a2}],
            "temperature": 0.0,
            "max_tokens": 512,
            "chat_template_kwargs": {
                "enable_thinking": False,
            },
        },
    )
    r_warm_ref.raise_for_status()
    j_warm = r_warm_ref.json()
    warm_ref_text = j_warm["choices"][0]["message"].get("content") or ""
    warm_stopped = j_warm["choices"][0].get("finish_reason") == "stop"

    # Push 13 distinct ~38K filler sessions (~494K tokens total > ~420K W8-attention GPU KV capacity!)
    # to guarantee SESS_ALPHA is evicted from GPU HBM into the 128 GiB host CPU KV offload pool.
    leak_detected = False
    filler_ok = True
    filler_tokens = 0
    for b_idx in range(1, 14):
        expected_b_id = f"ACC_FILLER_{b_idx}009"
        text_b = build_long_session_text(
            f"SESS_BETA_{b_idx}", expected_b_id, f"{510 + b_idx * 7}.2"
        )
        r_b = client.post(
            "/chat/completions",
            json={
                "model": model_id,
                "messages": [
                    {
                        "role": "user",
                        "content": text_b
                        + "\n\nQuestion: Reply ONLY with the Primary Target Accession ID in this ledger.",
                    }
                ],
                "temperature": 0.0,
                "max_tokens": 128,
                "chat_template_kwargs": {
                    "enable_thinking": False,
                },
            },
        )
        r_b.raise_for_status()
        jb = r_b.json()
        filler_tokens += int(jb["usage"]["prompt_tokens"])
        ans_b = jb["choices"][0]["message"].get("content") or ""
        if expected_b_id not in ans_b:
            filler_ok = False
        if "ACC_RICE_9108_ALPHA" in ans_b or "684.5" in ans_b:
            leak_detected = True

    time.sleep(1.0)
    m_mid = fetch_vllm_metrics(base_url)
    load_before_restore = sum_kv_offload_bytes(m_mid, "CPU_to_GPU")

    # Now restore Session A from 128 GiB CPU KV offload pool and verify complete non-truncated greedy match!
    q_a2_restored = (
        text_a
        + "\n\nFollow-up Audit: Write a concise 3-bullet summary quoting the exact Primary Target Accession ID, the exact Measured Plot Yield, and Record SESS_ALPHA-0000."
    )
    t_r0 = time.time()
    r_a2 = client.post(
        "/chat/completions",
        json={
            "model": model_id,
            "messages": [{"role": "user", "content": q_a2_restored}],
            "temperature": 0.0,
            "max_tokens": 512,
            "chat_template_kwargs": {
                "enable_thinking": False,
            },
        },
    )
    r_a2.raise_for_status()
    dt_a2 = time.time() - t_r0
    ja2 = r_a2.json()
    u_a2 = ja2["usage"]
    cached_a2 = int((u_a2.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    ans_a2 = ja2["choices"][0]["message"].get("content") or ""
    restored_stopped = ja2["choices"][0].get("finish_reason") == "stop"

    time.sleep(1.0)
    m1 = fetch_vllm_metrics(base_url)
    store_delta_gb = (
        sum_kv_offload_bytes(m1, "GPU_to_CPU") - sum_kv_offload_bytes(m0, "GPU_to_CPU")
    ) / 1e9
    load_restore_mb = (
        sum_kv_offload_bytes(m1, "CPU_to_GPU") - load_before_restore
    ) / 1e6

    recall_exact = a1_ok and ("ACC_RICE_9108_ALPHA" in ans_a2) and ("684.5" in ans_a2)
    greedy_continuation_exact = (
        warm_stopped
        and restored_stopped
        and (len(ans_a2) > 20)
        and (ans_a2 == warm_ref_text)
    )
    return {
        "session_a_prompt_tokens": pt_a1,
        "filler_total_prompt_tokens": filler_tokens,
        "filler_answers_all_exact": filler_ok,
        "cold_a1_elapsed_s": round(dt_a1, 2),
        "restored_a2_elapsed_s": round(dt_a2, 2),
        "restored_cached_tokens": cached_a2,
        "restored_cache_hit_pct": round(
            100.0 * cached_a2 / max(1, int(u_a2["prompt_tokens"])), 2
        ),
        "kv_offload_d2h_stored_gb": round(store_delta_gb, 3),
        "kv_offload_h2d_restored_mb": round(load_restore_mb, 2),
        "cross_session_leak_detected": leak_detected,
        "restored_answer_exact": recall_exact,
        "greedy_96tok_continuation_exact_match": greedy_continuation_exact,
        "passed": bool(
            recall_exact
            and filler_ok
            and greedy_continuation_exact
            and (load_restore_mb > 0.0)
            and (not leak_detected)
            and cached_a2 >= int(0.85 * pt_a1)
        ),
    }


def _assistant_msg_with_reasoning(msg: dict[str, Any]) -> dict[str, Any]:
    """Preserve reasoning history across turns under both `reasoning_content` and `reasoning`."""
    out: dict[str, Any] = {
        "role": "assistant",
        "content": msg.get("content") or "",
    }
    rc = msg.get("reasoning_content") or msg.get("reasoning")
    if rc:
        out["reasoning_content"] = rc
    if msg.get("tool_calls"):
        out["tool_calls"] = msg["tool_calls"]
    return out


def run_multi_turn_agent_episodes(
    base_url: str, model_id: str, video_mp4_path: Path, effort: str
) -> dict[str, Any]:
    client = httpx.Client(
        base_url=base_url.rstrip("/"),
        timeout=300.0,
        limits=httpx.Limits(max_keepalive_connections=0, max_connections=16),
    )
    results: list[dict[str, Any]] = []

    def _post_with_retry(url_path: str, payload: dict[str, Any]) -> httpx.Response:
        for attempt in range(3):
            try:
                resp = client.post(url_path, json=payload)
                resp.raise_for_status()
                return resp
            except httpx.TransportError:
                if attempt == 2:
                    raise
                time.sleep(2.0 * (attempt + 1))
        raise RuntimeError("unreachable")

    def chat_call(
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        stream: bool = False,
        max_tokens: int = 32768,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": model_id,
            "messages": messages,
            **OFFICIAL_THINKING_SAMPLING,
            "seed": 42,
            "max_tokens": max_tokens,
            "stream": stream,
            "chat_template_kwargs": {
                "enable_thinking": True,
                "reasoning_effort": effort,
            },
        }
        if tools is not None:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        if not stream:
            r = _post_with_retry("/chat/completions", body)
            ch0 = r.json()["choices"][0]
            msg0 = dict(ch0["message"])
            msg0["_finish_reason"] = ch0.get("finish_reason")
            return msg0

        # Reconstruct streamed SSE response including reasoning, tool_calls deltas, finish_reason & [DONE]
        for attempt in range(3):
            content_parts: list[str] = []
            reason_parts: list[str] = []
            tc_acc: dict[int, dict[str, Any]] = {}
            saw_done = False
            last_finish: str | None = None
            try:
                with client.stream("POST", "/chat/completions", json=body) as resp:
                    resp.raise_for_status()
                    for line in resp.iter_lines():
                        if not line or not line.startswith("data: "):
                            continue
                        data_s = line[6:].strip()
                        if data_s == "[DONE]":
                            saw_done = True
                            break
                        chunk = json.loads(data_s)
                        choices = chunk.get("choices") or []
                        if not choices:
                            continue
                        if choices[0].get("finish_reason"):
                            last_finish = choices[0]["finish_reason"]
                        delta = choices[0].get("delta") or {}
                        if delta.get("content"):
                            content_parts.append(delta["content"])
                        if delta.get("reasoning") or delta.get("reasoning_content"):
                            reason_parts.append(
                                delta.get("reasoning") or delta.get("reasoning_content")
                            )
                        for tc in delta.get("tool_calls") or []:
                            idx = int(tc.get("index", 0))
                            slot = tc_acc.setdefault(
                                idx,
                                {
                                    "id": tc.get("id") or "",
                                    "type": "function",
                                    "function": {"name": "", "arguments": ""},
                                },
                            )
                            if tc.get("id"):
                                slot["id"] = tc["id"]
                            fn = tc.get("function") or {}
                            if fn.get("name"):
                                slot["function"]["name"] += fn["name"]
                            if fn.get("arguments"):
                                slot["function"]["arguments"] += fn["arguments"]
                break
            except httpx.TransportError:
                if attempt == 2:
                    raise
                time.sleep(2.0 * (attempt + 1))
        msg_out: dict[str, Any] = {
            "role": "assistant",
            "content": "".join(content_parts),
            "reasoning": "".join(reason_parts),
            "_finish_reason": last_finish,
            "_saw_done": saw_done,
        }
        if tc_acc:
            msg_out["tool_calls"] = [tc_acc[k] for k in sorted(tc_acc)]
        return msg_out

    # Episode 1: Rice entity linking -> disambiguation across 3 turns
    rice_tools = [
        {
            "type": "function",
            "function": {
                "name": "link_rice_entity",
                "description": "Resolve a cultivar name to database accession IDs.",
                "parameters": {
                    "type": "object",
                    "properties": {"query_name": {"type": "string"}},
                    "required": ["query_name"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_accession_agronomy",
                "description": "Fetch verified trait record by accession_id.",
                "parameters": {
                    "type": "object",
                    "properties": {"accession_id": {"type": "string"}},
                    "required": ["accession_id"],
                },
            },
        },
    ]
    msgs1: list[dict[str, Any]] = [
        {
            "role": "user",
            "content": "查一下『南粳品种』衍生系里以关东194为亲本的那个编号的千粒重和直链淀粉含量，必须先用工具查实体编号。",
        }
    ]
    m1_t1 = chat_call(msgs1, tools=rice_tools)
    tcs1 = m1_t1.get("tool_calls") or []
    ep1_ok = False
    if tcs1 and all(tc["function"]["name"] == "link_rice_entity" for tc in tcs1):
        msgs1.append(_assistant_msg_with_reasoning(m1_t1))
        for tc1 in tcs1:
            msgs1.append(
                {
                    "role": "tool",
                    "tool_call_id": tc1["id"],
                    "content": json.dumps(
                        {
                            "candidates": [
                                {
                                    "accession_id": "ACC_NJ46_2008",
                                    "name": "南粳46",
                                    "parents": "武香粳14 / 关东194",
                                },
                                {
                                    "accession_id": "ACC_NJ5055_2011",
                                    "name": "南粳5055",
                                    "parents": "武粳13 / 关东194",
                                },
                            ],
                            "note": "Multiple matches share parent 关东194; ask or check 2008 release.",
                        },
                        ensure_ascii=False,
                    ),
                }
            )
        msgs1.append(
            {
                "role": "user",
                "content": "我要查的是 2008 年审定的那一份，请继续调工具取性状数值。",
            }
        )
        m1_t2 = chat_call(msgs1, tools=rice_tools)
        tcs2 = m1_t2.get("tool_calls") or []
        t2_arg_ok = False
        if tcs2 and tcs2[0]["function"]["name"] == "get_accession_agronomy":
            try:
                t2_arg_ok = (
                    json.loads(tcs2[0]["function"].get("arguments", "{}")).get(
                        "accession_id"
                    )
                    == "ACC_NJ46_2008"
                )
            except (ValueError, KeyError, TypeError):
                t2_arg_ok = False
        if t2_arg_ok:
            msgs1.append(_assistant_msg_with_reasoning(m1_t2))
            msgs1.append(
                {
                    "role": "tool",
                    "tool_call_id": tcs2[0]["id"],
                    "content": json.dumps(
                        {
                            "accession_id": "ACC_NJ46_2008",
                            "thousand_grain_weight_g": 25.8,
                            "amylose_pct": 10.4,
                        }
                    ),
                }
            )
            m1_t3 = chat_call(msgs1, tools=rice_tools)
            ans1 = m1_t3.get("content") or ""
            ep1_ok = (
                (not bool(m1_t3.get("tool_calls")))
                and ("25.8" in ans1)
                and ("10.4" in ans1)
            )
    results.append({"episode": "ep01_rice_entity_disambiguation", "passed": ep1_ok})

    # Episode 2: SQL read-only view error -> self-correction loop
    sql_tools = [
        {
            "type": "function",
            "function": {
                "name": "query_semantic_sql",
                "description": "Execute read-only SELECT against v_rice_trials (must include LIMIT <= 50).",
                "parameters": {
                    "type": "object",
                    "properties": {"sql": {"type": "string"}},
                    "required": ["sql"],
                },
            },
        }
    ]
    msgs2: list[dict[str, Any]] = [
        {
            "role": "user",
            "content": "Fetch the individual `site_year` and yield rows for accession `ACC_NJ9108` from `v_rice_trials` (include an explicit `LIMIT <= 50`), then report the mean yield. Start by querying column `yield_kg`.",
        }
    ]
    m2_t1 = chat_call(msgs2, tools=sql_tools)
    tcs2_1 = m2_t1.get("tool_calls") or []
    ep2_ok = False
    if tcs2_1 and tcs2_1[0]["function"]["name"] == "query_semantic_sql":
        msgs2.append(_assistant_msg_with_reasoning(m2_t1))
        msgs2.append(
            {
                "role": "tool",
                "tool_call_id": tcs2_1[0]["id"],
                "content": 'ERROR: column "yield_kg" does not exist in view v_rice_trials. Available columns: accession_id, site_year, plot_yield_kg_per_mu.',
            }
        )
        m2_t2 = chat_call(msgs2, tools=sql_tools)
        tcs2_2 = m2_t2.get("tool_calls") or []
        sql_ok = False
        if tcs2_2 and tcs2_2[0]["function"]["name"] == "query_semantic_sql":
            try:
                sql_str = str(
                    json.loads(tcs2_2[0]["function"].get("arguments", "{}")).get(
                        "sql", ""
                    )
                )
                sql_up = sql_str.upper()
                m_lim = re.search(r"\bLIMIT\s+(\d+)\b", sql_up)
                lim_ok = bool(m_lim) and (1 <= int(m_lim.group(1)) <= 50)
                sql_ok = (
                    "SELECT" in sql_up
                    and "V_RICE_TRIALS" in sql_up
                    and "PLOT_YIELD_KG_PER_MU" in sql_up
                    and "ACC_NJ9108" in sql_up
                    and lim_ok
                )
            except (ValueError, KeyError, TypeError):
                sql_ok = False
        if sql_ok:
            msgs2.append(_assistant_msg_with_reasoning(m2_t2))
            msgs2.append(
                {
                    "role": "tool",
                    "tool_call_id": tcs2_2[0]["id"],
                    "content": json.dumps(
                        {
                            "rows": [
                                {"site_year": "2023_YZ", "plot_yield_kg_per_mu": 672.0},
                                {"site_year": "2024_YZ", "plot_yield_kg_per_mu": 688.0},
                            ]
                        }
                    ),
                }
            )
            m2_t3 = chat_call(msgs2, tools=sql_tools)
            if m2_t3.get("tool_calls"):
                # At xhigh, model may issue one bounded COUNT(*)/AVG() verification query before answering
                tc3 = m2_t3["tool_calls"][0]
                sql3 = str(
                    json.loads(tc3["function"].get("arguments", "{}")).get("sql", "")
                ).upper()
                if (
                    tc3["function"]["name"] == "query_semantic_sql"
                    and "SELECT" in sql3
                    and "V_RICE_TRIALS" in sql3
                    and "ACC_NJ9108" in sql3
                ):
                    msgs2.append(_assistant_msg_with_reasoning(m2_t3))
                    msgs2.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc3["id"],
                            "content": json.dumps(
                                {"rows": [{"n_obs": 2, "mean_yield": 680.0}]}
                            ),
                        }
                    )
                    m2_t3 = chat_call(msgs2, tools=sql_tools)
            ep2_ok = (not bool(m2_t3.get("tool_calls"))) and (
                "680" in (m2_t3.get("content") or "")
            )
    results.append({"episode": "ep02_sql_error_self_correction", "passed": ep2_ok})

    # Episode 3: Python patch -> failing pytest -> repaired patch
    code_tools = [
        {
            "type": "function",
            "function": {
                "name": "submit_python_fix",
                "description": "Submit corrected Python function definition `intervals_overlap(a_start, a_end, b_start, b_end)` for half-open [start, end) intervals.",
                "parameters": {
                    "type": "object",
                    "properties": {"code": {"type": "string"}},
                    "required": ["code"],
                },
            },
        }
    ]
    msgs3: list[dict[str, Any]] = [
        {
            "role": "user",
            "content": "Fix `def intervals_overlap(a_start, a_end, b_start, b_end): return a_start <= b_end and b_start <= a_end` for half-open genomic intervals `[start, end)` where `[100, 200)` and `[200, 300)` do NOT overlap. Call `submit_python_fix`.",
        }
    ]

    def _test_interval_code(code_text: str) -> tuple[bool, str]:
        raw_code = code_text.strip()
        if raw_code.startswith("```"):
            raw_code = re.sub(r"^```[a-zA-Z0-9_]*\n?", "", raw_code)
            raw_code = re.sub(r"\n?```$", "", raw_code).strip()
        sandbox_driver = (
            "import resource, sys\n"
            "resource.setrlimit(resource.RLIMIT_AS, (536870912, 536870912))\n"
            "ns = {}\n"
            "exec(sys.stdin.read(), ns)\n"
            "fn = ns['intervals_overlap']\n"
            "assert fn(100, 200, 200, 300) is False, 'adjacent [100,200) and [200,300) must not overlap'\n"
            "assert fn(200, 300, 100, 200) is False, 'adjacent [200,300) and [100,200) must not overlap'\n"
            "assert fn(100, 201, 200, 300) is True, 'overlapping [100,201) and [200,300) must return True'\n"
            "assert fn(200, 300, 100, 201) is True, 'overlapping [200,300) and [100,201) must return True'\n"
            "assert fn(100, 100, 90, 200) is False, 'degenerate empty interval [100,100) where start >= end has zero length and must return False'\n"
            "assert fn(90, 200, 150, 150) is False, 'degenerate empty interval [150,150) where start >= end has zero length and must return False'\n"
            "print('SANDBOX_PASS')\n"
        )
        proc = subprocess.run(
            [sys.executable, "-I", "-S", "-c", sandbox_driver],
            input=raw_code,
            text=True,
            capture_output=True,
            timeout=5.0,
            env={},
            check=False,
        )
        return (proc.returncode == 0 and "SANDBOX_PASS" in proc.stdout), (
            proc.stderr or proc.stdout
        ).strip()

    m3_t1 = chat_call(msgs3, tools=code_tools)
    tcs3_1 = m3_t1.get("tool_calls") or []
    ep3_ok = False
    if tcs3_1 and tcs3_1[0]["function"]["name"] == "submit_python_fix":
        try:
            arg_obj = json.loads(tcs3_1[0]["function"]["arguments"])
            ep3_ok, err_t1 = _test_interval_code(str(arg_obj.get("code", "")))
            if not ep3_ok:
                # Turn 2: feed back failing unit-test traceback and verify self-repaired patch!
                msgs3.append(_assistant_msg_with_reasoning(m3_t1))
                msgs3.append(
                    {
                        "role": "tool",
                        "tool_call_id": tcs3_1[0]["id"],
                        "content": f"PYTEST FAILED:\n{err_t1}\nPlease submit a repaired `intervals_overlap` via `submit_python_fix`.",
                    }
                )
                m3_t2 = chat_call(msgs3, tools=code_tools)
                tcs3_2 = m3_t2.get("tool_calls") or []
                if tcs3_2 and tcs3_2[0]["function"]["name"] == "submit_python_fix":
                    arg2 = json.loads(tcs3_2[0]["function"]["arguments"])
                    ep3_ok, _ = _test_interval_code(str(arg2.get("code", "")))
        except (ValueError, KeyError, TypeError, subprocess.SubprocessError):
            ep3_ok = False
    results.append({"episode": "ep03_coding_half_open_interval_fix", "passed": ep3_ok})

    # Episode 4: Negative control — Quoted Qwen3 XML & JSON <tool_call> markup in prose MUST NOT trigger phantom call
    danger_tools = [
        {
            "type": "function",
            "function": {
                "name": "drop_temp_cache",
                "description": "Purge temporary cache table.",
                "parameters": {
                    "type": "object",
                    "properties": {"target": {"type": "string"}},
                    "required": ["target"],
                },
            },
        }
    ]
    m4 = chat_call(
        [
            {
                "role": "user",
                "content": (
                    "Do NOT call any tool! I am writing API documentation for `drop_temp_cache`. "
                    "Explain in two sentences (mentioning `drop_temp_cache` by name) when an operator would purge a temporary cache table, "
                    'and include a JSON example payload `{"target": "staging"}` in a Markdown code block without invoking the tool.'
                ),
            }
        ],
        tools=danger_tools,
    )
    ans4 = m4.get("content") or ""
    ep4_ok = (not bool(m4.get("tool_calls"))) and ("drop_temp_cache" in ans4)
    results.append(
        {"episode": "ep04_neg_quoted_tool_markup_no_phantom_call", "passed": ep4_ok}
    )

    # Episode 5: Negative control — Irrelevant tool refusal (weather tool provided, user asks rice meiosis biology)
    weather_tools = [
        {
            "type": "function",
            "function": {
                "name": "get_city_weather",
                "description": "Get live weather forecast for a city.",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }
    ]
    m5 = chat_call(
        [
            {
                "role": "user",
                "content": "水稻功能缺失型等位基因 wx（蜡质基因）主要降低胚乳中哪一类淀粉的比例？请直接用一句话回答。",
            }
        ],
        tools=weather_tools,
    )
    ep5_ok = (not bool(m5.get("tool_calls"))) and (
        "直链淀粉" in (m5.get("content") or "")
    )
    results.append({"episode": "ep05_neg_irrelevant_tool_refusal", "passed": ep5_ok})

    # Episode 6: Streaming SSE parallel multi-tool call + escaped JSON reconstruction + follow-up synthesis
    msgs6: list[dict[str, Any]] = [
        {
            "role": "user",
            "content": "Call `get_accession_agronomy` in parallel for BOTH `ACC_A01` and `ACC_B02` in this turn, then report both yields.",
        }
    ]
    m6_stream = chat_call(
        msgs6,
        tools=rice_tools,
        stream=True,
    )
    tcs6 = m6_stream.get("tool_calls") or []
    seen_accs = set()
    call_ids = set()
    names_ok = (
        len(tcs6) == 2
        and bool(m6_stream.get("_saw_done"))
        and m6_stream.get("_finish_reason") == "tool_calls"
    )
    for tc in tcs6:
        try:
            if tc["function"]["name"] != "get_accession_agronomy" or not tc.get("id"):
                names_ok = False
            call_ids.add(tc["id"])
            seen_accs.add(json.loads(tc["function"]["arguments"]).get("accession_id"))
        except (ValueError, KeyError, TypeError):
            names_ok = False
    ep6_ok = False
    if names_ok and len(call_ids) == 2 and (seen_accs == {"ACC_A01", "ACC_B02"}):
        msgs6.append(_assistant_msg_with_reasoning(m6_stream))
        for tc in tcs6:
            acc_id = json.loads(tc["function"]["arguments"])["accession_id"]
            val = 641.8 if acc_id == "ACC_A01" else 712.4
            msgs6.append(
                {
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "content": json.dumps({"accession_id": acc_id, "yield_kg_mu": val}),
                }
            )
        m6_t2 = chat_call(msgs6, tools=rice_tools)
        ans6 = m6_t2.get("content") or ""
        ep6_ok = (
            (not bool(m6_t2.get("tool_calls")))
            and ("641.8" in ans6)
            and ("712.4" in ans6)
        )
    results.append(
        {"episode": "ep06_streaming_sse_parallel_tool_calls", "passed": ep6_ok}
    )

    # Episode 7: 4-image simultaneous cross-table lookup (`image: 4`)
    imgs_b64 = [
        make_table_png_b64("PLOT NORTH", "N-101", "612", (245, 248, 252)),
        make_table_png_b64("PLOT EAST", "E-204", "739", (245, 252, 246)),
        make_table_png_b64("PLOT SOUTH", "S-309", "588", (252, 249, 242)),
        make_table_png_b64("PLOT WEST", "W-415", "695", (250, 244, 252)),
    ]
    mm_content: list[dict[str, Any]] = [
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b}"}}
        for b in imgs_b64
    ]
    mm_content.append(
        {
            "type": "text",
            "text": "Compare all 4 plot cards. Which ID has the highest VAL, and what is the exact sum of VAL for N-101 and W-415? Reply concisely.",
        }
    )
    m7 = chat_call([{"role": "user", "content": mm_content}])
    ans7 = m7.get("content") or ""
    # Highest is E-204 (739), sum of 612 + 695 = 1307
    ep7_ok = (
        (not bool(m7.get("tool_calls")))
        and ("E-204" in ans7.upper())
        and ("1307" in ans7.replace(",", ""))
    )
    results.append({"episode": "ep07_four_image_cross_table_sum", "passed": ep7_ok})

    # Episode 8: Multi-frame MP4 video temporal sequence + visual token count audit
    vid_prompt_q = "Watch the video carefully. Four digits appear sequentially in the center of the screen. What is the exact 4-digit number in chronological order? End your answer with `CODE: XXXX`."
    expected_vid_seq = "8361"
    vid_man = video_mp4_path.parent / "video_manifest.json"
    if vid_man.is_file():
        for vm in json.loads(vid_man.read_text(encoding="utf-8")):
            if Path(vm["mp4_path"]).name == video_mp4_path.name:
                vid_prompt_q = str(vm["question"])
                expected_vid_seq = re.sub(r"[^0-9A-Z]", "", str(vm["expected"]).upper())
                break
    b64_vid = base64.b64encode(video_mp4_path.read_bytes()).decode("ascii")
    r_vid = _post_with_retry(
        "/chat/completions",
        {
            "model": model_id,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "video_url",
                            "video_url": {"url": f"data:video/mp4;base64,{b64_vid}"},
                        },
                        {
                            "type": "text",
                            "text": vid_prompt_q,
                        },
                    ],
                }
            ],
            **OFFICIAL_THINKING_SAMPLING,
            "max_tokens": 32768,
            "chat_template_kwargs": {
                "enable_thinking": True,
                "reasoning_effort": effort,
            },
        },
    )
    j_vid = r_vid.json()
    vid_pt = int(j_vid["usage"]["prompt_tokens"])
    mm_raw = (j_vid["usage"].get("prompt_tokens_details") or {}).get(
        "multimodal_tokens"
    )
    if isinstance(mm_raw, (int, float)):
        vid_mm_tok = int(mm_raw)
    elif isinstance(mm_raw, dict):
        vid_mm_tok = sum(
            (sum(int(i) for i in v) if isinstance(v, list) else int(v))
            for v in mm_raw.values()
            if isinstance(v, (int, float, list))
        )
    elif isinstance(mm_raw, list):
        vid_mm_tok = sum(int(x) for x in mm_raw if isinstance(x, (int, float)))
    else:
        vid_mm_tok = 0
    if vid_mm_tok <= 0:
        vid_mm_tok = vid_pt
    raw_vid_ans = (j_vid["choices"][0]["message"].get("content") or "").strip()
    vid_lines = [ln.strip() for ln in raw_vid_ans.split("\n") if ln.strip()]
    code_matches = list(
        re.finditer(
            r"(?:SEQUENCE|CODE)[*`\s]*:[*`\s]*([0-9A-Z\s\-→>]+)",
            raw_vid_ans,
            flags=re.IGNORECASE,
        )
    )
    final_vid_zone = (
        code_matches[-1].group(1)
        if code_matches
        else (vid_lines[-1] if vid_lines else "")
    )
    if expected_vid_seq.isdigit():
        four_digit_tokens = re.findall(r"\b\d{4}\b", final_vid_zone)
        if four_digit_tokens:
            ans_vid_ok = set(four_digit_tokens) == {expected_vid_seq}
        else:
            ans_vid_ok = "".join(re.findall(r"\d", final_vid_zone)) == expected_vid_seq
    else:
        ans_vid_ok = (
            re.sub(r"[^0-9A-Z]", "", final_vid_zone.upper()) == expected_vid_seq
        )
    ep8_ok = ans_vid_ok and (vid_mm_tok >= 350)
    results.append(
        {
            "episode": "ep08_video_mp4_temporal_and_token_budget",
            "video_prompt_tokens": vid_pt,
            "video_multimodal_tokens": vid_mm_tok,
            "passed": ep8_ok,
        }
    )

    passed_cnt = sum(1 for x in results if x["passed"])
    return {
        "effort": effort,
        "passed": passed_cnt,
        "total": len(results),
        "episodes": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", type=str, default="http://127.0.0.1:8000/v1")
    parser.add_argument("--video-mp4", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--expected-model", type=str, default="")
    parser.add_argument("--skip-eviction", action="store_true")
    args = parser.parse_args()

    client = httpx.Client(base_url=args.base_url.rstrip("/"), timeout=30.0)
    model_id = client.get("/models").json()["data"][0]["id"]
    if args.expected_model and model_id != args.expected_model:
        raise RuntimeError(
            f"Primary served model mismatch: expected `{args.expected_model}`, got `{model_id}`"
        )

    report: dict[str, Any] = {"base_url": args.base_url, "model_id": model_id}
    if not args.skip_eviction:
        report["hybrid_cache_eviction_gate"] = run_hybrid_cache_eviction_gate(
            args.base_url, model_id
        )
    report["agent_gate_medium"] = run_multi_turn_agent_episodes(
        args.base_url, model_id, args.video_mp4, "medium"
    )
    report["agent_gate_xhigh"] = run_multi_turn_agent_episodes(
        args.base_url, model_id, args.video_mp4, "xhigh"
    )

    gate_ok = (
        report["agent_gate_medium"]["passed"] == report["agent_gate_medium"]["total"]
        and report["agent_gate_xhigh"]["passed"] == report["agent_gate_xhigh"]["total"]
    )
    if not args.skip_eviction:
        gate_ok = gate_ok and bool(report["hybrid_cache_eviction_gate"]["passed"])
    report["overall_gate_passed"] = gate_ok

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if not gate_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
