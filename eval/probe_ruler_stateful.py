#!/usr/bin/env python3
# `cwe_freq` (Zipfian marker frequency counting across 0%..100% depth) specifically stresses the 36
# GatedDeltaNet recurrent states, whereas `niah_multivalue` can be solved by the 12 sparse QSA layers alone.
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import random
import re
import time
from pathlib import Path
from typing import Any

import httpx
from datasets import load_dataset

# Approximate chars per token in English WikiText-103 prose is ~4.35 chars/token.
# We calibrate target char budgets so tokenized prompts land cleanly at ~32K, ~64K, and ~112K tokens
# (leaving >=18,000 tokens headroom inside 131,072 max_model_len for thinking + final answer).
LENGTH_CONFIGS: list[tuple[str, int]] = [
    ("32k", 138000),
    ("64k", 276000),
    ("112k", 482000),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def insert_at_depths(haystack: str, statements: list[tuple[float, str]]) -> str:
    """Insert (depth_fraction, sentence) pairs at nearest sentence boundaries."""
    paragraphs = haystack.split("\n")
    n_para = len(paragraphs)
    inserts_by_idx: dict[int, list[str]] = {}
    for frac, stmt in sorted(statements, key=lambda x: x[0]):
        idx = min(n_para - 1, max(0, int(frac * n_para)))
        inserts_by_idx.setdefault(idx, []).append(stmt)
    out: list[str] = []
    for idx, p in enumerate(paragraphs):
        out.append(p)
        if idx in inserts_by_idx:
            out.extend(inserts_by_idx[idx])
    return "\n".join(out)


def build_niah_multivalue(
    haystack: str, rng: random.Random, item_id: str, len_tag: str
) -> dict[str, Any]:
    keys = [f"registry-key-{rng.randint(1000, 9999)}" for _ in range(13)]
    target_key = keys[0]
    target_vals = [str(rng.randint(1000000, 9999999)) for _ in range(4)]
    target_depths = [0.08, 0.36, 0.64, 0.92]

    stmts: list[tuple[float, str]] = []
    for d, v in zip(target_depths, target_vals, strict=True):
        stmts.append((d, f"One of the special magic numbers for {target_key} is: {v}."))
    for dk in keys[1:]:
        for _ in range(2):
            d = rng.uniform(0.03, 0.97)
            dv = str(rng.randint(1000000, 9999999))
            stmts.append((d, f"One of the special magic numbers for {dk} is: {dv}."))

    ctx = insert_at_depths(haystack, stmts)
    prompt = (
        "Read the long document below carefully and find all special magic numbers associated with "
        f"the exact key `{target_key}`.\n\n"
        f"<document>\n{ctx}\n</document>\n\n"
        f"What are all 4 special magic numbers for `{target_key}`? "
        "End your response with `FINAL_ANSWERS: v1, v2, v3, v4` listing only the 4 seven-digit integers."
    )
    return {
        "id": item_id,
        "task": "niah_multivalue",
        "length_tag": len_tag,
        "prompt": prompt,
        "expected": target_vals,
    }


def build_vt_5hop(
    haystack: str, rng: random.Random, item_id: str, len_tag: str
) -> dict[str, Any]:
    # 5 chains (2 target values, 3 distractor values), each with 6 variables (root + 5 hops)
    all_vars: list[str] = []
    while len(all_vars) < 30:
        cand = "".join(rng.choices("ABCDEFGHJKLMNPQRSTUVWXYZ", k=5))
        if cand not in all_vars:
            all_vars.append(cand)

    chains: list[tuple[int, list[str]]] = []
    stmts: list[tuple[float, str]] = []
    for c_idx in range(5):
        root_val = rng.randint(10000, 99999)
        c_vars = all_vars[c_idx * 6 : (c_idx + 1) * 6]
        chains.append((root_val, c_vars))
        depths = [0.06 + 0.17 * h + rng.uniform(-0.02, 0.02) for h in range(6)]
        stmts.append((depths[0], f"VARIABLE_BINDING: VAR {c_vars[0]} = {root_val}."))
        for h in range(1, 6):
            stmts.append(
                (depths[h], f"VARIABLE_BINDING: VAR {c_vars[h]} = VAR {c_vars[h - 1]}.")
            )

    target_root, target_chain = chains[0]
    ctx = insert_at_depths(haystack, stmts)
    prompt = (
        "Track the `VARIABLE_BINDING` assignments scattered throughout the document below.\n\n"
        f"<document>\n{ctx}\n</document>\n\n"
        f"Find ALL variable names (including the initial variable and every variable directly or transitively "
        f"assigned to it) whose resolved integer value equals `{target_root}`.\n"
        "End your response with `FINAL_VARS: V1, V2, V3, V4, V5, V6` listing the exact 6 five-letter variable names."
    )
    return {
        "id": item_id,
        "task": "vt_5hop",
        "length_tag": len_tag,
        "prompt": prompt,
        "expected": sorted(target_chain),
    }


def build_cwe_freq(
    haystack: str, rng: random.Random, item_id: str, len_tag: str
) -> dict[str, Any]:
    codes: list[str] = []
    while len(codes) < 15:
        c = f"TAG-{rng.choice('ABCDEFGHJKLMNPQRSTUVWXYZ')}{rng.randint(100, 999)}"
        if c not in codes:
            codes.append(c)

    top3 = codes[:3]
    top_counts = [22, 19, 16]
    distractor_counts = [rng.randint(4, 7) for _ in range(12)]

    stmts: list[tuple[float, str]] = []
    for code, cnt in zip(top3, top_counts, strict=True):
        for k in range(cnt):
            frac = min(0.98, max(0.02, (k + 0.5) / cnt + rng.uniform(-0.015, 0.015)))
            stmts.append((frac, f"[AUDIT_MARKER: {code}]"))
    for code, cnt in zip(codes[3:], distractor_counts, strict=True):
        for _ in range(cnt):
            stmts.append((rng.uniform(0.02, 0.98), f"[AUDIT_MARKER: {code}]"))

    ctx = insert_at_depths(haystack, stmts)
    prompt = (
        "Throughout the document below, markers formatted as `[AUDIT_MARKER: TAG-XNNN]` appear repeatedly.\n\n"
        f"<document>\n{ctx}\n</document>\n\n"
        "Identify the TOP 3 most frequently occurring `TAG-XNNN` marker codes across the entire document. "
        "End your response with `FINAL_TOP3: TAG-..., TAG-..., TAG-...`."
    )
    return {
        "id": item_id,
        "task": "cwe_freq",
        "length_tag": len_tag,
        "prompt": prompt,
        "expected": sorted(top3),
    }


def prepare_dataset(out_path: Path, seeds_per_cell: int = 4) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wt103 = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
    lines = [row["text"].strip() for row in wt103 if len(row["text"].strip()) >= 60]
    pool_text = "\n".join(lines)
    while len(pool_text) < 2500000:
        pool_text = pool_text + "\n" + pool_text

    rng = random.Random(20261219)
    items: list[dict[str, Any]] = []
    offset = 0
    for len_tag, char_budget in LENGTH_CONFIGS:
        for s_idx in range(seeds_per_cell):
            for builder, t_name in [
                (build_niah_multivalue, "niah_multivalue"),
                (build_vt_5hop, "vt_5hop"),
                (build_cwe_freq, "cwe_freq"),
            ]:
                if offset + char_budget >= len(pool_text):
                    offset = 0
                haystack = pool_text[offset : offset + char_budget]
                offset += 97000
                item_id = f"ruler_{len_tag}_{t_name}_s{s_idx}"
                items.append(builder(haystack, rng, item_id, len_tag))

    with out_path.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")

    meta = {
        "dataset_path": str(out_path),
        "sha256": sha256_file(out_path),
        "num_items": len(items),
        "lengths": [x[0] for x in LENGTH_CONFIGS],
        "tasks": ["niah_multivalue", "vt_5hop", "cwe_freq"],
        "seeds_per_cell": seeds_per_cell,
    }
    out_path.with_suffix(".meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(meta, indent=2, ensure_ascii=False))


def score_item(item: dict[str, Any], content: str) -> tuple[float, int, list[str]]:
    """Return (fractional_recall, strict_exact_0_or_1, extracted_tokens).

    Strict scoring (P1-12 fix): uses the LAST explicit `FINAL_*:` marker line, enforces exact
    list cardinality (no duplicate padding or extra guesses), and requires exact set equality.
    """
    expected: list[str] = [str(x) for x in item["expected"]]
    task = item["task"]
    tail = content[-2400:] if content else ""
    if task == "niah_multivalue":
        matches = list(
            re.finditer(
                r"FINAL_ANSWERS[*`\s]*:[*`\s]*([^\n]+)", tail, flags=re.IGNORECASE
            )
        )
        tok_pat = r"\b\d{7}\b"
    elif task == "vt_5hop":
        matches = list(
            re.finditer(r"FINAL_VARS[*`\s]*:[*`\s]*([^\n]+)", tail, flags=re.IGNORECASE)
        )
        tok_pat = r"\b[A-Z]{5}\b"
    elif task == "cwe_freq":
        matches = list(
            re.finditer(r"FINAL_TOP3[*`\s]*:[*`\s]*([^\n]+)", tail, flags=re.IGNORECASE)
        )
        tok_pat = r"TAG-[A-Z]\d{3}"
    else:
        raise ValueError(f"Unknown task: {task}")

    if matches:
        marker_zone = matches[-1].group(1)
        raw_list = [t for t in re.findall(tok_pat, marker_zone) if t != "FINAL"]
        found = set(raw_list)
        strict = 1 if (len(raw_list) == len(expected) and found == set(expected)) else 0
    else:
        raw_list = [t for t in re.findall(tok_pat, tail) if t != "FINAL"]
        found = set(raw_list)
        strict = 0

    hits = sum(1 for x in expected if x in found)
    frac = hits / len(expected)
    return (frac, strict, sorted(found))


async def eval_dataset(
    dataset_path: Path,
    out_jsonl: Path,
    base_url: str,
    effort: str,
    concurrency: int = 2,
    seed_nontruncated_from: Path | None = None,
) -> None:
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    items = [
        json.loads(line)
        for line in dataset_path.read_text(encoding="utf-8").split("\n")
        if line.strip()
    ]
    item_by_id = {str(it["id"]): it for it in items}
    cached_by_id: dict[str, dict[str, Any]] = {}
    if seed_nontruncated_from is not None and seed_nontruncated_from.exists():
        for line in seed_nontruncated_from.read_text(encoding="utf-8").split("\n"):
            if not line.strip():
                continue
            prev = json.loads(line)
            pid = str(prev.get("id", ""))
            if (
                pid in item_by_id
                and prev.get("expected") == item_by_id[pid]["expected"]
                and prev.get("finish_reason") == "stop"
                and not prev.get("error")
            ):
                frac, strict, found = score_item(
                    item_by_id[pid], str(prev.get("content") or "")
                )
                prev_copy = dict(prev)
                prev_copy["recall"] = frac
                prev_copy["strict_exact"] = strict
                prev_copy["extracted"] = found
                prev_copy["topup_resampled"] = False
                cached_by_id[pid] = prev_copy

    async with httpx.AsyncClient(
        base_url=base_url.rstrip("/"), timeout=7200.0
    ) as client:
        m_resp = await client.get("/models")
        model_id = m_resp.json()["data"][0]["id"]
        sem = asyncio.Semaphore(concurrency)
        results: list[dict[str, Any]] = []

        async def run_one(idx: int, item: dict[str, Any]) -> dict[str, Any]:
            if str(item["id"]) in cached_by_id:
                return cached_by_id[str(item["id"])]
            async with sem:
                t0 = time.time()
                last_err = ""
                for attempt in range(3):
                    try:
                        resp = await client.post(
                            "/chat/completions",
                            json={
                                "model": model_id,
                                "messages": [
                                    {"role": "user", "content": item["prompt"]}
                                ],
                                "temperature": 1.0,
                                "top_p": 0.95,
                                "top_k": 20,
                                "min_p": 0.0,
                                "presence_penalty": 0.0,
                                "repetition_penalty": 1.0,
                                "reasoning_effort": effort,
                                "chat_template_kwargs": {
                                    "enable_thinking": True,
                                    "reasoning_effort": effort,
                                },
                            },
                        )
                        resp.raise_for_status()
                        payload = resp.json()
                        dt = time.time() - t0
                        ch = payload["choices"][0]
                        msg = ch["message"]
                        content = msg.get("content") or ""
                        reasoning = (
                            msg.get("reasoning") or msg.get("reasoning_content") or ""
                        )
                        usage = payload.get("usage", {})
                        frac, strict, found = score_item(item, content)
                        print(
                            f"[{idx + 1}/{len(items)}] {item['id']} ({effort}): "
                            f"strict={strict} recall={frac:.2f} "
                            f"ptok={usage.get('prompt_tokens')} ctok={usage.get('completion_tokens')} "
                            f"dt={dt:.1f}s",
                            flush=True,
                        )
                        return {
                            "id": item["id"],
                            "task": item["task"],
                            "length_tag": item["length_tag"],
                            "effort": effort,
                            "expected": item["expected"],
                            "extracted": found,
                            "recall": frac,
                            "strict_exact": strict,
                            "finish_reason": ch.get("finish_reason"),
                            "prompt_tokens": usage.get("prompt_tokens", 0),
                            "completion_tokens": usage.get("completion_tokens", 0),
                            "reasoning_chars": len(reasoning),
                            "elapsed_s": round(dt, 3),
                            "topup_resampled": bool(seed_nontruncated_from is not None),
                            "content": content,
                            "reasoning_tail": reasoning[-1500:],
                        }
                    except httpx.HTTPStatusError as exc:
                        last_err = f"HTTP {exc.response.status_code}: {exc.response.text[:300]}"
                        if 400 <= exc.response.status_code < 500:
                            break
                        await asyncio.sleep(2.0 * (attempt + 1))
                    except (httpx.HTTPError, OSError, ValueError, KeyError) as exc:
                        last_err = str(exc)
                        await asyncio.sleep(2.0 * (attempt + 1))
                raise RuntimeError(
                    f"RULER item `{item['id']}` failed with infrastructure/request error: {last_err}"
                )

        tasks = [run_one(i, it) for i, it in enumerate(items)]
        results = await asyncio.gather(*tasks)

    with out_jsonl.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    n = len(results)
    strict_hits = sum(r["strict_exact"] for r in results)
    avg_recall = sum(r["recall"] for r in results) / max(1, n)
    by_len: dict[str, Any] = {}
    for lt, _ in LENGTH_CONFIGS:
        sub = [r for r in results if r["length_tag"] == lt]
        if sub:
            by_len[lt] = {
                "n": len(sub),
                "strict_hits": sum(r["strict_exact"] for r in sub),
                "strict_pct": round(
                    100.0 * sum(r["strict_exact"] for r in sub) / len(sub), 2
                ),
                "recall_pct": round(
                    100.0 * sum(r["recall"] for r in sub) / len(sub), 2
                ),
                "avg_prompt_tokens": round(
                    sum(r.get("prompt_tokens", 0) for r in sub) / len(sub), 1
                ),
                "avg_comp_tokens": round(
                    sum(r.get("completion_tokens", 0) for r in sub) / len(sub), 1
                ),
            }
    by_task: dict[str, Any] = {}
    for tn in ("niah_multivalue", "vt_5hop", "cwe_freq"):
        sub = [r for r in results if r["task"] == tn]
        if sub:
            by_task[tn] = {
                "n": len(sub),
                "strict_hits": sum(r["strict_exact"] for r in sub),
                "strict_pct": round(
                    100.0 * sum(r["strict_exact"] for r in sub) / len(sub), 2
                ),
                "recall_pct": round(
                    100.0 * sum(r["recall"] for r in sub) / len(sub), 2
                ),
            }

    summary = {
        "effort": effort,
        "n": n,
        "strict_hits": strict_hits,
        "strict_pct": round(100.0 * strict_hits / max(1, n), 2),
        "recall_pct": round(100.0 * avg_recall, 2),
        "by_length": by_len,
        "by_task": by_task,
    }
    out_jsonl.with_suffix(".summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare")
    p_prep.add_argument("--out", type=Path, required=True)
    p_prep.add_argument("--seeds-per-cell", type=int, default=4)

    p_eval = sub.add_parser("eval")
    p_eval.add_argument("--dataset", type=Path, required=True)
    p_eval.add_argument("--out", type=Path, required=True)
    p_eval.add_argument("--base-url", type=str, default="http://172.28.0.1:6004/v1")
    p_eval.add_argument(
        "--effort", type=str, choices=["xhigh", "medium", "low"], default="xhigh"
    )
    p_eval.add_argument("--concurrency", type=int, default=2)

    args = parser.parse_args()
    if args.cmd == "prepare":
        prepare_dataset(args.out, args.seeds_per_cell)
    elif args.cmd == "eval":
        asyncio.run(
            eval_dataset(
                args.dataset, args.out, args.base_url, args.effort, args.concurrency
            )
        )


if __name__ == "__main__":
    main()
