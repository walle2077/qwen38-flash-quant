#!/usr/bin/env python3
# Stratifies teacher-forced NLL/KL up to 80K+ tokens because GatedDeltaNet recurrent state precision
# bugs (e.g., BF16 vs FP32 SSM state) stay invisible below 8K and manifest past 48K tokens.
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import httpx

DEPTH_BINS: list[tuple[str, int, int]] = [
    ("0_8k", 0, 8192),
    ("8k_24k", 8192, 24576),
    ("24k_48k", 24576, 49152),
    ("48k_80k_plus", 49152, 200000),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p)) / n + (z * z) / (4.0 * n * n))
    return (max(0.0, center - half), min(1.0, center + half))


def prepare_corpus(out_path: Path) -> None:
    from datasets import load_dataset

    out_path.parent.mkdir(parents=True, exist_ok=True)
    wt2 = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    full_wt2 = "\n".join(row["text"] for row in wt2 if row["text"].strip())

    # Split WikiText-2 test into ~9,000-char contiguous chunks (~2,000-2,300 tokens each)
    chunk_chars = 9000
    wt2_chunks: list[dict[str, Any]] = []
    for idx, start in enumerate(range(0, len(full_wt2), chunk_chars)):
        piece = full_wt2[start : start + chunk_chars].strip()
        if len(piece) >= 2000:
            wt2_chunks.append(
                {
                    "doc_id": f"wt2_test_{idx:02d}",
                    "suite": "wikitext2_test",
                    "text": piece,
                }
            )
        if len(wt2_chunks) >= 24:
            break

    # Build 2 independent ~68,000-76,000 token long documents from WikiText-103 test (~310,000 chars each)
    wt103 = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
    full_wt103 = "\n".join(row["text"] for row in wt103 if row["text"].strip())
    long_chars = 300000
    long_docs: list[dict[str, Any]] = []
    for idx in range(2):
        start = idx * long_chars
        piece = full_wt103[start : start + long_chars].strip()
        if len(piece) >= 200000:
            long_docs.append(
                {
                    "doc_id": f"wt103_long_{idx:02d}",
                    "suite": "longctx_wt103",
                    "text": piece,
                }
            )

    records = wt2_chunks + long_docs
    with out_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    digest = sha256_file(out_path)
    meta = {
        "corpus_path": str(out_path),
        "sha256": digest,
        "num_wt2_chunks": len(wt2_chunks),
        "num_long_docs": len(long_docs),
        "wt2_total_chars": sum(len(x["text"]) for x in wt2_chunks),
        "long_total_chars": sum(len(x["text"]) for x in long_docs),
    }
    meta_path = out_path.with_suffix(".meta.json")
    meta_path.write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(meta, indent=2, ensure_ascii=False))


def collect_logprobs(
    corpus_path: Path,
    out_gz_path: Path,
    base_url: str,
    top_k: int = 15,
) -> None:
    out_gz_path.parent.mkdir(parents=True, exist_ok=True)
    client = httpx.Client(
        base_url=base_url.rstrip("/"),
        timeout=900.0,
        limits=httpx.Limits(max_keepalive_connections=0, max_connections=8),
    )
    models = client.get("/models").json()
    model_id = models["data"][0]["id"]

    docs = [
        json.loads(line)
        for line in corpus_path.read_text(encoding="utf-8").split("\n")
        if line.strip()
    ]
    summary_rows: list[dict[str, Any]] = []
    t_start = time.time()

    with gzip.open(out_gz_path, "wt", encoding="utf-8", compresslevel=5) as gz:
        for i, doc in enumerate(docs, 1):
            t0 = time.time()
            resp: httpx.Response | None = None
            for attempt in range(3):
                try:
                    resp = client.post(
                        "/completions",
                        json={
                            "model": model_id,
                            "prompt": doc["text"],
                            "max_tokens": 1,
                            "temperature": 0.0,
                            "echo": True,
                            "logprobs": 1,
                            "prompt_logprobs": top_k,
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
            choice0 = payload["choices"][0]
            plp = choice0["prompt_logprobs"]
            echo_token_lps = choice0["logprobs"]["token_logprobs"]
            prompt_tokens = payload["usage"]["prompt_tokens"]

            # Extract compact per-position array:
            # position 0 is None (BOS / first token has no prior context).
            positions: list[dict[str, Any]] = []
            nll_sum = 0.0
            nll_cnt = 0
            for pos_idx, entry in enumerate(plp):
                if entry is None:
                    continue
                top1_tok = None
                obs_lp = (
                    float(echo_token_lps[pos_idx])
                    if pos_idx < len(echo_token_lps)
                    and echo_token_lps[pos_idx] is not None
                    else None
                )
                topk_map: dict[str, float] = {}
                for tok_id_str, info in entry.items():
                    lp = float(info["logprob"])
                    rk = int(info["rank"])
                    if rk <= top_k:
                        topk_map[tok_id_str] = round(lp, 6)
                    if rk == 1:
                        top1_tok = tok_id_str
                if obs_lp is not None:
                    nll_sum += -obs_lp
                    nll_cnt += 1
                positions.append(
                    {
                        "p": pos_idx,
                        "obs": round(obs_lp, 6) if obs_lp is not None else 0.0,
                        "t1": top1_tok,
                        "tk": topk_map,
                    }
                )

            doc_ppl = math.exp(nll_sum / max(1, nll_cnt))
            rec_out = {
                "doc_id": doc["doc_id"],
                "suite": doc["suite"],
                "model_id": model_id,
                "prompt_tokens": prompt_tokens,
                "evaluated_tokens": nll_cnt,
                "nll_sum": nll_sum,
                "ppl": doc_ppl,
                "elapsed_s": round(dt, 3),
                "positions": positions,
            }
            gz.write(json.dumps(rec_out, separators=(",", ":")) + "\n")
            row_info = {
                "doc_id": doc["doc_id"],
                "suite": doc["suite"],
                "prompt_tokens": prompt_tokens,
                "evaluated_tokens": nll_cnt,
                "ppl": round(doc_ppl, 5),
                "elapsed_s": round(dt, 2),
            }
            summary_rows.append(row_info)
            print(
                f"[{i}/{len(docs)}] {doc['doc_id']} ({doc['suite']}): "
                f"tokens={nll_cnt} ppl={doc_ppl:.4f} dt={dt:.2f}s",
                flush=True,
            )

    total_dt = time.time() - t_start
    suite_stats: dict[str, dict[str, float]] = {}
    for s_name in ("wikitext2_test", "longctx_wt103"):
        n_tok = sum(r["evaluated_tokens"] for r in summary_rows if r["suite"] == s_name)
        # Re-read nll_sum from summary
        suite_stats[s_name] = {"evaluated_tokens": n_tok}

    meta_out = {
        "out_gz_path": str(out_gz_path),
        "sha256": sha256_file(out_gz_path),
        "total_elapsed_s": round(total_dt, 2),
        "docs": summary_rows,
    }
    out_gz_path.with_suffix(".summary.json").write_text(
        json.dumps(meta_out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"DONE collect -> {out_gz_path} in {total_dt:.1f}s")


def compute_position_kld(
    base_tk: dict[str, float],
    cand_tk: dict[str, float],
    eps: float = 1e-7,
) -> tuple[float, float]:
    """Return (KL(P_base || P_cand) in nats, JS(P_base, P_cand) in nats) over union + residual tail."""
    union_keys = set(base_tk.keys()) | set(cand_tk.keys())
    p_vals: dict[str, float] = {}
    q_vals: dict[str, float] = {}
    for k in union_keys:
        p_vals[k] = math.exp(base_tk[k]) if k in base_tk else eps
        q_vals[k] = math.exp(cand_tk[k]) if k in cand_tk else eps

    p_sum = sum(p_vals.values())
    q_sum = sum(q_vals.values())
    p_tail = max(eps, 1.0 - p_sum) if p_sum < 1.0 else eps
    q_tail = max(eps, 1.0 - q_sum) if q_sum < 1.0 else eps
    p_vals["__TAIL__"] = p_tail
    q_vals["__TAIL__"] = q_tail

    # Normalize cleanly to valid probability simplexes
    p_tot = sum(p_vals.values())
    q_tot = sum(q_vals.values())
    kl = 0.0
    js = 0.0
    for k, p_raw in p_vals.items():
        pk = p_raw / p_tot
        qk = q_vals[k] / q_tot
        mk = 0.5 * (pk + qk)
        kl += pk * math.log(pk / qk)
        js += 0.5 * (pk * math.log(pk / mk) + qk * math.log(qk / mk))
    return (max(0.0, kl), max(0.0, js))


def compute_intersection_kl_lower_bound(
    base_tk: dict[str, float],
    cand_tk: dict[str, float],
    eps: float = 1e-12,
) -> float:
    """Strict information-theoretic lower bound D_coarse <= D_KL(P_full || Q_full) via data-processing inequality."""
    common_keys = set(base_tk.keys()) & set(cand_tk.keys())
    p_sum = 0.0
    q_sum = 0.0
    kl = 0.0
    for k in common_keys:
        pk = math.exp(base_tk[k])
        qk = math.exp(cand_tk[k])
        p_sum += pk
        q_sum += qk
        if pk > 0.0 and qk > 0.0:
            kl += pk * math.log(pk / qk)
    p_tail = max(eps, 1.0 - p_sum)
    q_tail = max(eps, 1.0 - q_sum)
    kl += p_tail * math.log(p_tail / q_tail)
    return max(0.0, kl)


def summarize_bucket(
    kls: list[float],
    kl_lbs: list[float],
    jss: list[float],
    flips: int,
    n_tok: int,
    base_nll: float,
    cand_nll: float,
) -> dict[str, Any]:
    if n_tok == 0:
        return {"n_tokens": 0}
    kls_sorted = sorted(kls)
    lbs_sorted = sorted(kl_lbs)
    n = len(kls_sorted)
    mean_kl = sum(kls_sorted) / n
    mean_lb = sum(lbs_sorted) / n
    mean_js = sum(jss) / n
    p50 = kls_sorted[n // 2]
    p95 = kls_sorted[min(n - 1, int(0.95 * n))]
    p99 = kls_sorted[min(n - 1, int(0.99 * n))]
    lb_p50 = lbs_sorted[n // 2]
    lb_p99 = lbs_sorted[min(n - 1, int(0.99 * n))]
    lo, hi = wilson_ci(flips, n_tok)
    base_ppl = math.exp(base_nll / n_tok)
    cand_ppl = math.exp(cand_nll / n_tok)
    return {
        "n_tokens": n_tok,
        "base_ppl": round(base_ppl, 5),
        "cand_ppl": round(cand_ppl, 5),
        "delta_ppl": round(cand_ppl - base_ppl, 5),
        "rel_ppl_pct": round(100.0 * (cand_ppl - base_ppl) / base_ppl, 4),
        "kl_mean_nats": round(mean_kl, 6),
        "kl_mean_bits": round(mean_kl / math.log(2.0), 6),
        "kl_median_nats": round(p50, 6),
        "kl_p95_nats": round(p95, 6),
        "kl_p99_nats": round(p99, 6),
        "kl_lower_bound_mean_nats": round(mean_lb, 6),
        "kl_lower_bound_median_nats": round(lb_p50, 6),
        "kl_lower_bound_p99_nats": round(lb_p99, 6),
        "js_mean_nats": round(mean_js, 6),
        "top1_flips": flips,
        "top1_flip_rate_pct": round(100.0 * flips / n_tok, 4),
        "top1_agreement_pct": round(100.0 * (n_tok - flips) / n_tok, 4),
        "top1_flip_wilson95_pct": [round(100.0 * lo, 4), round(100.0 * hi, 4)],
    }


def compare_logprobs(base_gz: Path, cand_gz: Path, out_json: Path) -> None:
    buckets: dict[str, dict[str, Any]] = {}
    for key in ["all", "wikitext2_test", "longctx_wt103"] + [
        f"longctx_depth_{b[0]}" for b in DEPTH_BINS
    ]:
        buckets[key] = {
            "kls": [],
            "kl_lbs": [],
            "jss": [],
            "flips": 0,
            "n_tok": 0,
            "base_nll": 0.0,
            "cand_nll": 0.0,
        }

    with (
        gzip.open(base_gz, "rt", encoding="utf-8") as fb,
        gzip.open(cand_gz, "rt", encoding="utf-8") as fc,
    ):
        for lb, lc in zip(fb, fc, strict=True):
            db = json.loads(lb)
            dc = json.loads(lc)
            if db["doc_id"] != dc["doc_id"]:
                raise ValueError(f"Mismatched doc_id: {db['doc_id']} vs {dc['doc_id']}")
            pos_b = db["positions"]
            pos_c = dc["positions"]
            if len(pos_b) != len(pos_c):
                raise ValueError(
                    f"Token length mismatch on {db['doc_id']}: {len(pos_b)} vs {len(pos_c)}"
                )
            suite = db["suite"]
            for pb, pc in zip(pos_b, pos_c, strict=True):
                if pb["p"] != pc["p"]:
                    raise ValueError(
                        f"Position mismatch on {db['doc_id']}: {pb['p']} vs {pc['p']}"
                    )
                kl, js = compute_position_kld(pb["tk"], pc["tk"])
                kl_lb = compute_intersection_kl_lower_bound(pb["tk"], pc["tk"])
                flip = 1 if pb["t1"] != pc["t1"] else 0
                b_nll = -float(pb["obs"])
                c_nll = -float(pc["obs"])

                target_keys = ["all", suite]
                if suite == "longctx_wt103":
                    p_idx = int(pb["p"])
                    for b_name, lo, hi in DEPTH_BINS:
                        if lo <= p_idx < hi:
                            target_keys.append(f"longctx_depth_{b_name}")
                            break

                for tk_name in target_keys:
                    bk = buckets[tk_name]
                    bk["kls"].append(kl)
                    bk["kl_lbs"].append(kl_lb)
                    bk["jss"].append(js)
                    bk["flips"] += flip
                    bk["n_tok"] += 1
                    bk["base_nll"] += b_nll
                    bk["cand_nll"] += c_nll

    report = {
        "base_file": str(base_gz),
        "cand_file": str(cand_gz),
        "results": {
            k: summarize_bucket(
                v["kls"],
                v["kl_lbs"],
                v["jss"],
                v["flips"],
                v["n_tok"],
                v["base_nll"],
                v["cand_nll"],
            )
            for k, v in buckets.items()
        },
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare")
    p_prep.add_argument("--out", type=Path, required=True)

    p_col = sub.add_parser("collect")
    p_col.add_argument("--corpus", type=Path, required=True)
    p_col.add_argument("--out", type=Path, required=True)
    p_col.add_argument("--base-url", type=str, default="http://127.0.0.1:8000/v1")
    p_col.add_argument("--top-k", type=int, default=15)

    p_cmp = sub.add_parser("compare")
    p_cmp.add_argument("--base", type=Path, required=True)
    p_cmp.add_argument("--cand", type=Path, required=True)
    p_cmp.add_argument("--out", type=Path, required=True)

    args = parser.parse_args()
    if args.cmd == "prepare":
        prepare_corpus(args.out)
    elif args.cmd == "collect":
        collect_logprobs(args.corpus, args.out, args.base_url, args.top_k)
    elif args.cmd == "compare":
        compare_logprobs(args.base, args.cand, args.out)


if __name__ == "__main__":
    main()
