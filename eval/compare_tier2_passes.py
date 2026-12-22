#!/usr/bin/env python3
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
from pathlib import Path
from typing import Any


def exact_mcnemar_p(b: int, c: int) -> float:
    """Exact two-sided binomial McNemar p-value on discordant pairs n = b + c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Sum_{i=0}^{k} C(n, i) * 0.5^n * 2
    cdf = 0.0
    for i in range(k + 1):
        cdf += math.comb(n, i) * (0.5**n)
    return min(1.0, 2.0 * cdf)


def paired_diff_95ci(n: int, b: int, c: int) -> tuple[float, float]:
    """Agresti-Min (2005) Wald+2 interval for paired proportion difference (c - b) / n."""
    if n == 0:
        return (0.0, 0.0)
    # Agresti-Min (2005) pseudo-count adjustment (+0.5 to each of the 4 cells -> n+2)
    n_adj = n + 2.0
    p_c = (c + 0.5) / n_adj
    p_b = (b + 0.5) / n_adj
    center = p_c - p_b
    var = max(0.0, (p_c + p_b - center**2) / n_adj)
    se = math.sqrt(var)
    z = 1.959963984540054
    return (center - z * se, center + z * se)


def extract_primary_score(stem: str, val_dict: dict[str, Any]) -> float:
    if stem.startswith(("ifbench_", "ifeval_")):
        if (
            "prompt_level_strict" not in val_dict
            or val_dict["prompt_level_strict"] is None
        ):
            raise KeyError(f"Missing prompt_level_strict in {stem}: {val_dict}")
        return float(val_dict["prompt_level_strict"])
    for key in (
        "acc",
        "accuracy",
        "prompt_level_strict",
        "mrcr_score",
        "pass@1",
    ):
        if key in val_dict and val_dict[key] is not None:
            return float(val_dict[key])
    raise KeyError(f"Missing recognized primary score in {stem}: {val_dict}")


def load_evalscope_subdir(subdir: Path) -> dict[str, dict[str, dict[str, Any]]]:
    """Return {review_stem: {item_key: {score, all_metrics, target, pred, prompt, out_tok, reason_tok, time}}}."""
    out: dict[str, dict[str, dict[str, Any]]] = {}
    pred_map: dict[str, dict[str, dict[str, Any]]] = {}

    for p_file in sorted(
        glob.glob(str(subdir / "predictions" / "**" / "*.jsonl"), recursive=True)
    ):
        stem = Path(p_file).stem
        pm: dict[str, dict[str, Any]] = {}
        with open(p_file, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                idx = str(row.get("index"))
                mo = row.get("model_output") or {}
                usage = mo.get("usage") or {}
                pm[idx] = {
                    "input_tokens": usage.get("input_tokens") or 0,
                    "output_tokens": usage.get("output_tokens") or 0,
                    "reasoning_tokens": usage.get("reasoning_tokens") or 0,
                    "time_s": mo.get("time") or 0.0,
                }
        pred_map[stem] = pm

    for r_file in sorted(
        glob.glob(str(subdir / "reviews" / "**" / "*.jsonl"), recursive=True)
    ):
        stem = Path(r_file).stem
        items: dict[str, dict[str, Any]] = {}
        pm = pred_map.get(stem, {})
        with open(r_file, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                idx = str(row.get("index"))
                if idx in items:
                    raise ValueError(f"Duplicate review index `{idx}` in {r_file}")
                sc_obj = (row.get("sample_score") or {}).get("score") or {}
                sc_meta = sc_obj.get("metadata") or {}
                if isinstance(sc_meta, dict) and sc_meta.get("infra_error"):
                    raise RuntimeError(
                        f"Judge infrastructure error in {r_file} idx={idx}: {sc_meta}"
                    )
                val_dict = sc_obj.get("value") or {}
                score = extract_primary_score(stem, val_dict)
                msgs = row.get("messages") or []
                user_queries = [
                    str(m.get("content", ""))
                    for m in msgs
                    if isinstance(m, dict) and m.get("role") == "user"
                ]
                full_user_prompt = "\n\n".join(user_queries)
                u_info = pm.get(idx, {})
                items[idx] = {
                    "index": idx,
                    "score": score,
                    "metrics": val_dict,
                    "target": row.get("target"),
                    "prediction": str(sc_obj.get("prediction", "")),
                    "explanation": str(sc_obj.get("explanation", "")),
                    "review_file": str(r_file),
                    "prompt_preview": full_user_prompt[:1200],
                    "full_user_prompt": full_user_prompt[:8000],
                    "prompt_sha256": hashlib.sha256(
                        full_user_prompt.encode("utf-8")
                    ).hexdigest(),
                    "output_tokens": u_info.get("output_tokens", 0),
                    "reasoning_tokens": u_info.get("reasoning_tokens", 0),
                }
        out[stem] = items
    return out


def compare_item_maps(
    label: str,
    effort: str,
    base_items: dict[str, dict[str, Any]],
    cand_items: dict[str, dict[str, Any]],
    is_binary: bool = True,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if set(base_items.keys()) != set(cand_items.keys()):
        only_b = sorted(set(base_items.keys()) - set(cand_items.keys()))[:5]
        only_c = sorted(set(cand_items.keys()) - set(base_items.keys()))[:5]
        raise ValueError(
            f"Unpaired sample IDs in `{label}` ({effort}): base={len(base_items)}, cand={len(cand_items)}, "
            f"only_base={only_b}, only_cand={only_c}"
        )
    common_keys = sorted(base_items.keys(), key=lambda x: (len(x), x))
    n = len(common_keys)
    base_sum = 0.0
    cand_sum = 0.0
    b = 0  # base=1, cand=0
    c = 0  # base=0, cand=1
    both_1 = 0
    both_0 = 0
    discordant: list[dict[str, Any]] = []

    base_out_tok = 0
    cand_out_tok = 0
    base_reason_tok = 0
    cand_reason_tok = 0

    for k in common_keys:
        bi = base_items[k]
        ci = cand_items[k]
        b_sha = bi.get("prompt_sha256")
        c_sha = ci.get("prompt_sha256")
        if b_sha and c_sha and b_sha != c_sha:
            raise ValueError(
                f"Mismatched user prompt in `{label}` ({effort}) idx={k}: "
                f"base_sha={b_sha[:12]} vs cand_sha={c_sha[:12]}"
            )
        bs = float(bi["score"])
        cs = float(ci["score"])
        base_sum += bs
        cand_sum += cs
        base_out_tok += int(bi.get("output_tokens", 0))
        cand_out_tok += int(ci.get("output_tokens", 0))
        base_reason_tok += int(bi.get("reasoning_tokens", 0))
        cand_reason_tok += int(ci.get("reasoning_tokens", 0))

        if is_binary:
            if bs not in (0.0, 1.0) or cs not in (0.0, 1.0):
                raise ValueError(
                    f"Non-binary score in `{label}` idx={k}: base={bs}, cand={cs}"
                )
            b_ok = 1 if bs >= 0.999 else 0
            c_ok = 1 if cs >= 0.999 else 0
            if b_ok == 1 and c_ok == 1:
                both_1 += 1
            elif b_ok == 0 and c_ok == 0:
                both_0 += 1
            elif b_ok == 1 and c_ok == 0:
                b += 1
                discordant.append(
                    {
                        "suite": label,
                        "effort": effort,
                        "index": k,
                        "direction": "base_only_correct",
                        "target": bi.get("target"),
                        "base_metrics": bi.get("metrics"),
                        "cand_metrics": ci.get("metrics"),
                        "base_explanation": bi.get("explanation", ""),
                        "cand_explanation": ci.get("explanation", ""),
                        "base_review_file": bi.get("review_file", ""),
                        "cand_review_file": ci.get("review_file", ""),
                        "full_user_prompt": bi.get("full_user_prompt", ""),
                        "base_prediction": bi.get("prediction", "")[-2500:],
                        "cand_prediction": ci.get("prediction", "")[-2500:],
                    }
                )
            else:
                c += 1
                discordant.append(
                    {
                        "suite": label,
                        "effort": effort,
                        "index": k,
                        "direction": "cand_only_correct",
                        "target": bi.get("target"),
                        "base_metrics": bi.get("metrics"),
                        "cand_metrics": ci.get("metrics"),
                        "base_explanation": bi.get("explanation", ""),
                        "cand_explanation": ci.get("explanation", ""),
                        "base_review_file": bi.get("review_file", ""),
                        "cand_review_file": ci.get("review_file", ""),
                        "full_user_prompt": bi.get("full_user_prompt", ""),
                        "base_prediction": bi.get("prediction", "")[-2500:],
                        "cand_prediction": ci.get("prediction", "")[-2500:],
                    }
                )
        else:
            if abs(bs - cs) >= 0.20:
                discordant.append(
                    {
                        "suite": label,
                        "effort": effort,
                        "index": k,
                        "direction": f"score_shift_{bs:.3f}_to_{cs:.3f}",
                        "target": bi.get("target"),
                        "prompt_preview": bi.get("prompt_preview", ""),
                        "base_pred_tail": bi.get("prediction", "")[-400:],
                        "cand_pred_tail": ci.get("prediction", "")[-400:],
                    }
                )

    p_val = exact_mcnemar_p(b, c) if is_binary else None
    ci_lo, ci_hi = paired_diff_95ci(n, b, c) if is_binary else (0.0, 0.0)
    summary: dict[str, Any] = {
        "suite": label,
        "effort": effort,
        "n": n,
        "is_binary": is_binary,
        "base_hits_or_sum": round(base_sum, 3),
        "cand_hits_or_sum": round(cand_sum, 3),
        "base_pct": round(100.0 * base_sum / max(1, n), 2),
        "cand_pct": round(100.0 * cand_sum / max(1, n), 2),
        "delta_pp": round(100.0 * (cand_sum - base_sum) / max(1, n), 2),
        "both_correct": both_1 if is_binary else None,
        "both_wrong": both_0 if is_binary else None,
        "base_only_correct": b if is_binary else None,
        "cand_only_correct": c if is_binary else None,
        "mcnemar_p": round(p_val, 4) if p_val is not None else None,
        "diff_95ci_pp": [round(100.0 * ci_lo, 2), round(100.0 * ci_hi, 2)]
        if is_binary
        else None,
        "base_avg_out_tok": round(base_out_tok / max(1, n), 1),
        "cand_avg_out_tok": round(cand_out_tok / max(1, n), 1),
        "base_avg_reason_tok": round(base_reason_tok / max(1, n), 1),
        "cand_avg_reason_tok": round(cand_reason_tok / max(1, n), 1),
    }
    return (summary, discordant)


def load_custom_jsonl(
    path: Path, score_key: str, pred_key: str
) -> dict[str, dict[str, Any]]:
    items: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return items
    for line in path.read_text(encoding="utf-8").split("\n"):
        if not line.strip():
            continue
        row = json.loads(line)
        idx = str(row["id"])
        usage = row.get("usage") or {}
        items[idx] = {
            "index": idx,
            "score": float(row.get(score_key, 0.0)),
            "target": row.get("expected"),
            "prediction": str(row.get(pred_key, "")),
            "prompt_preview": f"{row.get('task', 'video')} ({row.get('length_tag', 'mp4')})",
            "output_tokens": row.get("completion_tokens")
            or usage.get("completion_tokens", 0),
            "reasoning_tokens": 0,
        }
    return items


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--base-dir", type=Path, required=True, help="Intel lossless pass dir"
    )
    parser.add_argument(
        "--cand-dir", type=Path, required=True, help="Attn8+MTPW4 pass dir"
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    es_groups = [
        ("es_aime_xhigh", "xhigh"),
        ("es_aime_medium", "medium"),
        ("es_gpqa_lcb_xhigh", "xhigh"),
        ("es_gpqa_lcb_medium", "medium"),
        ("es_if_xhigh", "xhigh"),
        ("es_if_medium", "medium"),
        ("es_bfcl_xhigh", "xhigh"),
        ("es_bfcl_medium", "medium"),
        ("es_longbench_v2_xhigh", "xhigh"),
        ("es_mathvision_xhigh", "xhigh"),
        ("es_realworldqa_xhigh", "xhigh"),
    ]

    all_summaries: list[dict[str, Any]] = []
    all_discordant: list[dict[str, Any]] = []

    # Aggregate macro groups too (e.g. AIME 25+26 combined, BFCL v4 combined, MathVision all 5 levels combined)
    for g_dir, effort in es_groups:
        b_map = load_evalscope_subdir(args.base_dir / g_dir)
        c_map = load_evalscope_subdir(args.cand_dir / g_dir)
        if (b_map or c_map) and set(b_map.keys()) != set(c_map.keys()):
            raise ValueError(
                f"Mismatched stems in `{g_dir}`: base={sorted(b_map)}, cand={sorted(c_map)}"
            )

        # Group multi-subset benchmarks cleanly AND report individual subsets
        macro_buckets: dict[str, tuple[dict[str, Any], dict[str, Any], bool]] = {}
        for stem in sorted(set(b_map.keys()) & set(c_map.keys())):
            is_bin = "mrcr" not in stem
            summ, disc = compare_item_maps(
                stem, effort, b_map[stem], c_map[stem], is_binary=is_bin
            )
            all_summaries.append(summ)
            all_discordant.extend(disc)

            if stem.startswith("bfcl_v4_live_"):
                # Report BOTH 56-item active tool-call aggregate AND 76-item pooled aggregate (P2-2)
                p76_b, p76_c, _ = macro_buckets.setdefault(
                    f"POOLED_BFCL_V4_LIVE_ALL_76_{effort}", ({}, {}, is_bin)
                )
                for ik, iv in b_map[stem].items():
                    p76_b[f"{stem}::{ik}"] = iv
                for ik, iv in c_map[stem].items():
                    p76_c[f"{stem}::{ik}"] = iv
                m_key = (
                    f"POOLED_BFCL_V4_LIVE_TOOLCALL_56_{effort}"
                    if "irrelevance" not in stem
                    else ""
                )
            elif stem.startswith("math_vision_"):
                m_key = f"POOLED_MATHVISION_ALL5LEVELS_{effort}"
            else:
                m_key = ""

            if m_key:
                mb, mc, _ = macro_buckets.setdefault(m_key, ({}, {}, is_bin))
                for ik, iv in b_map[stem].items():
                    mb[f"{stem}::{ik}"] = iv
                for ik, iv in c_map[stem].items():
                    mc[f"{stem}::{ik}"] = iv

        for m_key, (mb, mc, is_bin) in sorted(macro_buckets.items()):
            msumm, _ = compare_item_maps(m_key, effort, mb, mc, is_binary=is_bin)
            all_summaries.append(msumm)

    # Custom RULER 36 & Video 4
    b_ruler = load_custom_jsonl(
        args.base_dir / "ruler_36_xhigh.jsonl", "strict_exact", "content"
    )
    c_ruler = load_custom_jsonl(
        args.cand_dir / "ruler_36_xhigh.jsonl", "strict_exact", "content"
    )
    if b_ruler and c_ruler:
        rsumm, rdisc = compare_item_maps(
            "ruler_32k_64k_112k_strict", "xhigh", b_ruler, c_ruler, True
        )
        all_summaries.append(rsumm)
        all_discordant.extend(rdisc)

    b_vid = load_custom_jsonl(
        args.base_dir / "video_temporal_xhigh.jsonl", "correct", "content"
    )
    c_vid = load_custom_jsonl(
        args.cand_dir / "video_temporal_xhigh.jsonl", "correct", "content"
    )
    if b_vid and c_vid:
        vsumm, vdisc = compare_item_maps(
            "video_mp4_temporal", "xhigh", b_vid, c_vid, True
        )
        all_summaries.append(vsumm)
        all_discordant.extend(vdisc)

    report = {
        "base_dir": str(args.base_dir),
        "cand_dir": str(args.cand_dir),
        "summaries": all_summaries,
        "num_discordant_items": len(all_discordant),
    }
    (args.out_dir / "paired_comparison_summary.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    with (args.out_dir / "discordant_items.jsonl").open("w", encoding="utf-8") as f:
        for d in all_discordant:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
