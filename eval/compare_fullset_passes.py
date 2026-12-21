#!/usr/bin/env python3
# Top-up delta telemetry (`telemetry_topup_delta.json`) covers only re-evaluated truncated items;
# dividing it by full-set solved counts understates energy per solved item, so it stays isolated
# from `telemetry_fine_diff.json` / `telemetry_original_full.json`.
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from compare_tier2_passes import (
    compare_item_maps,
    load_evalscope_subdir,
)

EXPECTED_STAGE_STEMS: list[tuple[str, tuple[str, ...], int]] = [
    ("es_aime_full_xhigh", ("aime25_default", "aime26_default"), 60),
    ("es_ifbench_full_xhigh", ("ifbench_default",), 300),
    ("es_gpqa_lcb_full_xhigh", ("gpqa_diamond_default", "live_code_bench_v6"), 373),
    ("es_realworldqa_full_xhigh", ("real_world_qa_default",), 765),
    (
        "es_mathvision_testmini304_xhigh",
        (
            "math_vision_level 1",
            "math_vision_level 2",
            "math_vision_level 3",
            "math_vision_level 4",
            "math_vision_level 5",
        ),
        304,
    ),
    ("es_ifeval_full_xhigh", ("ifeval_default",), 541),
]


def wilson_95ci_pct(hits: float, n: int) -> tuple[float, float]:
    """Wilson score 95% confidence interval (in %) for binomial proportion hits / n."""
    if n <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    z2 = z * z
    p = max(0.0, min(1.0, hits / n))
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) / n) + (z2 / (4.0 * n * n)))
    return (
        round(100.0 * max(0.0, center - half), 2),
        round(100.0 * min(1.0, center + half), 2),
    )


def load_json_if_exists(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def format_fullpass_energy(
    tel: dict[str, Any],
    solved: float,
    share_weight: float | None,
    scope_label: str,
    expected_stage_n: int,
    stem_out_tokens: int,
) -> dict[str, Any] | None:
    if not tel or share_weight is None:
        return None
    ep = tel.get("energy_and_power") or {}
    tok = tel.get("tokens") or {}
    roof = tel.get("roofline_and_bus") or {}
    spec = tel.get("speculative_decoding") or {}
    hists = tel.get("vllm_histograms") or {}
    numa = (tel.get("numa_and_thp") or {}).get("container_numa_end") or {}

    comp_reqs = int(tok.get("completed_requests") or 0)
    is_partial_cache_run = 0 < comp_reqs < expected_stage_n
    eff_scope = "partial_delta_cache_run" if is_partial_cache_run else scope_label

    win_s = float(tel.get("window_s") or 0.0) * share_weight
    gpu_j = float(ep.get("gpu_energy_j") or 0.0) * share_weight
    sys_j = float(ep.get("system_total_energy_j") or 0.0) * share_weight
    gpu_j_per_tok = ep.get("gpu_j_per_out_tok")
    sys_j_per_tok = ep.get("sys_j_per_out_tok")

    return {
        "measurement_scope": eff_scope,
        "window_completed_requests": comp_reqs,
        "expected_stage_requests": expected_stage_n,
        "token_proportional_share_estimate": round(share_weight, 4),
        "allocated_wall_s": None if is_partial_cache_run else round(win_s, 2),
        "stage_output_tok_per_s": tok.get("output_tok_per_s"),
        "stage_request_truncation_pct": tok.get("request_truncation_pct"),
        "stage_preemptions": tok.get("preemptions"),
        "stage_avg_gpu_power_w": ep.get("avg_gpu_power_w"),
        "stage_avg_component_power_w": ep.get("avg_system_power_w"),
        "gpu_j_per_out_tok": gpu_j_per_tok,
        "component_j_per_out_tok": sys_j_per_tok,
        "gpu_wh_per_1m_out_tok": ep.get("gpu_wh_per_1m_out_tok"),
        "component_wh_per_1m_out_tok": ep.get("sys_wh_per_1m_out_tok"),
        "kj_gpu_per_solved": (
            None
            if (is_partial_cache_run or solved <= 0)
            else round((gpu_j / 1000.0) / solved, 3)
        ),
        "kj_component_per_solved": (
            None
            if (is_partial_cache_run or solved <= 0)
            else round((sys_j / 1000.0) / solved, 3)
        ),
        "rate_extrapolated_kj_gpu_per_solved": (
            round((stem_out_tokens * float(gpu_j_per_tok) / 1000.0) / solved, 3)
            if (gpu_j_per_tok is not None and solved > 0)
            else None
        ),
        "wall_seconds_per_solved": (
            None if (is_partial_cache_run or solved <= 0) else round(win_s / solved, 2)
        ),
        "estimated_decode_mbu_pct": roof.get("estimated_decode_mbu_pct"),
        "kv_offload_d2h_bw_gbs": roof.get("kv_offload_d2h_bw_gbs"),
        "spec_acceptance_pct": spec.get("acceptance_pct"),
        "spec_tau": spec.get("mean_tokens_per_step_tau"),
        "spec_per_pos": spec.get("per_position"),
        "tpot_s": hists.get("request_time_per_output_token_seconds"),
        "itl_s": hists.get("inter_token_latency_seconds"),
        "ttft_s": hists.get("time_to_first_token_seconds"),
        "numa_remote_pct": numa.get("remote_fraction_pct"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", type=Path, required=True)
    parser.add_argument("--cand-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_summaries: list[dict[str, Any]] = []
    pooled_summaries: list[dict[str, Any]] = []
    all_discordant: list[dict[str, Any]] = []
    total_verified_items = 0

    for s_name, valid_stems, expected_stage_n in EXPECTED_STAGE_STEMS:
        b_sub = args.base_dir / s_name
        c_sub = args.cand_dir / s_name
        if not (b_sub.exists() and c_sub.exists()):
            raise FileNotFoundError(
                f"Missing required full-set stage `{s_name}` in `{b_sub}` or `{c_sub}`"
            )
        b_raw = load_evalscope_subdir(b_sub)
        c_raw = load_evalscope_subdir(c_sub)
        b_map = {k: b_raw[k] for k in valid_stems if k in b_raw}
        c_map = {k: c_raw[k] for k in valid_stems if k in c_raw}
        if set(b_map.keys()) != set(valid_stems) or set(c_map.keys()) != set(
            valid_stems
        ):
            raise ValueError(
                f"Missing expected stems in `{s_name}`: expected={valid_stems}, "
                f"base={sorted(b_map)}, cand={sorted(c_map)}"
            )

        # Separate full-pass telemetry from top-up delta telemetry (P1-1 fix!)
        b_full_tel = load_json_if_exists(
            b_sub / "telemetry_fine_diff.json"
        ) or load_json_if_exists(b_sub / "telemetry_original_full.json")
        b_full_scope = (
            "full_stage"
            if (b_sub / "telemetry_fine_diff.json").is_file()
            else "original_pre_topup_full_stage"
        )
        b_delta_tel = load_json_if_exists(b_sub / "telemetry_topup_delta.json")
        c_full_tel = load_json_if_exists(c_sub / "telemetry_fine_diff.json")

        stage_b_toks = sum(
            sum(int(v.get("output_tokens", 0)) for v in items.values())
            for items in b_map.values()
        )
        stage_c_toks = sum(
            sum(int(v.get("output_tokens", 0)) for v in items.values())
            for items in c_map.values()
        )
        stage_n_acc = 0

        pooled_buckets: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
        for stem in valid_stems:
            summ, disc = compare_item_maps(
                stem, "xhigh", b_map[stem], c_map[stem], is_binary=True
            )
            stage_n_acc += int(summ["n"])
            summ["base_wilson_95ci_pct"] = list(
                wilson_95ci_pct(summ["base_hits_or_sum"], summ["n"])
            )
            summ["cand_wilson_95ci_pct"] = list(
                wilson_95ci_pct(summ["cand_hits_or_sum"], summ["n"])
            )

            # Secondary loose metric report for IFBench & IFEval (P1-10)
            if stem.startswith(("ifbench_", "ifeval_")):
                b_loose = sum(
                    float((v.get("metrics") or {}).get("prompt_level_loose", 0.0))
                    for v in b_map[stem].values()
                )
                c_loose = sum(
                    float((v.get("metrics") or {}).get("prompt_level_loose", 0.0))
                    for v in c_map[stem].values()
                )
                summ["secondary_prompt_level_loose"] = {
                    "base_hits": round(b_loose, 1),
                    "cand_hits": round(c_loose, 1),
                    "base_pct": round(100.0 * b_loose / summ["n"], 2),
                    "cand_pct": round(100.0 * c_loose / summ["n"], 2),
                    "delta_pp": round(100.0 * (c_loose - b_loose) / summ["n"], 2),
                }

            stem_b_tok = sum(
                int(v.get("output_tokens", 0)) for v in b_map[stem].values()
            )
            stem_c_tok = sum(
                int(v.get("output_tokens", 0)) for v in c_map[stem].values()
            )
            wb = (stem_b_tok / stage_b_toks) if stage_b_toks > 0 else None
            wc = (stem_c_tok / stage_c_toks) if stage_c_toks > 0 else None
            summ["base_telemetry"] = format_fullpass_energy(
                b_full_tel,
                float(summ["base_hits_or_sum"]),
                wb,
                b_full_scope,
                expected_stage_n,
                stem_b_tok,
            )
            if b_delta_tel:
                ep_d = b_delta_tel.get("energy_and_power") or {}
                summ["base_topup_delta_energy"] = {
                    "measurement_scope": "topup_delta_only_not_full_pass",
                    "stage_delta_window_s": b_delta_tel.get("window_s"),
                    "stage_delta_gpu_energy_j": ep_d.get("gpu_energy_j"),
                    "stage_delta_component_energy_j": ep_d.get("system_total_energy_j"),
                }
            summ["cand_telemetry"] = format_fullpass_energy(
                c_full_tel,
                float(summ["cand_hits_or_sum"]),
                wc,
                "full_stage",
                expected_stage_n,
                stem_c_tok,
            )
            all_summaries.append(summ)
            all_discordant.extend(disc)

            if stem.startswith(("aime25_", "aime26_")):
                p_key = "POOLED_AIME_2025_2026_60_xhigh"
            elif stem.startswith("math_vision_"):
                p_key = "POOLED_MATHVISION_TESTMINI_304_xhigh"
            else:
                p_key = ""

            if p_key:
                pb, pc = pooled_buckets.setdefault(p_key, ({}, {}))
                for ik, iv in b_map[stem].items():
                    pb[f"{stem}::{ik}"] = iv
                for ik, iv in c_map[stem].items():
                    pc[f"{stem}::{ik}"] = iv

        if stage_n_acc != expected_stage_n:
            raise ValueError(
                f"Denominator mismatch in `{s_name}`: got {stage_n_acc}, expected {expected_stage_n}"
            )
        total_verified_items += stage_n_acc

        for p_key, (pb, pc) in sorted(pooled_buckets.items()):
            psumm, _ = compare_item_maps(p_key, "xhigh", pb, pc, is_binary=True)
            psumm["base_wilson_95ci_pct"] = list(
                wilson_95ci_pct(psumm["base_hits_or_sum"], psumm["n"])
            )
            psumm["cand_wilson_95ci_pct"] = list(
                wilson_95ci_pct(psumm["cand_hits_or_sum"], psumm["n"])
            )
            psumm["base_telemetry"] = format_fullpass_energy(
                b_full_tel,
                float(psumm["base_hits_or_sum"]),
                1.0,
                b_full_scope,
                expected_stage_n,
                stage_b_toks,
            )
            psumm["cand_telemetry"] = format_fullpass_energy(
                c_full_tel,
                float(psumm["cand_hits_or_sum"]),
                1.0,
                "full_stage",
                expected_stage_n,
                stage_c_toks,
            )
            pooled_summaries.append(psumm)

    if total_verified_items != 2343:
        raise ValueError(
            f"Total official full-set item count {total_verified_items} != 2343"
        )

    report = {
        "base_dir": str(args.base_dir),
        "cand_dir": str(args.cand_dir),
        "total_unique_official_items": total_verified_items,
        "constituent_summaries": all_summaries,
        "pooled_summaries": pooled_summaries,
        "num_discordant_items": len(all_discordant),
    }
    (args.out_dir / "fullset_paired_summary.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    with (args.out_dir / "fullset_discordant_items.jsonl").open(
        "w", encoding="utf-8"
    ) as f:
        for d in all_discordant:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
