from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
from compare_fullset_passes import wilson_95ci_pct
from compare_tier2_passes import exact_mcnemar_p, paired_diff_95ci
from patrol_qwen38_pipeline import compute_patrol_deltas

from qwen38_quant.inc_config import build_vllm_inc_extra_config, patch_mtp_extra_config
from qwen38_quant.rapl_unwrap import (
    INTEL_XEON_DRAM_SINGLE_MAX_UJ,
    INTEL_XEON_PKG_SINGLE_MAX_UJ,
    integrate_1hz_tsv_window,
    unwrap_summed_rapl_series_uj,
)


def test_inc_config_removes_fused_blocking_wildcards_and_protects_mtp() -> None:
    upstream_extra = {
        ".*mtp.*": {"bits": 16, "data_type": "fp"},
        ".*linear_attn.*": {"bits": 16, "data_type": "fp"},
        ".*self_attn.*": {"bits": 16, "data_type": "fp"},
    }
    attn_prefixes = [
        "model.language_model.layers.0.linear_attn.in_proj_qkv",
        "model.language_model.layers.0.linear_attn.in_proj_z",
        "model.language_model.layers.0.linear_attn.out_proj",
        "model.language_model.layers.3.self_attn.q_proj",
        "model.language_model.layers.3.self_attn.o_proj",
    ]
    ec = build_vllm_inc_extra_config(
        upstream_extra,
        all_attn_prefixes=attn_prefixes,
        quantized_w8_prefixes=set(attn_prefixes),
        qsa_layer_ids=[3],
    )

    assert ".*mtp.*" not in ec
    assert ".*linear_attn.*" not in ec
    assert ".*self_attn.*" not in ec

    # Fused vLLM projections must resolve to 8-bit so INCLinearMethod is selected
    assert ec["model.language_model.layers.0.linear_attn.in_proj_qkvz"]["bits"] == 8
    assert ec["language_model.model.layers.0.linear_attn.in_proj_qkvz"]["bits"] == 8
    assert ec["model.language_model.layers.3.self_attn.qkv_proj"]["bits"] == 8

    # GDN decay/beta gates, QSA indexer, and MTP draft-head self_attn aliases stay 16-bit
    assert ec["model.language_model.layers.0.linear_attn.in_proj_a"]["bits"] == 16
    assert ec["model.language_model.layers.0.linear_attn.in_proj_b"]["bits"] == 16
    assert ec["model.language_model.layers.3.self_attn.indexer"]["bits"] == 16
    assert ec["model.layers.0.self_attn.qkv_proj"]["bits"] == 16
    assert ec["model.layers.48.self_attn.qkv_proj"]["bits"] == 16


def test_inc_config_negative_control_exempt_layer_stays_bf16() -> None:
    ec = build_vllm_inc_extra_config(
        {},
        all_attn_prefixes=["model.language_model.layers.3.self_attn.q_proj"],
        quantized_w8_prefixes=set(),
        qsa_layer_ids=[3],
    )
    assert ec["model.language_model.layers.3.self_attn.qkv_proj"]["bits"] == 16
    mtp_only = patch_mtp_extra_config({".*mtp.*": {"bits": 16, "data_type": "fp"}})
    assert ".*mtp.*" not in mtp_only
    assert mtp_only["model.layers.48.self_attn.qkv_proj"]["bits"] == 16


def test_rapl_unwrap_single_and_dual_socket_rollover(tmp_path: Path) -> None:
    p_max = INTEL_XEON_PKG_SINGLE_MAX_UJ
    d_max = INTEL_XEON_DRAM_SINGLE_MAX_UJ
    step_pkg = 240_000_000  # 240 W across 2 sockets
    step_dram = 45_000_000  # 45 W across 2 sockets

    # Construct a 5-step trace where socket 0 wraps at step 2 and both sockets wrap at step 4
    s0_pkg = [
        p_max - 100_000_000,
        p_max - 10_000_000,
        110_000_000,
        p_max - 50_000_000,
        70_000_000,
    ]
    s1_pkg = [100_000_000, 250_000_000, 370_000_000, p_max - 80_000_000, 40_000_000]
    summed_pkg = [a + b for a, b in zip(s0_pkg, s1_pkg)]

    true_pkg = (
        (s0_pkg[1] - s0_pkg[0])
        + (s0_pkg[2] + p_max - s0_pkg[1])
        + (s0_pkg[3] - s0_pkg[2])
        + (s0_pkg[4] + p_max - s0_pkg[3])
        + (s1_pkg[1] - s1_pkg[0])
        + (s1_pkg[2] - s1_pkg[1])
        + (s1_pkg[3] - s1_pkg[2])
        + (s1_pkg[4] + p_max - s1_pkg[3])
    )
    tot_uj, wraps = unwrap_summed_rapl_series_uj(summed_pkg, p_max)
    assert wraps == 3
    assert tot_uj == true_pkg

    # Negative control: naive two-endpoint subtraction severely undercounts when wraps >= 1
    naive_diff = summed_pkg[-1] - summed_pkg[0]
    assert naive_diff < tot_uj - 2 * p_max

    tsv = tmp_path / "fast_1hz_energy_clocks.tsv"
    lines = [
        "utc_epoch\tgpu_energy_mj\tgpu_power_w\tthrottle_hex\tsm_mhz\tmem_mhz\tgpu_temp_c\tgpu_util_pct\tmem_util_pct\tvram_used_mib\trapl_pkg_uj\trapl_dram_uj"
    ]
    cur_dram = d_max - 20_000_000
    for idx in range(4):
        lines.append(
            f"{1000.0 + idx:.3f}\t{500_000 + idx * 300_000}\t300.0\t0x0\t1410\t1512\t64\t100\t60\t78000.0\t"
            f"{(idx * step_pkg) % p_max}\t{(cur_dram + idx * step_dram) % d_max}"
        )
    tsv.write_text("\n".join(lines) + "\n", encoding="utf-8")
    res = integrate_1hz_tsv_window(tsv, 1000.0, 1003.5)
    assert res["sample_count"] == 4
    assert res["gpu_energy_j"] == 900.0
    assert res["dram_energy_j"] == round((3 * step_dram) / 1_000_000.0, 3)
    assert res["dram_wrap_events"] == 1


def test_paired_statistics_positive_and_negative_controls() -> None:
    # Balanced discordant pairs -> p = 1.0 (non-significant)
    assert exact_mcnemar_p(4, 4) == 1.0
    # Highly asymmetric discordant pairs -> significant drop
    assert exact_mcnemar_p(12, 0) < 0.001
    lo, hi = wilson_95ci_pct(30, 30)
    assert 88.0 < lo < 100.0 and hi == 100.0
    d_lo, d_hi = paired_diff_95ci(n=100, b=2, c=2)
    assert d_lo < 0.0 < d_hi


def test_patrol_deltas_reads_nested_state_and_detects_zero_advance() -> None:
    saved_state = {
        "timestamp": 1000.0,
        "vllm_live": {"gen_tok_total": 6_000_000, "preemptions_total": 720},
        "eval_progress": {"total_rows": 750},
    }
    d = compute_patrol_deltas(
        saved_state,
        now=2800.0,
        gen_tok=6_450_000,
        preempt=720,
        total_rows=788,
    )
    assert d["gen_delta"] == 450_000
    assert d["rows_delta"] == 38
    assert d["preempt_delta"] == 0
    assert d["avg_tps"] == 250.0

    # Negative control: stalled state reports zero delta so idle alert can trigger
    stalled = compute_patrol_deltas(
        saved_state,
        now=2800.0,
        gen_tok=6_000_000,
        preempt=722,
        total_rows=750,
    )
    assert stalled["gen_delta"] == 0
    assert stalled["rows_delta"] == 0
    assert stalled["preempt_delta"] == 2


def test_upload_manifest_validator_rejects_symlinks_and_unlisted_files(
    tmp_path: Path,
) -> None:
    mod_path = (
        Path(__file__).resolve().parents[1]
        / "releases/Qwen3.8-Flash-Next-W4A16-AutoRound-MTP-INT4-MSE/upload_release.py"
    )
    spec = importlib.util.spec_from_file_location("upload_release", mod_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    f_ok = tmp_path / "README.md"
    f_ok.write_bytes(b"hello\n")
    import hashlib

    digest = hashlib.sha256(b"hello\n").hexdigest()
    (tmp_path / "SHA256SUMS").write_text(f"{digest}  README.md\n", encoding="utf-8")
    assert mod.verify_staging_manifest(tmp_path) == ["README.md", "SHA256SUMS"]

    # Negative control 1: unlisted extra file must be rejected
    extra = tmp_path / "leaked.txt"
    extra.write_text("oops", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Unexpected unlisted files"):
        mod.verify_staging_manifest(tmp_path)
    extra.unlink()

    # Negative control 2: symlink target must be rejected
    f_ok.unlink()
    outside = tmp_path.parent / f"{tmp_path.name}_outside.md"
    outside.write_bytes(b"hello\n")
    try:
        f_ok.symlink_to(outside)
        with pytest.raises(RuntimeError, match="Refusing to upload symlink"):
            mod.verify_staging_manifest(tmp_path)
    finally:
        if f_ok.is_symlink() or f_ok.exists():
            f_ok.unlink()
        outside.unlink(missing_ok=True)

    # Negative control 3: wrong digest must be rejected
    f_ok.write_bytes(b"tampered\n")
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        mod.verify_staging_manifest(tmp_path)
