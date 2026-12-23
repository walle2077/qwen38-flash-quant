from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
from compare_fullset_passes import wilson_95ci_pct
from compare_tier2_passes import compare_item_maps, exact_mcnemar_p, paired_diff_95ci
from patrol_qwen38_pipeline import compute_patrol_deltas
from run_ple_and_runtime_matrix import summarize_stream_timings

from qwen38_quant.assemble_overlay import (
    PRESETS,
    assemble_checkpoint_overlay,
    compute_sha256,
    verify_assembled_checkpoint,
)
from qwen38_quant.inc_config import build_vllm_inc_extra_config, patch_mtp_extra_config
from qwen38_quant.quantize_ngram_ple import (
    PLE_EMBED_PREFIX,
    PLE_SHARD_FILENAME,
    TensorSpec,
    build_safetensors_header_bytes,
    patch_ple_config_and_index,
)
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


def test_assemble_overlay_hardlinks_and_negative_controls(tmp_path: Path) -> None:
    base_dir = tmp_path / "base"
    delta_dir = tmp_path / "delta"
    ple_dir = tmp_path / "ple_nvfp4"
    out_dir = tmp_path / "assembled"
    base_dir.mkdir()
    delta_dir.mkdir()
    ple_dir.mkdir()

    # Selective preset patterns for GDN8Calib must exclude overwritten main shards + sidecar
    gdn_preset = PRESETS["gdn8calib-mtpw4"]
    assert (
        "model-00016-of-00017.safetensors" in gdn_preset["base_allow_patterns_with_ple"]
    )
    assert (
        "model-00016-of-00017.safetensors"
        not in gdn_preset["base_allow_patterns_without_ple"]
    )
    assert "model_extra_tensors.safetensors" in gdn_preset["base_ignore_patterns"]

    # Populate minimal base (including a symlinked tokenizer to ensure output resolves to regular hardlink)
    real_tok = tmp_path / "external_tokenizer.json"
    real_tok.write_text('{"version":"1.0"}\n', encoding="utf-8")
    (base_dir / "tokenizer.json").symlink_to(real_tok)
    (base_dir / "tokenizer_config.json").write_text("{}\n", encoding="utf-8")
    (base_dir / "chat_template.jinja").write_text("{{ messages }}\n", encoding="utf-8")
    (base_dir / "model-00016-of-00017.safetensors").write_bytes(b"BASE_PLE_BF16")
    (base_dir / "model-00017-of-00017.safetensors").write_bytes(b"BASE_SHARD_17")
    (base_dir / "model-00001-of-00017.safetensors").write_bytes(b"OLD_BASE_SHARD_01")

    # Populate delta
    (delta_dir / "model-00001-of-00017.safetensors").write_bytes(b"NEW_DELTA_SHARD_01")
    (delta_dir / "model_extra_tensors.safetensors").write_bytes(b"NEW_MTP_INT4")
    (delta_dir / "config.json").write_text(
        json.dumps({"text_config": {"ple_layer_ids": [2]}}) + "\n", encoding="utf-8"
    )
    idx_payload = {
        "weight_map": {
            "w1": "model-00001-of-00017.safetensors",
            "w16": "model-00016-of-00017.safetensors",
            "w17": "model-00017-of-00017.safetensors",
            "w_mtp": "model_extra_tensors.safetensors",
        }
    }
    (delta_dir / "model.safetensors.index.json").write_text(
        json.dumps(idx_payload) + "\n", encoding="utf-8"
    )
    d_hash = compute_sha256(delta_dir / "model_extra_tensors.safetensors")
    (delta_dir / "SHA256SUMS").write_text(
        f"{d_hash}  model_extra_tensors.safetensors\n", encoding="utf-8"
    )

    summary = assemble_checkpoint_overlay(
        base_dir=base_dir, delta_dir=delta_dir, output_dir=out_dir
    )
    assert summary["referenced_shards"] == 4
    assert summary["ple_embedding_dtype"] == "bfloat16"
    assert not (out_dir / "tokenizer.json").is_symlink()
    assert (
        out_dir / "model-00001-of-00017.safetensors"
    ).read_bytes() == b"NEW_DELTA_SHARD_01"

    # Negative control 1: nested directory must be rejected
    with pytest.raises(ValueError, match="distinct, non-nested"):
        assemble_checkpoint_overlay(
            base_dir=base_dir, delta_dir=delta_dir, output_dir=delta_dir / "sub"
        )

    # Negative control 2: symlink inside assembled output must be rejected by validator
    (out_dir / "model-00017-of-00017.safetensors").unlink()
    (out_dir / "model-00017-of-00017.safetensors").symlink_to(
        base_dir / "model-00017-of-00017.safetensors"
    )
    with pytest.raises(RuntimeError, match="is a symlink"):
        verify_assembled_checkpoint(out_dir)

    # Negative control 3: NVFP4 ple_embedding_dtype without weight_scale_2 in weight_map must fail
    (ple_dir / "model-00016-of-00017.safetensors").write_bytes(b"NVFP4_PLE_DATA")
    (ple_dir / "config.json").write_text(
        json.dumps({"text_config": {"ple_embedding_dtype": "nvfp4"}}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="weight_scale_2"):
        assemble_checkpoint_overlay(
            base_dir=base_dir,
            delta_dir=delta_dir,
            ple_dir=ple_dir,
            output_dir=out_dir,
        )

    # Positive control: ple_dir hosted inside delta_dir (`optional_ple_fp8/`) must assemble cleanly
    nested_fp8 = delta_dir / "optional_ple_fp8"
    nested_fp8.mkdir()
    (nested_fp8 / "model-00016-of-00017.safetensors").write_bytes(b"FP8_PLE_DATA")
    (nested_fp8 / "config.json").write_text(
        json.dumps({"text_config": {"ple_embedding_dtype": "float8_e4m3fn"}}) + "\n",
        encoding="utf-8",
    )
    fp8_idx = {
        "weight_map": {
            "w1": "model-00001-of-00017.safetensors",
            "w16": "model-00016-of-00017.safetensors",
            "w17": "model-00017-of-00017.safetensors",
            "w_mtp": "model_extra_tensors.safetensors",
            f"{PLE_EMBED_PREFIX}.weight_scale": "model-00016-of-00017.safetensors",
        }
    }
    (nested_fp8 / "model.safetensors.index.json").write_text(
        json.dumps(fp8_idx) + "\n", encoding="utf-8"
    )
    fp8_hash = compute_sha256(nested_fp8 / "model-00016-of-00017.safetensors")
    (nested_fp8 / "SHA256SUMS").write_text(
        f"{fp8_hash}  model-00016-of-00017.safetensors\n", encoding="utf-8"
    )
    fp8_summary = assemble_checkpoint_overlay(
        base_dir=base_dir,
        delta_dir=delta_dir,
        ple_dir=nested_fp8,
        output_dir=out_dir,
    )
    assert fp8_summary["ple_embedding_dtype"] == "float8_e4m3fn"
    assert fp8_summary["verified_ple_sha256_count"] == 1
    assert (
        out_dir / "model-00016-of-00017.safetensors"
    ).read_bytes() == b"FP8_PLE_DATA"


def test_release_tools_standalone_execution_and_cli_flags(tmp_path: Path) -> None:
    import subprocess
    import sys

    repo_root = Path(__file__).resolve().parents[1]
    src_tools = {
        "assemble_overlay.py": (
            repo_root / "src/qwen38_quant/assemble_overlay.py"
        ).read_bytes(),
        "quantize_ngram_ple.py": (
            repo_root / "src/qwen38_quant/quantize_ngram_ple.py"
        ).read_bytes(),
    }
    rel_tool_dirs = [
        repo_root / "releases/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4/tools",
        repo_root / "releases/Qwen3.8-Flash-Next-W4A16-AutoRound-MTP-INT4-MSE/tools",
    ]
    for tdir in rel_tool_dirs:
        for fname, expected_bytes in src_tools.items():
            assert (tdir / fname).read_bytes() == expected_bytes, (
                f"{tdir / fname} drifted from src/qwen38_quant/{fname}"
            )
            # Isolated mode (`-I`, cwd=tmp_path) guarantees standalone execution without qwen38_quant installed
            res = subprocess.run(
                [sys.executable, "-I", str(tdir / fname), "--help"],
                cwd=tmp_path,
                capture_output=True,
                text=True,
                check=False,
            )
            assert res.returncode == 0, res.stderr

    # Verify `--download` and `--fp8-ple` flags exist and mutually exclusive control fails cleanly
    asm = rel_tool_dirs[0] / "assemble_overlay.py"
    help_out = subprocess.run(
        [sys.executable, "-I", str(asm), "--help"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert "--download" in help_out
    assert "--fp8-ple" in help_out

    bad = subprocess.run(
        [
            sys.executable,
            "-I",
            str(asm),
            "--fp8-ple",
            "--ple-dir",
            str(tmp_path / "p"),
            "--base-dir",
            str(tmp_path / "b"),
            "--delta-dir",
            str(tmp_path / "d"),
            "--output-dir",
            str(tmp_path / "o"),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad.returncode != 0
    assert "mutually exclusive" in bad.stderr


def test_ple_shard16_metadata_and_streaming_header_invariants() -> None:
    import struct

    specs = [
        TensorSpec(f"{PLE_EMBED_PREFIX}.shard_0.weight", "U8", (16, 80)),
        TensorSpec(f"{PLE_EMBED_PREFIX}.shard_0.weight_scale", "F8_E4M3", (16, 10)),
        TensorSpec(f"{PLE_EMBED_PREFIX}.weight_scale_2", "F32", (1,)),
    ]
    hdr_bytes, offsets = build_safetensors_header_bytes(
        specs, metadata={"format": "pt"}
    )
    (hdr_len,) = struct.unpack("<Q", hdr_bytes[:8])
    assert hdr_len % 8 == 0
    assert len(hdr_bytes) == 8 + hdr_len
    assert offsets == [(0, 1280), (1280, 1440), (1440, 1444)]

    # Negative control: duplicate tensor key in header must raise ValueError
    with pytest.raises(ValueError, match="Duplicate tensor name"):
        build_safetensors_header_bytes([specs[0], specs[0]])

    base_cfg = {"text_config": {"ple_layer_ids": [2], "split_ngram_parts": 2}}
    base_idx = {
        "metadata": {"total_size": 100_000},
        "weight_map": {
            f"{PLE_EMBED_PREFIX}.shard_0.weight": PLE_SHARD_FILENAME,
            f"{PLE_EMBED_PREFIX}.shard_1.weight": PLE_SHARD_FILENAME,
        },
    }
    cfg_fp8, idx_fp8 = patch_ple_config_and_index(
        base_cfg,
        base_idx,
        ple_format="fp8",
        num_shards=2,
        src_shard_bytes=80_000,
        dst_shard_bytes=40_000,
    )
    assert cfg_fp8["text_config"]["ple_embedding_dtype"] == "float8_e4m3fn"
    assert idx_fp8["metadata"]["total_size"] == 60_000
    assert (
        idx_fp8["weight_map"][f"{PLE_EMBED_PREFIX}.weight_scale"] == PLE_SHARD_FILENAME
    )

    # Re-patching FP8 -> NVFP4 must remove stale FP8 `weight_scale` and add NVFP4 keys cleanly
    cfg_fp4, idx_fp4 = patch_ple_config_and_index(
        cfg_fp8,
        idx_fp8,
        ple_format="nvfp4",
        num_shards=2,
        src_shard_bytes=40_000,
        dst_shard_bytes=22_500,
    )
    assert cfg_fp4["text_config"]["ple_embedding_dtype"] == "nvfp4"
    assert f"{PLE_EMBED_PREFIX}.weight_scale" not in idx_fp4["weight_map"]
    assert (
        idx_fp4["weight_map"][f"{PLE_EMBED_PREFIX}.weight_scale_2"]
        == PLE_SHARD_FILENAME
    )
    assert (
        idx_fp4["weight_map"][f"{PLE_EMBED_PREFIX}.shard_1.weight_scale"]
        == PLE_SHARD_FILENAME
    )

    # Negative control: unknown format must fail
    with pytest.raises(ValueError, match="Unsupported ple_format"):
        patch_ple_config_and_index(base_cfg, base_idx, ple_format="int2", num_shards=2)


def test_streaming_safetensors_reader_zero_mmap_and_truncation_control(
    tmp_path: Path,
) -> None:
    from qwen38_quant.quantize_ngram_ple import _StreamingSafetensorsReader

    # Write a minimal valid safetensors file without requiring torch in lightweight pytest env
    specs = [
        TensorSpec("a.weight", "U8", (2, 4)),
        TensorSpec("b.scale", "F32", (1,)),
    ]
    hdr, _ = build_safetensors_header_bytes(specs, metadata={"format": "pt"})
    payload = bytes(range(8)) + b"\x00\x00\x80\x3f"  # 1.0f32
    sf_path = tmp_path / "sample.safetensors"
    sf_path.write_bytes(hdr + payload)

    with _StreamingSafetensorsReader(sf_path) as rd:
        assert rd.keys() == ["a.weight", "b.scale"]
        assert rd.get_shape("a.weight") == (2, 4)
        assert rd.get_shape("b.scale") == (1,)

    # Negative control: truncated payload must fail loudly instead of silently reading zeros
    bad_path = tmp_path / "truncated.safetensors"
    bad_path.write_bytes(hdr + payload[:-1])
    with (
        pytest.raises(RuntimeError, match="Truncated safetensors payload"),
        _StreamingSafetensorsReader(bad_path),
    ):
        pass


def test_summarize_stream_timings_positive_and_negative_controls() -> None:
    recs = [
        {"comp_tokens": 200, "elapsed_s": 2.0, "ttft_s": 0.12, "tpot_s": 0.008},
        {"comp_tokens": 200, "elapsed_s": 2.0, "ttft_s": 0.16, "tpot_s": 0.010},
    ]
    out = summarize_stream_timings(recs, wall_s=2.0)
    assert out["total_comp_tokens"] == 400
    assert out["aggregate_gen_tok_per_s"] == 200.0
    assert out["median_ttft_ms"] == 140.0
    assert out["median_tpot_ms"] == 9.0

    with pytest.raises(ValueError, match="wall_s must be positive"):
        summarize_stream_timings(recs, wall_s=0.0)
    with pytest.raises(ValueError, match="records must not be empty"):
        summarize_stream_timings([], wall_s=1.0)


def test_compare_item_maps_enforces_prompt_sha256_parity() -> None:
    base = {"0": {"index": "0", "score": 1.0, "prompt_sha256": "aaa111"}}
    cand_ok = {"0": {"index": "0", "score": 1.0, "prompt_sha256": "aaa111"}}
    summary, disc = compare_item_maps("lcb_v6", "medium", base, cand_ok)
    assert summary["n"] == 1 and not disc

    # Negative control: same index `0` from a different dataset split must fail loudly
    cand_bad = {"0": {"index": "0", "score": 1.0, "prompt_sha256": "bbb222"}}
    with pytest.raises(ValueError, match="Mismatched user prompt"):
        compare_item_maps("lcb_v6", "medium", base, cand_bad)


FORBIDDEN_PUBLIC_DOC_PATTERNS = [
    r"第\s*\d+\s*号",
    r"`?0001[67]`?\s*分片",
    r"[Ss]hard\s*`?0001[67]`?(?!-of-00017)",
    r"[Ss]hards\s*`?00016`?",
    r"stage[0-9]",
    r"阶段\s*\d",
    r"显存账本",
    r"基座",
    r"本方案",
    r"词头",
    r"视觉塔",
    r"冷盘",
    r"快盘",
    r"实占",
    r"键值池",
    r"草稿头",
    r"隐藏态",
    r"循环态",
    r"FP32\s*态",
    r"32\s*位态",
    r"满配",
    r"满血",
    r"原版",
    r"正式版",
    r"国内|国外|海外|境内|境外",
    r"STEM\s*(?:推理|reasoning)",
]


def _validate_markdown_doc(
    text: str, rel_name: str, *, forbid_table_score_fractions: bool = False
) -> None:
    import re

    for pat in FORBIDDEN_PUBLIC_DOC_PATTERNS:
        m = re.search(pat, text)
        if m:
            raise ValueError(
                f"Forbidden internal/compressed wording {m.group(0)!r} ({pat}) in {rel_name}"
            )
    lines = text.splitlines()
    idx = 0
    while idx < len(lines):
        if lines[idx].lstrip().startswith("|"):
            block: list[str] = []
            while idx < len(lines) and lines[idx].lstrip().startswith("|"):
                block.append(lines[idx].strip())
                idx += 1
            if len(block) >= 2:
                col_counts = [
                    re.sub(r"`[^`]*`", "", row).strip("|").count("|") + 1
                    for row in block
                ]
                if len(set(col_counts)) != 1:
                    raise ValueError(
                        f"Inconsistent markdown table columns {col_counts} in {rel_name}"
                    )
                if forbid_table_score_fractions:
                    for row in block[2:]:
                        cleaned = re.sub(r"https?://\S+", "", row)
                        cleaned = re.sub(r"\]\([^)]+\)", "]()", cleaned)
                        m_frac = re.search(
                            r"(?<![A-Za-z0-9_.-])(?!16/32\b)\d[\d,]*/\d[\d,]*(?![A-Za-z0-9_.-])",
                            cleaned,
                        )
                        if m_frac:
                            raise ValueError(
                                f"Raw score fraction {m_frac.group(0)!r} in markdown table of {rel_name}; "
                                "use uniform percentages with a dedicated N column"
                            )
        else:
            idx += 1


def test_public_docs_free_of_internal_nicknames_and_uniform_tables() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    md_paths = [
        (repo_root / "AGENTS.md", False),
        (repo_root / "README.md", True),
        (repo_root / "README_zh.md", True),
        (repo_root / "docs/quantization_rationale_and_pitfalls.md", False),
        (
            repo_root
            / "releases/Qwen3.8-Flash-Next-W4A16-AutoRound-MTP-INT4-MSE/README.md",
            True,
        ),
        (
            repo_root
            / "releases/Qwen3.8-Flash-Next-W4A16-AutoRound-MTP-INT4-MSE/README_zh.md",
            True,
        ),
        (
            repo_root
            / "releases/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4/README.md",
            True,
        ),
        (
            repo_root
            / "releases/Qwen3.8-Flash-Next-W4A16-GDN8Calib-FP32-MTPW4/README_zh.md",
            True,
        ),
    ]
    for p, strict_table_scores in md_paths:
        _validate_markdown_doc(
            p.read_text(encoding="utf-8"),
            str(p.relative_to(repo_root)),
            forbid_table_score_fractions=strict_table_scores,
        )

    # Negative controls: internal shard nickname, colloquialism, ragged table, or raw table fraction must fail
    with pytest.raises(ValueError, match="第 16 号"):
        _validate_markdown_doc("将第 16 号词表转换为 FP8", "neg_shard.md")
    with pytest.raises(ValueError, match="显存账本"):
        _validate_markdown_doc("## 80GB 显存账本", "neg_metaphor.md")
    with pytest.raises(ValueError, match="Inconsistent markdown table columns"):
        _validate_markdown_doc("| A | B |\n|---|---|\n| 1 | 2 | 3 |", "neg_table.md")
    with pytest.raises(ValueError, match="Raw score fraction"):
        _validate_markdown_doc(
            "| Bench | BF16 | Ours |\n|---|---:|---:|\n| GPQA | 91.7% | 182/198 (91.92%) |",
            "neg_fraction.md",
            forbid_table_score_fractions=True,
        )


def test_precommit_hook_size_limit_allows_uv_lock_and_blocks_large_other_files() -> (
    None
):
    hook_path = Path(__file__).resolve().parents[1] / "scripts/hooks/pre-commit"
    hook_text = hook_path.read_text(encoding="utf-8")
    assert "MAX_BYTES=1048576" in hook_text
    assert "LOCK_MAX_BYTES=2097152" in hook_text
    assert 'if [ "$f" = "uv.lock" ]; then' in hook_text
    assert "*.safetensors|*.pt|*.bin|*.gguf" in hook_text
