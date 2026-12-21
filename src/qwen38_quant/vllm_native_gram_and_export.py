#!/usr/bin/env python3
# Forward pre-hooks must be enabled via `worker_extension_cls` AFTER `vllm.LLM` warmup with
# `enforce_eager=True, max_num_seqs=1`, otherwise vLLM's profiling dummy batch pollutes the
# activation Gram matrices `X^T X`. `allow_tf32=False` keeps FP32 Hessian accumulation exact.
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import math
import os
import random
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch


# Official modality weights summing to 1.0 (preventing high-token images/long-docs from drowning other categories)
MODALITY_WEIGHTS: dict[str, float] = {
    "prose_code_long": 0.25,
    "chat_math_reasoning": 0.25,
    "tool_function_calling": 0.15,
    "natural_photo_vqa": 0.12,
    "chart_table_ocr": 0.12,
    "science_geometry_diagram": 0.11,
}


def _render_varied_calibration_png(kind: str, seed: int) -> bytes:
    """Render diverse synthetic natural-texture/gradient, multi-scale document/table, or geometry PNGs."""
    from PIL import Image, ImageDraw, ImageFilter

    rng = random.Random(seed)
    w = rng.choice([640, 896, 1024, 1280])
    h = rng.choice([480, 640, 896, 1024])

    if kind == "natural_photo_scene":
        # Smooth multi-frequency illumination + textured occluded objects + noise (natural patch statistics)
        img = Image.new("RGB", (w, h))
        px = img.load()
        assert px is not None
        c1 = [rng.randint(30, 220) for _ in range(3)]
        c2 = [rng.randint(20, 230) for _ in range(3)]
        fx = rng.uniform(2.0, 6.0)
        fy = rng.uniform(2.0, 6.0)
        for y in range(0, h, 2):
            ty = y / max(1, h)
            sy = math.sin(ty * fy * math.pi)
            for x in range(0, w, 2):
                tx = x / max(1, w)
                wave = 0.5 + 0.25 * math.cos(tx * fx * math.pi) + 0.25 * sy
                n_jit = rng.randint(-18, 18)
                rgb = (
                    max(0, min(255, int(c1[0] * (1 - tx) + c2[0] * tx * wave + n_jit))),
                    max(0, min(255, int(c1[1] * (1 - ty) + c2[1] * ty * wave + n_jit))),
                    max(0, min(255, int(c1[2] * 0.5 + c2[2] * 0.5 * wave + n_jit))),
                )
                px[x, y] = rgb
                if x + 1 < w:
                    px[x + 1, y] = rgb
                if y + 1 < h:
                    px[x, y + 1] = rgb
                if x + 1 < w and y + 1 < h:
                    px[x + 1, y + 1] = rgb
        draw = ImageDraw.Draw(img)
        for _ in range(rng.randint(12, 28)):
            x0 = rng.randint(0, w - 60)
            y0 = rng.randint(0, h - 60)
            x1 = min(w - 1, x0 + rng.randint(30, 240))
            y1 = min(h - 1, y0 + rng.randint(30, 240))
            col = (rng.randint(10, 245), rng.randint(10, 245), rng.randint(10, 245))
            if rng.random() < 0.5:
                draw.ellipse(
                    [(x0, y0), (x1, y1)], fill=col, outline=(20, 20, 20), width=2
                )
            else:
                draw.rectangle(
                    [(x0, y0), (x1, y1)], fill=col, outline=(35, 35, 35), width=2
                )
        img = img.filter(ImageFilter.GaussianBlur(radius=0.8))

    elif kind == "ocr_doc_table_chart":
        bg = (rng.randint(238, 255), rng.randint(238, 255), rng.randint(232, 252))
        img = Image.new("RGB", (w, h), color=bg)
        draw = ImageDraw.Draw(img)
        rows = rng.randint(5, 10)
        cols = rng.randint(4, 7)
        margin = 36
        tw = (w - 2 * margin) // cols
        th = (h - 2 * margin) // (rows + 2)
        for r in range(rows + 1):
            y = margin + r * th
            draw.line(
                [(margin, y), (margin + cols * tw, y)], fill=(30, 30, 30), width=2
            )
        for c in range(cols + 1):
            x = margin + c * tw
            draw.line(
                [(x, margin), (x, margin + rows * th)], fill=(30, 30, 30), width=2
            )
        for r in range(rows):
            for c in range(cols):
                val = (
                    f"{rng.uniform(10.0, 990.0):.1f}"
                    if c > 0
                    else f"ID_{seed % 97}_{r:02d}"
                )
                draw.text(
                    (margin + c * tw + 8, margin + r * th + 8), val, fill=(15, 15, 25)
                )
        # Bar chart in lower region
        by0 = margin + rows * th + 20
        for c in range(cols):
            bh = rng.randint(15, max(20, h - by0 - 20))
            bx0 = margin + c * tw + 10
            draw.rectangle(
                [(bx0, h - 20 - bh), (bx0 + max(12, tw - 24), h - 20)],
                fill=(40 + (c * 35) % 180, 90, 175),
                outline=(20, 20, 20),
            )

    else:  # procedural_geometry
        img = Image.new("RGB", (w, h), color=(252, 252, 252))
        draw = ImageDraw.Draw(img)
        step = rng.choice([32, 40, 48])
        for x in range(32, w - 32, step):
            draw.line([(x, 32), (x, h - 32)], fill=(215, 220, 228), width=1)
        for y in range(32, h - 32, step):
            draw.line([(32, y), (w - 32, y)], fill=(215, 220, 228), width=1)
        # Coordinate axes + parabola / polygon / circle intersections
        cx, cy = w // 2, h // 2
        draw.line([(24, cy), (w - 24, cy)], fill=(20, 20, 20), width=3)
        draw.line([(cx, 24), (cx, h - 24)], fill=(20, 20, 20), width=3)
        pts = [
            (rng.randint(48, w - 48), rng.randint(48, h - 48))
            for _ in range(rng.randint(4, 7))
        ]
        draw.polygon(pts, outline=(190, 30, 30), width=3)
        a_coef = rng.uniform(0.002, 0.008) * rng.choice([-1.0, 1.0])
        curve = []
        for dx in range(-cx + 40, cx - 40, 6):
            yy = int(cy - a_coef * (dx * dx) + rng.uniform(-1, 1))
            if 24 <= yy <= h - 24:
                curve.append((cx + dx, yy))
        if len(curve) >= 2:
            draw.line(curve, fill=(25, 75, 195), width=3)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def build_calibration_and_dev_corpora(out_dir: Path, video_dir: Path) -> dict[str, Any]:
    """Create strictly zero-leakage `calib_corpus.jsonl` (~262K tok) and `dev_corpus.jsonl` (~32K tok)."""
    from datasets import load_dataset

    out_dir.mkdir(parents=True, exist_ok=True)
    img_dir = out_dir / "calib_assets"
    img_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(20261220)  # Frozen pre-audit seed

    # 1. Load strictly TRAIN splits of public datasets (WikiText-2 train + GSM8K train)
    wt2_train = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    wt2_paras = [r["text"].strip() for r in wt2_train if len(r["text"].strip()) >= 120]
    gsm_train = load_dataset("openai/gsm8k", "main", split="train")

    cal_items: list[dict[str, Any]] = []
    dev_items: list[dict[str, Any]] = []

    # Category 1: prose_code_long (includes 16K-28K contiguous long repository/SQL/table contexts!)
    cursor = 0
    for idx in range(28):
        # First 8 items are contiguous ~20,000-word (~26K token) long contexts; rest are ~2.5K-4K medium docs
        target_chars = 88000 if idx < 8 else 11000
        buf_s: list[str] = []
        cur_c = 0
        while cur_c < target_chars and cursor < len(wt2_paras):
            p = wt2_paras[cursor]
            cursor += 1
            buf_s.append(p)
            cur_c += len(p) + 1
        # Interleave synthetic multi-table SQL schema & Python module code into half of the long contexts
        if idx % 2 == 1:
            sql_schema = "\n".join(
                f"CREATE VIEW v_agronomy_trial_{t:02d} AS SELECT accession_id, site_code, year_num, "
                f"heading_days_{t}, grain_weight_{t}_g, plot_yield_{t}_kg FROM raw_field_ledger_{t} WHERE qc_flag = 'PASS';"
                for t in range(40)
            )
            buf_s.insert(len(buf_s) // 2, f"\n```sql\n{sql_schema}\n```\n")
        rec = {
            "id": f"prose_long_{idx:03d}",
            "category": "prose_code_long",
            "kind": "text",
            "prompt": "\n\n".join(buf_s),
        }
        (dev_items if idx >= 24 else cal_items).append(rec)

    # Category 2: math_reasoning_cot (GSM8K train + independent synthetic algebra/combinatorics CoT traces)
    for idx in range(72):
        g_row = gsm_train[idx * 17]
        q_txt = g_row["question"].strip()
        a_txt = g_row["answer"].strip()
        # Expand with structured step-by-step algebraic verification trace in `<think>...</think>` format
        a_val = rng.randint(13, 97)
        b_val = rng.randint(19, 89)
        extra_alg = (
            f"Let us also verify auxiliary modular invariant M = {a_val} * {b_val} = {a_val * b_val}, "
            f"checking ({a_val} + {b_val})^2 - {a_val}^2 - {b_val}^2 = {2 * a_val * b_val}. "
        ) * 6
        full_trace = (
            f"<|im_start|>user\n{q_txt}\nSolve carefully and show complete verification.<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\nWe analyze the problem statement step by step.\n"
            f"{a_txt}\n{extra_alg}\nAll intermediate equations are consistent.\n</think>\n\n{a_txt}<|im_end|>"
        )
        rec = {
            "id": f"math_cot_{idx:03d}",
            "category": "math_reasoning_cot",
            "kind": "text",
            "prompt": full_trace,
        }
        (dev_items if idx >= 64 else cal_items).append(rec)

    # Category 3: structured_tool_format (multi-turn tool call + tool return + refusal + JSON/Markdown tables)
    for idx in range(46):
        acc_code = f"ACC_SYN_{1000 + idx * 13}"
        site = rng.choice(
            ["YANGZHOU_2024", "HAINAN_2025", "NANJING_2024", "SUZHOU_2025"]
        )
        yw = round(rng.uniform(540.0, 760.0), 1)
        transcript = (
            "<|im_start|>system\nYou are a scientific data assistant with read-only database tools.\n"
            'Tools: [{"name":"lookup_entity","parameters":{"query":"string"}},'
            '{"name":"run_bounded_sql","parameters":{"sql":"string","limit":"integer"}}]<|im_end|>\n'
            f"<|im_start|>user\nRetrieve verified plot yield for accession {acc_code} at {site} and format a 3-column Markdown summary.<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\nFirst resolve entity {acc_code}, then run a bounded SELECT with LIMIT 10.\n</think>\n"
            f'<tool_call>\n{{"name": "run_bounded_sql", "arguments": {{"sql": "SELECT accession_id, site_code, yield_kg FROM v_trials WHERE accession_id = \'{acc_code}\' AND site_code = \'{site}\' LIMIT 10", "limit": 10}}}}\n</tool_call><|im_end|>\n'
            f'<|im_start|>user\n<tool_response>\n{{"rows": [{{"accession_id": "{acc_code}", "site_code": "{site}", "yield_kg": {yw}}}]}}\n</tool_response><|im_end|>\n'
            f"<|im_start|>assistant\n<think>\nOne verified row returned ({yw} kg). Formatting Markdown table without extra claims.\n</think>\n\n"
            f"| Accession ID | Trial Site | Plot Yield (kg/mu) |\n| :--- | :--- | :---: |\n| `{acc_code}` | `{site}` | {yw} |<|im_end|>"
        )
        rec = {
            "id": f"struct_tool_{idx:03d}",
            "category": "structured_tool_format",
            "kind": "text",
            "prompt": transcript,
        }
        (dev_items if idx >= 40 else cal_items).append(rec)

    # Categories 4, 5, 6: Image+Text calibration items (natural scenes, OCR/tables/charts, procedural geometry)
    for cat_name in (
        "natural_photo_scene",
        "ocr_doc_table_chart",
        "procedural_geometry",
    ):
        for idx in range(28):
            png_bytes = _render_varied_calibration_png(
                cat_name, seed=202600 + hash(cat_name) % 997 + idx * 31
            )
            p_img = img_dir / f"{cat_name}_{idx:03d}.png"
            p_img.write_bytes(png_bytes)
            rec = {
                "id": f"{cat_name}_{idx:03d}",
                "category": cat_name,
                "kind": "image",
                "image_paths": [str(p_img)],
                "prompt": "Inspect the visual structure, spatial layout, axes, and all text/numeric entries in detail.",
            }
            (dev_items if idx >= 24 else cal_items).append(rec)

    # Category 7: video_and_multiimage (4-image requests + short MP4 clips)
    mp4s = sorted(video_dir.glob("*.mp4"))
    all_pngs = sorted(img_dir.glob("*.png"))
    for idx in range(10):
        if idx < 6 and len(all_pngs) >= 4 * (idx + 1):
            chosen = [str(p) for p in all_pngs[idx * 4 : (idx + 1) * 4]]
            rec = {
                "id": f"multiimg4_{idx:03d}",
                "category": "video_and_multiimage",
                "kind": "multi_image",
                "image_paths": chosen,
                "prompt": "Compare the four images side by side, noting structural differences and numeric trends.",
            }
        elif mp4s:
            v_p = mp4s[idx % len(mp4s)]
            rec = {
                "id": f"video_cal_{idx:03d}",
                "category": "video_and_multiimage",
                "kind": "video",
                "video_path": str(v_p),
                "prompt": "Track frame-by-frame visual changes across the video sequence.",
            }
        else:
            continue
        (dev_items if idx >= 8 else cal_items).append(rec)

    cal_path = out_dir / "calib_corpus.jsonl"
    dev_path = out_dir / "dev_corpus.jsonl"
    for path, items in ((cal_path, cal_items), (dev_path, dev_items)):
        with path.open("w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")

    meta = {
        "calib_path": str(cal_path),
        "calib_count": len(cal_items),
        "calib_sha256": hashlib.sha256(cal_path.read_bytes()).hexdigest(),
        "dev_path": str(dev_path),
        "dev_count": len(dev_items),
        "dev_sha256": hashlib.sha256(dev_path.read_bytes()).hexdigest(),
    }
    (out_dir / "corpus_manifest.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(meta, indent=2))
    return meta


class GramWorkerExtension:
    """vLLM V1 GPU Worker Extension that captures exact pre-projection activations & accumulates FP64 Grams."""

    def setup_gram_hooks(self, window_tokens: int = 16384) -> dict[str, Any]:
        import torch

        model = self.model_runner.model  # type: ignore[attr-defined]
        self._gram_enabled = False
        self._gram_window = int(window_tokens)
        self._cat_weight = 0.0
        self._cat_tokens = 0
        self._hooks: list[Any] = []
        # Map hook_key -> {"dim": d, "buf": CPU BF16 [W, d], "pos": int, "cat_gram": CPU FP64 [d, d], "master_gram": CPU FP64 [d, d]}
        self._slots: dict[str, dict[str, Any]] = {}

        for name, mod in model.named_modules():
            if (
                name.endswith(
                    (
                        ".linear_attn.in_proj_qkvz",
                        ".linear_attn.out_proj",
                        ".self_attn.qkv_proj",
                        ".self_attn.o_proj",
                    )
                )
                and "mtp" not in name
            ):
                # Determine input feature dimension K from module attribute or parameter
                in_dim = getattr(mod, "input_size", None) or getattr(
                    mod, "in_features", None
                )
                if in_dim is None:
                    for p in mod.parameters():
                        in_dim = p.shape[-1]
                        break
                assert in_dim in (2560, 6144), f"Unexpected in_dim={in_dim} on {name}"
                d = int(in_dim)
                self._slots[name] = {
                    "dim": d,
                    "buf": torch.empty(
                        (self._gram_window, d), dtype=torch.bfloat16, device="cpu"
                    ),
                    "pos": 0,
                    "cat_tokens": 0,
                    "cat_gram": torch.zeros((d, d), dtype=torch.float64, device="cpu"),
                    "master_gram": torch.zeros(
                        (d, d), dtype=torch.float64, device="cpu"
                    ),
                }

                def _make_pre_hook(slot_key: str):
                    def _hook(_module: Any, args: tuple[Any, ...]) -> None:
                        if not self._gram_enabled or not args:
                            return
                        x = args[0]
                        if not isinstance(x, torch.Tensor) or x.numel() == 0:
                            return
                        x2d = x.detach().reshape(-1, x.shape[-1])
                        t_len = int(x2d.shape[0])
                        slot = self._slots[slot_key]
                        if int(x2d.shape[1]) != slot["dim"]:
                            return
                        slot["cat_tokens"] += t_len

                        # Stream into bounded host staging buffer, flushing via FP32 GPU GEMM whenever full
                        offset = 0
                        while offset < t_len:
                            rem = self._gram_window - slot["pos"]
                            take = min(rem, t_len - offset)
                            slot["buf"][slot["pos"] : slot["pos"] + take].copy_(
                                x2d[offset : offset + take].to(torch.bfloat16),
                                non_blocking=False,
                            )
                            slot["pos"] += take
                            offset += take
                            if slot["pos"] >= self._gram_window:
                                self._flush_slot(slot)

                    return _hook

                self._hooks.append(mod.register_forward_pre_hook(_make_pre_hook(name)))

        return {
            "num_hooked_modules": len(self._slots),
            "sample_keys": sorted(self._slots.keys())[:8],
        }

    def _flush_slot(self, slot: dict[str, Any]) -> None:
        import torch

        n_valid = int(slot["pos"])
        if n_valid <= 0:
            return
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            xb = slot["buf"][:n_valid].to(device="cuda", dtype=torch.float32)
            g_gpu = xb.T @ xb
            slot["cat_gram"] += g_gpu.to(device="cpu", dtype=torch.float64)
            del xb, g_gpu
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        slot["pos"] = 0

    def begin_category(self, weight: float, reset_master: bool = False) -> bool:
        for slot in self._slots.values():
            slot["pos"] = 0
            slot["cat_tokens"] = 0
            slot["cat_gram"].zero_()
            if reset_master:
                slot["master_gram"].zero_()
        self._cat_weight = float(weight)
        self._gram_enabled = True
        return True

    def finish_category(self) -> dict[str, Any]:
        self._gram_enabled = False
        if len(self._slots) != 96:
            raise RuntimeError(
                f"Expected exactly 96 hooked projections (72 GDN + 24 QSA), got {len(self._slots)}"
            )
        tok_counts: list[int] = []
        for name, slot in self._slots.items():
            self._flush_slot(slot)
            n_tok = int(slot["cat_tokens"])
            if n_tok <= 0:
                raise RuntimeError(
                    f"Zero activations captured for hooked projection `{name}`!"
                )
            tok_counts.append(n_tok)
            slot["master_gram"] += (self._cat_weight / float(n_tok)) * slot["cat_gram"]
            slot["cat_gram"].zero_()
        if min(tok_counts) != max(tok_counts):
            raise RuntimeError(
                f"Inconsistent token counts across 96 hooked projections: min={min(tok_counts)}, max={max(tok_counts)}"
            )
        return {
            "min_tokens": min(tok_counts),
            "max_tokens": max(tok_counts),
        }

    def dump_master_grams(self, out_pt_path: str) -> dict[str, Any]:
        import torch

        self._gram_enabled = False
        out_dict = {
            k: v["master_gram"].to(torch.float32) for k, v in self._slots.items()
        }
        Path(out_pt_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(out_dict, out_pt_path)
        return {"saved_path": out_pt_path, "num_tensors": len(out_dict)}


def _vllm_key_to_ckpt_prefixes(vllm_hook_name: str) -> list[str]:
    """Map vLLM runtime module name to checkpoint `.safetensors` tensor prefixes sharing that input Gram."""
    # Example vllm_hook_name:
    #   `language_model.model.layers.0.linear_attn.in_proj_qkvz`
    #   `language_model.model.layers.0.linear_attn.out_proj`
    #   `language_model.model.layers.3.self_attn.qkv_proj`
    #   `language_model.model.layers.3.self_attn.o_proj`
    m_idx = vllm_hook_name.find("layers.")
    if m_idx < 0:
        return []
    tail = vllm_hook_name[m_idx:]  # `layers.{i}...`
    parts = tail.split(".")
    layer_id = parts[1]
    block_kind = parts[2]
    proj_kind = parts[3]
    base = f"model.language_model.layers.{layer_id}.{block_kind}"
    if block_kind == "linear_attn" and proj_kind == "in_proj_qkvz":
        return [f"{base}.in_proj_qkv", f"{base}.in_proj_z"]
    if block_kind == "linear_attn" and proj_kind == "out_proj":
        return [f"{base}.out_proj"]
    if block_kind == "self_attn" and proj_kind == "qkv_proj":
        return [f"{base}.q_proj", f"{base}.k_proj", f"{base}.v_proj"]
    if block_kind == "self_attn" and proj_kind == "o_proj":
        return [f"{base}.o_proj"]
    return []


def collect_grams_via_vllm(
    model_dir: str,
    calib_jsonl: Path,
    dev_jsonl: Path,
    out_calib_pt: Path,
    out_dev_pt: Path,
) -> None:
    """Run offline vLLM engine once to collect exact modality-weighted Calibration & Dev Gram matrices."""
    from PIL import Image
    from vllm import LLM, SamplingParams

    def _validate_frozen_corpus(
        jsonl_path: Path, expected_sha256: str | None = None
    ) -> dict[str, list[dict[str, Any]]]:
        if expected_sha256:
            actual_sha = hashlib.sha256(jsonl_path.read_bytes()).hexdigest()
            if actual_sha != expected_sha256:
                raise ValueError(
                    f"SHA-256 mismatch on {jsonl_path}: {actual_sha} != {expected_sha256}"
                )
        rows = [
            json.loads(line)
            for line in jsonl_path.read_text(encoding="utf-8").split("\n")
            if line.strip()
        ]
        by_cat: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            kind = r.get("kind")
            if kind not in ("text", "image", "multi_image", "video"):
                raise ValueError(f"Unknown sample kind `{kind}` in {jsonl_path}")
            if kind in ("image", "multi_image"):
                for p in r["image_paths"]:
                    rp = Path(p) if Path(p).is_absolute() else (jsonl_path.parent / p)
                    if not rp.is_file():
                        raise FileNotFoundError(f"Missing calibration image: {rp}")
            by_cat.setdefault(r["category"], []).append(r)
        if set(by_cat.keys()) != set(MODALITY_WEIGHTS.keys()):
            raise ValueError(
                f"Corpus categories {sorted(by_cat)} != required MODALITY_WEIGHTS {sorted(MODALITY_WEIGHTS)}"
            )
        return by_cat

    manifest_p = calib_jsonl.parent / "corpus_manifest.json"
    cal_sha: str | None = None
    dev_sha: str | None = None
    if manifest_p.is_file():
        cm = json.loads(manifest_p.read_text(encoding="utf-8"))
        cal_sha = (cm.get("calib_corpus") or {}).get("sha256")
        dev_sha = (cm.get("dev_corpus") or {}).get("sha256")
    cal_by_cat = _validate_frozen_corpus(calib_jsonl, cal_sha)
    dev_by_cat = _validate_frozen_corpus(dev_jsonl, dev_sha)

    llm = LLM(
        model=model_dir,
        dtype="bfloat16",
        max_model_len=32768,
        max_num_seqs=1,
        max_num_batched_tokens=4096,
        enforce_eager=True,
        enable_prefix_caching=False,
        mamba_ssm_cache_dtype="float32",
        limit_mm_per_prompt={"image": 4, "video": 1},
        mm_processor_kwargs={"images_kwargs": {"max_pixels": 4194304}},
        engram_config={"cpu_offload": True, "dp_shared_memory": False, "use_thp": True},
        worker_extension_cls="vllm_native_gram_and_export.GramWorkerExtension",
    )
    hook_info = llm.collective_rpc("setup_gram_hooks", args=(16384,))
    print("Installed worker Gram hooks:", hook_info, flush=True)
    if not hook_info or hook_info[0].get("num_hooked_modules") != 96:
        raise RuntimeError(
            f"Expected 96 Gram hooks (72 GDN + 24 QSA), got: {hook_info}"
        )
    sp = SamplingParams(temperature=0.0, max_tokens=1)

    def _run_corpus(
        jsonl_path: Path, by_cat: dict[str, list[dict[str, Any]]], out_pt: Path
    ) -> None:
        present_w_sum = sum(MODALITY_WEIGHTS[c] for c in MODALITY_WEIGHTS)
        first = True
        for cat_name, weight in MODALITY_WEIGHTS.items():
            items = by_cat[cat_name]
            norm_w = weight / present_w_sum
            llm.collective_rpc("begin_category", args=(norm_w, first))
            first = False
            t0 = time.time()
            for item in items:
                kind = item["kind"]
                if kind == "text":
                    llm.generate(
                        [{"prompt": item["prompt"]}], sampling_params=sp, use_tqdm=False
                    )
                elif kind in ("image", "multi_image"):
                    resolved_paths = [
                        (Path(p) if Path(p).is_absolute() else (jsonl_path.parent / p))
                        for p in item["image_paths"]
                    ]
                    imgs = [Image.open(rp).convert("RGB") for rp in resolved_paths]
                    if item["prompt"].startswith("<|im_start|>"):
                        prompt = item["prompt"]
                    else:
                        placeholders = "".join(
                            "<|vision_start|><|image_pad|><|vision_end|>" for _ in imgs
                        )
                        prompt = f"<|im_start|>user\n{placeholders}\n{item['prompt']}<|im_end|>\n<|im_start|>assistant\n"
                    mm_img: Any = imgs[0] if len(imgs) == 1 else imgs
                    llm.generate(
                        [{"prompt": prompt, "multi_modal_data": {"image": mm_img}}],
                        sampling_params=sp,
                        use_tqdm=False,
                    )
                elif kind == "video":
                    # Feed video via chat interface so native video processor samples frames identically to serving
                    b64_v = base64.b64encode(
                        Path(item["video_path"]).read_bytes()
                    ).decode("ascii")
                    llm.chat(
                        messages=[
                            {
                                "role": "user",
                                "content": [
                                    {
                                        "type": "video_url",
                                        "video_url": {
                                            "url": f"data:video/mp4;base64,{b64_v}"
                                        },
                                    },
                                    {"type": "text", "text": item["prompt"]},
                                ],
                            }
                        ],
                        sampling_params=sp,
                        use_tqdm=False,
                    )
            fin = llm.collective_rpc("finish_category")
            print(
                f"Finished category `{cat_name}` ({len(items)} items, weight={norm_w:.3f}) in {time.time() - t0:.1f}s -> {fin}",
                flush=True,
            )
        saved = llm.collective_rpc("dump_master_grams", args=(str(out_pt),))
        print("Saved Master Grams:", saved, flush=True)

    _run_corpus(calib_jsonl, cal_by_cat, out_calib_pt)
    _run_corpus(dev_jsonl, dev_by_cat, out_dev_pt)


def export_gptq_checkpoint(
    src_model_dir: Path,
    dst_model_dir: Path,
    mtp_w4_dir: Path,
    calib_grams_pt: Path,
    dev_grams_pt: Path,
    exempt_all_qsa: bool = False,
    exempt_topk_qsa: int = 0,
) -> dict[str, Any]:
    """Quantize GDN (+ non-exempt QSA) on GPU using GPTQ+BF16 scales and stream-export shards cleanly."""
    import torch
    from gptq_w8_bf16scale import (
        gptq_quantize_w8_bf16scale,
        pack_autogptq_w8_sym,
        unpack_and_verify_autogptq_w8_sym,
    )
    from safetensors import safe_open
    from safetensors.torch import save_file

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dst_model_dir.resolve() in (src_model_dir.resolve(), mtp_w4_dir.resolve()):
        raise ValueError(
            "dst_model_dir must be distinct from src_model_dir and mtp_w4_dir"
        )
    if not (mtp_w4_dir / "model_extra_tensors.safetensors").is_file():
        raise FileNotFoundError(
            f"Missing W4A16 MTP shard in {mtp_w4_dir / 'model_extra_tensors.safetensors'}"
        )

    raw_cal: dict[str, torch.Tensor] = torch.load(
        calib_grams_pt, map_location="cpu", weights_only=True
    )
    raw_dev: dict[str, torch.Tensor] = torch.load(
        dev_grams_pt, map_location="cpu", weights_only=True
    )
    if len(raw_cal) != 96 or set(raw_cal.keys()) != set(raw_dev.keys()):
        raise RuntimeError(
            f"Expected 96 matching calibration/dev Gram keys, got cal={len(raw_cal)}, dev={len(raw_dev)}"
        )

    prefix_to_cal: dict[str, torch.Tensor] = {}
    prefix_to_dev: dict[str, torch.Tensor] = {}
    for hk, g_ten in raw_cal.items():
        for pref in _vllm_key_to_ckpt_prefixes(hk):
            prefix_to_cal[pref] = g_ten
            prefix_to_dev[pref] = raw_dev[hk]
    if len(prefix_to_cal) != 156:
        raise RuntimeError(
            f"Expected 156 attention matrices (108 GDN + 48 QSA), got {len(prefix_to_cal)}"
        )

    # Read index from mtp_w4_dir so `model_extra_tensors.safetensors` (W4A16 MTP) is natively indexed
    # and the retired BF16 MTP shard `model-00002-of-00017.safetensors` is excluded!
    base_index = json.loads(
        (mtp_w4_dir / "model.safetensors.index.json").read_text(encoding="utf-8")
    )
    weight_map: dict[str, str] = dict(base_index["weight_map"])

    # Optionally rank the 12 QSA layers by dev output sensitivity if `exempt_topk_qsa > 0`
    exempt_qsa_layer_ids: set[int] = set()
    qsa_layer_ids = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47]
    if exempt_all_qsa:
        exempt_qsa_layer_ids = set(qsa_layer_ids)

    # First pass: quantize all target matrices on GPU, keeping packed CPU tensors & layer sensitivity table
    packed_replacements: dict[str, dict[str, torch.Tensor]] = {}
    layer_reports: list[dict[str, Any]] = []
    qsa_layer_err_sum: dict[int, float] = {}

    # Group target prefixes by source shard to read each source shard only once during quantization
    shard_to_prefixes: dict[str, list[str]] = {}
    for pref in sorted(prefix_to_cal.keys()):
        is_qsa = ".self_attn." in pref
        lid = int(pref.split(".layers.")[1].split(".")[0])
        if is_qsa and lid in exempt_qsa_layer_ids:
            continue
        w_key = f"{pref}.weight"
        if w_key not in weight_map:
            raise KeyError(
                f"Expected attention tensor `{w_key}` missing from {mtp_w4_dir} index"
            )
        shard_to_prefixes.setdefault(weight_map[w_key], []).append(pref)

    for shard_name, prefs in sorted(shard_to_prefixes.items()):
        shard_path = (mtp_w4_dir / shard_name).resolve()
        with safe_open(shard_path, framework="pt", device="cpu") as sf:
            for pref in prefs:
                w_bf16 = sf.get_tensor(f"{pref}.weight").to(device)
                g_cal = prefix_to_cal[pref].to(device)
                g_dev = prefix_to_dev[pref].to(device)
                if (not torch.isfinite(g_cal).all()) or float(
                    g_cal.diagonal().sum().item()
                ) <= 0.0:
                    raise ValueError(f"Invalid or zero calibration Gram for `{pref}`")
                if (not torch.isfinite(g_dev).all()) or float(
                    g_dev.diagonal().sum().item()
                ) <= 0.0:
                    raise ValueError(f"Invalid or zero dev Gram for `{pref}`")

                r_nat = gptq_quantize_w8_bf16scale(
                    w_bf16, g_cal, within_group_act_order=False
                )
                r_act = gptq_quantize_w8_bf16scale(
                    w_bf16, g_cal, within_group_act_order=True
                )

                def _dev_rel_err(
                    w_ref: torch.Tensor, w_hat: torch.Tensor, g_eval: torch.Tensor
                ) -> float:
                    w32 = w_ref.float()
                    dw = w32 - w_hat
                    num = float(((dw @ g_eval) * dw).sum().item())
                    den = max(
                        1e-12,
                        float(((w32 @ g_eval) * w32).sum().item()),
                    )
                    return num / den

                err_nat = _dev_rel_err(w_bf16, r_nat["w_hat_f32"], g_dev)
                err_act = _dev_rel_err(w_bf16, r_act["w_hat_f32"], g_dev)
                best = r_act if err_act <= err_nat else r_nat
                best_dev_err = min(err_act, err_nat)

                pk = pack_autogptq_w8_sym(best["q_int"], best["scales_bf16"])
                unpack_and_verify_autogptq_w8_sym(pk, best["q_int"], best["w_hat_f32"])
                packed_replacements[pref] = {k: v.cpu() for k, v in pk.items()}

                lid = int(pref.split(".layers.")[1].split(".")[0])
                if ".self_attn." in pref:
                    qsa_layer_err_sum[lid] = (
                        qsa_layer_err_sum.get(lid, 0.0) + best_dev_err
                    )

                rep = {
                    "prefix": pref,
                    "dev_rel_mse_nat": err_nat,
                    "dev_rel_mse_act": err_act,
                    "dev_output_snr_db": round(
                        -10.0 * math.log10(max(1e-12, best_dev_err)), 3
                    ),
                    "picked_within_group_act_order": bool(err_act <= err_nat),
                }
                layer_reports.append(rep)
                print(
                    f"[GPTQ-W8] {pref}: dev_SNR={rep['dev_output_snr_db']} dB (act_order={rep['picked_within_group_act_order']})",
                    flush=True,
                )
                del w_bf16, g_cal, g_dev, r_nat, r_act, best

    if (not exempt_all_qsa) and exempt_topk_qsa > 0 and qsa_layer_err_sum:
        ranked_qsa = sorted(
            qsa_layer_err_sum.items(), key=lambda kv: kv[1], reverse=True
        )
        chosen_exempt = {lid for lid, _ in ranked_qsa[:exempt_topk_qsa]}
        print(
            f"Exempting top-{exempt_topk_qsa} most sensitive QSA layers to native BF16: {sorted(chosen_exempt)}",
            flush=True,
        )
        for pref in list(packed_replacements.keys()):
            if (
                ".self_attn." in pref
                and int(pref.split(".layers.")[1].split(".")[0]) in chosen_exempt
            ):
                del packed_replacements[pref]
        exempt_qsa_layer_ids = chosen_exempt

    # Second pass: write destination directory cleanly one shard at a time from mtp_w4_dir shard list
    dst_model_dir.mkdir(parents=True, exist_ok=True)
    modified_shards = {weight_map[f"{pref}.weight"] for pref in packed_replacements}

    all_shards = sorted(set(weight_map.values()))
    for shard_name in all_shards:
        src_shard = (mtp_w4_dir / shard_name).resolve()
        if not src_shard.is_file():
            raise FileNotFoundError(f"Missing source shard: {src_shard}")
        dst_shard = dst_model_dir / shard_name
        if shard_name not in modified_shards:
            if dst_shard.exists() or dst_shard.is_symlink():
                dst_shard.unlink()
            os.symlink(src_shard, dst_shard)
            continue

        # Rewrite modified shard cleanly: zero stale `.weight` alongside `.qweight`!
        out_tensors: dict[str, torch.Tensor] = {}
        replaced_weight_keys = {
            f"{p}.weight"
            for p in packed_replacements
            if weight_map[f"{p}.weight"] == shard_name
        }
        with safe_open(src_shard, framework="pt", device="cpu") as sf:
            shard_keys = list(sf.keys())
            for k in shard_keys:
                if k in replaced_weight_keys:
                    pref = k[: -len(".weight")]
                    for sub_k, sub_t in packed_replacements[pref].items():
                        full_k = f"{pref}.{sub_k}"
                        out_tensors[full_k] = sub_t
                else:
                    out_tensors[k] = sf.get_tensor(k)

        tmp_shard = dst_model_dir / f".tmp_{shard_name}"
        save_file(out_tensors, str(tmp_shard), metadata={"format": "pt"})
        os.chmod(tmp_shard, 0o644)
        tmp_shard.replace(dst_shard)
        sz = dst_shard.stat().st_size
        print(f"[SHARD WROTE] {shard_name} ({sz / (1024**3):.2f} GiB)", flush=True)
        del out_tensors

    # Symlink non-safetensors metadata/tokenizer files from mtp_w4_dir
    for p in sorted(mtp_w4_dir.iterdir()):
        if p.name in (
            "model.safetensors.index.json",
            "quantization_config.json",
            "config.json",
        ) or p.name.endswith(".safetensors"):
            continue
        dst_p = dst_model_dir / p.name
        if dst_p.exists() or dst_p.is_symlink():
            dst_p.unlink()
        os.symlink(p.resolve(), dst_p)

    # Rebuild model.safetensors.index.json directly from actual headers of every final destination shard!
    new_weight_map: dict[str, str] = {}
    total_byte_size = 0
    mtp_expert_packed_count = 0
    attn_w8_qweight_count = 0
    for shard_name in all_shards:
        dst_shard = dst_model_dir / shard_name
        with safe_open(dst_shard, framework="pt", device="cpu") as sf:
            dst_keys = list(sf.keys())
            for k in dst_keys:
                if k in new_weight_map:
                    raise ValueError(
                        f"Duplicate tensor `{k}` in `{shard_name}` and `{new_weight_map[k]}`"
                    )
                if k.startswith("mtp.layers.0.mlp.experts.") and k.endswith(".weight"):
                    raise RuntimeError(
                        f"Unexpected unquantized BF16 MTP expert tensor: {k}"
                    )
                if k.startswith("mtp.layers.0.mlp.experts.") and k.endswith(
                    (".qweight", ".scales", ".qzeros")
                ):
                    mtp_expert_packed_count += 1
                if (".linear_attn." in k or ".self_attn." in k) and k.endswith(
                    ".qweight"
                ):
                    attn_w8_qweight_count += 1
                sl = sf.get_slice(k)
                dtype_str = sl.get_dtype()
                elem_bytes = {
                    "BF16": 2,
                    "F16": 2,
                    "F32": 4,
                    "I32": 4,
                    "I64": 8,
                    "I8": 1,
                    "U8": 1,
                    "BOOL": 1,
                }.get(dtype_str, 2)
                n_elems = 1
                for d in sl.get_shape():
                    n_elems *= int(d)
                total_byte_size += n_elems * elem_bytes
                new_weight_map[k] = shard_name

    expected_w8 = 156 - 4 * len(exempt_qsa_layer_ids)
    if mtp_expert_packed_count != 4608:
        raise RuntimeError(
            f"Expected 4,608 packed W4 MTP expert tensors (512*3*3), got {mtp_expert_packed_count}"
        )
    if attn_w8_qweight_count != expected_w8:
        raise RuntimeError(
            f"Expected {expected_w8} W8 attention .qweight tensors, got {attn_w8_qweight_count}"
        )
    for lid in qsa_layer_ids:
        idx_k = (
            f"model.language_model.layers.{lid}.self_attn.indexer.index_qk_proj.weight"
        )
        if idx_k in weight_map and idx_k not in new_weight_map:
            raise RuntimeError(f"QSA BF16 indexer `{idx_k}` lost during export!")

    # P1-5 independent post-export dequantization & matmul verification across 4 representative projections
    verify_probes = [
        "model.language_model.layers.0.linear_attn.in_proj_qkv",
        "model.language_model.layers.0.linear_attn.out_proj",
    ]
    non_exempt_qsa = [i for i in qsa_layer_ids if i not in exempt_qsa_layer_ids]
    if non_exempt_qsa:
        q0 = non_exempt_qsa[0]
        verify_probes.extend(
            [
                f"model.language_model.layers.{q0}.self_attn.q_proj",
                f"model.language_model.layers.{q0}.self_attn.o_proj",
            ]
        )
    torch.manual_seed(20261220)
    for v_pref in verify_probes:
        sh_dst = dst_model_dir / new_weight_map[f"{v_pref}.qweight"]
        sh_src = (mtp_w4_dir / weight_map[f"{v_pref}.weight"]).resolve()
        with (
            safe_open(sh_dst, framework="pt", device="cpu") as sf_d,
            safe_open(sh_src, framework="pt", device="cpu") as sf_s,
        ):
            qw = sf_d.get_tensor(f"{v_pref}.qweight").to(device)
            sc = sf_d.get_tensor(f"{v_pref}.scales").to(device)
            qz = sf_d.get_tensor(f"{v_pref}.qzeros").to(device)
            w_orig = sf_s.get_tensor(f"{v_pref}.weight").to(device).float()
            assert sc.dtype == torch.bfloat16, (
                f"Expected BF16 scales on {v_pref}, got {sc.dtype}"
            )
            # Unpack packed int32 qweight [K//4, N] -> uint8 [K, N] -> signed [-128, 127] (offset 128 since qz=0x7F7F7F7F => zp+1=128)
            k_pack, n_out = qw.shape
            k_dim = k_pack * 4
            u8 = torch.empty((k_dim, n_out), dtype=torch.int32, device=device)
            for b in range(4):
                u8[b::4, :] = (qw >> (8 * b)) & 0xFF
            zp_u8 = ((qz[0, 0].item()) & 0xFF) + 1
            q_signed = u8.float() - float(zp_u8)
            sc_exp = sc.float().repeat_interleave(128, dim=0)
            w_deq = (q_signed * sc_exp).T  # [N, K]
            x_probe = torch.randn((32, k_dim), device=device, dtype=torch.float32)
            y_orig = x_probe @ w_orig.T
            y_deq = x_probe @ w_deq.T
            cos_sim = float(
                torch.nn.functional.cosine_similarity(
                    y_orig.flatten(), y_deq.flatten(), dim=0
                ).item()
            )
            if cos_sim < 0.999:
                raise RuntimeError(
                    f"Post-export matmul cosine similarity too low on {v_pref}: {cos_sim:.6f}"
                )
            print(
                f"[VERIFY-EXPORT] {v_pref}: BF16 scales verified, random-probe matmul cos_sim={cos_sim:.6f}",
                flush=True,
            )

    # Write verified index, quantization_config.json, and config.json (both prefix aliases synchronized!)
    new_index = {
        "metadata": {"total_size": total_byte_size},
        "weight_map": dict(sorted(new_weight_map.items())),
    }
    (dst_model_dir / "model.safetensors.index.json").write_text(
        json.dumps(new_index, indent=2) + "\n", encoding="utf-8"
    )

    write_synced_quant_configs(
        mtp_w4_dir=mtp_w4_dir,
        dst_model_dir=dst_model_dir,
        all_attn_prefixes=sorted(prefix_to_cal.keys()),
        quantized_w8_prefixes=set(packed_replacements.keys()),
        qsa_layer_ids=qsa_layer_ids,
    )

    active_reports = [r for r in layer_reports if r["prefix"] in packed_replacements]
    export_summary = {
        "dst_model_dir": str(dst_model_dir),
        "quantized_matrix_count": len(packed_replacements),
        "exempt_qsa_layer_ids": sorted(exempt_qsa_layer_ids),
        "modified_shard_count": len(modified_shards),
        "mean_dev_output_snr_db": round(
            sum(r["dev_output_snr_db"] for r in active_reports)
            / max(1, len(active_reports)),
            3,
        ),
        "layer_reports": layer_reports,
    }
    (dst_model_dir / "gptq_v2_export_report.json").write_text(
        json.dumps(export_summary, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"EXPORT COMPLETE: {len(packed_replacements)} W8 matrices across {len(modified_shards)} shards, "
        f"mean held-out dev SNR = {export_summary['mean_dev_output_snr_db']} dB!",
        flush=True,
    )
    return export_summary


def build_vllm_inc_extra_config(
    base_extra: dict[str, Any],
    all_attn_prefixes: list[str],
    quantized_w8_prefixes: set[str],
    qsa_layer_ids: list[int],
) -> dict[str, Any]:
    """Build vLLM v0.35.0 INCConfig `extra_config` compatible with fused GDN/QSA & BF16 MTP self_attn."""
    ec = dict(base_extra)
    # Remove broad attention wildcards that force fused `in_proj_qkvz` to UnquantizedLinearMethod in vLLM v0.35.0
    ec.pop(".*linear_attn.*", None)
    ec.pop(".*self_attn.*", None)

    w8_entry = {"bits": 8, "group_size": 128, "sym": True, "data_type": "int"}
    bf16_fp = {"bits": 16, "data_type": "fp"}
    bf16_float = {"bits": 16, "data_type": "float"}

    # Explicit BF16 protection for GDN decay/beta projections, QSA indexer, and MTP draft-head self_attn
    for rx, val in (
        (".*in_proj_a.*", bf16_float),
        (".*in_proj_b.*", bf16_float),
        (".*in_proj_ba.*", bf16_float),
        (".*indexer.*", bf16_float),
        (".*mtp\\.layers\\.0\\.self_attn.*", bf16_fp),
        ("mtp\\..*self_attn.*", bf16_fp),
    ):
        ec[rx] = dict(val)

    # MTP draft-head self_attn aliases in vLLM (main model layer 0 is GDN linear_attn, never self_attn)
    for mtp_base in (
        "mtp.layers.0.self_attn",
        "language_model.model.layers.48.self_attn",
        "model.layers.48.self_attn",
        "language_model.model.layers.0.self_attn",
        "model.layers.0.self_attn",
        "model.language_model.layers.0.self_attn",
    ):
        for sfx in (
            "",
            ".indexer",
            ".indexer.index_qk_proj",
            ".q_proj",
            ".k_proj",
            ".v_proj",
            ".qkv_proj",
            ".o_proj",
        ):
            ec[f"{mtp_base}{sfx}"] = dict(bf16_fp)

    for lid in range(48):
        if lid in qsa_layer_ids:
            for root in ("model.language_model.layers", "language_model.model.layers"):
                ec[f"{root}.{lid}.self_attn.indexer"] = dict(bf16_fp)
                ec[f"{root}.{lid}.self_attn.indexer.index_qk_proj"] = dict(bf16_fp)
        else:
            for root in ("model.language_model.layers", "language_model.model.layers"):
                ec[f"{root}.{lid}.linear_attn.in_proj_a"] = dict(bf16_fp)
                ec[f"{root}.{lid}.linear_attn.in_proj_b"] = dict(bf16_fp)
                ec[f"{root}.{lid}.linear_attn.in_proj_ba"] = dict(bf16_fp)

    for pref in all_attn_prefixes:
        alt_pref = pref.replace("model.language_model.", "language_model.model.", 1)
        entry = w8_entry if pref in quantized_w8_prefixes else bf16_float
        ec[pref] = dict(entry)
        ec[alt_pref] = dict(entry)
        if pref.endswith(".linear_attn.in_proj_qkv"):
            fused_p = pref[: -len("in_proj_qkv")] + "in_proj_qkvz"
            ec[fused_p] = dict(entry)
            ec[fused_p.replace("model.language_model.", "language_model.model.", 1)] = (
                dict(entry)
            )
        elif pref.endswith(".self_attn.q_proj"):
            fused_q = pref[: -len("q_proj")] + "qkv_proj"
            ec[fused_q] = dict(entry)
            ec[fused_q.replace("model.language_model.", "language_model.model.", 1)] = (
                dict(entry)
            )

    return ec


def write_synced_quant_configs(
    mtp_w4_dir: Path,
    dst_model_dir: Path,
    all_attn_prefixes: list[str],
    quantized_w8_prefixes: set[str],
    qsa_layer_ids: list[int],
) -> None:
    base_qcfg = json.loads(
        (mtp_w4_dir / "quantization_config.json").read_text(encoding="utf-8")
    )
    base_cfg = json.loads((mtp_w4_dir / "config.json").read_text(encoding="utf-8"))
    new_ec = build_vllm_inc_extra_config(
        base_qcfg.get("extra_config", {}),
        all_attn_prefixes,
        quantized_w8_prefixes,
        qsa_layer_ids,
    )
    base_qcfg["extra_config"] = new_ec
    base_cfg["quantization_config"]["extra_config"] = dict(new_ec)
    (dst_model_dir / "quantization_config.json").write_text(
        json.dumps(base_qcfg, indent=2) + "\n", encoding="utf-8"
    )
    (dst_model_dir / "config.json").write_text(
        json.dumps(base_cfg, indent=2) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_corp = sub.add_parser("build-corpus")
    p_corp.add_argument("--out-dir", type=Path, required=True)
    p_corp.add_argument("--video-dir", type=Path, required=True)

    p_col = sub.add_parser("collect-grams")
    p_col.add_argument("--model-dir", type=str, required=True)
    p_col.add_argument("--calib-jsonl", type=Path, required=True)
    p_col.add_argument("--dev-jsonl", type=Path, required=True)
    p_col.add_argument("--out-calib-pt", type=Path, required=True)
    p_col.add_argument("--out-dev-pt", type=Path, required=True)

    p_exp = sub.add_parser("export-checkpoint")
    p_exp.add_argument("--src-model-dir", type=Path, required=True)
    p_exp.add_argument("--dst-model-dir", type=Path, required=True)
    p_exp.add_argument("--mtp-w4-dir", type=Path, required=True)
    p_exp.add_argument("--calib-grams-pt", type=Path, required=True)
    p_exp.add_argument("--dev-grams-pt", type=Path, required=True)
    p_exp.add_argument("--exempt-all-qsa", action="store_true")
    p_exp.add_argument("--exempt-topk-qsa", type=int, default=0)

    p_patch = sub.add_parser("patch-qconfig")
    p_patch.add_argument("--mtp-w4-dir", type=Path, required=True)
    p_patch.add_argument("--dst-model-dir", type=Path, required=True)

    args = parser.parse_args()
    if args.cmd == "build-corpus":
        raise RuntimeError(
            "Obsolete synthetic build-corpus disabled; use scripts/build_public_calib_corpus.py and frozen calib_public_v2/."
        )
    elif args.cmd == "collect-grams":
        collect_grams_via_vllm(
            args.model_dir,
            args.calib_jsonl,
            args.dev_jsonl,
            args.out_calib_pt,
            args.out_dev_pt,
        )
    elif args.cmd == "export-checkpoint":
        export_gptq_checkpoint(
            args.src_model_dir,
            args.dst_model_dir,
            args.mtp_w4_dir,
            args.calib_grams_pt,
            args.dev_grams_pt,
            args.exempt_all_qsa,
            args.exempt_topk_qsa,
        )
    elif args.cmd == "patch-qconfig":
        rep = json.loads(
            (args.dst_model_dir / "gptq_v2_export_report.json").read_text(
                encoding="utf-8"
            )
        )
        all_prefs = [r["prefix"] for r in rep["layer_reports"]]
        q_prefs = {
            r["prefix"]
            for r in rep["layer_reports"]
            if not r.get("exempted_to_bf16", False)
        }
        qsa_ids = sorted(
            {
                int(p.split(".layers.")[1].split(".")[0])
                for p in all_prefs
                if ".self_attn." in p
            }
        )
        write_synced_quant_configs(
            mtp_w4_dir=args.mtp_w4_dir,
            dst_model_dir=args.dst_model_dir,
            all_attn_prefixes=all_prefs,
            quantized_w8_prefixes=q_prefs,
            qsa_layer_ids=qsa_ids,
        )
        print(
            f"PATCHED quantization_config.json & config.json ({len(q_prefs)} W8 attention matrices, qsa_ids={qsa_ids})",
            flush=True,
        )


if __name__ == "__main__":
    main()
