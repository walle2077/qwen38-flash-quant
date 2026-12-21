#!/usr/bin/env python3
# Excludes competition `MATH` sources (which overlap `MathVision`) and deduplicates both 256-item
# calibration and 32-item held-out dev sets against cached evaluation splits via normalized prefix,
# 13-gram Jaccard, image SHA-256, and 8x8 perceptual aHash.
from __future__ import annotations

import argparse
import contextlib
import glob
import hashlib
import io
import json
import random
import re
from pathlib import Path
from typing import Any

import jinja2
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from PIL import Image
from pyarrow import ipc

PUBLIC_MODALITY_WEIGHTS: dict[str, float] = {
    "prose_code_long": 0.25,
    "chat_math_reasoning": 0.25,
    "tool_function_calling": 0.15,
    "natural_photo_vqa": 0.12,
    "chart_table_ocr": 0.12,
    "science_geometry_diagram": 0.11,
}


def normalize_text_for_dedup(text: str) -> str:
    s = re.sub(r"\[asy\].*?\[/asy\]", " ", text, flags=re.DOTALL | re.IGNORECASE)
    s = re.sub(r"<\|[^>]+?\|>", " ", s)
    s = re.sub(r"\s+", " ", s).strip().lower()
    return s


def word_shingles(norm_text: str, k: int = 13) -> set[str]:
    words = re.findall(r"[a-z0-9]+", norm_text)
    if len(words) < k:
        return {" ".join(words)} if len(words) >= 6 else set()
    return {" ".join(words[i : i + k]) for i in range(len(words) - k + 1)}


def image_ahash64(img: Image.Image) -> int:
    small = img.convert("L").resize((8, 8), resample=Image.Resampling.BILINEAR)
    px = list(small.getdata())
    avg = sum(px) / 64.0
    bits = 0
    for idx, val in enumerate(px):
        if val >= avg:
            bits |= 1 << idx
    return bits


def hamming64(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def load_eval_fingerprints(
    cache_root: Path,
) -> tuple[set[str], set[str], set[str], list[int]]:
    """Collect normalized prompt prefixes, 13-word shingles, image SHA-256, and image aHash64 from cached eval sets."""
    eval_prefixes: set[str] = set()
    eval_shingles: set[str] = set()
    eval_img_sha256: set[str] = set()
    eval_img_ahashes: list[int] = []

    patterns = [
        "*aime*",
        "*ifbench*",
        "*ifeval*",
        "*gpqa*",
        "*livecodebench*",
        "*real_world_qa*",
        "*math_vision*",
    ]
    seen_files: set[str] = set()
    for pat in patterns:
        for fp in sorted(
            glob.glob(str(cache_root / pat / "**" / "*.arrow"), recursive=True)
            + glob.glob(str(cache_root / pat / "**" / "*.parquet"), recursive=True)
        ):
            if fp in seen_files:
                continue
            seen_files.add(fp)
            try:
                if fp.endswith(".arrow"):
                    with pa.memory_map(fp, "r") as src:
                        tbl = ipc.open_stream(src).read_all()
                else:
                    tbl = pq.read_table(fp)
            except (OSError, ValueError, pa.ArrowInvalid):
                continue

            for col in tbl.column_names:
                cl = col.lower()
                if any(
                    k in cl for k in ("question", "prompt", "problem", "query", "input")
                ):
                    for val in tbl[col].to_pylist():
                        if isinstance(val, str) and len(val.strip()) >= 25:
                            nt = normalize_text_for_dedup(val)
                            if len(nt) >= 30:
                                eval_prefixes.add(nt[:120])
                            for sh in list(word_shingles(nt, 13))[:40]:
                                eval_shingles.add(sh)
                elif "image" in cl:
                    # Only fingerprint testmini for math_vision (304 items) and all 765 for real_world_qa
                    if "math_vision" in fp and "testmini" not in fp:
                        continue
                    for val in tbl[col].to_pylist():
                        raw_b = (
                            val.get("bytes")
                            if isinstance(val, dict)
                            else (val if isinstance(val, bytes) else None)
                        )
                        if raw_b:
                            eval_img_sha256.add(hashlib.sha256(raw_b).hexdigest())
                            with contextlib.suppress(OSError, ValueError):
                                im = Image.open(io.BytesIO(raw_b))
                                eval_img_ahashes.append(image_ahash64(im))

    return eval_prefixes, eval_shingles, eval_img_sha256, eval_img_ahashes


def make_jinja_renderer(template_path: Path):
    env = jinja2.Environment(
        loader=jinja2.BaseLoader(),
        keep_trailing_newline=True,
        extensions=["jinja2.ext.loopcontrols"],
    )

    def _tojson(obj: Any) -> str:
        return json.dumps(obj, ensure_ascii=False)

    def _raise_exception(msg: str) -> str:
        raise ValueError(msg)

    env.filters["tojson"] = _tojson
    tmpl = env.from_string(template_path.read_text(encoding="utf-8"))

    def render(
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        enable_thinking: bool = True,
        reasoning_effort: str = "xhigh",
    ) -> str:
        return tmpl.render(
            messages=messages,
            tools=tools,
            add_generation_prompt=False,
            enable_thinking=enable_thinking,
            preserve_thinking=True,
            reasoning_effort=reasoning_effort,
            add_vision_id=False,
            raise_exception=_raise_exception,
        )

    return render


def parse_hermes_tool_item(row: dict[str, Any], render_fn: Any) -> str | None:
    """Parse NousResearch/hermes-function-calling-v1 entry into structured messages + tools for native Jinja rendering."""
    convs = row.get("conversations") or []
    if not isinstance(convs, list) or len(convs) < 2:
        return None

    tools_list: list[dict[str, Any]] = []
    messages: list[dict[str, Any]] = []

    top_tools = row.get("tools")
    if isinstance(top_tools, list):
        tools_list = top_tools
    elif isinstance(top_tools, str) and top_tools.strip():
        with contextlib.suppress(ValueError, TypeError):
            parsed_top = json.loads(top_tools)
            if isinstance(parsed_top, list):
                tools_list = parsed_top
            elif isinstance(parsed_top, dict):
                tools_list = [parsed_top]

    for turn in convs:
        frm = turn.get("from", "")
        val = (turn.get("value") or "").strip()
        if not val:
            continue
        if frm == "system":
            if not tools_list:
                for raw_t in re.findall(
                    r"<tools>\s*(.*?)\s*</tools>", val, flags=re.DOTALL
                ):
                    raw_t = raw_t.strip()
                    if not raw_t:
                        continue
                    try:
                        parsed = json.loads(raw_t)
                    except (ValueError, TypeError):
                        parsed = None
                    if isinstance(parsed, list):
                        tools_list = parsed
                        break
                    if isinstance(parsed, dict):
                        tools_list = [parsed]
                        break
        elif frm in ("human", "user"):
            messages.append({"role": "user", "content": val})
        elif frm in ("gpt", "assistant"):
            tc_matches = re.findall(
                r"<tool_call>\s*(.*?)\s*</tool_call>", val, flags=re.DOTALL
            )
            thought = re.sub(
                r"<tool_call>.*?</tool_call>", "", val, flags=re.DOTALL
            ).strip()
            thought = re.sub(r"</?think>", "", thought).strip()
            if tc_matches:
                structured_tcs: list[dict[str, Any]] = []
                for tc_s in tc_matches:
                    try:
                        tc_obj = json.loads(tc_s)
                    except (ValueError, TypeError, KeyError):
                        tc_obj = None
                    if not isinstance(tc_obj, dict):
                        continue
                    fn_name = tc_obj.get("name") or (tc_obj.get("function") or {}).get(
                        "name"
                    )
                    fn_args = tc_obj.get("arguments")
                    if fn_args is None and isinstance(tc_obj.get("function"), dict):
                        fn_args = tc_obj["function"].get("arguments")
                    if isinstance(fn_args, str):
                        try:
                            fn_args = json.loads(fn_args)
                        except ValueError:
                            continue
                    if fn_name and isinstance(fn_args, dict):
                        structured_tcs.append(
                            {
                                "type": "function",
                                "function": {
                                    "name": str(fn_name),
                                    "arguments": fn_args,
                                },
                            }
                        )
                if not structured_tcs:
                    return None
                messages.append(
                    {
                        "role": "assistant",
                        "reasoning_content": thought
                        or "Determine the appropriate function and arguments required to fulfill the user's request.",
                        "content": "",
                        "tool_calls": structured_tcs,
                    }
                )
            else:
                messages.append(
                    {
                        "role": "assistant",
                        "reasoning_content": "Synthesize the returned tool observations into a clear final response.",
                        "content": thought or val,
                    }
                )
        elif frm == "tool":
            clean_tool = re.sub(r"</?tool_response>", "", val, flags=re.DOTALL).strip()
            messages.append({"role": "tool", "content": clean_tool})

    has_user = any(m["role"] == "user" for m in messages)
    has_tc = any(
        m["role"] == "assistant" and bool(m.get("tool_calls")) for m in messages
    )
    if not (has_user and has_tc and tools_list):
        return None
    try:
        return render_fn(
            messages=messages,
            tools=tools_list,
            enable_thinking=True,
            reasoning_effort="xhigh",
        )
    except (ValueError, TypeError, jinja2.TemplateError):
        return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--chat-template", type=Path, required=True)
    parser.add_argument(
        "--eval-cache-root",
        type=Path,
        default=Path.home() / ".cache" / "modelscope" / "hub" / "datasets",
    )
    args = parser.parse_args()

    out_dir = args.out_dir
    img_dir = out_dir / "public_calib_images"
    out_dir.mkdir(parents=True, exist_ok=True)
    img_dir.mkdir(parents=True, exist_ok=True)

    render_chat = make_jinja_renderer(args.chat_template)
    rng = random.Random(20261220)

    print(
        "1. Loading evaluation fingerprints for strict decontamination...", flush=True
    )
    ev_pref, ev_shing, ev_img_sha, ev_img_ahash = load_eval_fingerprints(
        args.eval_cache_root
    )
    print(
        f"   Loaded {len(ev_pref)} eval text prefixes, {len(ev_shing)} 13-gram shingles, "
        f"{len(ev_img_sha)} eval image SHA-256s ({len(ev_img_ahashes := ev_img_ahash)} perceptual hashes).",
        flush=True,
    )

    dropped_overlaps = 0

    def is_text_clean(raw_text: str) -> bool:
        nonlocal dropped_overlaps
        nt = normalize_text_for_dedup(raw_text)
        if len(nt) >= 30 and nt[:120] in ev_pref:
            dropped_overlaps += 1
            return False
        sh = word_shingles(nt, 13)
        if sh and (sh & ev_shing):
            dropped_overlaps += 1
            return False
        return True

    def save_verified_image(
        raw_bytes_or_pil: bytes | Image.Image, tag: str
    ) -> Path | None:
        nonlocal dropped_overlaps
        if isinstance(raw_bytes_or_pil, Image.Image):
            im = raw_bytes_or_pil.convert("RGB")
            buf = io.BytesIO()
            im.save(buf, format="PNG")
            raw_b = buf.getvalue()
        else:
            raw_b = raw_bytes_or_pil
            im = Image.open(io.BytesIO(raw_b)).convert("RGB")

        if im.width < 64 or im.height < 64:
            return None
        sha = hashlib.sha256(raw_b).hexdigest()
        if sha in ev_img_sha:
            dropped_overlaps += 1
            return None
        ah = image_ahash64(im)
        # Reject exact or near-identical perceptual hash (Hamming <= 2 on 64-bit aHash)
        for ref_ah in ev_img_ahashes:
            if hamming64(ah, ref_ah) <= 2:
                dropped_overlaps += 1
                return None

        out_p = img_dir / f"{tag}.png"
        im.save(out_p, format="PNG")
        return out_p

    print(
        "2. Downloading verified public `train` shards via hf_hub_download...",
        flush=True,
    )
    p_pile = hf_hub_download(
        "NeelNanda/pile-10k",
        "data/train-00000-of-00001-4746b8785c874cc7.parquet",
        repo_type="dataset",
    )
    p_ultra = hf_hub_download(
        "HuggingFaceH4/ultrachat_200k",
        "data/train_sft-00000-of-00003-a3ecf92756993583.parquet",
        repo_type="dataset",
    )
    p_gsm = hf_hub_download(
        "openai/gsm8k",
        "main/train-00000-of-00001.parquet",
        repo_type="dataset",
    )
    p_hermes = hf_hub_download(
        "NousResearch/hermes-function-calling-v1",
        "func-calling.json",
        repo_type="dataset",
    )
    p_chart = hf_hub_download(
        "HuggingFaceM4/ChartQA",
        "data/train-00000-of-00003-49492f364babfa44.parquet",
        repo_type="dataset",
    )
    p_sci = hf_hub_download(
        "derek-thomas/ScienceQA",
        "data/train-00000-of-00001-1028f23e353fbe3e.parquet",
        repo_type="dataset",
    )
    p_coco = hf_hub_download(
        "detection-datasets/coco",
        "data/train-00000-of-00040-67e35002d152155c.parquet",
        repo_type="dataset",
    )

    cal_items: list[dict[str, Any]] = []
    dev_items: list[dict[str, Any]] = []

    # --- Category 1: prose_code_long (64 cal + 8 dev from NeelNanda/pile-10k train) ---
    pile_texts = [
        t.strip()
        for t in pq.read_table(p_pile, columns=["text"])["text"].to_pylist()
        if isinstance(t, str) and len(t.strip()) >= 800 and is_text_clean(t)
    ]
    rng.shuffle(pile_texts)
    p_cur = 0
    # Need 14 long (~16K tok ≈ 60,000 chars: 12 cal + 2 dev) and 58 medium (~2K tok ≈ 7,500 chars: 52 cal + 6 dev)
    long_specs = [("cal", 60000)] * 12 + [("dev", 60000)] * 2
    med_specs = [("cal", 7500)] * 52 + [("dev", 7500)] * 6
    for idx, (split_tag, target_chars) in enumerate(long_specs + med_specs):
        chunks: list[str] = []
        c_len = 0
        while c_len < target_chars and p_cur < len(pile_texts):
            doc = pile_texts[p_cur]
            p_cur += 1
            chunks.append(doc)
            c_len += len(doc)
        merged = "\n\n".join(chunks)[: target_chars + 4000]
        rec = {
            "id": f"pile10k_{split_tag}_{idx:03d}",
            "category": "prose_code_long",
            "source_dataset": "NeelNanda/pile-10k (train)",
            "kind": "text",
            "prompt": merged,
        }
        (cal_items if split_tag == "cal" else dev_items).append(rec)

    # --- Category 2: chat_math_reasoning (64 cal + 8 dev = 36 ultrachat_200k train_sft + 36 gsm8k train) ---
    ultra_msgs_col = pq.read_table(p_ultra, columns=["messages"])[
        "messages"
    ].to_pylist()
    u_idxs = list(range(len(ultra_msgs_col)))
    rng.shuffle(u_idxs)
    u_collected: list[dict[str, Any]] = []
    for ui in u_idxs:
        if len(u_collected) >= 36:
            break
        m_list = ultra_msgs_col[ui]
        if not isinstance(m_list, list) or len(m_list) < 2:
            continue
        clean_msgs: list[dict[str, Any]] = []
        raw_concat = []
        for m in m_list[:6]:
            role = m.get("role")
            cnt = (m.get("content") or "").strip()
            if role in ("user", "assistant") and cnt:
                raw_concat.append(cnt)
                if role == "assistant":
                    # Split first paragraph as structured reasoning_content so native <think> path is calibrated
                    paras = [p.strip() for p in cnt.split("\n\n") if p.strip()]
                    rc = (
                        paras[0]
                        if len(paras) >= 2
                        else "Analyze the user's instructions and structure a thorough, accurate response."
                    )
                    clean_msgs.append(
                        {"role": "assistant", "reasoning_content": rc, "content": cnt}
                    )
                else:
                    clean_msgs.append({"role": "user", "content": cnt})
        full_raw = "\n".join(raw_concat)
        if (
            len(clean_msgs) >= 2
            and clean_msgs[0]["role"] == "user"
            and 800 <= len(full_raw) <= 18000
            and is_text_clean(full_raw)
        ):
            rendered = render_chat(
                clean_msgs, enable_thinking=True, reasoning_effort="xhigh"
            )
            u_collected.append(
                {
                    "id": f"ultrachat_{len(u_collected):03d}",
                    "category": "chat_math_reasoning",
                    "source_dataset": "HuggingFaceH4/ultrachat_200k (train_sft)",
                    "kind": "text",
                    "prompt": rendered,
                }
            )
    cal_items.extend(u_collected[:32])
    dev_items.extend(u_collected[32:36])

    gsm_tbl = pq.read_table(p_gsm, columns=["question", "answer"])
    gsm_rows = list(
        zip(gsm_tbl["question"].to_pylist(), gsm_tbl["answer"].to_pylist(), strict=True)
    )
    rng.shuffle(gsm_rows)
    g_collected: list[dict[str, Any]] = []
    for q_s, a_s in gsm_rows:
        if len(g_collected) >= 36:
            break
        if not (isinstance(q_s, str) and isinstance(a_s, str)):
            continue
        if not is_text_clean(q_s):
            continue
        parts = a_s.split("####")
        cot_steps = parts[0].strip()
        final_num = parts[1].strip() if len(parts) > 1 else a_s.strip()
        rendered = render_chat(
            [
                {"role": "user", "content": q_s.strip()},
                {
                    "role": "assistant",
                    "reasoning_content": cot_steps,
                    "content": f"Therefore, the final answer is \\boxed{{{final_num}}}.",
                },
            ],
            enable_thinking=True,
            reasoning_effort="xhigh",
        )
        g_collected.append(
            {
                "id": f"gsm8k_train_{len(g_collected):03d}",
                "category": "chat_math_reasoning",
                "source_dataset": "openai/gsm8k (main/train)",
                "kind": "text",
                "prompt": rendered,
            }
        )
    cal_items.extend(g_collected[:32])
    dev_items.extend(g_collected[32:36])

    # --- Category 3: tool_function_calling (32 cal + 4 dev from NousResearch/hermes-function-calling-v1) ---
    hermes_raw = json.loads(Path(p_hermes).read_text(encoding="utf-8"))
    rng.shuffle(hermes_raw)
    t_collected: list[dict[str, Any]] = []
    for h_row in hermes_raw:
        if len(t_collected) >= 36:
            break
        raw_s = json.dumps(h_row.get("conversations", []), ensure_ascii=False)
        if not is_text_clean(raw_s):
            continue
        rendered_tc = parse_hermes_tool_item(h_row, render_chat)
        if rendered_tc and len(rendered_tc) <= 20000:
            t_collected.append(
                {
                    "id": f"hermes_tool_{len(t_collected):03d}",
                    "category": "tool_function_calling",
                    "source_dataset": "NousResearch/hermes-function-calling-v1 (train)",
                    "kind": "text",
                    "prompt": rendered_tc,
                }
            )
    assert len(t_collected) == 36, f"Expected 36 tool items, got {len(t_collected)}"
    cal_items.extend(t_collected[:32])
    dev_items.extend(t_collected[32:36])

    # --- Category 4: natural_photo_vqa (32 cal + 4 dev from detection-datasets/coco train, incl. multi-image!) ---
    coco_tbl = pq.read_table(p_coco, columns=["image", "objects"])
    coco_imgs = coco_tbl["image"].to_pylist()
    coco_objs = coco_tbl["objects"].to_pylist()
    c_idxs = list(range(len(coco_imgs)))
    rng.shuffle(c_idxs)

    saved_coco_entries: list[tuple[Path, str]] = []
    for ci in c_idxs:
        if (
            len(saved_coco_entries) >= 52
        ):  # 31 single + 5 * 4-photo multi-image = 51 photos
            break
        im_dict = coco_imgs[ci]
        raw_b = im_dict.get("bytes") if isinstance(im_dict, dict) else None
        if not raw_b:
            continue
        p_out = save_verified_image(raw_b, f"coco_train_{len(saved_coco_entries):03d}")
        if p_out is None:
            continue
        obj_d = coco_objs[ci] if isinstance(coco_objs[ci], dict) else {}
        cats = obj_d.get("category") or []
        n_boxes = len(cats)
        desc = f"There are {n_boxes} annotated object regions detected in this real-world scene."
        saved_coco_entries.append((p_out, desc))

    coco_records: list[dict[str, Any]] = []
    # First 5 records are 4-image multi-image turns (4 in cal, 1 in dev)
    for mi in range(5):
        four = saved_coco_entries[mi * 4 : (mi + 1) * 4]
        mm_user_content: list[dict[str, Any]] = [{"type": "image"} for _ in four]
        mm_user_content.append(
            {
                "type": "text",
                "text": "Compare the four photographs, identifying the main objects, spatial arrangement, and scene context in each image.",
            }
        )
        summary_ans = " ".join(f"Image {k + 1}: {d}" for k, (_, d) in enumerate(four))
        rendered_mm = render_chat(
            [
                {"role": "user", "content": mm_user_content},
                {
                    "role": "assistant",
                    "reasoning_content": "Examine each of the four photographs in sequence and compare their visual elements.",
                    "content": summary_ans,
                },
            ],
            enable_thinking=True,
            reasoning_effort="xhigh",
        )
        coco_records.append(
            {
                "id": f"coco_multi4_{mi:03d}",
                "category": "natural_photo_vqa",
                "source_dataset": "detection-datasets/coco (train, 4-image)",
                "kind": "multi_image",
                "image_paths": [str(p.relative_to(out_dir)) for p, _ in four],
                "prompt": rendered_mm,
            }
        )

    for si, (p_im, desc) in enumerate(saved_coco_entries[20:51]):
        rendered_s = render_chat(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {
                            "type": "text",
                            "text": "Describe the objects, relative positions, and visual details visible in this photograph.",
                        },
                    ],
                },
                {
                    "role": "assistant",
                    "reasoning_content": "Scan the foreground and background regions of the photograph carefully.",
                    "content": desc,
                },
            ],
            enable_thinking=True,
            reasoning_effort="xhigh",
        )
        coco_records.append(
            {
                "id": f"coco_single_{si:03d}",
                "category": "natural_photo_vqa",
                "source_dataset": "detection-datasets/coco (train)",
                "kind": "image",
                "image_paths": [str(p_im.relative_to(out_dir))],
                "prompt": rendered_s,
            }
        )
    # 4 multi-image + 28 single = 32 cal; 1 multi-image + 3 single = 4 dev
    cal_items.extend(coco_records[:4] + coco_records[5:33])
    dev_items.extend([coco_records[4]] + coco_records[33:36])

    # --- Category 5: chart_table_ocr (32 cal + 4 dev from HuggingFaceM4/ChartQA train) ---
    ch_tbl = pq.read_table(p_chart, columns=["image", "query", "label"])
    ch_imgs = ch_tbl["image"].to_pylist()
    ch_qs = ch_tbl["query"].to_pylist()
    ch_ls = ch_tbl["label"].to_pylist()
    ch_idxs = list(range(len(ch_imgs)))
    rng.shuffle(ch_idxs)
    ch_collected: list[dict[str, Any]] = []
    for ci in ch_idxs:
        if len(ch_collected) >= 36:
            break
        q_txt = str(ch_qs[ci] or "").strip()
        lbl = ch_ls[ci]
        ans_txt = (
            ", ".join(str(x) for x in lbl)
            if isinstance(lbl, list)
            else str(lbl or "").strip()
        )
        im_d = ch_imgs[ci]
        raw_b = im_d.get("bytes") if isinstance(im_d, dict) else None
        if not (raw_b and q_txt and ans_txt and is_text_clean(q_txt)):
            continue
        p_out = save_verified_image(raw_b, f"chartqa_train_{len(ch_collected):03d}")
        if p_out is None:
            continue
        rendered_ch = render_chat(
            [
                {
                    "role": "user",
                    "content": [{"type": "image"}, {"type": "text", "text": q_txt}],
                },
                {
                    "role": "assistant",
                    "reasoning_content": f"Read the chart axes, legend, and data labels carefully to answer: {q_txt}",
                    "content": ans_txt,
                },
            ],
            enable_thinking=True,
            reasoning_effort="xhigh",
        )
        ch_collected.append(
            {
                "id": f"chartqa_train_{len(ch_collected):03d}",
                "category": "chart_table_ocr",
                "source_dataset": "HuggingFaceM4/ChartQA (train)",
                "kind": "image",
                "image_paths": [str(p_out.relative_to(out_dir))],
                "prompt": rendered_ch,
            }
        )
    assert len(ch_collected) == 36, (
        f"Expected 36 ChartQA items, got {len(ch_collected)}"
    )
    cal_items.extend(ch_collected[:32])
    dev_items.extend(ch_collected[32:36])

    # --- Category 6: science_geometry_diagram (32 cal + 4 dev from derek-thomas/ScienceQA train) ---
    sq_tbl = pq.read_table(
        p_sci,
        columns=[
            "image",
            "question",
            "choices",
            "answer",
            "hint",
            "lecture",
            "solution",
        ],
    )
    sq_rows = sq_tbl.to_pydict()
    n_sq = len(sq_rows["question"])
    sq_idxs = list(range(n_sq))
    rng.shuffle(sq_idxs)
    sq_collected: list[dict[str, Any]] = []
    for si in sq_idxs:
        if len(sq_collected) >= 36:
            break
        im_d = sq_rows["image"][si]
        raw_b = im_d.get("bytes") if isinstance(im_d, dict) else None
        if not raw_b:
            continue
        q_txt = str(sq_rows["question"][si] or "").strip()
        choices = sq_rows["choices"][si] or []
        ans_idx = sq_rows["answer"][si]
        hint = str(sq_rows["hint"][si] or "").strip()
        sol = str(sq_rows["solution"][si] or "").strip()
        lec = str(sq_rows["lecture"][si] or "").strip()
        if not (q_txt and choices and is_text_clean(q_txt)):
            continue
        p_out = save_verified_image(raw_b, f"scienceqa_train_{len(sq_collected):03d}")
        if p_out is None:
            continue
        opts_str = "\n".join(f"({chr(65 + k)}) {c}" for k, c in enumerate(choices))
        user_q = (f"{hint}\n\n" if hint else "") + f"{q_txt}\n{opts_str}"
        ans_letter = chr(65 + int(ans_idx))
        ans_val = choices[int(ans_idx)] if 0 <= int(ans_idx) < len(choices) else ""
        cot_txt = "\n".join(x for x in (lec, sol) if x).strip() or (
            f"Inspect the diagram and evaluate each option against the question. Option ({ans_letter}) {ans_val} matches."
        )
        rendered_sq = render_chat(
            [
                {
                    "role": "user",
                    "content": [{"type": "image"}, {"type": "text", "text": user_q}],
                },
                {
                    "role": "assistant",
                    "reasoning_content": cot_txt,
                    "content": f"Answer: ({ans_letter}) {ans_val}",
                },
            ],
            enable_thinking=True,
            reasoning_effort="xhigh",
        )
        sq_collected.append(
            {
                "id": f"scienceqa_train_{len(sq_collected):03d}",
                "category": "science_geometry_diagram",
                "source_dataset": "derek-thomas/ScienceQA (train)",
                "kind": "image",
                "image_paths": [str(p_out.relative_to(out_dir))],
                "prompt": rendered_sq,
            }
        )
    assert len(sq_collected) == 36, (
        f"Expected 36 ScienceQA items, got {len(sq_collected)}"
    )
    cal_items.extend(sq_collected[:32])
    dev_items.extend(sq_collected[32:36])

    assert len(cal_items) == 256, f"Expected 256 cal items, got {len(cal_items)}"
    assert len(dev_items) == 32, f"Expected 32 dev items, got {len(dev_items)}"

    cal_path = out_dir / "calib_corpus.jsonl"
    dev_path = out_dir / "dev_corpus.jsonl"
    for path, items in ((cal_path, cal_items), (dev_path, dev_items)):
        with path.open("w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")

    manifest = {
        "recipe": "public_train_splits_v2_gpt63_audited",
        "calib_path": str(cal_path),
        "calib_count": len(cal_items),
        "calib_sha256": hashlib.sha256(cal_path.read_bytes()).hexdigest(),
        "dev_path": str(dev_path),
        "dev_count": len(dev_items),
        "dev_sha256": hashlib.sha256(dev_path.read_bytes()).hexdigest(),
        "modality_weights": PUBLIC_MODALITY_WEIGHTS,
        "dropped_eval_overlaps": dropped_overlaps,
        "sources": [
            "NeelNanda/pile-10k (train)",
            "HuggingFaceH4/ultrachat_200k (train_sft)",
            "openai/gsm8k (main/train)",
            "NousResearch/hermes-function-calling-v1 (func-calling.json)",
            "detection-datasets/coco (train)",
            "HuggingFaceM4/ChartQA (train)",
            "derek-thomas/ScienceQA (train, image!=None)",
        ],
    }
    (out_dir / "corpus_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
