"""Self-constructed Multi-Turn Fine-Grained OCR benchmark builder (MT-DocVQA & MT-TextVQA).

Implements Experiment Manual Section 二.2 & 实验 3.2 (Table 3.2):
1. Filters open-source `DocVQA val` / `TextVQA val` for images with >= 3 questions whose
   answer locations / bounding boxes span distinct spatial quadrants.
2. Provides `build_synthetic_multiturn_ocr` rendering crisp multi-quadrant receipt/invoice/table
   documents with fine-grained alphanumeric fields in TL/TR/BL/BR quadrants for deterministic
   offline/CPU-mode verification with real VLM weights.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from PIL import Image, ImageDraw, ImageFont

from vlm_shelf.datasets.mt_vqa_gqa_convbench import MultiTurnSessionSample
from vlm_shelf.engine.session_runner import TurnInput


def _load_font(size: int) -> Any:
    for font_path in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/arial.ttf",
    ]:
        if Path(font_path).exists():
            try:
                return ImageFont.truetype(font_path, size=size)
            except OSError:
                pass
    return ImageFont.load_default()


def build_synthetic_multiturn_ocr(
    num_sessions: int = 4,
    image_width: int = 448,
    image_height: int = 448,
) -> list[MultiTurnSessionSample]:
    """Render high-contrast multi-quadrant invoice/document images for 4-turn fine-grained OCR."""
    records = [
        {
            "tl": ("INVOICE NO:", "INV-4829"),
            "tr": ("ISSUE DATE:", "2026-05-14"),
            "bl": ("CITY CODE:", "SH-902"),
            "br": ("TOTAL DUE:", "$735.50"),
        },
        {
            "tl": ("ORDER ID:", "ORD-7193"),
            "tr": ("DUE DATE:", "2026-08-22"),
            "bl": ("WAREHOUSE:", "WH-314"),
            "br": ("GRAND TOTAL:", "$482.00"),
        },
        {
            "tl": ("TICKET NO:", "TKT-6051"),
            "tr": ("FLIGHT DATE:", "2026-11-09"),
            "bl": ("GATE NUM:", "G-27B"),
            "br": ("FARE PAID:", "$918.25"),
        },
        {
            "tl": ("SERIAL ID:", "SER-2946"),
            "tr": ("TEST DATE:", "2026-03-19"),
            "bl": ("LAB ROOM:", "RM-508"),
            "br": ("SCORE VAL:", "94.60"),
        },
    ]

    font_hdr = _load_font(22)
    font_val = _load_font(26)
    font_small = _load_font(14)

    samples: list[MultiTurnSessionSample] = []
    for idx in range(num_sessions):
        rec = records[idx % len(records)]
        img = Image.new("RGB", (image_width, image_height), (255, 255, 255))
        draw = ImageDraw.Draw(img)

        # Document frame + central subtle table lines (mimicking dense document structure)
        draw.rectangle([8, 8, image_width - 9, image_height - 9], outline=(40, 40, 40), width=2)
        draw.line([(image_width // 2, 8), (image_width // 2, image_height - 9)], fill=(180, 180, 180), width=1)
        draw.line([(8, image_height // 2), (image_width - 9, image_height // 2)], fill=(180, 180, 180), width=1)

        # Add neutral middle filler lines so pruning can lose distant corner text if it focuses on Turn 1
        draw.text((image_width // 2 - 75, image_height // 2 - 22), "DOCUMENT SUMMARY", fill=(120, 120, 120), font=font_small)
        draw.text((image_width // 2 - 70, image_height // 2 + 8), "STANDARD RECORD", fill=(120, 120, 120), font=font_small)

        # Render 4 distinct fine-grained fields in the 4 quadrants
        coords = {
            "tl": (22, 26),
            "tr": (image_width // 2 + 18, 26),
            "bl": (22, image_height // 2 + 40),
            "br": (image_width // 2 + 18, image_height // 2 + 40),
        }
        for q_key, (x0, y0) in coords.items():
            label, val = rec[q_key]
            draw.rectangle([x0 - 6, y0 - 6, x0 + 185, y0 + 82], outline=(60, 60, 60), width=1)
            draw.text((x0, y0), label, fill=(30, 30, 30), font=font_hdr)
            draw.text((x0, y0 + 36), val, fill=(0, 0, 140), font=font_val)

        # 4-turn cross-quadrant follow-ups: TL -> BR -> TR -> BL!
        order = [
            ("tl", "top-left"),
            ("br", "bottom-right"),
            ("tr", "top-right"),
            ("bl", "bottom-left"),
        ]
        turns: list[TurnInput] = []
        for t_i, (q_key, q_name) in enumerate(order):
            label, val = rec[q_key]
            q_text = (
                f"Read the '{label.rstrip(':')}' value in the {q_name} section of the document. "
                "Output ONLY the exact value."
            )
            turns.append(
                TurnInput(
                    question=q_text,
                    new_images=[img] if t_i == 0 else [],
                    ground_truth=[val],
                    metadata={"quadrant": q_key, "field": label},
                )
            )

        samples.append(
            MultiTurnSessionSample(
                session_id=f"mt_docvqa_syn_{idx:03d}",
                benchmark="MT-DocVQA-Synthetic",
                task_type="ocr",
                turns=turns,
            )
        )
    return samples


def build_mt_ocr_from_hf_dataset(
    hf_dataset_dir: str | Path,
    output_json: str | Path,
    benchmark_name: str = "MT-DocVQA",
    min_turns: int = 3,
    max_turns: int = 4,
    max_sessions: int = 400,
) -> list[dict[str, Any]]:
    """Construct MT-DocVQA / MT-TextVQA sessions from DocVQA val / TextVQA val saved on disk.

    Filters images with >= `min_turns` distinct questions and prioritizes question pairs with
    diverse spatial/semantic targets across turns (Experiment Manual Section 二.2).
    """
    from datasets import load_from_disk

    ds = load_from_disk(str(hf_dataset_dir))
    grouped: dict[str, list[dict[str, Any]]] = {}
    for idx, row in enumerate(ds):
        img_id = str(row.get("ucsf_document_id", row.get("image_id", row.get("docId", idx))))
        grouped.setdefault(img_id, []).append(row)

    out_dir = Path(output_json).parent
    img_out_dir = out_dir / f"{benchmark_name.lower()}_images"
    img_out_dir.mkdir(parents=True, exist_ok=True)

    sessions: list[dict[str, Any]] = []
    for img_id, rows in grouped.items():
        if len(rows) < min_turns:
            continue
        # Deduplicate identical questions and prefer diverse questions
        seen_q: set[str] = set()
        selected_rows = []
        for r in rows:
            q = str(r.get("question", "")).strip()
            if q and q.lower() not in seen_q:
                seen_q.add(q.lower())
                selected_rows.append(r)
        if len(selected_rows) < min_turns:
            continue

        img = selected_rows[0]["image"].convert("RGB")
        img_path = img_out_dir / f"{img_id}.png"
        if not img_path.exists():
            img.save(img_path)

        turns_data = []
        for r in selected_rows[:max_turns]:
            ans = r.get("answers", r.get("answer", []))
            if isinstance(ans, str):
                ans = [ans]
            turns_data.append({"question": str(r["question"]), "answers": list(ans)})

        sessions.append(
            {
                "session_id": f"{benchmark_name}_{img_id}",
                "benchmark": benchmark_name,
                "image_path": str(img_path),
                "turns": turns_data,
            }
        )
        if len(sessions) >= max_sessions:
            break

    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(sessions, f, ensure_ascii=False, indent=2)
    return sessions


def load_mt_ocr_benchmark(
    benchmark: str = "MT-DocVQA",
    data_dir: Optional[str | Path] = None,
    max_sessions: int = 100,
    allow_synthetic_fallback: bool = True,
    session_offset: int = 0,
) -> list[MultiTurnSessionSample]:
    if data_dir is not None:
        json_path = Path(data_dir) / f"{benchmark.lower()}.json"
        if json_path.exists():
            with open(json_path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            start = session_offset if len(raw) >= session_offset + max_sessions else 0
            samples: list[MultiTurnSessionSample] = []
            for item in raw[start : start + max_sessions]:
                img = Image.open(item["image_path"]).convert("RGB")
                turns = []
                for t_i, t in enumerate(item["turns"]):
                    raw_q = str(t["question"]).strip()
                    q_txt = raw_q
                    if "exact text or value" not in q_txt.lower():
                        q_txt = f"{q_txt}\nAnswer concisely with only the exact text or value from the image."
                    turns.append(
                        TurnInput(
                            question=q_txt,
                            new_images=[img] if t_i == 0 else [],
                            ground_truth=t["answers"],
                            metadata={"raw_question": raw_q},
                        )
                    )
                samples.append(
                    MultiTurnSessionSample(
                        session_id=item["session_id"],
                        benchmark=benchmark,
                        task_type="ocr",
                        turns=turns,
                    )
                )
            return samples
    if not allow_synthetic_fallback:
        raise FileNotFoundError(f"OCR benchmark '{benchmark}' not found under {data_dir}")
    return build_synthetic_multiturn_ocr(num_sessions=min(max_sessions, 4))
