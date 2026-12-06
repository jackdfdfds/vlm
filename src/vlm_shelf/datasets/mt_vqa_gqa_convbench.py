"""Loaders & multi-turn builders for MT-VQA-v2, MT-GQA, ConvBench, Dev-200 & M-RoPE Drift demos."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from PIL import Image, ImageDraw

from vlm_shelf.engine.session_runner import TurnInput


@dataclass
class MultiTurnSessionSample:
    session_id: str
    benchmark: str
    task_type: str  # "vqa" | "ocr" | "spatial" | "mmdu"
    turns: list[TurnInput]
    metadata: dict[str, Any] = field(default_factory=dict)


def build_synthetic_multiturn_vqa(num_sessions: int = 4, image_size: int = 336) -> list[MultiTurnSessionSample]:
    """Build deterministic multi-region PIL scenes with 3-turn cross-quadrant VQA questions.

    Designed so a real frozen VLM (`Qwen2.5-VL-3B-Instruct` / `7B`) genuinely relies on distinct
    2D visual regions across Turn 1, Turn 2, and Turn 3 (preventing single-turn memorization).
    """
    palette = [
        ("red", (220, 35, 35)),
        ("blue", (30, 95, 225)),
        ("green", (30, 175, 65)),
        ("yellow", (235, 200, 20)),
        ("purple", (150, 45, 200)),
        ("orange", (240, 125, 20)),
    ]
    shapes = ["circle", "square", "triangle"]
    quad_names = ["top-left", "top-right", "bottom-left", "bottom-right"]
    quad_centers = [
        (image_size // 4, image_size // 4),
        (3 * image_size // 4, image_size // 4),
        (image_size // 4, 3 * image_size // 4),
        (3 * image_size // 4, 3 * image_size // 4),
    ]

    samples: list[MultiTurnSessionSample] = []
    for s_idx in range(num_sessions):
        img = Image.new("RGB", (image_size, image_size), (245, 245, 245))
        draw = ImageDraw.Draw(img)
        # Draw subtle quadrant dividers so layout is unambiguous
        draw.line([(image_size // 2, 0), (image_size // 2, image_size)], fill=(200, 200, 200), width=2)
        draw.line([(0, image_size // 2), (image_size, image_size // 2)], fill=(200, 200, 200), width=2)

        placed: list[tuple[str, str, str]] = []  # (quadrant, color_name, shape_name)
        r = image_size // 9
        for q_i in range(4):
            color_name, rgb = palette[(s_idx * 2 + q_i) % len(palette)]
            shape_name = shapes[(s_idx + q_i) % len(shapes)]
            cx, cy = quad_centers[q_i]
            if shape_name == "circle":
                draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=rgb, outline=(20, 20, 20), width=2)
            elif shape_name == "square":
                draw.rectangle([cx - r, cy - r, cx + r, cy + r], fill=rgb, outline=(20, 20, 20), width=2)
            else:
                draw.polygon([(cx, cy - r), (cx - r, cy + r), (cx + r, cy + r)], fill=rgb, outline=(20, 20, 20))
            placed.append((quad_names[q_i], color_name, shape_name))

        # 3-turn conversation intentionally shifting focus across 3 distinct quadrants!
        q0_loc, q0_col, q0_shp = placed[0]
        q1_loc, q1_col, q1_shp = placed[3]
        q2_loc, q2_col, q2_shp = placed[1]
        turns = [
            TurnInput(
                question=f"Look at the {q0_loc} corner. What color is the {q0_shp} there? Answer with one word.",
                new_images=[img],
                ground_truth=[q0_col],
                metadata={"quadrant": q0_loc},
            ),
            TurnInput(
                question=f"Now look at the {q1_loc} corner. What color is the {q1_shp} there? Answer with one word.",
                ground_truth=[q1_col],
                metadata={"quadrant": q1_loc},
            ),
            TurnInput(
                question=f"Finally, look at the {q2_loc} corner. What shape is the {q2_col} object? Answer with one word.",
                ground_truth=[q2_shp],
                metadata={"quadrant": q2_loc},
            ),
        ]
        samples.append(
            MultiTurnSessionSample(
                session_id=f"syn_mt_vqa_{s_idx:03d}",
                benchmark="MT-VQA-Synthetic",
                task_type="vqa",
                turns=turns,
            )
        )
    return samples


def build_mrope_spatial_drift_samples(
    image_size: int = 560,
    num_variants: int = 4,
) -> list[MultiTurnSessionSample]:
    """Build Fig P1 Part B ScreenSpot-style 2D UI Grounding M-RoPE drift probes (FocusUI / HistPrune-GUI).

    Generates `4 * num_variants` (default 16 across a 4x4 grid) 2D UI icon grounding probes evaluated by
    standard ScreenSpot `Point-in-Box` accuracy (`[x1, y1, x2, y2]` center inside target box) on a clean
    560x560 UI canvas so foreground-only selection clusters strictly around the target widget without
    artificial edge-to-edge ruler chrome.
    """
    rows_y = [0.22, 0.42, 0.62, 0.82][: max(1, min(4, num_variants))]
    cols_x = [0.18, 0.38, 0.62, 0.82]
    r = max(12, image_size // 31)  # ~36x36 px UI button on 560x560 canvas
    samples: list[MultiTurnSessionSample] = []
    idx = 0
    for fy in rows_y:
        for fx in cols_x:
            img = Image.new("RGB", (image_size, image_size), (246, 247, 249))
            draw = ImageDraw.Draw(img)

            cx = int(image_size * fx)
            cy = int(image_size * fy)
            gt_box = [cx - r, cy - r, cx + r, cy + r]
            if idx % 2 == 0:
                draw.rectangle(gt_box, fill=(220, 40, 40), outline=(25, 25, 25), width=2)
                lbl = "red button"
            else:
                draw.ellipse(gt_box, fill=(35, 105, 225), outline=(25, 25, 25), width=2)
                lbl = "blue icon"
            q_str = f"Locate the {lbl} and output its 2D bounding box as [x1, y1, x2, y2]."
            turns = [
                TurnInput(
                    question=q_str,
                    new_images=[img],
                    ground_truth=gt_box,
                    metadata={"raw_question": q_str, "gt_box": gt_box, "label": lbl},
                )
            ]
            samples.append(
                MultiTurnSessionSample(
                    session_id=f"mrope_drift_{idx:02d}",
                    benchmark="M-RoPE-Drift",
                    task_type="spatial",
                    turns=turns,
                )
            )
            idx += 1
    return samples


def load_multiturn_benchmark(
    benchmark: str,
    data_dir: Optional[str | Path] = None,
    max_sessions: int = 100,
    allow_synthetic_fallback: bool = True,
    session_offset: int = 0,
) -> list[MultiTurnSessionSample]:
    """Load `MT-GQA`, `MT-VQA-v2`, `ConvBench`, or `Dev-200` from disk (with synthetic fallback)."""
    if data_dir is not None:
        base = Path(data_dir)
        json_cand = base / f"{benchmark.lower()}.json"
        if json_cand.exists():
            with open(json_cand, "r", encoding="utf-8") as f:
                raw = json.load(f)
            start = session_offset if len(raw) >= session_offset + max_sessions else 0
            samples: list[MultiTurnSessionSample] = []
            task_t = "open_ended" if benchmark.lower() == "convbench" else "vqa"
            for item in raw[start : start + max_sessions]:
                img = Image.open(item["image_path"]).convert("RGB")
                turns = []
                for t_i, qa in enumerate(item["turns"]):
                    raw_q = str(qa["question"]).strip()
                    q_txt = raw_q
                    if task_t == "vqa" and "single word or short phrase" not in q_txt.lower():
                        q_txt = f"{q_txt}\nAnswer the question using a single word or short phrase."
                    turns.append(
                        TurnInput(
                            question=q_txt,
                            new_images=[img] if t_i == 0 else [],
                            ground_truth=qa.get("answers", qa.get("answer")),
                            metadata={"raw_question": raw_q},
                        )
                    )
                samples.append(
                    MultiTurnSessionSample(
                        session_id=str(item.get("session_id", len(samples))),
                        benchmark=benchmark,
                        task_type=task_t,
                        turns=turns,
                    )
                )
            return samples

        # HuggingFace Arrow dataset directory saved via `download_models_and_datasets.py`
        hf_dir = base / benchmark.lower()
        if hf_dir.exists():
            from datasets import load_from_disk

            ds = load_from_disk(str(hf_dir))
            return _group_hf_rows_into_multiturn(ds, benchmark=benchmark, max_sessions=max_sessions)

    if not allow_synthetic_fallback:
        raise FileNotFoundError(f"Benchmark '{benchmark}' not found under {data_dir}")
    return build_synthetic_multiturn_vqa(num_sessions=min(max_sessions, 6))


def _group_hf_rows_into_multiturn(
    ds: Any,
    benchmark: str,
    max_sessions: int,
    turns_per_session: int = 3,
) -> list[MultiTurnSessionSample]:
    """Group single-turn VQA/GQA rows sharing the same image_id into 3-turn sessions (PersistRoute protocol)."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in ds:
        key = str(row.get("image_id", row.get("imageId", row.get("id", ""))))
        if not key:
            continue
        grouped.setdefault(key, []).append(row)

    samples: list[MultiTurnSessionSample] = []
    for img_key, rows in grouped.items():
        if len(rows) < turns_per_session:
            continue
        img_obj = rows[0].get("image")
        if img_obj is None:
            continue
        img = img_obj.convert("RGB") if hasattr(img_obj, "convert") else Image.open(img_obj).convert("RGB")
        turns = []
        for t_i, r in enumerate(rows[:turns_per_session]):
            q = r.get("question", r.get("prompt", ""))
            ans = r.get("answers", r.get("answer", r.get("multiple_choice_answer", "")))
            if isinstance(ans, list) and ans and isinstance(ans[0], dict) and "answer" in ans[0]:
                ans = [a["answer"] for a in ans]
            turns.append(TurnInput(question=str(q), new_images=[img] if t_i == 0 else [], ground_truth=ans))
        samples.append(
            MultiTurnSessionSample(
                session_id=f"{benchmark}_{img_key}",
                benchmark=benchmark,
                task_type="vqa",
                turns=turns,
            )
        )
        if len(samples) >= max_sessions:
            break
    return samples
