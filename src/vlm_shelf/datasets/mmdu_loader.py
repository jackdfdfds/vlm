"""Multi-Image Dynamic Append dialogue loader for MMDU (Experiment 3.3 / Table 3.3)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Literal, Optional

from PIL import Image, ImageDraw

from vlm_shelf.datasets.mt_ocr_builder import _load_font
from vlm_shelf.datasets.mt_vqa_gqa_convbench import MultiTurnSessionSample
from vlm_shelf.engine.session_runner import TurnInput


def build_synthetic_mmdu_sessions(
    num_sessions: int = 2,
    num_images_per_session: int = 4,
    image_size: int = 336,
) -> list[MultiTurnSessionSample]:
    """Build multi-turn sessions dynamically inserting a NEW image mid-dialogue + cross-image recall turns.

    Tests Table 3.3 core capability:
    - Turns 1..M each insert a fresh image I_1..I_M mid-conversation (dynamically appending 2D pages
      to the CPU shelf and updating GPU Pre-RoPE directories without re-encoding prior images).
    - Final recall turns ask about earlier images (I_1, I_2) after later images entered!
    """
    specs = [
        ("ALPHA", "red", (215, 45, 45), "CODE-101"),
        ("BETA", "blue", (35, 100, 220), "CODE-202"),
        ("GAMMA", "green", (35, 175, 65), "CODE-303"),
        ("DELTA", "purple", (145, 50, 195), "CODE-404"),
        ("OMEGA", "orange", (235, 130, 25), "CODE-505"),
    ]
    font_big = _load_font(30)
    font_sub = _load_font(22)

    samples: list[MultiTurnSessionSample] = []
    for s_idx in range(num_sessions):
        turns: list[TurnInput] = []
        chosen = [specs[(s_idx + k) % len(specs)] for k in range(num_images_per_session)]
        for k, (tag, color_name, rgb, code) in enumerate(chosen):
            img = Image.new("RGB", (image_size, image_size), (248, 248, 248))
            draw = ImageDraw.Draw(img)
            draw.rectangle([28, 28, image_size - 28, image_size // 2 - 12], fill=rgb, outline=(20, 20, 20), width=2)
            draw.text((48, 56), f"CARD {tag}", fill=(255, 255, 255), font=font_big)
            draw.rectangle([28, image_size // 2 + 12, image_size - 28, image_size - 28], outline=(30, 30, 30), width=2)
            draw.text((54, image_size // 2 + 48), code, fill=(20, 20, 20), font=font_big)
            draw.text((54, image_size // 2 + 95), f"IMAGE #{k + 1}", fill=(90, 90, 90), font=font_sub)

            turns.append(
                TurnInput(
                    question=f"I just uploaded Image #{k + 1}. What color is the banner on this card? Answer in one word.",
                    new_images=[img],
                    ground_truth=[color_name],
                    metadata={"inserted_image_idx": k},
                )
            )

        # Cross-image retrospective recall turns verifying earlier images survive on the CPU shelf!
        first_tag, _, _, first_code = chosen[0]
        second_tag, _, _, second_code = chosen[1]
        turns.append(
            TurnInput(
                question=f"Going back to Image #1 (CARD {first_tag}), what is the exact code printed below the banner?",
                new_images=[],
                ground_truth=[first_code],
                metadata={"recall_target_image": 0},
            )
        )
        turns.append(
            TurnInput(
                question=f"And going back to Image #2 (CARD {second_tag}), what is the exact code printed on it?",
                new_images=[],
                ground_truth=[second_code],
                metadata={"recall_target_image": 1},
            )
        )

        samples.append(
            MultiTurnSessionSample(
                session_id=f"mmdu_dynamic_{s_idx:03d}",
                benchmark="MMDU-Dynamic",
                task_type="ocr",
                turns=turns,
                metadata={
                    "num_images": num_images_per_session,
                    "has_dynamic_append": num_images_per_session > 1,
                    "placement_mode": "original_order",
                },
            )
        )
    return samples


def load_mmdu_benchmark(
    data_dir: Optional[str | Path] = None,
    max_sessions: int = 110,
    allow_synthetic_fallback: bool = True,
    placement_mode: Literal["original_order", "all_turn1"] = "original_order",
) -> list[MultiTurnSessionSample]:
    """Load official MMDU multi-image sessions tagging the 85/110 post-Turn-1 dynamic-append subset.

    Args:
        placement_mode:
            - `"original_order"` (primary Chapter 3 protocol): injects each image on its original turn.
            - `"all_turn1"` (ShelfKV-aligned protocol): moves all session images onto Turn 1.
    """
    if data_dir is not None:
        json_path = Path(data_dir) / "mmdu.json"
        if json_path.exists():
            with open(json_path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            samples: list[MultiTurnSessionSample] = []
            for item in raw[:max_sessions]:
                turns_raw = item["turns"]
                has_dynamic = any(bool(t.get("image_paths")) for t in turns_raw[1:])
                all_img_paths = [p for t in turns_raw for p in t.get("image_paths", [])]
                turns = []
                for t_i, t in enumerate(turns_raw):
                    if placement_mode == "all_turn1":
                        paths_here = all_img_paths if t_i == 0 else []
                    else:
                        paths_here = t.get("image_paths", [])
                    imgs = [Image.open(p).convert("RGB") for p in paths_here]
                    turns.append(
                        TurnInput(
                            question=t["question"],
                            new_images=imgs,
                            ground_truth=t.get("answer", t.get("answers")),
                            metadata={"raw_question": t["question"]},
                        )
                    )
                samples.append(
                    MultiTurnSessionSample(
                        session_id=str(item.get("session_id", len(samples))),
                        benchmark="MMDU",
                        task_type="open_ended",
                        turns=turns,
                        metadata={
                            "num_images": len(all_img_paths),
                            "has_dynamic_append": has_dynamic,
                            "placement_mode": placement_mode,
                        },
                    )
                )
            return samples
    if not allow_synthetic_fallback:
        raise FileNotFoundError(f"MMDU benchmark not found under {data_dir}")
    return build_synthetic_mmdu_sessions(num_sessions=min(max_sessions, 2))
