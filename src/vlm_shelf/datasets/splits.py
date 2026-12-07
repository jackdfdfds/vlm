"""Deterministic Image-ID-isolated Dev/Test dataset splitting (Manual Section 2.1 & 3.0-B).

Guarantees zero image-ID overlap between Dev (hyperparameter tuning / ablations) and Test (main tables),
asserting `dev_image_ids.isdisjoint(test_image_ids)` at runtime.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

from PIL import Image

from vlm_shelf.datasets.mt_vqa_gqa_convbench import MultiTurnSessionSample
from vlm_shelf.engine.session_runner import TurnInput


def extract_image_id(item: dict[str, Any]) -> str:
    """Extract canonical image/document identity for strict leakage-free grouping."""
    for key in ("image_id", "ucsf_document_id", "doc_id", "page_id"):
        val = item.get(key)
        if val is not None and str(val).strip():
            return str(val).strip()
    img_p = str(item.get("image_path", "")).strip()
    if img_p:
        return Path(img_p).stem
    return str(item.get("session_id", ""))


def split_records_by_image_id(
    records: list[dict[str, Any]],
    dev_size: int = 200,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Deterministically partition session records into disjoint `(dev_records, test_records)` by image_id."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        iid = extract_image_id(rec)
        grouped.setdefault(iid, []).append(rec)

    def _sort_key(iid: str) -> str:
        return hashlib.sha256(f"{seed}:{iid}".encode("utf-8")).hexdigest()

    sorted_ids = sorted(grouped.keys(), key=_sort_key)
    dev_records: list[dict[str, Any]] = []
    test_records: list[dict[str, Any]] = []
    dev_ids: set[str] = set()
    test_ids: set[str] = set()

    for iid in sorted_ids:
        grp = grouped[iid]
        if len(dev_records) < dev_size:
            dev_records.extend(grp)
            dev_ids.add(iid)
        else:
            test_records.extend(grp)
            test_ids.add(iid)

    assert dev_ids.isdisjoint(test_ids), (
        f"DATA LEAKAGE DETECTED: {len(dev_ids & test_ids)} shared image_ids between Dev and Test!"
    )
    meta = {
        "total_records": len(records),
        "unique_image_ids": len(grouped),
        "dev_sessions": len(dev_records),
        "dev_unique_image_ids": len(dev_ids),
        "test_sessions": len(test_records),
        "test_unique_image_ids": len(test_ids),
        "overlap_count": len(dev_ids & test_ids),
        "seed": seed,
    }
    return dev_records, test_records, meta


def load_isolated_multiturn_split(
    json_path: str | Path,
    benchmark: str,
    task_type: Literal["ocr", "vqa", "open_ended"],
    split: Literal["dev", "test"],
    dev_size: int = 200,
    max_sessions: int | None = None,
    seed: int = 42,
) -> tuple[list[MultiTurnSessionSample], dict[str, Any]]:
    """Load an Image-ID-isolated `dev` or `test` split from a full JSON benchmark file."""
    raw = json.loads(Path(json_path).read_text(encoding="utf-8"))
    dev_recs, test_recs, meta = split_records_by_image_id(raw, dev_size=dev_size, seed=seed)
    chosen = dev_recs if split == "dev" else test_recs
    if max_sessions is not None and max_sessions > 0:
        chosen = chosen[:max_sessions]

    samples: list[MultiTurnSessionSample] = []
    for item in chosen:
        img = Image.open(item["image_path"]).convert("RGB")
        turns: list[TurnInput] = []
        for t_i, t in enumerate(item["turns"]):
            raw_q = str(t["question"]).strip()
            q_txt = raw_q
            if task_type == "ocr" and "exact text or value" not in q_txt.lower():
                q_txt = f"{q_txt}\nAnswer concisely with only the exact text or value from the image."
            elif task_type == "vqa" and "single word or short phrase" not in q_txt.lower():
                q_txt = f"{q_txt}\nAnswer the question using a single word or short phrase."
            turns.append(
                TurnInput(
                    question=q_txt,
                    new_images=[img] if t_i == 0 else [],
                    ground_truth=t.get("answers", t.get("answer", "")),
                    metadata={"raw_question": raw_q},
                )
            )
        samples.append(
            MultiTurnSessionSample(
                session_id=str(item.get("session_id", len(samples))),
                benchmark=benchmark,
                task_type=task_type,
                turns=turns,
                metadata={"image_id": extract_image_id(item), "split": split},
            )
        )
    meta["returned_split"] = split
    meta["returned_sessions"] = len(samples)
    return samples, meta
