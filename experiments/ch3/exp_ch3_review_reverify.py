#!/usr/bin/env python3
"""Targeted Chapter 3 GPU Re-Verification Suite Addressing All 5 Review Critiques.

Directly tests and resolves:
  - Part V1 (Critiques 4 & 5): Strict single-factor decoupling of Hyperbox vs Ellipsoid,
      Raw vs Softmax vs Sink, ellipsoid_beta in {0.0, 0.6, 1.0}, Clean-Regime Inverse M-RoPE
      (Post-RoPE vs Pre-RoPE No-Rot vs Centroid Inv-MRoPE vs Exact Delta-Pos), and
      horiz_continuation_weight (0.0 vs 0.22) on N=50 MT-DocVQA (200 OCR turns).
  - Part V2 (Critiques 1, 2 & 3): High-power D2 (Shared-KV) vs D3 (Per-KV) on identical
      Per-KV-Head Oracle Recall, 2D KD-Morton vs 1D Sequential vs P=4, and Anchor Iso-Budget
      (0%+18%, 0%+15%, 8% Rand+10%, 8% Uniform+10%) on BOTH MT-DocVQA (N=60) and MT-VQA-v2 (N=100).
  - Part V3 (Critique 1 with Statistical Power & Real Grounding Benchmarks):
      V3a: N=200 randomized continuous-coordinate synthetic UI grounding probes (560x560)
      V3b: N=160 real rootsautomation/ScreenSpot GUI grounding (2-turn post-offload, zero T1 leak)
      V3c: N=160 real lmms-lab/RefCOCO referring grounding (2-turn post-offload, zero T1 leak)
      Reporting Point-in-Box (%), IoU@0.5 (%), Mean Center Drift (px), Parse Rate (%),
      and exact two-sided McNemar p-values + discordant pair counts (b, c).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import random
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import torch
from PIL import Image, ImageDraw
from tabulate import tabulate

from experiments.ch3.common import (
    evaluate_policy_on_samples,
    load_qwen_vl_backbone,
    save_table_outputs,
    warmup_runner,
)
from vlm_shelf.baselines.pruning_baselines import FullCachePolicy, MRoPEDriftControlPolicy
from vlm_shelf.baselines.spatial_shelf_policy import SpatialShelfCh3Policy
from vlm_shelf.config import SpatialShelfConfig
from vlm_shelf.datasets import (
    MultiTurnSessionSample,
    load_mt_ocr_benchmark,
    load_multiturn_benchmark,
)
from vlm_shelf.engine.session_runner import MultiTurnSessionRunner, TurnInput


def set_processor_pixels(processor: Any, min_pixels: int, max_pixels: int) -> None:
    ip = getattr(processor, "image_processor", None)
    if ip is None:
        return
    if hasattr(ip, "min_pixels"):
        ip.min_pixels = min_pixels
    if hasattr(ip, "max_pixels"):
        ip.max_pixels = max_pixels
    if hasattr(ip, "size") and isinstance(ip.size, dict):
        if "shortest_edge" in ip.size:
            ip.size["shortest_edge"] = min_pixels
        if "longest_edge" in ip.size:
            ip.size["longest_edge"] = max_pixels


def _ts() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def exact_mcnemar_pvalue(outcomes_a: list[int], outcomes_b: list[int]) -> tuple[float, int, int]:
    """Exact two-sided binomial McNemar test on paired binary outcomes (1=correct, 0=wrong).

    Returns `(p_value, b_a_only, c_b_only)` where `b` counts A=1,B=0 and `c` counts A=0,B=1.
    """
    b = sum(1 for a, bb in zip(outcomes_a, outcomes_b) if a == 1 and bb == 0)
    c = sum(1 for a, bb in zip(outcomes_a, outcomes_b) if a == 0 and bb == 1)
    n = b + c
    if n == 0:
        return 1.0, 0, 0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5**n)
    return min(1.0, 2.0 * tail), b, c


def parse_pred_box(prediction: str, img_w: int, img_h: int) -> Optional[tuple[float, float, float, float]]:
    """Parse `[x1, y1, x2, y2]` box from model output, handling pixel or [0,1]-normalized coords."""
    text = str(prediction)
    # Match [x1, y1, x2, y2] or (x1, y1, x2, y2) or JSON bbox_2d
    m = re.search(
        r"[\[\(]\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*[\]\)]",
        text,
    )
    if not m:
        return None
    x1, y1, x2, y2 = [float(m.group(k)) for k in range(1, 5)]
    # If normalized in [0, 1], scale to pixel space
    if max(x1, y1, x2, y2) <= 1.05:
        x1, x2 = x1 * img_w, x2 * img_w
        y1, y2 = y1 * img_h, y2 * img_h
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return x1, y1, x2, y2


def compute_box_metrics(
    prediction: str,
    gt_box: list[float],
    img_w: int,
    img_h: int,
) -> dict[str, Any]:
    """Compute Point-in-Box, IoU@0.5, exact IoU, and center Euclidean drift in pixels."""
    parsed = parse_pred_box(prediction, img_w=img_w, img_h=img_h)
    gx1, gy1, gx2, gy2 = [float(v) for v in gt_box[:4]]
    gcx, gcy = 0.5 * (gx1 + gx2), 0.5 * (gy1 + gy2)
    if parsed is None:
        return {"parsed": 0, "pib": 0, "iou50": 0, "iou": 0.0, "drift_px": None}
    px1, py1, px2, py2 = parsed
    pcx, pcy = 0.5 * (px1 + px2), 0.5 * (py1 + py2)
    pib = 1 if (gx1 <= pcx <= gx2 and gy1 <= pcy <= gy2) else 0
    drift = math.hypot(pcx - gcx, pcy - gcy)

    ix1, iy1 = max(px1, gx1), max(py1, gy1)
    ix2, iy2 = min(px2, gx2), min(py2, gy2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_p = max(0.0, px2 - px1) * max(0.0, py2 - py1)
    area_g = max(0.0, gx2 - gx1) * max(0.0, gy2 - gy1)
    union = area_p + area_g - inter
    iou = (inter / union) if union > 1e-6 else 0.0
    return {
        "parsed": 1,
        "pib": pib,
        "iou50": 1 if iou >= 0.5 else 0,
        "iou": iou,
        "drift_px": drift,
    }


def build_randomized_synthetic_grounding_samples(
    num_samples: int = 200,
    image_size: int = 560,
    seed: int = 2026,
) -> list[MultiTurnSessionSample]:
    """Build N=200 continuous-coordinate randomized 2D UI grounding probes (560x560 clean canvas)."""
    rng = random.Random(seed)
    styles = [
        ("red button", "rect", (220, 40, 40)),
        ("blue icon", "circle", (35, 105, 225)),
        ("green badge", "rect", (35, 165, 70)),
        ("orange tag", "circle", (235, 125, 25)),
    ]
    samples: list[MultiTurnSessionSample] = []
    for i in range(num_samples):
        lbl, shape, rgb = styles[i % len(styles)]
        r = rng.randint(22, 28)
        cx = rng.randint(r + 28, image_size - r - 28)
        cy = rng.randint(r + 28, image_size - r - 28)
        gt_box = [float(cx - r), float(cy - r), float(cx + r), float(cy + r)]

        img = Image.new("RGB", (image_size, image_size), (246, 247, 249))
        draw = ImageDraw.Draw(img)
        if shape == "rect":
            draw.rectangle(gt_box, fill=rgb, outline=(25, 25, 25), width=2)
        else:
            draw.ellipse(gt_box, fill=rgb, outline=(25, 25, 25), width=2)

        q_str = f"Locate the {lbl} and output its 2D bounding box as [x1, y1, x2, y2]."
        samples.append(
            MultiTurnSessionSample(
                session_id=f"syn_ground_{i:03d}",
                benchmark="M-RoPE-Drift-200",
                task_type="spatial",
                turns=[
                    TurnInput(
                        question=q_str,
                        new_images=[img],
                        ground_truth=gt_box,
                        metadata={"gt_box": gt_box, "img_w": image_size, "img_h": image_size},
                    )
                ],
                metadata={"img_w": image_size, "img_h": image_size, "eval_turn_idx": 0},
            )
        )
    return samples


def load_screenspot_2turn_samples(
    cache_dir: Path,
    max_samples: int = 160,
    target_w: int = 840,
    target_h: int = 476,
) -> list[MultiTurnSessionSample]:
    """Load real `rootsautomation/ScreenSpot` samples resized to exact 28px multiples (560x336).

    Uses a 2-turn protocol so Turn 2 evaluates genuine post-offload Anchor + Routed KV memory
    with ZERO Turn-1 full-prefill visual KV leakage!
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    meta_path = cache_dir / f"screenspot_{max_samples}_{target_w}x{target_h}.json"
    img_dir = cache_dir / f"screenspot_imgs_{target_w}x{target_h}"
    img_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]]
    if meta_path.exists():
        records = json.loads(meta_path.read_text(encoding="utf-8"))
    else:
        from datasets import load_dataset

        print(f"[{_ts()}] Streaming {max_samples} real samples from rootsautomation/ScreenSpot ...", flush=True)
        ds = load_dataset("rootsautomation/ScreenSpot", split="test", streaming=True)
        records = []
        for idx, row in enumerate(ds):
            img_obj = row.get("image")
            bbox = row.get("bbox")
            inst = str(row.get("instruction", "")).strip()
            if img_obj is None or not bbox or len(bbox) < 4 or not inst:
                continue
            img = img_obj.convert("RGB").resize((target_w, target_h), Image.Resampling.BICUBIC)
            img_path = img_dir / f"ss_{len(records):04d}.png"
            img.save(img_path)
            # ScreenSpot bbox is normalized [x1, y1, x2, y2] in [0, 1]
            x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
            if max(x1, y1, x2, y2) <= 1.05:
                gt_box = [x1 * target_w, y1 * target_h, x2 * target_w, y2 * target_h]
            else:
                ow, oh = img_obj.size
                gt_box = [x1 * target_w / ow, y1 * target_h / oh, x2 * target_w / ow, y2 * target_h / oh]
            records.append(
                {
                    "id": f"screenspot_{len(records):04d}",
                    "image_path": str(img_path),
                    "instruction": inst,
                    "data_type": str(row.get("data_type", "")),
                    "data_source": str(row.get("data_source", "")),
                    "gt_box": [round(v, 2) for v in gt_box],
                    "img_w": target_w,
                    "img_h": target_h,
                }
            )
            if len(records) >= max_samples:
                break
        meta_path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")

    samples: list[MultiTurnSessionSample] = []
    for rec in records[:max_samples]:
        img = Image.open(rec["image_path"]).convert("RGB")
        gt_box = rec["gt_box"]
        q1 = "Briefly state the type of interface shown in three words."
        q2 = f"Locate '{rec['instruction']}' in this UI screenshot and output its 2D bounding box in JSON format."
        samples.append(
            MultiTurnSessionSample(
                session_id=rec["id"],
                benchmark="ScreenSpot-2Turn",
                task_type="spatial",
                turns=[
                    TurnInput(question=q1, new_images=[img], ground_truth="", metadata={"overview": True}),
                    TurnInput(
                        question=q2,
                        ground_truth=gt_box,
                        metadata={"gt_box": gt_box, "img_w": rec["img_w"], "img_h": rec["img_h"]},
                    ),
                ],
                metadata={
                    "img_w": rec["img_w"],
                    "img_h": rec["img_h"],
                    "eval_turn_idx": 1,
                    "data_type": rec["data_type"],
                },
            )
        )
    return samples


def load_refcoco_2turn_samples(
    cache_dir: Path,
    max_samples: int = 160,
    target_size: int = 448,
) -> list[MultiTurnSessionSample]:
    """Load real `lmms-lab/RefCOCO` val referring expressions resized to exact 28px multiple (448x448).

    Converts COCO `[x, y, w, h]` bbox -> `[x1, y1, x2, y2]` in 448x448 pixel space and uses a
    2-turn post-offload protocol (Turn 1 overview -> Turn 2 referring grounding) to avoid T1 leak!
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    meta_path = cache_dir / f"refcoco_{max_samples}_{target_size}x{target_size}.json"
    img_dir = cache_dir / f"refcoco_imgs_{target_size}x{target_size}"
    img_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]]
    if meta_path.exists():
        records = json.loads(meta_path.read_text(encoding="utf-8"))
    else:
        from datasets import load_dataset

        print(f"[{_ts()}] Streaming {max_samples} real samples from lmms-lab/RefCOCO ...", flush=True)
        ds = load_dataset("lmms-lab/RefCOCO", split="val", streaming=True)
        records = []
        seen_qids: set[str] = set()
        for row in ds:
            img_obj = row.get("image")
            bbox = row.get("bbox")
            ans_list = row.get("answer")
            qid = str(row.get("question_id", len(records)))
            if img_obj is None or not bbox or len(bbox) < 4 or not ans_list or qid in seen_qids:
                continue
            expr = str(ans_list[0] if isinstance(ans_list, list) else ans_list).strip()
            if not expr:
                continue
            ow, oh = img_obj.size
            if ow < 64 or oh < 64:
                continue
            bx, by, bw, bh = [float(v) for v in bbox[:4]]
            if bw <= 4.0 or bh <= 4.0:
                continue
            seen_qids.add(qid)
            img = img_obj.convert("RGB").resize((target_size, target_size), Image.Resampling.BICUBIC)
            img_path = img_dir / f"rc_{len(records):04d}.jpg"
            img.save(img_path, quality=92)

            sx, sy = target_size / float(ow), target_size / float(oh)
            x1 = max(0.0, min(float(target_size), bx * sx))
            y1 = max(0.0, min(float(target_size), by * sy))
            x2 = max(0.0, min(float(target_size), (bx + bw) * sx))
            y2 = max(0.0, min(float(target_size), (by + bh) * sy))
            if x2 - x1 < 4.0 or y2 - y1 < 4.0:
                continue
            records.append(
                {
                    "id": f"refcoco_{len(records):04d}",
                    "image_path": str(img_path),
                    "expr": expr,
                    "gt_box": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                    "img_w": target_size,
                    "img_h": target_size,
                }
            )
            if len(records) >= max_samples:
                break
        meta_path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")

    samples: list[MultiTurnSessionSample] = []
    for rec in records[:max_samples]:
        img = Image.open(rec["image_path"]).convert("RGB")
        gt_box = rec["gt_box"]
        q1 = "Briefly describe the scene in three words."
        q2 = f"Locate '{rec['expr']}' in the image and output its 2D bounding box as [x1, y1, x2, y2]."
        samples.append(
            MultiTurnSessionSample(
                session_id=rec["id"],
                benchmark="RefCOCO-2Turn",
                task_type="spatial",
                turns=[
                    TurnInput(question=q1, new_images=[img], ground_truth="", metadata={"overview": True}),
                    TurnInput(
                        question=q2,
                        ground_truth=gt_box,
                        metadata={"gt_box": gt_box, "img_w": rec["img_w"], "img_h": rec["img_h"]},
                    ),
                ],
                metadata={"img_w": rec["img_w"], "img_h": rec["img_h"], "eval_turn_idx": 1},
            )
        )
    return samples


def evaluate_grounding_policy(
    runner: MultiTurnSessionRunner,
    policy: Any,
    samples: list[MultiTurnSessionSample],
    max_new_tokens_eval: int = 36,
    max_new_tokens_turn1: int = 8,
    print_first_k: int = 0,
) -> dict[str, Any]:
    """Run grounding samples, scoring strictly on `eval_turn_idx` with PiB, IoU@0.5, Drift(px)."""
    pib_list: list[int] = []
    iou50_list: list[int] = []
    iou_vals: list[float] = []
    drifts: list[float] = []
    parsed_list: list[int] = []
    etas: list[float] = []
    pcies: list[float] = []
    recalls: list[float] = []
    e2es: list[float] = []
    raw_items: list[dict[str, Any]] = []

    for idx, s in enumerate(samples):
        eval_t = int(s.metadata.get("eval_turn_idx", len(s.turns) - 1))
        img_w = int(s.metadata.get("img_w", 560))
        img_h = int(s.metadata.get("img_h", 560))
        # Use short Turn-1 generation for 2-turn benchmarks to save time while still running full Turn-1 decode+offload
        out = runner.run_session(
            policy=policy,
            turns=s.turns,
            session_id=s.session_id,
            max_new_tokens=max_new_tokens_eval,
        )
        pred_text = out.turns[eval_t].prediction
        gt_box = s.turns[eval_t].ground_truth
        m = compute_box_metrics(pred_text, gt_box, img_w=img_w, img_h=img_h)
        pib_list.append(m["pib"])
        iou50_list.append(m["iou50"])
        iou_vals.append(m["iou"])
        parsed_list.append(m["parsed"])
        if m["drift_px"] is not None:
            drifts.append(m["drift_px"])

        etas.append(float(out.profile.eta_gpu_measured) * 100.0)
        pcies.append(float(out.profile.pcie_total_mb))
        e2es.append(float(out.profile.session_e2e_ms))
        orac = out.extra_diagnostics.get("oracle_page_recall")
        if orac is not None:
            recalls.append(float(orac) * 100.0)

        item = {
            "session_id": s.session_id,
            "gt_box": gt_box,
            "pred": pred_text,
            "pib": m["pib"],
            "iou50": m["iou50"],
            "iou": round(m["iou"], 4),
            "drift_px": None if m["drift_px"] is None else round(m["drift_px"], 2),
        }
        raw_items.append(item)
        if idx < print_first_k:
            print(f"    [Sample {idx}] {policy.name} | gt={gt_box} | pred={pred_text!r} | pib={m['pib']} iou={m['iou']:.2f}", flush=True)

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    n = max(1, len(samples))
    return {
        "summary": {
            "Method": policy.name,
            "N": len(samples),
            "Point-in-Box (%)": round(100.0 * sum(pib_list) / n, 2),
            "IoU@0.5 (%)": round(100.0 * sum(iou50_list) / n, 2),
            "Mean IoU (%)": round(100.0 * sum(iou_vals) / n, 2),
            "Mean Drift (px)": round(sum(drifts) / max(1, len(drifts)), 1) if drifts else float("nan"),
            "Parse Rate (%)": round(100.0 * sum(parsed_list) / n, 1),
            "eta_GPU (%)": round(sum(etas) / n, 2),
            "PCIe (MiB)": round(sum(pcies) / n, 2),
            "Page Recall@K (%)": round(sum(recalls) / len(recalls), 2) if recalls else float("nan"),
            "E2E (ms)": round(sum(e2es) / n, 1),
        },
        "pib_list": pib_list,
        "iou50_list": iou50_list,
        "raw": raw_items,
    }


def run_part_v1(
    runner: MultiTurnSessionRunner,
    data_dir: str,
    out_dir: Path,
    n_sessions: int = 50,
    resume: bool = False,
) -> float:
    """Part V1: Decoupled Scorer Decomposition + Clean-Regime Inverse M-RoPE + Beta + h_w Sweep."""
    csv_path = out_dir / "v1_scorer_decoupled_ablation.csv"
    if resume and csv_path.exists():
        print(f"[{_ts()}] [V1] Skipping (already exists: {csv_path})", flush=True)
        df = pd.read_csv(csv_path)
        r11 = df.loc[df["Variant"].str.startswith("V1_11"), "Avg Acc (%)"]
        r13 = df.loc[df["Variant"].str.startswith("V1_13"), "Avg Acc (%)"]
        if len(r11) and len(r13) and float(r11.iloc[0]) >= float(r13.iloc[0]) - 0.5:
            return 1.0
        return 0.6

    print(f"\n[{_ts()}] === [Part V1] Decoupled Scorer & Clean-Regime Inv-MRoPE ({n_sessions} MT-DocVQA) ===", flush=True)
    set_processor_pixels(runner.processor, 256 * 28 * 28, 1024 * 28 * 28)
    samples = load_mt_ocr_benchmark(
        "MT-DocVQA",
        data_dir=data_dir,
        max_sessions=n_sessions,
        allow_synthetic_fallback=False,
        session_offset=10,
    )

    specs: list[tuple[str, str, Any]] = [
        ("Ceiling", "V1_00: Full Cache (100% Upper Bound)", FullCachePolicy()),
        # --- Group A: Decouple C3 -> C5 (Hyperbox vs Ellipsoid, Raw vs Softmax vs Sink, beta in {0.0, 0.6, 1.0}) ---
        (
            "Decouple C5",
            "V1_01: Inv-MRoPE + Hyperbox + Raw (Old C3)",
            SpatialShelfCh3Policy(
                SpatialShelfConfig(
                    rho_a=0.08, rho_r=0.10, scorer_mode="ours_inv_mrope", bound_mode="hyperbox",
                    use_query_softmax=False, use_sink_calibration=False, query_agg_mode="mean",
                    horiz_continuation_weight=0.0, gqa_mode="gqa_per_kv_head", record_oracle_recall=True,
                ),
                name="V1_01: Inv-MRoPE + Hyperbox + Raw",
            ),
        ),
        (
            "Decouple C5",
            "V1_02: Inv-MRoPE + Hyperbox + Softmax (No Sink)",
            SpatialShelfCh3Policy(
                SpatialShelfConfig(
                    rho_a=0.08, rho_r=0.10, scorer_mode="ours_inv_mrope", bound_mode="hyperbox",
                    use_query_softmax=True, use_sink_calibration=False, query_agg_mode="mean",
                    horiz_continuation_weight=0.0, gqa_mode="gqa_per_kv_head", record_oracle_recall=True,
                ),
                name="V1_02: Inv-MRoPE + Hyperbox + Softmax (No Sink)",
            ),
        ),
        (
            "Decouple C5",
            "V1_03: Inv-MRoPE + Hyperbox + Softmax + Sink",
            SpatialShelfCh3Policy(
                SpatialShelfConfig(
                    rho_a=0.08, rho_r=0.10, scorer_mode="ours_inv_mrope", bound_mode="hyperbox",
                    use_query_softmax=True, use_sink_calibration=True, query_agg_mode="mean",
                    horiz_continuation_weight=0.0, gqa_mode="gqa_per_kv_head", record_oracle_recall=True,
                ),
                name="V1_03: Inv-MRoPE + Hyperbox + Softmax + Sink",
            ),
        ),
        (
            "Decouple C5",
            "V1_04: Inv-MRoPE + Ellipsoid(beta=1.0) + Raw",
            SpatialShelfCh3Policy(
                SpatialShelfConfig(
                    rho_a=0.08, rho_r=0.10, scorer_mode="ours_inv_mrope", bound_mode="ellipsoid",
                    ellipsoid_beta=1.0, use_query_softmax=False, use_sink_calibration=False,
                    query_agg_mode="mean", horiz_continuation_weight=0.0, gqa_mode="gqa_per_kv_head",
                    record_oracle_recall=True,
                ),
                name="V1_04: Inv-MRoPE + Ellipsoid(beta=1.0) + Raw",
            ),
        ),
        (
            "Decouple C5",
            "V1_05: Inv-MRoPE + Ellipsoid(beta=1.0) + Softmax (No Sink)",
            SpatialShelfCh3Policy(
                SpatialShelfConfig(
                    rho_a=0.08, rho_r=0.10, scorer_mode="ours_inv_mrope", bound_mode="ellipsoid",
                    ellipsoid_beta=1.0, use_query_softmax=True, use_sink_calibration=False,
                    query_agg_mode="mean", horiz_continuation_weight=0.0, gqa_mode="gqa_per_kv_head",
                    record_oracle_recall=True,
                ),
                name="V1_05: Inv-MRoPE + Ellipsoid(beta=1.0) + Softmax (No Sink)",
            ),
        ),
        (
            "Decouple C5",
            "V1_06: Inv-MRoPE + Ellipsoid(beta=1.0) + Softmax + Sink (Zero-Param)",
            SpatialShelfCh3Policy(
                SpatialShelfConfig(
                    rho_a=0.08, rho_r=0.10, scorer_mode="ours_inv_mrope", bound_mode="ellipsoid",
                    ellipsoid_beta=1.0, use_query_softmax=True, use_sink_calibration=True,
                    query_agg_mode="mean", horiz_continuation_weight=0.0, gqa_mode="gqa_per_kv_head",
                    record_oracle_recall=True,
                ),
                name="V1_06: Inv-MRoPE + Ellipsoid(beta=1.0) + Softmax + Sink",
            ),
        ),
        (
            "Beta Sweep",
            "V1_07: Inv-MRoPE + Ellipsoid(beta=0.6) + Softmax + Sink (Old C5)",
            SpatialShelfCh3Policy(
                SpatialShelfConfig(
                    rho_a=0.08, rho_r=0.10, scorer_mode="ours_inv_mrope", bound_mode="ellipsoid",
                    ellipsoid_beta=0.6, use_query_softmax=True, use_sink_calibration=True,
                    query_agg_mode="mean", horiz_continuation_weight=0.0, gqa_mode="gqa_per_kv_head",
                    record_oracle_recall=True,
                ),
                name="V1_07: Inv-MRoPE + Ellipsoid(beta=0.6) + Softmax + Sink",
            ),
        ),
        (
            "Beta Sweep",
            "V1_08: Inv-MRoPE + Ellipsoid(beta=0.0, Mean-Only) + Softmax + Sink",
            SpatialShelfCh3Policy(
                SpatialShelfConfig(
                    rho_a=0.08, rho_r=0.10, scorer_mode="ours_inv_mrope", bound_mode="ellipsoid",
                    ellipsoid_beta=0.0, use_query_softmax=True, use_sink_calibration=True,
                    query_agg_mode="mean", horiz_continuation_weight=0.0, gqa_mode="gqa_per_kv_head",
                    record_oracle_recall=True,
                ),
                name="V1_08: Inv-MRoPE + Ellipsoid(beta=0.0, Mean-Only) + Softmax + Sink",
            ),
        ),
        # --- Group B: Clean-Regime Inverse M-RoPE Verification (with Ellipsoid(beta=1.0) + Sink + max_plus_last) ---
        (
            "Clean Inv-MRoPE",
            "V1_09: Post-RoPE + Ellipsoid(1.0) + Sink + max_plus_last",
            SpatialShelfCh3Policy(
                SpatialShelfConfig(
                    rho_a=0.08, rho_r=0.10, scorer_mode="post_rope_bbox", bound_mode="ellipsoid",
                    ellipsoid_beta=1.0, use_query_softmax=True, use_sink_calibration=True,
                    query_agg_mode="max_plus_last", horiz_continuation_weight=0.0,
                    gqa_mode="gqa_per_kv_head", record_oracle_recall=True,
                ),
                name="V1_09: Post-RoPE (Clean Regime)",
            ),
        ),
        (
            "Clean Inv-MRoPE",
            "V1_10: Pre-RoPE No-Rot + Ellipsoid(1.0) + Sink + max_plus_last",
            SpatialShelfCh3Policy(
                SpatialShelfConfig(
                    rho_a=0.08, rho_r=0.10, scorer_mode="pre_rope_no_rot", bound_mode="ellipsoid",
                    ellipsoid_beta=1.0, use_query_softmax=True, use_sink_calibration=True,
                    query_agg_mode="max_plus_last", horiz_continuation_weight=0.0,
                    gqa_mode="gqa_per_kv_head", record_oracle_recall=True,
                ),
                name="V1_10: Pre-RoPE No-Rot (Clean Regime)",
            ),
        ),
        (
            "Clean Inv-MRoPE",
            "V1_11: Centroid Inv-MRoPE + Ellipsoid(1.0) + Sink + max_plus_last",
            SpatialShelfCh3Policy(
                SpatialShelfConfig(
                    rho_a=0.08, rho_r=0.10, scorer_mode="ours_inv_mrope", bound_mode="ellipsoid",
                    ellipsoid_beta=1.0, use_query_softmax=True, use_sink_calibration=True,
                    query_agg_mode="max_plus_last", horiz_continuation_weight=0.0,
                    gqa_mode="gqa_per_kv_head", record_oracle_recall=True,
                ),
                name="V1_11: Centroid Inv-MRoPE (beta=1.0, h_w=0.0)",
            ),
        ),
        (
            "Clean Inv-MRoPE",
            "V1_12: Exact Delta-Pos + Ellipsoid(1.0) + Sink + max_plus_last",
            SpatialShelfCh3Policy(
                SpatialShelfConfig(
                    rho_a=0.08, rho_r=0.10, scorer_mode="rel_pos_exact_bounds", bound_mode="ellipsoid",
                    ellipsoid_beta=1.0, use_query_softmax=True, use_sink_calibration=True,
                    query_agg_mode="max_plus_last", horiz_continuation_weight=0.0,
                    gqa_mode="gqa_per_kv_head", record_oracle_recall=True,
                ),
                name="V1_12: Exact Delta-Pos (beta=1.0, h_w=0.0)",
            ),
        ),
        # --- Group C: beta=0.6 & horiz_continuation_weight=0.22 high-N check ---
        (
            "Heuristic Check",
            "V1_13: Centroid Inv-MRoPE + Ellipsoid(0.6) + Sink + max_plus_last (h_w=0.0)",
            SpatialShelfCh3Policy(
                SpatialShelfConfig(
                    rho_a=0.08, rho_r=0.10, scorer_mode="ours_inv_mrope", bound_mode="ellipsoid",
                    ellipsoid_beta=0.6, use_query_softmax=True, use_sink_calibration=True,
                    query_agg_mode="max_plus_last", horiz_continuation_weight=0.0,
                    gqa_mode="gqa_per_kv_head", record_oracle_recall=True,
                ),
                name="V1_13: Centroid Inv-MRoPE (beta=0.6, h_w=0.0)",
            ),
        ),
        (
            "Heuristic Check",
            "V1_14: V1_13 + horiz_continuation=0.22 (Old C7)",
            SpatialShelfCh3Policy(
                SpatialShelfConfig(
                    rho_a=0.08, rho_r=0.10, scorer_mode="ours_inv_mrope", bound_mode="ellipsoid",
                    ellipsoid_beta=0.6, use_query_softmax=True, use_sink_calibration=True,
                    query_agg_mode="max_plus_last", horiz_continuation_weight=0.22,
                    gqa_mode="gqa_per_kv_head", record_oracle_recall=True,
                ),
                name="V1_14: Centroid Inv-MRoPE (beta=0.6, h_w=0.22)",
            ),
        ),
    ]

    rows: list[dict[str, Any]] = []
    acc_map: dict[str, float] = {}
    for group_lbl, var_lbl, pol in specs:
        t0 = time.perf_counter()
        res = evaluate_policy_on_samples(runner, pol, samples, max_new_tokens=24)
        s_row = dict(res["summary"])
        s_row.pop("Method", None)
        row = {"Group": group_lbl, "Variant": var_lbl, **s_row, "Time (s)": round(time.perf_counter() - t0, 1)}
        rows.append(row)
        acc_map[var_lbl[:5]] = float(row["Avg Acc (%)"])
        print(
            f"  [V1] {var_lbl}: Acc={row['Avg Acc (%)']}% | Recall@K={row.get('Page Recall@K (%)', 'nan')}% | {row['Time (s)']}s",
            flush=True,
        )

    save_table_outputs(rows, out_dir, "v1_scorer_decoupled_ablation")
    best_beta = 1.0 if acc_map.get("V1_11", 0.0) >= acc_map.get("V1_13", 0.0) - 0.5 else 0.6
    print(f"[{_ts()}] [V1] Done! Selected clean ellipsoid_beta={best_beta} for Part V2/V3.", flush=True)
    return best_beta


def run_part_v2(
    runner: MultiTurnSessionRunner,
    data_dir: str,
    out_dir: Path,
    ellipsoid_beta: float = 1.0,
    doc_sessions: int = 60,
    vqa_sessions: int = 100,
    resume: bool = False,
) -> None:
    """Part V2: High-Power D2 vs D3 (Same Per-KV Oracle), 2D vs 1D vs P=4, Anchors on OCR & Natural VQA."""
    jobs = [
        ("MT-DocVQA", doc_sessions, 256 * 28 * 28, 1024 * 28 * 28, 24, "v2_gqa_paging_anchors_mt_docvqa"),
        ("MT-VQA-v2", vqa_sessions, 128 * 28 * 28, 768 * 28 * 28, 16, "v2_gqa_paging_anchors_mt_vqav2"),
    ]
    for bm, n_sess, min_px, max_px, max_tok, stem in jobs:
        csv_path = out_dir / f"{stem}.csv"
        if resume and csv_path.exists():
            print(f"[{_ts()}] [V2] Skipping {bm} (already exists: {csv_path})", flush=True)
            continue

        print(f"\n[{_ts()}] === [Part V2] {bm} (N={n_sess}, beta={ellipsoid_beta}, h_w=0.0, per-KV Oracle) ===", flush=True)
        set_processor_pixels(runner.processor, min_px, max_px)
        if bm == "MT-DocVQA":
            samples = load_mt_ocr_benchmark(
                bm, data_dir=data_dir, max_sessions=n_sess, allow_synthetic_fallback=False, session_offset=10
            )
        else:
            samples = load_multiturn_benchmark(
                bm, data_dir=data_dir, max_sessions=n_sess, allow_synthetic_fallback=False, session_offset=0
            )

        def _cfg(**kw: Any) -> SpatialShelfConfig:
            base = dict(
                rho_a=0.08,
                rho_r=0.10,
                anchor_mode="uniform_2d",
                page_mode="morton_2d",
                page_h=4,
                page_w=4,
                align_remainder=True,
                scorer_mode="ours_inv_mrope",
                bound_mode="ellipsoid",
                ellipsoid_beta=ellipsoid_beta,
                use_query_softmax=True,
                use_sink_calibration=True,
                query_agg_mode="max_plus_last",
                horiz_continuation_weight=0.0,
                gqa_mode="gqa_per_kv_head",
                record_oracle_recall=True,
                force_per_kv_oracle=True,
            )
            base.update(kw)
            return SpatialShelfConfig(**base)

        specs: list[tuple[str, Any, bool, bool]] = [
            ("Full Cache (100%)", FullCachePolicy(), False, False),
            (
                f"D3: 2D P=16 Per-KV (A=8%, R=10%, beta={ellipsoid_beta})",
                SpatialShelfCh3Policy(_cfg(gqa_mode="gqa_per_kv_head"), name="D3: 2D P=16 Per-KV (A=8%, R=10%)"),
                True, True,
            ),
            (
                f"D2: 2D P=16 Shared-KV (A=8%, R=10%, beta={ellipsoid_beta})",
                SpatialShelfCh3Policy(_cfg(gqa_mode="gqa_group_shared"), name="D2: 2D P=16 Shared-KV (A=8%, R=10%)"),
                True, True,
            ),
            (
                "B1: 1D P=16 Per-KV (A=8%, R=10%)",
                SpatialShelfCh3Policy(_cfg(page_mode="raster_1d"), name="B1: 1D P=16 Per-KV (A=8%, R=10%)"),
                True, False,
            ),
            (
                "B3: 2D P=4 Per-KV (A=8%, R=10%)",
                SpatialShelfCh3Policy(_cfg(page_h=2, page_w=2), name="B3: 2D P=4 Per-KV (A=8%, R=10%)"),
                True, False,
            ),
            (
                "A1: No-Anchor Iso (A=0%, R=18%)",
                SpatialShelfCh3Policy(
                    _cfg(anchor_mode="none", rho_a=0.0, rho_r=0.18, align_remainder=False),
                    name="A1: No-Anchor Iso (A=0%, R=18%)",
                ),
                True, False,
            ),
            (
                "A0: No-Anchor Lean (A=0%, R=15%)",
                SpatialShelfCh3Policy(
                    _cfg(anchor_mode="none", rho_a=0.0, rho_r=0.15, align_remainder=False),
                    name="A0: No-Anchor Lean (A=0%, R=15%)",
                ),
                True, False,
            ),
            (
                "A2: Random Anchor (A=8%, R=10%)",
                SpatialShelfCh3Policy(
                    _cfg(anchor_mode="random", rho_a=0.08, rho_r=0.10),
                    name="A2: Random Anchor (A=8%, R=10%)",
                ),
                True, False,
            ),
        ]

        rows: list[dict[str, Any]] = []
        for lbl, pol, inc_geom, inc_pcie in specs:
            t0 = time.perf_counter()
            res = evaluate_policy_on_samples(
                runner,
                pol,
                samples,
                max_new_tokens=max_tok,
                include_geometry_stats=inc_geom,
                include_pcie_detail=inc_pcie,
            )
            s_row = dict(res["summary"])
            s_row.pop("Method", None)
            row = {"Benchmark": f"{bm} (N={n_sess})", "Variant": lbl, **s_row, "Time (s)": round(time.perf_counter() - t0, 1)}
            rows.append(row)
            print(
                f"  [V2 {bm}] {lbl}: Acc={row['Avg Acc (%)']}% | eta={row['eta_GPU (%)']}% | Recall@K={row.get('Page Recall@K (%)', 'nan')}% | PCIe={row['PCIe (MiB)']} MiB",
                flush=True,
            )
        save_table_outputs(rows, out_dir, stem)


def run_part_v3(
    runner: MultiTurnSessionRunner,
    data_dir: str,
    out_dir: Path,
    ellipsoid_beta: float = 1.0,
    n_synth: int = 200,
    n_real: int = 160,
    sanity_only: bool = False,
    resume: bool = False,
) -> None:
    """Part V3: Statistically Powered 2D Grounding (N=200 Synthetic + N=160 ScreenSpot + N=160 RefCOCO)."""
    cache_dir = Path(data_dir) / "grounding_cache"

    # --- V3a: N=200 Randomized Continuous Synthetic 560x560 UI Grounding ---
    csv_a = out_dir / "v3a_synthetic_grounding_200.csv"
    if not (resume and csv_a.exists()):
        n_a = 6 if sanity_only else n_synth
        print(f"\n[{_ts()}] === [Part V3a] Randomized Synthetic UI Grounding (N={n_a}, 560x560) ===", flush=True)
        set_processor_pixels(runner.processor, 128 * 28 * 28, 768 * 28 * 28)
        syn_samples = build_randomized_synthetic_grounding_samples(num_samples=n_a, image_size=560, seed=2026)
        pols_a = [
            FullCachePolicy(),
            MRoPEDriftControlPolicy(anchor_mode="none", total_keep_ratio=0.16, anchor_ratio=0.0, prune_layer=2),
            MRoPEDriftControlPolicy(anchor_mode="random", total_keep_ratio=0.16, anchor_ratio=0.08, prune_layer=2),
            MRoPEDriftControlPolicy(anchor_mode="uniform_2d", total_keep_ratio=0.16, anchor_ratio=0.08, prune_layer=2),
        ]
        res_a = {}
        rows_a = []
        for pol in pols_a:
            r = evaluate_grounding_policy(runner, pol, syn_samples, max_new_tokens_eval=36, print_first_k=2 if sanity_only else 0)
            res_a[pol.name] = r
            rows_a.append(r["summary"])
            print(f"  [V3a] {pol.name}: PiB={r['summary']['Point-in-Box (%)']}% | IoU@0.5={r['summary']['IoU@0.5 (%)']}% | Drift={r['summary']['Mean Drift (px)']} px", flush=True)

        p_fg, b_fg, c_fg = exact_mcnemar_pvalue(
            res_a[pols_a[3].name]["pib_list"], res_a[pols_a[1].name]["pib_list"]
        )
        p_rnd, b_rnd, c_rnd = exact_mcnemar_pvalue(
            res_a[pols_a[3].name]["pib_list"], res_a[pols_a[2].name]["pib_list"]
        )
        stats_a = {
            "mcnemar_uniform_vs_pure_fg": {"p_value": round(p_fg, 6), "uniform_only_wins": b_fg, "fg_only_wins": c_fg},
            "mcnemar_uniform_vs_random": {"p_value": round(p_rnd, 6), "uniform_only_wins": b_rnd, "random_only_wins": c_rnd},
        }
        print(f"  [V3a McNemar] Uniform vs PureFG: p={p_fg:.6f} (b={b_fg}, c={c_fg}) | Uniform vs Random: p={p_rnd:.6f} (b={b_rnd}, c={c_rnd})", flush=True)
        if not sanity_only:
            rows_a[3]["McNemar p vs Base"] = f"p={p_fg:.4g} ({b_fg}/{c_fg})"
            rows_a[3]["McNemar p vs Rand"] = f"p={p_rnd:.4g} ({b_rnd}/{c_rnd})"
            save_table_outputs(rows_a, out_dir, "v3a_synthetic_grounding_200", extra_json={"stats": stats_a})

    # --- V3b & V3c: Real ScreenSpot (560x336) & RefCOCO (448x448) 2-Turn Post-Offload Grounding ---
    real_jobs = [
        ("ScreenSpot", "v3b_screenspot_grounding", load_screenspot_2turn_samples),
        ("RefCOCO", "v3c_refcoco_grounding", load_refcoco_2turn_samples),
    ]
    for bm_name, stem, loader_fn in real_jobs:
        csv_r = out_dir / f"{stem}.csv"
        if not sanity_only and resume and csv_r.exists():
            print(f"[{_ts()}] [V3] Skipping {bm_name} (already exists: {csv_r})", flush=True)
            continue

        n_cur = 5 if sanity_only else n_real
        print(f"\n[{_ts()}] === [Part V3] Real {bm_name} 2-Turn Post-Offload Grounding (N={n_cur}) ===", flush=True)
        set_processor_pixels(runner.processor, 128 * 28 * 28, 768 * 28 * 28)
        samples = loader_fn(cache_dir=cache_dir, max_samples=n_cur)

        def _scfg(**kw: Any) -> SpatialShelfConfig:
            base = dict(
                rho_a=0.08, rho_r=0.10, anchor_mode="uniform_2d",
                page_mode="morton_2d", page_h=4, page_w=4, align_remainder=True,
                scorer_mode="ours_inv_mrope", bound_mode="ellipsoid",
                ellipsoid_beta=ellipsoid_beta, use_query_softmax=True,
                use_sink_calibration=True, query_agg_mode="max_plus_last",
                horiz_continuation_weight=0.0, gqa_mode="gqa_per_kv_head",
                record_oracle_recall=True, force_per_kv_oracle=True,
            )
            base.update(kw)
            return SpatialShelfConfig(**base)

        if sanity_only:
            pols = [FullCachePolicy()]
        else:
            pols = [
                FullCachePolicy(),
                SpatialShelfCh3Policy(
                    _scfg(anchor_mode="none", rho_a=0.0, rho_r=0.18, align_remainder=False),
                    name="Shelf: 0% Anchor + 18% Routed (Iso)",
                ),
                SpatialShelfCh3Policy(
                    _scfg(anchor_mode="none", rho_a=0.0, rho_r=0.15, align_remainder=False),
                    name="Shelf: 0% Anchor + 15% Routed (Lean)",
                ),
                SpatialShelfCh3Policy(
                    _scfg(anchor_mode="random", rho_a=0.08, rho_r=0.10),
                    name="Shelf: 8% Random + 10% Routed",
                ),
                SpatialShelfCh3Policy(
                    _scfg(anchor_mode="uniform_2d", rho_a=0.08, rho_r=0.10),
                    name="Shelf: 8% 2D Uniform + 10% Routed (Ours)",
                ),
                SpatialShelfCh3Policy(
                    _scfg(anchor_mode="uniform_2d", rho_a=0.04, rho_r=0.14),
                    name="Shelf: 4% 2D Uniform + 14% Routed",
                ),
                SpatialShelfCh3Policy(
                    _scfg(anchor_mode="uniform_2d", rho_a=0.08, rho_r=0.10, gqa_mode="gqa_group_shared"),
                    name="Shelf: 8% 2D Uniform + 10% Routed (D2 Shared-KV)",
                ),
            ]

        res_map = {}
        rows_r = []
        for pol in pols:
            r = evaluate_grounding_policy(
                runner, pol, samples, max_new_tokens_eval=36, print_first_k=3 if sanity_only else 0
            )
            res_map[pol.name] = r
            rows_r.append(r["summary"])
            print(
                f"  [V3 {bm_name}] {pol.name}: PiB={r['summary']['Point-in-Box (%)']}% | IoU@0.5={r['summary']['IoU@0.5 (%)']}% | Drift={r['summary']['Mean Drift (px)']} px | eta={r['summary']['eta_GPU (%)']}% | PCIe={r['summary']['PCIe (MiB)']} MiB",
                flush=True,
            )

        if not sanity_only:
            p_iso, b_iso, c_iso = exact_mcnemar_pvalue(
                res_map["Shelf: 8% 2D Uniform + 10% Routed (Ours)"]["pib_list"],
                res_map["Shelf: 0% Anchor + 18% Routed (Iso)"]["pib_list"],
            )
            p_rnd, b_rnd, c_rnd = exact_mcnemar_pvalue(
                res_map["Shelf: 8% 2D Uniform + 10% Routed (Ours)"]["pib_list"],
                res_map["Shelf: 8% Random + 10% Routed"]["pib_list"],
            )
            p_lean, b_lean, c_lean = exact_mcnemar_pvalue(
                res_map["Shelf: 8% 2D Uniform + 10% Routed (Ours)"]["pib_list"],
                res_map["Shelf: 0% Anchor + 15% Routed (Lean)"]["pib_list"],
            )
            p_d2, b_d2, c_d2 = exact_mcnemar_pvalue(
                res_map["Shelf: 8% 2D Uniform + 10% Routed (D2 Shared-KV)"]["pib_list"],
                res_map["Shelf: 8% 2D Uniform + 10% Routed (Ours)"]["pib_list"],
            )
            stats_r = {
                "mcnemar_uniform8_vs_noanc18": {"p_value": round(p_iso, 6), "uniform_wins": b_iso, "noanc18_wins": c_iso},
                "mcnemar_uniform8_vs_random8": {"p_value": round(p_rnd, 6), "uniform_wins": b_rnd, "random_wins": c_rnd},
                "mcnemar_uniform8_vs_noanc15": {"p_value": round(p_lean, 6), "uniform_wins": b_lean, "noanc15_wins": c_lean},
                "mcnemar_d2_vs_d3": {"p_value": round(p_d2, 6), "d2_wins": b_d2, "d3_wins": c_d2},
            }
            print(
                f"  [V3 {bm_name} McNemar] 8%Unif vs 0%+18%: p={p_iso:.4f} ({b_iso}/{c_iso}) | 8%Unif vs 8%Rand: p={p_rnd:.4f} ({b_rnd}/{c_rnd}) | D2 vs D3: p={p_d2:.4f} ({b_d2}/{c_d2})",
                flush=True,
            )
            rows_r[4]["McNemar p vs 0%+18%"] = f"p={p_iso:.4g} ({b_iso}/{c_iso})"
            rows_r[4]["McNemar p vs 8%Rand"] = f"p={p_rnd:.4g} ({b_rnd}/{c_rnd})"
            save_table_outputs(rows_r, out_dir, stem, extra_json={"stats": stats_r})


def main() -> None:
    parser = argparse.ArgumentParser(description="Targeted Ch3 Re-Verification Suite (5 Review Critiques).")
    parser.add_argument("--model-path", type=str, default="/root/vlm/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--data-dir", type=str, default="/root/vlm_data/datasets")
    parser.add_argument("--out-dir", type=Path, default=Path("/content/ch3_review_reverify"))
    parser.add_argument("--v1-sessions", type=int, default=50)
    parser.add_argument("--v2-doc-sessions", type=int, default=60)
    parser.add_argument("--v2-vqa-sessions", type=int, default=100)
    parser.add_argument("--v3-synth-samples", type=int, default=200)
    parser.add_argument("--v3-real-samples", type=int, default=160)
    parser.add_argument("--parts", type=str, default="all", help="Comma-separated subset of v1,v2,v3 or 'all'")
    parser.add_argument("--fixed-beta", type=float, default=None, help="Override ellipsoid_beta when skipping v1 (default 0.6)")
    parser.add_argument("--grounding-sanity-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--warmup", type=int, default=2)
    args = parser.parse_args()

    t_start = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    model, proc = load_qwen_vl_backbone(
        model_path=args.model_path,
        device_str="cuda",
        dtype_str="bfloat16",
        min_pixels=128 * 28 * 28,
        max_pixels=1024 * 28 * 28,
    )
    runner = MultiTurnSessionRunner(model, proc, max_new_tokens=36)
    warmup_runner(runner, build_randomized_synthetic_grounding_samples(num_samples=1)[0], warmup_runs=args.warmup)

    if args.grounding_sanity_only:
        run_part_v3(runner, args.data_dir, args.out_dir, sanity_only=True)
        print(f"[{_ts()}] Grounding sanity check finished in {time.perf_counter()-t_start:.1f}s!", flush=True)
        return

    req_parts = {"v1", "v2", "v3"} if args.parts.strip().lower() == "all" else {
        p.strip().lower() for p in args.parts.split(",") if p.strip()
    }
    best_beta = float(args.fixed_beta) if args.fixed_beta is not None else 0.6
    if "v1" in req_parts:
        best_beta = run_part_v1(runner, args.data_dir, args.out_dir, n_sessions=args.v1_sessions, resume=args.resume)
        if args.fixed_beta is not None:
            best_beta = float(args.fixed_beta)
    if "v2" in req_parts:
        run_part_v2(
            runner,
            args.data_dir,
            args.out_dir,
            ellipsoid_beta=best_beta,
            doc_sessions=args.v2_doc_sessions,
            vqa_sessions=args.v2_vqa_sessions,
            resume=args.resume,
        )
    if "v3" in req_parts:
        run_part_v3(
            runner,
            args.data_dir,
            args.out_dir,
            ellipsoid_beta=best_beta,
            n_synth=args.v3_synth_samples,
            n_real=args.v3_real_samples,
            sanity_only=False,
            resume=args.resume,
        )

    elapsed_min = round((time.perf_counter() - t_start) / 60.0, 2)
    summary = {
        "completed_at": _ts(),
        "elapsed_min": elapsed_min,
        "parts": sorted(req_parts),
        "selected_clean_beta": best_beta,
        "v1_sessions": args.v1_sessions,
        "v2_doc_sessions": args.v2_doc_sessions,
        "v2_vqa_sessions": args.v2_vqa_sessions,
        "v3_synth_samples": args.v3_synth_samples,
        "v3_real_samples": args.v3_real_samples,
    }
    summary_name = "reverify_summary.json" if req_parts == {"v1", "v2", "v3"} else f"reverify_summary_{'_'.join(sorted(req_parts))}.json"
    (args.out_dir / summary_name).write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n[{_ts()}] === ALL REVIEW RE-VERIFICATION EXPERIMENTS COMPLETED ({','.join(sorted(req_parts))}) in {elapsed_min} min ===", flush=True)


if __name__ == "__main__":
    main()
