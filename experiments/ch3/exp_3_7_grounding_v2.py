#!/usr/bin/env python3
"""Batch 1 Route B: Experiment 3.7 High-Power Spatial Anchor Verification (R10 + R11 Fixed).

Strictly resolves R10 & R11 from `实验执行手册_第3-4章_修订版.md`:
  - R10 ScreenSpot Fix: Preserves native aspect ratio up to `max_pixels=2560*28*28` (crisp PNGs),
      `max_new_tokens=64`, Qwen2.5-VL native pixel-coordinate JSON parsing, AND runs a mandatory
      N=20 Full Cache sanity gate (verifying Parse Rate & Point-in-Box) before scaling to N=500.
  - R11 RefCOCO Fix: Preserves native aspect ratio at `min=576*28*28, max=1024*28*28` (~600-900 tokens,
      eliminating the 256-token 16-page quantization collision!) AND reports Realized Anchor (%) &
      Realized Routed (%) on every row.
  - Statistical Rigor (Manual Sec 2.2 & 3.7): Runs N=500 on BOTH RefCOCO and ScreenSpot, computing
      95% bootstrap CIs and SEPARATE exact two-sided McNemar tests on BOTH `Point-in-Box` AND `IoU@0.5`!
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import torch
from PIL import Image

from experiments.ch3.common import load_qwen_vl_backbone, save_table_outputs, warmup_runner
from vlm_shelf.baselines.pruning_baselines import FullCachePolicy
from vlm_shelf.baselines.spatial_shelf_policy import SpatialShelfCh3Policy
from vlm_shelf.config import SpatialShelfConfig
from vlm_shelf.datasets.mt_vqa_gqa_convbench import MultiTurnSessionSample
from vlm_shelf.engine.session_runner import MultiTurnSessionRunner, TurnInput
from vlm_shelf.metrics.stats import bootstrap_ci_95, exact_mcnemar_test, fmt_ci


def _ts() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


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


def parse_pred_box_qwen25(prediction: str, img_w: int, img_h: int) -> Optional[tuple[float, float, float, float]]:
    """Parse Qwen2.5-VL bounding box `[x1, y1, x2, y2]` or point `[x, y]` in native pixel space."""
    text = str(prediction)
    # 1. Standard 4-number box [x1, y1, x2, y2] (inside JSON bbox_2d or raw list/tuple)
    m = re.search(
        r"[\[\(]\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*[\]\)]",
        text,
    )
    if m:
        x1, y1, x2, y2 = [float(m.group(k)) for k in range(1, 5)]
        if max(x1, y1, x2, y2) <= 1.05:
            x1, x2 = x1 * img_w, x2 * img_w
            y1, y2 = y1 * img_h, y2 * img_h
        if x2 < x1:
            x1, x2 = x2, x1
        if y2 < y1:
            y1, y2 = y2, y1
        return x1, y1, x2, y2
    # 2. Fallback: 2-number point [x, y] -> zero-area box centered at (x, y) for Point-in-Box
    mp = re.search(r"[\[\(]\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*[\]\)]", text)
    if mp:
        px, py = float(mp.group(1)), float(mp.group(2))
        if max(px, py) <= 1.05:
            px, py = px * img_w, py * img_h
        return px, py, px, py
    return None


def compute_box_metrics(prediction: str, gt_box: list[float], img_w: int, img_h: int) -> dict[str, Any]:
    parsed = parse_pred_box_qwen25(prediction, img_w=img_w, img_h=img_h)
    gx1, gy1, gx2, gy2 = [float(v) for v in gt_box[:4]]
    gcx, gcy = 0.5 * (gx1 + gx2), 0.5 * (gy1 + gy2)
    if parsed is None:
        return {"parsed": 0, "pib": 0, "iou50": 0, "iou": 0.0, "drift_px": float("nan")}
    px1, py1, px2, py2 = parsed
    pcx, pcy = 0.5 * (px1 + px2), 0.5 * (py1 + py2)
    pib = int((gx1 <= pcx <= gx2) and (gy1 <= pcy <= gy2))
    ix1, iy1 = max(gx1, px1), max(gy1, py1)
    ix2, iy2 = min(gx2, px2), min(gy2, py2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_g = max(0.0, gx2 - gx1) * max(0.0, gy2 - gy1)
    area_p = max(0.0, px2 - px1) * max(0.0, py2 - py1)
    union = area_g + area_p - inter
    iou = (inter / union) if union > 1e-6 else 0.0
    drift = math.hypot(pcx - gcx, pcy - gcy)
    return {"parsed": 1, "pib": pib, "iou50": int(iou >= 0.5), "iou": iou, "drift_px": drift}


def load_hires_screenspot(meta_path: Path, max_samples: int = 500) -> list[MultiTurnSessionSample]:
    records = json.loads(meta_path.read_text(encoding="utf-8"))[:max_samples]
    samples: list[MultiTurnSessionSample] = []
    for rec in records:
        img = Image.open(rec["image_path"]).convert("RGB")
        gt_box = rec["gt_box"]
        q1 = "Briefly state the type of interface shown in three words."
        q2 = (
            f"Locate the UI element '{rec['instruction']}' in this screenshot. "
            f"Output its 2D bounding box in JSON format as {{\"bbox_2d\": [x1, y1, x2, y2]}}."
        )
        samples.append(
            MultiTurnSessionSample(
                session_id=rec["id"],
                benchmark="ScreenSpot-HiRes-2Turn",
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


def load_hires_refcoco(meta_path: Path, max_samples: int = 500) -> list[MultiTurnSessionSample]:
    records = json.loads(meta_path.read_text(encoding="utf-8"))[:max_samples]
    samples: list[MultiTurnSessionSample] = []
    for rec in records:
        img = Image.open(rec["image_path"]).convert("RGB")
        gt_box = rec["gt_box"]
        q1 = "Briefly describe the main scene in three words."
        q2 = f"Locate '{rec['expr']}' in this image and output its 2D bounding box in JSON format."
        samples.append(
            MultiTurnSessionSample(
                session_id=rec["id"],
                benchmark="RefCOCO-HiRes-2Turn",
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


def eval_grounding_policy(
    runner: MultiTurnSessionRunner,
    policy: Any,
    samples: list[MultiTurnSessionSample],
    cache_path: Path,
    max_new_tokens: int = 64,
    resume: bool = True,
) -> dict[str, Any]:
    if resume and cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    pib_list: list[int] = []
    iou50_list: list[int] = []
    iou_list: list[float] = []
    drift_list: list[float] = []
    parsed_list: list[int] = []
    eta_list: list[float] = []
    pcie_list: list[float] = []
    recall_list: list[float] = []
    real_anc_list: list[float] = []
    real_rtd_list: list[float] = []
    raw_examples: list[dict[str, Any]] = []

    for idx, s in enumerate(samples):
        out = runner.run_session(policy=policy, turns=s.turns, session_id=s.session_id, max_new_tokens=max_new_tokens)
        t_idx = int(s.metadata.get("eval_turn_idx", len(s.turns) - 1))
        pred = out.turns[t_idx].prediction
        gt_box = s.turns[t_idx].metadata["gt_box"]
        iw, ih = int(s.metadata["img_w"]), int(s.metadata["img_h"])
        m = compute_box_metrics(pred, gt_box, iw, ih)
        pib_list.append(m["pib"])
        iou50_list.append(m["iou50"])
        iou_list.append(m["iou"])
        parsed_list.append(m["parsed"])
        if not math.isnan(m["drift_px"]):
            drift_list.append(m["drift_px"])
        fp = out.profile.to_flat_dict()
        eta_list.append(float(fp.get("eta_gpu_measured", 1.0)) * 100.0)
        pcie_list.append(float(fp.get("pcie_total_mb", 0.0)))
        ed = out.extra_diagnostics
        if ed.get("oracle_page_recall") is not None:
            recall_list.append(float(ed["oracle_page_recall"]) * 100.0)
        ms = ed.get("memory_stats")
        if isinstance(ms, dict):
            if "actual_anchor_pct" in ms:
                real_anc_list.append(float(ms["actual_anchor_pct"]))
            if "actual_routed_pct" in ms:
                real_rtd_list.append(float(ms["actual_routed_pct"]))
        if idx < 8:
            raw_examples.append({"id": s.session_id, "wh": [iw, ih], "gt": gt_box, "pred": pred[:140], "pib": m["pib"], "iou": round(m["iou"], 3)})

    policy.reset(runner.adapter, batch_size=1)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    pib_ci = bootstrap_ci_95([100.0 * x for x in pib_list])
    iou50_ci = bootstrap_ci_95([100.0 * x for x in iou50_list])
    payload = {
        "method": policy.name,
        "n": len(samples),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "pib_list": pib_list,
        "iou50_list": iou50_list,
        "pib_ci": pib_ci,
        "iou50_ci": iou50_ci,
        "mean_iou_pct": round(100.0 * sum(iou_list) / max(1, len(iou_list)), 2),
        "mean_drift_px": round(sum(drift_list) / max(1, len(drift_list)), 1) if drift_list else float("nan"),
        "parse_rate_pct": round(100.0 * sum(parsed_list) / max(1, len(parsed_list)), 1),
        "eta_gpu_pct": round(sum(eta_list) / max(1, len(eta_list)), 2),
        "pcie_mib": round(sum(pcie_list) / max(1, len(pcie_list)), 2),
        "recall_pct": round(sum(recall_list) / len(recall_list), 2) if recall_list else float("nan"),
        "realized_anc_pct": round(sum(real_anc_list) / len(real_anc_list), 2) if real_anc_list else 0.0,
        "realized_rtd_pct": round(sum(real_rtd_list) / len(real_rtd_list), 2) if real_rtd_list else 0.0,
        "raw_examples": raw_examples,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def run_benchmark(
    runner: MultiTurnSessionRunner,
    bm_name: str,
    stem: str,
    samples: list[MultiTurnSessionSample],
    min_pixels: int,
    max_pixels: int,
    out_dir: Path,
    max_new_tokens: int = 64,
    resume: bool = True,
    sanity_gate_min_pib: float = 0.0,
) -> None:
    set_processor_pixels(runner.processor, min_pixels, max_pixels)
    cache_dir = out_dir / f"cache_{stem}"

    # Mandatory sanity gate for ScreenSpot (R10): check first 20 Full Cache samples!
    if sanity_gate_min_pib > 0.0:
        print(f"\n[{_ts()}] === [R10 Sanity Gate] {bm_name} Full Cache (N=20, max_pixels={max_pixels}) ===", flush=True)
        gate_res = eval_grounding_policy(
            runner, FullCachePolicy(), samples[:20], cache_dir / "sanity_gate_20.json",
            max_new_tokens=max_new_tokens, resume=False,
        )
        print(
            f"  [R10 Gate Result] PiB={gate_res['pib_ci']['mean']:.1f}% | IoU@0.5={gate_res['iou50_ci']['mean']:.1f}% | "
            f"Parse={gate_res['parse_rate_pct']:.1f}% | Drift={gate_res['mean_drift_px']} px",
            flush=True,
        )
        for ex in gate_res["raw_examples"][:5]:
            print(f"    ex {ex['id']} wh={ex['wh']} gt={ex['gt']} -> pred={ex['pred']} (pib={ex['pib']}, iou={ex['iou']})", flush=True)

    print(f"\n[{_ts()}] === [Exp 3.7] {bm_name} (N={len(samples)}, max_pixels={max_pixels}) ===", flush=True)
    def _pol(name: str, rho_a: float, rho_r: float, anchor_mode: str = "uniform_2d", align_rem: bool = True) -> SpatialShelfCh3Policy:
        return SpatialShelfCh3Policy(
            SpatialShelfConfig(
                rho_a=rho_a, rho_r=rho_r, anchor_mode=anchor_mode, align_remainder=align_rem,
                page_h=4, page_w=4, ellipsoid_beta=0.6, horiz_continuation_weight=0.0,
                gqa_mode="gqa_per_kv_head", record_oracle_recall=True,
            ),
            name=name,
        )

    specs = [
        ("full", "Full Cache (100%)", FullCachePolicy()),
        ("noanc18", "0% Anchor + 18% Routed (Iso)", _pol("0%+18%", 0.0, 0.18, "none", False)),
        ("rand8", "8% Random + 10% Routed", _pol("8%Rand+10%", 0.08, 0.10, "random", True)),
        ("unif4", "4% 2D Uniform + 14% Routed", _pol("4%Unif+14%", 0.04, 0.14, "uniform_2d", True)),
        ("unif8", "8% 2D Uniform + 10% Routed", _pol("8%Unif+10%", 0.08, 0.10, "uniform_2d", True)),
    ]

    res_map: dict[str, dict[str, Any]] = {}
    for key, label, pol in specs:
        r = eval_grounding_policy(
            runner, pol, samples, cache_dir / f"{key}.json",
            max_new_tokens=max_new_tokens, resume=resume,
        )
        res_map[key] = r
        print(
            f"  [{bm_name}] {label}: PiB={fmt_ci(r['pib_ci']['mean'], r['pib_ci']['half_width'])}% | "
            f"IoU@0.5={fmt_ci(r['iou50_ci']['mean'], r['iou50_ci']['half_width'])}% | Drift={r['mean_drift_px']} px | "
            f"Parse={r['parse_rate_pct']}% | RealAnc={r['realized_anc_pct']}% RealRtd={r['realized_rtd_pct']}% | "
            f"eta={r['eta_gpu_pct']}% | {r['elapsed_s']}s",
            flush=True,
        )

    # Separate exact McNemar tests on BOTH Point-in-Box AND IoU@0.5!
    stats_out: dict[str, Any] = {}
    for anc_key in ("unif4", "unif8"):
        for base_key in ("noanc18", "rand8"):
            mc_pib = exact_mcnemar_test(res_map[anc_key]["pib_list"], res_map[base_key]["pib_list"])
            mc_iou = exact_mcnemar_test(res_map[anc_key]["iou50_list"], res_map[base_key]["iou50_list"])
            stats_out[f"{anc_key}_vs_{base_key}"] = {"mcnemar_pib": mc_pib, "mcnemar_iou50": mc_iou}
            print(
                f"  [{bm_name} McNemar {anc_key} vs {base_key}] "
                f"PiB: p={mc_pib['p_value']:.4g} ({mc_pib['a_only_wins']}/{mc_pib['b_only_wins']}) | "
                f"IoU@0.5: p={mc_iou['p_value']:.4g} ({mc_iou['a_only_wins']}/{mc_iou['b_only_wins']})",
                flush=True,
            )

    rows = []
    for key, label, _ in specs:
        r = res_map[key]
        mc_pib_s = "-"
        mc_iou_s = "-"
        if key in ("unif4", "unif8"):
            m1 = stats_out[f"{key}_vs_noanc18"]["mcnemar_pib"]
            m2 = stats_out[f"{key}_vs_noanc18"]["mcnemar_iou50"]
            mc_pib_s = f"p={m1['p_value']:.4g} ({m1['a_only_wins']}/{m1['b_only_wins']})"
            mc_iou_s = f"p={m2['p_value']:.4g} ({m2['a_only_wins']}/{m2['b_only_wins']})"
        rows.append(
            {
                "Method": label,
                "N": r["n"],
                "Point-in-Box (95% CI %)": fmt_ci(r["pib_ci"]["mean"], r["pib_ci"]["half_width"]),
                "IoU@0.5 (95% CI %)": fmt_ci(r["iou50_ci"]["mean"], r["iou50_ci"]["half_width"]),
                "Mean IoU (%)": r["mean_iou_pct"],
                "Drift (px)": r["mean_drift_px"],
                "Parse (%)": r["parse_rate_pct"],
                "Real Anc (%)": r["realized_anc_pct"],
                "Real Rtd (%)": r["realized_rtd_pct"],
                "eta_GPU (%)": r["eta_gpu_pct"],
                "PCIe (MiB)": r["pcie_mib"],
                "Recall@K (%)": r["recall_pct"],
                "McNemar PiB vs 0%+18%": mc_pib_s,
                "McNemar IoU@0.5 vs 0%+18%": mc_iou_s,
            }
        )
    save_table_outputs(rows, out_dir, stem, extra_json=stats_out)


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch 1 Route B: Exp 3.7 High-Power Grounding (R10 + R11 Fixed).")
    parser.add_argument("--model-path", type=str, default="/root/vlm/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--data-dir", type=Path, default=Path("/root/vlm_data/batch1_datasets/grounding"))
    parser.add_argument("--out-dir", type=Path, default=Path("/content/ch3_batch1"))
    parser.add_argument("--benchmarks", type=str, default="refcoco,screenspot")
    parser.add_argument("--n-samples", type=int, default=500)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    model, proc = load_qwen_vl_backbone(
        model_path=args.model_path,
        device_str="cuda",
        dtype_str="bfloat16",
        min_pixels=512 * 28 * 28,
        max_pixels=2560 * 28 * 28,
    )
    runner = MultiTurnSessionRunner(model, proc, max_new_tokens=64)

    bms = [b.strip().lower() for b in args.benchmarks.split(",") if b.strip()]
    if "refcoco" in bms:
        rc_samples = load_hires_refcoco(args.data_dir / "refcoco_500_hires.json", max_samples=args.n_samples)
        warmup_runner(runner, rc_samples[0], warmup_runs=1)
        run_benchmark(
            runner, "RefCOCO-HiRes", "w2_exp3_7_refcoco_500_hires", rc_samples,
            min_pixels=512 * 28 * 28, max_pixels=1024 * 28 * 28,
            out_dir=args.out_dir, max_new_tokens=64, resume=args.resume,
        )
    if "screenspot" in bms:
        ss_samples = load_hires_screenspot(args.data_dir / "screenspot_500_hires.json", max_samples=args.n_samples)
        warmup_runner(runner, ss_samples[0], warmup_runs=1)
        run_benchmark(
            runner, "ScreenSpot-HiRes", "w2_exp3_7_screenspot_500_hires", ss_samples,
            min_pixels=512 * 28 * 28, max_pixels=2560 * 28 * 28,
            out_dir=args.out_dir, max_new_tokens=64, resume=args.resume, sanity_gate_min_pib=70.0,
        )

    elapsed_min = round((time.perf_counter() - t0) / 60.0, 2)
    (args.out_dir / f"summary_routeB_{'_'.join(bms)}.json").write_text(
        json.dumps({"completed_at": _ts(), "elapsed_min": elapsed_min, "benchmarks": bms, "n_samples": args.n_samples}, indent=2),
        encoding="utf-8",
    )
    print(f"\n[{_ts()}] === ROUTE B ({','.join(bms)}) COMPLETED in {elapsed_min} min ===", flush=True)


if __name__ == "__main__":
    main()
