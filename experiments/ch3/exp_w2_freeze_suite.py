#!/usr/bin/env python3
"""Batch 1 Route A: W2 Core Freeze Suite on Strictly Image-ID-Isolated Dev (N=200).

Implements all W2 decision experiments from `实验执行手册_第3-4章_修订版.md`:
  - Sub-part `p4_iso` (R7): Iso-Budget P=4 vs P=16 + INT8 Directory Compression on
      isolated MT-DocVQA Dev (N=200) & MT-VQA-v2 Dev (N=200).
  - Sub-part `c_ablation` (Exp 3.5 / R1-R2): Full C1..C6 + C5a/C5b decoupling + LSE keep/drop
      + gamma sweep {0.4, 0.6, 0.8, 1.0} on isolated MT-DocVQA Dev (N=200), reporting
      95% bootstrap CIs and paired bootstrap p-values on BOTH Acc and Page Recall@K.
  - Sub-part `inv_mrope_3_9` (Exp 3.9 / R3): {Pre-RoPE No-Rot, Post-RoPE Dir, Centroid Inv-MRoPE,
      Exact Delta-Pos} x P in {16, 64} on isolated MT-DocVQA Dev (N=200) + 4-image Multi-Image (N=50).
  - Sub-part `exact_t1_3_8` (Exp 3.8): Exact Prefill-Turn Routing vs Directory Turn-1 at P=16 & P=4
      (plus Full Cache & SnapKV Turn-1 references) on isolated MT-DocVQA Dev (N=200).
  - Sub-part `eta_audit_3_0d` (Exp 3.0-D): Byte-level per-component GPU visual KV breakdown.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import torch

from experiments.ch3.common import (
    evaluate_policy_on_samples,
    load_qwen_vl_backbone,
    save_table_outputs,
    warmup_runner,
)
from vlm_shelf.baselines.kv_compression_baselines import SnapKVPolicy
from vlm_shelf.baselines.pruning_baselines import FullCachePolicy
from vlm_shelf.baselines.spatial_shelf_policy import SpatialShelfCh3Policy
from vlm_shelf.config import SpatialShelfConfig
from vlm_shelf.datasets.mt_vqa_gqa_convbench import MultiTurnSessionSample
from vlm_shelf.datasets.splits import load_isolated_multiturn_split
from vlm_shelf.engine.session_runner import MultiTurnSessionRunner, TurnInput
from vlm_shelf.metrics.stats import bootstrap_ci_95, fmt_ci, paired_bootstrap_test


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


def _per_session_acc_pct(session_turn_accs: list[list[float]]) -> list[float]:
    return [100.0 * (sum(t) / max(1, len(t))) for t in session_turn_accs]


def _per_session_t1_pct(session_turn_accs: list[list[float]]) -> list[float]:
    return [100.0 * (t[0] if t else 0.0) for t in session_turn_accs]


def _eval_and_cache(
    runner: MultiTurnSessionRunner,
    policy: Any,
    samples: list[MultiTurnSessionSample],
    cache_path: Path,
    max_new_tokens: int = 32,
    include_geometry_stats: bool = False,
    resume: bool = True,
) -> dict[str, Any]:
    """Run policy on samples or load exact per-session cached vectors for paired bootstrap."""
    if resume and cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    res = evaluate_policy_on_samples(
        runner,
        policy,
        samples,
        max_new_tokens=max_new_tokens,
        include_geometry_stats=include_geometry_stats,
    )
    elapsed = round(time.perf_counter() - t0, 1)
    sess_acc = _per_session_acc_pct(res["session_turn_accs"])
    sess_t1 = _per_session_t1_pct(res["session_turn_accs"])
    sess_rec = [100.0 * float(r) for r in res.get("per_session_recalls", [])]

    acc_ci = bootstrap_ci_95(sess_acc)
    t1_ci = bootstrap_ci_95(sess_t1)
    rec_ci = bootstrap_ci_95(sess_rec) if sess_rec else {"mean": float("nan"), "half_width": float("nan")}

    # Extract 3.0-D component breakdown averages from raw_outputs if present
    mem_keys = [
        "shallow_vis_mb", "anchor_vis_mb", "active_routed_vis_mb",
        "gpu_directory_mb", "tiny_img_anchor_mb", "actual_anchor_pct",
        "actual_routed_pct", "eta_delta_pp",
    ]
    mem_avgs: dict[str, float] = {}
    for mk in mem_keys:
        vals = [
            float(ro["extra"]["memory_stats"][mk])
            for ro in res["raw_outputs"]
            if isinstance(ro.get("extra", {}).get("memory_stats"), dict) and mk in ro["extra"]["memory_stats"]
        ]
        if vals:
            mem_avgs[mk] = round(sum(vals) / len(vals), 3)

    payload = {
        "summary": res["summary"],
        "elapsed_s": elapsed,
        "sess_acc": [round(x, 4) for x in sess_acc],
        "sess_t1": [round(x, 4) for x in sess_t1],
        "sess_rec": [round(x, 4) for x in sess_rec],
        "acc_ci": acc_ci,
        "t1_ci": t1_ci,
        "rec_ci": rec_ci,
        "mem_breakdown": mem_avgs,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def _build_4img_concat_samples(doc_samples: list[MultiTurnSessionSample], max_groups: int = 50) -> list[MultiTurnSessionSample]:
    """Construct 4-image sequential multi-image sessions from isolated Dev DocVQA pages (huge M-RoPE span!)."""
    out: list[MultiTurnSessionSample] = []
    n_groups = min(max_groups, len(doc_samples) // 4)
    for g in range(n_groups):
        grp = doc_samples[g * 4 : (g + 1) * 4]
        turns: list[TurnInput] = []
        # Turn 1..4: ingest Image k on Turn k and ask a question targeting Image 1 (or Image k) to force cross-image M-RoPE recall!
        for k in range(4):
            img_k = grp[k].turns[0].new_images[0]
            # On Turn 1..3 ask about Image k; on Turn 4 also ask a follow-up about Image 1 (max temporal+spatial gap!)
            if k < 3:
                q_src = grp[k].turns[0]
                turns.append(TurnInput(question=q_src.question, new_images=[img_k], ground_truth=q_src.ground_truth))
            else:
                q_src = grp[0].turns[1]  # Recall Image 1 after 4 images have been appended!
                turns.append(TurnInput(question=q_src.question, new_images=[img_k], ground_truth=q_src.ground_truth))
        # Extra Turn 5 targeting Image 2 (another deep cross-image recall turn)
        q5 = grp[1].turns[1]
        turns.append(TurnInput(question=q5.question, new_images=[], ground_truth=q5.ground_truth))
        out.append(
            MultiTurnSessionSample(
                session_id=f"docvqa_4img_{g:03d}",
                benchmark="MT-DocVQA-4Img",
                task_type="ocr",
                turns=turns,
                metadata={"split": "dev"},
            )
        )
    return out


def run_p4_iso(
    runner: MultiTurnSessionRunner,
    data_dir: Path,
    out_dir: Path,
    n_dev: int = 200,
    resume: bool = True,
) -> None:
    """R7: Strict Iso-Budget P=4 vs P=16 + INT8 Directory Compression on isolated Dev (N=200)."""
    cache_dir = out_dir / "cache_p4_iso"
    for bm_name, fname, task_type, stem in [
        ("MT-DocVQA Dev", "mt-docvqa-full.json", "ocr", "w2_r7_p4_iso_mt_docvqa_dev"),
        ("MT-VQA-v2 Dev", "mt-vqa-v2-full.json", "vqa", "w2_r7_p4_iso_mt_vqav2_dev"),
    ]:
        print(f"\n[{_ts()}] === [W2 R7 Iso-Budget P=4] {bm_name} (N={n_dev}) ===", flush=True)
        set_processor_pixels(runner.processor, 256 * 28 * 28, 1024 * 28 * 28)
        samples, split_meta = load_isolated_multiturn_split(
            data_dir / fname, bm_name, task_type=task_type, split="dev", dev_size=n_dev, max_sessions=n_dev
        )
        print(f"  [Split Audit] {split_meta}", flush=True)

        specs: list[tuple[str, str, Any]] = [
            ("full", "Full Cache (100%)", FullCachePolicy()),
            (
                "p16_std",
                "P=16 Standard (A=8%, R=10%, bf16 dir)",
                SpatialShelfCh3Policy(
                    SpatialShelfConfig(
                        rho_a=0.08, rho_r=0.10, page_h=4, page_w=4, ellipsoid_beta=0.6,
                        horiz_continuation_weight=0.0, gqa_mode="gqa_per_kv_head",
                        record_oracle_recall=True,
                    ),
                    name="P=16 Standard (A=8%, R=10%)",
                ),
            ),
            (
                "p4_unmatched",
                "P=4 Unmatched (A=8%, R=10%, bf16 dir)",
                SpatialShelfCh3Policy(
                    SpatialShelfConfig(
                        rho_a=0.08, rho_r=0.10, page_h=2, page_w=2, ellipsoid_beta=0.6,
                        horiz_continuation_weight=0.0, gqa_mode="gqa_per_kv_head",
                        record_oracle_recall=True,
                    ),
                    name="P=4 Unmatched (A=8%, R=10%)",
                ),
            ),
            (
                "p4_iso_bf16",
                "P=4 Iso-Budget (A=8%, R=6.7%, bf16 dir)",
                SpatialShelfCh3Policy(
                    SpatialShelfConfig(
                        rho_a=0.08, rho_r=0.067, page_h=2, page_w=2, ellipsoid_beta=0.6,
                        horiz_continuation_weight=0.0, gqa_mode="gqa_per_kv_head",
                        record_oracle_recall=True,
                    ),
                    name="P=4 Iso-Budget (A=8%, R=6.7%, bf16 dir)",
                ),
            ),
            (
                "p4_iso_int8",
                "P=4 Iso-Budget + INT8 Dir (A=8%, R=8.3%)",
                SpatialShelfCh3Policy(
                    SpatialShelfConfig(
                        rho_a=0.08, rho_r=0.083, page_h=2, page_w=2, ellipsoid_beta=0.6,
                        directory_int8=True, horiz_continuation_weight=0.0, gqa_mode="gqa_per_kv_head",
                        record_oracle_recall=True,
                    ),
                    name="P=4 Iso-Budget + INT8 Dir (A=8%, R=8.3%)",
                ),
            ),
            (
                "p4_unmatched_int8",
                "P=4 + INT8 Dir (A=8%, R=10%)",
                SpatialShelfCh3Policy(
                    SpatialShelfConfig(
                        rho_a=0.08, rho_r=0.10, page_h=2, page_w=2, ellipsoid_beta=0.6,
                        directory_int8=True, horiz_continuation_weight=0.0, gqa_mode="gqa_per_kv_head",
                        record_oracle_recall=True,
                    ),
                    name="P=4 + INT8 Dir (A=8%, R=10%)",
                ),
            ),
        ]

        res_map: dict[str, dict[str, Any]] = {}
        for key, label, pol in specs:
            r = _eval_and_cache(
                runner, pol, samples, cache_dir / f"{stem}_{key}.json",
                max_new_tokens=32, include_geometry_stats=True, resume=resume,
            )
            res_map[key] = r
            print(
                f"  [{bm_name}] {label}: Acc={fmt_ci(r['acc_ci']['mean'], r['acc_ci']['half_width'])}% | "
                f"eta={r['summary'].get('eta_GPU (%)')}% | Dir={r['mem_breakdown'].get('gpu_directory_mb', 0):.2f} MiB | "
                f"Recall={fmt_ci(r['rec_ci']['mean'], r['rec_ci']['half_width'])}% | {r['elapsed_s']}s",
                flush=True,
            )

        base_p16 = res_map["p16_std"]
        rows: list[dict[str, Any]] = []
        stats_out: dict[str, Any] = {"split_meta": split_meta}
        for key, label, _ in specs:
            r = res_map[key]
            s = dict(r["summary"])
            p_acc_str = "-"
            p_rec_str = "-"
            if key not in ("full", "p16_std"):
                pa = paired_bootstrap_test(r["sess_acc"], base_p16["sess_acc"])
                pr = paired_bootstrap_test(r["sess_rec"], base_p16["sess_rec"])
                p_acc_str = f"{pa['diff']:+.2f} (p={pa['p_value']:.4f})"
                p_rec_str = f"{pr['diff']:+.2f} (p={pr['p_value']:.4f})"
                stats_out[f"{key}_vs_p16"] = {"acc": pa, "recall": pr}
            row = {
                "Variant": label,
                "N": len(samples),
                "Avg Acc (95% CI %)": fmt_ci(r["acc_ci"]["mean"], r["acc_ci"]["half_width"]),
                "Turn 1 (%)": s.get("Turn 1 (%)"),
                "Turn 4 (%)": s.get("Turn 4 (%)"),
                "Recall@K (95% CI %)": fmt_ci(r["rec_ci"]["mean"], r["rec_ci"]["half_width"]),
                "eta_GPU (%)": s.get("eta_GPU (%)"),
                "Dir (MiB)": r["mem_breakdown"].get("gpu_directory_mb", 0.0),
                "PCIe (MiB)": s.get("PCIe (MiB)"),
                "Delta Acc vs P=16": p_acc_str,
                "Delta Rec vs P=16": p_rec_str,
                "Time (s)": r["elapsed_s"],
            }
            rows.append(row)
        save_table_outputs(rows, out_dir, stem, extra_json=stats_out)


def run_c_ablation(
    runner: MultiTurnSessionRunner,
    data_dir: Path,
    out_dir: Path,
    n_dev: int = 200,
    resume: bool = True,
) -> None:
    """Exp 3.5 C-group + LSE keep/drop + gamma sweep on strictly isolated MT-DocVQA Dev (N=200)."""
    print(f"\n[{_ts()}] === [W2 Exp 3.5 C-Group + LSE + Gamma Sweep] MT-DocVQA Dev (N={n_dev}) ===", flush=True)
    set_processor_pixels(runner.processor, 256 * 28 * 28, 1024 * 28 * 28)
    samples, split_meta = load_isolated_multiturn_split(
        data_dir / "mt-docvqa-full.json", "MT-DocVQA Dev", task_type="ocr", split="dev", dev_size=n_dev, max_sessions=n_dev
    )
    print(f"  [Split Audit] {split_meta}", flush=True)
    cache_dir = out_dir / "cache_c_ablation"

    def _pol(name: str, **kw: Any) -> SpatialShelfCh3Policy:
        base = dict(
            rho_a=0.08, rho_r=0.10, page_h=4, page_w=4,
            horiz_continuation_weight=0.0, gqa_mode="gqa_per_kv_head",
            record_oracle_recall=True,
        )
        base.update(kw)
        return SpatialShelfCh3Policy(SpatialShelfConfig(**base), name=name)

    specs: list[tuple[str, str, str, Any]] = [
        ("c1", "C-Group", "C1: Post-RoPE Hyperbox", _pol("C1", scorer_mode="post_rope_bbox", bound_mode="hyperbox", use_query_softmax=False, use_sink_calibration=False, query_agg_mode="mean")),
        ("c2", "C-Group", "C2: Pre-RoPE No-Rot Hyperbox", _pol("C2", scorer_mode="pre_rope_no_rot", bound_mode="hyperbox", use_query_softmax=False, use_sink_calibration=False, query_agg_mode="mean")),
        ("c3", "C-Group", "C3: C2 + Centroid Inv-MRoPE Hyperbox", _pol("C3", scorer_mode="ours_inv_mrope", bound_mode="hyperbox", use_query_softmax=False, use_sink_calibration=False, query_agg_mode="mean")),
        ("c5b", "Decouple C5", "C5b: C3 + Hyperbox + Softmax + LSE", _pol("C5b", scorer_mode="ours_inv_mrope", bound_mode="hyperbox", use_query_softmax=True, use_sink_calibration=True, query_agg_mode="mean")),
        ("c5a_raw", "Decouple C5", "C5a-Raw: C3 + Ellipsoid(g=1.0) Raw", _pol("C5a-Raw", scorer_mode="ours_inv_mrope", bound_mode="ellipsoid", ellipsoid_beta=1.0, use_query_softmax=False, use_sink_calibration=False, query_agg_mode="mean")),
        ("c5a", "Decouple C5", "C5a: C3 + Ellipsoid(g=1.0) + Softmax (No LSE)", _pol("C5a", scorer_mode="ours_inv_mrope", bound_mode="ellipsoid", ellipsoid_beta=1.0, use_query_softmax=True, use_sink_calibration=False, query_agg_mode="mean")),
        ("c5", "Decouple C5", "C5: C3 + Ellipsoid(g=1.0) + Softmax + LSE", _pol("C5", scorer_mode="ours_inv_mrope", bound_mode="ellipsoid", ellipsoid_beta=1.0, use_query_softmax=True, use_sink_calibration=True, query_agg_mode="mean")),
        ("c6_g10_nolse", "LSE & Gamma", "C6(g=1.0, No LSE) + max_plus_last", _pol("C6_g10_noLSE", scorer_mode="ours_inv_mrope", bound_mode="ellipsoid", ellipsoid_beta=1.0, use_query_softmax=True, use_sink_calibration=False, query_agg_mode="max_plus_last")),
        ("c6_g10", "LSE & Gamma", "C6(g=1.0, +LSE) + max_plus_last", _pol("C6_g10", scorer_mode="ours_inv_mrope", bound_mode="ellipsoid", ellipsoid_beta=1.0, use_query_softmax=True, use_sink_calibration=True, query_agg_mode="max_plus_last")),
        ("c6_g08", "LSE & Gamma", "C6(g=0.8, +LSE) + max_plus_last", _pol("C6_g08", scorer_mode="ours_inv_mrope", bound_mode="ellipsoid", ellipsoid_beta=0.8, use_query_softmax=True, use_sink_calibration=True, query_agg_mode="max_plus_last")),
        ("c6_g06", "LSE & Gamma", "C6(g=0.6, +LSE) + max_plus_last", _pol("C6_g06", scorer_mode="ours_inv_mrope", bound_mode="ellipsoid", ellipsoid_beta=0.6, use_query_softmax=True, use_sink_calibration=True, query_agg_mode="max_plus_last")),
        ("c6_g06_nolse", "LSE & Gamma", "C6(g=0.6, No LSE) + max_plus_last", _pol("C6_g06_noLSE", scorer_mode="ours_inv_mrope", bound_mode="ellipsoid", ellipsoid_beta=0.6, use_query_softmax=True, use_sink_calibration=False, query_agg_mode="max_plus_last")),
        ("c6_g04", "LSE & Gamma", "C6(g=0.4, +LSE) + max_plus_last", _pol("C6_g04", scorer_mode="ours_inv_mrope", bound_mode="ellipsoid", ellipsoid_beta=0.4, use_query_softmax=True, use_sink_calibration=True, query_agg_mode="max_plus_last")),
    ]

    res_map: dict[str, dict[str, Any]] = {}
    for key, grp, label, pol in specs:
        r = _eval_and_cache(
            runner, pol, samples, cache_dir / f"c_{key}.json",
            max_new_tokens=32, include_geometry_stats=False, resume=resume,
        )
        res_map[key] = r
        print(
            f"  [Exp 3.5 C] {label}: Acc={fmt_ci(r['acc_ci']['mean'], r['acc_ci']['half_width'])}% | "
            f"Recall={fmt_ci(r['rec_ci']['mean'], r['rec_ci']['half_width'])}% | {r['elapsed_s']}s",
            flush=True,
        )

    # Paired significance tests for key scientific decisions (R1 LSE, R2 gamma)
    key_pairs = [
        ("c5a_vs_c3", "c5a", "c3"),
        ("c5_vs_c5a_LSE_at_mean_g10", "c5", "c5a"),
        ("c6_g10_vs_nolse_LSE_at_g10", "c6_g10", "c6_g10_nolse"),
        ("c6_g06_vs_nolse_LSE_at_g06", "c6_g06", "c6_g06_nolse"),
        ("c6_g06_vs_g10", "c6_g06", "c6_g10"),
        ("c6_g08_vs_g10", "c6_g08", "c6_g10"),
        ("c6_g04_vs_g06", "c6_g04", "c6_g06"),
    ]
    pair_stats: dict[str, Any] = {"split_meta": split_meta}
    for pname, ka, kb in key_pairs:
        pa = paired_bootstrap_test(res_map[ka]["sess_acc"], res_map[kb]["sess_acc"])
        pr = paired_bootstrap_test(res_map[ka]["sess_rec"], res_map[kb]["sess_rec"])
        pair_stats[pname] = {"acc": pa, "recall": pr}
        print(
            f"  [Paired Bootstrap {pname}] Acc diff={pa['diff']:+.2f} (p={pa['p_value']:.4f}) | "
            f"Recall diff={pr['diff']:+.2f} (p={pr['p_value']:.4f})",
            flush=True,
        )

    rows = []
    for key, grp, label, _ in specs:
        r = res_map[key]
        s = r["summary"]
        rows.append(
            {
                "Group": grp,
                "Variant": label,
                "N": len(samples),
                "Avg Acc (95% CI %)": fmt_ci(r["acc_ci"]["mean"], r["acc_ci"]["half_width"]),
                "Turn 1 (%)": s.get("Turn 1 (%)"),
                "Turn 4 (%)": s.get("Turn 4 (%)"),
                "Recall@K (95% CI %)": fmt_ci(r["rec_ci"]["mean"], r["rec_ci"]["half_width"]),
                "eta_GPU (%)": s.get("eta_GPU (%)"),
                "Time (s)": r["elapsed_s"],
            }
        )
    save_table_outputs(rows, out_dir, "w2_exp3_5_c_ablation_docvqa_dev200", extra_json=pair_stats)


def run_inv_mrope_3_9(
    runner: MultiTurnSessionRunner,
    data_dir: Path,
    out_dir: Path,
    n_dev: int = 200,
    resume: bool = True,
) -> None:
    """Exp 3.9 (R3): Inv-MRoPE vs Post-RoPE Directory across P in {16, 64} + 4-Image Multi-Image."""
    print(f"\n[{_ts()}] === [W2 Exp 3.9 Inv-MRoPE vs Post-RoPE] P in {{16, 64}} + 4-Img ===", flush=True)
    set_processor_pixels(runner.processor, 256 * 28 * 28, 1024 * 28 * 28)
    doc_dev, split_meta = load_isolated_multiturn_split(
        data_dir / "mt-docvqa-full.json", "MT-DocVQA Dev", task_type="ocr", split="dev", dev_size=n_dev, max_sessions=n_dev
    )
    multi_img_samples = _build_4img_concat_samples(doc_dev, max_groups=50)
    cache_dir = out_dir / "cache_exp3_9"

    rows: list[dict[str, Any]] = []
    pair_stats: dict[str, Any] = {"split_meta": split_meta}

    regimes = [
        ("DocVQA Dev P=16", doc_dev, 4, 4),
        ("DocVQA Dev P=64", doc_dev, 8, 8),
        ("4-Img DocVQA P=16", multi_img_samples, 4, 4),
        ("4-Img DocVQA P=64", multi_img_samples, 8, 8),
    ]
    modes = [
        ("pre_norot", "Pre-RoPE No-Rot", "pre_rope_no_rot"),
        ("post_rope", "Post-RoPE Directory", "post_rope_bbox"),
        ("inv_mrope", "Centroid Inv-MRoPE (Ours)", "ours_inv_mrope"),
        ("exact_rel", "Exact Delta-Pos (Upper)", "rel_pos_exact_bounds"),
    ]

    for reg_name, samps, ph, pw in regimes:
        reg_key = reg_name.lower().replace(" ", "_").replace("=", "").replace("-", "")
        reg_res: dict[str, dict[str, Any]] = {}
        for mkey, mlabel, smode in modes:
            pol = SpatialShelfCh3Policy(
                SpatialShelfConfig(
                    rho_a=0.08, rho_r=0.10, page_h=ph, page_w=pw,
                    scorer_mode=smode, bound_mode="ellipsoid", ellipsoid_beta=0.6,
                    use_query_softmax=True, use_sink_calibration=True, query_agg_mode="max_plus_last",
                    horiz_continuation_weight=0.0, gqa_mode="gqa_per_kv_head",
                    record_oracle_recall=True,
                ),
                name=f"{reg_name} | {mlabel}",
            )
            r = _eval_and_cache(
                runner, pol, samps, cache_dir / f"e39_{reg_key}_{mkey}.json",
                max_new_tokens=32, include_geometry_stats=True, resume=resume,
            )
            reg_res[mkey] = r
            print(
                f"  [Exp 3.9 {reg_name}] {mlabel}: Acc={fmt_ci(r['acc_ci']['mean'], r['acc_ci']['half_width'])}% | "
                f"Recall={fmt_ci(r['rec_ci']['mean'], r['rec_ci']['half_width'])}% | eta={r['summary'].get('eta_GPU (%)')}%",
                flush=True,
            )
        p_vs_post_acc = paired_bootstrap_test(reg_res["inv_mrope"]["sess_acc"], reg_res["post_rope"]["sess_acc"])
        p_vs_post_rec = paired_bootstrap_test(reg_res["inv_mrope"]["sess_rec"], reg_res["post_rope"]["sess_rec"])
        p_vs_norot_rec = paired_bootstrap_test(reg_res["inv_mrope"]["sess_rec"], reg_res["pre_norot"]["sess_rec"])
        pair_stats[f"{reg_key}_inv_vs_post"] = {"acc": p_vs_post_acc, "recall": p_vs_post_rec}
        pair_stats[f"{reg_key}_inv_vs_norot_rec"] = p_vs_norot_rec
        print(
            f"  [Exp 3.9 Test {reg_name}] Inv vs Post: Acc={p_vs_post_acc['diff']:+.2f} (p={p_vs_post_acc['p_value']:.4f}), "
            f"Rec={p_vs_post_rec['diff']:+.2f} (p={p_vs_post_rec['p_value']:.4f}) | Inv vs NoRot Rec={p_vs_norot_rec['diff']:+.2f} (p={p_vs_norot_rec['p_value']:.4f})",
            flush=True,
        )
        for mkey, mlabel, _ in modes:
            r = reg_res[mkey]
            s = r["summary"]
            delta_post = (
                f"Acc {p_vs_post_acc['diff']:+.2f}(p={p_vs_post_acc['p_value']:.3f}) / "
                f"Rec {p_vs_post_rec['diff']:+.2f}(p={p_vs_post_rec['p_value']:.3f})"
                if mkey == "inv_mrope" else "-"
            )
            rows.append(
                {
                    "Regime": reg_name,
                    "Scorer": mlabel,
                    "N": len(samps),
                    "Avg Acc (95% CI %)": fmt_ci(r["acc_ci"]["mean"], r["acc_ci"]["half_width"]),
                    "Recall@K (95% CI %)": fmt_ci(r["rec_ci"]["mean"], r["rec_ci"]["half_width"]),
                    "eta_GPU (%)": s.get("eta_GPU (%)"),
                    "dH/dW mean": f"{s.get('dH mean/p95/max', '-')}/{s.get('dW mean/p95/max', '-')}",
                    "Inv vs Post Paired": delta_post,
                }
            )
    save_table_outputs(rows, out_dir, "w2_exp3_9_inv_mrope_vs_post_rope", extra_json=pair_stats)


def run_exact_t1_3_8(
    runner: MultiTurnSessionRunner,
    data_dir: Path,
    out_dir: Path,
    n_dev: int = 200,
    resume: bool = True,
) -> None:
    """Exp 3.8: Exact Prefill-Turn Routing vs Standard Directory Turn-1 on MT-DocVQA Dev (N=200)."""
    print(f"\n[{_ts()}] === [W2 Exp 3.8 Exact Prefill-Turn Routing] MT-DocVQA Dev (N={n_dev}) ===", flush=True)
    set_processor_pixels(runner.processor, 256 * 28 * 28, 1024 * 28 * 28)
    samples, split_meta = load_isolated_multiturn_split(
        data_dir / "mt-docvqa-full.json", "MT-DocVQA Dev", task_type="ocr", split="dev", dev_size=n_dev, max_sessions=n_dev
    )
    cache_dir = out_dir / "cache_exp3_8"

    specs: list[tuple[str, str, Any]] = [
        ("full", "Full Cache (100%)", FullCachePolicy()),
        ("snapkv", "SnapKV (Standard eta=25.5% ref)", SnapKVPolicy(target_eta_gpu=0.2546, name="SnapKV (Std)")),
        (
            "p16_dir",
            "Ours P=16 (Directory on T1)",
            SpatialShelfCh3Policy(
                SpatialShelfConfig(
                    rho_a=0.08, rho_r=0.10, page_h=4, page_w=4, ellipsoid_beta=0.6,
                    horiz_continuation_weight=0.0, exact_prefill_turn_routing=False,
                    record_oracle_recall=True,
                ),
                name="Ours P=16 (Dir T1)",
            ),
        ),
        (
            "p16_exact_t1",
            "Ours P=16 + Exact Prefill-Turn Routing",
            SpatialShelfCh3Policy(
                SpatialShelfConfig(
                    rho_a=0.08, rho_r=0.10, page_h=4, page_w=4, ellipsoid_beta=0.6,
                    horiz_continuation_weight=0.0, exact_prefill_turn_routing=True,
                    record_oracle_recall=True,
                ),
                name="Ours P=16 + Exact T1",
            ),
        ),
        (
            "p4_dir",
            "Ours P=4 Iso + INT8 Dir (Directory on T1)",
            SpatialShelfCh3Policy(
                SpatialShelfConfig(
                    rho_a=0.08, rho_r=0.083, page_h=2, page_w=2, ellipsoid_beta=0.6,
                    directory_int8=True, horiz_continuation_weight=0.0, exact_prefill_turn_routing=False,
                    record_oracle_recall=True,
                ),
                name="Ours P=4 Iso (Dir T1)",
            ),
        ),
        (
            "p4_exact_t1",
            "Ours P=4 Iso + INT8 Dir + Exact Prefill-Turn Routing",
            SpatialShelfCh3Policy(
                SpatialShelfConfig(
                    rho_a=0.08, rho_r=0.083, page_h=2, page_w=2, ellipsoid_beta=0.6,
                    directory_int8=True, horiz_continuation_weight=0.0, exact_prefill_turn_routing=True,
                    record_oracle_recall=True,
                ),
                name="Ours P=4 Iso + Exact T1",
            ),
        ),
    ]

    res_map: dict[str, dict[str, Any]] = {}
    for key, label, pol in specs:
        r = _eval_and_cache(
            runner, pol, samples, cache_dir / f"e38_{key}.json",
            max_new_tokens=32, include_geometry_stats=False, resume=resume,
        )
        res_map[key] = r
        print(
            f"  [Exp 3.8] {label}: Turn1={fmt_ci(r['t1_ci']['mean'], r['t1_ci']['half_width'])}% | "
            f"Avg={fmt_ci(r['acc_ci']['mean'], r['acc_ci']['half_width'])}% | TPOT={r['summary'].get('TPOT (ms)')} ms",
            flush=True,
        )

    p16_t1_test = paired_bootstrap_test(res_map["p16_exact_t1"]["sess_t1"], res_map["p16_dir"]["sess_t1"])
    p16_avg_test = paired_bootstrap_test(res_map["p16_exact_t1"]["sess_acc"], res_map["p16_dir"]["sess_acc"])
    p4_t1_test = paired_bootstrap_test(res_map["p4_exact_t1"]["sess_t1"], res_map["p4_dir"]["sess_t1"])
    p4_avg_test = paired_bootstrap_test(res_map["p4_exact_t1"]["sess_acc"], res_map["p4_dir"]["sess_acc"])
    stats_out = {
        "split_meta": split_meta,
        "p16_exact_vs_dir": {"t1": p16_t1_test, "avg": p16_avg_test},
        "p4_exact_vs_dir": {"t1": p4_t1_test, "avg": p4_avg_test},
    }
    print(
        f"  [Exp 3.8 Paired] P=16 T1={p16_t1_test['diff']:+.2f}(p={p16_t1_test['p_value']:.4f}), Avg={p16_avg_test['diff']:+.2f}(p={p16_avg_test['p_value']:.4f}) | "
        f"P=4 T1={p4_t1_test['diff']:+.2f}(p={p4_t1_test['p_value']:.4f}), Avg={p4_avg_test['diff']:+.2f}(p={p4_avg_test['p_value']:.4f})",
        flush=True,
    )

    rows = []
    for key, label, _ in specs:
        r = res_map[key]
        s = r["summary"]
        rows.append(
            {
                "Variant": label,
                "N": len(samples),
                "Turn 1 (95% CI %)": fmt_ci(r["t1_ci"]["mean"], r["t1_ci"]["half_width"]),
                "Turn 2 (%)": s.get("Turn 2 (%)"),
                "Turn 3 (%)": s.get("Turn 3 (%)"),
                "Turn 4 (%)": s.get("Turn 4 (%)"),
                "Avg Acc (95% CI %)": fmt_ci(r["acc_ci"]["mean"], r["acc_ci"]["half_width"]),
                "Recall@K (%)": round(r["rec_ci"]["mean"], 2) if not math.isnan(r["rec_ci"]["mean"]) else float("nan"),
                "eta_GPU (%)": s.get("eta_GPU (%)"),
                "TPOT (ms)": s.get("TPOT (ms)"),
            }
        )
    save_table_outputs(rows, out_dir, "w2_exp3_8_exact_prefill_turn_routing", extra_json=stats_out)


def run_eta_audit_3_0d(runner: MultiTurnSessionRunner, data_dir: Path, out_dir: Path) -> None:
    """Exp 3.0-D: Detailed component-wise GPU visual KV MiB & eta discrepancy audit."""
    print(f"\n[{_ts()}] === [W1 Exp 3.0-D] Byte-Level eta_GPU Component Breakdown ===", flush=True)
    set_processor_pixels(runner.processor, 256 * 28 * 28, 1024 * 28 * 28)
    samples, _ = load_isolated_multiturn_split(
        data_dir / "mt-docvqa-full.json", "MT-DocVQA Dev", task_type="ocr", split="dev", dev_size=200, max_sessions=20
    )
    configs = [
        ("Qwen2.5-VL P=16 Std (8%+10%, bf16 dir)", SpatialShelfConfig(rho_a=0.08, rho_r=0.10, page_h=4, page_w=4, horiz_continuation_weight=0.0)),
        ("Qwen2.5-VL P=16 Tight (5%+5%, bf16 dir)", SpatialShelfConfig(rho_a=0.05, rho_r=0.05, page_h=4, page_w=4, horiz_continuation_weight=0.0)),
        ("Qwen2.5-VL P=4 Unmatched (8%+10%, bf16 dir)", SpatialShelfConfig(rho_a=0.08, rho_r=0.10, page_h=2, page_w=2, horiz_continuation_weight=0.0)),
        ("Qwen2.5-VL P=4 Iso (8%+6.7%, bf16 dir)", SpatialShelfConfig(rho_a=0.08, rho_r=0.067, page_h=2, page_w=2, horiz_continuation_weight=0.0)),
        ("Qwen2.5-VL P=4 Iso + INT8 Dir (8%+8.3%)", SpatialShelfConfig(rho_a=0.08, rho_r=0.083, page_h=2, page_w=2, directory_int8=True, horiz_continuation_weight=0.0)),
        ("Qwen3-VL-8B-like (L0=4, P=16, 8%+10%)", SpatialShelfConfig(shallow_layers=4, rho_a=0.08, rho_r=0.10, page_h=4, page_w=4, horiz_continuation_weight=0.0)),
    ]
    rows = []
    for label, cfg in configs:
        pol = SpatialShelfCh3Policy(cfg, name=label)
        res = evaluate_policy_on_samples(runner, pol, samples, max_new_tokens=8, include_geometry_stats=True)
        mstats = [
            ro["extra"]["memory_stats"]
            for ro in res["raw_outputs"]
            if isinstance(ro.get("extra", {}).get("memory_stats"), dict)
        ]
        def _avg(k: str) -> float:
            return round(sum(float(m.get(k, 0.0)) for m in mstats) / max(1, len(mstats)), 3)
        rows.append(
            {
                "Config": label,
                "Full Vis (MiB)": _avg("full_visual_kv_mb"),
                "Shallow (MiB)": _avg("shallow_vis_mb"),
                "Anchors (MiB)": _avg("anchor_vis_mb"),
                "Routed (MiB)": _avg("active_routed_vis_mb"),
                "Directory (MiB)": _avg("gpu_directory_mb"),
                "TinyImg (MiB)": _avg("tiny_img_anchor_mb"),
                "Realized Anc (%)": _avg("actual_anchor_pct"),
                "Realized Rtd (%)": _avg("actual_routed_pct"),
                "eta_Theory (%)": round(100.0 * _avg("eta_gpu_theoretical"), 2),
                "eta_Measured (%)": round(100.0 * _avg("eta_gpu_measured"), 2),
                "Delta (pp)": round(_avg("eta_delta_pp"), 2),
            }
        )
    save_table_outputs(rows, out_dir, "w1_exp3_0d_eta_component_audit")


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch 1 Route A: W2 Freeze Suite on Isolated Dev (N=200).")
    parser.add_argument("--model-path", type=str, default="/root/vlm/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--data-dir", type=Path, default=Path("/root/vlm_data/batch1_datasets"))
    parser.add_argument("--out-dir", type=Path, default=Path("/content/ch3_batch1"))
    parser.add_argument("--subparts", type=str, default="p4_iso,c_ablation,inv_mrope_3_9,exact_t1_3_8,eta_audit_3_0d")
    parser.add_argument("--dev-sessions", type=int, default=200)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    model, proc = load_qwen_vl_backbone(
        model_path=args.model_path,
        device_str="cuda",
        dtype_str="bfloat16",
        min_pixels=256 * 28 * 28,
        max_pixels=1024 * 28 * 28,
    )
    runner = MultiTurnSessionRunner(model, proc, max_new_tokens=32)
    doc_warm, _ = load_isolated_multiturn_split(
        args.data_dir / "mt-docvqa-full.json", "MT-DocVQA Dev", task_type="ocr", split="dev", dev_size=args.dev_sessions, max_sessions=2
    )
    warmup_runner(runner, doc_warm[0], warmup_runs=2)

    parts = [p.strip() for p in args.subparts.split(",") if p.strip()]
    if "eta_audit_3_0d" in parts:
        run_eta_audit_3_0d(runner, args.data_dir, args.out_dir)
    if "p4_iso" in parts:
        run_p4_iso(runner, args.data_dir, args.out_dir, n_dev=args.dev_sessions, resume=args.resume)
    if "c_ablation" in parts:
        run_c_ablation(runner, args.data_dir, args.out_dir, n_dev=args.dev_sessions, resume=args.resume)
    if "inv_mrope_3_9" in parts:
        run_inv_mrope_3_9(runner, args.data_dir, args.out_dir, n_dev=args.dev_sessions, resume=args.resume)
    if "exact_t1_3_8" in parts:
        run_exact_t1_3_8(runner, args.data_dir, args.out_dir, n_dev=args.dev_sessions, resume=args.resume)

    elapsed_min = round((time.perf_counter() - t0) / 60.0, 2)
    summary = {"completed_at": _ts(), "elapsed_min": elapsed_min, "subparts": parts, "dev_sessions": args.dev_sessions}
    tag = "_".join(parts)
    (args.out_dir / f"summary_routeA_{tag}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[{_ts()}] === ROUTE A ({tag}) COMPLETED in {elapsed_min} min ===", flush=True)


if __name__ == "__main__":
    main()
