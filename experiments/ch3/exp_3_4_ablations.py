#!/usr/bin/env python3
"""Experiment 3.4 & 3.5 (Table 3.4 Strict Single-Variable Iso-Budget Ablations + Fig 3.5 Heatmap).

Strictly obeys Experiment Manual Section 零.4 & 四.实验 3.4 & Proposal Section 4.3:
- Ablation A (Iso-18% Deep Active Budget Spatial Anchors):
    A1: 0% Anchor + 18% Dynamic Routing (same total deep active KV = 18%!)
    A2: 8% Random Anchors + 10% Routing
    A3: 8% 2D Uniform Anchors + 10% Routing (Ours)
- Ablation B (Paging Geometry & Page Capacity Sweep P in {4, 16, 64}, LOCKED scorer & 8% anchors):
    B1: 1D Sequential Paging (P=16)
    B2: Coarse Whole/Sub-Image Summary (Coarse Blocks)
    B3: 2D KD-Morton Zero-Pad (P=4, 2x2)
    B4: 2D KD-Morton Zero-Pad (P=16, 4x4, Ours)
    B5: 2D KD-Morton Zero-Pad (P=64, 8x8)
    B6: 2D 4x4 Ragged Grid (w/ valid_mask -> masked SDPA control)
    Reports both axes' centroid residual distributions (mean/p95/max) & tiny-image (<P) fraction!
- Ablation C (Strict Single-Factor Progressive Scorer Decomposition + Fixed Post-RoPE Oracle Recall@K):
    C1: 2D Post-RoPE [m, M] Hyperbox (zero heuristics)
    C2: Pure Pre-RoPE [m, M] Hyperbox (no rotation, zero heuristics)
    C3: Pre-RoPE [m, M] + Page-Centroid Inverse M-RoPE Hyperbox (CORE SINGLE-FACTOR PROOF)
    C4: Intra-Page Delta-Pos Exact [m_rel, M_rel] + Inv M-RoPE Hyperbox (zero-residual upper bound)
    C5: C3 + Ellipsoid & Sink Calibration (isolates calibration)
    C6: C5 + Salient Query Aggregation `max_plus_last` (isolates query agg)
    C7: C6 + Horizontal Neighbor Continuation `0.22` (Full Ours, isolates horiz continuation)
- Ablation D (GQA Page Aggregation & PCIe Transfer Efficiency):
    D1: Per-Query-Head Union (`query_head_union`)
    D2: Cross-KV-Head Shared Pages (`gqa_group_shared`)
    D3: Per-KV-Head Group Aligned (`gqa_per_kv_head`, Ours)
    Reports Cross-KV Unique Pages, Head Overlap (%), PCIe Transfers, Actual & Overfetch MiB, Bloat!
- Figure 3.5: Sensitivity Heatmap over rho_a in {0%, 5%, 8%, 12%} x rho_r in {5%, 10%, 15%, 25%}
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from experiments.ch3.common import (
    evaluate_policy_on_samples,
    load_qwen_vl_backbone,
    save_table_outputs,
    warmup_runner,
)
from vlm_shelf.baselines.spatial_shelf_policy import SpatialShelfCh3Policy
from vlm_shelf.config import SpatialShelfConfig
from vlm_shelf.datasets import load_mt_ocr_benchmark, load_multiturn_benchmark
from vlm_shelf.engine.session_runner import MultiTurnSessionRunner


def run_exp_3_4_and_3_5(
    runner: MultiTurnSessionRunner,
    out_dir: Path,
    data_dir: str | None = None,
    max_sessions: int = 2,
    max_new_tokens: int = 24,
    run_sensitivity_grid: bool = True,
) -> dict[str, Any]:
    vqa_samples = load_multiturn_benchmark("ConvBench", data_dir=data_dir, max_sessions=max_sessions)
    ocr_samples = load_mt_ocr_benchmark("MT-DocVQA", data_dir=data_dir, max_sessions=max_sessions, session_offset=10)
    eval_samples = vqa_samples[: max(1, max_sessions // 2)] + ocr_samples[: max(1, max_sessions)]

    ablation_specs: list[tuple[str, str, SpatialShelfConfig, bool, bool]] = [
        # (Group, Variant Name, Config, include_geometry_stats, include_pcie_detail)
        # --- Ablation A: Strict Iso-18% Deep Active Budget Spatial Anchors ---
        (
            "Ablation A (Iso-18% Anchors)",
            "A1: 0% Anchor + 18% Routed (Iso-Budget)",
            SpatialShelfConfig(
                rho_a=0.0,
                rho_r=0.18,
                anchor_mode="none",
                align_remainder=False,
                gqa_mode="gqa_per_kv_head",
                record_oracle_recall=True,
            ),
            True,
            False,
        ),
        (
            "Ablation A (Iso-18% Anchors)",
            "A2: 8% Random Anchors + 10% Routed",
            SpatialShelfConfig(
                rho_a=0.08,
                rho_r=0.10,
                anchor_mode="random",
                gqa_mode="gqa_per_kv_head",
                record_oracle_recall=True,
            ),
            True,
            False,
        ),
        (
            "Ablation A (Iso-18% Anchors)",
            "A3: 8% 2D Uniform Anchors + 10% Routed (Ours)",
            SpatialShelfConfig(
                rho_a=0.08,
                rho_r=0.10,
                anchor_mode="uniform_2d",
                gqa_mode="gqa_per_kv_head",
                record_oracle_recall=True,
            ),
            True,
            False,
        ),
        # --- Ablation B: Paging Geometry & Page Capacity P in {4, 16, 64} (LOCKED scorer & anchors!) ---
        (
            "Ablation B (Paging & P Sweep)",
            "B1: 1D Sequential Paging (P=16, Same Scorer)",
            SpatialShelfConfig(
                rho_a=0.08,
                rho_r=0.10,
                page_mode="raster_1d",
                page_h=4,
                page_w=4,
                align_remainder=True,
                horiz_continuation_weight=0.0,
                gqa_mode="gqa_per_kv_head",
                record_oracle_recall=True,
            ),
            True,
            False,
        ),
        (
            "Ablation B (Paging & P Sweep)",
            "B2: Coarse Image Summary (Sub-Image Blocks)",
            SpatialShelfConfig(
                rho_a=0.08,
                rho_r=0.10,
                page_mode="coarse_image",
                coarse_num_pages=10,
                align_remainder=False,
                horiz_continuation_weight=0.0,
                gqa_mode="gqa_per_kv_head",
                record_oracle_recall=True,
            ),
            True,
            False,
        ),
        (
            "Ablation B (Paging & P Sweep)",
            "B3: 2D KD-Morton Zero-Pad (P=4, 2x2)",
            SpatialShelfConfig(
                rho_a=0.08,
                rho_r=0.10,
                page_mode="morton_2d",
                page_h=2,
                page_w=2,
                align_remainder=True,
                horiz_continuation_weight=0.0,
                gqa_mode="gqa_per_kv_head",
                record_oracle_recall=True,
            ),
            True,
            False,
        ),
        (
            "Ablation B (Paging & P Sweep)",
            "B4: 2D KD-Morton Zero-Pad (P=16, 4x4, Ours)",
            SpatialShelfConfig(
                rho_a=0.08,
                rho_r=0.10,
                page_mode="morton_2d",
                page_h=4,
                page_w=4,
                align_remainder=True,
                horiz_continuation_weight=0.0,
                gqa_mode="gqa_per_kv_head",
                record_oracle_recall=True,
            ),
            True,
            False,
        ),
        (
            "Ablation B (Paging & P Sweep)",
            "B5: 2D KD-Morton Zero-Pad (P=64, 8x8)",
            SpatialShelfConfig(
                rho_a=0.08,
                rho_r=0.10,
                page_mode="morton_2d",
                page_h=8,
                page_w=8,
                align_remainder=True,
                horiz_continuation_weight=0.0,
                gqa_mode="gqa_per_kv_head",
                record_oracle_recall=True,
            ),
            True,
            False,
        ),
        (
            "Ablation B (Paging & P Sweep)",
            "B6: 2D 4x4 Ragged Grid (w/ valid_mask Control)",
            SpatialShelfConfig(
                rho_a=0.08,
                rho_r=0.10,
                page_mode="grid_2d",
                page_h=4,
                page_w=4,
                use_valid_mask=True,
                align_remainder=False,
                horiz_continuation_weight=0.0,
                gqa_mode="gqa_per_kv_head",
                record_oracle_recall=True,
            ),
            True,
            False,
        ),
        # --- Ablation C: Strict Single-Factor Progressive Scorer Decomposition ---
        (
            "Ablation C (Scorer Progression)",
            "C1: 2D Post-RoPE [m, M] Hyperbox (Base)",
            SpatialShelfConfig(
                rho_a=0.08,
                rho_r=0.10,
                scorer_mode="post_rope_bbox",
                bound_mode="hyperbox",
                use_sink_calibration=False,
                query_agg_mode="mean",
                horiz_continuation_weight=0.0,
                gqa_mode="gqa_per_kv_head",
                record_oracle_recall=True,
            ),
            False,
            False,
        ),
        (
            "Ablation C (Scorer Progression)",
            "C2: Pure Pre-RoPE [m, M] Hyperbox (No Pos Rot)",
            SpatialShelfConfig(
                rho_a=0.08,
                rho_r=0.10,
                scorer_mode="pre_rope_no_rot",
                bound_mode="hyperbox",
                use_sink_calibration=False,
                query_agg_mode="mean",
                horiz_continuation_weight=0.0,
                gqa_mode="gqa_per_kv_head",
                record_oracle_recall=True,
            ),
            False,
            False,
        ),
        (
            "Ablation C (Scorer Progression)",
            "C3: Pre-RoPE [m, M] + Centroid Inv M-RoPE Hyperbox",
            SpatialShelfConfig(
                rho_a=0.08,
                rho_r=0.10,
                scorer_mode="ours_inv_mrope",
                bound_mode="hyperbox",
                use_sink_calibration=False,
                query_agg_mode="mean",
                horiz_continuation_weight=0.0,
                gqa_mode="gqa_per_kv_head",
                record_oracle_recall=True,
            ),
            False,
            False,
        ),
        (
            "Ablation C (Scorer Progression)",
            "C4: Intra-Page Exact Delta-Pos [m_rel, M_rel] Hyperbox",
            SpatialShelfConfig(
                rho_a=0.08,
                rho_r=0.10,
                scorer_mode="rel_pos_exact_bounds",
                bound_mode="hyperbox",
                use_sink_calibration=False,
                query_agg_mode="mean",
                horiz_continuation_weight=0.0,
                gqa_mode="gqa_per_kv_head",
                record_oracle_recall=True,
            ),
            False,
            False,
        ),
        (
            "Ablation C (Scorer Progression)",
            "C5: C3 + Ellipsoid & Sink Calibration",
            SpatialShelfConfig(
                rho_a=0.08,
                rho_r=0.10,
                scorer_mode="ours_inv_mrope",
                bound_mode="ellipsoid",
                use_sink_calibration=True,
                query_agg_mode="mean",
                horiz_continuation_weight=0.0,
                gqa_mode="gqa_per_kv_head",
                record_oracle_recall=True,
            ),
            False,
            False,
        ),
        (
            "Ablation C (Scorer Progression)",
            "C6: C5 + Salient Query Agg (max_plus_last)",
            SpatialShelfConfig(
                rho_a=0.08,
                rho_r=0.10,
                scorer_mode="ours_inv_mrope",
                bound_mode="ellipsoid",
                use_sink_calibration=True,
                query_agg_mode="max_plus_last",
                horiz_continuation_weight=0.0,
                gqa_mode="gqa_per_kv_head",
                record_oracle_recall=True,
            ),
            False,
            False,
        ),
        (
            "Ablation C (Scorer Progression)",
            "C7: C6 + Horiz Neighbor Continuation (Full Ours)",
            SpatialShelfConfig(
                rho_a=0.08,
                rho_r=0.10,
                scorer_mode="ours_inv_mrope",
                bound_mode="ellipsoid",
                use_sink_calibration=True,
                query_agg_mode="max_plus_last",
                horiz_continuation_weight=0.22,
                gqa_mode="gqa_per_kv_head",
                record_oracle_recall=True,
            ),
            False,
            False,
        ),
        # --- Ablation D: GQA Aggregation & Actual Transfer Accounting ---
        (
            "Ablation D (GQA Transfer)",
            "D1: Per-Query-Head Union (Unaligned)",
            SpatialShelfConfig(
                rho_a=0.08,
                rho_r=0.10,
                gqa_mode="query_head_union",
                record_oracle_recall=True,
            ),
            False,
            True,
        ),
        (
            "Ablation D (GQA Transfer)",
            "D2: Cross-KV-Head Shared Pages",
            SpatialShelfConfig(
                rho_a=0.08,
                rho_r=0.10,
                gqa_mode="gqa_group_shared",
                record_oracle_recall=True,
            ),
            False,
            True,
        ),
        (
            "Ablation D (GQA Transfer)",
            "D3: Per-KV-Head Group Aligned (Ours)",
            SpatialShelfConfig(
                rho_a=0.08,
                rho_r=0.10,
                gqa_mode="gqa_per_kv_head",
                record_oracle_recall=True,
            ),
            False,
            True,
        ),
    ]

    rows_3_4: list[dict[str, Any]] = []
    details_3_4: dict[str, Any] = {}
    for group_label, variant_name, cfg, inc_geom, inc_pcie in ablation_specs:
        pol = SpatialShelfCh3Policy(config=cfg, name=variant_name)
        res = evaluate_policy_on_samples(
            runner,
            pol,
            eval_samples,
            max_new_tokens=max_new_tokens,
            include_geometry_stats=inc_geom,
            include_pcie_detail=inc_pcie,
        )
        rows_3_4.append({"Ablation Group": group_label, **res["summary"]})
        details_3_4[variant_name] = res.get("config_switches")

    save_table_outputs(rows_3_4, out_dir, "table_3_4_ablations", extra_json=details_3_4)

    # --- Figure 3.5: Sensitivity Heatmap (rho_a x rho_r) ---
    rows_3_5: list[dict[str, Any]] = []
    if run_sensitivity_grid:
        rho_a_grid = [0.00, 0.05, 0.08, 0.12]
        rho_r_grid = [0.05, 0.10, 0.15, 0.25]
        for ra in rho_a_grid:
            for rr in rho_r_grid:
                cfg = SpatialShelfConfig(
                    rho_a=ra,
                    rho_r=rr,
                    anchor_mode="none" if ra <= 0.0 else "uniform_2d",
                    align_remainder=(ra > 0.0),
                    gqa_mode="gqa_per_kv_head",
                    record_oracle_recall=True,
                )
                pol = SpatialShelfCh3Policy(config=cfg, name=f"ra={int(ra*100)}%_rr={int(rr*100)}%")
                res = evaluate_policy_on_samples(runner, pol, eval_samples, max_new_tokens=max_new_tokens)
                rows_3_5.append(
                    {
                        "rho_a (%)": int(round(ra * 100)),
                        "rho_r (%)": int(round(rr * 100)),
                        "Avg Acc (%)": res["summary"]["Avg Acc (%)"],
                        "eta_GPU (%)": res["summary"]["eta_GPU (%)"],
                        "Live Vis KV (MiB)": res["summary"]["Live Vis KV (MiB)"],
                        "Page Recall@K (%)": res["summary"].get("Page Recall@K (%)", 0.0),
                    }
                )
        save_table_outputs(rows_3_5, out_dir, "fig_3_5_sensitivity_grid")

    return {"table_3_4": rows_3_4, "fig_3_5": rows_3_5}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Chapter 3 Experiment 3.4 & 3.5 (Ablations + Heatmap).")
    parser.add_argument("--model-path", type=str, default="/model/ModelScope/Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/ch3_cpu_verify"))
    parser.add_argument("--max-sessions", type=int, default=2)
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--min-pixels", type=int, default=128 * 28 * 28)
    parser.add_argument("--max-pixels", type=int, default=1024 * 28 * 28)
    parser.add_argument("--skip-heatmap", action="store_true")
    parser.add_argument("--warmup", type=int, default=1)
    args = parser.parse_args()

    model, proc = load_qwen_vl_backbone(
        args.model_path,
        min_pixels=args.min_pixels,
        max_pixels=args.max_pixels,
    )
    runner = MultiTurnSessionRunner(model, proc, max_new_tokens=args.max_new_tokens)
    samples = load_mt_ocr_benchmark("MT-DocVQA", args.data_dir, max_sessions=1)
    warmup_runner(runner, samples[0], warmup_runs=args.warmup)
    run_exp_3_4_and_3_5(
        runner,
        out_dir=args.out_dir,
        data_dir=args.data_dir,
        max_sessions=args.max_sessions,
        max_new_tokens=args.max_new_tokens,
        run_sensitivity_grid=(not args.skip_heatmap),
    )


if __name__ == "__main__":
    main()
