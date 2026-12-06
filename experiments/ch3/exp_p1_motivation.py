#!/usr/bin/env python3
"""Motivation Experiment 1 (Figure P1):
Part A: Forward visual token pruning (FastV / PyramidDrop / ET-Prune) multi-turn OCR accuracy cliff vs Ours.
Part B: Strict Iso-16% Budget M-RoPE 2D grounding drift probe:
        Full Cache (100%) vs Pure FG (16%) vs FG (8%) + Random Anchors (8%) vs FG (8%) + 2D Uniform Anchors (8%).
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
from vlm_shelf.baselines import (
    MRoPEDriftControlPolicy,
    build_ch3_policy,
)
from vlm_shelf.datasets import (
    build_mrope_spatial_drift_samples,
    load_mt_ocr_benchmark,
)
from vlm_shelf.engine.session_runner import MultiTurnSessionRunner


def run_exp_p1(
    runner: MultiTurnSessionRunner,
    out_dir: Path,
    data_dir: str | None = None,
    max_sessions: int = 3,
    tier: str = "standard",
    max_new_tokens: int = 24,
) -> dict[str, Any]:
    num_layers = runner.adapter.meta.num_layers
    is_qwen3 = runner.adapter.meta.is_qwen3_vl

    # Part A: Multi-turn cross-quadrant accuracy cliff (offset=10 skips dev-probe slice)
    ocr_samples = load_mt_ocr_benchmark(
        benchmark="MT-DocVQA",
        data_dir=data_dir,
        max_sessions=max_sessions,
        allow_synthetic_fallback=True,
        session_offset=10,
    )
    part_a_keys = ["full_cache", "fastv_static", "pdrop_static", "et_prune", "ours"]
    rows_a = []
    details_a = {}
    for key in part_a_keys:
        pol = build_ch3_policy(
            key,
            num_layers=num_layers,
            tier=tier,
            is_qwen3_vl=is_qwen3,
            record_oracle_recall=False,
        )
        res = evaluate_policy_on_samples(runner, pol, ocr_samples, max_new_tokens=max_new_tokens)
        rows_a.append(res["summary"])
        details_a[key] = res["raw_outputs"]
    save_table_outputs(rows_a, out_dir, "fig_p1_part_a_multiturn_cliff", extra_json=details_a)

    # Part B: Strict Iso-16% Budget M-RoPE 2D UI Grounding Drift Control (Manual Sec 零.4 & 一 图P1(b))
    drift_samples = build_mrope_spatial_drift_samples(image_size=560, num_variants=4)
    drift_policies = [
        build_ch3_policy("full_cache", num_layers=num_layers, tier=tier, is_qwen3_vl=is_qwen3),
        MRoPEDriftControlPolicy(
            anchor_mode="none", total_keep_ratio=0.16, anchor_ratio=0.0, prune_layer=2
        ),
        MRoPEDriftControlPolicy(
            anchor_mode="random", total_keep_ratio=0.16, anchor_ratio=0.08, prune_layer=2
        ),
        MRoPEDriftControlPolicy(
            anchor_mode="uniform_2d", total_keep_ratio=0.16, anchor_ratio=0.08, prune_layer=2
        ),
    ]
    rows_b = []
    details_b = {}
    for pol in drift_policies:
        res = evaluate_policy_on_samples(runner, pol, drift_samples, max_new_tokens=36)
        rows_b.append(res["summary"])
        details_b[pol.name] = res["raw_outputs"]
    save_table_outputs(rows_b, out_dir, "fig_p1_part_b_mrope_drift", extra_json=details_b)

    return {"part_a": rows_a, "part_b": rows_b}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Chapter 3 Motivation Experiment 1 (Fig P1).")
    parser.add_argument("--model-path", type=str, default="/model/ModelScope/Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/ch3_cpu_verify"))
    parser.add_argument("--max-sessions", type=int, default=3)
    parser.add_argument("--tier", choices=["tight", "standard", "generous"], default="standard")
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--min-pixels", type=int, default=128 * 28 * 28)
    parser.add_argument("--max-pixels", type=int, default=768 * 28 * 28)
    parser.add_argument("--warmup", type=int, default=1)
    args = parser.parse_args()

    model, proc = load_qwen_vl_backbone(
        args.model_path,
        min_pixels=args.min_pixels,
        max_pixels=args.max_pixels,
    )
    runner = MultiTurnSessionRunner(model, proc, max_new_tokens=args.max_new_tokens)
    warmup_runner(runner, build_mrope_spatial_drift_samples()[0], warmup_runs=args.warmup)
    run_exp_p1(
        runner,
        out_dir=args.out_dir,
        data_dir=args.data_dir,
        max_sessions=args.max_sessions,
        tier=args.tier,
        max_new_tokens=args.max_new_tokens,
    )


if __name__ == "__main__":
    main()
