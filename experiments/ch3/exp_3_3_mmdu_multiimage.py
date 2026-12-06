#!/usr/bin/env python3
"""Experiment 3.3 (Table 3.3): Multi-Image Dynamic Append Long Session Evaluation (MMDU).

Aligned with Experiment Manual Section 二.4 & 四.实验 3.3 & Proposal 3.2.1 / 6.3:
- Evaluates official MMDU (110 sessions) in original turn order AND separately reports the exact
  85/110 dynamic post-Turn-1 image-append subset (`Dynamic-85 Acc (%)`).
- Compares all 7 methods + causal archive visibility control:
  Full Cache, SnapKV, VL-Cache, SnapKV + MixKV, ReKV, ArkVale-Visual,
  Ours (`active_only`), Ours (`full_visible_recall` prior-image visibility control).
- Records runnable image count range (`Max Runnable Imgs`) and 24 GiB OOM boundary.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Literal

from experiments.ch3.common import (
    evaluate_policy_on_samples,
    load_qwen_vl_backbone,
    save_table_outputs,
    warmup_runner,
)
from vlm_shelf.baselines import build_ch3_policy
from vlm_shelf.datasets import load_mmdu_benchmark
from vlm_shelf.engine.session_runner import MultiTurnSessionRunner


TABLE_3_3_METHODS = [
    "full_cache",
    "snapkv",
    "vl_cache",
    "snapkv_mixkv",
    "rekv",
    "arkvale_visual",
    "ours",
    "ours_full_archive_vis",
]


def run_exp_3_3(
    runner: MultiTurnSessionRunner,
    out_dir: Path,
    data_dir: str | None = None,
    tier: str = "standard",
    max_sessions: int = 110,
    max_new_tokens: int = 64,
    model_label: str | None = None,
    placement_mode: Literal["original_order", "all_turn1"] = "original_order",
    methods: list[str] | None = None,
    save_outputs: bool = True,
) -> list[dict[str, Any]]:
    samples = load_mmdu_benchmark(
        data_dir=data_dir,
        max_sessions=max_sessions,
        allow_synthetic_fallback=True,
        placement_mode=placement_mode,
    )
    num_layers = runner.adapter.meta.num_layers
    is_qwen3 = runner.adapter.meta.is_qwen3_vl
    m_tag = model_label or ("Qwen3-VL-8B" if is_qwen3 else "Qwen2.5-VL-7B")

    dyn_indices = [
        i for i, s in enumerate(samples) if bool(s.metadata.get("has_dynamic_append", False))
    ]
    method_keys = methods or TABLE_3_3_METHODS

    rows: list[dict[str, Any]] = []
    details: dict[str, Any] = {
        "total_sessions": len(samples),
        "dynamic_append_sessions": len(dyn_indices),
        "placement_mode": placement_mode,
    }
    for key in method_keys:
        pol = build_ch3_policy(
            key,
            num_layers=num_layers,
            tier=tier,
            is_qwen3_vl=is_qwen3,
            record_oracle_recall=False,
        )
        res = evaluate_policy_on_samples(
            runner, pol, samples, max_new_tokens=max_new_tokens, report_oom=True
        )
        # Compute Dynamic-85 subset accuracy from the exact same pass (zero extra GPU cost!)
        dyn_flat = [
            sc for idx in dyn_indices for sc in res["session_turn_accs"][idx]
        ]
        dyn_acc = round(100.0 * sum(dyn_flat) / max(1, len(dyn_flat)), 2) if dyn_flat else 0.0

        # Compute max runnable images without OOM
        runnable_img_counts = [
            int(samples[i].metadata.get("num_images", 1))
            for i, is_oom in enumerate(res["oom_flags"])
            if not is_oom
        ]
        if runnable_img_counts:
            img_range_str = f"{min(runnable_img_counts)}-{max(runnable_img_counts)}"
        else:
            img_range_str = "0 (All OOM)"

        s_row = dict(res["summary"])
        turn_cols = [c for c in list(s_row.keys()) if c.startswith("Turn ") and c.endswith("(%)")]
        if len(turn_cols) > 6:
            early = [s_row.pop(c) for c in turn_cols[:3]]
            mid = [s_row.pop(c) for c in turn_cols[3:8]]
            late = [s_row.pop(c) for c in turn_cols[8:]]
            compact_row = {
                "Model": m_tag,
                "Protocol": placement_mode,
                "Method": s_row.pop("Method"),
                "Attn Backend": s_row.pop("Attn Backend"),
                "Turns 1-3 (%)": round(sum(early) / max(1, len(early)), 2),
                "Turns 4-8 (%)": round(sum(mid) / max(1, len(mid)), 2),
                "Turns 9+ (%)": round(sum(late) / max(1, len(late)), 2),
                f"Dynamic-{len(dyn_indices)} (%)": dyn_acc,
                "Runnable Imgs": img_range_str,
                **s_row,
            }
        else:
            compact_row = {
                "Model": m_tag,
                "Protocol": placement_mode,
                "Method": s_row.pop("Method"),
                "Attn Backend": s_row.pop("Attn Backend"),
                f"Dynamic-{len(dyn_indices)} (%)": dyn_acc,
                "Runnable Imgs": img_range_str,
                **s_row,
            }
        rows.append(compact_row)
        details[f"{m_tag}_{key}"] = {
            "config_switches": res.get("config_switches"),
            "sessions": res["raw_outputs"],
        }

    if save_outputs:
        stem = (
            "table_3_3_mmdu_multiimage"
            if placement_mode == "original_order"
            else f"table_3_3_mmdu_{placement_mode}"
        )
        save_table_outputs(rows, out_dir, stem, extra_json=details)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Chapter 3 Experiment 3.3 (Table 3.3 MMDU).")
    parser.add_argument("--model-path", type=str, default="/model/ModelScope/Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/ch3_cpu_verify"))
    parser.add_argument("--tier", choices=["tight", "standard", "generous"], default="standard")
    parser.add_argument("--max-sessions", type=int, default=110)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--min-pixels", type=int, default=128 * 28 * 28)
    parser.add_argument("--max-pixels", type=int, default=512 * 28 * 28)
    parser.add_argument("--placement-mode", choices=["original_order", "all_turn1"], default="original_order")
    parser.add_argument("--warmup", type=int, default=1)
    args = parser.parse_args()

    model, proc = load_qwen_vl_backbone(
        args.model_path,
        min_pixels=args.min_pixels,
        max_pixels=args.max_pixels,
    )
    runner = MultiTurnSessionRunner(model, proc, max_new_tokens=args.max_new_tokens)
    samples = load_mmdu_benchmark(args.data_dir, max_sessions=1, placement_mode=args.placement_mode)
    warmup_runner(runner, samples[0], warmup_runs=args.warmup)
    run_exp_3_3(
        runner,
        out_dir=args.out_dir,
        data_dir=args.data_dir,
        tier=args.tier,
        max_sessions=args.max_sessions,
        max_new_tokens=args.max_new_tokens,
        placement_mode=args.placement_mode,
    )


if __name__ == "__main__":
    main()
