#!/usr/bin/env python3
"""Experiment 3.1 (Table 3.1): Standard Multi-Turn VQA Main Comparison across 8 KV-track methods & 2 tiers.

Aligned with Experiment Manual Section 四.实验 3.1:
- Focuses strictly on discriminating `tight` (17.68%) and `standard` (25.46%) GPU visual budgets.
- Compares ONLY published top-venue KV Cache compression / paging / offload track methods (8 rows):
  Full Cache, SnapKV, VL-Cache, SnapKV + MixKV, Quest-Visual, ArkVale-Visual, ReKV, Ours.
- Runs with `record_oracle_recall=False` for 100% pure uncontaminated timing!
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
from vlm_shelf.baselines import build_ch3_policy
from vlm_shelf.datasets import load_multiturn_benchmark
from vlm_shelf.engine.session_runner import MultiTurnSessionRunner


TABLE_3_1_METHODS = [
    "full_cache",
    "snapkv",
    "vl_cache",
    "snapkv_mixkv",
    "quest_visual",
    "arkvale_visual",
    "rekv",
    "ours",
]


def run_exp_3_1(
    runner: MultiTurnSessionRunner,
    out_dir: Path,
    benchmark: str = "ConvBench",
    data_dir: str | None = None,
    tiers: list[str] | None = None,
    methods: list[str] | None = None,
    max_sessions: int = 3,
    max_new_tokens: int = 24,
) -> list[dict[str, Any]]:
    tiers = tiers or ["tight", "standard"]
    methods = methods or TABLE_3_1_METHODS
    samples = load_multiturn_benchmark(
        benchmark=benchmark,
        data_dir=data_dir,
        max_sessions=max_sessions,
        allow_synthetic_fallback=True,
        session_offset=10 if benchmark.lower() == "mt-gqa" else 0,
    )
    num_layers = runner.adapter.meta.num_layers
    is_qwen3 = runner.adapter.meta.is_qwen3_vl
    n_eval = len(samples)

    all_rows: list[dict[str, Any]] = []
    details: dict[str, Any] = {"evaluated_sessions": n_eval, "benchmark": benchmark}
    cached_full_row: dict[str, Any] | None = None
    full_avg_acc: float | None = None

    for tier in tiers:
        for m_key in methods:
            if m_key == "full_cache" and cached_full_row is not None:
                row = dict(cached_full_row)
                row["Budget Tier"] = tier
                all_rows.append(row)
                continue
            pol = build_ch3_policy(
                m_key,
                num_layers=num_layers,
                tier=tier,
                is_qwen3_vl=is_qwen3,
                record_oracle_recall=False,
            )
            res = evaluate_policy_on_samples(runner, pol, samples, max_new_tokens=max_new_tokens)
            avg_cur = float(res["summary"]["Avg Acc (%)"])
            if m_key == "full_cache":
                full_avg_acc = avg_cur
            rel_ret = (
                round(100.0 * avg_cur / full_avg_acc, 2)
                if (full_avg_acc is not None and full_avg_acc > 1e-6)
                else 100.0
            )
            row = {
                "Budget Tier": tier,
                "Benchmark": f"{benchmark} (N={n_eval})",
                **res["summary"],
                "Retention (%)": rel_ret,
            }
            if m_key == "full_cache":
                cached_full_row = dict(row)
            all_rows.append(row)
            details[f"{tier}_{m_key}"] = {
                "config_switches": res.get("config_switches"),
                "sessions": res["raw_outputs"],
            }

    save_table_outputs(all_rows, out_dir, f"table_3_1_{benchmark.lower()}", extra_json=details)
    return all_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Chapter 3 Experiment 3.1 (Table 3.1).")
    parser.add_argument("--model-path", type=str, default="/model/ModelScope/Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--benchmark", type=str, default="ConvBench")
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/ch3_cpu_verify"))
    parser.add_argument("--tiers", nargs="+", default=["tight", "standard"])
    parser.add_argument("--max-sessions", type=int, default=3)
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
    samples = load_multiturn_benchmark(args.benchmark, args.data_dir, max_sessions=1)
    warmup_runner(runner, samples[0], warmup_runs=args.warmup)
    run_exp_3_1(
        runner,
        out_dir=args.out_dir,
        benchmark=args.benchmark,
        data_dir=args.data_dir,
        tiers=args.tiers,
        max_sessions=args.max_sessions,
        max_new_tokens=args.max_new_tokens,
    )


if __name__ == "__main__":
    main()
