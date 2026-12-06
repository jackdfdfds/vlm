#!/usr/bin/env python3
"""Master Chapter 3 runner: loads frozen Qwen-VL backbone ONCE and runs P1, 3.1, 3.2, 3.3, 3.4, 3.5.

Designed to stay strictly within 15 GiB RAM on CPU-only (无卡模式) instances while also scaling
directly to full 24GB/48GB GPU runs via CLI flags.
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import torch

from experiments.ch3.common import load_qwen_vl_backbone, warmup_runner
from experiments.ch3.exp_3_1_multiturn_vqa import run_exp_3_1
from experiments.ch3.exp_3_2_ocr_diagnostics import run_exp_3_2
from experiments.ch3.exp_3_3_mmdu_multiimage import run_exp_3_3
from experiments.ch3.exp_3_4_ablations import run_exp_3_4_and_3_5
from experiments.ch3.exp_p1_motivation import run_exp_p1
from experiments.ch3.plot_ch3_figures import plot_all_ch3_figures
from vlm_shelf.datasets import build_mrope_spatial_drift_samples
from vlm_shelf.engine.session_runner import MultiTurnSessionRunner
from vlm_shelf.profiling import get_host_rss_gb


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full Chapter 3 experiment & verification suite.")
    parser.add_argument(
        "--model-path",
        type=str,
        default="/model/ModelScope/Qwen/Qwen2.5-VL-3B-Instruct",
    )
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/ch3_cpu_verify"))
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--dtype", type=str, default="bfloat16")
    parser.add_argument("--min-pixels", type=int, default=128 * 28 * 28)
    parser.add_argument("--max-pixels", type=int, default=256 * 28 * 28)
    parser.add_argument("--max-sessions", type=int, default=2)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--tiers", nargs="+", default=["standard"])
    parser.add_argument("--oracle-sessions", type=int, default=1)
    parser.add_argument("--max-oracle-groups", type=int, default=6)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--fast-rauc-proxy", action="store_true")
    parser.add_argument("--skip-heatmap", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    model, proc = load_qwen_vl_backbone(
        model_path=args.model_path,
        device_str=args.device,
        dtype_str=args.dtype,
        min_pixels=args.min_pixels,
        max_pixels=args.max_pixels,
    )
    runner = MultiTurnSessionRunner(model, proc, max_new_tokens=args.max_new_tokens)

    print(f"[Memory] Loaded model RSS = {get_host_rss_gb():.2f} GiB")
    warmup_runner(runner, build_mrope_spatial_drift_samples()[0], warmup_runs=args.warmup)

    print("\n================ [1/5] Figure P1: Motivation Experiment 1 ================")
    res_p1 = run_exp_p1(
        runner,
        out_dir=args.out_dir,
        data_dir=args.data_dir,
        max_sessions=args.max_sessions,
        tier=args.tiers[0],
        max_new_tokens=args.max_new_tokens,
    )
    gc.collect()

    print("\n================ [2/5] Table 3.1: Standard Multi-Turn VQA ================")
    res_3_1 = run_exp_3_1(
        runner,
        out_dir=args.out_dir,
        benchmark="ConvBench",
        data_dir=args.data_dir,
        tiers=args.tiers,
        max_sessions=args.max_sessions,
        max_new_tokens=args.max_new_tokens,
    )
    gc.collect()

    print("\n================ [3/5] Table 3.2: Multi-Turn Fine-Grained OCR & Diagnostics ================")
    res_3_2 = run_exp_3_2(
        runner,
        out_dir=args.out_dir,
        benchmark="MT-DocVQA",
        data_dir=args.data_dir,
        tier=args.tiers[0],
        max_sessions=args.max_sessions,
        oracle_sessions=args.oracle_sessions,
        max_oracle_groups=args.max_oracle_groups,
        max_new_tokens=args.max_new_tokens,
        fast_rauc_proxy=args.fast_rauc_proxy,
    )
    gc.collect()

    print("\n================ [4/5] Table 3.3: MMDU Multi-Image Dynamic Append ================")
    res_3_3 = run_exp_3_3(
        runner,
        out_dir=args.out_dir,
        data_dir=args.data_dir,
        tier=args.tiers[0],
        max_sessions=min(args.max_sessions, 2),
        max_new_tokens=args.max_new_tokens,
    )
    gc.collect()

    print("\n================ [5/5] Table 3.4 & Figure 3.5: Four-in-One Ablations & Sensitivity ================")
    res_3_4 = run_exp_3_4_and_3_5(
        runner,
        out_dir=args.out_dir,
        data_dir=args.data_dir,
        max_sessions=args.max_sessions,
        max_new_tokens=args.max_new_tokens,
        run_sensitivity_grid=(not args.skip_heatmap),
    )
    gc.collect()

    plot_all_ch3_figures(args.out_dir)

    meta = {
        "model_path": args.model_path,
        "device": runner.adapter.device.type,
        "num_layers": runner.adapter.meta.num_layers,
        "num_q_heads": runner.adapter.meta.num_q_heads,
        "num_kv_heads": runner.adapter.meta.num_kv_heads,
        "peak_host_rss_gb": round(get_host_rss_gb(), 2),
        "cuda_available": torch.cuda.is_available(),
        "tables_generated": [
            "fig_p1_part_a_multiturn_cliff",
            "fig_p1_part_b_mrope_drift",
            "table_3_1_convbench",
            "table_3_2_mt-docvqa_diagnostics",
            "table_3_3_mmdu_multiimage",
            "table_3_4_ablations",
            "fig_3_5_sensitivity_grid",
        ],
    }
    with open(args.out_dir / "run_summary.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"\n[Done] All Chapter 3 experiments completed cleanly! Peak Host RSS = {meta['peak_host_rss_gb']} GiB")


if __name__ == "__main__":
    main()
