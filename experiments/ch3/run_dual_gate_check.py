#!/usr/bin/env python3
"""Dual-Gate Verification Runner for Chapter 3 (Hard Gate 1 + Fast Gate 2).

Hard Gate 1 (Engineering Correctness):
  - Verifies `SpatialShelf-100%` (rho_a=0, rho_r=1.0, align_remainder=False, with pre-allocated
    contiguous `LayerDecodeWorkspace`) produces 100% exact token-ID & string greedy match against
    `Full Cache` on 10 real multi-turn sessions (5 Dev-200 + 5 MT-DocVQA[0:5], non-divisible
    resolutions) in bfloat16 under BOTH `gqa_per_kv_head` and `gqa_group_shared`.
  - Verifies recursive 2D KD-P zero-pad paging across P in {4, 16, 64} produces 0 padded slots
    and records both axes' centroid residual distributions (mean / p95 / max).
  - Aborts immediately with RuntimeError if ANY single turn fails exact match.

Hard Gate 2 (Fast Empirical Gate — runs ONLY after Gate 1 passes):
  - Fig P1 Part A: 80 MT-DocVQA sessions (session_offset=10, zero dev leakage)
  - Fig P1 Part B: Strict Iso-16% M-RoPE localization drift probes (Full vs Pure FG vs Random vs Uniform 2D)
  - Dev-200: 200 disjoint 3-turn VQA sessions across all 8 Table 3.1 published KV-track baselines + Ours
    (pure uncontaminated timing with `record_oracle_recall=False`; untimed `Page Recall@K` recorded on `Ours`)
  - Renders `fig_p1_motivation.{png,pdf}` and STOPS (does NOT launch Table 3.1-3.4).
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import torch

from experiments.ch3.common import (
    evaluate_policy_on_samples,
    load_qwen_vl_backbone,
    save_table_outputs,
    warmup_runner,
)
from experiments.ch3.exp_3_1_multiturn_vqa import TABLE_3_1_METHODS
from experiments.ch3.exp_p1_motivation import run_exp_p1
from experiments.ch3.plot_ch3_figures import plot_fig_p1
from experiments.ch3.run_ch3_gpu_suite import set_processor_pixels
from vlm_shelf.baselines import build_ch3_policy
from vlm_shelf.baselines.pruning_baselines import FullCachePolicy
from vlm_shelf.baselines.spatial_shelf_policy import SpatialShelfCh3Policy
from vlm_shelf.config import SpatialShelfConfig
from vlm_shelf.datasets import (
    build_mrope_spatial_drift_samples,
    load_mt_ocr_benchmark,
    load_multiturn_benchmark,
)
from vlm_shelf.engine.session_runner import MultiTurnSessionRunner
from vlm_shelf.spatial_paging import build_spatial_page_layout


def _ts() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def run_hard_gate_1(
    runner: MultiTurnSessionRunner,
    data_dir: str,
    out_dir: Path,
    num_vqa: int = 5,
    num_doc: int = 5,
    max_new_tokens: int = 24,
) -> dict[str, Any]:
    """Gate 1: Strict 100% greedy token-for-token equivalence + KD-P geometry audit."""
    print(f"\n[{_ts()}] === HARD GATE 1: SpatialShelf-100% == Full Cache Equivalence ===", flush=True)
    set_processor_pixels(runner.processor, 256 * 28 * 28, 1024 * 28 * 28)

    dev_samples = load_multiturn_benchmark(
        "Dev-200", data_dir=data_dir, max_sessions=num_vqa, allow_synthetic_fallback=False
    )
    doc_samples = load_mt_ocr_benchmark(
        "MT-DocVQA", data_dir=data_dir, max_sessions=num_doc, allow_synthetic_fallback=False, session_offset=0
    )
    probe_samples = dev_samples + doc_samples

    is_q3 = runner.adapter.meta.is_qwen3_vl
    pol_full = FullCachePolicy()
    cfg_per_kv = SpatialShelfConfig(
        shallow_layers=4 if is_q3 else 2,
        num_layer_groups=4,
        rho_a=0.0,
        rho_r=1.0,
        anchor_mode="none",
        align_remainder=False,
        gqa_mode="gqa_per_kv_head",
    )
    cfg_shared = SpatialShelfConfig(
        shallow_layers=4 if is_q3 else 2,
        num_layer_groups=4,
        rho_a=0.0,
        rho_r=1.0,
        anchor_mode="none",
        align_remainder=False,
        gqa_mode="gqa_group_shared",
    )
    pol_100_per_kv = SpatialShelfCh3Policy(cfg_per_kv, name="SpatialShelf-100%-PerKV")
    pol_100_shared = SpatialShelfCh3Policy(cfg_shared, name="SpatialShelf-100%-Shared")

    checks: list[dict[str, Any]] = []
    kd_geom_checks: list[dict[str, Any]] = []
    all_matched = True

    for sample in probe_samples:
        turns_eval = sample.turns[:2]
        out_f = runner.run_session(pol_full, turns_eval, session_id=f"g1_f_{sample.session_id}", max_new_tokens=max_new_tokens)
        out_pk = runner.run_session(pol_100_per_kv, turns_eval, session_id=f"g1_pk_{sample.session_id}", max_new_tokens=max_new_tokens)
        out_sh = runner.run_session(pol_100_shared, turns_eval, session_id=f"g1_sh_{sample.session_id}", max_new_tokens=max_new_tokens)

        ids_f = [t.generated_token_ids for t in out_f.turns]
        ids_pk = [t.generated_token_ids for t in out_pk.turns]
        ids_sh = [t.generated_token_ids for t in out_sh.turns]
        preds_f = [t.prediction for t in out_f.turns]
        preds_pk = [t.prediction for t in out_pk.turns]
        preds_sh = [t.prediction for t in out_sh.turns]

        ok_pk = (ids_f == ids_pk) and (preds_f == preds_pk)
        ok_sh = (ids_f == ids_sh) and (preds_f == preds_sh)
        if not (ok_pk and ok_sh):
            all_matched = False

        rec = {
            "session_id": sample.session_id,
            "benchmark": sample.benchmark,
            "preds_full": preds_f,
            "preds_100_per_kv": preds_pk,
            "preds_100_shared": preds_sh,
            "exact_match_per_kv": ok_pk,
            "exact_match_shared": ok_sh,
        }
        checks.append(rec)
        print(f"  [Gate1] {sample.session_id}: per_kv={ok_pk}, shared={ok_sh}, preds={preds_f}", flush=True)

        if sample.turns[0].new_images:
            img = sample.turns[0].new_images[0]
            proc_out = runner.processor(
                text=["<|vision_start|><|image_pad|><|vision_end|>"],
                images=[img],
                return_tensors="pt",
            )
            thw = proc_out["image_grid_thw"][0].tolist()
            gh, gw = int(thw[1]) // 2, int(thw[2]) // 2
            nv = gh * gw
            pos_h = (torch.arange(nv) // gw).float()
            pos_w = (torch.arange(nv) % gw).float()
            pos_3d = torch.stack([torch.zeros((nv,)), pos_h, pos_w], dim=0)
            p_stats: dict[str, Any] = {}
            for side in (2, 4, 8):
                lay = build_spatial_page_layout(
                    gh, gw, pos_3d, rho_a=0.08, anchor_mode="uniform_2d",
                    page_mode="morton_2d", page_h=side, page_w=side, align_remainder=True,
                )
                p_stats[f"P={side*side}"] = {
                    "num_pages": lay.num_pages,
                    "padded_slots": lay.num_padded_slots,
                    "dh_mean": round(lay.dh_mean, 2),
                    "dh_p95": round(lay.dh_p95, 2),
                    "dh_max": round(lay.dh_max, 2),
                    "dw_mean": round(lay.dw_mean, 2),
                    "dw_p95": round(lay.dw_p95, 2),
                    "dw_max": round(lay.dw_max, 2),
                }
            kd_geom_checks.append(
                {
                    "session_id": sample.session_id,
                    "grid": f"{gh}x{gw}",
                    "padded_slots": p_stats["P=16"]["padded_slots"],
                    "max_dh": p_stats["P=16"]["dh_max"],
                    "max_dw": p_stats["P=16"]["dw_max"],
                    "by_page_size": p_stats,
                }
            )

    pol_full.reset(runner.adapter, batch_size=1)
    pol_100_per_kv.reset(runner.adapter, batch_size=1)
    pol_100_shared.reset(runner.adapter, batch_size=1)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    total_pad = sum(g["padded_slots"] for g in kd_geom_checks)
    report = {
        "gate1_passed": bool(all_matched and total_pad == 0),
        "all_exact_match_100pct": all_matched,
        "total_kd16_padded_slots": total_pad,
        "equivalence_checks": checks,
        "kd_geometry_checks": kd_geom_checks,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "gate1_equivalence_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"[{_ts()}] Gate 1 Result: passed={report['gate1_passed']} "
        f"(exact_match={all_matched}, kd16_pad={total_pad})",
        flush=True,
    )
    if not report["gate1_passed"]:
        raise RuntimeError(
            f"HARD GATE 1 FAILED! See {out_dir / 'gate1_equivalence_report.json'} for details."
        )
    return report


def run_dev200_gate(
    runner: MultiTurnSessionRunner,
    data_dir: str,
    out_dir: Path,
    max_sessions: int = 200,
    tier: str = "standard",
    max_new_tokens: int = 16,
) -> list[dict[str, Any]]:
    """Gate 2a: Disjoint Dev-200 3-turn VQA verification across all 8 published KV-track baselines."""
    print(f"\n[{_ts()}] === HARD GATE 2a: Dev-200 ({max_sessions} sessions, tier={tier}) ===", flush=True)
    set_processor_pixels(runner.processor, 128 * 28 * 28, 768 * 28 * 28)
    samples = load_multiturn_benchmark(
        "Dev-200", data_dir=data_dir, max_sessions=max_sessions, allow_synthetic_fallback=False
    )
    num_layers = runner.adapter.meta.num_layers
    is_q3 = runner.adapter.meta.is_qwen3_vl
    rows: list[dict[str, Any]] = []
    for key in TABLE_3_1_METHODS:
        pol = build_ch3_policy(
            key,
            num_layers=num_layers,
            tier=tier,
            is_qwen3_vl=is_q3,
            # Untimed recall runs strictly outside TTFT/TPOT/E2E timers!
            record_oracle_recall=(key in ("ours", "quest_visual")),
        )
        res = evaluate_policy_on_samples(runner, pol, samples, max_new_tokens=max_new_tokens)
        rows.append(res["summary"])
    save_table_outputs(rows, out_dir, "gate2_dev200")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Chapter 3 Dual-Gate Hard Verification (Gate 1 + Fig P1 + Dev-200).")
    parser.add_argument("--model-q25", type=str, default="/root/vlm/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--data-dir", type=str, default="/root/vlm_data/datasets")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/ch3_gpu"))
    parser.add_argument("--p1-sessions", type=int, default=80)
    parser.add_argument("--dev-sessions", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--gate1-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    t0_all = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    import pandas as pd

    gate1_path = args.out_dir / "gate1_equivalence_report.json"
    p1_a_path = args.out_dir / "fig_p1_part_a_multiturn_cliff.csv"
    p1_b_path = args.out_dir / "fig_p1_part_b_mrope_drift.csv"
    dev_path = args.out_dir / "gate2_dev200.csv"

    gate1_cached = None
    if args.resume and gate1_path.exists():
        try:
            cand = json.loads(gate1_path.read_text(encoding="utf-8"))
            if cand.get("gate1_passed") is True:
                gate1_cached = cand
        except Exception:
            gate1_cached = None

    p1_cached = None
    if args.resume and p1_a_path.exists() and p1_b_path.exists():
        try:
            df_a = pd.read_csv(p1_a_path)
            df_b = pd.read_csv(p1_b_path)
            if len(df_a) >= 5 and len(df_b) == 4:
                p1_cached = {
                    "part_a": df_a.to_dict(orient="records"),
                    "part_b": df_b.to_dict(orient="records"),
                }
        except Exception:
            p1_cached = None

    dev_cached = None
    if args.resume and dev_path.exists():
        try:
            df_dev = pd.read_csv(dev_path)
            if len(df_dev) >= 8:
                dev_cached = df_dev.to_dict(orient="records")
        except Exception:
            dev_cached = None

    if gate1_cached is not None and p1_cached is not None and dev_cached is not None and (not args.gate1_only):
        print(f"[{_ts()}] --resume: Gate 1, Fig P1, and Dev-200 all already completed cleanly; refreshing plots & summary.", flush=True)
        plot_fig_p1(args.out_dir)
        summary = {
            "completed_at": _ts(),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "gate1_passed": True,
            "resumed_all": True,
            "timings_min": {"gate1": 0.0, "fig_p1": 0.0, "dev200": 0.0, "total": 0.0},
            "fig_p1_part_a": p1_cached["part_a"],
            "fig_p1_part_b": p1_cached["part_b"],
            "dev200": dev_cached,
        }
        (args.out_dir / "dual_gate_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return

    model, proc = load_qwen_vl_backbone(
        model_path=args.model_q25,
        device_str="cuda",
        dtype_str="bfloat16",
        min_pixels=128 * 28 * 28,
        max_pixels=768 * 28 * 28,
    )
    runner = MultiTurnSessionRunner(model, proc, max_new_tokens=24)
    warmup_runner(runner, build_mrope_spatial_drift_samples(image_size=448, num_variants=1)[0], warmup_runs=args.warmup)

    t0 = time.perf_counter()
    if gate1_cached is not None:
        print(f"[{_ts()}] --resume: Reusing passed Gate 1 report from {gate1_path}", flush=True)
        gate1 = gate1_cached
        gate1_min = 0.0
    else:
        gate1 = run_hard_gate_1(runner, data_dir=args.data_dir, out_dir=args.out_dir)
        gate1_min = round((time.perf_counter() - t0) / 60.0, 2)
    if args.gate1_only:
        print(f"[{_ts()}] --gate1-only PASSED in {gate1_min} min!", flush=True)
        return

    t1 = time.perf_counter()
    if p1_cached is not None:
        print(f"[{_ts()}] --resume: Reusing completed 4-bar Fig P1 CSVs from {args.out_dir}", flush=True)
        p1_res = p1_cached
        plot_fig_p1(args.out_dir)
        p1_min = 0.0
    else:
        print(f"\n[{_ts()}] === HARD GATE 2a: Fig P1 ({args.p1_sessions} MT-DocVQA offset=10 + Iso-16% M-RoPE Drift) ===", flush=True)
        set_processor_pixels(runner.processor, 256 * 28 * 28, 1024 * 28 * 28)
        p1_res = run_exp_p1(
            runner=runner,
            out_dir=args.out_dir,
            data_dir=args.data_dir,
            max_sessions=args.p1_sessions,
            tier="standard",
            max_new_tokens=24,
        )
        plot_fig_p1(args.out_dir)
        p1_min = round((time.perf_counter() - t1) / 60.0, 2)

    t2 = time.perf_counter()
    if dev_cached is not None:
        print(f"[{_ts()}] --resume: Reusing completed 8-method Dev-200 CSV from {dev_path}", flush=True)
        dev_rows = dev_cached
        dev_min = 0.0
    else:
        dev_rows = run_dev200_gate(
            runner=runner,
            data_dir=args.data_dir,
            out_dir=args.out_dir,
            max_sessions=args.dev_sessions,
            tier="standard",
            max_new_tokens=16,
        )
        dev_min = round((time.perf_counter() - t2) / 60.0, 2)

    summary = {
        "completed_at": _ts(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "gate1_passed": gate1["gate1_passed"],
        "timings_min": {
            "gate1": gate1_min,
            "fig_p1": p1_min,
            "dev200": dev_min,
            "total": round((time.perf_counter() - t0_all) / 60.0, 2),
        },
        "fig_p1_part_a": p1_res["part_a"],
        "fig_p1_part_b": p1_res["part_b"],
        "dev200": dev_rows,
    }
    (args.out_dir / "dual_gate_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n[{_ts()}] DUAL-GATE VERIFICATION COMPLETED in {summary['timings_min']['total']} min!", flush=True)


if __name__ == "__main__":
    main()
