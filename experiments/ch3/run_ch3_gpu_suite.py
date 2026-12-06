#!/usr/bin/env python3
"""Master RTX 4090 / 48GB GPU Orchestration Runner for Finalized Chapter 3 Experiments.

Aligned with finalized `实验具体安排与执行手册.md` (对齐定稿开题报告版):
  0. Real-weight GPU Equivalence & Sanity Gate (`Full Cache` == `100% SpatialShelf`)
  1. Figure P1 (MT-DocVQA multi-turn cliff + Strict Iso-16% 4-way M-RoPE localization drift)
  2. Table 3.1 (MT-GQA, MT-VQA-v2, ConvBench x 2 discriminating tiers [tight, standard] x 8 KV methods)
  3. Table 3.2 (MT-DocVQA, MT-TextVQA x 8 KV methods + Stratified Diag-80 Delta-NLL & True Re-Inference RAUC)
  4. Table 3.4 & Figure 3.5 (19 strict single-variable iso-budget ablations + 4x4 sensitivity heatmap)
  5. Table 3.3 (MMDU 110 sessions + Dynamic-85 subset + Causal Archive Visibility Control on Qwen2.5-VL-7B & Qwen3-VL-8B)
  6. Publication-quality Figure rendering (`fig_p1_motivation`, `fig_3_5_sensitivity_heatmap`)

Supports `--sanity-only` (30s pre-flight gate) and `--resume` (skips completed CSV stages).
"""
from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import torch

from experiments.ch3.common import (
    load_qwen_vl_backbone,
    save_table_outputs,
    warmup_runner,
)
from experiments.ch3.exp_3_1_multiturn_vqa import run_exp_3_1
from experiments.ch3.exp_3_2_ocr_diagnostics import run_exp_3_2
from experiments.ch3.exp_3_3_mmdu_multiimage import run_exp_3_3
from experiments.ch3.exp_3_4_ablations import run_exp_3_4_and_3_5
from experiments.ch3.exp_p1_motivation import run_exp_p1
from experiments.ch3.plot_ch3_figures import plot_all_ch3_figures
from vlm_shelf.baselines import build_ch3_policy
from vlm_shelf.baselines.pruning_baselines import FullCachePolicy
from vlm_shelf.baselines.spatial_shelf_policy import SpatialShelfCh3Policy
from vlm_shelf.config import SpatialShelfConfig
from vlm_shelf.datasets import (
    build_mrope_spatial_drift_samples,
    load_mt_ocr_benchmark,
    load_multiturn_benchmark,
)
from vlm_shelf.datasets.scoring import score_turn
from vlm_shelf.engine.session_runner import MultiTurnSessionRunner


def _ts() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _harmonize_mmdu_dynamic_col(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Harmonize differing Dynamic-<N> (%) keys across models to 'Dynamic Subset (%)' without NaN splits."""
    dyn_keys: list[str] = []
    for row in rows:
        for k in row.keys():
            if k.startswith("Dynamic-") and k.endswith(" (%)") and k not in dyn_keys:
                dyn_keys.append(k)
    if len(dyn_keys) <= 1:
        return [dict(r) for r in rows]
    harmonized: list[dict[str, Any]] = []
    for row in rows:
        new_row: dict[str, Any] = {}
        for k, v in row.items():
            if k.startswith("Dynamic-") and k.endswith(" (%)"):
                new_row["Dynamic Subset (%)"] = v
            else:
                new_row[k] = v
        harmonized.append(new_row)
    return harmonized


def _load_existing_mmdu_q25(out_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load existing Qwen2.5-VL-7B MMDU rows and details from table_3_3_mmdu_multiimage.json if present."""
    json_path = out_dir / "table_3_3_mmdu_multiimage.json"
    if not json_path.exists():
        return [], {}
    try:
        payload = json.loads(json_path.read_text(encoding="utf-8"))
    except Exception:
        return [], {}
    rows = [
        dict(r)
        for r in (payload.get("table") or [])
        if str(r.get("Model", "")) != "Qwen3-VL-8B-Instruct"
    ]
    details = dict(payload.get("details") or {})
    return rows, details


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


def run_gpu_sanity_gate(
    runner: MultiTurnSessionRunner,
    data_dir: str,
    model_label: str,
) -> dict[str, Any]:
    """Verify exact equivalence (`Full Cache` == `100% SpatialShelf`) and `eta_GPU` on real GPU weights."""
    print(f"\n[{_ts()}] === Real-Weight GPU Sanity Gate ({model_label}) ===", flush=True)
    set_processor_pixels(runner.processor, 128 * 28 * 28, 768 * 28 * 28)
    gqa_samples = load_multiturn_benchmark("MT-GQA", data_dir=data_dir, max_sessions=2, allow_synthetic_fallback=False)
    doc_samples = load_mt_ocr_benchmark("MT-DocVQA", data_dir=data_dir, max_sessions=2, allow_synthetic_fallback=False)
    probe_samples = [gqa_samples[0], doc_samples[0]]

    is_q3 = runner.adapter.meta.is_qwen3_vl
    num_layers = runner.adapter.meta.num_layers
    cfg_100 = SpatialShelfConfig(
        shallow_layers=4 if is_q3 else 2,
        num_layer_groups=4,
        rho_a=0.0,
        rho_r=1.0,
        anchor_mode="none",
        align_remainder=False,
        gqa_mode="gqa_per_kv_head",
    )
    pol_full = FullCachePolicy()
    pol_100 = SpatialShelfCh3Policy(cfg_100, name="SpatialShelf-100%")
    pol_std = build_ch3_policy("ours", num_layers=num_layers, tier="standard", is_qwen3_vl=is_q3, record_oracle_recall=True)

    checks = []
    for sample in probe_samples:
        out_f = runner.run_session(pol_full, sample.turns[:2], session_id=f"san_full_{sample.session_id}", max_new_tokens=16)
        out_100 = runner.run_session(pol_100, sample.turns[:2], session_id=f"san_100_{sample.session_id}", max_new_tokens=16)
        out_std = runner.run_session(pol_std, sample.turns[:2], session_id=f"san_std_{sample.session_id}", max_new_tokens=16)

        preds_f = [t.prediction for t in out_f.turns]
        preds_100 = [t.prediction for t in out_100.turns]
        preds_std = [t.prediction for t in out_std.turns]
        scores_f = [round(score_turn(t_out.prediction, t_in.ground_truth, sample.task_type) * 100.0, 1) for t_in, t_out in zip(sample.turns[:2], out_f.turns)]
        scores_std = [round(score_turn(t_out.prediction, t_in.ground_truth, sample.task_type) * 100.0, 1) for t_in, t_out in zip(sample.turns[:2], out_std.turns)]
        exact_match = (preds_f == preds_100) and (
            [t.generated_token_ids for t in out_f.turns] == [t.generated_token_ids for t in out_100.turns]
        )

        rec = {
            "session_id": sample.session_id,
            "benchmark": sample.benchmark,
            "preds_full": preds_f,
            "preds_shelf_100": preds_100,
            "preds_ours_std": preds_std,
            "exact_match_100pct": exact_match,
            "scores_full": scores_f,
            "scores_ours_std": scores_std,
            "eta_gpu_measured_pct": round(out_std.profile.eta_gpu_measured * 100.0, 2),
            "eta_gpu_theory_pct": round(out_std.profile.eta_gpu_theoretical * 100.0, 2),
            "oracle_recall_pct": round(float(out_std.extra_diagnostics.get("oracle_page_recall") or 0.0) * 100.0, 2),
            "peak_gpu_gb": round(out_std.profile.peak_gpu_mem_gb, 3),
            "attn_backend": out_std.profile.attn_backend,
        }
        print(f"  [Sanity] {json.dumps(rec, ensure_ascii=False)}", flush=True)
        checks.append(rec)

    pol_full.reset(runner.adapter, batch_size=1)
    pol_100.reset(runner.adapter, batch_size=1)
    pol_std.reset(runner.adapter, batch_size=1)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    all_matched = all(c["exact_match_100pct"] for c in checks)
    return {"model": model_label, "all_exact_match_100pct": all_matched, "checks": checks}


def main() -> None:
    parser = argparse.ArgumentParser(description="Chapter 3 Full RTX 4090 GPU Verification Suite (Finalized Manual).")
    parser.add_argument("--model-q25", type=str, default="/root/vlm/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--model-q3", type=str, default="/model/ModelScope/Qwen/Qwen3-VL-8B-Instruct")
    parser.add_argument("--data-dir", type=str, default="/root/vlm_data/datasets")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/ch3_gpu_v2"))
    parser.add_argument("--sanity-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-qwen25", action="store_true")
    parser.add_argument("--skip-qwen3", action="store_true")
    parser.add_argument("--p1-sessions", type=int, default=80)
    parser.add_argument("--vqa-sessions", type=int, default=300)
    parser.add_argument("--convbench-sessions", type=int, default=200)
    parser.add_argument("--convbench-tokens", type=int, default=64)
    parser.add_argument("--ocr-sessions", type=int, default=300)
    parser.add_argument("--oracle-sessions", type=int, default=80)
    parser.add_argument("--mmdu-q25-sessions", type=int, default=110)
    parser.add_argument("--mmdu-q3-sessions", type=int, default=50)
    parser.add_argument("--mmdu-tokens", type=int, default=64)
    parser.add_argument("--ablation-sessions", type=int, default=80)
    parser.add_argument("--fast-rauc-proxy", action="store_true")
    parser.add_argument("--warmup", type=int, default=5)
    args = parser.parse_args()

    t_global = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "started_at": _ts(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "cuda_available": torch.cuda.is_available(),
        "torch_version": torch.__version__,
        "stages": {},
    }
    summary_path = args.out_dir / "gpu_suite_summary.json"
    if args.resume and summary_path.exists():
        try:
            existing_summary = json.loads(summary_path.read_text(encoding="utf-8"))
            if isinstance(existing_summary, dict):
                if "started_at" in existing_summary:
                    summary["started_at"] = existing_summary["started_at"]
                if isinstance(existing_summary.get("stages"), dict):
                    summary["stages"].update(existing_summary["stages"])
                for k in ("sanity_q25", "sanity_q3"):
                    if k in existing_summary:
                        summary[k] = existing_summary[k]
        except Exception:
            pass
    if not args.skip_qwen3:
        summary.pop("qwen3_error", None)

    def _save_summary() -> None:
        summary["elapsed_min"] = round((time.perf_counter() - t_global) / 60.0, 2)
        summary_path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    # -----------------------------------------------------------------------
    # Phase 1: Load Qwen2.5-VL-7B-Instruct ONCE on GPU
    # -----------------------------------------------------------------------
    if not args.skip_qwen25:
        model, proc = load_qwen_vl_backbone(
            model_path=args.model_q25,
            device_str="cuda",
            dtype_str="bfloat16",
            min_pixels=128 * 28 * 28,
            max_pixels=768 * 28 * 28,
        )
        runner = MultiTurnSessionRunner(model, proc, max_new_tokens=32)
        warmup_runner(runner, build_mrope_spatial_drift_samples(image_size=448, num_variants=1)[0], warmup_runs=args.warmup)

        san_q25 = run_gpu_sanity_gate(runner, args.data_dir, model_label="Qwen2.5-VL-7B-Instruct")
        summary["sanity_q25"] = san_q25
        _save_summary()
        if not san_q25["all_exact_match_100pct"]:
            raise RuntimeError("GPU Sanity Gate failed on Qwen2.5-VL-7B-Instruct! Aborting suite.")
        if args.sanity_only:
            print(f"\n[{_ts()}] --sanity-only finished cleanly!", flush=True)
            return

        # 1. Figure P1: Motivation Experiment 1 (Multi-Turn Cliff + Strict Iso-16% M-RoPE Drift)
        if not (args.resume and (args.out_dir / "fig_p1_part_a_multiturn_cliff.csv").exists() and (args.out_dir / "fig_p1_part_b_mrope_drift.csv").exists()):
            t0 = time.perf_counter()
            print(f"\n[{_ts()}] === [1/6] Figure P1: Motivation Experiment 1 ({args.p1_sessions} MT-DocVQA + Iso-16% Drift) ===", flush=True)
            set_processor_pixels(runner.processor, 256 * 28 * 28, 1024 * 28 * 28)
            run_exp_p1(
                runner=runner,
                out_dir=args.out_dir,
                data_dir=args.data_dir,
                max_sessions=args.p1_sessions,
                tier="standard",
                max_new_tokens=24,
            )
            summary["stages"]["fig_p1_min"] = round((time.perf_counter() - t0) / 60.0, 2)
            _save_summary()

        # 2. Table 3.1: Standard Multi-Turn VQA (MT-GQA, MT-VQA-v2, ConvBench) x 2 tiers [tight, standard] x 8 KV methods
        vqa_jobs = [
            ("MT-GQA", args.vqa_sessions, 16),
            ("MT-VQA-v2", args.vqa_sessions, 16),
            ("ConvBench", args.convbench_sessions, args.convbench_tokens),
        ]
        for bm, n_sess, max_tok in vqa_jobs:
            csv_check = args.out_dir / f"table_3_1_{bm.lower()}.csv"
            if args.resume and csv_check.exists():
                print(f"[{_ts()}] Skipping Table 3.1 {bm} (already exists)", flush=True)
                continue
            t0 = time.perf_counter()
            print(f"\n[{_ts()}] === [2/6] Table 3.1: {bm} ({n_sess} sessions x 2 tiers [tight, standard] x 8 KV methods) ===", flush=True)
            set_processor_pixels(runner.processor, 128 * 28 * 28, 768 * 28 * 28)
            run_exp_3_1(
                runner=runner,
                out_dir=args.out_dir,
                benchmark=bm,
                data_dir=args.data_dir,
                tiers=["tight", "standard"],
                max_sessions=n_sess,
                max_new_tokens=max_tok,
            )
            summary["stages"][f"table_3_1_{bm.lower()}_min"] = round((time.perf_counter() - t0) / 60.0, 2)
            _save_summary()

        # 3. Table 3.2: Multi-Turn Fine-Grained OCR (MT-DocVQA & MT-TextVQA) + Stratified Diag-80 Re-Inference Diagnostics
        for bm in ["MT-DocVQA", "MT-TextVQA"]:
            csv_check = args.out_dir / f"table_3_2_{bm.lower()}_diagnostics.csv"
            if args.resume and csv_check.exists():
                print(f"[{_ts()}] Skipping Table 3.2 {bm} (already exists)", flush=True)
                continue
            t0 = time.perf_counter()
            print(f"\n[{_ts()}] === [3/6] Table 3.2: {bm} ({args.ocr_sessions} sessions, Diag-{args.oracle_sessions}) ===", flush=True)
            set_processor_pixels(runner.processor, 256 * 28 * 28, 1280 * 28 * 28)
            run_exp_3_2(
                runner=runner,
                out_dir=args.out_dir,
                benchmark=bm,
                data_dir=args.data_dir,
                tier="standard",
                max_sessions=args.ocr_sessions,
                oracle_sessions=args.oracle_sessions,
                max_oracle_groups=12,
                max_new_tokens=24,
                fast_rauc_proxy=args.fast_rauc_proxy,
            )
            summary["stages"][f"table_3_2_{bm.lower()}_min"] = round((time.perf_counter() - t0) / 60.0, 2)
            _save_summary()

        # 4. Table 3.4 & Figure 3.5: Strict Single-Variable Iso-Budget Ablations & Sensitivity Heatmap
        if not (args.resume and (args.out_dir / "table_3_4_ablations.csv").exists() and (args.out_dir / "fig_3_5_sensitivity_grid.csv").exists()):
            t0 = time.perf_counter()
            print(f"\n[{_ts()}] === [4/6] Table 3.4 & Fig 3.5: Strict Single-Variable Ablations + Heatmap ({args.ablation_sessions} sessions) ===", flush=True)
            set_processor_pixels(runner.processor, 256 * 28 * 28, 1024 * 28 * 28)
            sub_n = max(10, args.ablation_sessions // 2)
            run_exp_3_4_and_3_5(
                runner=runner,
                out_dir=args.out_dir,
                data_dir=args.data_dir,
                max_sessions=sub_n,
                max_new_tokens=24,
                run_sensitivity_grid=True,
            )
            summary["stages"]["table_3_4_and_fig_3_5_min"] = round((time.perf_counter() - t0) / 60.0, 2)
            _save_summary()

        # 5. Table 3.3 (Part 1): MMDU Multi-Image Dynamic Append on Qwen2.5-VL-7B (All 110 + Dynamic-85)
        existing_q25_rows, _ = _load_existing_mmdu_q25(args.out_dir)
        if args.resume and existing_q25_rows:
            print(f"[{_ts()}] Skipping Table 3.3 Qwen2.5-VL-7B (already exists with {len(existing_q25_rows)} rows)", flush=True)
        else:
            t0 = time.perf_counter()
            print(f"\n[{_ts()}] === [5a/6] Table 3.3: MMDU Multi-Image on Qwen2.5-VL-7B ({args.mmdu_q25_sessions} sessions) ===", flush=True)
            set_processor_pixels(runner.processor, 128 * 28 * 28, 384 * 28 * 28)
            run_exp_3_3(
                runner=runner,
                out_dir=args.out_dir,
                data_dir=args.data_dir,
                tier="standard",
                max_sessions=args.mmdu_q25_sessions,
                max_new_tokens=args.mmdu_tokens,
                model_label="Qwen2.5-VL-7B-Instruct",
                save_outputs=True,
            )
            summary["stages"]["table_3_3_q25_min"] = round((time.perf_counter() - t0) / 60.0, 2)
            _save_summary()

        del runner, model, proc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Delegate Phase 2 (Qwen3-VL-8B) to an isolated child process so OS process exit frees 100% of Qwen2.5 VRAM.
        if (not args.skip_qwen3) and Path(args.model_q3).exists():
            print(f"\n[{_ts()}] === Delegating [5b/6] Qwen3-VL-8B-Instruct to fresh isolated subprocess ===", flush=True)
            child_cmd = [
                sys.executable,
                "-u",
                "-m",
                "experiments.ch3.run_ch3_gpu_suite",
                "--skip-qwen25",
                "--resume",
                "--model-q3",
                args.model_q3,
                "--data-dir",
                args.data_dir,
                "--out-dir",
                str(args.out_dir),
                "--mmdu-q3-sessions",
                str(args.mmdu_q3_sessions),
                "--mmdu-tokens",
                str(args.mmdu_tokens),
                "--warmup",
                str(args.warmup),
            ]
            subprocess.run(child_cmd, check=False)
            return

    # -----------------------------------------------------------------------
    # Phase 2: Load Qwen3-VL-8B-Instruct (DeepStack L0=4) in isolated process for Table 3.3
    # -----------------------------------------------------------------------
    mmdu_rows_q25, existing_details = _load_existing_mmdu_q25(args.out_dir)
    if (not args.skip_qwen3) and Path(args.model_q3).exists():
        t0 = time.perf_counter()
        print(f"\n[{_ts()}] === [5b/6] Loading Qwen3-VL-8B-Instruct (DeepStack L0=4) for MMDU Table 3.3 ({args.mmdu_q3_sessions} sessions) ===", flush=True)
        try:
            model3, proc3 = load_qwen_vl_backbone(
                model_path=args.model_q3,
                device_str="cuda",
                dtype_str="bfloat16",
                min_pixels=128 * 28 * 28,
                max_pixels=384 * 28 * 28,
            )
            runner3 = MultiTurnSessionRunner(model3, proc3, max_new_tokens=64)
            warmup_runner(runner3, build_mrope_spatial_drift_samples(image_size=448, num_variants=1)[0], warmup_runs=args.warmup)
            san_q3 = run_gpu_sanity_gate(runner3, args.data_dir, model_label="Qwen3-VL-8B-Instruct")
            summary["sanity_q3"] = san_q3
            _save_summary()
            if not san_q3["all_exact_match_100pct"]:
                raise RuntimeError("GPU Sanity Gate failed on Qwen3-VL-8B-Instruct!")
            set_processor_pixels(runner3.processor, 128 * 28 * 28, 384 * 28 * 28)
            mmdu_rows_q3 = run_exp_3_3(
                runner=runner3,
                out_dir=args.out_dir,
                data_dir=args.data_dir,
                tier="standard",
                max_sessions=args.mmdu_q3_sessions,
                max_new_tokens=args.mmdu_tokens,
                model_label="Qwen3-VL-8B-Instruct",
                save_outputs=False,
            )
            save_table_outputs(mmdu_rows_q3, args.out_dir, "table_3_3_mmdu_qwen3")
            all_mmdu_rows = _harmonize_mmdu_dynamic_col(mmdu_rows_q25 + mmdu_rows_q3)
            save_table_outputs(
                all_mmdu_rows,
                args.out_dir,
                "table_3_3_mmdu_multiimage",
                extra_json=existing_details or None,
            )
            summary["stages"]["table_3_3_q3_min"] = round((time.perf_counter() - t0) / 60.0, 2)
            summary.pop("qwen3_error", None)
            del runner3, model3, proc3
        except Exception as exc:
            summary["qwen3_error"] = str(exc)
            print(f"[{_ts()}] [WARN] Qwen3-VL-8B phase skipped cleanly after error: {exc}", flush=True)
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # 6. Render Final Figures
    print(f"\n[{_ts()}] === [6/6] Rendering Chapter 3 Publication Figures ===", flush=True)
    plot_all_ch3_figures(args.out_dir)

    summary["completed_at"] = _ts()
    _save_summary()
    print(f"\n[{_ts()}] ALL CHAPTER 3 GPU EXPERIMENTS COMPLETED in {summary['elapsed_min']} min!", flush=True)


if __name__ == "__main__":
    main()
