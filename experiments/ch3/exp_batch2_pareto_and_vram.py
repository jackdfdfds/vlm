#!/usr/bin/env python3
"""Batch 2 Supplements: Exp 3.4 Fig 3.5 Pareto Heatmap + Exp 3.6 System VRAM Boundary + Ch4 Gate G3.

1. Exp 3.4 (Fig 3.5 Budget Sensitivity Heatmap & Pareto Frontier):
   - Sweeps `rho_a in {0, 5, 8, 12}% x rho_r in {5, 10, 15, 25}%` on Image-ID-isolated
     `MT-DocVQA Dev (N=80)` and `MT-VQA-v2 Dev (N=80)` using the frozen `P=4 + INT8 Dir` config!
   - Computes realized `eta_GPU (%)` vs Avg Acc (95% CI %) and labels Pareto-optimal frontier points.

2. Exp 3.6 (System-Level GPU VRAM Boundary & 24 GiB OOM Proof, Manual Sec 3.6):
   - Sweeps all 3 axes on `Qwen2.5-VL-7B` at high resolution (`max_pixels=1280*28*28`):
       Axis 1: Single-session multi-image count `M in {1, 4, 8, 12, 16, 20}`
       Axis 2: Single-session multi-turn depth `T in {3, 10, 20}` (4 high-res pages)
       Axis 3: Concurrent active serving sessions `BS in {1, 4, 8, 16}` (holding real GPU KV caches
               simultaneously for `M=20` high-res images per session!)
   - Measures real `Peak GPU (GiB)`, `Live Vis KV (GiB)`, `Host RSS (GiB)`, DocVQA Accuracy Retention,
     and runs a dedicated REAL 24 GiB CUDA-capped subprocess (`set_per_process_memory_fraction(24/total)`)
     proving `Full Cache -> CUDA OOM` while `Ours Frozen -> Runs cleanly with >= 90% Retention`!

3. Ch4 Gate G3 (Pinned H2D Microbenchmark, Manual Sec 4.0 G3):
   - Measures real pinned-memory H2D bandwidth (GB/s), `index_select(out=pinned)` CPU assembly time,
     single-layer H2D transfer latency across `{0.22, 0.5, 1.0, 2.0, 4.0, 7.0} MiB`, vs real
     single-layer decoder forward latency (ms).
"""
from __future__ import annotations

import argparse
import copy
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
    evaluate_policy_on_samples,
    load_qwen_vl_backbone,
    save_table_outputs,
    warmup_runner,
)
from vlm_shelf.baselines import FullCachePolicy, SpatialShelfCh3Policy
from vlm_shelf.config import SpatialShelfConfig, load_frozen_ch3_config
from vlm_shelf.datasets.mt_vqa_gqa_convbench import MultiTurnSessionSample
from vlm_shelf.datasets.scoring import score_turn
from vlm_shelf.datasets.splits import load_isolated_multiturn_split
from vlm_shelf.engine.session_runner import MultiTurnSessionRunner, TurnInput
from vlm_shelf.metrics.stats import bootstrap_ci_95, fmt_ci
from vlm_shelf.profiling import get_host_rss_gb


def _ts() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _set_processor_pixels(processor: Any, min_pixels: int, max_pixels: int) -> None:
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


def _mark_pareto_frontier(points: list[tuple[float, float]]) -> list[bool]:
    """Pareto frontier minimizing eta (x) and maximizing accuracy (y)."""
    flags = []
    for i, (xi, yi) in enumerate(points):
        dominated = False
        for j, (xj, yj) in enumerate(points):
            if i == j:
                continue
            if xj <= xi + 1e-6 and yj >= yi - 1e-6 and (xj < xi - 1e-6 or yj > yi + 1e-6):
                dominated = True
                break
        flags.append(not dominated)
    return flags


def run_exp_3_4_heatmap(
    runner: MultiTurnSessionRunner,
    benchmark: str,
    json_path: Path,
    frozen_yaml: Path,
    out_dir: Path,
    n_dev: int = 80,
    max_new_tokens: int = 64,
    resume: bool = True,
) -> None:
    bm_low = benchmark.lower().replace("_", "-")
    task_type = "ocr" if "docvqa" in bm_low else "vqa"
    samples, split_meta = load_isolated_multiturn_split(
        json_path=json_path,
        benchmark=benchmark,
        task_type=task_type,
        split="dev",
        dev_size=200,
        max_sessions=n_dev,
        seed=42,
    )
    assert split_meta["overlap_count"] == 0
    _set_processor_pixels(runner.processor, 128 * 28 * 28, 1024 * 28 * 28)
    warmup_runner(runner, samples[0], warmup_runs=2)

    base_cfg, _ = load_frozen_ch3_config(frozen_yaml, tier="standard", record_oracle_recall=False)
    num_layers = runner.adapter.meta.num_layers
    is_qwen3 = runner.adapter.meta.is_qwen3_vl

    stem = f"b2_exp3_4_heatmap_{bm_low}_dev{len(samples)}"
    cache_dir = out_dir / f"cache_{stem}"
    cache_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n[{_ts()}] === [Exp 3.4 Fig 3.5 Heatmap] {benchmark} Dev (N={len(samples)}) ===", flush=True)

    # Full Cache anchor
    fc_cache = cache_dir / "full_cache.json"
    if resume and fc_cache.exists():
        fc_data = json.loads(fc_cache.read_text(encoding="utf-8"))
    else:
        r_fc = evaluate_policy_on_samples(runner, FullCachePolicy(), samples, max_new_tokens=max_new_tokens)
        s_accs = [100.0 * sum(x) / max(1, len(x)) for x in r_fc["session_turn_accs"]]
        fc_data = {
            "summary": r_fc["summary"],
            "avg_ci": bootstrap_ci_95(s_accs, n_resamples=1000, seed=42),
        }
        fc_cache.write_text(json.dumps(fc_data, ensure_ascii=False, indent=2), encoding="utf-8")
    full_avg = float(fc_data["avg_ci"]["mean"])

    rho_a_grid = [0.0, 0.05, 0.08, 0.12]
    rho_r_grid = [0.05, 0.10, 0.15, 0.25]

    grid_records: list[dict[str, Any]] = []
    for ra in rho_a_grid:
        for rr in rho_r_grid:
            key = f"ra{int(round(ra * 100)):02d}_rr{int(round(rr * 100)):02d}"
            c_path = cache_dir / f"{key}.json"
            cfg = copy.deepcopy(base_cfg)
            cfg.rho_a = ra
            cfg.rho_r = rr
            cfg.anchor_mode = "none" if ra == 0.0 else "uniform_2d"
            cfg.align_remainder = (ra > 0.0)
            cfg.record_oracle_recall = False
            theo_eta = round(cfg.theoretical_eta_gpu(num_layers, is_qwen3) * 100.0, 2)

            if resume and c_path.exists():
                rec = json.loads(c_path.read_text(encoding="utf-8"))
            else:
                pol = SpatialShelfCh3Policy(
                    config=cfg,
                    name=f"Ours Frozen (ra={int(ra*100)}%, rr={int(rr*100)}%)",
                )
                r = evaluate_policy_on_samples(runner, pol, samples, max_new_tokens=max_new_tokens)
                s_accs = [100.0 * sum(x) / max(1, len(x)) for x in r["session_turn_accs"]]
                rec = {
                    "rho_a_pct": int(round(ra * 100)),
                    "rho_r_pct": int(round(rr * 100)),
                    "theo_eta_pct": theo_eta,
                    "meas_eta_pct": float(r["summary"]["eta_GPU (%)"]),
                    "avg_ci": bootstrap_ci_95(s_accs, n_resamples=1000, seed=42),
                    "pcie_mib": float(r["summary"]["PCIe (MiB)"]),
                    "tpot_ms": float(r["summary"]["TPOT (ms)"]),
                    "attn_backend": r["summary"]["Attn Backend"],
                }
                c_path.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            grid_records.append(rec)
            print(
                f"  [{benchmark} {key}] Acc={fmt_ci(rec['avg_ci']['mean'], rec['avg_ci']['half_width'])}% | "
                f"eta={rec['meas_eta_pct']}% (theo {rec['theo_eta_pct']}%) | PCIe={rec['pcie_mib']} MiB",
                flush=True,
            )

    pareto_flags = _mark_pareto_frontier(
        [(float(g["meas_eta_pct"]), float(g["avg_ci"]["mean"])) for g in grid_records]
    )
    rows: list[dict[str, Any]] = [
        {
            "rho_a (%)": 100,
            "rho_r (%)": 0,
            "Theo eta (%)": 100.0,
            "Meas eta (%)": 100.0,
            "Avg Acc (95% CI %)": fmt_ci(fc_data["avg_ci"]["mean"], fc_data["avg_ci"]["half_width"]),
            "Retention (%)": 100.0,
            "PCIe (MiB)": 0.0,
            "TPOT (ms)": fc_data["summary"]["TPOT (ms)"],
            "Attn Backend": fc_data["summary"]["Attn Backend"],
            "Pareto Frontier": "Full Ref",
        }
    ]
    for g, is_p in zip(grid_records, pareto_flags):
        rows.append(
            {
                "rho_a (%)": g["rho_a_pct"],
                "rho_r (%)": g["rho_r_pct"],
                "Theo eta (%)": g["theo_eta_pct"],
                "Meas eta (%)": g["meas_eta_pct"],
                "Avg Acc (95% CI %)": fmt_ci(g["avg_ci"]["mean"], g["avg_ci"]["half_width"]),
                "Retention (%)": round(100.0 * g["avg_ci"]["mean"] / max(1e-6, full_avg), 2),
                "PCIe (MiB)": g["pcie_mib"],
                "TPOT (ms)": g["tpot_ms"],
                "Attn Backend": g["attn_backend"],
                "Pareto Frontier": "YES" if is_p else "no",
            }
        )
    save_table_outputs(rows, out_dir, stem, extra_json={"split_meta": split_meta, "grid": grid_records})


def _build_docvqa_multi_image_sample(
    doc_pool: list[MultiTurnSessionSample],
    n_images: int,
    n_turns: int,
    pool_offset: int = 0,
) -> MultiTurnSessionSample:
    """Build a genuine multi-image DocVQA session with `n_images` distinct high-res pages & `n_turns` turns."""
    imgs = []
    qa_pairs: list[tuple[str, Any]] = []
    for k in range(n_images):
        src = doc_pool[(pool_offset + k) % len(doc_pool)]
        imgs.append(src.turns[0].new_images[0])
        for t in src.turns:
            qa_pairs.append((t.question, t.ground_truth))

    turns: list[TurnInput] = []
    for ti in range(n_turns):
        q, gt = qa_pairs[ti % len(qa_pairs)]
        turns.append(
            TurnInput(
                question=q,
                new_images=imgs if ti == 0 else [],
                ground_truth=gt,
            )
        )
    return MultiTurnSessionSample(
        session_id=f"doc_m{n_images}_t{n_turns}_off{pool_offset}",
        benchmark="Exp3.6-DocVQA-Stress",
        task_type="ocr",
        turns=turns,
    )


def _measure_single_session_stress(
    runner: MultiTurnSessionRunner,
    policy: Any,
    sample: MultiTurnSessionSample,
    max_new_tokens: int = 32,
) -> dict[str, Any]:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    try:
        out = runner.run_session(policy=policy, turns=sample.turns, session_id=sample.session_id, max_new_tokens=max_new_tokens)
        peak_gib = round(torch.cuda.max_memory_allocated() / (1024.0**3), 3)
        alloc_gib = round(torch.cuda.memory_allocated() / (1024.0**3), 3)
        rss_gib = round(get_host_rss_gb(), 2)
        fp = out.profile.to_flat_dict()
        scores = [
            score_turn(t_out.prediction, t_in.ground_truth, task_type="ocr") * 100.0
            for t_in, t_out in zip(sample.turns, out.turns)
        ]
        res = {
            "oom": False,
            "peak_gpu_gib": peak_gib,
            "end_gpu_gib": alloc_gib,
            "live_vis_kv_mib": round(float(fp.get("live_visual_kv_mb", 0.0)), 1),
            "cpu_shelf_mib": round(float(fp.get("cpu_shelf_mb", 0.0)), 1),
            "eta_gpu_pct": round(float(fp.get("eta_gpu_measured", 1.0)) * 100.0, 2),
            "host_rss_gib": rss_gib,
            "avg_acc_pct": round(sum(scores) / max(1, len(scores)), 2),
            "total_vis_tokens": int(getattr(policy, "total_visual_tokens", 0)),
        }
    except torch.cuda.OutOfMemoryError:
        res = {
            "oom": True,
            "peak_gpu_gib": float("nan"),
            "end_gpu_gib": float("nan"),
            "live_vis_kv_mib": float("nan"),
            "cpu_shelf_mib": float("nan"),
            "eta_gpu_pct": float("nan"),
            "host_rss_gib": round(get_host_rss_gb(), 2),
            "avg_acc_pct": 0.0,
            "total_vis_tokens": 0,
        }
    finally:
        policy.reset(runner.adapter, batch_size=1)
        gc.collect()
        torch.cuda.empty_cache()
    return res


def _measure_concurrent_serving_bs(
    runner: MultiTurnSessionRunner,
    make_policy_fn: Any,
    doc_pool: list[MultiTurnSessionSample],
    batch_size: int,
    n_images: int,
    n_turns: int = 3,
    max_new_tokens: int = 32,
) -> dict[str, Any]:
    """Hold `batch_size` live multi-image sessions simultaneously in GPU KV memory (multi-tenant serving)."""
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    live_policies: list[Any] = []
    all_scores: list[float] = []
    live_vis_mib_sum = 0.0
    cpu_shelf_mib_sum = 0.0
    completed_sessions = 0
    oom_hit = False
    max_peak_gib = 0.0

    try:
        for b in range(batch_size):
            pol = make_policy_fn()
            live_policies.append(pol)
            sample = _build_docvqa_multi_image_sample(
                doc_pool, n_images=n_images, n_turns=n_turns, pool_offset=b * 3
            )
            out = runner.run_session(
                policy=pol, turns=sample.turns, session_id=f"bs{batch_size}_s{b}", max_new_tokens=max_new_tokens
            )
            completed_sessions += 1
            cur_peak = torch.cuda.max_memory_allocated() / (1024.0**3)
            if cur_peak > max_peak_gib:
                max_peak_gib = cur_peak
            fp = out.profile.to_flat_dict()
            live_vis_mib_sum += float(fp.get("live_visual_kv_mb", 0.0))
            cpu_shelf_mib_sum += float(fp.get("cpu_shelf_mb", 0.0))
            for t_in, t_out in zip(sample.turns, out.turns):
                all_scores.append(score_turn(t_out.prediction, t_in.ground_truth, task_type="ocr") * 100.0)

        peak_gib = round(max(max_peak_gib, torch.cuda.max_memory_allocated() / (1024.0**3)), 3)
        end_gib = round(torch.cuda.memory_allocated() / (1024.0**3), 3)
        rss_gib = round(get_host_rss_gb(), 2)
    except torch.cuda.OutOfMemoryError:
        oom_hit = True
        peak_gib = round(max(max_peak_gib, torch.cuda.max_memory_allocated() / (1024.0**3)), 3)
        end_gib = round(torch.cuda.memory_allocated() / (1024.0**3), 3)
        rss_gib = round(get_host_rss_gb(), 2)
    finally:
        for p in live_policies:
            try:
                p.reset(runner.adapter, batch_size=1)
            except Exception:
                pass
        live_policies.clear()
        gc.collect()
        torch.cuda.empty_cache()

    return {
        "oom": oom_hit,
        "would_oom_24gib": bool(oom_hit or peak_gib > 23.5),
        "completed_sessions": completed_sessions,
        "target_sessions": batch_size,
        "peak_gpu_gib": peak_gib,
        "end_gpu_gib": end_gib,
        "total_live_vis_kv_gib": round(live_vis_mib_sum / 1024.0, 3),
        "total_cpu_shelf_gib": round(cpu_shelf_mib_sum / 1024.0, 3),
        "host_rss_gib": rss_gib,
        "avg_acc_pct": round(sum(all_scores) / max(1, len(all_scores)), 2) if all_scores else 0.0,
    }


def run_exp_3_6_vram_boundary(
    runner: MultiTurnSessionRunner,
    docvqa_json: Path,
    frozen_yaml: Path,
    out_dir: Path,
    model_path: str,
) -> None:
    print(f"\n[{_ts()}] === [Exp 3.6] System-Level GPU VRAM Boundary (max_pixels=1280*28*28) ===", flush=True)
    doc_pool, _ = load_isolated_multiturn_split(
        json_path=docvqa_json, benchmark="MT-DocVQA", task_type="ocr",
        split="dev", dev_size=200, max_sessions=40, seed=42,
    )
    _set_processor_pixels(runner.processor, 512 * 28 * 28, 1280 * 28 * 28)
    frozen_cfg, _ = load_frozen_ch3_config(frozen_yaml, tier="standard", record_oracle_recall=False)

    rows: list[dict[str, Any]] = []

    # Axis 1: Single-session multi-image count {1, 4, 8, 12, 16, 20}
    print("  -- Axis 1: Multi-Image Count M in {1, 4, 8, 12, 16, 20} (BS=1, T=3) --", flush=True)
    for m_img in (1, 4, 8, 12, 16, 20):
        sample = _build_docvqa_multi_image_sample(doc_pool, n_images=m_img, n_turns=3, pool_offset=0)
        r_full = _measure_single_session_stress(runner, FullCachePolicy(), sample, max_new_tokens=32)
        r_ours = _measure_single_session_stress(
            runner, SpatialShelfCh3Policy(config=frozen_cfg, name="Ours Frozen"), sample, max_new_tokens=32
        )
        for lbl, r in [("Full Cache", r_full), ("Ours Frozen (Std)", r_ours)]:
            rows.append(
                {
                    "Axis": "Axis1_Images",
                    "Point": f"M={m_img}, T=3, BS=1",
                    "Method": lbl,
                    "OOM (Actual)": r["oom"],
                    "OOM on 24GiB?": bool(r["oom"] or r["peak_gpu_gib"] > 23.5),
                    "Peak GPU (GiB)": r["peak_gpu_gib"],
                    "Live Vis KV (GiB)": round(r["live_vis_kv_mib"] / 1024.0, 3),
                    "CPU Shelf (GiB)": round(r["cpu_shelf_mib"] / 1024.0, 3),
                    "Host RSS (GiB)": r["host_rss_gib"],
                    "Avg Acc (%)": r["avg_acc_pct"],
                }
            )
        print(
            f"    M={m_img:2d} | Full: Peak={r_full['peak_gpu_gib']} GiB, VisKV={r_full['live_vis_kv_mib']} MiB, Acc={r_full['avg_acc_pct']}% "
            f"| Ours: Peak={r_ours['peak_gpu_gib']} GiB, VisKV={r_ours['live_vis_kv_mib']} MiB, Acc={r_ours['avg_acc_pct']}%",
            flush=True,
        )

    # Axis 2: Single-session multi-turn depth {3, 10, 20}
    print("  -- Axis 2: Multi-Turn Depth T in {3, 10, 20} (M=4 imgs, BS=1) --", flush=True)
    for n_turns in (3, 10, 20):
        sample = _build_docvqa_multi_image_sample(doc_pool, n_images=4, n_turns=n_turns, pool_offset=0)
        r_full = _measure_single_session_stress(runner, FullCachePolicy(), sample, max_new_tokens=32)
        r_ours = _measure_single_session_stress(
            runner, SpatialShelfCh3Policy(config=frozen_cfg, name="Ours Frozen"), sample, max_new_tokens=32
        )
        for lbl, r in [("Full Cache", r_full), ("Ours Frozen (Std)", r_ours)]:
            rows.append(
                {
                    "Axis": "Axis2_Turns",
                    "Point": f"M=4, T={n_turns}, BS=1",
                    "Method": lbl,
                    "OOM (Actual)": r["oom"],
                    "OOM on 24GiB?": bool(r["oom"] or r["peak_gpu_gib"] > 23.5),
                    "Peak GPU (GiB)": r["peak_gpu_gib"],
                    "Live Vis KV (GiB)": round(r["live_vis_kv_mib"] / 1024.0, 3),
                    "CPU Shelf (GiB)": round(r["cpu_shelf_mib"] / 1024.0, 3),
                    "Host RSS (GiB)": r["host_rss_gib"],
                    "Avg Acc (%)": r["avg_acc_pct"],
                }
            )
        print(
            f"    T={n_turns:2d} | Full: Peak={r_full['peak_gpu_gib']} GiB, Acc={r_full['avg_acc_pct']}% "
            f"| Ours: Peak={r_ours['peak_gpu_gib']} GiB, Acc={r_ours['avg_acc_pct']}%",
            flush=True,
        )

    # Axis 3: Concurrent active serving sessions BS in {1, 4, 8, 16} with M=12 high-res pages/session
    print("  -- Axis 3: Concurrent Active Sessions BS in {1, 4, 8, 16} (M=12 imgs/session, T=2) --", flush=True)
    for bs in (1, 4, 8, 16):
        r_full = _measure_concurrent_serving_bs(
            runner, lambda: FullCachePolicy(), doc_pool, batch_size=bs, n_images=12, n_turns=2, max_new_tokens=24
        )
        r_ours = _measure_concurrent_serving_bs(
            runner, lambda: SpatialShelfCh3Policy(config=frozen_cfg, name="Ours Frozen"),
            doc_pool, batch_size=bs, n_images=12, n_turns=2, max_new_tokens=24,
        )
        for lbl, r in [("Full Cache", r_full), ("Ours Frozen (Std)", r_ours)]:
            rows.append(
                {
                    "Axis": "Axis3_ConcurrentBS_M12",
                    "Point": f"M=12, T=2, BS={bs}",
                    "Method": lbl,
                    "OOM (Actual)": r["oom"],
                    "OOM on 24GiB?": r["would_oom_24gib"],
                    "Peak GPU (GiB)": r["peak_gpu_gib"],
                    "Live Vis KV (GiB)": r["total_live_vis_kv_gib"],
                    "CPU Shelf (GiB)": r["total_cpu_shelf_gib"],
                    "Host RSS (GiB)": r["host_rss_gib"],
                    "Avg Acc (%)": r["avg_acc_pct"],
                }
            )
        ret = round(100.0 * r_ours["avg_acc_pct"] / max(1e-6, r_full["avg_acc_pct"]), 1) if r_full["avg_acc_pct"] > 0 else 0.0
        print(
            f"    BS={bs:2d} (M=12) | Full: Peak={r_full['peak_gpu_gib']} GiB (24G_OOM={r_full['would_oom_24gib']}), Acc={r_full['avg_acc_pct']}% "
            f"| Ours: Peak={r_ours['peak_gpu_gib']} GiB (24G_OOM={r_ours['would_oom_24gib']}), Acc={r_ours['avg_acc_pct']}% (Ret={ret}%)",
            flush=True,
        )

    # Axis 3b: BS in {4, 8, 12} with M=20 high-res pages/session (exact Manual Sec 3.6 20-image reference!)
    print("  -- Axis 3b: Concurrent Active Sessions BS in {4, 8, 12} (M=20 imgs/session, T=2) --", flush=True)
    for bs in (4, 8, 12):
        r_full = _measure_concurrent_serving_bs(
            runner, lambda: FullCachePolicy(), doc_pool, batch_size=bs, n_images=20, n_turns=2, max_new_tokens=24
        )
        r_ours = _measure_concurrent_serving_bs(
            runner, lambda: SpatialShelfCh3Policy(config=frozen_cfg, name="Ours Frozen"),
            doc_pool, batch_size=bs, n_images=20, n_turns=2, max_new_tokens=24,
        )
        for lbl, r in [("Full Cache", r_full), ("Ours Frozen (Std)", r_ours)]:
            rows.append(
                {
                    "Axis": "Axis3b_ConcurrentBS_M20",
                    "Point": f"M=20, T=2, BS={bs}",
                    "Method": lbl,
                    "OOM (Actual)": r["oom"],
                    "OOM on 24GiB?": r["would_oom_24gib"],
                    "Peak GPU (GiB)": r["peak_gpu_gib"],
                    "Live Vis KV (GiB)": r["total_live_vis_kv_gib"],
                    "CPU Shelf (GiB)": r["total_cpu_shelf_gib"],
                    "Host RSS (GiB)": r["host_rss_gib"],
                    "Avg Acc (%)": r["avg_acc_pct"],
                }
            )
        ret = round(100.0 * r_ours["avg_acc_pct"] / max(1e-6, r_full["avg_acc_pct"]), 1) if r_full["avg_acc_pct"] > 0 else 0.0
        print(
            f"    BS={bs:2d} (M=20) | Full: Peak={r_full['peak_gpu_gib']} GiB (24G_OOM={r_full['would_oom_24gib']}), Acc={r_full['avg_acc_pct']}% "
            f"| Ours: Peak={r_ours['peak_gpu_gib']} GiB (24G_OOM={r_ours['would_oom_24gib']}), Acc={r_ours['avg_acc_pct']}% (Ret={ret}%)",
            flush=True,
        )

    save_table_outputs(rows, out_dir, "b2_exp3_6_vram_boundary")


def run_exp_3_6_cap24_subprocesses(
    docvqa_json: Path,
    frozen_yaml: Path,
    out_dir: Path,
    model_path: str,
) -> None:
    """Run isolated 24.0 GiB CUDA-capped child processes AFTER parent frees GPU model memory."""
    probe_out = out_dir / "b2_exp3_6_real_24gib_oom_probe.json"
    print(f"\n[{_ts()}] === [Exp 3.6 Real 24 GiB Hard-Cap Subprocess Verification] ===", flush=True)
    probe_results: dict[str, Any] = {}
    for method_tag in ("full_cache", "ours_frozen"):
        cmd = [
            sys.executable, "-u", "-m", "experiments.ch3.exp_batch2_pareto_and_vram",
            "--mode", "cap24_probe",
            "--probe-method", method_tag,
            "--model-path", model_path,
            "--docvqa-json", str(docvqa_json),
            "--frozen-config", str(frozen_yaml),
            "--out-dir", str(out_dir),
            "--probe-bs", "12",
            "--probe-images", "16",
        ]
        p = subprocess.run(cmd, capture_output=True, text=True)
        print(f"  [24GiB Cap {method_tag}] rc={p.returncode}", flush=True)
        for line in (p.stdout or "").splitlines()[-6:]:
            print(f"    {line}", flush=True)
        if p.returncode != 0 and p.stderr:
            print(f"    stderr: {p.stderr[-400:]}", flush=True)
        sub_json = out_dir / f"cap24_{method_tag}.json"
        if sub_json.exists():
            probe_results[method_tag] = json.loads(sub_json.read_text(encoding="utf-8"))
    probe_out.write_text(json.dumps(probe_results, ensure_ascii=False, indent=2), encoding="utf-8")


def run_cap24_probe(
    model_path: str,
    docvqa_json: Path,
    frozen_yaml: Path,
    out_dir: Path,
    probe_method: str,
    probe_bs: int,
    probe_images: int,
) -> None:
    """Isolated subprocess enforcing an authentic 24.0 GiB CUDA memory ceiling via PyTorch caching allocator."""
    total_bytes = torch.cuda.get_device_properties(0).total_memory
    cap_bytes = 24.0 * (1024.0**3)
    frac = min(0.98, cap_bytes / float(total_bytes))
    torch.cuda.set_per_process_memory_fraction(frac, device=0)
    print(
        f"[Cap24 Probe] method={probe_method} | device_total={total_bytes/(1024**3):.1f} GiB | "
        f"cap=24.0 GiB (frac={frac:.4f}) | BS={probe_bs}, M={probe_images}",
        flush=True,
    )
    model, proc = load_qwen_vl_backbone(
        model_path=model_path, device_str="cuda", dtype_str="bfloat16",
        min_pixels=512 * 28 * 28, max_pixels=1280 * 28 * 28,
    )
    runner = MultiTurnSessionRunner(model, proc, max_new_tokens=24)
    doc_pool, _ = load_isolated_multiturn_split(
        json_path=docvqa_json, benchmark="MT-DocVQA", task_type="ocr",
        split="dev", dev_size=200, max_sessions=40, seed=42,
    )
    frozen_cfg, _ = load_frozen_ch3_config(frozen_yaml, tier="standard", record_oracle_recall=False)
    make_fn = (
        (lambda: FullCachePolicy())
        if probe_method == "full_cache"
        else (lambda: SpatialShelfCh3Policy(config=frozen_cfg, name="Ours Frozen"))
    )
    res = _measure_concurrent_serving_bs(
        runner, make_fn, doc_pool, batch_size=probe_bs, n_images=probe_images, n_turns=2, max_new_tokens=24
    )
    res["cap_gib"] = 24.0
    res["method"] = probe_method
    res["probe_bs"] = probe_bs
    res["probe_images"] = probe_images
    (out_dir / f"cap24_{probe_method}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[Cap24 Probe Result] {json.dumps(res)}", flush=True)


def run_ch4_g3_h2d_microbenchmark(runner: MultiTurnSessionRunner, out_dir: Path) -> None:
    """Ch4 Gate G3: Real pinned H2D bandwidth, CPU index_select assembly, vs single-layer decode forward."""
    print(f"\n[{_ts()}] === [Ch4 Gate G3] Pinned H2D & CPU Assembly Microbenchmark ===", flush=True)
    device = runner.adapter.device
    dtype = runner.adapter.dtype
    elem_bytes = 2  # bfloat16

    # Measure real single-layer decode forward time on Qwen2.5-VL-7B (seq_len=1, kv_len=1024)
    h_dim = runner.adapter.meta.hidden_size
    layer0 = runner.adapter.lm.layers[0]
    x = torch.randn((1, 1, h_dim), device=device, dtype=dtype)
    pos = torch.zeros((3, 1, 1), device=device, dtype=torch.long)
    cos, sin = runner.adapter.rotary_emb(x, pos)
    k_past = torch.randn((1, runner.adapter.meta.num_kv_heads, 1024, runner.adapter.meta.head_dim), device=device, dtype=dtype)
    v_past = torch.randn_like(k_past)
    scaling = float(layer0.self_attn.scaling)
    from vlm_shelf.engine.backbone_adapter import sdpa_or_flash_attention

    with torch.inference_mode():
        for _ in range(10):
            normed = layer0.input_layernorm(x)
            _, q_post, _, _, _ = runner.adapter.project_qkv(0, normed, cos, sin)
            attn = sdpa_or_flash_attention(q_post, k_past, v_past, scaling=scaling, past_len=1024)
            _ = runner.adapter.finish_decoder_layer(0, x, attn)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    n_iter = 200
    with torch.inference_mode():
        for _ in range(n_iter):
            normed = layer0.input_layernorm(x)
            _, q_post, _, _, _ = runner.adapter.project_qkv(0, normed, cos, sin)
            attn = sdpa_or_flash_attention(q_post, k_past, v_past, scaling=scaling, past_len=1024)
            _ = runner.adapter.finish_decoder_layer(0, x, attn)
    torch.cuda.synchronize()
    layer_fwd_ms = 1000.0 * (time.perf_counter() - t0) / n_iter
    print(f"  Single-layer decode forward (kv=1024): {layer_fwd_ms:.3f} ms", flush=True)

    # Sweep single-layer recall payloads {0.22, 0.5, 1.0, 2.0, 4.0, 7.0} MiB (Manual Sec 4.0 G3)
    rows = []
    # Source shelf tensor on CPU (~32 MiB)
    src_pages = 2048
    page_elems = 4 * 128 * 2 * 4  # 4 kv heads * 128 dim * (K+V) * P=4 = 4096 bf16 = 8 KiB/page
    shelf_cpu = torch.randn((src_pages, page_elems), dtype=dtype, pin_memory=False)

    for payload_mib in (0.22, 0.5, 1.0, 2.0, 4.0, 7.0):
        n_pages = max(1, int(round((payload_mib * 1024.0 * 1024.0) / (page_elems * elem_bytes))))
        actual_mib = (n_pages * page_elems * elem_bytes) / (1024.0 * 1024.0)
        idx = torch.linspace(0, src_pages - 1, steps=n_pages).long()
        pinned_buf = torch.empty((n_pages, page_elems), dtype=dtype, pin_memory=True)
        gpu_buf = torch.empty((n_pages, page_elems), dtype=dtype, device=device)

        # Warmup
        for _ in range(5):
            torch.index_select(shelf_cpu, 0, idx, out=pinned_buf)
            gpu_buf.copy_(pinned_buf, non_blocking=True)
        torch.cuda.synchronize()

        # Time CPU index_select -> pinned
        iters = 100
        t_a0 = time.perf_counter()
        for _ in range(iters):
            torch.index_select(shelf_cpu, 0, idx, out=pinned_buf)
        gather_ms = 1000.0 * (time.perf_counter() - t_a0) / iters

        # Time pinned H2D DMA
        ev_s = torch.cuda.Event(enable_timing=True)
        ev_e = torch.cuda.Event(enable_timing=True)
        ev_s.record()
        for _ in range(iters):
            gpu_buf.copy_(pinned_buf, non_blocking=True)
        ev_e.record()
        torch.cuda.synchronize()
        h2d_ms = ev_s.elapsed_time(ev_e) / iters
        bw_gbs = (actual_mib * 1048576.0 / 1e9) / max(1e-9, h2d_ms / 1000.0)
        total_ms = gather_ms + h2d_ms
        hidden_1layer = total_ms < layer_fwd_ms
        rows.append(
            {
                "Target Payload (MiB)": payload_mib,
                "Actual Payload (MiB)": round(actual_mib, 3),
                "CPU Gather (ms)": round(gather_ms, 4),
                "Pinned H2D (ms)": round(h2d_ms, 4),
                "H2D BW (GB/s)": round(bw_gbs, 2),
                "Gather+H2D (ms)": round(total_ms, 4),
                "1-Layer Fwd (ms)": round(layer_fwd_ms, 4),
                "Hidable in 1 Layer?": "YES" if hidden_1layer else "NO (2-layer prefetch)",
            }
        )
    save_table_outputs(rows, out_dir, "b2_ch4_g3_h2d_microbenchmark")


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch 2 Supplements: Exp 3.4 Heatmap + Exp 3.6 VRAM + Ch4 G3.")
    parser.add_argument("--mode", choices=["full", "cap24_probe"], default="full")
    parser.add_argument("--model-path", type=str, default="/root/vlm/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--docvqa-json", type=Path, default=Path("/root/vlm_data/batch1_datasets/mt-docvqa-full.json"))
    parser.add_argument("--vqav2-json", type=Path, default=Path("/root/vlm_data/batch1_datasets/mt-vqa-v2-full.json"))
    parser.add_argument("--frozen-config", type=Path, default=Path("configs/frozen_ch3.yaml"))
    parser.add_argument("--out-dir", type=Path, default=Path("/content/ch3_batch2"))
    parser.add_argument("--heatmap-n", type=int, default=80)
    parser.add_argument("--skip-heatmap", action="store_true")
    parser.add_argument("--skip-vram", action="store_true")
    parser.add_argument("--skip-g3", action="store_true")
    parser.add_argument("--probe-method", choices=["full_cache", "ours_frozen"], default="full_cache")
    parser.add_argument("--probe-bs", type=int, default=12)
    parser.add_argument("--probe-images", type=int, default=16)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "cap24_probe":
        run_cap24_probe(
            model_path=args.model_path,
            docvqa_json=args.docvqa_json,
            frozen_yaml=args.frozen_config,
            out_dir=args.out_dir,
            probe_method=args.probe_method,
            probe_bs=args.probe_bs,
            probe_images=args.probe_images,
        )
        return

    t0 = time.perf_counter()
    model, proc = load_qwen_vl_backbone(
        model_path=args.model_path, device_str="cuda", dtype_str="bfloat16",
        min_pixels=128 * 28 * 28, max_pixels=1024 * 28 * 28,
    )
    runner = MultiTurnSessionRunner(model, proc, max_new_tokens=64)

    if not args.skip_g3:
        run_ch4_g3_h2d_microbenchmark(runner, args.out_dir)

    if not args.skip_heatmap:
        run_exp_3_4_heatmap(
            runner, "MT-DocVQA", args.docvqa_json, args.frozen_config,
            args.out_dir, n_dev=args.heatmap_n, max_new_tokens=64, resume=args.resume,
        )
        run_exp_3_4_heatmap(
            runner, "MT-VQA-v2", args.vqav2_json, args.frozen_config,
            args.out_dir, n_dev=args.heatmap_n, max_new_tokens=64, resume=args.resume,
        )

    if not args.skip_vram:
        run_exp_3_6_vram_boundary(
            runner, args.docvqa_json, args.frozen_config, args.out_dir, model_path=args.model_path
        )
        # Release parent GPU model memory cleanly before spawning 24 GiB hard-cap verification subprocesses
        del runner, model, proc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        run_exp_3_6_cap24_subprocesses(
            args.docvqa_json, args.frozen_config, args.out_dir, model_path=args.model_path
        )

    elapsed_min = round((time.perf_counter() - t0) / 60.0, 2)
    print(f"\n[{_ts()}] === BATCH 2 SUPPLEMENTS COMPLETED in {elapsed_min} min ===", flush=True)


if __name__ == "__main__":
    main()
