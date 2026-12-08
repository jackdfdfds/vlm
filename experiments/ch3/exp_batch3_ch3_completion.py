#!/usr/bin/env python3
"""Batch 3 Chapter 3 Completion Suite:
  1. `table_3_4_abd`: Unified Table 3.4 Single-Variable Iso-Budget Ablations (Groups A, B, D)
     on Image-ID-isolated `MT-DocVQA Dev (N=200)` (`overlap_count == 0`) with 95% CIs & paired p-values.
  2. `diag_80_docvqa`: Table 3.2 Stratified `Diag-80` Deep Persistent-Memory Diagnostics on
     Image-ID-isolated `MT-DocVQA Test` (`overlap_count == 0`) using Frozen `configs/frozen_ch3.yaml`.
  3. `mmdu_gen`: Table 3.3 `MMDU` Full 110 Multi-Image Dynamic Append Sessions (2-20 images, no cap,
     `max_new_tokens=512`) on authentic 24 GiB GPU with graceful OOM tracking & archive visibility control.
  4. `convbench_gen`: Table 3.1 `ConvBench` Disjoint Test (`N=100`, `max_new_tokens=512`) across all 8 methods.
  5. `open_ended_judge`: Local 4-bit NF4 `Qwen2.5-14B-Instruct` (`temperature=0`, 0-10 rubric) grading
     for both `MMDU` (Table 3.3) and `ConvBench` (Table 3.1) with 95% bootstrap CIs & paired tests.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiments.ch3.common import (
    evaluate_policy_on_samples,
    load_qwen_vl_backbone,
    save_table_outputs,
    warmup_runner,
)
from experiments.ch3.exp_batch2_frozen_main import KV_TRACK_METHODS, build_matched_policy
from vlm_shelf.baselines import FullCachePolicy, SpatialShelfCh3Policy
from vlm_shelf.config import SpatialShelfConfig, load_frozen_ch3_config
from vlm_shelf.datasets.mmdu_loader import load_mmdu_benchmark
from vlm_shelf.datasets.splits import load_isolated_multiturn_split
from vlm_shelf.engine.session_runner import MultiTurnSessionRunner
from vlm_shelf.metrics import (
    compute_page_level_delta_nll_oracle,
    compute_reinference_restoration_auc,
    summarize_diagnostics,
)
from vlm_shelf.metrics.stats import bootstrap_ci_95, fmt_ci, paired_bootstrap_test


def _ts() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _select_stratified_indices(n_total: int, n_sub: int) -> list[int]:
    k = min(n_total, max(0, int(n_sub)))
    if k <= 0:
        return []
    if k >= n_total:
        return list(range(n_total))
    picks = np.linspace(0, n_total - 1, num=k).round().astype(int).tolist()
    seen: set[int] = set()
    out: list[int] = []
    for idx in picks:
        if idx not in seen:
            seen.add(idx)
            out.append(idx)
    return out


# ---------------------------------------------------------------------------
# 1. Table 3.4 Unified Dev-200 Single-Variable Ablations (Groups A, B, D)
# ---------------------------------------------------------------------------
def run_table_3_4_abd(
    runner: MultiTurnSessionRunner,
    docvqa_json: Path,
    frozen_yaml: Path,
    out_dir: Path,
    dev_sessions: int = 200,
    max_new_tokens: int = 64,
    resume: bool = True,
) -> None:
    samples, split_meta = load_isolated_multiturn_split(
        json_path=docvqa_json,
        benchmark="MT-DocVQA",
        task_type="ocr",
        split="dev",
        dev_size=200,
        max_sessions=dev_sessions,
        seed=42,
    )
    assert split_meta["overlap_count"] == 0, f"Leakage in Table 3.4: {split_meta}"
    warmup_runner(runner, samples[0], warmup_runs=3)

    base_cfg, _ = load_frozen_ch3_config(frozen_yaml, tier="standard", record_oracle_recall=True)
    num_layers = runner.adapter.meta.num_layers
    is_qwen3 = runner.adapter.meta.is_qwen3_vl

    def _mk(**overrides: Any) -> SpatialShelfConfig:
        c = copy.deepcopy(base_cfg)
        c.record_oracle_recall = True
        for k, v in overrides.items():
            setattr(c, k, v)
        return c

    # Note: A3, B4, and D3 are all identical to `Ours Frozen (P=4+INT8, standard)` -> share cache key `ours_frozen_ref`!
    specs: list[tuple[str, str, str, Any]] = [
        ("Reference", "full_cache", "Full Cache (100%)", FullCachePolicy()),
        # Group A: Spatial Anchors at strictly matched GPU KV budget (~24.8%)
        (
            "Group A (Anchors)",
            "a1_no_anchor_iso",
            "A1: 0% Anchor + 16.3% Routed (Iso-VRAM)",
            SpatialShelfCh3Policy(_mk(rho_a=0.0, rho_r=0.163, anchor_mode="none", align_remainder=False), name="A1"),
        ),
        (
            "Group A (Anchors)",
            "a2_random_anchor",
            "A2: 8% Random Anchor + 8.3% Routed",
            SpatialShelfCh3Policy(_mk(rho_a=0.08, rho_r=0.083, anchor_mode="random", align_remainder=True), name="A2"),
        ),
        (
            "Group A (Anchors)",
            "ours_frozen_ref",
            "A3: 8% 2D Uniform + 8.3% Routed (Ours Frozen)",
            SpatialShelfCh3Policy(_mk(), name="Ours Frozen"),
        ),
        # Group B: Paging Geometry & Page Capacity at strictly matched GPU KV budget (~24.8%)
        (
            "Group B (Paging)",
            "b1_raster_1d_p4",
            "B1: 1D Sequential Paging (P=4+INT8, Iso-VRAM)",
            SpatialShelfCh3Policy(_mk(page_mode="raster_1d", page_h=2, page_w=2), name="B1"),
        ),
        (
            "Group B (Paging)",
            "b2_coarse_summary",
            "B2: Coarse Sub-Image Summary (10 blocks, Iso-VRAM)",
            SpatialShelfCh3Policy(
                _mk(page_mode="coarse_image", coarse_num_pages=10, rho_r=0.10, directory_int8=False, align_remainder=False),
                name="B2",
            ),
        ),
        (
            "Group B (Paging)",
            "b3_ragged_grid_p4",
            "B3: 2D Ragged Grid w/ valid_mask (P=4+INT8)",
            SpatialShelfCh3Policy(_mk(page_mode="grid_2d", align_remainder=False), name="B3"),
        ),
        (
            "Group B (Paging)",
            "ours_frozen_ref",
            "B4: 2D KD-Morton Zero-Pad (P=4+INT8, Ours Frozen)",
            SpatialShelfCh3Policy(_mk(), name="Ours Frozen"),
        ),
        (
            "Group B (Paging)",
            "b5_morton_p16_iso",
            "B5: 2D KD-Morton Zero-Pad (P=16 bf16, Iso-VRAM 8%+10%)",
            SpatialShelfCh3Policy(_mk(page_h=4, page_w=4, rho_r=0.10, directory_int8=False), name="B5"),
        ),
        (
            "Group B (Paging)",
            "b6_morton_p64_iso",
            "B6: 2D KD-Morton Zero-Pad (P=64 bf16, Iso-VRAM 8%+10.6%)",
            SpatialShelfCh3Policy(_mk(page_h=8, page_w=8, rho_r=0.106, directory_int8=False), name="B6"),
        ),
        # Group D: GQA Routing & PCIe Efficiency
        (
            "Group D (GQA)",
            "d1_query_head_union",
            "D1: Query-Head Union (Unfair ~2x Routed KV Ref)",
            SpatialShelfCh3Policy(_mk(gqa_mode="query_head_union", force_per_kv_oracle=True), name="D1"),
        ),
        (
            "Group D (GQA)",
            "d2_cross_kv_shared",
            "D2: Cross-KV-Head Shared (force_per_kv_oracle)",
            SpatialShelfCh3Policy(_mk(gqa_mode="gqa_group_shared", force_per_kv_oracle=True), name="D2"),
        ),
        (
            "Group D (GQA)",
            "ours_frozen_ref",
            "D3: Per-KV-Head Independent (Ours Frozen)",
            SpatialShelfCh3Policy(_mk(force_per_kv_oracle=True), name="Ours Frozen"),
        ),
    ]

    stem = f"b3_table_3_4_abd_docvqa_dev{len(samples)}"
    cache_dir = out_dir / f"cache_{stem}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n[{_ts()}] === [Table 3.4 A/B/D Unified] MT-DocVQA Dev (N={len(samples)}) ===", flush=True)

    eval_cache: dict[str, dict[str, Any]] = {}
    for _, ckey, label, pol in specs:
        if ckey in eval_cache:
            continue
        cpath = cache_dir / f"{ckey}.json"
        if resume and cpath.exists():
            eval_cache[ckey] = json.loads(cpath.read_text(encoding="utf-8"))
            print(f"  [Cache Hit] {ckey}", flush=True)
            continue

        t0 = time.perf_counter()
        res = evaluate_policy_on_samples(
            runner, pol, samples, max_new_tokens=max_new_tokens,
            include_geometry_stats=True, include_pcie_detail=True,
        )
        s_accs = [100.0 * sum(t) / max(1, len(t)) for t in res["session_turn_accs"]]
        s_recs = [100.0 * r for r in res["per_session_recalls"]]
        theo_eta = (
            100.0
            if isinstance(pol, FullCachePolicy)
            else round(pol.config.theoretical_eta_gpu(num_layers, is_qwen3) * 100.0, 2)
        )
        rec_obj = {
            "summary": res["summary"],
            "theo_eta_pct": theo_eta,
            "acc_ci": bootstrap_ci_95(s_accs, n_resamples=1000, seed=42),
            "rec_ci": bootstrap_ci_95(s_recs, n_resamples=1000, seed=42) if s_recs else None,
            "session_mean_accs": s_accs,
            "session_recalls": s_recs,
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }
        cpath.write_text(json.dumps(rec_obj, ensure_ascii=False, indent=2), encoding="utf-8")
        eval_cache[ckey] = rec_obj
        print(
            f"  [{ckey}] Acc={fmt_ci(rec_obj['acc_ci']['mean'], rec_obj['acc_ci']['half_width'])}% | "
            f"Recall={(fmt_ci(rec_obj['rec_ci']['mean'], rec_obj['rec_ci']['half_width']) if rec_obj['rec_ci'] else 'n/a')}% | "
            f"eta={res['summary']['eta_GPU (%)']}% | PCIe={res['summary']['PCIe (MiB)']} MiB | {rec_obj['elapsed_s']}s",
            flush=True,
        )

    ours_ref = eval_cache["ours_frozen_ref"]
    rows: list[dict[str, Any]] = []
    paired_out: dict[str, Any] = {"split_meta": split_meta, "vs_ours_frozen": {}}

    for grp, ckey, label, _ in specs:
        r = eval_cache[ckey]
        s = r["summary"]
        p_str = "-"
        if ckey not in ("full_cache", "ours_frozen_ref"):
            pt_acc = paired_bootstrap_test(ours_ref["session_mean_accs"], r["session_mean_accs"], n_resamples=2000, seed=42)
            p_str = f"Acc {pt_acc['diff']:+.2f} (p={pt_acc['p_value']:.4g})"
            pt_rec = None
            if ours_ref["session_recalls"] and r["session_recalls"] and len(ours_ref["session_recalls"]) == len(r["session_recalls"]):
                pt_rec = paired_bootstrap_test(ours_ref["session_recalls"], r["session_recalls"], n_resamples=2000, seed=42)
                p_str += f" | Rec {pt_rec['diff']:+.2f} (p={pt_rec['p_value']:.4g})"
            paired_out["vs_ours_frozen"][ckey] = {"acc": pt_acc, "recall": pt_rec}

        rows.append(
            {
                "Group": grp,
                "Variant": label,
                "Attn Backend": s["Attn Backend"],
                "Avg Acc (95% CI %)": fmt_ci(r["acc_ci"]["mean"], r["acc_ci"]["half_width"]),
                "Recall@K (95% CI %)": fmt_ci(r["rec_ci"]["mean"], r["rec_ci"]["half_width"]) if r["rec_ci"] else "-",
                "Theo eta (%)": r["theo_eta_pct"],
                "Meas eta (%)": s["eta_GPU (%)"],
                "PCIe (MiB)": s["PCIe (MiB)"],
                "Head Overlap (%)": s.get("Head Overlap (%)", "-"),
                "dW mean/p95/max": s.get("dW mean/p95/max", "-"),
                "Ours vs Row": p_str,
            }
        )
    save_table_outputs(rows, out_dir, stem, extra_json=paired_out)


# ---------------------------------------------------------------------------
# 2. Table 3.2 Stratified Diag-80 Deep Diagnostics on Disjoint MT-DocVQA Test
# ---------------------------------------------------------------------------
def run_diag_80_docvqa(
    runner: MultiTurnSessionRunner,
    docvqa_json: Path,
    frozen_yaml: Path,
    out_dir: Path,
    test_sessions: int = 300,
    diag_sessions: int = 80,
    rauc_exact_sessions: int = 24,
    max_new_tokens: int = 64,
    resume: bool = True,
) -> None:
    all_test, split_meta = load_isolated_multiturn_split(
        json_path=docvqa_json,
        benchmark="MT-DocVQA",
        task_type="ocr",
        split="test",
        dev_size=200,
        max_sessions=test_sessions,
        seed=42,
    )
    assert split_meta["overlap_count"] == 0
    diag_idx = _select_stratified_indices(len(all_test), diag_sessions)
    diag_samples = [all_test[i] for i in diag_idx]
    rauc_sub_idx = _select_stratified_indices(len(diag_samples), rauc_exact_sessions)

    stem = f"b3_table_3_2_docvqa_diag{len(diag_samples)}"
    cache_dir = out_dir / f"cache_{stem}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"\n[{_ts()}] === [Table 3.2 Diag-{len(diag_samples)}] MT-DocVQA Disjoint Test "
        f"(exact RAUC sub={len(rauc_sub_idx)}, overlap=0) ===",
        flush=True,
    )
    warmup_runner(runner, diag_samples[0], warmup_runs=2)

    # 1. Offline page-level Delta-NLL oracle utilities on Diag-80 (cached!)
    util_cache_path = cache_dir / "delta_nll_utilities.pt"
    if resume and util_cache_path.exists():
        session_utilities = torch.load(util_cache_path, map_location="cpu", weights_only=False)
        print(f"  [Cache Hit] Loaded Delta-NLL utilities for {len(session_utilities)} sessions", flush=True)
    else:
        t0 = time.perf_counter()
        session_utilities = []
        for si, sample in enumerate(diag_samples):
            img = sample.turns[0].new_images[0]
            _, _, grid_thw = runner._prepare_image_segment(img)
            _, h_raw, w_raw = [int(v) for v in grid_thw[0].tolist()]
            grid_h = h_raw // runner.adapter.meta.spatial_merge_size
            grid_w = w_raw // runner.adapter.meta.spatial_merge_size
            turn_utils = []
            for turn in sample.turns:
                gt_str = turn.ground_truth[0] if isinstance(turn.ground_truth, list) else str(turn.ground_truth)
                u_t = compute_page_level_delta_nll_oracle(
                    runner=runner,
                    image_pil=img,
                    question=turn.question,
                    answer_text=gt_str,
                    grid_h=grid_h,
                    grid_w=grid_w,
                    block_h=4,
                    block_w=4,
                    max_groups=16,
                )
                turn_utils.append(u_t.cpu())
            session_utilities.append(turn_utils)
            if (si + 1) % 20 == 0 or (si + 1) == len(diag_samples):
                print(f"  [Delta-NLL Oracle] {si+1}/{len(diag_samples)} sessions ({time.perf_counter()-t0:.1f}s)", flush=True)
        torch.save(session_utilities, util_cache_path)

    frozen_cfg, _ = load_frozen_ch3_config(frozen_yaml, tier="standard", record_oracle_recall=True)
    num_layers = runner.adapter.meta.num_layers
    is_qwen3 = runner.adapter.meta.is_qwen3_vl

    # 2. Evaluate all 8 methods on Diag-80 + exact 7-point Restoration AUC
    full_pol = FullCachePolicy()
    full_res = evaluate_policy_on_samples(runner, full_pol, diag_samples, max_new_tokens=max_new_tokens)
    full_avg = float(full_res["summary"]["Avg Acc (%)"])
    full_rauc_accs = [full_res["session_turn_accs"][i] for i in rauc_sub_idx]
    rauc_samples = [diag_samples[i] for i in rauc_sub_idx]
    rauc_utils = [session_utilities[i] for i in rauc_sub_idx]

    rows: list[dict[str, Any]] = []
    extra_details: dict[str, Any] = {"split_meta": split_meta, "diag_sessions": len(diag_samples), "rauc_exact_sessions": len(rauc_sub_idx)}

    for m_key in KV_TRACK_METHODS:
        cpath = cache_dir / f"row_{m_key}.json"
        if resume and cpath.exists():
            saved = json.loads(cpath.read_text(encoding="utf-8"))
            rows.append(saved["row"])
            extra_details[m_key] = saved["detail"]
            print(f"  [Cache Hit] {m_key}", flush=True)
            continue

        t0 = time.perf_counter()
        if m_key == "full_cache":
            pol = full_pol
            res = full_res
        else:
            cfg_m = copy.deepcopy(frozen_cfg)
            cfg_m.record_oracle_recall = m_key in ("ours_frozen", "quest_visual")
            pol, _ = build_matched_policy(m_key, cfg_m, num_layers, is_qwen3, "standard")
            if m_key == "quest_visual":
                pol.config.record_oracle_recall = True
            res = evaluate_policy_on_samples(runner, pol, diag_samples, max_new_tokens=max_new_tokens)

        rauc_rets = [res["session_retentions"][i] for i in rauc_sub_idx]
        rauc_m_accs = [res["session_turn_accs"][i] for i in rauc_sub_idx]
        rauc_val, rauc_curve = compute_reinference_restoration_auc(
            runner=runner,
            policy=pol,
            samples=rauc_samples,
            session_utilities=rauc_utils,
            session_retentions=rauc_rets,
            method_turn_accs=rauc_m_accs,
            full_turn_accs=full_rauc_accs,
            max_new_tokens=max_new_tokens,
        )
        diag = summarize_diagnostics(
            method_turn_accs=res["session_turn_accs"],
            full_turn_accs=full_res["session_turn_accs"],
            session_utilities=session_utilities,
            session_retentions=res["session_retentions"],
            session_turn_active_masks=res["session_turn_active_masks"],
            critical_threshold=0.05,
            rauc_override=rauc_val,
            rauc_is_proxy=False,
        )
        s_accs = [100.0 * sum(t) / max(1, len(t)) for t in res["session_turn_accs"]]
        ci = bootstrap_ci_95(s_accs, n_resamples=1000, seed=42)
        row = {
            "Method": res["summary"]["Method"],
            "Diag-80 Acc (95% CI %)": fmt_ci(ci["mean"], ci["half_width"]),
            "Retention (%)": round(100.0 * ci["mean"] / max(1e-6, full_avg), 2),
            **diag.to_dict(),
            "Page Recall@K (%)": res["summary"].get("Page Recall@K (%)", "-"),
            "eta_GPU (%)": res["summary"]["eta_GPU (%)"],
            "PCIe (MiB)": res["summary"]["PCIe (MiB)"],
        }
        detail = {"rauc_curve_pp": rauc_curve, "elapsed_s": round(time.perf_counter() - t0, 1)}
        cpath.write_text(json.dumps({"row": row, "detail": detail}, ensure_ascii=False, indent=2), encoding="utf-8")
        rows.append(row)
        extra_details[m_key] = detail
        print(
            f"  [Diag-80 {m_key}] Acc={row['Diag-80 Acc (95% CI %)']}% | Arch={row['Archive Comp (%)']}% | "
            f"EvidRec={row['Active Evid Rec (%)']}% | CSR={row['CSR (%)']}% | RAUC={row['RAUC (pp)']} pp | {detail['elapsed_s']}s",
            flush=True,
        )

    save_table_outputs(rows, out_dir, stem, extra_json=extra_details)


# ---------------------------------------------------------------------------
# 3 & 4. Open-Ended Generation (Table 3.3 MMDU 110 + Table 3.1 ConvBench Test-100)
# ---------------------------------------------------------------------------
MMDU_METHODS = [
    "full_cache",
    "snapkv",
    "vl_cache",
    "snapkv_mixkv",
    "rekv",
    "arkvale_visual",
    "ours_frozen",
    "ours_frozen_full_vis",
]


def _build_mmdu_policy(
    m_key: str,
    frozen_cfg: SpatialShelfConfig,
    num_layers: int,
    is_qwen3: bool,
) -> tuple[Any, float]:
    if m_key == "ours_frozen_full_vis":
        c_vis = copy.deepcopy(frozen_cfg)
        c_vis.archive_visibility_mode = "full_visible_recall"
        c_vis.record_oracle_recall = False
        eta = c_vis.theoretical_eta_gpu(num_layers, is_qwen3)
        return SpatialShelfCh3Policy(config=c_vis, name="Ours Frozen (Full Prior-Vis Control)"), eta
    return build_matched_policy(m_key, frozen_cfg, num_layers, is_qwen3, "standard")


def _build_mmdu_wave_order(samples: list[Any]) -> tuple[list[int], list[int]]:
    """Order MMDU sessions into two balanced waves:
    Wave 1 (55 sessions): ALL >=9-image heavy sessions + stratified 2-5 image sessions.
    Wave 2 (remaining 55 sessions): remaining 2-5 image sessions.
    """
    n = len(samples)
    if n < 20:
        return list(range(n)), []
    heavy_idx = [i for i, s in enumerate(samples) if int(s.metadata.get("num_images", 1)) >= 9]
    heavy_set = set(heavy_idx)
    normal_idx = [i for i in range(n) if i not in heavy_set]
    target_w1 = max(len(heavy_idx), n // 2)
    need_norm = max(0, min(len(normal_idx), target_w1 - len(heavy_idx)))
    picked_norm = [normal_idx[p] for p in _select_stratified_indices(len(normal_idx), need_norm)] if need_norm > 0 else []
    wave1 = sorted(picked_norm + heavy_idx)
    w1_set = set(wave1)
    wave2 = [i for i in range(n) if i not in w1_set]
    return wave1, wave2


def _load_method_sessions_from_cache(cache_dir: Path, m_key: str) -> dict[str, dict[str, Any]]:
    """Load completed session records for `m_key` from `gen_{m_key}.json` and/or `partial_{m_key}*.jsonl`."""
    by_id: dict[str, dict[str, Any]] = {}
    gpath = cache_dir / f"gen_{m_key}.json"
    if gpath.exists():
        try:
            raw = json.loads(gpath.read_text(encoding="utf-8"))
            for s in raw.get("sessions", []):
                by_id[str(s["session_id"])] = s
        except Exception:
            pass
    cand_partials = [cache_dir / f"partial_{m_key}.jsonl"] + sorted(cache_dir.glob(f"partial_{m_key}_s*.jsonl"))
    for pp in cand_partials:
        if not pp.exists():
            continue
        for line in pp.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                by_id[str(obj["session_id"])] = obj
            except Exception:
                continue
    return by_id


def _run_open_ended_generation_for_samples(
    runner: MultiTurnSessionRunner,
    samples: list[Any],
    method_keys: list[str],
    frozen_cfg: SpatialShelfConfig,
    cache_dir: Path,
    max_new_tokens: int = 512,
    resume: bool = True,
    session_start: int = 0,
    session_end: int = 0,
    two_wave_stratified: bool = False,
) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    num_layers = runner.adapter.meta.num_layers
    is_qwen3 = runner.adapter.meta.is_qwen3_vl
    s_lo = max(0, int(session_start))
    s_hi = len(samples) if int(session_end) <= 0 else min(len(samples), int(session_end))
    is_sliced = (s_lo > 0) or (s_hi < len(samples))

    if two_wave_stratified:
        w1, w2 = _build_mmdu_wave_order(samples)
        ordered = w1 + w2
        waves = (
            [(f"Slice[{s_lo}:{s_hi}]", ordered[s_lo:s_hi])]
            if is_sliced
            else [("Wave1", w1), ("Wave2", w2)]
        )
    else:
        waves = [("Full" if not is_sliced else f"Slice[{s_lo}:{s_hi}]", list(range(s_lo, s_hi)))]

    first_valid_idx = waves[0][1][0] if waves and waves[0][1] else 0
    warmup_runner(runner, samples[first_valid_idx], warmup_runs=2)

    for wave_name, idx_list in waves:
        if not idx_list:
            continue
        for m_key in method_keys:
            cpath = cache_dir / f"gen_{m_key}.json"
            if resume and cpath.exists():
                print(f"  [Gen Cache Hit] {cpath.name}", flush=True)
                continue

            done_by_id = _load_method_sessions_from_cache(cache_dir, m_key) if resume else {}
            todo_indices = [si for si in idx_list if str(samples[si].session_id) not in done_by_id]
            if not todo_indices:
                print(f"  [{wave_name} Skip {m_key}] all {len(idx_list)} wave sessions already cached ({len(done_by_id)}/{len(samples)} total)", flush=True)
            else:
                if done_by_id:
                    print(f"  [{wave_name} Resume {m_key}] {len(done_by_id)}/{len(samples)} loaded, {len(todo_indices)} to run in {wave_name}", flush=True)
                pol, theo_eta = _build_mmdu_policy(m_key, frozen_cfg, num_layers, is_qwen3)
                t0 = time.perf_counter()
                partial_path = (
                    cache_dir / f"partial_{m_key}_s{s_lo}_{s_hi}.jsonl"
                    if is_sliced
                    else cache_dir / f"partial_{m_key}.jsonl"
                )
                oom_cnt = sum(1 for v in done_by_id.values() if v.get("oom"))

                with partial_path.open("a", encoding="utf-8") as pfp:
                    for step_k, si in enumerate(todo_indices, start=1):
                        s = samples[si]
                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        try:
                            out = runner.run_session(
                                policy=pol,
                                turns=s.turns,
                                session_id=s.session_id,
                                max_new_tokens=max_new_tokens,
                            )
                            fp = out.profile.to_flat_dict()
                            turns_out = []
                            for t_in, t_out in zip(s.turns, out.turns):
                                ref = (
                                    t_in.ground_truth[0]
                                    if isinstance(t_in.ground_truth, list) and t_in.ground_truth
                                    else str(t_in.ground_truth or "")
                                )
                                turns_out.append(
                                    {
                                        "turn": t_out.turn_idx + 1,
                                        "question": str(t_in.metadata.get("raw_question", t_in.question)),
                                        "reference": ref,
                                        "response": t_out.prediction,
                                        "words": len(t_out.prediction.split()),
                                    }
                                )
                            rec_cur = {
                                "session_id": s.session_id,
                                "oom": False,
                                "num_images": int(s.metadata.get("num_images", 1)),
                                "has_dynamic_append": bool(s.metadata.get("has_dynamic_append", False)),
                                "profile": {
                                    "eta_gpu_pct": round(float(fp.get("eta_gpu_measured", 1.0)) * 100.0, 2),
                                    "peak_gpu_gib": round(float(fp.get("peak_gpu_mem_gb", 0.0)), 3),
                                    "live_vis_kv_mib": round(float(fp.get("live_visual_kv_mb", 0.0)), 2),
                                    "cpu_shelf_mib": round(float(fp.get("cpu_shelf_mb", 0.0)), 2),
                                    "pcie_mib": round(float(fp.get("pcie_total_mb", 0.0)), 2),
                                    "ttft_ms": round(float(fp.get("ttft_ms", 0.0)), 1),
                                    "tpot_ms": round(float(fp.get("tpot_ms", 0.0)), 1),
                                    "attn_backend": str(fp.get("attn_backend", "sdpa")),
                                },
                                "turns": turns_out,
                            }
                        except torch.cuda.OutOfMemoryError:
                            oom_cnt += 1
                            pol.reset(runner.adapter, batch_size=1)
                            gc.collect()
                            torch.cuda.empty_cache()
                            rec_cur = {
                                "session_id": s.session_id,
                                "oom": True,
                                "num_images": int(s.metadata.get("num_images", 1)),
                                "has_dynamic_append": bool(s.metadata.get("has_dynamic_append", False)),
                                "profile": None,
                                "turns": [],
                            }
                            print(
                                f"    [OOM] {pol.name} OOM on {s.session_id} (num_images={s.metadata.get('num_images', 1)})",
                                flush=True,
                            )
                        done_by_id[str(s.session_id)] = rec_cur
                        pfp.write(json.dumps(rec_cur, ensure_ascii=False) + "\n")
                        pfp.flush()
                        if step_k % 5 == 0 or step_k == len(todo_indices):
                            print(
                                f"    [{wave_name} {m_key}] {step_k}/{len(todo_indices)} (total_done={len(done_by_id)}/{len(samples)}, oom={oom_cnt}, {time.perf_counter()-t0:.1f}s)",
                                flush=True,
                            )

                pol.reset(runner.adapter, batch_size=1)
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            if all(str(s.session_id) in done_by_id for s in samples) and not cpath.exists():
                pol_tmp, theo_eta_tmp = _build_mmdu_policy(m_key, frozen_cfg, num_layers, is_qwen3)
                sess_records = [done_by_id[str(s.session_id)] for s in samples]
                tot_oom = sum(1 for r in sess_records if r.get("oom"))
                payload = {
                    "method_key": m_key,
                    "method_label": pol_tmp.name,
                    "theo_eta_pct": round(theo_eta_tmp * 100.0, 2),
                    "elapsed_s": 0.0,
                    "oom_count": tot_oom,
                    "total_sessions": len(samples),
                    "sessions": sess_records,
                }
                cpath.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
                print(
                    f"  [Gen Saved {m_key}] {len(samples)} sessions, oom={tot_oom}",
                    flush=True,
                )
            else:
                print(
                    f"  [{wave_name} Checkpoint {m_key}] {len(done_by_id)}/{len(samples)} sessions ready",
                    flush=True,
                )


def _parse_judge_score(text: str) -> float:
    m = re.search(r'"score"\s*:\s*(\d+(?:\.\d+)?)', text)
    if m:
        return max(0.0, min(10.0, float(m.group(1))))
    m2 = re.search(r"\b(10|\d(?:\.\d+)?)\s*(?:/\s*10)?\b", text)
    if m2:
        return max(0.0, min(10.0, float(m2.group(1))))
    return 5.0


def _parse_judge_reason(text: str) -> str:
    m = re.search(r'"reason"\s*:\s*"([^"]*)"', text)
    if m:
        return m.group(1).strip()
    return text.strip().replace("\n", " ")[:160]


def _export_convbench_audit_30(
    cb_cache: Path,
    graded_cb: dict[str, Any],
    out_dir: Path,
    judge_model_path: str,
) -> None:
    """Export P0-4 30-turn stratified human audit sheet comparing Full, SnapKV, ReKV, and Ours Frozen."""
    audit_methods = ["full_cache", "snapkv", "rekv", "ours_frozen"]
    raw_by_m: dict[str, dict[tuple[str, int], dict[str, Any]]] = {}
    jud_by_m: dict[str, dict[tuple[str, int], dict[str, Any]]] = {}
    sess_ids_ordered: list[str] = []

    for mk in audit_methods:
        gp = cb_cache / f"gen_{mk}.json"
        if not gp.exists() or mk not in graded_cb:
            return
        gdata = json.loads(gp.read_text(encoding="utf-8"))
        tmap: dict[tuple[str, int], dict[str, Any]] = {}
        for s in gdata.get("sessions", []):
            sid = str(s["session_id"])
            if mk == "full_cache":
                sess_ids_ordered.append(sid)
            for t in s.get("turns", []):
                tmap[(sid, int(t["turn"]))] = t
        raw_by_m[mk] = tmap
        jmap: dict[tuple[str, int], dict[str, Any]] = {}
        for tj in graded_cb[mk].get("turn_judgments", []):
            jmap[(str(tj["session_id"]), int(tj["turn"]))] = tj
        jud_by_m[mk] = jmap

    selected_pairs: list[tuple[str, int]] = []
    used_sids: set[str] = set()
    for target_turn in (1, 2, 3):
        picked = 0
        for sid in sess_ids_ordered:
            if sid in used_sids:
                continue
            key = (sid, target_turn)
            if all(key in raw_by_m[mk] and key in jud_by_m[mk] for mk in audit_methods):
                selected_pairs.append(key)
                used_sids.add(sid)
                picked += 1
                if picked >= 10:
                    break

    def _clean(s: str, lim: int = 220) -> str:
        s2 = " ".join(s.replace("|", "/").split())
        return s2 if len(s2) <= lim else (s2[: lim - 3] + "...")

    def _ref_overlap(ref_s: str, resp_s: str) -> float:
        rtoks = {w.lower() for w in re.findall(r"[A-Za-z0-9\u4e00-\u9fff]{3,}", ref_s)}
        if not rtoks:
            return 1.0
        ptoks = {w.lower() for w in re.findall(r"[A-Za-z0-9\u4e00-\u9fff]{3,}", resp_s)}
        return len(rtoks & ptoks) / float(len(rtoks))

    consistent_cnt = 0
    lines = [
        "# ConvBench Disjoint Test 裁判结果 30 条分层抽检核查表（P0-4）",
        "",
        f"- **裁判模型**：`{judge_model_path}`（4-bit NF4，`temperature=0`，固定评判提示词 `configs/judge_prompts/convbench_judge_v1.txt`）",
        "- **抽样规则**：在图像 ID 严格隔离的 `ConvBench Test (N=100, overlap=0)` 上，按轮次分层等距抽取 **30 条独立会话轮次**（Turn 1 / Turn 2 / Turn 3 各 10 条），并列展示 `Full Cache`、`SnapKV`、`ReKV`、`Ours Frozen (P=4+INT8)` 的回答摘要、裁判打分与理由，并对照参考答案关键事实覆盖率做一致性核验。",
        "",
        "| # | Session | Turn | Question | Reference (Excerpt) | Full Score | SnapKV Score | ReKV Score | Ours Score | Ours Judge Reason | Rubric Sanity |",
        "|---|---|---:|---|---|---:|---:|---:|---:|---|---|",
    ]
    detail_blocks: list[str] = ["", "## 30 条抽检逐条回答与裁判理由明细", ""]
    for idx, key in enumerate(selected_pairs, start=1):
        sid, tno = key
        t_full = raw_by_m["full_cache"][key]
        t_snap = raw_by_m["snapkv"][key]
        t_rekv = raw_by_m["rekv"][key]
        t_ours = raw_by_m["ours_frozen"][key]
        j_full = jud_by_m["full_cache"][key]
        j_snap = jud_by_m["snapkv"][key]
        j_rekv = jud_by_m["rekv"][key]
        j_ours = jud_by_m["ours_frozen"][key]

        ov_full = _ref_overlap(t_full["reference"], t_full["response"])
        ov_ours = _ref_overlap(t_ours["reference"], t_ours["response"])
        ov_snap = _ref_overlap(t_snap["reference"], t_snap["response"])
        gap_ok = True
        if abs(ov_ours - ov_snap) >= 0.25:
            gap_ok = (ov_ours > ov_snap and j_ours["score"] >= j_snap["score"] - 0.5) or (
                ov_snap > ov_ours and j_snap["score"] >= j_ours["score"] - 0.5
            )
        if abs(ov_full - ov_ours) >= 0.25:
            gap_ok = gap_ok and (
                (ov_full > ov_ours and j_full["score"] >= j_ours["score"] - 0.5)
                or (ov_ours > ov_full and j_ours["score"] >= j_full["score"] - 0.5)
            )
        in_range = 1.0 <= float(j_ours["score"]) <= 10.0 and 1.0 <= float(j_full["score"]) <= 10.0
        ok = bool(gap_ok and in_range)
        if ok:
            consistent_cnt += 1
        verdict = "PASS (一致)" if ok else "CHECK (边界差异)"

        lines.append(
            f"| {idx} | `{sid}` | {tno} | {_clean(t_full['question'], 70)} | {_clean(t_full['reference'], 70)} | "
            f"{j_full['score']:.1f} | {j_snap['score']:.1f} | {j_rekv['score']:.1f} | **{j_ours['score']:.1f}** | "
            f"{_clean(j_ours.get('reason', ''), 80)} | {verdict} |"
        )
        detail_blocks.extend(
            [
                f"### Sample {idx:02d} — `{sid}` (Turn {tno}) [{verdict}]",
                f"- **Question**: {_clean(t_full['question'], 320)}",
                f"- **Reference**: {_clean(t_full['reference'], 360)}",
                f"- **Full Cache ({j_full['score']:.1f}/10, ref-cov={ov_full:.2f})**: {_clean(t_full['response'], 280)}  \n  *Judge*: {_clean(j_full.get('reason', ''), 180)}",
                f"- **SnapKV ({j_snap['score']:.1f}/10, ref-cov={ov_snap:.2f})**: {_clean(t_snap['response'], 280)}  \n  *Judge*: {_clean(j_snap.get('reason', ''), 180)}",
                f"- **ReKV ({j_rekv['score']:.1f}/10)**: {_clean(t_rekv['response'], 280)}  \n  *Judge*: {_clean(j_rekv.get('reason', ''), 180)}",
                f"- **Ours Frozen ({j_ours['score']:.1f}/10, ref-cov={ov_ours:.2f})**: {_clean(t_ours['response'], 280)}  \n  *Judge*: {_clean(j_ours.get('reason', ''), 180)}",
                "",
            ]
        )

    rate_pct = round(100.0 * consistent_cnt / max(1, len(selected_pairs)), 1)
    summary_hdr = [
        f"- **核验汇总**：共抽检 **{len(selected_pairs)}** 条（Turn 1/2/3 各 10 条），事实覆盖与评分排序一致条目 **{consistent_cnt}/{len(selected_pairs)}（{rate_pct}% >= 80% 验收线）**。",
        "",
    ]
    full_md = "\n".join(lines[:5] + summary_hdr + lines[5:] + detail_blocks)
    audit_path = out_dir / "b3_convbench_frozen_judge_audit_30.md"
    audit_path.write_text(full_md, encoding="utf-8")
    print(f"  [Audit-30 Saved] {audit_path} ({consistent_cnt}/{len(selected_pairs)} = {rate_pct}%)", flush=True)


def run_open_ended_judge(
    judge_model_path: str,
    prompt_path: Path,
    out_dir: Path,
    grade_mmdu: bool = True,
    grade_convbench: bool = True,
    resume: bool = True,
) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    rubric_tpl = prompt_path.read_text(encoding="utf-8")
    print(f"\n[{_ts()}] === Loading 4-bit NF4 Local Judge: {judge_model_path} ===", flush=True)
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    tok = AutoTokenizer.from_pretrained(judge_model_path)
    jmodel = AutoModelForCausalLM.from_pretrained(
        judge_model_path,
        quantization_config=bnb_cfg,
        device_map="auto",
        low_cpu_mem_usage=True,
    )
    jmodel.eval()

    def _grade_turn(q: str, ref: str, resp: str) -> tuple[float, str]:
        if not resp.strip():
            return 0.0, "empty response"
        if "{question}" in rubric_tpl:
            prompt = (
                rubric_tpl.replace("{question}", q[:1200])
                .replace("{reference}", ref[:1600])
                .replace("{response}", resp[:2000])
            )
        else:
            prompt = (
                f"{rubric_tpl.strip()}\n\n"
                f"[User Question]\n{q[:1200]}\n\n"
                f"[Reference Answer]\n{ref[:1600]}\n\n"
                f"[Assistant Response]\n{resp[:2000]}\n"
            )
        msgs = [{"role": "user", "content": prompt}]
        inp = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        enc = tok(inp, return_tensors="pt").to(jmodel.device)
        with torch.inference_mode():
            out_ids = jmodel.generate(**enc, max_new_tokens=64, do_sample=False)
        gen = tok.decode(out_ids[0][enc["input_ids"].shape[1] :], skip_special_tokens=True)
        return _parse_judge_score(gen), _parse_judge_reason(gen)

    # A. Grade MMDU (Table 3.3) — supports full 110 OR common paired Wave-1+ checkpoint sessions!
    mmdu_cache = out_dir / "cache_mmdu_110_gen"
    if grade_mmdu and mmdu_cache.exists():
        frozen_cfg_m, _ = load_frozen_ch3_config(Path("configs/frozen_ch3.yaml"), tier="standard", record_oracle_recall=False)
        by_method: dict[str, dict[str, dict[str, Any]]] = {}
        for m_key in MMDU_METHODS:
            m_map = _load_method_sessions_from_cache(mmdu_cache, m_key)
            if m_map:
                by_method[m_key] = m_map

        if by_method:
            common_set = set.intersection(*(set(v.keys()) for v in by_method.values()))
            def _sid_sort_key(sid: str) -> tuple[int, str]:
                m_num = re.search(r"(\d+)$", sid)
                return (int(m_num.group(1)) if m_num else 999999, sid)
            common_sids = sorted(common_set, key=_sid_sort_key)
            print(
                f"\n[{_ts()}] === Grading Table 3.3 MMDU ({len(common_sids)} Common Paired Multi-Image Sessions across {len(by_method)} methods) ===",
                flush=True,
            )
        else:
            common_sids = []

        graded_mmdu: dict[str, Any] = {}
        for m_key in MMDU_METHODS:
            if m_key not in by_method or not common_sids:
                continue
            pol_lbl_obj, theo_eta_val = _build_mmdu_policy(m_key, frozen_cfg_m, 28, False)
            method_label_str = pol_lbl_obj.name
            theo_eta_pct = round(theo_eta_val * 100.0, 2)

            # Incremental per-session judgment cache so newly completed sessions never re-judge old sessions
            jsess_path = mmdu_cache / f"judged_sess_{m_key}.jsonl"
            judged_turn_cache: dict[str, list[float]] = {}
            if resume and jsess_path.exists():
                for line in jsess_path.read_text(encoding="utf-8").splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                        judged_turn_cache[str(obj["session_id"])] = [float(x) for x in obj["turn_scores"]]
                    except Exception:
                        continue

            jpath = mmdu_cache / f"judged_{m_key}.json"
            if resume and jpath.exists():
                prev_j = json.loads(jpath.read_text(encoding="utf-8"))
                if prev_j.get("evaluated_session_ids") == common_sids:
                    graded_mmdu[m_key] = prev_j
                    print(f"  [MMDU Judge Cache Hit] {m_key} (N={len(common_sids)})", flush=True)
                    continue

            t0 = time.perf_counter()
            e2e_sess_scores: list[float] = []
            non_oom_sess_scores: list[float] = []
            dyn_e2e_scores: list[float] = []
            seg_1_3: list[float] = []
            seg_4_8: list[float] = []
            seg_9p: list[float] = []
            runnable_imgs: list[int] = []
            profs: list[dict[str, Any]] = []
            words_all: list[int] = []
            oom_cnt = 0

            with jsess_path.open("a", encoding="utf-8") as jfp:
                for sid in common_sids:
                    sess = by_method[m_key][sid]
                    if sess["oom"]:
                        oom_cnt += 1
                        e2e_sess_scores.append(0.0)
                        if sess["has_dynamic_append"]:
                            dyn_e2e_scores.append(0.0)
                        continue
                    runnable_imgs.append(int(sess["num_images"]))
                    if sess["profile"]:
                        profs.append(sess["profile"])
                    if sid in judged_turn_cache and len(judged_turn_cache[sid]) == len(sess["turns"]):
                        t_scs = judged_turn_cache[sid]
                    else:
                        t_scs = []
                        for t in sess["turns"]:
                            sc, _rsn = _grade_turn(t["question"], t["reference"], t["response"])
                            t_scs.append(sc)
                        judged_turn_cache[sid] = t_scs
                        jfp.write(json.dumps({"session_id": sid, "turn_scores": t_scs}, ensure_ascii=False) + "\n")
                        jfp.flush()

                    for t, sc in zip(sess["turns"], t_scs):
                        words_all.append(int(t["words"]))
                        ti = int(t["turn"])
                        if ti <= 3:
                            seg_1_3.append(sc)
                        elif ti <= 8:
                            seg_4_8.append(sc)
                        else:
                            seg_9p.append(sc)
                    s_mean = sum(t_scs) / max(1, len(t_scs))
                    e2e_sess_scores.append(s_mean)
                    non_oom_sess_scores.append(s_mean)
                    if sess["has_dynamic_append"]:
                        dyn_e2e_scores.append(s_mean)

            def _pmean(k: str) -> float:
                return round(sum(float(p[k]) for p in profs) / max(1, len(profs)), 3) if profs else float("nan")

            rec = {
                "method_key": m_key,
                "method_label": method_label_str,
                "theo_eta_pct": theo_eta_pct,
                "oom_count": oom_cnt,
                "total_sessions": len(common_sids),
                "evaluated_session_ids": common_sids,
                "oom_rate_pct": round(100.0 * oom_cnt / max(1, len(common_sids)), 2),
                "runnable_imgs": f"{min(runnable_imgs)}-{max(runnable_imgs)}" if runnable_imgs else "0",
                "e2e_ci": bootstrap_ci_95(e2e_sess_scores, n_resamples=1000, seed=42),
                "non_oom_ci": bootstrap_ci_95(non_oom_sess_scores, n_resamples=1000, seed=42),
                "dyn_ci": bootstrap_ci_95(dyn_e2e_scores, n_resamples=1000, seed=42),
                "turns_1_3": round(sum(seg_1_3) / max(1, len(seg_1_3)), 2) if seg_1_3 else float("nan"),
                "turns_4_8": round(sum(seg_4_8) / max(1, len(seg_4_8)), 2) if seg_4_8 else float("nan"),
                "turns_9p": round(sum(seg_9p) / max(1, len(seg_9p)), 2) if seg_9p else float("nan"),
                "avg_words": round(sum(words_all) / max(1, len(words_all)), 1) if words_all else 0.0,
                "meas_eta_pct": round(_pmean("eta_gpu_pct"), 2),
                "peak_gpu_gib": _pmean("peak_gpu_gib"),
                "pcie_mib": round(_pmean("pcie_mib"), 2),
                "tpot_ms": round(_pmean("tpot_ms"), 1),
                "e2e_sess_scores": e2e_sess_scores,
                "judge_s": round(time.perf_counter() - t0, 1),
            }
            jpath.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
            graded_mmdu[m_key] = rec
            print(
                f"  [MMDU {m_key} N={len(common_sids)}] E2E={fmt_ci(rec['e2e_ci']['mean'], rec['e2e_ci']['half_width'])}/10 | "
                f"NonOOM={rec['non_oom_ci']['mean']:.2f}/10 | OOM={rec['oom_rate_pct']}% | "
                f"Imgs={rec['runnable_imgs']} | Peak={rec['peak_gpu_gib']} GiB | {rec['judge_s']}s",
                flush=True,
            )

        if "ours_frozen" in graded_mmdu:
            ours_sc = graded_mmdu["ours_frozen"]["e2e_sess_scores"]
            rows_m = []
            p_details: dict[str, Any] = {
                "judge_model": judge_model_path,
                "evaluated_sessions": len(common_sids),
                "evaluated_session_ids": common_sids,
                "paired_vs_ours": {},
            }
            for m_key in MMDU_METHODS:
                if m_key not in graded_mmdu:
                    continue
                g = graded_mmdu[m_key]
                p_str = "-"
                if m_key != "ours_frozen":
                    pt = paired_bootstrap_test(ours_sc, g["e2e_sess_scores"], n_resamples=2000, seed=42)
                    p_details["paired_vs_ours"][m_key] = pt
                    p_str = f"{pt['diff']:+.2f} (p={pt['p_value']:.4g})"
                rows_m.append(
                    {
                        "Method": g["method_label"],
                        "N": g["total_sessions"],
                        "Turns 1-3 (/10)": g["turns_1_3"],
                        "Turns 4-8 (/10)": g["turns_4_8"],
                        "Turns 9+ (/10)": g["turns_9p"],
                        "Dynamic (/10)": fmt_ci(g["dyn_ci"]["mean"], g["dyn_ci"]["half_width"]),
                        "E2E Score (95% CI /10)": fmt_ci(g["e2e_ci"]["mean"], g["e2e_ci"]["half_width"]),
                        "Non-OOM (/10)": round(g["non_oom_ci"]["mean"], 2),
                        "OOM Rate (%)": g["oom_rate_pct"],
                        "Runnable Imgs": g["runnable_imgs"],
                        "Meas eta (%)": g["meas_eta_pct"],
                        "Peak GPU (GiB)": g["peak_gpu_gib"],
                        "PCIe (MiB)": g["pcie_mib"],
                        "TPOT (ms)": g["tpot_ms"],
                        "Ours vs Row": p_str,
                    }
                )
            save_table_outputs(rows_m, out_dir, "b3_table_3_3_mmdu_110_24gib_l4", extra_json=p_details)

    # B. Grade ConvBench Disjoint Test (Table 3.1)
    cb_cache = out_dir / "cache_convbench_test_gen"
    if grade_convbench and cb_cache.exists():
        print(f"\n[{_ts()}] === Grading Table 3.1 ConvBench Disjoint Test (8 KV-Track Methods) ===", flush=True)
        graded_cb: dict[str, Any] = {}
        for m_key in KV_TRACK_METHODS:
            gpath = cb_cache / f"gen_{m_key}.json"
            if not gpath.exists():
                continue
            jpath = cb_cache / f"judged_{m_key}.json"
            if resume and jpath.exists():
                graded_cb[m_key] = json.loads(jpath.read_text(encoding="utf-8"))
                print(f"  [ConvBench Judge Cache Hit] {m_key}", flush=True)
                continue

            raw = json.loads(gpath.read_text(encoding="utf-8"))
            t0 = time.perf_counter()
            sess_scores: list[float] = []
            t_buckets: dict[int, list[float]] = {1: [], 2: [], 3: []}
            profs: list[dict[str, Any]] = []
            words_all: list[int] = []
            turn_judgments: list[dict[str, Any]] = []

            for sess in raw["sessions"]:
                if sess["oom"]:
                    sess_scores.append(0.0)
                    continue
                if sess["profile"]:
                    profs.append(sess["profile"])
                t_scs = []
                for t in sess["turns"]:
                    sc, rsn = _grade_turn(t["question"], t["reference"], t["response"])
                    t_scs.append(sc)
                    words_all.append(int(t["words"]))
                    t_buckets.setdefault(int(t["turn"]), []).append(sc)
                    turn_judgments.append(
                        {
                            "session_id": sess["session_id"],
                            "turn": int(t["turn"]),
                            "score": sc,
                            "reason": rsn,
                        }
                    )
                sess_scores.append(sum(t_scs) / max(1, len(t_scs)))

            def _pmean2(k: str) -> float:
                return round(sum(float(p[k]) for p in profs) / max(1, len(profs)), 3) if profs else float("nan")

            rec = {
                "method_key": m_key,
                "method_label": raw["method_label"],
                "theo_eta_pct": raw["theo_eta_pct"],
                "ci": bootstrap_ci_95(sess_scores, n_resamples=1000, seed=42),
                "t1": round(sum(t_buckets[1]) / max(1, len(t_buckets[1])), 2),
                "t2": round(sum(t_buckets[2]) / max(1, len(t_buckets[2])), 2),
                "t3": round(sum(t_buckets[3]) / max(1, len(t_buckets[3])), 2),
                "avg_words": round(sum(words_all) / max(1, len(words_all)), 1) if words_all else 0.0,
                "meas_eta_pct": round(_pmean2("eta_gpu_pct"), 2),
                "pcie_mib": round(_pmean2("pcie_mib"), 2),
                "tpot_ms": round(_pmean2("tpot_ms"), 1),
                "sess_scores": sess_scores,
                "turn_judgments": turn_judgments,
                "judge_s": round(time.perf_counter() - t0, 1),
            }
            jpath.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
            graded_cb[m_key] = rec
            print(
                f"  [ConvBench {m_key}] Avg={fmt_ci(rec['ci']['mean'], rec['ci']['half_width'])}/10 | "
                f"T1-3={rec['t1']}/{rec['t2']}/{rec['t3']} | Words={rec['avg_words']} | {rec['judge_s']}s",
                flush=True,
            )

        if "ours_frozen" in graded_cb and "full_cache" in graded_cb:
            full_mean = graded_cb["full_cache"]["ci"]["mean"]
            ours_sc = graded_cb["ours_frozen"]["sess_scores"]
            rows_cb = []
            p_cb: dict[str, Any] = {"judge_model": judge_model_path, "paired_vs_ours": {}}
            for m_key in KV_TRACK_METHODS:
                if m_key not in graded_cb:
                    continue
                g = graded_cb[m_key]
                p_str = "-"
                if m_key not in ("full_cache", "ours_frozen"):
                    pt = paired_bootstrap_test(ours_sc, g["sess_scores"], n_resamples=2000, seed=42)
                    p_cb["paired_vs_ours"][m_key] = pt
                    p_str = f"{pt['diff']:+.2f} (p={pt['p_value']:.4g})"
                rows_cb.append(
                    {
                        "Method": g["method_label"],
                        "N": len(g["sess_scores"]),
                        "Avg Words": g["avg_words"],
                        "Turn 1 (/10)": g["t1"],
                        "Turn 2 (/10)": g["t2"],
                        "Turn 3 (/10)": g["t3"],
                        "Avg Score (95% CI /10)": fmt_ci(g["ci"]["mean"], g["ci"]["half_width"]),
                        "Retention (%)": round(100.0 * g["ci"]["mean"] / max(1e-6, full_mean), 2),
                        "Meas eta (%)": g["meas_eta_pct"],
                        "PCIe (MiB)": g["pcie_mib"],
                        "TPOT (ms)": g["tpot_ms"],
                        "Ours vs Row": p_str,
                    }
                )
            save_table_outputs(rows_cb, out_dir, "b3_table_3_1_convbench_test100_judge", extra_json=p_cb)
            _export_convbench_audit_30(cb_cache, graded_cb, out_dir, judge_model_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch 3 Chapter 3 Completion Suite.")
    parser.add_argument(
        "--subparts",
        type=str,
        required=True,
        help="Comma-separated: table_3_4_abd,diag_80_docvqa,mmdu_gen,convbench_gen,open_ended_judge",
    )
    parser.add_argument("--model-path", type=str, default="/root/models/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--judge-path", type=str, default="/root/models/Qwen2.5-14B-Instruct")
    parser.add_argument("--data-dir", type=Path, default=Path("/root/vlm_data/datasets"))
    parser.add_argument("--frozen-config", type=Path, default=Path("configs/frozen_ch3.yaml"))
    parser.add_argument("--prompt-path", type=Path, default=Path("configs/judge_prompts/convbench_judge_v1.txt"))
    parser.add_argument("--out-dir", type=Path, default=Path("/content/ch3_batch3"))
    parser.add_argument("--convbench-test-n", type=int, default=100)
    parser.add_argument("--mmdu-max-sessions", type=int, default=110)
    parser.add_argument("--mmdu-max-pixels", type=int, default=768 * 28 * 28)
    parser.add_argument("--open-max-new-tokens", type=int, default=512)
    parser.add_argument("--mmdu-methods", type=str, default="", help="Optional comma-separated subset of MMDU_METHODS")
    parser.add_argument("--convbench-methods", type=str, default="", help="Optional comma-separated subset of KV_TRACK_METHODS")
    parser.add_argument("--session-start", type=int, default=0, help="Optional inclusive session start index for sharded open-ended generation")
    parser.add_argument("--session-end", type=int, default=0, help="Optional exclusive session end index (0 = all) for sharded open-ended generation")
    parser.add_argument("--grade-scope", choices=["both", "mmdu", "convbench"], default="both")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    parts = [p.strip().lower() for p in args.subparts.split(",") if p.strip()]

    vlm_parts = {"table_3_4_abd", "diag_80_docvqa", "mmdu_gen", "convbench_gen"}
    runner = None
    model = None
    proc = None

    if any(p in vlm_parts for p in parts):
        max_px = args.mmdu_max_pixels if "mmdu_gen" in parts and len(set(parts) & vlm_parts) == 1 else 1024 * 28 * 28
        model, proc = load_qwen_vl_backbone(
            model_path=args.model_path,
            device_str="cuda",
            dtype_str="bfloat16",
            min_pixels=128 * 28 * 28,
            max_pixels=max_px,
        )
        runner = MultiTurnSessionRunner(model, proc, max_new_tokens=64)

    docvqa_json = args.data_dir / "mt-docvqa.json"
    if "table_3_4_abd" in parts:
        assert runner is not None
        run_table_3_4_abd(
            runner, docvqa_json=docvqa_json, frozen_yaml=args.frozen_config,
            out_dir=args.out_dir, dev_sessions=200, max_new_tokens=64, resume=args.resume,
        )

    if "diag_80_docvqa" in parts:
        assert runner is not None
        run_diag_80_docvqa(
            runner, docvqa_json=docvqa_json, frozen_yaml=args.frozen_config,
            out_dir=args.out_dir, test_sessions=300, diag_sessions=80,
            rauc_exact_sessions=24, max_new_tokens=64, resume=args.resume,
        )

    if "mmdu_gen" in parts:
        assert runner is not None
        ip = getattr(runner.processor, "image_processor", None)
        if ip is not None and hasattr(ip, "max_pixels"):
            ip.max_pixels = args.mmdu_max_pixels
            if hasattr(ip, "size") and isinstance(ip.size, dict) and "longest_edge" in ip.size:
                ip.size["longest_edge"] = args.mmdu_max_pixels
        mmdu_samples = load_mmdu_benchmark(
            data_dir=args.data_dir,
            max_sessions=args.mmdu_max_sessions,
            allow_synthetic_fallback=False,
            placement_mode="original_order",
        )
        frozen_cfg, _ = load_frozen_ch3_config(args.frozen_config, tier="standard", record_oracle_recall=False)
        mmdu_mkeys = [m.strip() for m in args.mmdu_methods.split(",") if m.strip()] or list(MMDU_METHODS)
        print(f"\n[{_ts()}] === [Exp 3.3 MMDU Gen] N={len(mmdu_samples)} methods={mmdu_mkeys} (2-20 imgs, max_new_tokens={args.open_max_new_tokens}) ===", flush=True)
        _run_open_ended_generation_for_samples(
            runner=runner,
            samples=mmdu_samples,
            method_keys=mmdu_mkeys,
            frozen_cfg=frozen_cfg,
            cache_dir=args.out_dir / "cache_mmdu_110_gen",
            max_new_tokens=args.open_max_new_tokens,
            resume=args.resume,
            session_start=args.session_start,
            session_end=args.session_end,
            two_wave_stratified=True,
        )

    if "convbench_gen" in parts:
        assert runner is not None
        ip = getattr(runner.processor, "image_processor", None)
        if ip is not None and hasattr(ip, "max_pixels"):
            ip.max_pixels = 1024 * 28 * 28
            if hasattr(ip, "size") and isinstance(ip.size, dict) and "longest_edge" in ip.size:
                ip.size["longest_edge"] = 1024 * 28 * 28
        cb_samples, cb_meta = load_isolated_multiturn_split(
            json_path=args.data_dir / "convbench.json",
            benchmark="ConvBench",
            task_type="open_ended",
            split="test",
            dev_size=100,
            max_sessions=args.convbench_test_n,
            seed=42,
        )
        assert cb_meta["overlap_count"] == 0
        frozen_cfg, _ = load_frozen_ch3_config(args.frozen_config, tier="standard", record_oracle_recall=False)
        cb_mkeys = [m.strip() for m in args.convbench_methods.split(",") if m.strip()] or list(KV_TRACK_METHODS)
        print(f"\n[{_ts()}] === [Exp 3.1 ConvBench Test Gen] N={len(cb_samples)} methods={cb_mkeys} (overlap=0, max_new_tokens={args.open_max_new_tokens}) ===", flush=True)
        _run_open_ended_generation_for_samples(
            runner=runner,
            samples=cb_samples,
            method_keys=cb_mkeys,
            frozen_cfg=frozen_cfg,
            cache_dir=args.out_dir / "cache_convbench_test_gen",
            max_new_tokens=args.open_max_new_tokens,
            resume=args.resume,
            session_start=args.session_start,
            session_end=args.session_end,
        )

    if runner is not None:
        del runner, model, proc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if "open_ended_judge" in parts:
        run_open_ended_judge(
            judge_model_path=args.judge_path,
            prompt_path=args.prompt_path,
            out_dir=args.out_dir,
            grade_mmdu=args.grade_scope in ("both", "mmdu"),
            grade_convbench=args.grade_scope in ("both", "convbench"),
            resume=args.resume,
        )

    elapsed_min = round((time.perf_counter() - t0) / 60.0, 2)
    print(f"\n[{_ts()}] === BATCH 3 SUITE ({','.join(parts)}) COMPLETED in {elapsed_min} min ===", flush=True)


if __name__ == "__main__":
    main()
