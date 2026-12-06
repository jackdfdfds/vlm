#!/usr/bin/env python3
"""Experiment 3.2 (Table 3.2): Multi-Turn Fine-Grained OCR Follow-ups & Stratified Diag-80 Diagnostics.

Aligned with Experiment Manual Section 三.4 & 四.实验 3.2:
- Full evaluation tier (`MT-DocVQA` / `MT-TextVQA` 300-500 sessions): zero extra recompute overhead
  reporting Turn 1-4 accuracy, Retention %, WTR, Future Drop, Archive Completeness, Active Evidence Recall.
- Deep diagnostic subset (`Diag-80`, evenly stratified across the evaluated sessions): block-level
  Delta-NLL oracle + true 7-point stepwise re-inference Restoration AUC (`CSR`, `Utility`, `NCRP`, `RAUC`).
- Compares all 8 formal KV-track methods:
  Full Cache, SnapKV, VL-Cache, SnapKV + MixKV, Quest-Visual, ArkVale-Visual, ReKV, Ours.
"""
from __future__ import annotations

import argparse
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
from vlm_shelf.baselines import build_ch3_policy
from vlm_shelf.datasets import load_mt_ocr_benchmark
from vlm_shelf.engine.session_runner import MultiTurnSessionRunner
from vlm_shelf.metrics import (
    compute_page_level_delta_nll_oracle,
    compute_reinference_restoration_auc,
    summarize_diagnostics,
)


TABLE_3_2_METHODS = [
    "full_cache",
    "snapkv",
    "vl_cache",
    "snapkv_mixkv",
    "quest_visual",
    "arkvale_visual",
    "rekv",
    "ours",
]


def _select_stratified_indices(n_total: int, n_diag: int) -> list[int]:
    """Deterministically select `min(n_total, n_diag)` evenly spaced indices across the full split (Diag-80)."""
    k = min(n_total, max(0, int(n_diag)))
    if k <= 0:
        return []
    if k >= n_total:
        return list(range(n_total))
    picks = np.linspace(0, n_total - 1, num=k).round().astype(int).tolist()
    seen: set[int] = set()
    ordered: list[int] = []
    for idx in picks:
        if idx not in seen:
            seen.add(idx)
            ordered.append(idx)
    return ordered


def run_exp_3_2(
    runner: MultiTurnSessionRunner,
    out_dir: Path,
    benchmark: str = "MT-DocVQA",
    data_dir: str | None = None,
    tier: str = "standard",
    max_sessions: int = 3,
    oracle_sessions: int = 1,
    max_oracle_groups: int = 16,
    max_new_tokens: int = 24,
    fast_rauc_proxy: bool = False,
) -> list[dict[str, Any]]:
    samples = load_mt_ocr_benchmark(
        benchmark=benchmark,
        data_dir=data_dir,
        max_sessions=max_sessions,
        allow_synthetic_fallback=True,
        session_offset=10 if benchmark.lower() == "mt-docvqa" else 0,
    )
    num_layers = runner.adapter.meta.num_layers
    is_qwen3 = runner.adapter.meta.is_qwen3_vl
    diag_indices = _select_stratified_indices(len(samples), oracle_sessions)
    diag_samples = [samples[i] for i in diag_indices]

    # 1. Run Full Cache reference first
    full_pol = build_ch3_policy("full_cache", num_layers=num_layers, tier=tier, is_qwen3_vl=is_qwen3)
    full_res = evaluate_policy_on_samples(runner, full_pol, samples, max_new_tokens=max_new_tokens)
    full_avg_acc = float(full_res["summary"]["Avg Acc (%)"])

    # 2. Compute offline 16-token spatial page Delta-NLL oracle on stratified Diag-80 subset
    session_utilities: list[list[torch.Tensor]] = []
    for sample in diag_samples:
        img = sample.turns[0].new_images[0]
        _, _, grid_thw = runner._prepare_image_segment(img)
        _, h_raw, w_raw = [int(v) for v in grid_thw[0].tolist()]
        grid_h = h_raw // runner.adapter.meta.spatial_merge_size
        grid_w = w_raw // runner.adapter.meta.spatial_merge_size
        turn_utils: list[torch.Tensor] = []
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
                max_groups=max_oracle_groups,
            )
            turn_utils.append(u_t)
        session_utilities.append(turn_utils)

    # 3. Evaluate all 8 Table 3.2 methods + compute full-set & Diag-80 exact re-inference diagnostics
    rows: list[dict[str, Any]] = []
    details: dict[str, Any] = {
        "evaluated_sessions": len(samples),
        "diag_subset_size": len(diag_samples),
        "diag_indices": diag_indices,
        "rauc_mode": "analytical_proxy" if fast_rauc_proxy else "exact_reinference",
    }
    full_diag_accs = [full_res["session_turn_accs"][i] for i in diag_indices]

    for m_key in TABLE_3_2_METHODS:
        if m_key == "full_cache":
            pol = full_pol
            res = full_res
        else:
            # Untimed Page Recall@K runs strictly outside timers for paged retrieval policies
            pol = build_ch3_policy(
                m_key,
                num_layers=num_layers,
                tier=tier,
                is_qwen3_vl=is_qwen3,
                record_oracle_recall=(m_key in ("ours", "quest_visual")),
            )
            res = evaluate_policy_on_samples(runner, pol, samples, max_new_tokens=max_new_tokens)

        diag_retentions = [res["session_retentions"][i] for i in diag_indices]
        diag_active_masks = [res["session_turn_active_masks"][i] for i in diag_indices]
        diag_method_accs = [res["session_turn_accs"][i] for i in diag_indices]

        rauc_override: float | None = None
        rauc_curve: dict[int, float] | None = None
        if not fast_rauc_proxy:
            rauc_override, rauc_curve = compute_reinference_restoration_auc(
                runner=runner,
                policy=pol,
                samples=diag_samples,
                session_utilities=session_utilities,
                session_retentions=diag_retentions,
                method_turn_accs=diag_method_accs,
                full_turn_accs=full_diag_accs,
                max_new_tokens=max_new_tokens,
            )

        diag = summarize_diagnostics(
            method_turn_accs=res["session_turn_accs"],
            full_turn_accs=full_res["session_turn_accs"],
            session_utilities=session_utilities,
            session_retentions=diag_retentions,
            session_turn_active_masks=diag_active_masks,
            critical_threshold=0.05,
            rauc_override=rauc_override,
            rauc_is_proxy=fast_rauc_proxy,
        )
        avg_cur = float(res["summary"]["Avg Acc (%)"])
        rel_ret = round(100.0 * avg_cur / max(1e-6, full_avg_acc), 2) if full_avg_acc > 1e-6 else 100.0
        row = {
            **res["summary"],
            "Retention (%)": rel_ret,
            **diag.to_dict(),
        }
        rows.append(row)
        details[m_key] = {
            "rauc_curve_pp": rauc_curve,
            "config_switches": res.get("config_switches"),
            "sessions": res["raw_outputs"],
        }

    save_table_outputs(rows, out_dir, f"table_3_2_{benchmark.lower()}_diagnostics", extra_json=details)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Chapter 3 Experiment 3.2 (Table 3.2 OCR Diagnostics).")
    parser.add_argument("--model-path", type=str, default="/model/ModelScope/Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--benchmark", type=str, default="MT-DocVQA")
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/ch3_cpu_verify"))
    parser.add_argument("--tier", choices=["tight", "standard", "generous"], default="standard")
    parser.add_argument("--max-sessions", type=int, default=3)
    parser.add_argument("--oracle-sessions", type=int, default=1)
    parser.add_argument("--max-oracle-groups", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--min-pixels", type=int, default=256 * 28 * 28)
    parser.add_argument("--max-pixels", type=int, default=1280 * 28 * 28)
    parser.add_argument("--fast-rauc-proxy", action="store_true")
    parser.add_argument("--warmup", type=int, default=1)
    args = parser.parse_args()

    model, proc = load_qwen_vl_backbone(
        args.model_path,
        min_pixels=args.min_pixels,
        max_pixels=args.max_pixels,
    )
    runner = MultiTurnSessionRunner(model, proc, max_new_tokens=args.max_new_tokens)
    samples = load_mt_ocr_benchmark(args.benchmark, args.data_dir, max_sessions=1)
    warmup_runner(runner, samples[0], warmup_runs=args.warmup)
    run_exp_3_2(
        runner,
        out_dir=args.out_dir,
        benchmark=args.benchmark,
        data_dir=args.data_dir,
        tier=args.tier,
        max_sessions=args.max_sessions,
        oracle_sessions=args.oracle_sessions,
        max_oracle_groups=args.max_oracle_groups,
        max_new_tokens=args.max_new_tokens,
        fast_rauc_proxy=args.fast_rauc_proxy,
    )


if __name__ == "__main__":
    main()
