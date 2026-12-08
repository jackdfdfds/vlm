#!/usr/bin/env python3
"""Batch 2: Disjoint Test Main Tables (Table 3.1 MT-VQA-v2 & Table 3.2 MT-DocVQA) using Frozen Config.

Strictly enforces Experiment Manual Sections 2.1, 2.2, 2.3, 2.4, 3.1, and 3.2:
  - Image-ID-isolated Test split (`overlap_count == 0` verified at runtime against Dev N=200).
  - Loads EVERY Ours hyperparameter strictly from `configs/frozen_ch3.yaml` (no ad-hoc overrides).
  - Strictly matches every published KV-track baseline (`SnapKV`, `VL-Cache`, `SnapKV+MixKV`,
    `Quest-Visual`, `ArkVale-Visual`, `ReKV`) to the EXACT theoretical `eta_GPU` of `Ours (Frozen)`.
  - Runs strictly uncontaminated timing (`record_oracle_recall=False`, `warmup_runs=5`, `max_new_tokens=64`).
  - Reports per-turn & overall 95% session-level bootstrap CIs (`n_resamples=1000`), Retention (%),
    WTR (%), Future Drop (pp), theoretical & measured `eta_GPU (%)`, Peak GPU (GiB), Host RSS (GiB),
    PCIe (MiB), TTFT/TPOT/Decode/E2E, Attn Backend, and two-sided paired bootstrap `p-value` of
    `Ours (Frozen)` vs every baseline & the strongest KV baseline.
  - Supports incremental per-method JSON checkpointing (`--resume`).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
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
from vlm_shelf.baselines import (
    ArkValeVisualPolicy,
    FullCachePolicy,
    ReKVPolicy,
    SnapKVMixKVPolicy,
    SnapKVPolicy,
    SpatialShelfCh3Policy,
    VLCachePolicy,
    build_quest_visual_policy,
)
from vlm_shelf.config import SpatialShelfConfig, load_frozen_ch3_config
from vlm_shelf.datasets.splits import load_isolated_multiturn_split
from vlm_shelf.engine.session_runner import MultiTurnSessionRunner
from vlm_shelf.metrics.diagnostics import compute_future_drop, compute_wtr
from vlm_shelf.metrics.stats import bootstrap_ci_95, fmt_ci, paired_bootstrap_test


KV_TRACK_METHODS = [
    "full_cache",
    "snapkv",
    "vl_cache",
    "snapkv_mixkv",
    "quest_visual",
    "arkvale_visual",
    "rekv",
    "ours_frozen",
]


def _ts() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def build_matched_policy(
    method_key: str,
    frozen_cfg: SpatialShelfConfig,
    num_layers: int,
    is_qwen3_vl: bool,
    tier: str,
) -> tuple[Any, float]:
    """Instantiate policy at strictly matched `target_eta` of `frozen_cfg`."""
    target_eta = frozen_cfg.theoretical_eta_gpu(num_layers=num_layers, is_qwen3_vl=is_qwen3_vl)

    if method_key == "full_cache":
        return FullCachePolicy(), 1.0
    if method_key == "ours_frozen":
        tag = f"P={frozen_cfg.page_tokens}" + ("+INT8" if frozen_cfg.directory_int8 else "")
        return (
            SpatialShelfCh3Policy(
                config=frozen_cfg,
                name=f"Ours Frozen ({tag}, {tier})",
            ),
            target_eta,
        )
    if method_key == "ours_p16_ref":
        # Iso-VRAM P=16 reference with frozen scorer (gamma=1.0, LSE=True, horiz=0.0)
        ref_cfg = SpatialShelfConfig(
            shallow_layers=frozen_cfg.shallow_layers,
            num_layer_groups=frozen_cfg.num_layer_groups,
            rho_a=frozen_cfg.rho_a,
            rho_r=0.10 if tier == "standard" else 0.05,
            anchor_mode=frozen_cfg.anchor_mode,
            page_mode=frozen_cfg.page_mode,
            page_h=4,
            page_w=4,
            use_valid_mask=True,
            align_remainder=True,
            directory_int8=False,
            scorer_mode=frozen_cfg.scorer_mode,
            bound_mode=frozen_cfg.bound_mode,
            ellipsoid_beta=frozen_cfg.ellipsoid_beta,
            use_sink_calibration=frozen_cfg.use_sink_calibration,
            query_agg_mode=frozen_cfg.query_agg_mode,
            gqa_mode=frozen_cfg.gqa_mode,
            horiz_continuation_weight=0.0,
            exact_prefill_turn_routing=frozen_cfg.exact_prefill_turn_routing,
            record_oracle_recall=False,
        )
        return (
            SpatialShelfCh3Policy(config=ref_cfg, name=f"Ours P=16 Ref ({tier})"),
            ref_cfg.theoretical_eta_gpu(num_layers=num_layers, is_qwen3_vl=is_qwen3_vl),
        )
    if method_key == "snapkv":
        return SnapKVPolicy(target_eta_gpu=target_eta), target_eta
    if method_key == "vl_cache":
        return VLCachePolicy(target_eta_gpu=target_eta), target_eta
    if method_key == "snapkv_mixkv":
        return SnapKVMixKVPolicy(target_eta_gpu=target_eta), target_eta
    if method_key == "quest_visual":
        return (
            build_quest_visual_policy(
                target_eta_gpu=target_eta,
                num_layers=num_layers,
                is_qwen3_vl=is_qwen3_vl,
                record_oracle_recall=False,
            ),
            target_eta,
        )
    if method_key == "arkvale_visual":
        return (
            ArkValeVisualPolicy(
                target_eta_gpu=target_eta,
                page_size=16,
                recall_on_decode=True,
            ),
            target_eta,
        )
    if method_key == "rekv":
        return ReKVPolicy(target_eta_gpu=target_eta, blocks_per_image=4), target_eta
    raise ValueError(f"Unknown method_key: {method_key}")


def _session_mean_accs(session_turn_accs: list[list[float]]) -> list[float]:
    return [
        100.0 * (sum(t) / max(1, len(t)))
        for t in session_turn_accs
    ]


def _turn_series(session_turn_accs: list[list[float]], turn_idx: int) -> list[float]:
    return [100.0 * s[turn_idx] for s in session_turn_accs if len(s) > turn_idx]


def eval_or_load_cached(
    runner: MultiTurnSessionRunner,
    policy: Any,
    theo_eta: float,
    samples: list[Any],
    cache_path: Path,
    max_new_tokens: int,
    resume: bool,
) -> dict[str, Any]:
    if resume and cache_path.exists():
        print(f"  [Cache Hit] {cache_path.name}", flush=True)
        return json.loads(cache_path.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    res = evaluate_policy_on_samples(
        runner=runner,
        policy=policy,
        samples=samples,
        max_new_tokens=max_new_tokens,
    )
    elapsed_s = round(time.perf_counter() - t0, 1)
    sess_accs = _session_mean_accs(res["session_turn_accs"])
    avg_ci = bootstrap_ci_95(sess_accs, n_resamples=1000, seed=42)

    n_turns = max((len(x) for x in res["session_turn_accs"]), default=0)
    turn_cis = {}
    for ti in range(n_turns):
        t_vals = _turn_series(res["session_turn_accs"], ti)
        turn_cis[f"turn_{ti + 1}"] = bootstrap_ci_95(t_vals, n_resamples=1000, seed=42)

    payload = {
        "method": policy.name,
        "theo_eta_pct": round(theo_eta * 100.0, 2),
        "elapsed_s": elapsed_s,
        "summary": res["summary"],
        "avg_ci": avg_ci,
        "turn_cis": turn_cis,
        "session_mean_accs": sess_accs,
        "session_turn_accs": res["session_turn_accs"],
        "config_switches": res.get("config_switches"),
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return payload


def run_frozen_main_table(
    runner: MultiTurnSessionRunner,
    benchmark: str,
    json_path: Path,
    frozen_yaml: Path,
    out_dir: Path,
    tiers: list[str],
    dev_size: int = 200,
    max_sessions: int = 300,
    max_new_tokens: int = 64,
    include_p16_ref: bool = False,
    resume: bool = True,
) -> None:
    bm_low = benchmark.lower().replace("_", "-")
    task_type = "ocr" if "docvqa" in bm_low or "textvqa" in bm_low else "vqa"
    samples, split_meta = load_isolated_multiturn_split(
        json_path=json_path,
        benchmark=benchmark,
        task_type=task_type,
        split="test",
        dev_size=dev_size,
        max_sessions=max_sessions,
        seed=42,
    )
    assert split_meta["overlap_count"] == 0, f"Leakage detected: {split_meta}"
    print(
        f"\n[{_ts()}] === [Batch 2 Frozen Test] {benchmark} (N={len(samples)}, "
        f"unique_imgs={split_meta['test_unique_image_ids']}, overlap={split_meta['overlap_count']}) ===",
        flush=True,
    )

    num_layers = runner.adapter.meta.num_layers
    is_qwen3 = runner.adapter.meta.is_qwen3_vl
    stem = f"b2_frozen_test_{bm_low}_n{len(samples)}"
    cache_dir = out_dir / f"cache_{stem}"

    # Mandatory 5-sample warm-up (Manual Sec 2.4)
    warmup_runner(runner, samples[0], warmup_runs=5)

    # Evaluate Full Cache ONCE and reuse across tiers
    full_cfg, raw_yaml = load_frozen_ch3_config(frozen_yaml, tier=tiers[0], record_oracle_recall=False)
    full_pol, full_eta = build_matched_policy("full_cache", full_cfg, num_layers, is_qwen3, tiers[0])
    full_res = eval_or_load_cached(
        runner, full_pol, full_eta, samples, cache_dir / "full_cache.json",
        max_new_tokens=max_new_tokens, resume=resume,
    )
    full_avg = float(full_res["avg_ci"]["mean"])
    print(
        f"  [Full Cache] Avg={fmt_ci(full_res['avg_ci']['mean'], full_res['avg_ci']['half_width'])}% | "
        f"Peak={full_res['summary']['Peak GPU (GiB)']} GiB | TPOT={full_res['summary']['TPOT (ms)']} ms | "
        f"{full_res['elapsed_s']}s",
        flush=True,
    )

    all_rows: list[dict[str, Any]] = []
    stats_all: dict[str, Any] = {
        "benchmark": benchmark,
        "split_meta": split_meta,
        "frozen_yaml": raw_yaml,
        "paired_tests": {},
    }

    for tier in tiers:
        frozen_cfg, _ = load_frozen_ch3_config(frozen_yaml, tier=tier, record_oracle_recall=False)
        methods = list(KV_TRACK_METHODS)
        if include_p16_ref and tier == "standard":
            methods.append("ours_p16_ref")

        tier_results: dict[str, dict[str, Any]] = {"full_cache": full_res}
        for m_key in methods:
            if m_key == "full_cache":
                continue
            pol, theo_eta = build_matched_policy(m_key, frozen_cfg, num_layers, is_qwen3, tier)
            r = eval_or_load_cached(
                runner, pol, theo_eta, samples, cache_dir / f"{tier}_{m_key}.json",
                max_new_tokens=max_new_tokens, resume=resume,
            )
            tier_results[m_key] = r
            s = r["summary"]
            ret_pct = round(100.0 * r["avg_ci"]["mean"] / max(1e-6, full_avg), 2)
            print(
                f"  [{tier}:{m_key}] Avg={fmt_ci(r['avg_ci']['mean'], r['avg_ci']['half_width'])}% "
                f"(Ret={ret_pct}%) | eta={s['eta_GPU (%)']}% (theo {r['theo_eta_pct']}%) | "
                f"PCIe={s['PCIe (MiB)']} MiB | TPOT={s['TPOT (ms)']} ms | {r['elapsed_s']}s",
                flush=True,
            )

        # Compute paired bootstrap p-values of Ours Frozen vs EVERY other baseline in this tier
        ours_accs = tier_results["ours_frozen"]["session_mean_accs"]
        baseline_keys = [k for k in methods if k not in ("full_cache", "ours_frozen", "ours_p16_ref")]
        best_base_key = max(baseline_keys, key=lambda k: tier_results[k]["avg_ci"]["mean"])
        best_base_p = paired_bootstrap_test(
            ours_accs, tier_results[best_base_key]["session_mean_accs"], n_resamples=2000, seed=42
        )
        tier_stats: dict[str, Any] = {
            "strongest_baseline": best_base_key,
            "ours_vs_strongest_baseline": best_base_p,
            "ours_vs_all": {},
        }
        print(
            f"  [Paired Test {tier}] Ours Frozen vs Strongest Baseline ({best_base_key}): "
            f"diff={best_base_p['diff']:+.2f} pp, p={best_base_p['p_value']:.4g}",
            flush=True,
        )

        for m_key in methods:
            r = tier_results[m_key]
            s = r["summary"]
            p_str = "-"
            if m_key not in ("full_cache", "ours_frozen"):
                pt = paired_bootstrap_test(ours_accs, r["session_mean_accs"], n_resamples=2000, seed=42)
                tier_stats["ours_vs_all"][m_key] = pt
                p_str = f"p={pt['p_value']:.4g} ({pt['diff']:+.2f})"
            elif m_key == "ours_frozen":
                p_str = f"vs {best_base_key}: p={best_base_p['p_value']:.4g} ({best_base_p['diff']:+.2f})"

            ret_pct = round(100.0 * r["avg_ci"]["mean"] / max(1e-6, full_avg), 2)
            wtr_pct = round(compute_wtr(r["session_turn_accs"], full_res["session_turn_accs"]), 2)
            fd_pp = round(compute_future_drop(r["session_turn_accs"], full_res["session_turn_accs"]), 2)

            turn_cols: dict[str, Any] = {}
            for ti in range(1, 5):
                tk = f"turn_{ti}"
                if tk in r["turn_cis"]:
                    tc = r["turn_cis"][tk]
                    turn_cols[f"Turn {ti} (%)"] = round(tc["mean"], 2)

            row = {
                "Budget Tier": tier,
                "Method": r["method"],
                "Attn Backend": s["Attn Backend"],
                **turn_cols,
                "Avg Acc (95% CI %)": fmt_ci(r["avg_ci"]["mean"], r["avg_ci"]["half_width"]),
                "Retention (%)": ret_pct,
                "WTR (%)": wtr_pct,
                "Future Drop (pp)": fd_pp,
                "Theo eta (%)": r["theo_eta_pct"],
                "Meas eta (%)": s["eta_GPU (%)"],
                "Live Vis KV (MiB)": s["Live Vis KV (MiB)"],
                "CPU Shelf (MiB)": s["CPU Shelf (MiB)"],
                "Peak GPU (GiB)": s["Peak GPU (GiB)"],
                "Host RSS (GiB)": s["Host RSS (GiB)"],
                "PCIe (MiB)": s["PCIe (MiB)"],
                "TTFT (ms)": s["TTFT (ms)"],
                "TPOT (ms)": s["TPOT (ms)"],
                "Decode (tok/s)": s["Decode (tok/s)"],
                "Ours vs Row (p, Δpp)": p_str,
            }
            all_rows.append(row)

        stats_all["paired_tests"][tier] = tier_stats

    save_table_outputs(all_rows, out_dir, stem, extra_json=stats_all)


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch 2 Frozen Test Main Tables (3.1 & 3.2).")
    parser.add_argument("--model-path", type=str, default="/root/vlm/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--benchmark", type=str, required=True, choices=["mt-docvqa", "mt-vqav2", "mt-gqa", "mt-textvqa"])
    parser.add_argument("--json-path", type=Path, required=True)
    parser.add_argument("--frozen-config", type=Path, default=Path("configs/frozen_ch3.yaml"))
    parser.add_argument("--out-dir", type=Path, default=Path("/content/ch3_batch2"))
    parser.add_argument("--tiers", nargs="+", default=["standard", "tight"])
    parser.add_argument("--dev-size", type=int, default=200)
    parser.add_argument("--max-sessions", type=int, default=300)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--min-pixels", type=int, default=128 * 28 * 28)
    parser.add_argument("--max-pixels", type=int, default=1024 * 28 * 28)
    parser.add_argument("--include-p16-ref", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    model, proc = load_qwen_vl_backbone(
        model_path=args.model_path,
        device_str="cuda",
        dtype_str="bfloat16",
        min_pixels=args.min_pixels,
        max_pixels=args.max_pixels,
    )
    runner = MultiTurnSessionRunner(model, proc, max_new_tokens=args.max_new_tokens)

    bm_map = {
        "mt-docvqa": "MT-DocVQA",
        "mt-textvqa": "MT-TextVQA",
        "mt-vqav2": "MT-VQA-v2",
        "mt-gqa": "MT-GQA",
    }
    bm_label = bm_map[args.benchmark]
    run_frozen_main_table(
        runner=runner,
        benchmark=bm_label,
        json_path=args.json_path,
        frozen_yaml=args.frozen_config,
        out_dir=args.out_dir,
        tiers=args.tiers,
        dev_size=args.dev_size,
        max_sessions=args.max_sessions,
        max_new_tokens=args.max_new_tokens,
        include_p16_ref=args.include_p16_ref,
        resume=args.resume,
    )
    elapsed_min = round((time.perf_counter() - t0) / 60.0, 2)
    print(f"\n[{_ts()}] === BATCH 2 MAIN ({bm_label}) COMPLETED in {elapsed_min} min ===", flush=True)


if __name__ == "__main__":
    main()
