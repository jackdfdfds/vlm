"""Shared model loading, warm-up, standardized MiB/GiB table formatting, and JSON/CSV export."""
from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from tabulate import tabulate
from transformers import AutoProcessor

from vlm_shelf.baselines.pruning_baselines import FullCachePolicy
from vlm_shelf.datasets.mt_vqa_gqa_convbench import MultiTurnSessionSample
from vlm_shelf.datasets.scoring import score_turn
from vlm_shelf.engine.session_runner import MultiTurnSessionRunner
from vlm_shelf.env_utils import (
    resolve_attn_implementation,
    resolve_device,
    resolve_dtype,
    resolve_model_path,
)


def load_qwen_vl_backbone(
    model_path: str,
    device_str: str = "auto",
    dtype_str: str = "bfloat16",
    min_pixels: int = 128 * 28 * 28,
    max_pixels: int = 256 * 28 * 28,
) -> tuple[torch.nn.Module, Any]:
    """Load frozen Qwen2.5-VL or Qwen3-VL model & processor cleanly on CPU or GPU."""
    resolved_path = resolve_model_path(model_path)
    device = resolve_device(device_str)
    dtype = resolve_dtype(dtype_str, device)
    attn_impl = resolve_attn_implementation(device)

    name_l = resolved_path.lower()
    if "qwen3" in name_l:
        from transformers import Qwen3VLForConditionalGeneration as ModelCls
    else:
        from transformers import Qwen2_5_VLForConditionalGeneration as ModelCls

    print(
        f"[Loader] Loading {resolved_path} on device={device}, dtype={dtype}, attn={attn_impl}, "
        f"pixels=[{min_pixels}, {max_pixels}]"
    )
    processor = AutoProcessor.from_pretrained(
        resolved_path,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
    )
    model = ModelCls.from_pretrained(
        resolved_path,
        dtype=dtype,
        attn_implementation=attn_impl,
        low_cpu_mem_usage=True,
    )
    model.to(device)
    model.eval()
    return model, processor


def warmup_runner(
    runner: MultiTurnSessionRunner,
    sample: MultiTurnSessionSample,
    warmup_runs: int = 1,
) -> None:
    """Execute warm-up forward passes prior to timed measurements (Manual Sec 三.3)."""
    if warmup_runs <= 0:
        return
    pol = FullCachePolicy()
    for _ in range(warmup_runs):
        runner.run_session(pol, sample.turns[:1], session_id="warmup", max_new_tokens=4)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def evaluate_policy_on_samples(
    runner: MultiTurnSessionRunner,
    policy: Any,
    samples: list[MultiTurnSessionSample],
    max_new_tokens: int = 32,
    report_oom: bool = False,
    include_geometry_stats: bool = False,
    include_pcie_detail: bool = False,
) -> dict[str, Any]:
    """Evaluate a single policy across multi-turn sessions with graceful CUDA OOM handling."""
    per_turn_scores: dict[int, list[float]] = {}
    session_turn_accs: list[list[float]] = []
    session_retentions: list[torch.Tensor] = []
    session_turn_active_masks: list[list[torch.Tensor]] = []
    profiles: list[dict[str, float | str]] = []
    oracle_recalls: list[float] = []
    pcie_bloats: list[float] = []
    head_overlaps: list[float] = []
    cross_kv_uniques: list[float] = []
    geom_records: list[dict[str, float]] = []
    arkvale_miss_rates: list[float] = []
    raw_outputs: list[dict[str, Any]] = []
    oom_count = 0
    oom_flags: list[bool] = []
    attn_backends: list[str] = []
    last_config_switches: dict[str, Any] | None = None

    for s in samples:
        try:
            out = runner.run_session(
                policy=policy,
                turns=s.turns,
                session_id=s.session_id,
                max_new_tokens=max_new_tokens,
            )
        except torch.cuda.OutOfMemoryError:
            oom_count += 1
            oom_flags.append(True)
            policy.reset(runner.adapter, batch_size=1)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            t_accs = [0.0] * len(s.turns)
            for t_idx in range(len(s.turns)):
                per_turn_scores.setdefault(t_idx, []).append(0.0)
            session_turn_accs.append(t_accs)
            session_retentions.append(torch.zeros((1,), dtype=torch.float32))
            session_turn_active_masks.append([torch.zeros((1,), dtype=torch.float32) for _ in s.turns])
            raw_outputs.append({"session_id": s.session_id, "oom": True, "turns": []})
            print(f"[OOM] Policy '{policy.name}' hit CUDA OOM on session {s.session_id}", flush=True)
            continue

        oom_flags.append(False)
        t_accs = []
        turn_logs = []
        for t_in, t_out in zip(s.turns, out.turns):
            sc = score_turn(t_out.prediction, t_in.ground_truth, task_type=s.task_type)
            t_accs.append(sc)
            per_turn_scores.setdefault(t_out.turn_idx, []).append(sc)
            turn_logs.append(
                {
                    "turn": t_out.turn_idx + 1,
                    "question": t_in.question,
                    "gt": t_in.ground_truth,
                    "pred": t_out.prediction,
                    "score": round(sc * 100.0, 2),
                }
            )
        session_turn_accs.append(t_accs)
        session_retentions.append(out.retained_visual_mask)
        session_turn_active_masks.append(out.turn_active_visual_masks)
        flat_p = out.profile.to_flat_dict()
        profiles.append(flat_p)
        attn_backends.append(str(flat_p.get("attn_backend", "sdpa")))

        ed = out.extra_diagnostics
        if ed.get("oracle_page_recall") is not None:
            oracle_recalls.append(float(ed["oracle_page_recall"]))
        if ed.get("pcie_bloat_ratio") is not None:
            pcie_bloats.append(float(ed["pcie_bloat_ratio"]))
        if ed.get("head_overlap_pct") is not None:
            head_overlaps.append(float(ed["head_overlap_pct"]))
        if ed.get("cross_kv_unique_pages") is not None:
            cross_kv_uniques.append(float(ed["cross_kv_unique_pages"]))
        if ed.get("geometry_stats") is not None:
            geom_records.append(dict(ed["geometry_stats"]))
        if ed.get("page_miss_rate_pct") is not None:
            arkvale_miss_rates.append(float(ed["page_miss_rate_pct"]))
        if ed.get("config_switches") is not None:
            last_config_switches = dict(ed["config_switches"])

        raw_outputs.append(
            {
                "session_id": s.session_id,
                "oom": False,
                "turns": turn_logs,
                "profile": flat_p,
                "extra": {
                    k: v
                    for k, v in ed.items()
                    if k != "last_selected_pages_by_group"
                },
            }
        )

    # Release KV references cleanly between policies
    policy.reset(runner.adapter, batch_size=1)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    def _mean(key: str) -> float:
        vals = [float(p.get(key, 0.0)) for p in profiles]
        return sum(vals) / max(1, len(vals))

    turn_avgs = {
        f"Turn {t + 1} (%)": round(100.0 * sum(vals) / max(1, len(vals)), 2)
        for t, vals in sorted(per_turn_scores.items())
    }
    all_flat = [sc for sess in session_turn_accs for sc in sess]
    avg_acc = round(100.0 * sum(all_flat) / max(1, len(all_flat)), 2)

    backend_str = (
        "masked_sdpa"
        if "masked_sdpa" in attn_backends
        else (attn_backends[0] if attn_backends else "sdpa")
    )

    summary: dict[str, Any] = {
        "Method": policy.name,
        "Attn Backend": backend_str,
        **turn_avgs,
        "Avg Acc (%)": avg_acc,
        "eta_GPU (%)": round(_mean("eta_gpu_measured") * 100.0, 2),
        "Live Vis KV (MiB)": round(_mean("live_visual_kv_mb"), 2),
        "CPU Shelf (MiB)": round(_mean("cpu_shelf_mb"), 2),
        "Peak GPU (GiB)": round(_mean("peak_gpu_mem_gb"), 3),
        "Host RSS (GiB)": round(_mean("peak_host_rss_gb"), 2),
        "TTFT (ms)": round(_mean("ttft_ms"), 1),
        "TPOT (ms)": round(_mean("tpot_ms"), 1),
        "Decode (tok/s)": round(_mean("decode_tokens_per_sec"), 1),
        "Session E2E (ms)": round(_mean("session_e2e_ms"), 1),
        "PCIe (MiB)": round(_mean("pcie_total_mb"), 2),
        "PCIe Transfers": round(_mean("pcie_transfer_count"), 1),
        "Unique Pages": round(_mean("unique_pages_transferred"), 1),
    }
    if report_oom or oom_count > 0:
        summary["OOM Rate (%)"] = round(100.0 * oom_count / max(1, len(samples)), 2)
    if oracle_recalls:
        summary["Page Recall@K (%)"] = round(100.0 * sum(oracle_recalls) / len(oracle_recalls), 2)
    if pcie_bloats:
        summary["PCIe Page Bloat"] = round(sum(pcie_bloats) / len(pcie_bloats), 2)
    if include_pcie_detail:
        if cross_kv_uniques:
            summary["Cross-KV Unique"] = round(sum(cross_kv_uniques) / len(cross_kv_uniques), 2)
        if head_overlaps:
            summary["Head Overlap (%)"] = round(sum(head_overlaps) / len(head_overlaps), 1)
        summary["Overfetch (MiB)"] = round(_mean("pcie_overfetch_mb"), 2)
    if arkvale_miss_rates:
        summary["Miss Rate (%)"] = round(sum(arkvale_miss_rates) / len(arkvale_miss_rates), 1)
    if include_geometry_stats and geom_records:
        summary["dH mean/p95/max"] = (
            f"{sum(g['dh_mean'] for g in geom_records)/len(geom_records):.2f}/"
            f"{sum(g['dh_p95'] for g in geom_records)/len(geom_records):.2f}/"
            f"{max(g['dh_max'] for g in geom_records):.2f}"
        )
        summary["dW mean/p95/max"] = (
            f"{sum(g['dw_mean'] for g in geom_records)/len(geom_records):.2f}/"
            f"{sum(g['dw_p95'] for g in geom_records)/len(geom_records):.2f}/"
            f"{max(g['dw_max'] for g in geom_records):.2f}"
        )
        summary["Tiny Img (%)"] = round(
            sum(g["tiny_image_pct"] for g in geom_records) / len(geom_records), 2
        )

    return {
        "summary": summary,
        "session_turn_accs": session_turn_accs,
        "per_session_recalls": oracle_recalls,
        "session_retentions": session_retentions,
        "session_turn_active_masks": session_turn_active_masks,
        "oom_flags": oom_flags,
        "raw_outputs": raw_outputs,
        "oom_count": oom_count,
        "config_switches": last_config_switches,
    }


def save_table_outputs(rows: list[dict[str, Any]], out_dir: Path, stem: str, extra_json: Any = None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    csv_path = out_dir / f"{stem}.csv"
    md_path = out_dir / f"{stem}.md"
    json_path = out_dir / f"{stem}.json"

    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    md_str = tabulate(df, headers="keys", tablefmt="github", showindex=False)
    md_path.write_text(md_str + "\n", encoding="utf-8")

    payload = {"table": rows}
    if extra_json is not None:
        payload["details"] = extra_json
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(f"\n=== Saved {stem} -> {csv_path} ===")
    print(md_str)
