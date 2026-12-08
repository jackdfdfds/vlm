#!/usr/bin/env python3
"""Chapter 4 Feasibility Gates G1 & G2 + Real Qwen3-VL Exp 3.0-D Byte-Level eta Audit.

Strictly implements `实验执行手册_第3-4章_修订版.md` Sections 3.0-D & 4.0 (G1, G2):
  1. Real `Qwen3-VL-4B-Thinking` Exp 3.0-D Byte-Level `eta_GPU` Audit (`L=36, L0=4` DeepStack):
     - Prints Shallow, Anchors, Routed, Directory, TinyImg (MiB), Realized Anc/Rtd (%),
       Theoretical vs Measured `eta_GPU (%)` & Delta (pp) on both normal high-res charts and
       ultra-small (`< 16` tokens) images, explaining the legacy 31.5% vs 28.36% discrepancy.
  2. Chapter 4 Gate G2 (Visual KV vs Long-CoT Text KV Share Accounting on `CharXiv Dev-50`):
     - Empirically measures visual vs text+thinking CoT token distributions on `CharXiv Dev (N=50)`
       with `Qwen3-VL-4B-Thinking`, plus 4-chart + CoT and 8-chart + medium-answer regimes!
  3. Chapter 4 Gate G1 (Step-by-Step Output Entropy `H_t` Validity on `CharXiv Dev-50`):
     - Runs `Qwen3-VL-4B-Thinking` + `Full Cache` on Image-ID-isolated `CharXiv Dev (N=50, overlap=0)`.
     - At every decode step `t`, records full-vocabulary Shannon output entropy `H_t` (pre-truncation),
       causal online EMA excess entropy `z_t`, exact step `t+1` visual attention top-K page sets `S_{t+1}^*`
       across all 4 deep layer groups, AND actual `SpatialShelf` (`P=4 + INT8 Dir`, `gamma=1.0`, `LSE`)
       directory-routed page selections `S_hat_{t+1}`!
     - Computes AUROC (with 95% session bootstrap CI) of `H_t` and `z_t` predicting focus drift `d_t > tau`,
       and compares equal-trigger-budget `Page Recall@K (%)` across `Turn-Prefill Only`, `Random Trigger`,
       `Fixed-Interval Trigger`, `Raw Entropy Trigger (t->t+1)`, and `EMA Entropy Trigger (t->t+1)`.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import io
import json
import math
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image

from experiments.ch3.common import load_qwen_vl_backbone, save_table_outputs
from vlm_shelf.baselines import SpatialShelfCh3Policy
from vlm_shelf.config import SpatialShelfConfig, load_frozen_ch3_config
from vlm_shelf.engine.backbone_adapter import sdpa_or_flash_attention
from vlm_shelf.engine.session_runner import MultiTurnSessionRunner, TurnInput
from vlm_shelf.metrics.stats import bootstrap_ci_95, fmt_ci, paired_bootstrap_test
from vlm_shelf.mrope import SessionPositionTracker, score_pages_with_bounds
from vlm_shelf.shelf_cache import SpatialShelfMemory


def _ts() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def compute_binary_auroc(scores: Sequence[float] | np.ndarray, labels: Sequence[int] | np.ndarray) -> float:
    """Exact rank-based (Mann-Whitney U) AUROC with tie handling (zero sklearn dependency)."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    valid = np.isfinite(s)
    s, y = s[valid], y[valid]
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]
    n = len(s_sorted)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_rank
        i = j
    pos_rank_sum = float(ranks[y_sorted == 1].sum())
    u_stat = pos_rank_sum - (n_pos * (n_pos + 1)) / 2.0
    return float(u_stat / (n_pos * n_neg))


def load_isolated_charxiv_split(
    parquet_path: Path,
    split: str = "dev",
    dev_size: int = 200,
    max_sessions: int = 50,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Deterministically split CharXiv val.parquet by `original_id` into disjoint Dev & Test."""
    rows = pq.read_table(parquet_path).to_pylist()
    grouped: dict[str, list[dict[str, Any]]] = {}
    for idx, r in enumerate(rows):
        q = str(r.get("reasoning_q", "")).strip()
        img_d = r.get("image")
        if not q or not isinstance(img_d, dict) or not img_d.get("bytes"):
            continue
        iid = str(r.get("original_id") or r.get("figure_path") or idx).strip()
        grouped.setdefault(iid, []).append(
            {
                "row_idx": idx,
                "image_id": iid,
                "figure_path": str(r.get("figure_path", f"chart_{idx}")),
                "image_bytes": img_d["bytes"],
                "question": q,
                "answer": str(r.get("reasoning_a", "")).strip(),
                "category": str(r.get("category", "")),
            }
        )

    sorted_ids = sorted(
        grouped.keys(),
        key=lambda x: hashlib.sha256(f"{seed}:{x}".encode("utf-8")).hexdigest(),
    )
    dev_recs, test_recs = [], []
    dev_ids, test_ids = set(), set()
    for iid in sorted_ids:
        if len(dev_recs) < dev_size:
            dev_recs.extend(grouped[iid])
            dev_ids.add(iid)
        else:
            test_recs.extend(grouped[iid])
            test_ids.add(iid)

    assert dev_ids.isdisjoint(test_ids), "DATA LEAKAGE in CharXiv Dev/Test split!"
    chosen = (dev_recs if split == "dev" else test_recs)[:max_sessions]
    meta = {
        "total_charts": len(rows),
        "unique_arxiv_ids": len(grouped),
        "dev_charts": len(dev_recs),
        "test_charts": len(test_recs),
        "overlap_count": len(dev_ids & test_ids),
        "returned_split": split,
        "returned_sessions": len(chosen),
    }
    return chosen, meta


# ---------------------------------------------------------------------------
# 1. Real Qwen3-VL Exp 3.0-D Byte-Level eta_GPU Component Audit
# ---------------------------------------------------------------------------
def run_real_qwen3_eta_audit(
    runner: MultiTurnSessionRunner,
    charxiv_recs: list[dict[str, Any]],
    out_dir: Path,
) -> None:
    print(f"\n[{_ts()}] === [Exp 3.0-D Real Qwen3-VL] Byte-Level eta_GPU Audit (L={runner.adapter.meta.num_layers}) ===", flush=True)
    num_layers = runner.adapter.meta.num_layers
    is_qwen3 = runner.adapter.meta.is_qwen3_vl
    assert is_qwen3, "Expected Qwen3-VL backbone for real Qwen3 3.0-D audit!"

    normal_imgs = [Image.open(io.BytesIO(r["image_bytes"])).convert("RGB") for r in charxiv_recs[:5]]
    tiny_img = normal_imgs[0].resize((84, 84), Image.Resampling.LANCZOS)

    configs = [
        ("Qwen3-VL P=16 Std (8%+10%, bf16 dir, Normal Charts)", normal_imgs, False, SpatialShelfConfig(rho_a=0.08, rho_r=0.10, page_h=4, page_w=4, directory_int8=False, horiz_continuation_weight=0.0)),
        ("Qwen3-VL P=16 Tight (5%+5%, bf16 dir, Normal Charts)", normal_imgs, False, SpatialShelfConfig(rho_a=0.05, rho_r=0.05, page_h=4, page_w=4, directory_int8=False, horiz_continuation_weight=0.0)),
        ("Qwen3-VL P=4 Frozen Std (8%+8.3%, INT8 dir, Normal Charts)", normal_imgs, False, SpatialShelfConfig(rho_a=0.08, rho_r=0.083, page_h=2, page_w=2, directory_int8=True, ellipsoid_beta=1.0, exact_prefill_turn_routing=True, horiz_continuation_weight=0.0)),
        ("Qwen3-VL P=4 Frozen Tight (5%+3.9%, INT8 dir, Normal Charts)", normal_imgs, False, SpatialShelfConfig(rho_a=0.05, rho_r=0.039, page_h=2, page_w=2, directory_int8=True, ellipsoid_beta=1.0, exact_prefill_turn_routing=True, horiz_continuation_weight=0.0)),
        ("Qwen3-VL P=16 Std on Tiny Image (<16 tok -> 100% Anchor)", [tiny_img], True, SpatialShelfConfig(rho_a=0.08, rho_r=0.10, page_h=4, page_w=4, directory_int8=False, horiz_continuation_weight=0.0)),
    ]

    ip = getattr(runner.processor, "image_processor", None)
    orig_min_px = getattr(ip, "min_pixels", None) if ip is not None else None
    orig_short = (ip.size.get("shortest_edge") if (ip is not None and isinstance(getattr(ip, "size", None), dict)) else None)

    rows = []
    for label, imgs, is_tiny_probe, cfg in configs:
        if ip is not None:
            target_min = 4 * 28 * 28 if is_tiny_probe else (orig_min_px or 256 * 28 * 28)
            if hasattr(ip, "min_pixels"):
                ip.min_pixels = target_min
            if isinstance(getattr(ip, "size", None), dict) and "shortest_edge" in ip.size:
                ip.size["shortest_edge"] = target_min
        pol = SpatialShelfCh3Policy(config=cfg, name=label)
        ms_list = []
        for im in imgs:
            turns = [TurnInput(question="State the chart title briefly.", new_images=[im])]
            out = runner.run_session(pol, turns, session_id="q3_eta", max_new_tokens=8)
            ms = out.extra_diagnostics.get("memory_stats")
            if isinstance(ms, dict):
                ms_list.append(ms)
        pol.reset(runner.adapter, batch_size=1)

        def _avg(k: str) -> float:
            return sum(float(m.get(k, 0.0)) for m in ms_list) / max(1, len(ms_list))

        theo = round(cfg.theoretical_eta_gpu(num_layers=num_layers, is_qwen3_vl=True) * 100.0, 2)
        meas = round(_avg("eta_gpu_measured") * 100.0, 2)
        rows.append(
            {
                "Config": label,
                "L / L0": f"{num_layers} / {cfg.resolve_shallow_layers(num_layers, True)}",
                "Full Vis (MiB)": round(_avg("full_visual_kv_mb"), 3),
                "Shallow (MiB)": round(_avg("shallow_vis_mb"), 3),
                "Anchors (MiB)": round(_avg("anchor_vis_mb"), 3),
                "Routed (MiB)": round(_avg("active_routed_vis_mb"), 3),
                "Directory (MiB)": round(_avg("gpu_directory_mb"), 3),
                "TinyImg (MiB)": round(_avg("tiny_img_anchor_mb"), 3),
                "Real Anc (%)": round(_avg("actual_anchor_pct"), 2),
                "Real Rtd (%)": round(_avg("actual_routed_pct"), 2),
                "Theo eta (%)": theo,
                "Meas eta (%)": meas,
                "Delta (pp)": round(meas - theo, 2),
            }
        )
    if ip is not None:
        if orig_min_px is not None and hasattr(ip, "min_pixels"):
            ip.min_pixels = orig_min_px
        if orig_short is not None and isinstance(getattr(ip, "size", None), dict) and "shortest_edge" in ip.size:
            ip.size["shortest_edge"] = orig_short
    save_table_outputs(rows, out_dir, "b3_exp3_0d_real_qwen3_vl_eta_audit")


# ---------------------------------------------------------------------------
# 2 & 3. Chapter 4 Gates G1 (Entropy Validity) & G2 (Visual KV Share)
# ---------------------------------------------------------------------------
@torch.inference_mode()
def trace_single_charxiv_thinking_session(
    runner: MultiTurnSessionRunner,
    frozen_cfg: SpatialShelfConfig,
    image_pil: Image.Image,
    question: str,
    max_new_tokens: int = 768,
    seed: int = 42,
) -> dict[str, Any]:
    """Run authentic Full-Cache Qwen3-VL-4B-Thinking generation while tracing per-step:
      - Full-vocabulary pre-truncation Shannon output entropy `H_t` (nats),
      - Exact step-t visual attention top-K non-anchor page indices `S_t^*` across 4 layer groups,
      - Real `SpatialShelf` (`P=4+INT8`, `gamma=1.0`, `LSE`) directory-scored top-K pages `S_hat_t`!
    """
    adapter = runner.adapter
    device = adapter.device
    dtype = adapter.dtype
    num_layers = adapter.meta.num_layers
    h_kv = adapter.meta.num_kv_heads
    h_q = adapter.meta.num_q_heads
    g_gqa = h_q // h_kv
    dim = adapter.meta.head_dim

    # Build SpatialShelfMemory ONLY to construct the authentic 2D Morton page layout & INT8 directory!
    shelf = SpatialShelfMemory(
        num_layers=num_layers,
        num_kv_heads=h_kv,
        num_q_heads=h_q,
        head_dim=dim,
        dtype=dtype,
        device=device,
        config=frozen_cfg,
        is_qwen3_vl=adapter.meta.is_qwen3_vl,
        batch_size=1,
    )
    pos_tracker = SessionPositionTracker(
        batch_size=1,
        spatial_merge_size=adapter.meta.spatial_merge_size,
        image_token_id=adapter.meta.image_token_id,
        vision_start_token_id=adapter.meta.vision_start_token_id,
        device=device,
    )

    # Full Cache KV storage per layer: list of (K_post, V)
    full_k: list[torch.Tensor] = [None] * num_layers  # type: ignore[list-item]
    full_v: list[torch.Tensor] = [None] * num_layers  # type: ignore[list-item]

    # 1. Image prefix forward (Full Cache + Shelf directory build)
    prepend = torch.cat([runner._sys_prefix_ids, runner._user_start_ids], dim=1)
    img_ids, pixel_values, image_grid_thw = runner._prepare_image_segment(image_pil, prepend_ids=prepend)
    seg_pos = pos_tracker.advance_multimodal_segment(img_ids, image_grid_thw=image_grid_thw)
    inputs_embeds, visual_pos_masks, deepstack_embeds, _ = adapter.build_multimodal_embeds(
        input_ids=img_ids, pixel_values=pixel_values, image_grid_thw=image_grid_thw
    )
    s_vis, e_vis, (_, llm_h, llm_w) = seg_pos.visual_spans[0]
    n_vis = e_vis - s_vis
    shelf.prepare_new_image(
        grid_h=llm_h,
        grid_w=llm_w,
        vis_pos_ids_3d=seg_pos.position_ids_3d[:, :, s_vis:e_vis],
        rotary_emb=adapter.rotary_emb,
    )

    cos, sin = adapter.rotary_emb(inputs_embeds, seg_pos.position_ids_3d)
    hidden = inputs_embeds
    for l_idx in range(num_layers):
        layer = adapter.lm.layers[l_idx]
        normed = layer.input_layernorm(hidden)
        q_pre, q_post, k_pre, k_post, v = adapter.project_qkv(l_idx, normed, cos, sin)
        shelf.ingest_image_layer_kv(
            l_idx,
            k_pre_vis=k_pre[:, :, s_vis:e_vis, :],
            k_post_vis=k_post[:, :, s_vis:e_vis, :],
            v_vis=v[:, :, s_vis:e_vis, :],
        )
        full_k[l_idx] = k_post
        full_v[l_idx] = v
        attn_out = sdpa_or_flash_attention(q_post, k_post, v, scaling=float(layer.self_attn.scaling), past_len=0)
        hidden = adapter.finish_decoder_layer(
            l_idx, hidden, attn_out, visual_pos_masks=visual_pos_masks, deepstack_visual_embeds=deepstack_embeds
        )
    shelf.commit_pending_image()

    # Keep GPU copies of paged non-anchor K_post at the 4 group entry layers for 0.05ms exact oracle check!
    entry_layers = sorted(shelf.entry_to_group_idx.keys())
    page_size = shelf.effective_page_size
    n_pages = shelf.directories[0].num_pages
    k_routed = max(1, min(n_pages, int(math.ceil((frozen_cfg.rho_r * n_vis) / max(1, page_size)))))
    gpu_paged_k_post: dict[int, torch.Tensor] = {}
    gpu_paged_valid: Optional[torch.Tensor] = (
        shelf.valid_mask_pages.to(device=device) if shelf.valid_mask_pages is not None else None
    )
    for el in entry_layers:
        # shelf.cpu_shelf_k[el] is (1, H_kv, N_pages * P, D)
        ck = shelf.cpu_shelf_k[el]
        assert ck is not None
        gpu_paged_k_post[el] = ck.to(device=device, dtype=dtype).view(1, h_kv, n_pages, page_size, dim)

    def _oracle_and_dir_pages(
        el: int,
        q_pre_step: torch.Tensor,
        q_post_step: torch.Tensor,
        past_k_non_vis_len: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(oracle_topk, dir_topk)` each shaped `(H_kv, K)` int16 at entry layer `el`."""
        g_idx = shelf.entry_to_group_idx[el]
        g_dir = shelf.directories[g_idx]
        scaling = float(adapter.lm.layers[el].self_attn.scaling)

        # 1. Resident sink LSE (prefix + spatial anchors + generated/query text keys)
        qf = q_post_step.float().view(1, h_kv, g_gqa, -1, dim)  # (1, H_kv, G, Q, D)
        k_full = full_k[el]
        anc_k = shelf.anchor_k[el]
        txt_parts = [k_full[:, :, :s_vis, :]]
        if anc_k is not None:
            txt_parts.append(anc_k)
        if past_k_non_vis_len > e_vis:
            txt_parts.append(k_full[:, :, e_vis:past_k_non_vis_len, :])
        k_res = torch.cat(txt_parts, dim=2).float()
        res_logits = torch.einsum("bhgqd,bhkd->bhgqk", qf, k_res) * scaling
        ctx_lse = torch.logsumexp(res_logits, dim=-1)  # (1, H_kv, G, Q)

        # 2. Exact canonical full-context attention Oracle (matches gqa_router.compute_oracle_page_recall!)
        kf = gpu_paged_k_post[el].float()  # (1, H_kv, N_p, P, D)
        dots = torch.einsum("bhgqd,bhpsd->bhgqps", qf, kf) * scaling
        if gpu_paged_valid is not None:
            dots = dots.masked_fill(~gpu_paged_valid.view(1, 1, 1, 1, n_pages, page_size), float("-inf"))
        flat_dots = dots.reshape(1, h_kv, g_gqa, qf.shape[3], n_pages * page_size)
        vis_lse = torch.logsumexp(flat_dots, dim=-1, keepdim=True)
        tot_lse = torch.logaddexp(ctx_lse.unsqueeze(-1), vis_lse)
        probs = torch.exp(flat_dots - tot_lse).view(1, h_kv, g_gqa, qf.shape[3], n_pages, page_size)
        if gpu_paged_valid is not None:
            probs = probs * gpu_paged_valid.view(1, 1, 1, 1, n_pages, page_size).float()
        page_mass = probs.sum(dim=-1).mean(dim=(2, 3)).squeeze(0)  # (H_kv, N_p)
        ora_top = torch.topk(page_mass, k=k_routed, dim=-1).indices.to(torch.int16).cpu()

        # 3. Authentic SpatialShelf directory score (INT8 Pre-RoPE [m,M] + Inv-MRoPE ellipsoid + Sink LSE)
        use_softmax_cal = (
            (frozen_cfg.bound_mode == "ellipsoid")
            if frozen_cfg.use_query_softmax is None
            else bool(frozen_cfg.use_query_softmax)
        )
        sink_lse = ctx_lse if (use_softmax_cal and frozen_cfg.use_sink_calibration) else None

        p_scores_hq = score_pages_with_bounds(
            q_tilde=q_post_step,
            q_pre=q_pre_step,
            m_pre=g_dir.get_m_pre(dtype),
            M_pre=g_dir.get_M_pre(dtype),
            cos_bar=g_dir.cos_bar,
            sin_bar=g_dir.sin_bar,
            scorer_mode=frozen_cfg.scorer_mode,
            bound_mode=frozen_cfg.bound_mode,
            normalize_per_query_softmax=use_softmax_cal,
            ellipsoid_beta=frozen_cfg.ellipsoid_beta,
            sink_lse=sink_lse,
            query_agg_mode=frozen_cfg.query_agg_mode if q_post_step.shape[2] > 1 else "mean",
        )  # (1, H_q, N_p)
        p_scores_kv = p_scores_hq.view(1, h_kv, g_gqa, n_pages).mean(dim=2).squeeze(0)
        dir_top = torch.topk(p_scores_kv, k=k_routed, dim=-1).indices.to(torch.int16).cpu()
        return ora_top, dir_top

    # 2. Query Prefill (using official chat_template generation suffix so Qwen3-Thinking `<think>\n` is exact!)
    q_prompt = f"{question}\nThink step by step and end with 'Final Answer: <concise answer>'."
    try:
        tpl_probe = runner.tokenizer.apply_chat_template(
            [{"role": "user", "content": "__MARKER_Q__"}], tokenize=False, add_generation_prompt=True
        )
        asst_suffix_str = tpl_probe.split("__MARKER_Q__", 1)[1]
        asst_suffix_ids = runner._encode_text(asst_suffix_str)
    except Exception:
        asst_suffix_ids = runner._assistant_start_ids
    q_body = runner._encode_text(q_prompt)
    q_full_ids = torch.cat([q_body, asst_suffix_ids], dim=1)
    q_pos = pos_tracker.advance_text_tokens(int(q_full_ids.shape[1]))
    q_embeds = adapter.vl_model.get_input_embeddings()(q_full_ids)
    cos_q, sin_q = adapter.rotary_emb(q_embeds, q_pos)
    hidden = q_embeds

    prefill_ora_groups = []
    prefill_dir_groups = []
    for l_idx in range(num_layers):
        layer = adapter.lm.layers[l_idx]
        normed = layer.input_layernorm(hidden)
        q_pre, q_post, _, k_post, v = adapter.project_qkv(l_idx, normed, cos_q, sin_q)
        past_len = int(full_k[l_idx].shape[2])
        full_k[l_idx] = torch.cat([full_k[l_idx], k_post], dim=2)
        full_v[l_idx] = torch.cat([full_v[l_idx], v], dim=2)
        if l_idx in gpu_paged_k_post:
            ora_p, dir_p = _oracle_and_dir_pages(l_idx, q_pre, q_post, int(full_k[l_idx].shape[2]))
            prefill_ora_groups.append(ora_p)
            prefill_dir_groups.append(dir_p)
        attn_out = sdpa_or_flash_attention(
            q_post, full_k[l_idx], full_v[l_idx], scaling=float(layer.self_attn.scaling), past_len=past_len
        )
        hidden = adapter.finish_decoder_layer(l_idx, hidden, attn_out)

    # 3. Step-by-step Thinking Decode with fixed seed sampling (T=0.6, top_p=0.95, top_k=20)
    gen_rng = torch.Generator(device=device)
    gen_rng.manual_seed(seed)
    eos_set = set(adapter.meta.eos_token_ids)

    def _sample_and_entropy(logits_1d: torch.Tensor) -> tuple[int, float]:
        # Full-vocab pre-truncation Shannon entropy H_t (Manual Sec 4.0 G1!)
        lf = logits_1d.float()
        log_p = torch.log_softmax(lf, dim=-1)
        ent = float(-(log_p.exp() * log_p).sum().item())
        # Official Qwen3-Thinking sampling (T=0.6, top_k=20, top_p=0.95)
        scaled = lf / 0.6
        top_vals, top_idx = torch.topk(scaled, k=20, dim=-1)
        probs = torch.softmax(top_vals, dim=-1)
        csum = torch.cumsum(probs, dim=-1)
        mask = (csum - probs) > 0.95
        probs = probs.masked_fill(mask, 0.0)
        probs = probs / probs.sum()
        pick = int(torch.multinomial(probs, num_samples=1, generator=gen_rng).item())
        return int(top_idx[pick].item()), ent

    logits0 = adapter.compute_logits(hidden[:, -1:, :])[0, -1]
    next_tok, ent0 = _sample_and_entropy(logits0)

    entropies: list[float] = [ent0]
    # step 0 corresponds to prefill query -> first token generation; subsequent steps 1..T-1 are decode steps
    step_ora_list: list[torch.Tensor] = [torch.stack(prefill_ora_groups, dim=0)]  # (G, H_kv, K)
    step_dir_list: list[torch.Tensor] = [torch.stack(prefill_dir_groups, dim=0)]
    gen_ids: list[int] = [next_tok]

    for _ in range(max_new_tokens - 1):
        if next_tok in eos_set:
            break
        tok_t = torch.tensor([[next_tok]], dtype=torch.long, device=device)
        d_pos = pos_tracker.advance_text_tokens(1)
        d_emb = adapter.vl_model.get_input_embeddings()(tok_t)
        cos_d, sin_d = adapter.rotary_emb(d_emb, d_pos)
        hidden = d_emb
        cur_ora = []
        cur_dir = []
        for l_idx in range(num_layers):
            layer = adapter.lm.layers[l_idx]
            normed = layer.input_layernorm(hidden)
            q_pre, q_post, _, k_post, v = adapter.project_qkv(l_idx, normed, cos_d, sin_d)
            past_len = int(full_k[l_idx].shape[2])
            full_k[l_idx] = torch.cat([full_k[l_idx], k_post], dim=2)
            full_v[l_idx] = torch.cat([full_v[l_idx], v], dim=2)
            if l_idx in gpu_paged_k_post:
                ora_p, dir_p = _oracle_and_dir_pages(l_idx, q_pre, q_post, int(full_k[l_idx].shape[2]))
                cur_ora.append(ora_p)
                cur_dir.append(dir_p)
            attn_out = sdpa_or_flash_attention(
                q_post, full_k[l_idx], full_v[l_idx], scaling=float(layer.self_attn.scaling), past_len=past_len
            )
            hidden = adapter.finish_decoder_layer(l_idx, hidden, attn_out)

        step_ora_list.append(torch.stack(cur_ora, dim=0))
        step_dir_list.append(torch.stack(cur_dir, dim=0))
        logits_t = adapter.compute_logits(hidden[:, -1:, :])[0, -1]
        next_tok, ent_t = _sample_and_entropy(logits_t)
        entropies.append(ent_t)
        gen_ids.append(next_tok)

    total_seq_len = int(full_k[0].shape[2])
    text_tokens = total_seq_len - n_vis
    pred_txt = runner.tokenizer.decode([t for t in gen_ids if t not in eos_set], skip_special_tokens=True)

    # Free GPU tensors cleanly
    del full_k, full_v, gpu_paged_k_post, shelf
    return {
        "n_vis_tokens": n_vis,
        "n_text_tokens": text_tokens,
        "n_gen_tokens": len(gen_ids),
        "n_pages": n_pages,
        "k_routed": k_routed,
        "entropies": entropies,  # len T
        "ora_pages": torch.stack(step_ora_list, dim=0),  # (T, G, H_kv, K) int16
        "dir_pages": torch.stack(step_dir_list, dim=0),  # (T, G, H_kv, K) int16
        "pred_preview": pred_txt[-240:],
        "used_think_tag": ("</think>" in pred_txt or "<think>" in pred_txt),
    }


def _jaccard_distance_sets(a_np: np.ndarray, b_np: np.ndarray) -> float:
    """Mean Jaccard distance `1 - |A cap B| / |A cup B|` averaged over `(G, H_kv)`."""
    G, H, _ = a_np.shape
    dists = []
    for g in range(G):
        for h in range(H):
            sa = set(a_np[g, h].tolist())
            sb = set(b_np[g, h].tolist())
            un = len(sa | sb)
            dists.append(0.0 if un == 0 else (1.0 - len(sa & sb) / float(un)))
    return float(sum(dists) / len(dists))


def _page_recall_sets(active_np: np.ndarray, oracle_np: np.ndarray) -> float:
    """Mean `|Active cap Oracle| / K` (%) averaged over `(G, H_kv)`."""
    G, H, K = oracle_np.shape
    hits = 0
    tot = G * H * max(1, K)
    for g in range(G):
        for h in range(H):
            sa = set(active_np[g, h].tolist())
            so = set(oracle_np[g, h].tolist())
            hits += len(sa & so)
    return 100.0 * hits / float(tot)


def _causal_ema_zscores(entropies: list[float], alpha: float = 0.10) -> list[float]:
    """Causal online EMA z-score `(H_t - mu_{t-1}) / std_{t-1}` (Manual Sec 4.3)."""
    z_out: list[float] = []
    mu = entropies[0] if entropies else 0.0
    var = 0.25
    for idx, h in enumerate(entropies):
        if idx == 0:
            z_out.append(0.0)
        else:
            z_out.append((h - mu) / max(0.05, math.sqrt(var)))
        diff = h - mu
        mu = (1.0 - alpha) * mu + alpha * h
        var = (1.0 - alpha) * var + alpha * (diff * diff)
    return z_out


def evaluate_g1_and_g2_from_traces(
    traces: list[dict[str, Any]],
    split_meta: dict[str, Any],
    frozen_eta: float,
    out_dir: Path,
) -> None:
    # --- Gate G2: Visual KV vs Long-CoT Text KV Share Accounting ---
    vis_list = [float(t["n_vis_tokens"]) for t in traces]
    txt_list = [float(t["n_text_tokens"]) for t in traces]
    gen_list = [float(t["n_gen_tokens"]) for t in traces]
    mean_vis = sum(vis_list) / len(vis_list)
    mean_txt = sum(txt_list) / len(txt_list)
    mean_gen = sum(gen_list) / len(gen_list)

    # Qwen3-VL-4B: L=36, H_kv=8, D=128, bf16 (K+V) -> 36 * 2 * 8 * 128 * 2 B = 147,456 B = 144 KiB/token
    kv_kib_per_tok = 144.0
    savings_factor = 1.0 - frozen_eta

    g2_rows = []
    for scenario, v_tok, t_tok, note in [
        ("CharXiv Empirical 1-Chart + Thinking CoT (Dev-50 Mean)", mean_vis, mean_txt, f"Measured mean gen={mean_gen:.0f} tok"),
        ("CharXiv Empirical 1-Chart + Long-Tail CoT (Dev-50 P90)", float(np.percentile(vis_list, 90)), float(np.percentile(txt_list, 90)), "Measured 90th-pct CoT"),
        ("Projected 4-Chart + Measured P90 CoT", 4.0 * mean_vis, float(np.percentile(txt_list, 90)), "4x measured chart visual tokens"),
        ("Projected 8-Chart + 2k Medium Answer", 8.0 * mean_vis, 2048.0, "8x measured chart visual tokens + 2k text"),
    ]:
        share = v_tok / max(1.0, v_tok + t_tok)
        g2_rows.append(
            {
                "Scenario": scenario,
                "Vis Tokens": round(v_tok, 1),
                "Text+CoT Tokens": round(t_tok, 1),
                "Total KV (MiB/sess)": round((v_tok + t_tok) * kv_kib_per_tok / 1024.0, 2),
                "Visual KV Share (%)": round(100.0 * share, 2),
                "Ours Total KV Saved (%)": round(100.0 * savings_factor * share, 2),
                "Note": note,
            }
        )
    save_table_outputs(
        g2_rows, out_dir, "b3_ch4_gate_g2_kv_share_charxiv",
        extra_json={"split_meta": split_meta, "kv_kib_per_token": kv_kib_per_tok, "frozen_eta": frozen_eta},
    )

    # --- Gate G1 Part A: AUROC of H_t and EMA z_t predicting step t->t+1 focus drift d_t > tau ---
    all_H, all_Z, all_d_step, all_d_stale = [], [], [], []
    per_sess_auroc_H_03, per_sess_auroc_Z_03 = [], []
    per_sess_auroc_H_05, per_sess_auroc_Z_05 = [], []

    for tr in traces:
        H = tr["entropies"]
        Z = _causal_ema_zscores(H, alpha=0.10)
        ora = tr["ora_pages"].numpy()  # (T, G, H_kv, K)
        dir_p = tr["dir_pages"].numpy()
        T = len(H)
        if T < 8:
            continue

        s_H, s_Z, s_dstep, s_dstale = [], [], [], []
        act0 = dir_p[0]
        for t in range(1, T - 1):
            d_step = _jaccard_distance_sets(ora[t + 1], ora[t])
            d_stale = _jaccard_distance_sets(ora[t + 1], act0)
            s_H.append(H[t])
            s_Z.append(Z[t])
            s_dstep.append(d_step)
            s_dstale.append(d_stale)

        all_H.extend(s_H)
        all_Z.extend(s_Z)
        all_d_step.extend(s_dstep)
        all_d_stale.extend(s_dstale)

        for tau, lH, lZ in [(0.30, per_sess_auroc_H_03, per_sess_auroc_Z_03), (0.50, per_sess_auroc_H_05, per_sess_auroc_Z_05)]:
            yb = [int(d > tau) for d in s_dstep]
            a_h = compute_binary_auroc(s_H, yb)
            a_z = compute_binary_auroc(s_Z, yb)
            if not math.isnan(a_h):
                lH.append(a_h)
            if not math.isnan(a_z):
                lZ.append(a_z)

    auroc_summary = {
        "total_traced_steps": len(all_H),
        "step_drift_tau03_pos_rate_pct": round(100.0 * sum(d > 0.30 for d in all_d_step) / max(1, len(all_d_step)), 2),
        "step_drift_tau05_pos_rate_pct": round(100.0 * sum(d > 0.50 for d in all_d_step) / max(1, len(all_d_step)), 2),
        "pooled_auroc_rawH_step_tau03": round(compute_binary_auroc(all_H, [int(d > 0.30) for d in all_d_step]), 4),
        "pooled_auroc_emaZ_step_tau03": round(compute_binary_auroc(all_Z, [int(d > 0.30) for d in all_d_step]), 4),
        "pooled_auroc_rawH_step_tau05": round(compute_binary_auroc(all_H, [int(d > 0.50) for d in all_d_step]), 4),
        "pooled_auroc_emaZ_step_tau05": round(compute_binary_auroc(all_Z, [int(d > 0.50) for d in all_d_step]), 4),
        "pooled_auroc_rawH_stale_tau05": round(compute_binary_auroc(all_H, [int(d > 0.50) for d in all_d_stale]), 4),
        "sess_ci_rawH_tau03": bootstrap_ci_95(per_sess_auroc_H_03),
        "sess_ci_emaZ_tau03": bootstrap_ci_95(per_sess_auroc_Z_03),
        "sess_ci_rawH_tau05": bootstrap_ci_95(per_sess_auroc_H_05),
        "sess_ci_emaZ_tau05": bootstrap_ci_95(per_sess_auroc_Z_05),
    }

    # --- Gate G1 Part B: Equal-Trigger-Count Stepwise Page Recall@K Comparison ---
    def _sim_triggers(
        ora_np: np.ndarray,
        dir_np: np.ndarray,
        trig_steps: set[int],
        use_oracle_on_refresh: bool,
    ) -> float:
        T = ora_np.shape[0]
        act = ora_np[0].copy() if use_oracle_on_refresh else dir_np[0].copy()
        recs = []
        for t in range(1, T):
            if (t - 1) in trig_steps:
                act = ora_np[t].copy() if use_oracle_on_refresh else dir_np[t].copy()
            recs.append(_page_recall_sets(act, ora_np[t]))
        return float(sum(recs) / max(1, len(recs)))

    g1_rows = []
    g1_paired: dict[str, Any] = {"auroc": auroc_summary, "paired_tests": {}}
    rng = np.random.default_rng(42)

    for budget_pct, cooldown in [(5.0, 8), (10.0, 4)]:
        sess_prefill_dir, sess_rand_dir, sess_fixed_dir, sess_rawH_dir, sess_emaZ_dir, sess_every_dir = [], [], [], [], [], []
        sess_rand_ora, sess_fixed_ora, sess_rawH_ora, sess_emaZ_ora = [], [], [], []
        trig_counts = []

        for tr in traces:
            H = tr["entropies"]
            Z = _causal_ema_zscores(H, alpha=0.10)
            ora = tr["ora_pages"].numpy()
            dir_p = tr["dir_pages"].numpy()
            T = len(H)
            if T < 10:
                continue
            cand_steps = list(range(1, T - 1))
            k_trig = max(1, int(round(len(cand_steps) * (budget_pct / 100.0))))
            trig_counts.append(k_trig)

            # 1. Fixed interval (strictly k_trig evenly spaced steps)
            fixed_set = set(np.linspace(1, T - 2, num=k_trig).round().astype(int).tolist())
            # 2. Random (strictly k_trig steps)
            rand_set = set(rng.choice(cand_steps, size=min(k_trig, len(cand_steps)), replace=False).tolist())
            # 3. Greedy top-k_trig entropy triggers with cooldown
            def _pick_top_with_cooldown(scores_arr: list[float]) -> set[int]:
                ranked = sorted(cand_steps, key=lambda idx: scores_arr[idx], reverse=True)
                chosen: list[int] = []
                for idx in ranked:
                    if len(chosen) >= k_trig:
                        break
                    if all(abs(idx - c) >= cooldown for c in chosen):
                        chosen.append(idx)
                if len(chosen) < k_trig:
                    for idx in ranked:
                        if len(chosen) >= k_trig:
                            break
                        if idx not in chosen:
                            chosen.append(idx)
                return set(chosen)

            rawH_set = _pick_top_with_cooldown(H)
            emaZ_set = _pick_top_with_cooldown(Z)

            sess_prefill_dir.append(_sim_triggers(ora, dir_p, set(), False))
            sess_rand_dir.append(_sim_triggers(ora, dir_p, rand_set, False))
            sess_fixed_dir.append(_sim_triggers(ora, dir_p, fixed_set, False))
            sess_rawH_dir.append(_sim_triggers(ora, dir_p, rawH_set, False))
            sess_emaZ_dir.append(_sim_triggers(ora, dir_p, emaZ_set, False))
            sess_every_dir.append(_sim_triggers(ora, dir_p, set(cand_steps), False))

            sess_rand_ora.append(_sim_triggers(ora, dir_p, rand_set, True))
            sess_fixed_ora.append(_sim_triggers(ora, dir_p, fixed_set, True))
            sess_rawH_ora.append(_sim_triggers(ora, dir_p, rawH_set, True))
            sess_emaZ_ora.append(_sim_triggers(ora, dir_p, emaZ_set, True))

        mean_trigs = round(sum(trig_counts) / max(1, len(trig_counts)), 1)
        p_raw_vs_fix_dir = paired_bootstrap_test(sess_rawH_dir, sess_fixed_dir, n_resamples=2000, seed=42)
        p_ema_vs_fix_dir = paired_bootstrap_test(sess_emaZ_dir, sess_fixed_dir, n_resamples=2000, seed=42)
        p_ema_vs_fix_ora = paired_bootstrap_test(sess_emaZ_ora, sess_fixed_ora, n_resamples=2000, seed=42)
        g1_paired["paired_tests"][f"budget_{int(budget_pct)}pct"] = {
            "rawH_vs_fixed_dir": p_raw_vs_fix_dir,
            "emaZ_vs_fixed_dir": p_ema_vs_fix_dir,
            "emaZ_vs_fixed_ora": p_ema_vs_fix_ora,
        }

        for pol_name, dir_vals, ora_vals, p_note in [
            ("Turn-Prefill Only (0 refreshes)", sess_prefill_dir, sess_prefill_dir, "-"),
            (f"Random Step Trigger ({int(budget_pct)}%)", sess_rand_dir, sess_rand_ora, "-"),
            (f"Fixed-Interval Trigger ({int(budget_pct)}%)", sess_fixed_dir, sess_fixed_ora, "Baseline"),
            (
                f"Raw Entropy H_t Trigger ({int(budget_pct)}%, t->t+1)",
                sess_rawH_dir,
                sess_rawH_ora,
                f"Dir {p_raw_vs_fix_dir['diff']:+.2f} pp (p={p_raw_vs_fix_dir['p_value']:.4g})",
            ),
            (
                f"EMA Excess Entropy Trigger ({int(budget_pct)}%, t->t+1)",
                sess_emaZ_dir,
                sess_emaZ_ora,
                f"Dir {p_ema_vs_fix_dir['diff']:+.2f} pp (p={p_ema_vs_fix_dir['p_value']:.4g}) | Ora {p_ema_vs_fix_ora['diff']:+.2f} pp",
            ),
            ("Every-Step Refresh (100% Upper Bound)", sess_every_dir, [100.0] * len(sess_every_dir), "-"),
        ]:
            cd = bootstrap_ci_95(dir_vals)
            co = bootstrap_ci_95(ora_vals)
            g1_rows.append(
                {
                    "Trigger Budget": f"{int(budget_pct)}% (~{mean_trigs} steps)",
                    "Refresh Policy": pol_name,
                    "Dir-Routed Recall@K (95% CI %)": fmt_ci(cd["mean"], cd["half_width"]),
                    "Oracle-Refresh Recall@K (95% CI %)": fmt_ci(co["mean"], co["half_width"]),
                    "vs Fixed-Interval": p_note,
                }
            )

    best_auroc = max(
        auroc_summary["pooled_auroc_rawH_step_tau03"],
        auroc_summary["pooled_auroc_emaZ_step_tau03"],
        auroc_summary["pooled_auroc_rawH_step_tau05"],
        auroc_summary["pooled_auroc_emaZ_step_tau05"],
    )
    best_recall_gain = max(
        g1_paired["paired_tests"]["budget_5pct"]["emaZ_vs_fixed_ora"]["diff"],
        g1_paired["paired_tests"]["budget_10pct"]["emaZ_vs_fixed_ora"]["diff"],
        g1_paired["paired_tests"]["budget_5pct"]["emaZ_vs_fixed_dir"]["diff"],
        g1_paired["paired_tests"]["budget_10pct"]["emaZ_vs_fixed_dir"]["diff"],
    )
    gate_passed = bool(best_auroc >= 0.65 and best_recall_gain >= 3.0)
    g1_paired["gate_g1_verdict"] = {
        "best_auroc": round(best_auroc, 4),
        "best_recall_gain_vs_fixed_pp": round(best_recall_gain, 2),
        "criterion_auroc_min": 0.65,
        "criterion_recall_gain_min_pp": 3.0,
        "passed": gate_passed,
        "recommended_ch4_plan": (
            "PASS -> Proceed with Entropy-Triggered (t->t+1) Async Double-Buffered Refresh Engine"
            if gate_passed
            else "DOWNGRADE -> Use Turn-Wise Recall + Lightweight Fixed-Interval Refresh as Ch4 Main Scheme; present Entropy Trigger as exploratory analysis (Manual Sec 4.0 G1)"
        ),
    }
    print(f"\n[{_ts()}] === [Ch4 Gate G1 Verdict] {json.dumps(g1_paired['gate_g1_verdict'], indent=2)} ===", flush=True)
    save_table_outputs(g1_rows, out_dir, "b3_ch4_gate_g1_entropy_validity", extra_json=g1_paired)


def main() -> None:
    parser = argparse.ArgumentParser(description="Chapter 4 Feasibility Gates G1 & G2 + Real Qwen3-VL 3.0-D Audit.")
    parser.add_argument("--model-path", type=str, default="/root/models/Qwen3-VL-4B-Thinking")
    parser.add_argument("--charxiv-parquet", type=Path, default=Path("/root/vlm_data/charxiv/val.parquet"))
    parser.add_argument("--frozen-config", type=Path, default=Path("configs/frozen_ch3.yaml"))
    parser.add_argument("--out-dir", type=Path, default=Path("/content/ch4_gates"))
    parser.add_argument("--n-sessions", type=int, default=50)
    parser.add_argument("--max-new-tokens", type=int, default=640)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    model, proc = load_qwen_vl_backbone(
        model_path=args.model_path,
        device_str="cuda",
        dtype_str="bfloat16",
        min_pixels=256 * 28 * 28,
        max_pixels=1024 * 28 * 28,
    )
    runner = MultiTurnSessionRunner(model, proc, max_new_tokens=args.max_new_tokens)

    recs, split_meta = load_isolated_charxiv_split(
        args.charxiv_parquet, split="dev", dev_size=200, max_sessions=args.n_sessions, seed=42
    )
    print(f"[{_ts()}] Loaded CharXiv isolated Dev-{len(recs)} (meta={split_meta})", flush=True)

    # 1. Real Qwen3-VL 3.0-D byte-level eta audit
    run_real_qwen3_eta_audit(runner, recs, args.out_dir)

    # 2. Trace 50 Thinking sessions on CharXiv Dev (cached per session for resume safety!)
    frozen_cfg, _ = load_frozen_ch3_config(args.frozen_config, tier="standard", record_oracle_recall=False)
    frozen_eta = frozen_cfg.theoretical_eta_gpu(runner.adapter.meta.num_layers, is_qwen3_vl=True)
    trace_dir = args.out_dir / "cache_g1_traces"
    trace_dir.mkdir(parents=True, exist_ok=True)

    traces: list[dict[str, Any]] = []
    for idx, rec in enumerate(recs):
        tpath = trace_dir / f"sess_{idx:03d}.pt"
        if args.resume and tpath.exists():
            tr = torch.load(tpath, map_location="cpu", weights_only=False)
        else:
            ts0 = time.perf_counter()
            im = Image.open(io.BytesIO(rec["image_bytes"])).convert("RGB")
            tr = trace_single_charxiv_thinking_session(
                runner=runner,
                frozen_cfg=frozen_cfg,
                image_pil=im,
                question=rec["question"],
                max_new_tokens=args.max_new_tokens,
                seed=42 + idx,
            )
            torch.save(tr, tpath)
            gc.collect()
            torch.cuda.empty_cache()
            if (idx + 1) % 5 == 0 or idx == 0 or (idx + 1) == len(recs):
                print(
                    f"  [G1/G2 Trace {idx+1}/{len(recs)}] vis={tr['n_vis_tokens']} gen={tr['n_gen_tokens']} "
                    f"think={tr['used_think_tag']} mean_H={sum(tr['entropies'])/len(tr['entropies']):.3f} "
                    f"({time.perf_counter()-ts0:.1f}s)",
                    flush=True,
                )
        traces.append(tr)

    evaluate_g1_and_g2_from_traces(traces, split_meta, frozen_eta, args.out_dir)
    elapsed_min = round((time.perf_counter() - t0) / 60.0, 2)
    print(f"\n[{_ts()}] === CHAPTER 4 GATES G1 & G2 COMPLETED in {elapsed_min} min ===", flush=True)


if __name__ == "__main__":
    main()
