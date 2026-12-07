"""GQA Group-Aligned Top-K Page Router & Invariant Full-Attention Oracle Recall Evaluator (Chapter 3).

Supports Ablation D (`实验具体安排与执行手册.md` Section 四 实验 3.4):
- `gqa_per_kv_head`   : Main method (Proposal Sec 3.2.3). Each of the H_kv GQA KV heads aggregates
                        its G_gqa query heads and independently selects Top-K pages (1.0x compact gather).
- `gqa_group_shared`  : Cross-KV-head shared page set voting across all KV heads (100% head overlap).
- `query_head_union`  : Unaligned Quest-style baseline where each of the H_q query heads picks Top-K
                        independently and each KV head must load the union of its G_gqa query heads,
                        quantifying the ~2.2x-3.1x PCIe page-transfer bloat & over-fetched bytes.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

from vlm_shelf.config import GQAMode


@dataclass
class RoutingDecision:
    """Routing output for one layer group at a given turn."""

    # Shape (B, K_sel) for gqa_group_shared, OR (B, H_kv, K_sel) for gqa_per_kv_head / query_head_union
    page_indices: torch.Tensor
    # Exact scores aggregated at KV-group level (B, H_kv, N_p) for diagnostics
    kv_group_scores: torch.Tensor
    # Requested nominal budget K_page per KV head
    nominal_k_pages: int
    # Average unique pages physically transferred per KV head across the batch
    actual_unique_pages_per_kv_head: float
    # Ratio actual / nominal (1.0 for GQA-aligned; ~2.2x-3.1x for query_head_union)
    pcie_page_bloat_ratio: float
    gqa_mode: GQAMode
    # Detailed PCIe transfer accounting (Proposal Sec 6.2 & Manual Sec 三.3 / 消融 D)
    cross_kv_unique_pages: int = 0
    head_overlap_ratio: float = 1.0
    nominal_pages_per_kv_head: int = 0
    actual_pages_per_kv_head: int = 0


def _compute_cross_kv_overlap(
    page_indices: torch.Tensor,
    num_kv_heads: int,
    n_pages: int,
    k_eff: int,
) -> tuple[int, float]:
    """Compute cross-KV-head unique page count |Union_h P_h| and inter-head overlap ratio in [0, 1]."""
    if k_eff <= 0 or n_pages <= 0:
        return 0, 1.0
    if page_indices.ndim == 2 or num_kv_heads <= 1:
        return int(page_indices.shape[-1]), 1.0

    # page_indices: (B, H_kv, K_sel) -> evaluate on batch item 0 (or mean across B)
    bsz = int(page_indices.shape[0])
    union_counts = []
    for b in range(bsz):
        mask = torch.zeros((n_pages,), dtype=torch.bool, device=page_indices.device)
        mask.scatter_(0, page_indices[b].reshape(-1), True)
        union_counts.append(int(mask.sum().item()))
    u_kv = int(round(sum(union_counts) / max(1, len(union_counts))))
    denom = float((num_kv_heads - 1) * max(1, int(page_indices.shape[-1])))
    overlap = 1.0 - float(max(0, u_kv - int(page_indices.shape[-1]))) / max(denom, 1.0)
    return u_kv, max(0.0, min(1.0, overlap))


def route_gqa_pages(
    scores_per_q_head: torch.Tensor,
    num_kv_heads: int,
    k_pages: int,
    gqa_mode: GQAMode = "gqa_per_kv_head",
) -> RoutingDecision:
    """Select Top-K 2D visual pages from per-query-head scores `(B, H_q, N_p)`."""
    bsz, h_q, n_pages = scores_per_q_head.shape
    if h_q % num_kv_heads != 0:
        raise ValueError(f"H_q ({h_q}) not divisible by num_kv_heads ({num_kv_heads})")
    g_gqa = h_q // num_kv_heads
    k_eff = max(0, min(int(k_pages), int(n_pages)))

    grouped = scores_per_q_head.view(bsz, num_kv_heads, g_gqa, n_pages)
    # Exact Eq. S_t(p, h_kv) averaged across the G_gqa query heads sharing KV head h_kv
    kv_group_scores = grouped.mean(dim=2)  # (B, H_kv, N_p)

    if k_eff == 0:
        empty = (
            torch.empty((bsz, 0), dtype=torch.long, device=scores_per_q_head.device)
            if gqa_mode == "gqa_group_shared"
            else torch.empty((bsz, num_kv_heads, 0), dtype=torch.long, device=scores_per_q_head.device)
        )
        return RoutingDecision(
            page_indices=empty,
            kv_group_scores=kv_group_scores,
            nominal_k_pages=0,
            actual_unique_pages_per_kv_head=0.0,
            pcie_page_bloat_ratio=1.0,
            gqa_mode=gqa_mode,
            cross_kv_unique_pages=0,
            head_overlap_ratio=1.0,
            nominal_pages_per_kv_head=0,
            actual_pages_per_kv_head=0,
        )

    if gqa_mode == "gqa_group_shared":
        shared_scores = kv_group_scores.mean(dim=1)  # (B, N_p)
        top_idx = torch.topk(shared_scores, k=k_eff, dim=-1, largest=True, sorted=False).indices
        top_idx, _ = torch.sort(top_idx, dim=-1)
        return RoutingDecision(
            page_indices=top_idx,
            kv_group_scores=kv_group_scores,
            nominal_k_pages=k_eff,
            actual_unique_pages_per_kv_head=float(k_eff),
            pcie_page_bloat_ratio=1.0,
            gqa_mode=gqa_mode,
            cross_kv_unique_pages=k_eff,
            head_overlap_ratio=1.0,
            nominal_pages_per_kv_head=k_eff,
            actual_pages_per_kv_head=k_eff,
        )

    elif gqa_mode == "gqa_per_kv_head":
        top_idx = torch.topk(kv_group_scores, k=k_eff, dim=-1, largest=True, sorted=False).indices
        top_idx, _ = torch.sort(top_idx, dim=-1)
        if top_idx.device.type == "cpu":
            u_kv, overlap = _compute_cross_kv_overlap(top_idx, num_kv_heads, n_pages, k_eff)
        else:
            # Avoid GPU->CPU .item() sync inside CUDA layer loop; shelf_cache computes on CPU idx!
            u_kv, overlap = -1, -1.0
        return RoutingDecision(
            page_indices=top_idx,
            kv_group_scores=kv_group_scores,
            nominal_k_pages=k_eff,
            actual_unique_pages_per_kv_head=float(k_eff),
            pcie_page_bloat_ratio=1.0,
            gqa_mode=gqa_mode,
            cross_kv_unique_pages=u_kv,
            head_overlap_ratio=overlap,
            nominal_pages_per_kv_head=k_eff,
            actual_pages_per_kv_head=k_eff,
        )

    elif gqa_mode == "query_head_union":
        q_top = torch.topk(grouped, k=k_eff, dim=-1, largest=True, sorted=False).indices  # (B, H_kv, G, K)
        union_mask = torch.zeros(
            (bsz, num_kv_heads, n_pages), dtype=torch.bool, device=scores_per_q_head.device
        )
        union_mask.scatter_(2, q_top.reshape(bsz, num_kv_heads, g_gqa * k_eff), True)
        union_counts = union_mask.sum(dim=-1).float()  # (B, H_kv)
        avg_unique = float(union_counts.mean().item())
        max_union = int(union_counts.max().item())

        masked_scores = kv_group_scores.masked_fill(union_mask, 1e9)
        top_union = torch.topk(masked_scores, k=max_union, dim=-1, largest=True, sorted=False).indices
        top_union, _ = torch.sort(top_union, dim=-1)
        u_kv, overlap = _compute_cross_kv_overlap(top_union, num_kv_heads, n_pages, max_union)
        bloat = avg_unique / float(max(1, k_eff))
        return RoutingDecision(
            page_indices=top_union,
            kv_group_scores=kv_group_scores,
            nominal_k_pages=k_eff,
            actual_unique_pages_per_kv_head=avg_unique,
            pcie_page_bloat_ratio=bloat,
            gqa_mode=gqa_mode,
            cross_kv_unique_pages=u_kv,
            head_overlap_ratio=overlap,
            nominal_pages_per_kv_head=k_eff,
            actual_pages_per_kv_head=max_union,
        )

    else:
        raise ValueError(f"Unknown gqa_mode: {gqa_mode}")


def compute_oracle_page_recall(
    q_tilde: torch.Tensor,
    shelf_k_post: torch.Tensor,
    page_size: int,
    valid_mask_pages: Optional[torch.Tensor],
    selected_pages: torch.Tensor,
    k_pages: int,
    context_k_parts: Optional[list[torch.Tensor]] = None,
    sink_lse: Optional[torch.Tensor] = None,
    force_per_kv_oracle: bool = False,
) -> float:
    """Compute invariant Page Recall@K against exact Full-Cache Post-RoPE Attention Oracle.

    Fixed reference definition across ALL Ablation A/B/C/D variants (Manual Sec 四.3.4 & Proposal 4.3):
    - Computes exact full-cache scaled dot-product Post-RoPE attention softmax probabilities over
      `[context_k_parts (prefix_text + anchors + prior_text), shelf_k_post]`, independent of any
      candidate scorer's heuristics (`bound_mode`, `query_agg_mode`, `horiz_continuation`, etc.).
    - Sums exact attention probability mass over each page's valid slots, averages uniformly across
      query tokens `P_t` and GQA query heads `G(h_kv)` -> `(B, H_kv, N_p)`.
    - Returns Top-K overlap fraction in `[0.0, 1.0]`.
    """
    bsz, h_q, q_len, dim = q_tilde.shape
    h_kv = shelf_k_post.shape[1]
    total_slots = shelf_k_post.shape[2]
    n_pages = total_slots // page_size
    if n_pages == 0 or k_pages <= 0:
        return 1.0
    k_eff = min(int(k_pages), n_pages)
    g_gqa = h_q // h_kv

    device = q_tilde.device
    q_f = q_tilde.float().view(bsz, h_kv, g_gqa, q_len, dim)
    k_f = shelf_k_post.to(device=device, dtype=torch.float32)  # (B, H_kv, N_p*P, D)

    # Exact scaled dot-product logits for all visual tokens on shelf
    logits = torch.einsum("bhgqd,bhnd->bhgqn", q_f, k_f) / (dim**0.5)
    if valid_mask_pages is not None:
        flat_valid = valid_mask_pages.reshape(-1).to(device=device)
        logits = logits.masked_fill(~flat_valid.view(1, 1, 1, 1, -1), float("-inf"))

    # Compute exact full-context softmax denominator including GPU-resident prefix/anchor/text KV
    ctx_lse: Optional[torch.Tensor] = None
    if context_k_parts:
        valid_parts = [p for p in context_k_parts if p is not None and p.shape[2] > 0]
        if valid_parts:
            ctx_k = valid_parts[0] if len(valid_parts) == 1 else torch.cat(valid_parts, dim=2)
            ctx_logits = torch.einsum("bhgqd,bhkd->bhgqk", q_f, ctx_k.to(device=device, dtype=torch.float32)) / (
                dim**0.5
            )
            ctx_lse = torch.logsumexp(ctx_logits, dim=-1)  # (B, H_kv, G, Q_t)
    elif sink_lse is not None:
        ctx_lse = sink_lse.to(device=device, dtype=torch.float32)

    if ctx_lse is not None:
        vis_lse = torch.logsumexp(logits, dim=-1, keepdim=True)
        tot_lse = torch.logaddexp(ctx_lse.unsqueeze(-1), vis_lse)
        attn_probs = torch.exp(logits - tot_lse)
    else:
        attn_probs = torch.softmax(logits, dim=-1)

    # Fixed canonical oracle page importance: mean across GQA query heads and query positions
    page_mass = attn_probs.view(bsz, h_kv, g_gqa, q_len, n_pages, page_size).sum(dim=-1)
    oracle_kv_scores = page_mass.mean(dim=(2, 3))  # (B, H_kv, N_p)

    if selected_pages.ndim == 2 and not force_per_kv_oracle:
        oracle_shared = oracle_kv_scores.mean(dim=1)  # (B, N_p)
        oracle_top = torch.topk(oracle_shared, k=k_eff, dim=-1).indices
        recalls = []
        for b in range(bsz):
            sel_set = set(selected_pages[b, :k_eff].detach().cpu().tolist())
            orc_set = set(oracle_top[b].detach().cpu().tolist())
            recalls.append(len(sel_set & orc_set) / float(k_eff))
        return float(sum(recalls) / max(1, len(recalls)))
    else:
        sel_3d = (
            selected_pages.unsqueeze(1).expand(-1, h_kv, -1)
            if selected_pages.ndim == 2
            else selected_pages
        )
        oracle_top = torch.topk(oracle_kv_scores, k=k_eff, dim=-1).indices  # (B, H_kv, K)
        recalls = []
        for b in range(bsz):
            for h in range(h_kv):
                sel_set = set(sel_3d[b, h, :k_eff].detach().cpu().tolist())
                orc_set = set(oracle_top[b, h].detach().cpu().tolist())
                recalls.append(len(sel_set & orc_set) / float(k_eff))
        return float(sum(recalls) / max(1, len(recalls)))
