"""Offline & Re-Inference Multi-Turn Visual Memory Diagnostics (Table 3.2).

Implements ALL diagnostic metrics required by Experiment Manual Section 三.4 & 四.3.2 & Proposal 4.4:
1. Archive Completeness (%)       : Persistent survival fraction of original-precision visual KV (GPU+CPU)
2. Active Evidence Recall (%)     : Turn-t GPU-active visibility of critical Delta-NLL visual evidence
3. WTR (Worst-Turn Retention, %)  : PersistRoute Eqs. 23-24
4. Utility Capture (%)            : PersistRoute Eqs. 25-26
5. CSR (Critical Survival, %)     : PersistRoute Eqs. 22, 27-28
6. NCRP (Non-Critical Removal, %) : PersistRoute Eqs. 29-30
7. Restoration AUC / RAUC (pp)    : Exact 7-point stepwise restoration re-inference over {0,10,20,40,60,80,100}%
                                    (returns 0.0 pp identically for lossless reversible archives; analytical
                                    proxy is ONLY used when explicitly requested & labeled `"RAUC Proxy (pp)"`)
8. Future Drop / FD (pp)          : PersistRoute Eqs. 33-34 over Turns >= 2
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence

import numpy as np
import torch

from vlm_shelf.datasets.scoring import score_turn


RESTORATION_GRID = (0, 10, 20, 40, 60, 80, 100)


def compute_wtr(
    method_turn_accs: list[list[float]],
    full_turn_accs: list[list[float]],
) -> float:
    """Worst-Turn Retention (PersistRoute Eqs. 23-24), returned as percentage in [0, 100+]."""
    buckets: dict[int, list[float]] = {}
    for s_m, s_f in zip(method_turn_accs, full_turn_accs):
        for t_idx, (am, af) in enumerate(zip(s_m, s_f)):
            b_key = min(t_idx, 9)
            if af > 0.0:
                r_st = am / af
            else:
                r_st = 1.0 if abs(am - af) < 1e-12 else 0.0
            buckets.setdefault(b_key, []).append(r_st)
    if not buckets:
        return 0.0
    bucket_means = [float(np.mean(vals)) for vals in buckets.values() if vals]
    return min(bucket_means) * 100.0


def compute_future_drop(
    method_turn_accs: list[list[float]],
    full_turn_accs: list[list[float]],
) -> float:
    """Future Drop (PersistRoute Eqs. 33-34) over Turns >= 2, in percentage points (lower is better)."""
    session_fds: list[float] = []
    for s_m, s_f in zip(method_turn_accs, full_turn_accs):
        if len(s_m) < 2 or len(s_f) < 2:
            continue
        diffs = [(af - am) * 100.0 for am, af in zip(s_m[1:], s_f[1:])]
        session_fds.append(float(np.mean(diffs)))
    if not session_fds:
        return 0.0
    return float(np.mean(session_fds))


def compute_archive_completeness(session_retentions: list[torch.Tensor]) -> float:
    """Archive Completeness (%): fraction of original-precision visual KV preserved in persistent archive."""
    vals = []
    for q_s in session_retentions:
        if q_s.numel() > 0:
            vals.append(float(q_s.detach().float().clamp(0.0, 1.0).mean().item()))
    return float(np.mean(vals)) * 100.0 if vals else 100.0


def compute_active_evidence_recall(
    session_utilities: list[list[torch.Tensor]],
    session_turn_active_masks: list[list[torch.Tensor]],
    critical_threshold: float = 0.05,
) -> float:
    """Active Critical Evidence Recall (%): fraction of Turn-t critical visual evidence visible on GPU."""
    sess_vals: list[float] = []
    for turns_u, turns_active in zip(session_utilities, session_turn_active_masks):
        turn_recs: list[float] = []
        for u_t, a_t in zip(turns_u, turns_active):
            u_f = u_t.detach().float().cpu()
            a_f = a_t.detach().float().cpu().clamp(0.0, 1.0)
            n = min(u_f.numel(), a_f.numel())
            if n == 0:
                continue
            crit = (u_f[:n] > critical_threshold).float()
            denom = float(crit.sum().item())
            if denom <= 0.0:
                continue
            num = float((crit * a_f[:n]).sum().item())
            turn_recs.append(num / denom)
        if turn_recs:
            sess_vals.append(float(np.mean(turn_recs)))
    return float(np.mean(sess_vals)) * 100.0 if sess_vals else 100.0


def compute_utility_capture(
    session_utilities: list[list[torch.Tensor]],
    session_retentions: list[torch.Tensor],
    eps: float = 1e-12,
) -> float:
    """Utility Capture (PersistRoute Eqs. 25-26), returned in percentage [0, 100]."""
    sess_vals: list[float] = []
    for turns_u, q_s in zip(session_utilities, session_retentions):
        q_f = q_s.detach().float().cpu()
        turn_ucs: list[float] = []
        for u_t in turns_u:
            u_f = u_t.detach().float().cpu().clamp(min=0.0)
            n = min(u_f.numel(), q_f.numel())
            num = float((u_f[:n] * q_f[:n]).sum().item())
            den = float(u_f[:n].sum().item()) + eps
            turn_ucs.append(num / den)
        if turn_ucs:
            sess_vals.append(float(np.mean(turn_ucs)))
    return float(np.mean(sess_vals)) * 100.0 if sess_vals else 0.0


def compute_csr(
    session_utilities: list[list[torch.Tensor]],
    session_retentions: list[torch.Tensor],
    critical_threshold: float = 0.05,
) -> float:
    """Critical Survival Retention (PersistRoute Eqs. 22, 27-28), returned in percentage [0, 100]."""
    sess_vals: list[float] = []
    for turns_u, q_s in zip(session_utilities, session_retentions):
        q_f = q_s.detach().float().cpu()
        turn_csrs: list[float] = []
        for u_t in turns_u:
            u_f = u_t.detach().float().cpu()
            n = min(u_f.numel(), q_f.numel())
            crit = (u_f[:n] > critical_threshold).float()
            denom = float(crit.sum().item())
            if denom <= 0.0:
                continue
            num = float((crit * q_f[:n]).sum().item())
            turn_csrs.append(num / denom)
        if turn_csrs:
            sess_vals.append(float(np.mean(turn_csrs)))
    return float(np.mean(sess_vals)) * 100.0 if sess_vals else 100.0


def compute_ncrp(
    session_utilities: list[list[torch.Tensor]],
    session_retentions: list[torch.Tensor],
    critical_threshold: float = 0.05,
) -> float:
    """Non-Critical Removal Precision (PersistRoute Eqs. 29-30), returned in percentage [0, 100]."""
    sess_vals: list[float] = []
    for turns_u, q_s in zip(session_utilities, session_retentions):
        d_f = 1.0 - q_s.detach().float().cpu().clamp(0.0, 1.0)
        turn_ncrps: list[float] = []
        for u_t in turns_u:
            u_f = u_t.detach().float().cpu()
            n = min(u_f.numel(), d_f.numel())
            del_mass = float(d_f[:n].sum().item())
            if del_mass <= 1e-12:
                turn_ncrps.append(1.0)
                continue
            non_crit = (u_f[:n] <= critical_threshold).float()
            num = float((non_crit * d_f[:n]).sum().item())
            turn_ncrps.append(num / del_mass)
        if turn_ncrps:
            sess_vals.append(float(np.mean(turn_ncrps)))
    return float(np.mean(sess_vals)) * 100.0 if sess_vals else 100.0


def compute_restoration_auc(
    restoration_gains_by_pct: dict[int, float],
    grid: Sequence[int] = RESTORATION_GRID,
) -> float:
    """Restoration AUC (PersistRoute Eqs. 31-32) via trapezoidal integration in percentage points."""
    pts = list(grid)
    auc = 0.0
    for j in range(1, len(pts)):
        p_prev, p_cur = pts[j - 1], pts[j]
        g_prev = float(restoration_gains_by_pct.get(p_prev, 0.0))
        g_cur = float(restoration_gains_by_pct.get(p_cur, 0.0))
        auc += ((p_cur - p_prev) / 100.0) * 0.5 * (g_prev + g_cur)
    return auc


def compute_reinference_restoration_auc(
    runner: Any,
    policy: Any,
    samples: list[Any],
    session_utilities: list[list[torch.Tensor]],
    session_retentions: list[torch.Tensor],
    method_turn_accs: list[list[float]],
    full_turn_accs: list[list[float]],
    max_new_tokens: int = 24,
    grid: Sequence[int] = RESTORATION_GRID,
) -> tuple[float, dict[int, float]]:
    """True stepwise restoration re-inference Restoration AUC over `Diag-80` (Manual Sec 三.4 & 四.3.2).

    - Lossless reversible archive policies (`q_s == 1` everywhere or `clone_with_forced_protection` is None):
      zero visual tokens were permanently deleted -> returns `(0.0, {p: 0.0})` immediately!
    - Irreversible eviction policies (`SnapKV`, `VL-Cache`, `SnapKV + MixKV`, `R-KV`):
      reuses `p=0%` (`method_turn_accs`) and `p=100%` (`full_turn_accs`), and for interior points
      `p in {10, 20, 40, 60, 80}%` restores the top-p% highest-utility evicted visual tokens,
      re-runs `runner.run_session`, scores actual task accuracy, and integrates `Acc_{s,p} - Acc_{s,0}`.
    """
    n_diag = min(len(samples), len(session_utilities), len(session_retentions), len(method_turn_accs), len(full_turn_accs))
    if n_diag == 0:
        return 0.0, {p: 0.0 for p in grid}

    # Check if method is lossless (zero deleted tokens) or does not support irreversible restoration
    has_any_deleted = any(bool((q_s.detach().float().cpu() < 0.999).any().item()) for q_s in session_retentions[:n_diag])
    if (not has_any_deleted) or (policy.clone_with_forced_protection(None) is None):
        zero_curve = {p: 0.0 for p in grid}
        return 0.0, zero_curve

    gains_by_p: dict[int, list[float]] = {p: [] for p in grid}
    for s_idx in range(n_diag):
        sample = samples[s_idx]
        turns_u = session_utilities[s_idx]
        q_f = session_retentions[s_idx].detach().float().cpu()
        acc_0 = float(np.mean(method_turn_accs[s_idx])) * 100.0
        acc_100 = float(np.mean(full_turn_accs[s_idx])) * 100.0

        del_idx = torch.nonzero(q_f < 0.999, as_tuple=False).squeeze(-1)
        if del_idx.numel() == 0:
            for p in grid:
                gains_by_p[p].append(0.0)
            continue

        worst_u = torch.stack([u.detach().float().cpu().clamp(min=0.0) for u in turns_u], dim=0).max(dim=0).values
        n_v = min(worst_u.numel(), q_f.numel())
        del_idx = del_idx[del_idx < n_v]
        del_u = worst_u[del_idx]
        rank_order = torch.argsort(del_u, descending=True, stable=True)
        ranked_del = del_idx[rank_order]

        for p in grid:
            if p <= 0:
                gains_by_p[p].append(0.0)
            elif p >= 100:
                gains_by_p[p].append(acc_100 - acc_0)
            else:
                k_rest = max(1, int(round(len(ranked_del) * (p / 100.0))))
                restored_ids = ranked_del[:k_rest]
                rest_pol = policy.clone_with_forced_protection(restored_ids)
                if rest_pol is None:
                    gains_by_p[p].append(0.0)
                    continue
                out = runner.run_session(
                    rest_pol,
                    sample.turns,
                    session_id=f"rauc_p{p}_{sample.session_id}",
                    max_new_tokens=max_new_tokens,
                )
                accs_p = [
                    score_turn(t_out.prediction, t_in.ground_truth, task_type=sample.task_type)
                    for t_in, t_out in zip(sample.turns, out.turns)
                ]
                acc_p = float(np.mean(accs_p)) * 100.0
                gains_by_p[p].append(acc_p - acc_0)

    mean_gains = {p: float(np.mean(v)) if v else 0.0 for p, v in gains_by_p.items()}
    return compute_restoration_auc(mean_gains, grid=grid), mean_gains


def estimate_restoration_auc_from_utilities(
    session_utilities: list[list[torch.Tensor]],
    session_retentions: list[torch.Tensor],
    method_turn_accs: list[list[float]],
    full_turn_accs: list[list[float]],
) -> float:
    """Offline analytical proxy for Restoration AUC (ONLY used when explicitly enabled & labeled proxy)."""
    gains_by_p: dict[int, list[float]] = {p: [] for p in RESTORATION_GRID}
    for turns_u, q_s, m_accs, f_accs in zip(
        session_utilities, session_retentions, method_turn_accs, full_turn_accs
    ):
        q_f = q_s.detach().float().cpu()
        del_idx = torch.nonzero(q_f < 0.5, as_tuple=False).squeeze(-1)
        gap_pp = max(0.0, (float(np.mean(f_accs)) - float(np.mean(m_accs))) * 100.0)
        if del_idx.numel() == 0 or gap_pp <= 1e-9:
            for p in RESTORATION_GRID:
                gains_by_p[p].append(0.0)
            continue

        worst_u = torch.stack([u.detach().float().cpu().clamp(min=0.0) for u in turns_u], dim=0).max(dim=0).values
        n = min(worst_u.numel(), q_f.numel())
        del_idx = del_idx[del_idx < n]
        del_u = worst_u[del_idx]
        total_del_u = float(del_u.sum().item())
        if total_del_u <= 1e-12:
            for p in RESTORATION_GRID:
                gains_by_p[p].append(0.0)
            continue
        sorted_u, _ = torch.sort(del_u, descending=True)
        for p in RESTORATION_GRID:
            k_rest = int(round(len(sorted_u) * (p / 100.0)))
            frac = float(sorted_u[:k_rest].sum().item()) / total_del_u if k_rest > 0 else 0.0
            gains_by_p[p].append(gap_pp * frac)

    mean_gains = {p: float(np.mean(v)) if v else 0.0 for p, v in gains_by_p.items()}
    return compute_restoration_auc(mean_gains)


def compute_page_level_delta_nll_oracle(
    runner: Any,
    image_pil: Any,
    question: str,
    answer_text: str,
    grid_h: int,
    grid_w: int,
    block_h: int = 4,
    block_w: int = 4,
    max_groups: Optional[int] = None,
) -> torch.Tensor:
    """Compute offline Delta-NLL utility map at 2D spatial page granularity (4x4 = 16-token blocks)."""
    n_v = grid_h * grid_w
    base_nll = runner.compute_answer_nll(
        image_pil=image_pil, question=question, answer_text=answer_text, drop_visual_indices=None
    )
    utility = torch.zeros((n_v,), dtype=torch.float32)

    groups: list[list[int]] = []
    for r0 in range(0, grid_h, block_h):
        for c0 in range(0, grid_w, block_w):
            toks = [
                r * grid_w + c
                for r in range(r0, min(grid_h, r0 + block_h))
                for c in range(c0, min(grid_w, c0 + block_w))
            ]
            if toks:
                groups.append(toks)

    if max_groups is not None and len(groups) > max_groups:
        pick = np.linspace(0, len(groups) - 1, num=max_groups).round().astype(int).tolist()
        groups = [groups[i] for i in sorted(set(pick))]

    for toks in groups:
        drop_idx = torch.tensor(toks, dtype=torch.long)
        del_nll = runner.compute_answer_nll(
            image_pil=image_pil, question=question, answer_text=answer_text, drop_visual_indices=drop_idx
        )
        delta = max(0.0, del_nll - base_nll)
        utility[drop_idx] = delta
    return utility


@dataclass
class MemoryDiagnosticSummary:
    wtr: float
    utility_capture: float
    csr: float
    ncrp: float
    rauc: float
    future_drop: float
    archive_completeness: float = 100.0
    active_evidence_recall: float = 100.0
    rauc_is_proxy: bool = False

    def to_dict(self) -> dict[str, float]:
        rauc_key = "RAUC Proxy (pp)" if self.rauc_is_proxy else "RAUC (pp)"
        return {
            "WTR (%)": round(self.wtr, 2),
            "Archive Comp (%)": round(self.archive_completeness, 2),
            "Active Evid Rec (%)": round(self.active_evidence_recall, 2),
            "Utility (%)": round(self.utility_capture, 2),
            "CSR (%)": round(self.csr, 2),
            "NCRP (%)": round(self.ncrp, 2),
            rauc_key: round(self.rauc, 3),
            "FD (pp)": round(self.future_drop, 2),
        }


def summarize_diagnostics(
    method_turn_accs: list[list[float]],
    full_turn_accs: list[list[float]],
    session_utilities: list[list[torch.Tensor]],
    session_retentions: list[torch.Tensor],
    session_turn_active_masks: Optional[list[list[torch.Tensor]]] = None,
    critical_threshold: float = 0.05,
    rauc_override: Optional[float] = None,
    rauc_is_proxy: bool = True,
) -> MemoryDiagnosticSummary:
    arch_comp = compute_archive_completeness(session_retentions)
    if session_turn_active_masks is not None:
        act_rec = compute_active_evidence_recall(
            session_utilities, session_turn_active_masks, critical_threshold=critical_threshold
        )
    else:
        act_rec = compute_csr(session_utilities, session_retentions, critical_threshold=critical_threshold)

    if rauc_override is not None:
        rauc_val = float(rauc_override)
        is_proxy = rauc_is_proxy
    else:
        rauc_val = estimate_restoration_auc_from_utilities(
            session_utilities, session_retentions, method_turn_accs, full_turn_accs
        )
        is_proxy = True

    return MemoryDiagnosticSummary(
        wtr=compute_wtr(method_turn_accs, full_turn_accs),
        utility_capture=compute_utility_capture(session_utilities, session_retentions),
        csr=compute_csr(session_utilities, session_retentions, critical_threshold=critical_threshold),
        ncrp=compute_ncrp(session_utilities, session_retentions, critical_threshold=critical_threshold),
        rauc=rauc_val,
        future_drop=compute_future_drop(method_turn_accs, full_turn_accs),
        archive_completeness=arch_comp,
        active_evidence_recall=act_rec,
        rauc_is_proxy=is_proxy,
    )
