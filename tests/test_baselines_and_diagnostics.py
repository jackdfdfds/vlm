"""Tests for PersistRoute offline diagnostic metrics and all Chapter 3 baselines."""
from __future__ import annotations

from PIL import Image, ImageDraw
import torch

from vlm_shelf.baselines.kv_compression_baselines import _allocate_waterfilling_budgets
from vlm_shelf.baselines.pruning_baselines import MRoPEDriftControlPolicy
from vlm_shelf.baselines.retrieval_baselines import compute_smprune_indices
from vlm_shelf.metrics.diagnostics import (
    compute_active_evidence_recall,
    compute_archive_completeness,
    compute_csr,
    compute_future_drop,
    compute_ncrp,
    compute_restoration_auc,
    compute_utility_capture,
    compute_wtr,
    summarize_diagnostics,
)


def test_persistroute_diagnostic_metrics_exact_values() -> None:
    """Verify exact PersistRoute Appendix E.1 Eqs. 22-34 formulas."""
    full_accs = [[1.0, 1.0, 1.0], [1.0, 0.5, 1.0]]
    ours_accs = [[1.0, 1.0, 1.0], [1.0, 0.5, 1.0]]
    pruned_accs = [[1.0, 0.5, 0.0], [1.0, 0.0, 0.5]]

    # WTR
    assert abs(compute_wtr(ours_accs, full_accs) - 100.0) < 1e-6
    assert compute_wtr(pruned_accs, full_accs) < 50.0

    # Future Drop (Turns >= 2 only)
    assert abs(compute_future_drop(ours_accs, full_accs) - 0.0) < 1e-6
    # Session 0: mean(50, 100) = 75; Session 1: mean(50, 50) = 50 -> mean = 62.5 pp
    assert abs(compute_future_drop(pruned_accs, full_accs) - 62.5) < 1e-5

    # Utility Capture, CSR, NCRP, RAUC
    u_turn1 = torch.tensor([0.2, 0.0, 0.0, 0.0])  # token 0 critical
    u_turn2 = torch.tensor([0.0, 0.0, 0.3, 0.0])  # token 2 critical
    u_turn3 = torch.tensor([0.0, 0.0, 0.0, 0.4])  # token 3 critical
    utils = [[u_turn1, u_turn2, u_turn3]]

    # Lossless reversible shelf keeps q_s = [1, 1, 1, 1]
    q_lossless = [torch.ones(4)]
    summary_ours = summarize_diagnostics(
        [ours_accs[0]], [full_accs[0]], utils, q_lossless, critical_threshold=0.05
    )
    assert abs(summary_ours.csr - 100.0) < 1e-5
    assert abs(summary_ours.utility_capture - 100.0) < 1e-5
    assert abs(summary_ours.rauc - 0.0) < 1e-6

    # Irreversible pruner kept only Turn-1 tokens [1, 1, 0, 0] -> misses Turn 2 & Turn 3 critical tokens!
    q_pruned = [torch.tensor([1.0, 1.0, 0.0, 0.0])]
    assert abs(compute_csr(utils, q_pruned, critical_threshold=0.05) - (100.0 / 3.0)) < 1e-4
    assert abs(compute_utility_capture(utils, q_pruned) - (100.0 / 3.0)) < 1e-4
    # NCRP: deleted tokens are {2, 3}. Turn1: both non-crit (1.0), Turn2: 1/2 (0.5), Turn3: 1/2 (0.5) -> avg 66.67%
    assert abs(compute_ncrp(utils, q_pruned, critical_threshold=0.05) - (200.0 / 3.0)) < 1e-4

    # Trapezoidal RAUC check: linear gain g(p) = 0.1 * p => area on [0, 1] is 0.5 * 10 = 5.0 pp
    gains = {p: 0.1 * p for p in (0, 10, 20, 40, 60, 80, 100)}
    assert abs(compute_restoration_auc(gains) - 5.0) < 1e-6


def test_smprune_preserves_spatial_order_and_exact_ratio() -> None:
    torch.manual_seed(0)
    vis_embeds = torch.randn((64, 32))
    idx = compute_smprune_indices(vis_embeds, grid_h=8, grid_w=8, keep_ratio=0.50)
    assert idx.shape == (32,)
    assert torch.equal(idx, torch.sort(idx).values)
    assert len(set(idx.tolist())) == 32


def test_archive_completeness_vs_active_evidence_recall() -> None:
    """Verify Table 3.2 distinguishes Archive Completeness (GPU+CPU) from Active Evidence Recall (GPU Turn t)."""
    u_t1 = torch.tensor([0.2, 0.0, 0.0, 0.0])
    u_t2 = torch.tensor([0.0, 0.0, 0.3, 0.0])
    utils = [[u_t1, u_t2]]

    # Coarse reversible offload: 100% Archive Completeness, but missed Turn 2 active GPU recall -> 50%
    q_rev = [torch.ones(4)]
    active_coarse = [[torch.tensor([1.0, 0.0, 0.0, 0.0]), torch.tensor([1.0, 0.0, 0.0, 0.0])]]
    assert abs(compute_archive_completeness(q_rev) - 100.0) < 1e-6
    assert abs(compute_active_evidence_recall(utils, active_coarse) - 50.0) < 1e-5

    # Irreversible eviction: 50% Archive Completeness and 50% Active Evidence Recall
    q_evict = [torch.tensor([1.0, 1.0, 0.0, 0.0])]
    assert abs(compute_archive_completeness(q_evict) - 50.0) < 1e-5


def test_iso_budget_mrope_drift_control_exact_token_counts() -> None:
    """Verify Fig P1(b) MRoPEDriftControlPolicy keeps the EXACT same K_total across none/random/uniform_2d."""
    img = Image.new("RGB", (280, 280), (246, 247, 249))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, 279, 24], fill=(220, 224, 230))
    draw.rectangle([180, 180, 216, 216], fill=(220, 40, 40), outline=(20, 20, 20), width=2)
    gh, gw = 10, 10
    pos = torch.zeros((3, 1, gh * gw), dtype=torch.long)

    counts = []
    for mode in ("none", "random", "uniform_2d"):
        pol = MRoPEDriftControlPolicy(anchor_mode=mode, total_keep_ratio=0.16, anchor_ratio=0.08, prune_layer=2)
        pol.prepare_image_metadata(gh, gw, pos, image_pil=img)
        assert pol._keep_indices is not None
        counts.append(int(pol._keep_indices.numel()))
        assert torch.equal(pol._keep_indices, torch.unique(pol._keep_indices))
    assert counts == [16, 16, 16], f"Expected strict iso-16% token count [16, 16, 16], got {counts}"


def test_mixkv_ond_redundancy_and_vlcache_waterfilling() -> None:
    """Verify MixKV O(ND) exact all-pairs cosine redundancy identity & VL-Cache water-filling sum."""
    torch.manual_seed(5)
    k = torch.randn((1, 4, 32, 16))
    k_hat = torch.nn.functional.normalize(k, dim=-1)
    exact_pairs = torch.einsum("bhid,bhjd->bhij", k_hat, k_hat).mean(dim=(-1, -2))
    k_bar = k_hat.mean(dim=2)
    fast_ond = k_bar.pow(2).sum(dim=-1)
    assert torch.allclose(exact_pairs, fast_ond, atol=1e-5)

    budgets = _allocate_waterfilling_budgets([0.1, 0.3, 0.8, 0.9, 0.2], total_budget=100, max_per_layer=40)
    assert sum(budgets) == 100
    assert all(1 <= b <= 40 for b in budgets)
    assert budgets[3] >= budgets[0]
