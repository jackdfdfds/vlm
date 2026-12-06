"""Chapter 3 & 4 method & published top-venue baseline registry."""
from __future__ import annotations

from vlm_shelf.baselines.base import VisualMemoryPolicy
from vlm_shelf.baselines.kv_compression_baselines import (
    RKVPolicy,
    SnapKVMixKVPolicy,
    SnapKVPolicy,
    VLCachePolicy,
)
from vlm_shelf.baselines.pruning_baselines import (
    ETPrunePolicy,
    FastVPolicy,
    FullCachePolicy,
    LOOKMPolicy,
    MRoPEDriftControlPolicy,
    PyramidDropPolicy,
)
from vlm_shelf.baselines.retrieval_baselines import (
    ArkValeVisualPolicy,
    PersistRoutePolicy,
    ReKVPolicy,
    build_quest_visual_policy,
)
from vlm_shelf.baselines.spatial_shelf_policy import SpatialShelfCh3Policy
from vlm_shelf.config import STANDARD_TIERS, SpatialShelfConfig


def build_ch3_policy(
    method_key: str,
    num_layers: int,
    tier: str = "standard",
    is_qwen3_vl: bool = False,
    record_oracle_recall: bool = False,
) -> VisualMemoryPolicy:
    """Factory instantiating SpatialShelf-Ch3 or any published baseline at strictly matched eta_GPU."""
    bt = STANDARD_TIERS[tier]
    ours_cfg = SpatialShelfConfig(
        rho_a=bt.rho_a,
        rho_r=bt.rho_r,
        gqa_mode="gqa_per_kv_head",
        record_oracle_recall=record_oracle_recall,
    )
    target_eta = ours_cfg.theoretical_eta_gpu(num_layers=num_layers, is_qwen3_vl=is_qwen3_vl)

    if method_key == "full_cache":
        return FullCachePolicy()
    if method_key == "ours":
        return SpatialShelfCh3Policy(config=ours_cfg, name=f"Ours (SpatialShelf-Ch3, {tier})")
    if method_key == "ours_full_archive_vis":
        cfg_vis = SpatialShelfConfig(
            rho_a=bt.rho_a,
            rho_r=bt.rho_r,
            gqa_mode="gqa_per_kv_head",
            archive_visibility_mode="full_visible_recall",
            record_oracle_recall=record_oracle_recall,
        )
        return SpatialShelfCh3Policy(
            config=cfg_vis,
            name=f"Ours (Full Prior-Vis Archive Control, {tier})",
        )
    # --- Formal Published Top-Venue KV Compression & Offload Baselines (Tables 3.1 / 3.2 / 3.3 / 4.1) ---
    if method_key == "snapkv":
        return SnapKVPolicy(target_eta_gpu=target_eta)
    if method_key == "vl_cache":
        return VLCachePolicy(target_eta_gpu=target_eta)
    if method_key == "snapkv_mixkv":
        return SnapKVMixKVPolicy(target_eta_gpu=target_eta)
    if method_key == "quest_visual":
        return build_quest_visual_policy(
            target_eta_gpu=target_eta,
            num_layers=num_layers,
            is_qwen3_vl=is_qwen3_vl,
            record_oracle_recall=record_oracle_recall,
        )
    if method_key == "arkvale_visual":
        return ArkValeVisualPolicy(target_eta_gpu=target_eta, page_size=16, recall_on_decode=True)
    if method_key == "rekv":
        return ReKVPolicy(target_eta_gpu=target_eta, blocks_per_image=4)
    if method_key == "r_kv":
        return RKVPolicy(target_eta_gpu=target_eta)
    # --- Motivation Fig P1 Forward-Pruning & Mechanism Controls ---
    if method_key == "fastv_static":
        return FastVPolicy(target_eta_gpu=target_eta, prune_layer=2, turn_refresh=False)
    if method_key == "fastv_refresh":
        return FastVPolicy(target_eta_gpu=target_eta, prune_layer=2, turn_refresh=True)
    if method_key == "pdrop_static":
        return PyramidDropPolicy(target_eta_gpu=target_eta, turn_refresh=False)
    if method_key == "pdrop_refresh":
        return PyramidDropPolicy(target_eta_gpu=target_eta, turn_refresh=True)
    if method_key == "et_prune":
        return ETPrunePolicy(target_eta_gpu=target_eta)
    if method_key == "look_m":
        return LOOKMPolicy(target_eta_gpu=target_eta)
    if method_key == "persist_route_50":
        return PersistRoutePolicy(
            persistent_ratio=0.50,
            routed_ratio=bt.rho_r,
            name=f"PersistRoute (M/N=50%, K/N={int(bt.rho_r*100)}%)",
        )
    if method_key == "persist_route_matched":
        k_match = min(bt.rho_r, target_eta * 0.40)
        m_match = max(k_match, target_eta - k_match)
        return PersistRoutePolicy(
            persistent_ratio=m_match,
            routed_ratio=k_match,
            name=f"PersistRoute (Matched eta={target_eta*100:.1f}%)",
        )
    raise ValueError(f"Unknown Chapter 3/4 method_key: {method_key}")


__all__ = [
    "VisualMemoryPolicy",
    "SpatialShelfCh3Policy",
    "FullCachePolicy",
    "SnapKVPolicy",
    "VLCachePolicy",
    "SnapKVMixKVPolicy",
    "RKVPolicy",
    "ArkValeVisualPolicy",
    "FastVPolicy",
    "PyramidDropPolicy",
    "ETPrunePolicy",
    "LOOKMPolicy",
    "MRoPEDriftControlPolicy",
    "ReKVPolicy",
    "PersistRoutePolicy",
    "build_quest_visual_policy",
    "build_ch3_policy",
]
