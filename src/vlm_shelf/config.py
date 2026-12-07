"""Configuration dataclasses and closed-form GPU active visual KV budget accounting."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

AnchorMode = Literal["uniform_2d", "random", "none"]
PageMode = Literal["morton_2d", "grid_2d", "raster_1d", "coarse_image"]
ScorerMode = Literal[
    "ours_inv_mrope",
    "rel_pos_exact_bounds",
    "pre_rope_no_rot",
    "post_rope_bbox",
    "naive_rot_bounds",
]
BoundMode = Literal["ellipsoid", "hyperbox"]
GQAMode = Literal["gqa_group_shared", "gqa_per_kv_head", "query_head_union"]
QueryAggMode = Literal["mean", "max_plus_last"]
ArchiveVisibilityMode = Literal["active_only", "full_visible_recall"]


@dataclass
class SpatialShelfConfig:
    """Configuration for Chapter 3: 2D Spatial-Paged Reversible Visual Memory."""

    # Architectural layer layout (auto-resolved from backbone if None)
    shallow_layers: int | None = None
    num_layer_groups: int = 4

    # 2D Spatial Anchor & Routing budget
    rho_a: float = 0.08
    rho_r: float = 0.10
    anchor_mode: AnchorMode = "uniform_2d"

    # 2D Paging geometry
    page_mode: PageMode = "morton_2d"
    page_h: int = 4
    page_w: int = 4
    use_valid_mask: bool = True
    align_remainder: bool = True

    # Scorer & GQA alignment
    scorer_mode: ScorerMode = "ours_inv_mrope"
    bound_mode: BoundMode = "ellipsoid"
    gqa_mode: GQAMode = "gqa_per_kv_head"
    routing_last_k_queries: int = 0
    use_query_softmax: bool | None = None
    use_sink_calibration: bool = True
    ellipsoid_beta: float = 0.60
    query_agg_mode: QueryAggMode = "max_plus_last"
    horiz_continuation_weight: float = 0.22
    query_chunk_size: int = 16
    force_per_kv_oracle: bool = False
    directory_int8: bool = False
    exact_prefill_turn_routing: bool = False

    # Multi-image causal archive visibility control (Table 3.3 MMDU)
    archive_visibility_mode: ArchiveVisibilityMode = "active_only"
    # Coarse-image summary page count hint (Ablation B whole/sub-image summary control)
    coarse_num_pages: int = 10

    # Execution & diagnostic flags (keep record_oracle_recall=False during timed runs!)
    use_async_prefetch: bool = True
    record_oracle_recall: bool = False
    seed: int = 42

    @property
    def page_tokens(self) -> int:
        return self.page_h * self.page_w

    def resolve_shallow_layers(self, num_layers: int, is_qwen3_vl: bool = False) -> int:
        if self.shallow_layers is not None:
            return min(max(0, self.shallow_layers), max(0, num_layers - 1))
        default_l0 = 4 if is_qwen3_vl else 2
        return min(default_l0, max(0, num_layers - 1))

    def compute_layer_groups(self, num_layers: int, is_qwen3_vl: bool = False) -> list[list[int]]:
        """Partition layers [L0, num_layers) into G consecutive layer groups."""
        l0 = self.resolve_shallow_layers(num_layers, is_qwen3_vl=is_qwen3_vl)
        rem = list(range(l0, num_layers))
        if not rem:
            return []
        g = max(1, min(self.num_layer_groups, len(rem)))
        groups: list[list[int]] = []
        base, extra = divmod(len(rem), g)
        cursor = 0
        for idx in range(g):
            size = base + (1 if idx < extra else 0)
            groups.append(rem[cursor : cursor + size])
            cursor += size
        return groups

    def theoretical_eta_gpu(self, num_layers: int, is_qwen3_vl: bool = False) -> float:
        """Closed-form GPU active visual KV ratio (Thesis Proposal Section 6.2).

        eta_GPU = L0/L + ((L - L0)/L) * rho_a + ((L - L0)/L) * rho_r
                  + (G/L) * (1 / P^2) + (2/L) * rho_r
        """
        l0 = self.resolve_shallow_layers(num_layers, is_qwen3_vl=is_qwen3_vl)
        L = float(num_layers)
        G = float(min(self.num_layer_groups, max(1, num_layers - l0)))
        P2 = float(max(1, self.page_tokens))
        rho_a_eff = 0.0 if self.anchor_mode == "none" else self.rho_a
        dir_factor = 0.55 if self.directory_int8 else 1.0
        eta = (
            (l0 / L)
            + ((L - l0) / L) * rho_a_eff
            + ((L - l0) / L) * self.rho_r
            + dir_factor * (G / L) * (1.0 / P2)
            + (min(2.0, max(0.0, L - l0)) / L) * self.rho_r
        )
        return min(1.0, eta)

    def to_dict(self) -> dict:
        return asdict(self)

    def switch_summary(self) -> dict[str, Any]:
        """Explicit Stage-0 switch record required by Experiment Manual Section 零.1 & 四.阶段0."""
        return {
            "shallow_layers": self.shallow_layers,
            "num_layer_groups": self.num_layer_groups,
            "rho_a": self.rho_a,
            "rho_r": self.rho_r,
            "anchor_mode": self.anchor_mode,
            "page_mode": self.page_mode,
            "page_tokens": self.page_tokens,
            "align_remainder": self.align_remainder,
            "use_valid_mask": self.use_valid_mask,
            "scorer_mode": self.scorer_mode,
            "bound_mode": self.bound_mode,
            "gqa_mode": self.gqa_mode,
            "use_query_softmax": self.use_query_softmax,
            "use_sink_calibration": self.use_sink_calibration,
            "ellipsoid_beta": self.ellipsoid_beta,
            "query_agg_mode": self.query_agg_mode,
            "horiz_continuation_weight": self.horiz_continuation_weight,
            "archive_visibility_mode": self.archive_visibility_mode,
            "record_oracle_recall": self.record_oracle_recall,
            "force_per_kv_oracle": self.force_per_kv_oracle,
            "directory_int8": self.directory_int8,
            "exact_prefill_turn_routing": self.exact_prefill_turn_routing,
        }


@dataclass
class BudgetTier:
    name: str
    rho_a: float
    rho_r: float


STANDARD_TIERS: dict[str, BudgetTier] = {
    "tight": BudgetTier(name="tight", rho_a=0.05, rho_r=0.05),
    "standard": BudgetTier(name="standard", rho_a=0.08, rho_r=0.10),
    "generous": BudgetTier(name="generous", rho_a=0.10, rho_r=0.20),
}


@dataclass
class ExperimentConfig:
    model_path: str = "/model/HuggingFace/Qwen/Qwen2.5-VL-3B-Instruct"
    dtype: str = "bfloat16"
    max_new_tokens: int = 48
    do_sample: bool = False
    seed: int = 42
    min_pixels: int = 128 * 28 * 28
    max_pixels: int = 256 * 28 * 28
    warmup_samples: int = 1
    extra: dict = field(default_factory=dict)


def load_yaml_config(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_frozen_ch3_config(
    yaml_path: str | Path,
    tier: str = "standard",
    record_oracle_recall: bool = False,
) -> tuple[SpatialShelfConfig, dict[str, Any]]:
    """Instantiate a frozen `SpatialShelfConfig` from `configs/frozen_ch3.yaml` for a given budget tier."""
    raw = load_yaml_config(yaml_path)
    shelf_kw = dict(raw.get("spatial_shelf", {}))
    tiers = raw.get("tiers", {})
    if tier not in tiers:
        raise ValueError(f"Tier '{tier}' not found in {yaml_path}; available={list(tiers.keys())}")
    tier_cfg = dict(tiers[tier])
    shelf_kw["rho_a"] = float(tier_cfg["rho_a"])
    shelf_kw["rho_r"] = float(tier_cfg["rho_r"])
    if "anchor_mode" in tier_cfg:
        shelf_kw["anchor_mode"] = str(tier_cfg["anchor_mode"])
    shelf_kw["record_oracle_recall"] = bool(record_oracle_recall)
    valid_fields = set(SpatialShelfConfig.__dataclass_fields__.keys())
    filtered = {k: v for k, v in shelf_kw.items() if k in valid_fields}
    return SpatialShelfConfig(**filtered), raw


def compute_matched_deep_retention_ratio(
    target_eta_gpu: float,
    num_layers: int,
    shallow_layers: int,
) -> float:
    """Compute deep-layer visual retention ratio r so average GPU visual KV equals target_eta_gpu.

    Satisfies: (L0 / L) * 1.0 + ((L - L0) / L) * r = target_eta_gpu.
    """
    if num_layers <= shallow_layers:
        return 1.0
    deep_frac = (num_layers - shallow_layers) / float(num_layers)
    shallow_frac = shallow_layers / float(num_layers)
    r = (target_eta_gpu - shallow_frac) / max(deep_frac, 1e-8)
    return float(min(1.0, max(0.02, r)))


def calibrate_pdrop_decay_factor(
    target_eta_gpu: float,
    stage_lengths: list[int],
) -> float:
    """Bisection-calibrate PyramidDrop geometric decay r in [0, 1] so avg visual KV == target_eta_gpu.

    Stage s keeps r^s fraction of visual tokens (s = 0, 1, 2, 3).
    """
    total_layers = float(sum(stage_lengths))
    if total_layers <= 0:
        return 1.0
    min_possible = stage_lengths[0] / total_layers
    if target_eta_gpu <= min_possible:
        return 0.05
    if target_eta_gpu >= 0.999:
        return 1.0

    lo, hi = 0.0, 1.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        avg_ret = sum(length * (mid**s) for s, length in enumerate(stage_lengths)) / total_layers
        if avg_ret < target_eta_gpu:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)
