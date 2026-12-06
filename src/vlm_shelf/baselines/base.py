"""Abstract base interface for Chapter 3 & 4 visual memory, compression, and retrieval policies."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Optional

import torch

from vlm_shelf.engine.backbone_adapter import BackboneAdapter
from vlm_shelf.env_utils import detect_attn_backend_name


class VisualMemoryPolicy(ABC):
    """Unified interface implemented by SpatialShelf-Ch3 and every Chapter 3/4 baseline."""

    name: str = "base"
    requires_turn_refresh: bool = False  # True for FastV/PDrop Turn-wise Refresh variants
    implementation_tag: str = "Same-Backbone PyTorch"

    def __init__(self) -> None:
        self.adapter: Optional[BackboneAdapter] = None
        self.total_visual_tokens: int = 0
        self.image_grids: list[tuple[int, int]] = []
        self.current_turn_idx: int = 0
        self.last_routing_ms: float = 0.0
        self.last_h2d_ms: float = 0.0
        self.last_pcie_bytes: int = 0
        self.last_unique_pages: int = 0
        self.last_pcie_transfer_count: int = 0

    @abstractmethod
    def reset(self, adapter: BackboneAdapter, batch_size: int = 1) -> None:
        """Reset per-session state for a new multi-turn conversation."""

    def on_turn_start(
        self,
        turn_idx: int,
        image_pils: Optional[list[Any]] = None,
    ) -> None:
        self.current_turn_idx = turn_idx
        self.last_routing_ms = 0.0
        self.last_h2d_ms = 0.0
        self.last_pcie_bytes = 0
        self.last_unique_pages = 0
        self.last_pcie_transfer_count = 0

    def on_turn_end(self) -> None:
        """Hook called at the end of each turn (commits decode workspace & settles CUDA event spans)."""

    def run_untimed_turn_diagnostics(self) -> None:
        """Optional untimed diagnostic hook executed strictly outside TTFT/TPOT/E2E timers."""

    def prepare_image_metadata(
        self,
        grid_h: int,
        grid_w: int,
        vis_pos_ids_3d: torch.Tensor,
        vis_embeds: Optional[torch.Tensor] = None,
        image_pil: Optional[Any] = None,
    ) -> None:
        """Hook called right before running decoder layers on an image-containing segment."""
        self.image_grids.append((grid_h, grid_w))
        self.total_visual_tokens += grid_h * grid_w

    def commit_image_metadata(self) -> None:
        """Hook called after all decoder layers finish an image-containing segment."""

    @abstractmethod
    def forward_layer(
        self,
        layer_idx: int,
        phase: str,  # "image_prefix" | "query_prefill" | "decode"
        q_pre: torch.Tensor,
        q_post: torch.Tensor,
        k_pre: torch.Tensor,
        k_post: torch.Tensor,
        v: torch.Tensor,
        scaling: float,
        vis_span: Optional[tuple[int, int]] = None,
        query_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Execute attention & update KV state for one decoder layer; return `(B, q_len, H_q*D)`."""

    @abstractmethod
    def get_memory_stats(self) -> dict[str, float]:
        """Return exact visual KV byte accounting (`live_visual_kv_mb`, `eta_gpu_measured`, etc.)."""

    def get_retained_visual_mask(self) -> torch.Tensor:
        """Return `(N_v_total,)` float tensor in `[0, 1]` indicating persistent visual archive coverage.

        Used by Archive Completeness, CSR, Utility Capture, NCRP, and Restoration AUC (Table 3.2).
        Reversible shelf methods keep 100% of original-precision visual KV accessible -> all 1.0.
        """
        return torch.ones((self.total_visual_tokens,), dtype=torch.float32)

    def get_turn_active_visual_mask(self) -> torch.Tensor:
        """Return `(N_v_total,)` float tensor in `[0, 1]` indicating GPU-active visual tokens on Turn t.

        Used by Table 3.2 `Active Evidence Recall (%)` to distinguish persistent archive completeness
        from actual GPU attention visibility on the current turn.
        """
        return self.get_retained_visual_mask()

    def clone_with_forced_protection(
        self,
        protected_vis_indices: Optional[torch.Tensor] = None,
    ) -> Optional["VisualMemoryPolicy"]:
        """Optional factory returning a fresh policy forcing `protected_vis_indices` to survive eviction.

        Used by Table 3.2 exact stepwise re-inference `Restoration AUC` for irreversible baselines.
        Reversible methods return None (lossless archive -> exact RAUC = 0.0 pp).
        """
        _ = protected_vis_indices
        return None

    def get_extra_diagnostics(self) -> dict[str, Any]:
        backend = (
            detect_attn_backend_name(self.adapter.device, self.adapter.dtype, has_past_mask=False)
            if self.adapter is not None
            else "sdpa"
        )
        return {
            "attn_backend": backend,
            "implementation_tag": self.implementation_tag,
        }
