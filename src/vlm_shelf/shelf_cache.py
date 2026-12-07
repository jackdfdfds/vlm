"""2D Spatial-Paged CPU Visual Shelf & GPU Pre-RoPE Directory (Chapter 3 Core).

Key architectural properties (aligned with Experiment Manual & Finalized Thesis Proposal):
1. Write-Once Layer-Streaming Offload (`image_prefix` phase):
   Each image is encoded once; for layers l >= L0, 2D spatial anchors stay permanently on GPU,
   and remaining visual KVs are packed into 2D KD-Morton pages and streamed to CPU pinned RAM.
2. Multi-Image Dynamic Append + Causal Archive Visibility Control (`Table 3.3 MMDU`):
   Supports default `"active_only"` and `"full_visible_recall"` (streams 1 layer at a time from
   CPU shelf during new-image ingestion to measure causal history-visibility boundary).
3. Zero Blocking Syncs / Zero `.tolist()` in Layer Loops (Section 零.3 & 三.3):
   All sub-step routing/H2D spans record non-blocking `DeferredCudaEventLog` events settled only
   after turn boundary sync; decoding writes in-place via `LayerDecodeWorkspace` (0 `torch.cat`).
4. Decoupled Untimed Oracle Diagnostics:
   When `record_oracle_recall=True`, entry queries are queued and evaluated strictly AFTER
   turn/session timing finishes, guaranteeing zero contamination of TTFT/TPOT/E2E.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import torch

from vlm_shelf.config import SpatialShelfConfig
from vlm_shelf.env_utils import (
    LayerDecodeWorkspace,
    PinnedStagingBuffer,
    allocate_cpu_tensor,
)
from vlm_shelf.mrope import (
    apply_forward_mrope,
    compute_mrope_cos_sin,
    score_pages_with_bounds,
)
from vlm_shelf.profiling import DeferredCudaEventLog, tensor_nbytes
from vlm_shelf.routing.gqa_router import (
    RoutingDecision,
    _compute_cross_kv_overlap,
    compute_oracle_page_recall,
    route_gqa_pages,
)
from vlm_shelf.spatial_paging import SpatialPageLayout, build_spatial_page_layout


@dataclass
class LayerGroupDirectory:
    """Ultra-thin GPU directory stored ONLY at the G=4 group entry layers."""

    entry_layer: int
    layers: list[int]
    directory_int8: bool = False
    m_pre: Optional[torch.Tensor] = None       # (B, H_kv, N_p_total, D)
    M_pre: Optional[torch.Tensor] = None       # (B, H_kv, N_p_total, D)
    m_pre_q: Optional[torch.Tensor] = None     # int8 quantized m_pre when directory_int8=True
    m_pre_scale: Optional[torch.Tensor] = None # (B, H_kv, N_p_total, 1)
    M_pre_q: Optional[torch.Tensor] = None     # int8 quantized M_pre when directory_int8=True
    M_pre_scale: Optional[torch.Tensor] = None # (B, H_kv, N_p_total, 1)
    cos_bar: Optional[torch.Tensor] = None     # (B, N_p_total, D)
    sin_bar: Optional[torch.Tensor] = None     # (B, N_p_total, D)
    # Optional Post-RoPE bounds (populated ONLY when scorer_mode == "post_rope_bbox")
    m_post: Optional[torch.Tensor] = None      # (B, H_kv, N_p_total, D)
    M_post: Optional[torch.Tensor] = None      # (B, H_kv, N_p_total, D)

    @staticmethod
    def _quantize_sym_int8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        scale = x.float().abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
        q = torch.clamp(torch.round(x.float() / scale), -127, 127).to(torch.int8)
        return q, scale.to(x.dtype)

    def get_m_pre(self, target_dtype: torch.dtype) -> Optional[torch.Tensor]:
        if self.directory_int8:
            if self.m_pre_q is None or self.m_pre_scale is None:
                return None
            return (self.m_pre_q.float() * self.m_pre_scale.float()).to(target_dtype)
        return self.m_pre

    def get_M_pre(self, target_dtype: torch.dtype) -> Optional[torch.Tensor]:
        if self.directory_int8:
            if self.M_pre_q is None or self.M_pre_scale is None:
                return None
            return (self.M_pre_q.float() * self.M_pre_scale.float()).to(target_dtype)
        return self.M_pre

    def append(
        self,
        m_pre_new: torch.Tensor,
        M_pre_new: torch.Tensor,
        cos_bar_new: torch.Tensor,
        sin_bar_new: torch.Tensor,
        m_post_new: Optional[torch.Tensor] = None,
        M_post_new: Optional[torch.Tensor] = None,
    ) -> None:
        if self.directory_int8:
            mq, ms = self._quantize_sym_int8(m_pre_new)
            Mq, Ms = self._quantize_sym_int8(M_pre_new)
            if self.m_pre_q is None:
                self.m_pre_q, self.m_pre_scale = mq, ms
                self.M_pre_q, self.M_pre_scale = Mq, Ms
                self.cos_bar = cos_bar_new
                self.sin_bar = sin_bar_new
                self.m_post = m_post_new
                self.M_post = M_post_new
            else:
                assert self.m_pre_scale is not None and self.M_pre_q is not None and self.M_pre_scale is not None
                self.m_pre_q = torch.cat([self.m_pre_q, mq], dim=2)
                self.m_pre_scale = torch.cat([self.m_pre_scale, ms], dim=2)
                self.M_pre_q = torch.cat([self.M_pre_q, Mq], dim=2)
                self.M_pre_scale = torch.cat([self.M_pre_scale, Ms], dim=2)
                self.cos_bar = torch.cat([self.cos_bar, cos_bar_new], dim=1)
                self.sin_bar = torch.cat([self.sin_bar, sin_bar_new], dim=1)
                if m_post_new is not None and self.m_post is not None:
                    self.m_post = torch.cat([self.m_post, m_post_new], dim=2)
                    self.M_post = torch.cat([self.M_post, M_post_new], dim=2)
            return

        if self.m_pre is None:
            self.m_pre = m_pre_new
            self.M_pre = M_pre_new
            self.cos_bar = cos_bar_new
            self.sin_bar = sin_bar_new
            self.m_post = m_post_new
            self.M_post = M_post_new
        else:
            self.m_pre = torch.cat([self.m_pre, m_pre_new], dim=2)
            self.M_pre = torch.cat([self.M_pre, M_pre_new], dim=2)
            self.cos_bar = torch.cat([self.cos_bar, cos_bar_new], dim=1)
            self.sin_bar = torch.cat([self.sin_bar, sin_bar_new], dim=1)
            if m_post_new is not None and self.m_post is not None:
                self.m_post = torch.cat([self.m_post, m_post_new], dim=2)
                self.M_post = torch.cat([self.M_post, M_post_new], dim=2)

    @property
    def num_pages(self) -> int:
        if self.directory_int8:
            return 0 if self.m_pre_q is None else int(self.m_pre_q.shape[2])
        return 0 if self.m_pre is None else int(self.m_pre.shape[2])

    def gpu_nbytes(self) -> int:
        return (
            tensor_nbytes(self.m_pre)
            + tensor_nbytes(self.M_pre)
            + tensor_nbytes(self.m_pre_q)
            + tensor_nbytes(self.m_pre_scale)
            + tensor_nbytes(self.M_pre_q)
            + tensor_nbytes(self.M_pre_scale)
            + tensor_nbytes(self.cos_bar)
            + tensor_nbytes(self.sin_bar)
            + tensor_nbytes(self.m_post)
            + tensor_nbytes(self.M_post)
        )


@dataclass
class SpatialShelfDiagnostics:
    oracle_recalls: list[float] = field(default_factory=list)
    pcie_bloat_ratios: list[float] = field(default_factory=list)
    head_overlap_ratios: list[float] = field(default_factory=list)
    cross_kv_unique_pages_log: list[int] = field(default_factory=list)
    unique_pages_transferred: int = 0
    pcie_transfer_count: int = 0
    pcie_bytes_transferred: int = 0
    pcie_nominal_bytes: int = 0
    pcie_union_coalesced_bytes: int = 0
    routing_ms: float = 0.0
    h2d_ms: float = 0.0
    last_selected_page_tensors: dict[int, torch.Tensor] = field(default_factory=dict)


class SpatialShelfMemory:
    """Chapter 3 reversible 2D spatial-paged visual memory with dynamic multi-image support."""

    def __init__(
        self,
        num_layers: int,
        num_kv_heads: int,
        num_q_heads: int,
        head_dim: int,
        dtype: torch.dtype,
        device: torch.device,
        config: SpatialShelfConfig,
        is_qwen3_vl: bool = False,
        batch_size: int = 1,
    ) -> None:
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.num_q_heads = num_q_heads
        self.head_dim = head_dim
        self.dtype = dtype
        self.device = device
        self.config = config
        self.is_qwen3_vl = is_qwen3_vl
        self.batch_size = batch_size

        self.shallow_layers = config.resolve_shallow_layers(num_layers, is_qwen3_vl=is_qwen3_vl)
        self.layer_groups = config.compute_layer_groups(num_layers, is_qwen3_vl=is_qwen3_vl)
        self.entry_to_group_idx: dict[int, int] = {
            grp[0]: g_idx for g_idx, grp in enumerate(self.layer_groups)
        }
        self.layer_to_group_idx: dict[int, int] = {
            l_idx: g_idx for g_idx, grp in enumerate(self.layer_groups) for l_idx in grp
        }

        # Shallow layers (l < L0): full KV on compute device
        self.shallow_k: list[Optional[torch.Tensor]] = [None] * self.shallow_layers
        self.shallow_v: list[Optional[torch.Tensor]] = [None] * self.shallow_layers

        # Deep layers (l >= L0):
        # 1. Text KV permanently on compute device (pre-image system prefix kept chronologically first)
        self.prefix_text_k: dict[int, Optional[torch.Tensor]] = {
            l: None for l in range(self.shallow_layers, num_layers)
        }
        self.prefix_text_v: dict[int, Optional[torch.Tensor]] = {
            l: None for l in range(self.shallow_layers, num_layers)
        }
        self.text_k: dict[int, Optional[torch.Tensor]] = {l: None for l in range(self.shallow_layers, num_layers)}
        self.text_v: dict[int, Optional[torch.Tensor]] = {l: None for l in range(self.shallow_layers, num_layers)}

        # 2. Permanent 2D spatial anchor visual KV on compute device
        self.anchor_k: dict[int, Optional[torch.Tensor]] = {l: None for l in range(self.shallow_layers, num_layers)}
        self.anchor_v: dict[int, Optional[torch.Tensor]] = {l: None for l in range(self.shallow_layers, num_layers)}

        # 3. Active routed visual KV workspace on compute device (refreshed per turn)
        self.active_vis_k: dict[int, Optional[torch.Tensor]] = {l: None for l in range(self.shallow_layers, num_layers)}
        self.active_vis_v: dict[int, Optional[torch.Tensor]] = {l: None for l in range(self.shallow_layers, num_layers)}
        self.active_vis_valid_mask: dict[int, Optional[torch.Tensor]] = {
            l: None for l in range(self.shallow_layers, num_layers)
        }

        # 4. Full CPU shelf storing 2D pages `(B, H_kv, N_p_total * page_size, D)` per deep layer
        self.cpu_shelf_k: dict[int, Optional[torch.Tensor]] = {l: None for l in range(self.shallow_layers, num_layers)}
        self.cpu_shelf_v: dict[int, Optional[torch.Tensor]] = {l: None for l in range(self.shallow_layers, num_layers)}

        # 5. Ultra-thin GPU Pre-RoPE page directories at the G=4 group entry layers
        self.directories: list[LayerGroupDirectory] = [
            LayerGroupDirectory(entry_layer=grp[0], layers=grp, directory_int8=config.directory_int8)
            for grp in self.layer_groups
        ]

        # 6. Global page validity mask, original raster order, right-neighbors & per-image layout history
        self.image_layouts: list[SpatialPageLayout] = []
        self.effective_page_size: int = config.page_tokens
        self.valid_mask_pages: Optional[torch.Tensor] = None           # (N_p_total, page_size) bool on CPU
        self._has_invalid_pages: bool = False                          # Cached CPU bool (zero sync in loop!)
        self.shelf_global_vis_order_flat: Optional[torch.Tensor] = None  # (N_p_total * page_size,) long on CPU
        self.anchor_global_vis_order: Optional[torch.Tensor] = None    # (K_anc_total,) long on CPU
        self.right_neighbor_pages: Optional[torch.Tensor] = None       # (N_p_total,) long on CPU
        self._nbr_src_gpu: Optional[torch.Tensor] = None               # Precomputed GPU src indices
        self._nbr_dst_gpu: Optional[torch.Tensor] = None               # Precomputed GPU dst indices
        self.total_visual_tokens: int = 0
        self.total_anchor_tokens: int = 0

        # 7. Pre-allocated 2-slot Ping-Pong CPU pinned staging buffer + per-layer GPU active workspaces
        self.staging = PinnedStagingBuffer(
            batch_size=batch_size,
            num_kv_heads=num_kv_heads,
            max_tokens=max(64, config.page_tokens * 16),
            head_dim=head_dim,
            dtype=dtype,
            num_slots=2,
        )
        self.decode_ws = LayerDecodeWorkspace(num_layers=num_layers, grow_chunk=128)
        self.event_log = DeferredCudaEventLog(device=device)
        self.copy_stream: Optional[torch.cuda.Stream] = (
            torch.cuda.Stream(device=device)
            if (config.use_async_prefetch and device.type == "cuda" and torch.cuda.is_available())
            else None
        )
        # Reusable per-layer GPU destination buffers (zero redundant .clone() during H2D gather)
        self._active_buf_k: dict[int, Optional[torch.Tensor]] = {
            l: None for l in range(self.shallow_layers, num_layers)
        }
        self._active_buf_v: dict[int, Optional[torch.Tensor]] = {
            l: None for l in range(self.shallow_layers, num_layers)
        }
        # Per-layer CUDA ready events so compute waits ONLY for layer l's DMA (never stalling on l+1)
        self._layer_ready_events: dict[int, Optional[torch.cuda.Event]] = {
            l: None for l in range(self.shallow_layers, num_layers)
        }
        self._group_decisions: dict[int, RoutingDecision] = {}
        self._group_flat_indices_cpu: dict[int, torch.Tensor] = {}
        self._group_valid_masks: dict[int, Optional[torch.Tensor]] = {}
        self._used_masked_sdpa: bool = False

        # Active image registration context during write-once image prefix prefill
        self._pending_image_layout: Optional[SpatialPageLayout] = None
        self._pending_cos_bar: Optional[torch.Tensor] = None
        self._pending_sin_bar: Optional[torch.Tensor] = None
        self._pending_rel_cos: Optional[torch.Tensor] = None
        self._pending_rel_sin: Optional[torch.Tensor] = None

        # Transient Turn-1 single-image prefill KV (popped layer-by-layer right after Turn-1 query_prefill
        # so Turn-1 [Image_1, Question_1] prefill matches SnapKV/VL-Cache/MixKV full-prefill parity!)
        self._same_turn_full_vis_k: dict[int, Optional[torch.Tensor]] = {}
        self._same_turn_full_vis_v: dict[int, Optional[torch.Tensor]] = {}

        # Untimed post-turn oracle recall queue: (layer_idx, q_tilde, idx_cpu, k_pages, text_len_at_route)
        self._pending_oracle_checks: list[tuple[int, torch.Tensor, torch.Tensor, int, int]] = []

        self.diagnostics = SpatialShelfDiagnostics()

    @property
    def total_shelf_pages(self) -> int:
        if self.valid_mask_pages is None:
            return 0
        return int(self.valid_mask_pages.shape[0])

    @property
    def used_masked_sdpa(self) -> bool:
        return self._used_masked_sdpa

    def prepare_new_image(
        self,
        grid_h: int,
        grid_w: int,
        vis_pos_ids_3d: torch.Tensor,
        rotary_emb: torch.nn.Module,
    ) -> SpatialPageLayout:
        """Build 2D anchor + 2D page layout and precompute centroid (cos_bar, sin_bar) for an incoming image."""
        pos_2d = vis_pos_ids_3d[:, 0, :] if vis_pos_ids_3d.ndim == 3 else vis_pos_ids_3d
        layout = build_spatial_page_layout(
            grid_h=grid_h,
            grid_w=grid_w,
            pos_ids_3d=pos_2d,
            rho_a=self.config.rho_a,
            anchor_mode=self.config.anchor_mode,
            page_mode=self.config.page_mode,
            page_h=self.config.page_h,
            page_w=self.config.page_w,
            use_valid_mask=self.config.use_valid_mask,
            align_remainder=self.config.align_remainder,
            seed=self.config.seed + len(self.image_layouts),
            coarse_num_pages=self.config.coarse_num_pages,
            fixed_page_size=(
                self.effective_page_size
                if (self.image_layouts and self.config.page_mode == "coarse_image")
                else None
            ),
        )
        # Keep uniform page_size across the shelf (for coarse_image on single/multi-image sessions)
        if not self.image_layouts:
            self.effective_page_size = layout.page_size
        else:
            # Clear single-image Turn-1 transient prefill buffers when additional images arrive
            self._same_turn_full_vis_k.clear()
            self._same_turn_full_vis_v.clear()
        self._pending_image_layout = layout
        if layout.num_pages > 0:
            cent = layout.page_centroids_3d.unsqueeze(1).expand(3, self.batch_size, -1).contiguous()
            cos_bar, sin_bar = compute_mrope_cos_sin(
                rotary_emb=rotary_emb,
                pos_ids_3d=cent,
                dtype=self.dtype,
                device=self.device,
            )
            self._pending_cos_bar = cos_bar
            self._pending_sin_bar = sin_bar

            if self.config.scorer_mode == "rel_pos_exact_bounds":
                # Precompute exact intra-page relative offset rotation R_{p_j - p_bar_p} (Ablation C Step 4)
                n_pages = layout.num_pages
                p_sz = layout.page_size
                pos_cpu_f = pos_2d.detach().cpu().float()  # (3, N_v)
                safe_idx = layout.page_token_indices.clamp(min=0).reshape(-1)
                tok_pos = pos_cpu_f[:, safe_idx].view(3, n_pages, p_sz)
                delta_pos = tok_pos - layout.page_centroids_3d.unsqueeze(-1)  # (3, N_p, P)
                delta_pos = delta_pos * layout.valid_mask.unsqueeze(0).float()
                delta_flat = delta_pos.reshape(3, 1, n_pages * p_sz).expand(3, self.batch_size, -1).contiguous()
                rel_cos, rel_sin = compute_mrope_cos_sin(
                    rotary_emb=rotary_emb,
                    pos_ids_3d=delta_flat,
                    dtype=self.dtype,
                    device=self.device,
                )
                self._pending_rel_cos = rel_cos
                self._pending_rel_sin = rel_sin
            else:
                self._pending_rel_cos = None
                self._pending_rel_sin = None
        else:
            self._pending_cos_bar = None
            self._pending_sin_bar = None
            self._pending_rel_cos = None
            self._pending_rel_sin = None
        return layout

    def commit_pending_image(self) -> None:
        """Finalize image metadata after all decoder layers finish write-once streaming offload."""
        layout = self._pending_image_layout
        if layout is None:
            return
        prior_pages = self.total_shelf_pages
        base_vis_offset = self.total_visual_tokens
        self.image_layouts.append(layout)
        self.total_visual_tokens += layout.grid_h * layout.grid_w
        self.total_anchor_tokens += int(layout.anchor_indices.numel())

        if layout.anchor_indices.numel() > 0:
            anc_global = layout.anchor_indices.detach().cpu() + base_vis_offset
            if self.anchor_global_vis_order is None:
                self.anchor_global_vis_order = anc_global
            else:
                self.anchor_global_vis_order = torch.cat([self.anchor_global_vis_order, anc_global], dim=0)

        if layout.num_pages > 0:
            if self.valid_mask_pages is None:
                self.valid_mask_pages = layout.valid_mask.clone()
            else:
                self.valid_mask_pages = torch.cat([self.valid_mask_pages, layout.valid_mask], dim=0)
            self._has_invalid_pages = not bool(self.valid_mask_pages.all().item())

            raw_idx = layout.page_token_indices.reshape(-1)
            val_flat = layout.valid_mask.reshape(-1)
            order_new = torch.where(
                val_flat,
                raw_idx + base_vis_offset,
                torch.full_like(raw_idx, 10**9),
            )
            if self.shelf_global_vis_order_flat is None:
                self.shelf_global_vis_order_flat = order_new
            else:
                self.shelf_global_vis_order_flat = torch.cat(
                    [self.shelf_global_vis_order_flat, order_new], dim=0
                )

            rn_new = torch.where(
                layout.right_neighbor_page >= 0,
                layout.right_neighbor_page + prior_pages,
                layout.right_neighbor_page,
            )
            if self.right_neighbor_pages is None:
                self.right_neighbor_pages = rn_new
            else:
                self.right_neighbor_pages = torch.cat([self.right_neighbor_pages, rn_new], dim=0)

            # Precompute GPU right-neighbor src/dst index vectors ONCE per image (zero GPU sync in routing!)
            valid_src_cpu = self.right_neighbor_pages >= 0
            if bool(valid_src_cpu.any().item()):
                src_cpu = torch.nonzero(valid_src_cpu, as_tuple=False).squeeze(-1)
                dst_cpu = self.right_neighbor_pages[src_cpu]
                self._nbr_src_gpu = src_cpu.to(device=self.device)
                self._nbr_dst_gpu = dst_cpu.to(device=self.device)
            else:
                self._nbr_src_gpu = None
                self._nbr_dst_gpu = None

        self._pending_image_layout = None
        self._pending_cos_bar = None
        self._pending_sin_bar = None
        self._pending_rel_cos = None
        self._pending_rel_sin = None

    def append_text_kv(
        self,
        layer_idx: int,
        k_post: torch.Tensor,
        v: torch.Tensor,
        is_pre_image: bool = False,
    ) -> None:
        """Append pure text KV tokens to layer cache (preserving pre-image system prefix chronologically)."""
        if layer_idx < self.shallow_layers:
            if self.shallow_k[layer_idx] is None:
                self.shallow_k[layer_idx] = k_post
                self.shallow_v[layer_idx] = v
            else:
                self.shallow_k[layer_idx] = torch.cat([self.shallow_k[layer_idx], k_post], dim=2)
                self.shallow_v[layer_idx] = torch.cat([self.shallow_v[layer_idx], v], dim=2)
            return

        if (
            is_pre_image
            and len(self.image_layouts) == 0
            and self.cpu_shelf_k[layer_idx] is None
            and self.anchor_k[layer_idx] is None
        ):
            if self.prefix_text_k[layer_idx] is None:
                self.prefix_text_k[layer_idx] = k_post
                self.prefix_text_v[layer_idx] = v
            else:
                self.prefix_text_k[layer_idx] = torch.cat([self.prefix_text_k[layer_idx], k_post], dim=2)
                self.prefix_text_v[layer_idx] = torch.cat([self.prefix_text_v[layer_idx], v], dim=2)
            return

        if self.text_k[layer_idx] is None:
            self.text_k[layer_idx] = k_post
            self.text_v[layer_idx] = v
        else:
            self.text_k[layer_idx] = torch.cat([self.text_k[layer_idx], k_post], dim=2)
            self.text_v[layer_idx] = torch.cat([self.text_v[layer_idx], v], dim=2)

    def ingest_image_layer_kv(
        self,
        layer_idx: int,
        k_pre_vis: torch.Tensor,
        k_post_vis: torch.Tensor,
        v_vis: torch.Tensor,
    ) -> None:
        """Write-Once Layer-Streaming Offload for one image at decoder layer `layer_idx`."""
        if layer_idx < self.shallow_layers:
            if self.shallow_k[layer_idx] is None:
                self.shallow_k[layer_idx] = k_post_vis
                self.shallow_v[layer_idx] = v_vis
            else:
                self.shallow_k[layer_idx] = torch.cat([self.shallow_k[layer_idx], k_post_vis], dim=2)
                self.shallow_v[layer_idx] = torch.cat([self.shallow_v[layer_idx], v_vis], dim=2)
            return

        layout = self._pending_image_layout
        if layout is None:
            raise RuntimeError("prepare_new_image() must be called before ingest_image_layer_kv().")

        # Keep transient reference to Turn-1 single-image visual KV for fair [Image_1, Q1] prefill parity
        # (immediately popped & freed layer-by-layer during Turn-1 query_prefill; skipped for Gate-1 rho_r=1.0)
        if len(self.image_layouts) == 0 and self.config.rho_r < 0.999:
            self._same_turn_full_vis_k[layer_idx] = k_post_vis
            self._same_turn_full_vis_v[layer_idx] = v_vis

        # 1. Retain 2D spatial anchors permanently on GPU
        if layout.anchor_indices.numel() > 0:
            anc_idx_dev = layout.anchor_indices.to(device=k_post_vis.device)
            anc_k = torch.index_select(k_post_vis, dim=2, index=anc_idx_dev)
            anc_v = torch.index_select(v_vis, dim=2, index=anc_idx_dev)
            if self.anchor_k[layer_idx] is None:
                self.anchor_k[layer_idx] = anc_k
                self.anchor_v[layer_idx] = anc_v
            else:
                self.anchor_k[layer_idx] = torch.cat([self.anchor_k[layer_idx], anc_k], dim=2)
                self.anchor_v[layer_idx] = torch.cat([self.anchor_v[layer_idx], anc_v], dim=2)

        # 2. Pack non-anchor visual tokens into 2D pages (N_p, page_size)
        n_pages = layout.num_pages
        if n_pages == 0:
            return

        page_size = layout.page_size
        bsz, h_kv, _, dim = k_post_vis.shape
        flat_idx = layout.page_token_indices.reshape(-1)
        flat_valid = layout.valid_mask.reshape(-1)
        safe_idx = flat_idx.clamp(min=0).to(device=k_post_vis.device)

        paged_k_post = torch.index_select(k_post_vis, dim=2, index=safe_idx)
        paged_v = torch.index_select(v_vis, dim=2, index=safe_idx)

        all_valid = bool(flat_valid.all().item())
        if not all_valid:
            invalid_mask = (~flat_valid).to(device=k_post_vis.device).view(1, 1, -1, 1)
            paged_k_post = paged_k_post.masked_fill(invalid_mask, 0.0)
            paged_v = paged_v.masked_fill(invalid_mask, 0.0)

        # 3. Streamingly offload Post-RoPE visual KV pages to CPU pinned RAM (freeing GPU immediately!)
        cpu_k_new = allocate_cpu_tensor(tuple(paged_k_post.shape), dtype=paged_k_post.dtype, pin_if_cuda=True)
        cpu_v_new = allocate_cpu_tensor(tuple(paged_v.shape), dtype=paged_v.dtype, pin_if_cuda=True)
        cpu_k_new.copy_(paged_k_post, non_blocking=False)
        cpu_v_new.copy_(paged_v, non_blocking=False)

        if self.cpu_shelf_k[layer_idx] is None:
            self.cpu_shelf_k[layer_idx] = cpu_k_new
            self.cpu_shelf_v[layer_idx] = cpu_v_new
        else:
            old_k = self.cpu_shelf_k[layer_idx]
            old_v = self.cpu_shelf_v[layer_idx]
            new_shape = (bsz, h_kv, old_k.shape[2] + cpu_k_new.shape[2], dim)
            merged_k = allocate_cpu_tensor(new_shape, dtype=cpu_k_new.dtype, pin_if_cuda=True)
            merged_v = allocate_cpu_tensor(new_shape, dtype=cpu_v_new.dtype, pin_if_cuda=True)
            merged_k[:, :, : old_k.shape[2], :].copy_(old_k)
            merged_k[:, :, old_k.shape[2] :, :].copy_(cpu_k_new)
            merged_v[:, :, : old_v.shape[2], :].copy_(old_v)
            merged_v[:, :, old_v.shape[2] :, :].copy_(cpu_v_new)
            self.cpu_shelf_k[layer_idx] = merged_k
            self.cpu_shelf_v[layer_idx] = merged_v

        # 4. At G=4 group entry layers ONLY, build Pre-RoPE [m, M] directory on GPU
        if layer_idx in self.entry_to_group_idx:
            g_idx = self.entry_to_group_idx[layer_idx]
            paged_k_pre_flat = torch.index_select(k_pre_vis, dim=2, index=safe_idx)
            if self.config.scorer_mode == "rel_pos_exact_bounds":
                assert self._pending_rel_cos is not None and self._pending_rel_sin is not None
                paged_k_pre_flat = apply_forward_mrope(
                    paged_k_pre_flat,
                    self._pending_rel_cos.unsqueeze(1),
                    self._pending_rel_sin.unsqueeze(1),
                )
            paged_k_pre = paged_k_pre_flat.view(bsz, h_kv, n_pages, page_size, dim)
            valid_4d = layout.valid_mask.to(device=k_pre_vis.device).view(1, 1, n_pages, page_size, 1)

            if layout.use_valid_mask and (not all_valid):
                k_for_min = paged_k_pre.masked_fill(~valid_4d, float("inf"))
                k_for_max = paged_k_pre.masked_fill(~valid_4d, float("-inf"))
                m_pre = k_for_min.min(dim=3).values
                M_pre = k_for_max.max(dim=3).values
            else:
                if not all_valid:
                    paged_k_pre = paged_k_pre.masked_fill(~valid_4d, 0.0)
                m_pre = paged_k_pre.min(dim=3).values
                M_pre = paged_k_pre.max(dim=3).values

            m_post = None
            M_post = None
            if self.config.scorer_mode == "post_rope_bbox":
                pk_post_5d = paged_k_post.view(bsz, h_kv, n_pages, page_size, dim)
                if layout.use_valid_mask and (not all_valid):
                    m_post = pk_post_5d.masked_fill(~valid_4d, float("inf")).min(dim=3).values
                    M_post = pk_post_5d.masked_fill(~valid_4d, float("-inf")).max(dim=3).values
                else:
                    m_post = pk_post_5d.min(dim=3).values
                    M_post = pk_post_5d.max(dim=3).values

            assert self._pending_cos_bar is not None and self._pending_sin_bar is not None
            self.directories[g_idx].append(
                m_pre_new=m_pre,
                M_pre_new=M_pre,
                cos_bar_new=self._pending_cos_bar,
                sin_bar_new=self._pending_sin_bar,
                m_post_new=m_post,
                M_post_new=M_post,
            )

    def _expand_page_indices_to_token_indices_cpu(
        self,
        page_indices: torch.Tensor,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        """Convert selected page IDs -> monotonic-order flat CPU shelf token indices (+ optional ragged mask)."""
        page_size = self.effective_page_size
        offsets = torch.arange(page_size, dtype=torch.long)
        idx_cpu = page_indices.detach().to("cpu", dtype=torch.long)
        has_invalid = self.config.use_valid_mask and self._has_invalid_pages
        order_flat = self.shelf_global_vis_order_flat

        if idx_cpu.ndim == 2:
            p_ids = idx_cpu[0]  # (K_sel,)
            tok_mat = p_ids.unsqueeze(1) * page_size + offsets.unsqueeze(0)
            flat = tok_mat.reshape(-1)
            if has_invalid and self.valid_mask_pages is not None:
                val_mat = torch.index_select(self.valid_mask_pages, dim=0, index=p_ids).reshape(-1)
                flat = flat[val_mat]
            if order_flat is not None and flat.numel() > 1:
                sort_ord = torch.argsort(order_flat[flat], stable=True)
                flat = flat[sort_ord]
            return flat, None, idx_cpu

        elif idx_cpu.ndim == 3:
            p_ids_h = idx_cpu[0]  # (H_kv, K_sel)
            h_kv = int(p_ids_h.shape[0])
            per_head_flats: list[torch.Tensor] = []
            for h in range(h_kv):
                ph = p_ids_h[h]
                flat_h = (ph.unsqueeze(1) * page_size + offsets.unsqueeze(0)).reshape(-1)
                if has_invalid and self.valid_mask_pages is not None:
                    val_h = torch.index_select(self.valid_mask_pages, dim=0, index=ph).reshape(-1)
                    flat_h = flat_h[val_h]
                if order_flat is not None and flat_h.numel() > 1:
                    sort_ord = torch.argsort(order_flat[flat_h], stable=True)
                    flat_h = flat_h[sort_ord]
                per_head_flats.append(flat_h)

            lengths = [int(t.numel()) for t in per_head_flats]
            max_len = max(lengths) if lengths else 0
            min_len = min(lengths) if lengths else 0
            if max_len == min_len:
                return torch.stack(per_head_flats, dim=0), None, idx_cpu

            padded_idx = torch.zeros((h_kv, max_len), dtype=torch.long)
            valid_mask_h = torch.zeros((1, h_kv, max_len), dtype=torch.bool)
            for h, flat_h in enumerate(per_head_flats):
                n_h = int(flat_h.numel())
                if n_h > 0:
                    padded_idx[h, :n_h] = flat_h
                    valid_mask_h[0, h, :n_h] = True
            return padded_idx, valid_mask_h, idx_cpu

        else:
            raise ValueError(f"Unexpected page_indices shape: {idx_cpu.shape}")

    def _ensure_layer_active_capacity(self, layer_idx: int, k_tok: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Ensure per-layer reusable GPU destination workspace has capacity >= k_tok."""
        cur_k = self._active_buf_k[layer_idx]
        cur_v = self._active_buf_v[layer_idx]
        if (
            cur_k is None
            or cur_v is None
            or cur_k.shape[2] < k_tok
            or cur_k.shape[0] < self.batch_size
        ):
            alloc_tok = max(1, k_tok)
            cur_k = torch.empty(
                (self.batch_size, self.num_kv_heads, alloc_tok, self.head_dim),
                dtype=self.dtype,
                device=self.device,
            )
            cur_v = torch.empty(
                (self.batch_size, self.num_kv_heads, alloc_tok, self.head_dim),
                dtype=self.dtype,
                device=self.device,
            )
            self._active_buf_k[layer_idx] = cur_k
            self._active_buf_v[layer_idx] = cur_v
        return cur_k, cur_v

    def route_group_at_entry(
        self,
        layer_idx: int,
        q_tilde: torch.Tensor,
        q_pre: torch.Tensor,
    ) -> Optional[RoutingDecision]:
        """Execute Turn-t routing at group entry layer `layer_idx` with ZERO blocking CUDA syncs."""
        if layer_idx not in self.entry_to_group_idx:
            return None
        g_idx = self.entry_to_group_idx[layer_idx]
        directory = self.directories[g_idx]
        n_pages = directory.num_pages
        if n_pages == 0 or self.config.rho_r <= 0.0:
            for l in directory.layers:
                self.active_vis_k[l] = None
                self.active_vis_v[l] = None
                self.active_vis_valid_mask[l] = None
                self._layer_ready_events[l] = None
            return None

        page_size = self.effective_page_size
        if self.config.rho_r >= 0.999:
            k_pages = n_pages
        else:
            rho_a_eff = 0.0 if self.config.anchor_mode == "none" else self.config.rho_a
            target_deep_tokens = int(round(self.total_visual_tokens * (rho_a_eff + self.config.rho_r)))
            target_routed_tokens = max(
                int(round(self.total_visual_tokens * self.config.rho_r)),
                target_deep_tokens - self.total_anchor_tokens,
            )
            k_pages = max(1, int(round(target_routed_tokens / float(max(1, page_size)))))
            k_pages = min(k_pages, n_pages)

        with self.event_log.record_span("routing"):
            fk_same_turn = self._same_turn_full_vis_k.get(layer_idx)
            if (
                self.config.exact_prefill_turn_routing
                and fk_same_turn is not None
                and len(self.image_layouts) == 1
                and self.image_layouts[0].num_pages == n_pages
            ):
                # Exp 3.8: Exact prefill-turn page selection while full visual KV is already on GPU (0 extra H2D)
                bsz_q, h_q_cur, q_len_cur, d_cur = q_tilde.shape
                g_gqa_cur = h_q_cur // self.num_kv_heads
                q_f = q_tilde.float().view(bsz_q, self.num_kv_heads, g_gqa_cur, q_len_cur, d_cur)
                vis_logits_all = torch.einsum("bhgqd,bhnd->bhgqn", q_f, fk_same_turn.float()) / (d_cur**0.5)
                ctx_parts = [t for t in (self.prefix_text_k[layer_idx], self.text_k[layer_idx]) if t is not None]
                if ctx_parts:
                    ctx_k = ctx_parts[0] if len(ctx_parts) == 1 else torch.cat(ctx_parts, dim=2)
                    ctx_logits = torch.einsum("bhgqd,bhkd->bhgqk", q_f, ctx_k.float()) / (d_cur**0.5)
                    all_logits = torch.cat([vis_logits_all, ctx_logits], dim=-1)
                    lse_all = torch.logsumexp(all_logits, dim=-1, keepdim=True)
                else:
                    lse_all = torch.logsumexp(vis_logits_all, dim=-1, keepdim=True)
                vis_probs = torch.exp(vis_logits_all - lse_all)  # (B, H_kv, G, Q, N_v)

                lay0 = self.image_layouts[0]
                safe_idx = lay0.page_token_indices.reshape(-1).clamp(min=0).to(device=fk_same_turn.device)
                vm_page = lay0.valid_mask.to(device=fk_same_turn.device, dtype=torch.float32).view(
                    1, 1, 1, 1, n_pages, page_size
                )
                page_tok_probs = torch.index_select(vis_probs, dim=-1, index=safe_idx).view(
                    bsz_q, self.num_kv_heads, g_gqa_cur, q_len_cur, n_pages, page_size
                )
                page_q_mass = (page_tok_probs * vm_page).sum(dim=-1)  # (B, H_kv, G, Q, N_p)
                if self.config.query_agg_mode == "max_plus_last":
                    agg = 0.5 * page_q_mass.amax(dim=3) + 0.5 * page_q_mass[:, :, :, -1, :]
                else:
                    agg = page_q_mass.mean(dim=3)
                scores_q = agg.reshape(bsz_q, h_q_cur, n_pages)
            else:
                m_pre_eff = directory.get_m_pre(q_tilde.dtype)
                M_pre_eff = directory.get_M_pre(q_tilde.dtype)
                assert (
                    m_pre_eff is not None
                    and M_pre_eff is not None
                    and directory.cos_bar is not None
                    and directory.sin_bar is not None
                )
                use_softmax_cal = (
                    (self.config.bound_mode == "ellipsoid")
                    if self.config.use_query_softmax is None
                    else bool(self.config.use_query_softmax)
                )
                sink_lse: Optional[torch.Tensor] = None
                if use_softmax_cal and self.config.use_sink_calibration:
                    sink_parts = [
                        t
                        for t in (
                            self.prefix_text_k[layer_idx],
                            self.anchor_k[layer_idx],
                            self.text_k[layer_idx],
                        )
                        if t is not None
                    ]
                    if sink_parts:
                        sink_k = sink_parts[0] if len(sink_parts) == 1 else torch.cat(sink_parts, dim=2)
                        bsz_q, h_q_cur, q_len_cur, d_cur = q_tilde.shape
                        g_gqa_cur = h_q_cur // self.num_kv_heads
                        q_f = q_tilde.float().view(bsz_q, self.num_kv_heads, g_gqa_cur, q_len_cur, d_cur)
                        sink_logits = torch.einsum("bhgqd,bhkd->bhgqk", q_f, sink_k.float()) / (d_cur**0.5)
                        sink_lse = torch.logsumexp(sink_logits, dim=-1)  # (B, H_kv, G, Q_sel)

                scores_q = score_pages_with_bounds(
                    q_tilde=q_tilde,
                    q_pre=q_pre,
                    m_pre=m_pre_eff,
                    M_pre=M_pre_eff,
                    cos_bar=directory.cos_bar,
                    sin_bar=directory.sin_bar,
                    scorer_mode=self.config.scorer_mode,
                    m_post=directory.m_post,
                    M_post=directory.M_post,
                    query_chunk_size=self.config.query_chunk_size,
                    bound_mode=self.config.bound_mode,
                    normalize_per_query_softmax=use_softmax_cal,
                    sink_lse=sink_lse,
                    query_agg_mode=self.config.query_agg_mode,
                    ellipsoid_beta=self.config.ellipsoid_beta,
                )

            # Lightweight horizontal reading-order continuation (precomputed GPU indices -> 0 sync!)
            h_w = float(self.config.horiz_continuation_weight)
            if (
                h_w > 0.0
                and k_pages < n_pages
                and self._nbr_src_gpu is not None
                and self._nbr_dst_gpu is not None
                and self.config.page_mode in ("morton_2d", "grid_2d")
                and self.right_neighbor_pages is not None
                and int(self.right_neighbor_pages.shape[0]) == n_pages
            ):
                bonus = scores_q[:, :, self._nbr_src_gpu].clamp(min=0.0) * h_w
                scores_q = scores_q.clone()
                scores_q.index_add_(2, self._nbr_dst_gpu, bonus)

            decision = route_gqa_pages(
                scores_per_q_head=scores_q,
                num_kv_heads=self.num_kv_heads,
                k_pages=k_pages,
                gqa_mode=self.config.gqa_mode,
            )

        flat_tok_cpu, valid_mask_opt, idx_cpu = self._expand_page_indices_to_token_indices_cpu(
            decision.page_indices
        )
        # Complete cross-KV overlap accounting on CPU tensor `idx_cpu` (zero extra GPU sync!)
        if decision.cross_kv_unique_pages < 0:
            u_kv, overlap = _compute_cross_kv_overlap(idx_cpu, self.num_kv_heads, n_pages, k_pages)
            decision.cross_kv_unique_pages = u_kv
            decision.head_overlap_ratio = overlap

        self.diagnostics.pcie_bloat_ratios.append(decision.pcie_page_bloat_ratio)
        self.diagnostics.head_overlap_ratios.append(decision.head_overlap_ratio)
        self.diagnostics.cross_kv_unique_pages_log.append(decision.cross_kv_unique_pages)
        self.diagnostics.last_selected_page_tensors[g_idx] = idx_cpu
        self._group_decisions[g_idx] = decision
        self._group_flat_indices_cpu[g_idx] = flat_tok_cpu
        self._group_valid_masks[g_idx] = valid_mask_opt

        # Queue untimed oracle recall check (executed strictly outside timers in run_untimed_turn_diagnostics!)
        if self.config.record_oracle_recall and self.cpu_shelf_k[layer_idx] is not None:
            tk_cur = self.text_k.get(layer_idx)
            text_len_at_route = 0 if tk_cur is None else int(tk_cur.shape[2])
            self._pending_oracle_checks.append(
                (layer_idx, q_tilde.detach().clone(), idx_cpu.clone(), k_pages, text_len_at_route)
            )

        # Gather entry layer r_g via CPU pinned Ping slot 0 and enqueue r_g + 1 via Pong slot 1
        with self.event_log.record_span("h2d"):
            self._gather_layer_from_shelf(layer_idx, flat_tok_cpu, ping_pong_slot=0, async_stream=None)
            if len(directory.layers) > 1 and self.copy_stream is not None:
                next_l = directory.layers[1]
                self._gather_layer_from_shelf(next_l, flat_tok_cpu, ping_pong_slot=1, async_stream=self.copy_stream)
        return decision

    def _gather_layer_from_shelf(
        self,
        layer_idx: int,
        flat_tok_cpu: torch.Tensor,
        ping_pong_slot: int,
        async_stream: Optional[torch.cuda.Stream] = None,
    ) -> None:
        shelf_k = self.cpu_shelf_k[layer_idx]
        shelf_v = self.cpu_shelf_v[layer_idx]
        if shelf_k is None or shelf_v is None or flat_tok_cpu.numel() == 0:
            self.active_vis_k[layer_idx] = None
            self.active_vis_v[layer_idx] = None
            self._layer_ready_events[layer_idx] = None
            return

        k_tok = int(flat_tok_cpu.shape[-1])
        dst_k, dst_v = self._ensure_layer_active_capacity(layer_idx, k_tok)
        gathered_k, gathered_v = self.staging.gather_to_device(
            shelf_k=shelf_k,
            shelf_v=shelf_v,
            token_indices_cpu=flat_tok_cpu,
            target_device=self.device,
            dst_k=dst_k,
            dst_v=dst_v,
            copy_stream=async_stream,
            slot=ping_pong_slot,
        )
        self.active_vis_k[layer_idx] = gathered_k
        self.active_vis_v[layer_idx] = gathered_v
        g_idx = self.layer_to_group_idx[layer_idx]
        vm = self._group_valid_masks.get(g_idx)
        if vm is not None:
            self._used_masked_sdpa = True
        self.active_vis_valid_mask[layer_idx] = vm.to(device=self.device) if vm is not None else None
        if async_stream is not None and self.device.type == "cuda" and torch.cuda.is_available():
            ev = torch.cuda.Event()
            ev.record(async_stream)
            self._layer_ready_events[layer_idx] = ev
        else:
            self._layer_ready_events[layer_idx] = None

        decision = self._group_decisions.get(g_idx)
        page_sz = max(1, self.effective_page_size)
        elem_bytes = gathered_k.element_size()
        actual_bytes = 2 * tensor_nbytes(gathered_k)
        if decision is not None:
            n_unique_pages = int(round(decision.actual_unique_pages_per_kv_head))
            nominal_bytes = (
                2
                * self.batch_size
                * self.num_kv_heads
                * decision.nominal_k_pages
                * page_sz
                * self.head_dim
                * elem_bytes
            )
            union_bytes = (
                2
                * self.batch_size
                * self.num_kv_heads
                * max(decision.nominal_k_pages, decision.cross_kv_unique_pages)
                * page_sz
                * self.head_dim
                * elem_bytes
            )
        else:
            n_unique_pages = k_tok // page_sz
            nominal_bytes = actual_bytes
            union_bytes = actual_bytes

        self.diagnostics.unique_pages_transferred += n_unique_pages
        self.diagnostics.pcie_transfer_count += 1
        self.diagnostics.pcie_bytes_transferred += actual_bytes
        self.diagnostics.pcie_nominal_bytes += min(actual_bytes, nominal_bytes)
        self.diagnostics.pcie_union_coalesced_bytes += union_bytes

    def ensure_layer_routed_ready(self, layer_idx: int) -> None:
        """Ensure layer `layer_idx`'s active routed visual KV is ready and prefetch `layer_idx + 1`."""
        if layer_idx < self.shallow_layers:
            return
        g_idx = self.layer_to_group_idx[layer_idx]
        directory = self.directories[g_idx]
        flat_tok_cpu = self._group_flat_indices_cpu.get(g_idx)
        if flat_tok_cpu is None or flat_tok_cpu.numel() == 0:
            return

        pos_in_group = directory.layers.index(layer_idx)
        if self.copy_stream is not None:
            ev = self._layer_ready_events.get(layer_idx)
            if ev is not None:
                torch.cuda.current_stream(self.device).wait_event(ev)
                self._layer_ready_events[layer_idx] = None
            elif self.active_vis_k[layer_idx] is None:
                self._gather_layer_from_shelf(
                    layer_idx,
                    flat_tok_cpu,
                    ping_pong_slot=pos_in_group % 2,
                    async_stream=None,
                )
            if pos_in_group + 1 < len(directory.layers):
                next_l = directory.layers[pos_in_group + 1]
                if self.active_vis_k[next_l] is None:
                    slot = (pos_in_group + 1) % 2
                    self._gather_layer_from_shelf(
                        next_l,
                        flat_tok_cpu,
                        ping_pong_slot=slot,
                        async_stream=self.copy_stream,
                    )
        else:
            if self.active_vis_k[layer_idx] is None:
                with self.event_log.record_span("h2d"):
                    self._gather_layer_from_shelf(
                        layer_idx,
                        flat_tok_cpu,
                        ping_pong_slot=pos_in_group % 2,
                        async_stream=None,
                    )

    def commit_decode_workspace(self) -> None:
        """Commit any newly decoded tokens from pre-allocated workspace into persistent text KV."""
        self.decode_ws.commit_turn(
            commit_layer_fn=lambda l, nk, nv: self.append_text_kv(l, nk, nv),
            batch_size=self.batch_size,
        )

    def flush_event_timings(self) -> tuple[float, float]:
        """Settle deferred CUDA event timings after turn boundary sync; return `(route_ms, h2d_ms)` delta."""
        totals = self.event_log.flush(synchronize_if_needed=False)
        r_ms = float(totals.get("routing", 0.0))
        h_ms = float(totals.get("h2d", 0.0))
        self.diagnostics.routing_ms += r_ms
        self.diagnostics.h2d_ms += h_ms
        return r_ms, h_ms

    def run_pending_oracle_checks(self) -> None:
        """Evaluate queued invariant Post-RoPE Oracle Page Recall@K strictly OUTSIDE timed inference."""
        if not self._pending_oracle_checks:
            return
        for layer_idx, q_tilde, idx_cpu, k_pages, text_len_at_route in self._pending_oracle_checks:
            shelf_k = self.cpu_shelf_k.get(layer_idx)
            if shelf_k is None:
                continue
            tk_full = self.text_k.get(layer_idx)
            tk_causal = (
                tk_full[:, :, :text_len_at_route, :]
                if (tk_full is not None and text_len_at_route > 0)
                else None
            )
            ctx_parts = [
                t
                for t in (
                    self.prefix_text_k.get(layer_idx),
                    self.anchor_k.get(layer_idx),
                    tk_causal,
                )
                if t is not None
            ]
            recall = compute_oracle_page_recall(
                q_tilde=q_tilde,
                shelf_k_post=shelf_k,
                page_size=self.effective_page_size,
                valid_mask_pages=self.valid_mask_pages,
                selected_pages=idx_cpu,
                k_pages=k_pages,
                context_k_parts=ctx_parts,
                force_per_kv_oracle=self.config.force_per_kv_oracle,
            )
            self.diagnostics.oracle_recalls.append(recall)
        self._pending_oracle_checks.clear()

    def clear_active_routed_for_new_turn(self) -> None:
        """Commit prior turn's decode workspace and reset active routed views before a new turn."""
        self.commit_decode_workspace()
        if self.copy_stream is not None and self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.current_stream(self.device).wait_stream(self.copy_stream)
        for l in range(self.shallow_layers, self.num_layers):
            self.active_vis_k[l] = None
            self.active_vis_v[l] = None
            self.active_vis_valid_mask[l] = None
            self._layer_ready_events[l] = None
        self._group_decisions.clear()
        self._group_flat_indices_cpu.clear()
        self._group_valid_masks.clear()
        self._same_turn_full_vis_k.clear()
        self._same_turn_full_vis_v.clear()

    def pop_same_turn_full_prefill_kv(
        self, layer_idx: int
    ) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Consume transient Turn-1 full visual KV at `layer_idx` if present, freeing GPU memory immediately."""
        if layer_idx < self.shallow_layers:
            return None, None
        fk = self._same_turn_full_vis_k.pop(layer_idx, None)
        fv = self._same_turn_full_vis_v.pop(layer_idx, None)
        if fk is None or fv is None:
            return None, None
        k_parts: list[torch.Tensor] = []
        v_parts: list[torch.Tensor] = []
        if self.prefix_text_k[layer_idx] is not None:
            k_parts.append(self.prefix_text_k[layer_idx])
            v_parts.append(self.prefix_text_v[layer_idx])
        k_parts.append(fk)
        v_parts.append(fv)
        if self.text_k[layer_idx] is not None:
            k_parts.append(self.text_k[layer_idx])
            v_parts.append(self.text_v[layer_idx])
        if len(k_parts) == 1:
            return k_parts[0], v_parts[0]
        return torch.cat(k_parts, dim=2), torch.cat(v_parts, dim=2)

    def get_active_kv(self, layer_idx: int) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Assemble the active GPU KV cache `[Prefix_Text, Anchors, Active_Routed_Pages, Post_Text]`."""
        if layer_idx < self.shallow_layers:
            return self.shallow_k[layer_idx], self.shallow_v[layer_idx]

        k_parts: list[torch.Tensor] = []
        v_parts: list[torch.Tensor] = []
        if self.prefix_text_k[layer_idx] is not None:
            k_parts.append(self.prefix_text_k[layer_idx])
            v_parts.append(self.prefix_text_v[layer_idx])
        if self.anchor_k[layer_idx] is not None:
            k_parts.append(self.anchor_k[layer_idx])
            v_parts.append(self.anchor_v[layer_idx])
        if self.active_vis_k[layer_idx] is not None:
            k_parts.append(self.active_vis_k[layer_idx])
            v_parts.append(self.active_vis_v[layer_idx])
        if self.text_k[layer_idx] is not None:
            k_parts.append(self.text_k[layer_idx])
            v_parts.append(self.text_v[layer_idx])

        if not k_parts:
            return None, None
        if len(k_parts) == 1:
            return k_parts[0], v_parts[0]
        return torch.cat(k_parts, dim=2), torch.cat(v_parts, dim=2)

    def get_full_archive_kv_for_layer(
        self, layer_idx: int
    ) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Single-layer full prior visual KV recall for `archive_visibility_mode='full_visible_recall'`.

        Temporarily streams 1 layer's prior CPU shelf KV onto GPU in chronological visual order
        so newly appended images attend to 100% of prior images without holding all layers on GPU!
        """
        if layer_idx < self.shallow_layers:
            return self.shallow_k[layer_idx], self.shallow_v[layer_idx]

        shelf_k = self.cpu_shelf_k[layer_idx]
        shelf_v = self.cpu_shelf_v[layer_idx]
        if shelf_k is None or shelf_v is None:
            return self.get_active_kv(layer_idx)

        # Extract valid cold shelf tokens on CPU, transfer 1 layer to device, merge with anchors in raster order
        if self._has_invalid_pages and self.valid_mask_pages is not None:
            flat_valid = self.valid_mask_pages.reshape(-1)
            valid_pos = torch.nonzero(flat_valid, as_tuple=False).squeeze(-1)
            cold_k = torch.index_select(shelf_k, dim=2, index=valid_pos).to(device=self.device)
            cold_v = torch.index_select(shelf_v, dim=2, index=valid_pos).to(device=self.device)
            cold_ord = (
                self.shelf_global_vis_order_flat[valid_pos]
                if self.shelf_global_vis_order_flat is not None
                else None
            )
        else:
            cold_k = shelf_k.to(device=self.device)
            cold_v = shelf_v.to(device=self.device)
            cold_ord = self.shelf_global_vis_order_flat

        anc_k = self.anchor_k[layer_idx]
        anc_v = self.anchor_v[layer_idx]
        if anc_k is not None and anc_v is not None:
            vis_k = torch.cat([anc_k, cold_k], dim=2)
            vis_v = torch.cat([anc_v, cold_v], dim=2)
            if self.anchor_global_vis_order is not None and cold_ord is not None:
                comb_ord = torch.cat([self.anchor_global_vis_order, cold_ord], dim=0)
                if comb_ord.numel() == vis_k.shape[2]:
                    sort_idx = torch.argsort(comb_ord, stable=True).to(device=self.device)
                    vis_k = torch.index_select(vis_k, dim=2, index=sort_idx)
                    vis_v = torch.index_select(vis_v, dim=2, index=sort_idx)
        else:
            vis_k, vis_v = cold_k, cold_v
            if cold_ord is not None and cold_ord.numel() == vis_k.shape[2]:
                sort_idx = torch.argsort(cold_ord, stable=True).to(device=self.device)
                vis_k = torch.index_select(vis_k, dim=2, index=sort_idx)
                vis_v = torch.index_select(vis_v, dim=2, index=sort_idx)

        k_parts: list[torch.Tensor] = []
        v_parts: list[torch.Tensor] = []
        if self.prefix_text_k[layer_idx] is not None:
            k_parts.append(self.prefix_text_k[layer_idx])
            v_parts.append(self.prefix_text_v[layer_idx])
        k_parts.append(vis_k)
        v_parts.append(vis_v)
        if self.text_k[layer_idx] is not None:
            k_parts.append(self.text_k[layer_idx])
            v_parts.append(self.text_v[layer_idx])
        return torch.cat(k_parts, dim=2), torch.cat(v_parts, dim=2)

    def get_active_past_valid_mask(self, layer_idx: int) -> Optional[torch.Tensor]:
        """Return `(B, H_kv, past_len)` bool valid mask ONLY when ragged per-head padding exists; else None."""
        if layer_idx < self.shallow_layers:
            return None
        avm = self.active_vis_valid_mask[layer_idx]
        if avm is None or self.active_vis_k[layer_idx] is None:
            return None

        parts: list[torch.Tensor] = []
        bsz, h_kv = self.batch_size, self.num_kv_heads
        if self.prefix_text_k[layer_idx] is not None:
            parts.append(
                torch.ones((bsz, h_kv, int(self.prefix_text_k[layer_idx].shape[2])), dtype=torch.bool, device=self.device)
            )
        if self.anchor_k[layer_idx] is not None:
            parts.append(
                torch.ones((bsz, h_kv, int(self.anchor_k[layer_idx].shape[2])), dtype=torch.bool, device=self.device)
            )
        parts.append(avm.expand(bsz, -1, -1))
        if self.text_k[layer_idx] is not None:
            parts.append(
                torch.ones((bsz, h_kv, int(self.text_k[layer_idx].shape[2])), dtype=torch.bool, device=self.device)
            )
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=2)

    def get_turn_active_visual_mask(self) -> torch.Tensor:
        """Return `(N_v_total,)` float32 tensor in `[0, 1]` of GPU-active visual tokens on the current turn."""
        n_v = self.total_visual_tokens
        if n_v == 0:
            return torch.zeros((0,), dtype=torch.float32)
        mask = torch.zeros((n_v,), dtype=torch.float32)
        if self.anchor_global_vis_order is not None and self.anchor_global_vis_order.numel() > 0:
            anc = self.anchor_global_vis_order
            mask[anc[anc < n_v]] = 1.0

        order_flat = self.shelf_global_vis_order_flat
        if order_flat is not None and self._group_flat_indices_cpu:
            n_groups = max(1, len(self._group_flat_indices_cpu))
            for g_idx, flat_idx in self._group_flat_indices_cpu.items():
                if flat_idx.numel() == 0:
                    continue
                if flat_idx.ndim == 1:
                    vis_ids = order_flat[flat_idx]
                    vis_ids = vis_ids[vis_ids < n_v]
                    if vis_ids.numel() > 0:
                        mask.index_add_(0, vis_ids, torch.full((vis_ids.numel(),), 1.0 / float(n_groups)))
                elif flat_idx.ndim == 2:
                    h_kv = int(flat_idx.shape[0])
                    vm = self._group_valid_masks.get(g_idx)
                    weight = 1.0 / float(n_groups * max(1, h_kv))
                    for h in range(h_kv):
                        fh = flat_idx[h]
                        if vm is not None:
                            fh = fh[vm[0, h]]
                        vis_ids = order_flat[fh]
                        vis_ids = vis_ids[vis_ids < n_v]
                        if vis_ids.numel() > 0:
                            mask.index_add_(0, vis_ids, torch.full((vis_ids.numel(),), weight))
        return mask.clamp(0.0, 1.0)

    def measure_geometry_stats(self) -> dict[str, float]:
        """Return 2D centroid residual stats and tiny-image (`<P` tokens) anchor stats (Ablation B)."""
        if not self.image_layouts:
            return {
                "dh_mean": 0.0,
                "dh_p95": 0.0,
                "dh_max": 0.0,
                "dw_mean": 0.0,
                "dw_p95": 0.0,
                "dw_max": 0.0,
                "tiny_image_pct": 0.0,
                "actual_anchor_pct": 0.0,
            }
        n_img = len(self.image_layouts)
        paged = [lay for lay in self.image_layouts if lay.num_pages > 0]
        n_tiny = sum(1 for lay in self.image_layouts if lay.is_tiny_all_anchor)
        return {
            "dh_mean": sum(l.dh_mean for l in paged) / max(1, len(paged)),
            "dh_p95": sum(l.dh_p95 for l in paged) / max(1, len(paged)),
            "dh_max": max((l.dh_max for l in paged), default=0.0),
            "dw_mean": sum(l.dw_mean for l in paged) / max(1, len(paged)),
            "dw_p95": sum(l.dw_p95 for l in paged) / max(1, len(paged)),
            "dw_max": max((l.dw_max for l in paged), default=0.0),
            "tiny_image_pct": 100.0 * float(n_tiny) / float(n_img),
            "actual_anchor_pct": 100.0 * float(self.total_anchor_tokens) / float(max(1, self.total_visual_tokens)),
        }

    def measure_memory_stats(self) -> dict[str, float]:
        """Exact byte-level visual memory accounting in binary MiB (2^20 B)."""
        elem_bytes = torch.empty((), dtype=self.dtype).element_size()
        full_vis_bytes = (
            2
            * self.num_layers
            * self.batch_size
            * self.num_kv_heads
            * self.total_visual_tokens
            * self.head_dim
            * elem_bytes
        )

        shallow_vis_bytes = (
            2
            * self.shallow_layers
            * self.batch_size
            * self.num_kv_heads
            * self.total_visual_tokens
            * self.head_dim
            * elem_bytes
        )
        anchor_bytes = sum(
            tensor_nbytes(self.anchor_k[l]) + tensor_nbytes(self.anchor_v[l])
            for l in range(self.shallow_layers, self.num_layers)
        )
        active_routed_bytes = sum(
            tensor_nbytes(self.active_vis_k[l]) + tensor_nbytes(self.active_vis_v[l])
            for l in range(self.shallow_layers, self.num_layers)
        )
        directory_bytes = sum(d.gpu_nbytes() for d in self.directories)
        cpu_shelf_bytes = sum(
            tensor_nbytes(self.cpu_shelf_k[l]) + tensor_nbytes(self.cpu_shelf_v[l])
            for l in range(self.shallow_layers, self.num_layers)
        )

        live_visual_bytes = shallow_vis_bytes + anchor_bytes + active_routed_bytes + directory_bytes
        eta_measured = live_visual_bytes / float(max(1, full_vis_bytes))
        eta_theory = self.config.theoretical_eta_gpu(self.num_layers, is_qwen3_vl=self.is_qwen3_vl)

        tiny_img_tokens = sum(
            int(lay.anchor_indices.numel()) for lay in self.image_layouts if lay.is_tiny_all_anchor
        )
        deep_layers = max(0, self.num_layers - self.shallow_layers)
        tiny_img_bytes = (
            2 * deep_layers * self.batch_size * self.num_kv_heads * tiny_img_tokens * self.head_dim * elem_bytes
        )
        active_routed_tokens = 0
        if deep_layers > 0:
            active_routed_tokens = sum(
                int(self.active_vis_k[l].shape[2])
                for l in range(self.shallow_layers, self.num_layers)
                if self.active_vis_k[l] is not None
            ) / float(deep_layers)
        actual_anchor_pct = 100.0 * float(self.total_anchor_tokens) / float(max(1, self.total_visual_tokens))
        actual_routed_pct = 100.0 * float(active_routed_tokens) / float(max(1, self.total_visual_tokens))

        mib = 1024.0 * 1024.0
        return {
            "full_visual_kv_mb": full_vis_bytes / mib,
            "live_visual_kv_mb": live_visual_bytes / mib,
            "shallow_vis_mb": shallow_vis_bytes / mib,
            "anchor_vis_mb": anchor_bytes / mib,
            "active_routed_vis_mb": active_routed_bytes / mib,
            "cpu_shelf_mb": cpu_shelf_bytes / mib,
            "gpu_directory_mb": directory_bytes / mib,
            "tiny_img_anchor_mb": tiny_img_bytes / mib,
            "actual_anchor_pct": actual_anchor_pct,
            "actual_routed_pct": actual_routed_pct,
            "eta_gpu_measured": eta_measured,
            "eta_gpu_theoretical": eta_theory,
            "eta_delta_pp": (eta_measured - eta_theory) * 100.0,
        }
