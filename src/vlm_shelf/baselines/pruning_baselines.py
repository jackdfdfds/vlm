"""Irreversible visual pruning & KV-merging baselines for Chapter 3.

Implements:
- `FullCachePolicy`         : Uncompressed 100% visual KV upper bound
- `FastVPolicy`             : FastV (ECCV 2024), Static Reuse & Turn-wise Refresh
- `PyramidDropPolicy`       : PyramidDrop (CVPR 2025), 4-stage bisection-calibrated Static & Refresh
- `ETPrunePolicy`           : ET-Prune (2026), Sobel text safeguard + partial-QK + risk dynamic budget
- `LOOKMPolicy`             : LOOK-M (EMNLP 2024), Text-Prior eviction + Post-RoPE Pivotal Merging
- `MRoPEDriftControlPolicy` : Fig P1 Part B control (foreground-only vs foreground + 2D uniform anchors)
"""
from __future__ import annotations

import math
from typing import Any, Optional

import cv2
import numpy as np
import torch

from vlm_shelf.baselines.base import VisualMemoryPolicy
from vlm_shelf.config import AnchorMode, calibrate_pdrop_decay_factor, compute_matched_deep_retention_ratio
from vlm_shelf.engine.backbone_adapter import (
    BackboneAdapter,
    compute_partial_qk_attention,
    sdpa_or_flash_attention,
)
from vlm_shelf.env_utils import LayerDecodeWorkspace
from vlm_shelf.profiling import tensor_nbytes
from vlm_shelf.spatial_paging import select_spatial_anchors


class _SegmentedKVCacheMixin:
    """Shared helper storing separate visual and text KV per layer + zero-cat decode workspace."""

    def _init_kv_storage(self, num_layers: int) -> None:
        self.num_layers = num_layers
        self.vis_k: list[Optional[torch.Tensor]] = [None] * num_layers
        self.vis_v: list[Optional[torch.Tensor]] = [None] * num_layers
        self.text_k: list[Optional[torch.Tensor]] = [None] * num_layers
        self.text_v: list[Optional[torch.Tensor]] = [None] * num_layers
        self.decode_ws = LayerDecodeWorkspace(num_layers=num_layers, grow_chunk=128)

    def _commit_decode_ws(self, batch_size: int = 1) -> None:
        if hasattr(self, "decode_ws") and self.decode_ws is not None:
            self.decode_ws.commit_turn(
                commit_layer_fn=lambda l, nk, nv: self._append_text(l, nk, nv),
                batch_size=batch_size,
            )

    def _step_decode_ws(
        self,
        layer_idx: int,
        q_post: torch.Tensor,
        k_post: torch.Tensor,
        v: torch.Tensor,
        scaling: float,
    ) -> torch.Tensor:
        k_all, v_all, past_len = self.decode_ws.step(
            layer_idx=layer_idx,
            get_base_kv_fn=self._get_past,
            k_new=k_post,
            v_new=v,
        )
        return sdpa_or_flash_attention(q_post, k_all, v_all, scaling=scaling, past_len=past_len)

    def _append_vis(self, layer_idx: int, k: torch.Tensor, v: torch.Tensor) -> None:
        if self.vis_k[layer_idx] is None:
            self.vis_k[layer_idx] = k
            self.vis_v[layer_idx] = v
        else:
            self.vis_k[layer_idx] = torch.cat([self.vis_k[layer_idx], k], dim=2)
            self.vis_v[layer_idx] = torch.cat([self.vis_v[layer_idx], v], dim=2)

    def _append_text(self, layer_idx: int, k: torch.Tensor, v: torch.Tensor) -> None:
        if self.text_k[layer_idx] is None:
            self.text_k[layer_idx] = k
            self.text_v[layer_idx] = v
        else:
            self.text_k[layer_idx] = torch.cat([self.text_k[layer_idx], k], dim=2)
            self.text_v[layer_idx] = torch.cat([self.text_v[layer_idx], v], dim=2)

    def _get_past(self, layer_idx: int) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        vk, vv = self.vis_k[layer_idx], self.vis_v[layer_idx]
        tk, tv = self.text_k[layer_idx], self.text_v[layer_idx]
        if vk is not None and tk is not None:
            return torch.cat([vk, tk], dim=2), torch.cat([vv, tv], dim=2)
        if vk is not None:
            return vk, vv
        return tk, tv

    def _default_memory_stats(
        self,
        adapter: Optional[BackboneAdapter],
        total_visual_tokens: int,
        batch_size: int = 1,
        eta_theoretical: Optional[float] = None,
    ) -> dict[str, float]:
        if adapter is None or total_visual_tokens == 0:
            return {
                "full_visual_kv_mb": 0.0,
                "live_visual_kv_mb": 0.0,
                "cpu_shelf_mb": 0.0,
                "gpu_directory_mb": 0.0,
                "eta_gpu_measured": 0.0,
                "eta_gpu_theoretical": 0.0,
            }
        elem_bytes = torch.empty((), dtype=adapter.dtype).element_size()
        full_bytes = (
            2
            * adapter.meta.num_layers
            * batch_size
            * adapter.meta.num_kv_heads
            * total_visual_tokens
            * adapter.meta.head_dim
            * elem_bytes
        )
        live_bytes = sum(
            tensor_nbytes(self.vis_k[l]) + tensor_nbytes(self.vis_v[l])
            for l in range(adapter.meta.num_layers)
        )
        mb = 1024.0 * 1024.0
        eta_m = live_bytes / float(max(1, full_bytes))
        return {
            "full_visual_kv_mb": full_bytes / mb,
            "live_visual_kv_mb": live_bytes / mb,
            "cpu_shelf_mb": 0.0,
            "gpu_directory_mb": 0.0,
            "eta_gpu_measured": eta_m,
            "eta_gpu_theoretical": eta_m if eta_theoretical is None else eta_theoretical,
        }


class FullCachePolicy(VisualMemoryPolicy, _SegmentedKVCacheMixin):
    """Uncompressed 100% visual KV cache upper bound (preserves exact chronological order & zero-cat decode)."""

    implementation_tag: str = "Upper Bound (Full KV Cache)"

    def __init__(self, name: str = "Full Cache") -> None:
        super().__init__()
        self.name = name
        self.full_k: list[Optional[torch.Tensor]] = []
        self.full_v: list[Optional[torch.Tensor]] = []
        self.batch_size = 1
        self.decode_ws: Optional[LayerDecodeWorkspace] = None

    def reset(self, adapter: BackboneAdapter, batch_size: int = 1) -> None:
        self.adapter = adapter
        self.batch_size = batch_size
        self.total_visual_tokens = 0
        self.image_grids = []
        self.full_k = [None] * adapter.meta.num_layers
        self.full_v = [None] * adapter.meta.num_layers
        self.decode_ws = LayerDecodeWorkspace(num_layers=adapter.meta.num_layers, grow_chunk=128)

    def on_turn_start(self, turn_idx: int, image_pils: Optional[list[Any]] = None) -> None:
        super().on_turn_start(turn_idx, image_pils=image_pils)
        self._commit_full_decode()

    def on_turn_end(self) -> None:
        self._commit_full_decode()

    def _commit_full_decode(self) -> None:
        if self.decode_ws is None:
            return

        def _append_full(l: int, nk: torch.Tensor, nv: torch.Tensor) -> None:
            if self.full_k[l] is None:
                self.full_k[l] = nk
                self.full_v[l] = nv
            else:
                self.full_k[l] = torch.cat([self.full_k[l], nk], dim=2)
                self.full_v[l] = torch.cat([self.full_v[l], nv], dim=2)

        self.decode_ws.commit_turn(commit_layer_fn=_append_full, batch_size=self.batch_size)

    def forward_layer(
        self,
        layer_idx: int,
        phase: str,
        q_pre: torch.Tensor,
        q_post: torch.Tensor,
        k_pre: torch.Tensor,
        k_post: torch.Tensor,
        v: torch.Tensor,
        scaling: float,
        vis_span: Optional[tuple[int, int]] = None,
        query_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if phase == "decode" and self.decode_ws is not None:
            k_all, v_all, past_len = self.decode_ws.step(
                layer_idx=layer_idx,
                get_base_kv_fn=lambda l: (self.full_k[l], self.full_v[l]),
                k_new=k_post,
                v_new=v,
            )
            return sdpa_or_flash_attention(q_post, k_all, v_all, scaling=scaling, past_len=past_len)

        if self.full_k[layer_idx] is None:
            past_len = 0
            k_all, v_all = k_post, v
        else:
            past_len = int(self.full_k[layer_idx].shape[2])
            k_all = torch.cat([self.full_k[layer_idx], k_post], dim=2)
            v_all = torch.cat([self.full_v[layer_idx], v], dim=2)
        attn_out = sdpa_or_flash_attention(q_post, k_all, v_all, scaling=scaling, past_len=past_len)
        self.full_k[layer_idx] = k_all
        self.full_v[layer_idx] = v_all
        return attn_out

    def get_memory_stats(self) -> dict[str, float]:
        if self.adapter is None or self.total_visual_tokens == 0:
            return {
                "full_visual_kv_mb": 0.0,
                "live_visual_kv_mb": 0.0,
                "cpu_shelf_mb": 0.0,
                "gpu_directory_mb": 0.0,
                "eta_gpu_measured": 1.0,
                "eta_gpu_theoretical": 1.0,
            }
        elem_bytes = torch.empty((), dtype=self.adapter.dtype).element_size()
        vis_bytes = (
            2
            * self.adapter.meta.num_layers
            * self.batch_size
            * self.adapter.meta.num_kv_heads
            * self.total_visual_tokens
            * self.adapter.meta.head_dim
            * elem_bytes
        )
        mb = 1024.0 * 1024.0
        return {
            "full_visual_kv_mb": vis_bytes / mb,
            "live_visual_kv_mb": vis_bytes / mb,
            "cpu_shelf_mb": 0.0,
            "gpu_directory_mb": 0.0,
            "eta_gpu_measured": 1.0,
            "eta_gpu_theoretical": 1.0,
        }


class FastVPolicy(VisualMemoryPolicy, _SegmentedKVCacheMixin):
    """FastV (ECCV 2024): one-shot attention-based visual pruning after layer `prune_layer` (default 2).

    Supports both `Static Reuse` (prunes once on Turn 1) and `Turn-wise Refresh`
    (recomputes visual selection each turn via the runner).
    """

    def __init__(
        self,
        target_eta_gpu: float = 0.2546,
        prune_layer: int = 2,
        turn_refresh: bool = False,
        name: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.target_eta_gpu = target_eta_gpu
        self.prune_layer = prune_layer
        self.requires_turn_refresh = turn_refresh
        self.name = name or (
            "FastV (Turn-wise Refresh)" if turn_refresh else "FastV (Static Reuse)"
        )
        self._pruned_once = False
        self._keep_indices: Optional[torch.Tensor] = None
        self.batch_size = 1

    def reset(self, adapter: BackboneAdapter, batch_size: int = 1) -> None:
        self.adapter = adapter
        self.batch_size = batch_size
        self.total_visual_tokens = 0
        self.image_grids = []
        self._init_kv_storage(adapter.meta.num_layers)
        self._pruned_once = False
        self._keep_indices = None

    def on_turn_start(self, turn_idx: int, image_pils: Optional[list[Any]] = None) -> None:
        super().on_turn_start(turn_idx, image_pils=image_pils)
        self._commit_decode_ws(self.batch_size)

    def on_turn_end(self) -> None:
        self._commit_decode_ws(self.batch_size)

    def forward_layer(
        self,
        layer_idx: int,
        phase: str,
        q_pre: torch.Tensor,
        q_post: torch.Tensor,
        k_pre: torch.Tensor,
        k_post: torch.Tensor,
        v: torch.Tensor,
        scaling: float,
        vis_span: Optional[tuple[int, int]] = None,
        query_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        assert self.adapter is not None
        if phase == "decode":
            return self._step_decode_ws(layer_idx, q_post, k_post, v, scaling)
        if phase == "image_prefix":
            past_k, past_v = self._get_past(layer_idx)
            past_len = 0 if past_k is None else int(past_k.shape[2])
            k_all = k_post if past_k is None else torch.cat([past_k, k_post], dim=2)
            v_all = v if past_v is None else torch.cat([past_v, v], dim=2)
            out = sdpa_or_flash_attention(q_post, k_all, v_all, scaling=scaling, past_len=past_len)
            if vis_span is not None:
                s, e = vis_span
                if s > 0:
                    self._append_text(layer_idx, k_post[:, :, :s, :], v[:, :, :s, :])
                self._append_vis(layer_idx, k_post[:, :, s:e, :], v[:, :, s:e, :])
                if e < k_post.shape[2]:
                    self._append_text(layer_idx, k_post[:, :, e:, :], v[:, :, e:, :])
            else:
                self._append_text(layer_idx, k_post, v)
            return out

        if phase == "query_prefill":
            eff_prune_layer = min(self.prune_layer, self.adapter.meta.num_layers - 1)
            if (
                (not self._pruned_once)
                and layer_idx == max(0, eff_prune_layer - 1)
                and self.vis_k[layer_idx] is not None
            ):
                n_vis = int(self.vis_k[layer_idx].shape[2])
                deep_ratio = compute_matched_deep_retention_ratio(
                    self.target_eta_gpu, self.adapter.meta.num_layers, eff_prune_layer
                )
                k_keep = max(1, min(n_vis, int(round(n_vis * deep_ratio))))
                past_k, _ = self._get_past(layer_idx)
                assert past_k is not None
                past_len_eval = int(past_k.shape[2])
                k_eval = torch.cat([past_k, k_post], dim=2)
                if query_mask is not None and query_mask.dtype == torch.long:
                    q_idx = query_mask.to(q_post.device) if query_mask.device != q_post.device else query_mask
                    q_sel = torch.index_select(q_post, dim=2, index=q_idx)
                elif query_mask is not None and bool(query_mask.any().item()):
                    q_idx = torch.nonzero(query_mask, as_tuple=False).squeeze(-1).to(q_post.device)
                    q_sel = torch.index_select(q_post, dim=2, index=q_idx)
                else:
                    q_idx = torch.arange(q_post.shape[2], device=q_post.device)
                    q_sel = q_post
                attn_vis = compute_partial_qk_attention(
                    q_sub=q_sel,
                    k_all=k_eval,
                    vis_slice=slice(0, n_vis),
                    scaling=scaling,
                    causal_query_offsets=past_len_eval + q_idx,
                )
                scores = attn_vis.mean(dim=(0, 1, 2))  # (N_vis,)
                keep_idx = torch.topk(scores, k=k_keep, largest=True, sorted=False).indices
                keep_idx, _ = torch.sort(keep_idx)
                self._keep_indices = keep_idx.detach().cpu()
                # Permanently prune all deeper layers l >= eff_prune_layer!
                keep_dev = keep_idx.to(device=k_post.device)
                for l in range(eff_prune_layer, self.adapter.meta.num_layers):
                    if self.vis_k[l] is not None and self.vis_v[l] is not None:
                        self.vis_k[l] = torch.index_select(self.vis_k[l], dim=2, index=keep_dev)
                        self.vis_v[l] = torch.index_select(self.vis_v[l], dim=2, index=keep_dev)
                self._pruned_once = True

        past_k, past_v = self._get_past(layer_idx)
        past_len = 0 if past_k is None else int(past_k.shape[2])
        k_all = k_post if past_k is None else torch.cat([past_k, k_post], dim=2)
        v_all = v if past_v is None else torch.cat([past_v, v], dim=2)
        out = sdpa_or_flash_attention(q_post, k_all, v_all, scaling=scaling, past_len=past_len)
        self._append_text(layer_idx, k_post, v)
        return out

    def get_memory_stats(self) -> dict[str, float]:
        return self._default_memory_stats(
            self.adapter, self.total_visual_tokens, self.batch_size, self.target_eta_gpu
        )

    def get_retained_visual_mask(self) -> torch.Tensor:
        if self._keep_indices is None or self.total_visual_tokens == 0:
            return super().get_retained_visual_mask()
        mask = torch.zeros((self.total_visual_tokens,), dtype=torch.float32)
        valid = self._keep_indices[self._keep_indices < self.total_visual_tokens]
        mask[valid] = 1.0
        return mask


class PyramidDropPolicy(VisualMemoryPolicy, _SegmentedKVCacheMixin):
    """PyramidDrop (CVPR 2025): 4-stage progressive pruning using last-instruction QK score.

    Calibrates geometric decay r via bisection so average visual KV strictly matches `target_eta_gpu`.
    """

    def __init__(
        self,
        target_eta_gpu: float = 0.2546,
        num_stages: int = 4,
        turn_refresh: bool = False,
        name: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.target_eta_gpu = target_eta_gpu
        self.num_stages = num_stages
        self.requires_turn_refresh = turn_refresh
        self.name = name or (
            "PyramidDrop (Turn-wise Refresh)" if turn_refresh else "PyramidDrop (Static Reuse)"
        )
        self._stage_boundaries: list[int] = []
        self._stage_ratios: list[float] = []
        self._pruned_stages: set[int] = set()
        self._active_orig_indices: Optional[torch.Tensor] = None
        self.batch_size = 1

    def reset(self, adapter: BackboneAdapter, batch_size: int = 1) -> None:
        self.adapter = adapter
        self.batch_size = batch_size
        self.total_visual_tokens = 0
        self.image_grids = []
        self._init_kv_storage(adapter.meta.num_layers)
        L = adapter.meta.num_layers
        n_s = min(self.num_stages, max(1, L))
        if n_s >= 2 and L >= 4:
            # Protect shallow layers (L0=2 for Qwen2.5-VL, L0=4 for Qwen3-VL) so tight/standard
            # eta_GPU budgets (18-25%) do not starve deep stages down to 1 visual token!
            l0 = min(4 if adapter.meta.is_qwen3_vl else 2, L - (n_s - 1))
            rem = L - l0
            base, extra = divmod(rem, n_s - 1)
            stage_lens = [l0] + [base + (1 if i < extra else 0) for i in range(n_s - 1)]
        else:
            base, extra = divmod(L, n_s)
            stage_lens = [base + (1 if i < extra else 0) for i in range(n_s)]
        r = calibrate_pdrop_decay_factor(self.target_eta_gpu, stage_lens)
        self._stage_ratios = [r**s for s in range(n_s)]
        self._stage_boundaries = []
        acc = 0
        for s_len in stage_lens[:-1]:
            acc += s_len
            self._stage_boundaries.append(acc)
        self._pruned_stages = set()
        self._active_orig_indices = None

    def on_turn_start(self, turn_idx: int, image_pils: Optional[list[Any]] = None) -> None:
        super().on_turn_start(turn_idx, image_pils=image_pils)
        self._commit_decode_ws(self.batch_size)

    def on_turn_end(self) -> None:
        self._commit_decode_ws(self.batch_size)

    def forward_layer(
        self,
        layer_idx: int,
        phase: str,
        q_pre: torch.Tensor,
        q_post: torch.Tensor,
        k_pre: torch.Tensor,
        k_post: torch.Tensor,
        v: torch.Tensor,
        scaling: float,
        vis_span: Optional[tuple[int, int]] = None,
        query_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        assert self.adapter is not None
        if phase == "decode":
            return self._step_decode_ws(layer_idx, q_post, k_post, v, scaling)
        if phase == "image_prefix":
            past_k, past_v = self._get_past(layer_idx)
            past_len = 0 if past_k is None else int(past_k.shape[2])
            k_all = k_post if past_k is None else torch.cat([past_k, k_post], dim=2)
            v_all = v if past_v is None else torch.cat([past_v, v], dim=2)
            out = sdpa_or_flash_attention(q_post, k_all, v_all, scaling=scaling, past_len=past_len)
            if vis_span is not None:
                s, e = vis_span
                if s > 0:
                    self._append_text(layer_idx, k_post[:, :, :s, :], v[:, :, :s, :])
                self._append_vis(layer_idx, k_post[:, :, s:e, :], v[:, :, s:e, :])
                if e < k_post.shape[2]:
                    self._append_text(layer_idx, k_post[:, :, e:, :], v[:, :, e:, :])
            else:
                self._append_text(layer_idx, k_post, v)
            return out

        if phase == "query_prefill":
            for s_idx, boundary_l in enumerate(self._stage_boundaries, start=1):
                if (
                    layer_idx == boundary_l - 1
                    and s_idx not in self._pruned_stages
                    and self.vis_k[layer_idx] is not None
                ):
                    n_cur = int(self.vis_k[layer_idx].shape[2])
                    if self._active_orig_indices is None:
                        self._active_orig_indices = torch.arange(n_cur, dtype=torch.long)
                    target_n = max(1, min(n_cur, int(round(self.total_visual_tokens * self._stage_ratios[s_idx]))))
                    if target_n < n_cur:
                        past_k, _ = self._get_past(layer_idx)
                        assert past_k is not None
                        k_eval = torch.cat([past_k, k_post], dim=2)
                        # PyramidDrop uses ONLY the last instruction token query (O(N) FlashAttn-safe!)
                        q_last = q_post[:, :, -1:, :]
                        attn_vis = compute_partial_qk_attention(
                            q_sub=q_last, k_all=k_eval, vis_slice=slice(0, n_cur), scaling=scaling
                        )
                        scores = attn_vis.mean(dim=(0, 1, 2))
                        keep_local = torch.topk(scores, k=target_n, largest=True, sorted=False).indices
                        keep_local, _ = torch.sort(keep_local)
                        self._active_orig_indices = self._active_orig_indices[keep_local.cpu()]
                        keep_dev = keep_local.to(device=k_post.device)
                        for l in range(boundary_l, self.adapter.meta.num_layers):
                            if self.vis_k[l] is not None and self.vis_v[l] is not None:
                                self.vis_k[l] = torch.index_select(self.vis_k[l], dim=2, index=keep_dev)
                                self.vis_v[l] = torch.index_select(self.vis_v[l], dim=2, index=keep_dev)
                    self._pruned_stages.add(s_idx)

        past_k, past_v = self._get_past(layer_idx)
        past_len = 0 if past_k is None else int(past_k.shape[2])
        k_all = k_post if past_k is None else torch.cat([past_k, k_post], dim=2)
        v_all = v if past_v is None else torch.cat([past_v, v], dim=2)
        out = sdpa_or_flash_attention(q_post, k_all, v_all, scaling=scaling, past_len=past_len)
        self._append_text(layer_idx, k_post, v)
        return out

    def get_memory_stats(self) -> dict[str, float]:
        return self._default_memory_stats(
            self.adapter, self.total_visual_tokens, self.batch_size, self.target_eta_gpu
        )

    def get_retained_visual_mask(self) -> torch.Tensor:
        if self._active_orig_indices is None or self.total_visual_tokens == 0:
            return super().get_retained_visual_mask()
        mask = torch.zeros((self.total_visual_tokens,), dtype=torch.float32)
        valid = self._active_orig_indices[self._active_orig_indices < self.total_visual_tokens]
        mask[valid] = 1.0
        return mask


def compute_etprune_text_safeguard(
    image_pil: Any,
    grid_h: int,
    grid_w: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute ET-Prune lightweight contrast/edge text-like spatial prior (ET-Prune Eq. 4).

    Returns:
        `(p_i, m_i)` of shape `(grid_h * grid_w,)`: text coverage fraction and binary component mask.
    """
    n_v = grid_h * grid_w
    if image_pil is None:
        return torch.zeros((n_v,), dtype=torch.float32), torch.zeros((n_v,), dtype=torch.bool)

    rgb = np.array(image_pil.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 1.0)
    sx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    sy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(sx * sx + sy * sy)
    max_mag = float(mag.max())
    if max_mag > 1e-6:
        mag_norm = (mag / max_mag) * 255.0
    else:
        mag_norm = np.zeros_like(mag)

    # Local stroke/text-like binary edge mask
    text_mask = (mag_norm >= 50.0).astype(np.uint8)
    # Filter tiny isolated noise pixels via connected components
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(text_mask, connectivity=8)
    accepted = np.zeros_like(text_mask)
    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        w = int(stats[lbl, cv2.CC_STAT_WIDTH])
        h = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        if 4 <= area <= int(0.15 * gray.size) and max(w, h) >= 3:
            accepted[labels == lbl] = 1

    # Project pixel-level text mask onto (grid_h, grid_w) visual token grid
    H_img, W_img = accepted.shape
    p_vals = np.zeros((grid_h, grid_w), dtype=np.float32)
    m_vals = np.zeros((grid_h, grid_w), dtype=bool)
    for r in range(grid_h):
        y0 = int(round(r * H_img / grid_h))
        y1 = max(y0 + 1, int(round((r + 1) * H_img / grid_h)))
        for c in range(grid_w):
            x0 = int(round(c * W_img / grid_w))
            x1 = max(x0 + 1, int(round((c + 1) * W_img / grid_w)))
            patch = accepted[y0:y1, x0:x1]
            cov = float(patch.mean()) if patch.size > 0 else 0.0
            p_vals[r, c] = cov
            m_vals[r, c] = cov >= 0.02
    return torch.from_numpy(p_vals.reshape(-1)), torch.from_numpy(m_vals.reshape(-1))


class ETPrunePolicy(VisualMemoryPolicy, _SegmentedKVCacheMixin):
    """ET-Prune (Static Reuse, Eqs. 2-9): partial-QK reader + text safeguard + risk-calibrated budget."""

    def __init__(
        self,
        target_eta_gpu: float = 0.2546,
        name: str = "ET-Prune (Static Reuse)",
    ) -> None:
        super().__init__()
        self.target_eta_gpu = target_eta_gpu
        self.name = name
        self.batch_size = 1
        self._p_text: Optional[torch.Tensor] = None
        self._m_text: Optional[torch.Tensor] = None
        self._event_layers: list[int] = []
        self._event_alphas: list[float] = [0.4, 0.75, 1.0]
        self._done_events: set[int] = set()
        self._k_star: Optional[int] = None
        self._active_orig_indices: Optional[torch.Tensor] = None

    def reset(self, adapter: BackboneAdapter, batch_size: int = 1) -> None:
        self.adapter = adapter
        self.batch_size = batch_size
        self.total_visual_tokens = 0
        self.image_grids = []
        self._init_kv_storage(adapter.meta.num_layers)
        L = adapter.meta.num_layers
        # Three early-to-mid progressive compaction events (ET-Prune Eq. 9) aligned with eta_GPU
        l1 = min(L - 1, 2)
        l2 = min(L - 1, max(l1 + 1, int(round(L * 0.14))))
        l3 = min(L - 1, max(l2 + 1, int(round(L * 0.25))))
        self._event_layers = sorted(set([l1, l2, l3]))
        self._event_alphas = [
            float(i + 1) / float(len(self._event_layers)) for i in range(len(self._event_layers))
        ]
        self._done_events = set()
        self._k_star = None
        self._p_text = None
        self._m_text = None
        self._active_orig_indices = None

    def prepare_image_metadata(
        self,
        grid_h: int,
        grid_w: int,
        vis_pos_ids_3d: torch.Tensor,
        vis_embeds: Optional[torch.Tensor] = None,
        image_pil: Optional[Any] = None,
    ) -> None:
        super().prepare_image_metadata(grid_h, grid_w, vis_pos_ids_3d, vis_embeds, image_pil)
        p_new, m_new = compute_etprune_text_safeguard(image_pil, grid_h, grid_w)
        if self._p_text is None:
            self._p_text = p_new
            self._m_text = m_new
        else:
            self._p_text = torch.cat([self._p_text, p_new], dim=0)
            self._m_text = torch.cat([self._m_text, m_new], dim=0)

    def on_turn_start(self, turn_idx: int, image_pils: Optional[list[Any]] = None) -> None:
        super().on_turn_start(turn_idx, image_pils=image_pils)
        self._commit_decode_ws(self.batch_size)

    def on_turn_end(self) -> None:
        self._commit_decode_ws(self.batch_size)

    def forward_layer(
        self,
        layer_idx: int,
        phase: str,
        q_pre: torch.Tensor,
        q_post: torch.Tensor,
        k_pre: torch.Tensor,
        k_post: torch.Tensor,
        v: torch.Tensor,
        scaling: float,
        vis_span: Optional[tuple[int, int]] = None,
        query_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        assert self.adapter is not None
        if phase == "decode":
            return self._step_decode_ws(layer_idx, q_post, k_post, v, scaling)
        if phase == "image_prefix":
            past_k, past_v = self._get_past(layer_idx)
            past_len = 0 if past_k is None else int(past_k.shape[2])
            k_all = k_post if past_k is None else torch.cat([past_k, k_post], dim=2)
            v_all = v if past_v is None else torch.cat([past_v, v], dim=2)
            out = sdpa_or_flash_attention(q_post, k_all, v_all, scaling=scaling, past_len=past_len)
            if vis_span is not None:
                s, e = vis_span
                if s > 0:
                    self._append_text(layer_idx, k_post[:, :, :s, :], v[:, :, :s, :])
                self._append_vis(layer_idx, k_post[:, :, s:e, :], v[:, :, s:e, :])
                if e < k_post.shape[2]:
                    self._append_text(layer_idx, k_post[:, :, e:, :], v[:, :, e:, :])
            else:
                self._append_text(layer_idx, k_post, v)
            return out

        if phase == "query_prefill" and self.current_turn_idx == 0:
            for ev_idx, ev_layer in enumerate(self._event_layers):
                if (
                    layer_idx == ev_layer - 1
                    and ev_idx not in self._done_events
                    and self.vis_k[layer_idx] is not None
                ):
                    n_cur = int(self.vis_k[layer_idx].shape[2])
                    if self._active_orig_indices is None:
                        self._active_orig_indices = torch.arange(n_cur, dtype=torch.long)

                    past_k, _ = self._get_past(layer_idx)
                    assert past_k is not None
                    past_len_eval = int(past_k.shape[2])
                    k_eval = torch.cat([past_k, k_post], dim=2)
                    if query_mask is not None and query_mask.dtype == torch.long:
                        q_idx = query_mask.to(q_post.device) if query_mask.device != q_post.device else query_mask
                        q_sel = torch.index_select(q_post, dim=2, index=q_idx)
                    elif query_mask is not None and bool(query_mask.any().item()):
                        q_idx = torch.nonzero(query_mask, as_tuple=False).squeeze(-1).to(q_post.device)
                        q_sel = torch.index_select(q_post, dim=2, index=q_idx)
                    else:
                        q_idx = torch.arange(q_post.shape[2], device=q_post.device)
                        q_sel = q_post
                    # ET-Prune Eq. 2-3: partial QK question-to-visual affinity (strictly causal)
                    attn_vis = compute_partial_qk_attention(
                        q_sub=q_sel,
                        k_all=k_eval,
                        vis_slice=slice(0, n_cur),
                        scaling=scaling,
                        causal_query_offsets=past_len_eval + q_idx,
                    )
                    a_i = attn_vis.mean(dim=(0, 1, 2))  # (n_cur,)
                    pi_i = a_i / a_i.sum().clamp(min=1e-12)

                    if self._k_star is None:
                        # ET-Prune Eq. 6-8: Risk-calibrated dynamic budget around matched target_eta_gpu
                        ent = float(-(pi_i * torch.log(pi_i.clamp(min=1e-12))).sum().item())
                        h_norm = ent / max(math.log(max(2, n_cur)), 1e-6)
                        d_p = float(self._p_text.mean().item()) if self._p_text is not None else 0.0
                        r_p = float(self._m_text.float().mean().item()) if self._m_text is not None else 0.0
                        # Solve exact deep target r so average visual KV across all 4 segments == target_eta_gpu:
                        # (1/L) * [l1*1 + sum_j len_j*(1 - alpha_j*(1 - r))] == target_eta_gpu
                        L_tot = float(self.adapter.meta.num_layers)
                        bounds = [0] + list(self._event_layers) + [self.adapter.meta.num_layers]
                        alphas_full = [0.0] + list(self._event_alphas)
                        weighted_alpha = sum(
                            (bounds[i + 1] - bounds[i]) * alphas_full[i] for i in range(len(alphas_full))
                        ) / L_tot
                        base_deep = 1.0 - (1.0 - self.target_eta_gpu) / max(weighted_alpha, 1e-6)
                        base_deep = min(1.0, max(0.03, base_deep))
                        r0 = max(0.03, base_deep * 0.85)
                        r_max = min(1.0, base_deep * 1.15)
                        delta = min(r_max - r0, 0.15 * h_norm + 0.10 * d_p + 0.10 * r_p)
                        r_eff = min(r_max, max(r0, r0 + delta))
                        self._k_star = max(1, min(self.total_visual_tokens, int(round(r_eff * self.total_visual_tokens))))

                    # ET-Prune Eq. 9: progressive interpolation from N to K*
                    alpha_j = self._event_alphas[ev_idx]
                    k_j = max(1, min(n_cur, int(round(self.total_visual_tokens - alpha_j * (self.total_visual_tokens - self._k_star)))))

                    # ET-Prune Eq. 5: protected-first selection using text-evidence safeguard
                    if k_j < n_cur:
                        a_cpu = a_i.detach().cpu()
                        if self._m_text is not None:
                            cur_m = self._m_text[self._active_orig_indices]
                        else:
                            cur_m = torch.zeros((n_cur,), dtype=torch.bool)
                        prot_pos = torch.nonzero(cur_m, as_tuple=False).squeeze(-1)
                        unprot_pos = torch.nonzero(~cur_m, as_tuple=False).squeeze(-1)
                        if prot_pos.numel() <= k_j:
                            rem = k_j - int(prot_pos.numel())
                            if rem > 0 and unprot_pos.numel() > 0:
                                top_u = torch.topk(
                                    a_cpu[unprot_pos], k=min(rem, int(unprot_pos.numel())), largest=True
                                ).indices
                                keep_local = torch.cat([prot_pos, unprot_pos[top_u]], dim=0)
                            else:
                                keep_local = prot_pos
                        else:
                            top_p = torch.topk(a_cpu[prot_pos], k=k_j, largest=True).indices
                            keep_local = prot_pos[top_p]
                        keep_local, _ = torch.sort(keep_local)
                        self._active_orig_indices = self._active_orig_indices[keep_local]
                        keep_dev = keep_local.to(device=k_post.device)
                        for l in range(ev_layer, self.adapter.meta.num_layers):
                            if self.vis_k[l] is not None and self.vis_v[l] is not None:
                                self.vis_k[l] = torch.index_select(self.vis_k[l], dim=2, index=keep_dev)
                                self.vis_v[l] = torch.index_select(self.vis_v[l], dim=2, index=keep_dev)
                    self._done_events.add(ev_idx)

        past_k, past_v = self._get_past(layer_idx)
        past_len = 0 if past_k is None else int(past_k.shape[2])
        k_all = k_post if past_k is None else torch.cat([past_k, k_post], dim=2)
        v_all = v if past_v is None else torch.cat([past_v, v], dim=2)
        out = sdpa_or_flash_attention(q_post, k_all, v_all, scaling=scaling, past_len=past_len)
        self._append_text(layer_idx, k_post, v)
        return out

    def get_memory_stats(self) -> dict[str, float]:
        return self._default_memory_stats(
            self.adapter, self.total_visual_tokens, self.batch_size, self.target_eta_gpu
        )

    def get_retained_visual_mask(self) -> torch.Tensor:
        if self._active_orig_indices is None or self.total_visual_tokens == 0:
            return super().get_retained_visual_mask()
        mask = torch.zeros((self.total_visual_tokens,), dtype=torch.float32)
        valid = self._active_orig_indices[self._active_orig_indices < self.total_visual_tokens]
        mask[valid] = 1.0
        return mask


class LOOKMPolicy(VisualMemoryPolicy, _SegmentedKVCacheMixin):
    """LOOK-M (EMNLP 2024): Text-Prior KV eviction + Post-RoPE Pivotal Merging (Eqs. 4-11)."""

    def __init__(
        self,
        target_eta_gpu: float = 0.2546,
        name: str = "LOOK-M (TP + P-Merge)",
    ) -> None:
        super().__init__()
        self.target_eta_gpu = target_eta_gpu
        self.name = name
        self.batch_size = 1
        self._compressed_layers: set[int] = set()
        self._retained_mask_layer0: Optional[torch.Tensor] = None

    def reset(self, adapter: BackboneAdapter, batch_size: int = 1) -> None:
        self.adapter = adapter
        self.batch_size = batch_size
        self.total_visual_tokens = 0
        self.image_grids = []
        self._init_kv_storage(adapter.meta.num_layers)
        self._compressed_layers = set()
        self._retained_mask_layer0 = None

    @staticmethod
    def _pivotal_merge(
        k_vis: torch.Tensor,
        v_vis: torch.Tensor,
        keep_idx: torch.Tensor,
        evict_idx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """LOOK-M Eq. (9) & (11) Pivotal Merging on Post-RoPE KV pairs per KV head."""
        if evict_idx.numel() == 0:
            return torch.index_select(k_vis, 2, keep_idx), torch.index_select(v_vis, 2, keep_idx)

        kc = torch.index_select(k_vis, 2, keep_idx).float()  # (B, H_kv, L_c, D)
        vc = torch.index_select(v_vis, 2, keep_idx).float()
        ke = torch.index_select(k_vis, 2, evict_idx).float()  # (B, H_kv, L_e, D)
        ve = torch.index_select(v_vis, 2, evict_idx).float()

        kc_norm = torch.nn.functional.normalize(kc, dim=-1)
        ke_norm = torch.nn.functional.normalize(ke, dim=-1)
        # Cosine similarity (B, H_kv, L_e, L_c)
        sim = torch.einsum("bhed,bhcd->bhec", ke_norm, kc_norm)
        nearest = sim.argmax(dim=-1)  # (B, H_kv, L_e) in [0, L_c)

        bsz, h_kv, l_c, dim = kc.shape
        counts = torch.zeros((bsz, h_kv, l_c, 1), dtype=torch.float32, device=kc.device)
        sum_ke = torch.zeros_like(kc)
        sum_ve = torch.zeros_like(vc)

        idx_exp = nearest.unsqueeze(-1).expand(-1, -1, -1, dim)
        sum_ke.scatter_add_(2, idx_exp, ke)
        sum_ve.scatter_add_(2, idx_exp, ve)
        counts.scatter_add_(2, nearest.unsqueeze(-1), torch.ones_like(nearest.unsqueeze(-1), dtype=torch.float32))

        # Eq. (11): kc_new = (kc + 0.5 * sum(k_sim + kc)) / (L_sim + 1)
        #                  = ((1 + 0.5 * L_sim) * kc + 0.5 * sum(k_sim)) / (L_sim + 1)
        kc_merged = ((1.0 + 0.5 * counts) * kc + 0.5 * sum_ke) / (counts + 1.0)
        vc_merged = ((1.0 + 0.5 * counts) * vc + 0.5 * sum_ve) / (counts + 1.0)
        return kc_merged.to(k_vis.dtype), vc_merged.to(v_vis.dtype)

    def on_turn_start(self, turn_idx: int, image_pils: Optional[list[Any]] = None) -> None:
        super().on_turn_start(turn_idx, image_pils=image_pils)
        self._commit_decode_ws(self.batch_size)

    def on_turn_end(self) -> None:
        self._commit_decode_ws(self.batch_size)

    def forward_layer(
        self,
        layer_idx: int,
        phase: str,
        q_pre: torch.Tensor,
        q_post: torch.Tensor,
        k_pre: torch.Tensor,
        k_post: torch.Tensor,
        v: torch.Tensor,
        scaling: float,
        vis_span: Optional[tuple[int, int]] = None,
        query_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if phase == "decode":
            return self._step_decode_ws(layer_idx, q_post, k_post, v, scaling)
        if phase == "image_prefix":
            past_k, past_v = self._get_past(layer_idx)
            past_len = 0 if past_k is None else int(past_k.shape[2])
            k_all = k_post if past_k is None else torch.cat([past_k, k_post], dim=2)
            v_all = v if past_v is None else torch.cat([past_v, v], dim=2)
            out = sdpa_or_flash_attention(q_post, k_all, v_all, scaling=scaling, past_len=past_len)
            if vis_span is not None:
                s, e = vis_span
                if s > 0:
                    self._append_text(layer_idx, k_post[:, :, :s, :], v[:, :, :s, :])
                self._append_vis(layer_idx, k_post[:, :, s:e, :], v[:, :, s:e, :])
                if e < k_post.shape[2]:
                    self._append_text(layer_idx, k_post[:, :, e:, :], v[:, :, e:, :])
            else:
                self._append_text(layer_idx, k_post, v)
            return out

        past_k, past_v = self._get_past(layer_idx)
        past_len = 0 if past_k is None else int(past_k.shape[2])
        k_all = k_post if past_k is None else torch.cat([past_k, k_post], dim=2)
        v_all = v if past_v is None else torch.cat([past_v, v], dim=2)
        out = sdpa_or_flash_attention(q_post, k_all, v_all, scaling=scaling, past_len=past_len)

        # Look-Once compression at the end of Turn 1 prefill (Text-Prior keeps all text KV!)
        if (
            phase == "query_prefill"
            and self.current_turn_idx == 0
            and layer_idx not in self._compressed_layers
            and self.vis_k[layer_idx] is not None
            and self.vis_v[layer_idx] is not None
        ):
            n_vis = int(self.vis_k[layer_idx].shape[2])
            k_keep = max(1, min(n_vis, int(round(n_vis * self.target_eta_gpu))))
            if k_keep < n_vis:
                q_offsets = past_len + torch.arange(q_post.shape[2], device=q_post.device)
                attn_vis = compute_partial_qk_attention(
                    q_sub=q_post,
                    k_all=k_all,
                    vis_slice=slice(0, n_vis),
                    scaling=scaling,
                    causal_query_offsets=q_offsets,
                )
                scores = attn_vis.sum(dim=2).mean(dim=(0, 1))  # Cumulative attention over prompt
                keep_idx = torch.topk(scores, k=k_keep, largest=True, sorted=False).indices
                keep_idx, _ = torch.sort(keep_idx)
                keep_mask = torch.zeros((n_vis,), dtype=torch.bool, device=k_post.device)
                keep_mask[keep_idx] = True
                evict_idx = torch.nonzero(~keep_mask, as_tuple=False).squeeze(-1)
                self.vis_k[layer_idx], self.vis_v[layer_idx] = self._pivotal_merge(
                    self.vis_k[layer_idx], self.vis_v[layer_idx], keep_idx, evict_idx
                )
                if self._retained_mask_layer0 is None:
                    self._retained_mask_layer0 = keep_mask.detach().cpu().float()
            self._compressed_layers.add(layer_idx)

        self._append_text(layer_idx, k_post, v)
        return out

    def get_memory_stats(self) -> dict[str, float]:
        return self._default_memory_stats(
            self.adapter, self.total_visual_tokens, self.batch_size, self.target_eta_gpu
        )

    def get_retained_visual_mask(self) -> torch.Tensor:
        if self._retained_mask_layer0 is None:
            return super().get_retained_visual_mask()
        return self._retained_mask_layer0.clone()


class MRoPEDriftControlPolicy(VisualMemoryPolicy, _SegmentedKVCacheMixin):
    """Motivation Experiment 1 (Fig P1 Part B): Strict Iso-Budget M-RoPE 2D Grounding Control.

    Implements Experiment Manual Section 零.4 & 一 (图 P1(b)) & 四.3.4:
    Locks the EXACT SAME total visual token budget `K_total = round(N_v * total_keep_ratio)`
    (default 16% deep retention at `prune_layer=2`) while comparing strictly anchor distribution:
    - `anchor_mode="none"`       : Pure Foreground (16% top foreground salience, 0% anchors)
    - `anchor_mode="random"`     : FG (8%) + Random Background Anchors (8%), strictly |keep| == K_total
    - `anchor_mode="uniform_2d"` : FG (8%) + 2D Uniform Spatial Anchors (8%, Ours), strictly |keep| == K_total
    """

    def __init__(
        self,
        keep_background_anchors: bool = False,
        anchor_ratio: float = 0.08,
        foreground_ratio: float = 0.08,
        total_keep_ratio: Optional[float] = 0.16,
        anchor_mode: Optional[AnchorMode] = None,
        prune_layer: int = 2,
        seed: int = 42,
        name: Optional[str] = None,
    ) -> None:
        super().__init__()
        if anchor_mode is not None:
            self.anchor_mode: AnchorMode = anchor_mode
        else:
            self.anchor_mode = "uniform_2d" if keep_background_anchors else "none"
        self.keep_background_anchors = self.anchor_mode != "none"
        self.anchor_ratio = float(anchor_ratio)
        self.foreground_ratio = float(foreground_ratio)
        self.total_keep_ratio = (
            float(total_keep_ratio)
            if total_keep_ratio is not None
            else float(foreground_ratio + anchor_ratio)
        )
        self.prune_layer = prune_layer
        self.seed = seed
        if name is not None:
            self.name = name
        else:
            pct = int(round(self.total_keep_ratio * 100))
            anc_pct = int(round(self.anchor_ratio * 100))
            fg_pct = max(0, pct - anc_pct)
            if self.anchor_mode == "none":
                self.name = f"Pure FG ({pct}%, No Anchors)"
            elif self.anchor_mode == "random":
                self.name = f"FG ({fg_pct}%) + {anc_pct}% Random Anchors"
            else:
                self.name = f"FG ({fg_pct}%) + {anc_pct}% 2D Uniform Anchors (Ours)"
        self.batch_size = 1
        self._keep_indices: Optional[torch.Tensor] = None
        self._pruned = False

    def reset(self, adapter: BackboneAdapter, batch_size: int = 1) -> None:
        self.adapter = adapter
        self.batch_size = batch_size
        self.total_visual_tokens = 0
        self.image_grids = []
        self._init_kv_storage(adapter.meta.num_layers)
        self._keep_indices = None
        self._pruned = False

    def on_turn_start(self, turn_idx: int, image_pils: Optional[list[Any]] = None) -> None:
        super().on_turn_start(turn_idx, image_pils=image_pils)
        self._commit_decode_ws(self.batch_size)

    def on_turn_end(self) -> None:
        self._commit_decode_ws(self.batch_size)

    def prepare_image_metadata(
        self,
        grid_h: int,
        grid_w: int,
        vis_pos_ids_3d: torch.Tensor,
        vis_embeds: Optional[torch.Tensor] = None,
        image_pil: Optional[Any] = None,
    ) -> None:
        super().prepare_image_metadata(grid_h, grid_w, vis_pos_ids_3d, vis_embeds, image_pil)
        p_edge, _ = compute_etprune_text_safeguard(image_pil, grid_h, grid_w)
        n_v = grid_h * grid_w
        k_total = max(1, min(n_v, int(round(n_v * self.total_keep_ratio))))

        # Rank foreground patches by edge salience + center-surround color contrast (breaks zero ties cleanly!)
        salience = p_edge.float().clone()
        if image_pil is not None:
            rgb = np.array(image_pil.convert("RGB"), dtype=np.float32)
            bg_med = np.median(rgb.reshape(-1, 3), axis=0, keepdims=True)
            diff_map = np.linalg.norm(rgb.reshape(-1, 3) - bg_med, axis=-1).reshape(rgb.shape[0], rgb.shape[1])
            diff_max = float(diff_map.max())
            if diff_max > 1e-5:
                diff_map = diff_map / diff_max
            h_img, w_img = diff_map.shape
            contrast = np.zeros((grid_h, grid_w), dtype=np.float32)
            for r in range(grid_h):
                y0 = int(round(r * h_img / grid_h))
                y1 = max(y0 + 1, int(round((r + 1) * h_img / grid_h)))
                for c in range(grid_w):
                    x0 = int(round(c * w_img / grid_w))
                    x1 = max(x0 + 1, int(round((c + 1) * w_img / grid_w)))
                    contrast[r, c] = float(diff_map[y0:y1, x0:x1].mean())
            salience = salience + 2.0 * torch.from_numpy(contrast.reshape(-1))

        # Slight deterministic spatial clustering tie-breaker around foreground centroid (never index-0 top-row bias!)
        if float(salience.max().item()) > 1e-6:
            rows = (torch.arange(n_v, dtype=torch.float32) // grid_w)
            cols = (torch.arange(n_v, dtype=torch.float32) % grid_w)
            w_sal = salience / salience.sum().clamp(min=1e-6)
            rc = (w_sal * rows).sum()
            cc = (w_sal * cols).sum()
            dist = ((rows - rc).pow(2) + (cols - cc).pow(2)).sqrt()
            salience = salience - 1e-4 * dist

        if self.anchor_mode == "none" or self.anchor_ratio <= 0.0:
            chosen = torch.topk(salience, k=k_total, largest=True, sorted=False).indices
            self._keep_indices = torch.sort(chosen).values
        else:
            # Strict iso-budget: select exact K_anc anchors + (K_total - K_anc) non-anchor top foreground tokens!
            k_anc = max(1, min(k_total, int(round(n_v * self.anchor_ratio))))
            anc_idx, _ = select_spatial_anchors(
                grid_h=grid_h,
                grid_w=grid_w,
                rho_a=float(k_anc) / float(max(1, n_v)),
                mode=self.anchor_mode,
                align_remainder=False,
                seed=self.seed + len(self.image_grids),
            )
            anc_idx = anc_idx[:k_anc]
            k_fg_need = max(0, k_total - int(anc_idx.numel()))
            if k_fg_need > 0:
                sal_masked = salience.clone()
                sal_masked[anc_idx] = -1e9
                fg_idx = torch.topk(sal_masked, k=k_fg_need, largest=True, sorted=False).indices
                combined = torch.sort(torch.cat([anc_idx, fg_idx], dim=0)).values
            else:
                combined = torch.sort(anc_idx).values
            self._keep_indices = combined

    def get_input_visual_keep_indices(self) -> Optional[torch.Tensor]:
        """Return surviving local visual indices for authentic input-level token pruning (HistPrune-GUI / FocusUI)."""
        if self.prune_layer == 0 and self._keep_indices is not None:
            return self._keep_indices
        return None

    def forward_layer(
        self,
        layer_idx: int,
        phase: str,
        q_pre: torch.Tensor,
        q_post: torch.Tensor,
        k_pre: torch.Tensor,
        k_post: torch.Tensor,
        v: torch.Tensor,
        scaling: float,
        vis_span: Optional[tuple[int, int]] = None,
        query_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        assert self.adapter is not None
        if phase == "decode":
            return self._step_decode_ws(layer_idx, q_post, k_post, v, scaling)
        if phase == "image_prefix":
            past_k, past_v = self._get_past(layer_idx)
            past_len = 0 if past_k is None else int(past_k.shape[2])
            k_all = k_post if past_k is None else torch.cat([past_k, k_post], dim=2)
            v_all = v if past_v is None else torch.cat([past_v, v], dim=2)
            out = sdpa_or_flash_attention(q_post, k_all, v_all, scaling=scaling, past_len=past_len)
            if vis_span is not None:
                s, e = vis_span
                if s > 0:
                    self._append_text(layer_idx, k_post[:, :, :s, :], v[:, :, :s, :])
                vk = k_post[:, :, s:e, :]
                vv = v[:, :, s:e, :]
                if (
                    layer_idx >= self.prune_layer
                    and self._keep_indices is not None
                    and int(vk.shape[2]) > int(self._keep_indices.numel())
                ):
                    idx_dev = self._keep_indices.to(device=vk.device)
                    vk = torch.index_select(vk, dim=2, index=idx_dev)
                    vv = torch.index_select(vv, dim=2, index=idx_dev)
                self._append_vis(layer_idx, vk, vv)
                if e < k_post.shape[2]:
                    self._append_text(layer_idx, k_post[:, :, e:, :], v[:, :, e:, :])
            else:
                self._append_text(layer_idx, k_post, v)
            return out

        past_k, past_v = self._get_past(layer_idx)
        past_len = 0 if past_k is None else int(past_k.shape[2])
        k_all = k_post if past_k is None else torch.cat([past_k, k_post], dim=2)
        v_all = v if past_v is None else torch.cat([past_v, v], dim=2)
        out = sdpa_or_flash_attention(q_post, k_all, v_all, scaling=scaling, past_len=past_len)
        self._append_text(layer_idx, k_post, v)
        return out

    def get_memory_stats(self) -> dict[str, float]:
        return self._default_memory_stats(self.adapter, self.total_visual_tokens, self.batch_size)

    def get_retained_visual_mask(self) -> torch.Tensor:
        if self._keep_indices is None or self.total_visual_tokens == 0:
            return super().get_retained_visual_mask()
        mask = torch.zeros((self.total_visual_tokens,), dtype=torch.float32)
        valid = self._keep_indices[self._keep_indices < self.total_visual_tokens]
        mask[valid] = 1.0
        return mask
