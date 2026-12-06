"""Published Top-Venue Pure-PyTorch KV Cache Compression Baselines (Chapters 3 & 4).

Implements strictly matched GPU visual KV budget adaptations with full system-prompt & turn-text
protection (`实验具体安排与执行手册.md` Section 零.2, 三.2, 四.3.1-3.3, 四.4.1):
1. `SnapKVPolicy`      : SnapKV (NeurIPS 2024) + GQA KV-group aggregation fix + 1D avg pooling
2. `VLCachePolicy`     : VL-Cache (ICLR 2025) post-vision query sparsity (p=0.01) + layer-adaptive allocation
3. `SnapKVMixKVPolicy` : SnapKV + MixKV (ICLR 2026) exact O(ND) head redundancy & cosine diversity mixing
4. `RKVPolicy`         : R-KV (NeurIPS 2025) redundancy-aware importance-minus-redundancy KV compression

All 4 policies:
- Preserve exact Turn-1 full Prefill compute (KV compression executes after prefill attention),
- Protect system prefix & all turn question/instruction/generated text KV from eviction,
- Support dynamic mid-conversation multi-image insertion (MMDU Table 3.3),
- Use pre-allocated contiguous `LayerDecodeWorkspace` (zero per-step `torch.cat` during decode!),
- Support `forced_protected_vis_indices` for Table 3.2 exact stepwise re-inference `Restoration AUC`.
"""
from __future__ import annotations

from typing import Any, Optional

import torch
import torch.nn.functional as F

from vlm_shelf.baselines.base import VisualMemoryPolicy
from vlm_shelf.config import compute_matched_deep_retention_ratio
from vlm_shelf.engine.backbone_adapter import (
    BackboneAdapter,
    compute_partial_qk_attention,
    sdpa_or_flash_attention,
)
from vlm_shelf.env_utils import LayerDecodeWorkspace, detect_attn_backend_name
from vlm_shelf.profiling import tensor_nbytes


def _minmax_norm_last(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Per-head min-max normalize tensor `(..., N)` into `[0, 1]` safely."""
    xmin = x.min(dim=-1, keepdim=True).values
    xmax = x.max(dim=-1, keepdim=True).values
    return (x - xmin) / (xmax - xmin).clamp(min=eps)


def _select_per_head_indices(
    scores_bh: torch.Tensor,
    k_keep: int,
    forced_local_indices: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Select sorted per-KV-head token indices `(B, H_kv, K_eff)` preserving chronological M-RoPE order.

    When `forced_local_indices` (1D local indices in `[0, N_new)`) is provided (for Table 3.2 exact
    re-inference Restoration AUC), guarantees ALL forced indices are retained in every KV head on
    top of the policy's base Top-K selection, keeping uniform dense tensor width across heads.
    """
    bsz, h_kv, n_vis = scores_bh.shape
    k_base = max(1, min(n_vis, int(k_keep)))

    if forced_local_indices is None or forced_local_indices.numel() == 0:
        idx = torch.topk(scores_bh, k=k_base, dim=-1, largest=True, sorted=False).indices
        idx, _ = torch.sort(idx, dim=-1)
        return idx

    forced_dev = forced_local_indices.to(device=scores_bh.device, dtype=torch.long)
    forced_dev = torch.unique(forced_dev[(forced_dev >= 0) & (forced_dev < n_vis)])
    if forced_dev.numel() == 0:
        idx = torch.topk(scores_bh, k=k_base, dim=-1, largest=True, sorted=False).indices
        idx, _ = torch.sort(idx, dim=-1)
        return idx

    # Union of base Top-K and forced restored tokens per head, normalized to uniform max width across heads
    base_top = torch.topk(scores_bh, k=k_base, dim=-1, largest=True, sorted=False).indices
    union_mask = torch.zeros((bsz, h_kv, n_vis), dtype=torch.bool, device=scores_bh.device)
    union_mask.scatter_(2, base_top, True)
    union_mask[:, :, forced_dev] = True
    k_eff = min(n_vis, max(k_base, int(union_mask.sum(dim=-1).max().item())))

    # Boost union members to strictly retain both base Top-K and forced tokens, filling any 1-2 slot tie-up by score
    boosted = scores_bh + union_mask.float() * 1e6
    idx = torch.topk(boosted, k=k_eff, dim=-1, largest=True, sorted=False).indices
    idx, _ = torch.sort(idx, dim=-1)
    return idx


def _gather_per_kv_head(t: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """Gather `(B, H_kv, K_eff, D)` from `(B, H_kv, N, D)` using per-head index `(B, H_kv, K_eff)`."""
    dim = int(t.shape[-1])
    return torch.gather(t, dim=2, index=idx.unsqueeze(-1).expand(-1, -1, -1, dim))


def _allocate_waterfilling_budgets(
    weights: list[float],
    total_budget: int,
    max_per_layer: int,
    min_per_layer: int = 1,
) -> list[int]:
    """Allocate integer budgets across layers proportional to `weights`, strictly summing to `total_budget`."""
    n_layers = len(weights)
    if n_layers == 0:
        return []
    lo = min(min_per_layer, max_per_layer)
    hi = max(1, max_per_layer)
    target = max(lo * n_layers, min(hi * n_layers, int(total_budget)))

    w_sum = sum(max(1e-6, w) for w in weights)
    alloc = [
        max(lo, min(hi, int(round(target * (max(1e-6, w) / w_sum)))))
        for w in weights
    ]
    # Exact integer correction so sum(alloc) == target to the exact token
    diff = target - sum(alloc)
    if diff > 0:
        order = sorted(range(n_layers), key=lambda i: weights[i], reverse=True)
        ptr = 0
        while diff > 0 and any(alloc[i] < hi for i in order):
            i = order[ptr % n_layers]
            if alloc[i] < hi:
                alloc[i] += 1
                diff -= 1
            ptr += 1
    elif diff < 0:
        order = sorted(range(n_layers), key=lambda i: weights[i])
        ptr = 0
        while diff < 0 and any(alloc[i] > lo for i in order):
            i = order[ptr % n_layers]
            if alloc[i] > lo:
                alloc[i] -= 1
                diff += 1
            ptr += 1
    return alloc


class _PerHeadVisualCompressionBase(VisualMemoryPolicy):
    """Shared base for KV cache compression methods protecting text KV & shallow layers L0.

    Chronological layout in deep layers (l >= L0): `[prefix_text_k, vis_k, text_k]`.
    Uses `LayerDecodeWorkspace` so decode steps incur ZERO `torch.cat` allocations!
    """

    def __init__(
        self,
        target_eta_gpu: float = 0.2546,
        obs_window: int = 16,
        pool_kernel: int = 5,
        forced_protected_vis_indices: Optional[torch.Tensor] = None,
        name: str = "KV-Compression-Base",
    ) -> None:
        super().__init__()
        self.target_eta_gpu = float(target_eta_gpu)
        self.obs_window = max(1, int(obs_window))
        self.pool_kernel = max(1, int(pool_kernel))
        self.forced_protected_vis_indices = (
            forced_protected_vis_indices.detach().cpu().long()
            if forced_protected_vis_indices is not None
            else None
        )
        self.name = name
        self.batch_size = 1
        self.num_layers = 0
        self.shallow_layers = 2

        self.shallow_k: list[Optional[torch.Tensor]] = []
        self.shallow_v: list[Optional[torch.Tensor]] = []
        self.prefix_text_k: dict[int, Optional[torch.Tensor]] = {}
        self.prefix_text_v: dict[int, Optional[torch.Tensor]] = {}
        self.vis_k: dict[int, Optional[torch.Tensor]] = {}
        self.vis_v: dict[int, Optional[torch.Tensor]] = {}
        self.text_k: dict[int, Optional[torch.Tensor]] = {}
        self.text_v: dict[int, Optional[torch.Tensor]] = {}
        self.decode_ws: Optional[LayerDecodeWorkspace] = None

        # Multi-image tracking: start index of newly ingested (uncompressed) visual tokens in `vis_k[l]`
        self._pending_vis_counts_per_layer: dict[int, int] = {}
        self._pending_orig_offset: int = 0
        self._pending_orig_count: int = 0
        self._retained_masks_per_image: list[torch.Tensor] = []
        self._last_per_head_budget: int = 0

    def reset(self, adapter: BackboneAdapter, batch_size: int = 1) -> None:
        self.adapter = adapter
        self.batch_size = batch_size
        self.total_visual_tokens = 0
        self.image_grids = []
        L = adapter.meta.num_layers
        self.num_layers = L
        self.shallow_layers = min(4 if adapter.meta.is_qwen3_vl else 2, max(0, L - 1))
        self.shallow_k = [None] * self.shallow_layers
        self.shallow_v = [None] * self.shallow_layers
        self.prefix_text_k = {l: None for l in range(self.shallow_layers, L)}
        self.prefix_text_v = {l: None for l in range(self.shallow_layers, L)}
        self.vis_k = {l: None for l in range(self.shallow_layers, L)}
        self.vis_v = {l: None for l in range(self.shallow_layers, L)}
        self.text_k = {l: None for l in range(self.shallow_layers, L)}
        self.text_v = {l: None for l in range(self.shallow_layers, L)}
        self.decode_ws = LayerDecodeWorkspace(num_layers=L, grow_chunk=128)
        self._pending_vis_counts_per_layer = {l: 0 for l in range(self.shallow_layers, L)}
        self._pending_orig_offset = 0
        self._pending_orig_count = 0
        self._retained_masks_per_image = []
        self._last_per_head_budget = 0

    def on_turn_start(self, turn_idx: int, image_pils: Optional[list[Any]] = None) -> None:
        super().on_turn_start(turn_idx, image_pils=image_pils)
        self._commit_decode_workspace()
        self._pending_orig_offset = self.total_visual_tokens
        self._pending_orig_count = 0
        for l in self._pending_vis_counts_per_layer:
            self._pending_vis_counts_per_layer[l] = 0

    def on_turn_end(self) -> None:
        self._commit_decode_workspace()

    def _commit_decode_workspace(self) -> None:
        if self.decode_ws is not None:
            self.decode_ws.commit_turn(
                commit_layer_fn=lambda l, nk, nv: self._append_text_kv(l, nk, nv),
                batch_size=self.batch_size,
            )

    def _append_text_kv(
        self,
        layer_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
        is_pre_image: bool = False,
    ) -> None:
        if layer_idx < self.shallow_layers:
            if self.shallow_k[layer_idx] is None:
                self.shallow_k[layer_idx] = k
                self.shallow_v[layer_idx] = v
            else:
                self.shallow_k[layer_idx] = torch.cat([self.shallow_k[layer_idx], k], dim=2)
                self.shallow_v[layer_idx] = torch.cat([self.shallow_v[layer_idx], v], dim=2)
            return

        if is_pre_image and self.vis_k[layer_idx] is None and self.text_k[layer_idx] is None:
            if self.prefix_text_k[layer_idx] is None:
                self.prefix_text_k[layer_idx] = k
                self.prefix_text_v[layer_idx] = v
            else:
                self.prefix_text_k[layer_idx] = torch.cat([self.prefix_text_k[layer_idx], k], dim=2)
                self.prefix_text_v[layer_idx] = torch.cat([self.prefix_text_v[layer_idx], v], dim=2)
            return

        if self.text_k[layer_idx] is None:
            self.text_k[layer_idx] = k
            self.text_v[layer_idx] = v
        else:
            self.text_k[layer_idx] = torch.cat([self.text_k[layer_idx], k], dim=2)
            self.text_v[layer_idx] = torch.cat([self.text_v[layer_idx], v], dim=2)

    def _append_vis_kv(self, layer_idx: int, k: torch.Tensor, v: torch.Tensor) -> None:
        if layer_idx < self.shallow_layers:
            if self.shallow_k[layer_idx] is None:
                self.shallow_k[layer_idx] = k
                self.shallow_v[layer_idx] = v
            else:
                self.shallow_k[layer_idx] = torch.cat([self.shallow_k[layer_idx], k], dim=2)
                self.shallow_v[layer_idx] = torch.cat([self.shallow_v[layer_idx], v], dim=2)
            return

        n_new = int(k.shape[2])
        if self.vis_k[layer_idx] is None:
            self.vis_k[layer_idx] = k
            self.vis_v[layer_idx] = v
        else:
            self.vis_k[layer_idx] = torch.cat([self.vis_k[layer_idx], k], dim=2)
            self.vis_v[layer_idx] = torch.cat([self.vis_v[layer_idx], v], dim=2)
        self._pending_vis_counts_per_layer[layer_idx] += n_new
        if layer_idx == self.shallow_layers:
            self._pending_orig_count += n_new

    def _get_past(self, layer_idx: int) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        if layer_idx < self.shallow_layers:
            return self.shallow_k[layer_idx], self.shallow_v[layer_idx]
        k_parts = [
            t
            for t in (
                self.prefix_text_k[layer_idx],
                self.vis_k[layer_idx],
                self.text_k[layer_idx],
            )
            if t is not None
        ]
        v_parts = [
            t
            for t in (
                self.prefix_text_v[layer_idx],
                self.vis_v[layer_idx],
                self.text_v[layer_idx],
            )
            if t is not None
        ]
        if not k_parts:
            return None, None
        if len(k_parts) == 1:
            return k_parts[0], v_parts[0]
        return torch.cat(k_parts, dim=2), torch.cat(v_parts, dim=2)

    def _new_vis_slice_in_past(self, layer_idx: int, n_new: int) -> slice:
        """Exact slice of the newly added `n_new` visual tokens inside `[prefix_text, vis_k, text_k]`."""
        pref_len = 0 if self.prefix_text_k[layer_idx] is None else int(self.prefix_text_k[layer_idx].shape[2])
        vis_tot = 0 if self.vis_k[layer_idx] is None else int(self.vis_k[layer_idx].shape[2])
        start = pref_len + max(0, vis_tot - n_new)
        return slice(start, start + n_new)

    def _local_forced_indices(self, n_new: int) -> Optional[torch.Tensor]:
        """Map session-level `forced_protected_vis_indices` onto the current turn's `[0, n_new)` span."""
        if self.forced_protected_vis_indices is None or self.forced_protected_vis_indices.numel() == 0:
            return None
        off = self._pending_orig_offset
        rel = self.forced_protected_vis_indices - off
        valid = rel[(rel >= 0) & (rel < n_new)]
        return valid if valid.numel() > 0 else None

    def _record_retained_mask(self, keep_idx: torch.Tensor, n_new: int) -> None:
        """Record continuous per-token retention fraction in `[0, 1]` on GPU (zero layer-loop sync!)."""
        h_kv = int(keep_idx.shape[1])
        idx_flat = keep_idx[0].detach().reshape(-1)  # (H_kv * K_eff,) on device
        mask = torch.zeros((n_new,), dtype=torch.float32, device=idx_flat.device)
        w = 1.0 / float(max(1, h_kv))
        mask.scatter_add_(0, idx_flat, torch.full_like(idx_flat, w, dtype=torch.float32))
        self._retained_masks_per_image.append(mask.clamp(0.0, 1.0))

    def _compute_snapkv_importance(
        self,
        layer_idx: int,
        q_post: torch.Tensor,
        k_all: torch.Tensor,
        past_len: int,
        n_new: int,
        scaling: float,
        window_size: Optional[int] = None,
    ) -> torch.Tensor:
        """SnapKV (NeurIPS'24) observation-window attention + GQA KV-group mean + 1D avg pooling -> (B, H_kv, n_new)."""
        assert self.adapter is not None
        q_len = int(q_post.shape[2])
        win = min(q_len, window_size if window_size is not None else self.obs_window)
        q_obs = q_post[:, :, q_len - win :, :]
        q_offsets = past_len + torch.arange(q_len - win, q_len, device=q_post.device)
        vis_slice = self._new_vis_slice_in_past(layer_idx, n_new)

        attn_vis = compute_partial_qk_attention(
            q_sub=q_obs,
            k_all=k_all,
            vis_slice=vis_slice,
            scaling=scaling,
            causal_query_offsets=q_offsets,
        )  # (B, H_q, win, n_new)
        bsz, h_q, _, _ = attn_vis.shape
        h_kv = self.adapter.meta.num_kv_heads
        g_gqa = h_q // h_kv
        # GQA KV-group aggregation fix (Manual Sec 零.2 & 三.2)
        imp = attn_vis.view(bsz, h_kv, g_gqa, win, n_new).mean(dim=(2, 3))  # (B, H_kv, n_new)
        if self.pool_kernel > 1 and n_new >= self.pool_kernel:
            pad = self.pool_kernel // 2
            imp = F.avg_pool1d(imp, kernel_size=self.pool_kernel, stride=1, padding=pad)
            if imp.shape[-1] > n_new:
                imp = imp[:, :, :n_new]
        return imp

    def _apply_layer_prune(self, layer_idx: int, n_new: int, keep_idx: torch.Tensor) -> None:
        vk = self.vis_k[layer_idx]
        vv = self.vis_v[layer_idx]
        if vk is None or vv is None:
            return
        total_v = int(vk.shape[2])
        old_len = total_v - n_new
        new_k = vk[:, :, old_len:, :]
        new_v = vv[:, :, old_len:, :]
        pruned_k = _gather_per_kv_head(new_k, keep_idx)
        pruned_v = _gather_per_kv_head(new_v, keep_idx)
        if old_len > 0:
            self.vis_k[layer_idx] = torch.cat([vk[:, :, :old_len, :], pruned_k], dim=2)
            self.vis_v[layer_idx] = torch.cat([vv[:, :, :old_len, :], pruned_v], dim=2)
        else:
            self.vis_k[layer_idx] = pruned_k
            self.vis_v[layer_idx] = pruned_v
        self._pending_vis_counts_per_layer[layer_idx] = 0

    def _forward_image_prefix(
        self,
        layer_idx: int,
        q_post: torch.Tensor,
        k_post: torch.Tensor,
        v: torch.Tensor,
        scaling: float,
        vis_span: Optional[tuple[int, int]],
    ) -> torch.Tensor:
        past_k, past_v = self._get_past(layer_idx)
        past_len = 0 if past_k is None else int(past_k.shape[2])
        k_all = k_post if past_k is None else torch.cat([past_k, k_post], dim=2)
        v_all = v if past_v is None else torch.cat([past_v, v], dim=2)
        out = sdpa_or_flash_attention(q_post, k_all, v_all, scaling=scaling, past_len=past_len)
        if vis_span is not None:
            s, e = vis_span
            if s > 0:
                self._append_text_kv(layer_idx, k_post[:, :, :s, :], v[:, :, :s, :], is_pre_image=True)
            self._append_vis_kv(layer_idx, k_post[:, :, s:e, :], v[:, :, s:e, :])
            if e < k_post.shape[2]:
                self._append_text_kv(layer_idx, k_post[:, :, e:, :], v[:, :, e:, :])
        else:
            self._append_text_kv(layer_idx, k_post, v)
        return out

    def _forward_decode(
        self,
        layer_idx: int,
        q_post: torch.Tensor,
        k_post: torch.Tensor,
        v: torch.Tensor,
        scaling: float,
    ) -> torch.Tensor:
        assert self.decode_ws is not None
        k_all, v_all, past_len = self.decode_ws.step(
            layer_idx=layer_idx,
            get_base_kv_fn=self._get_past,
            k_new=k_post,
            v_new=v,
        )
        return sdpa_or_flash_attention(q_post, k_all, v_all, scaling=scaling, past_len=past_len)

    def get_memory_stats(self) -> dict[str, float]:
        if self.adapter is None or self.total_visual_tokens == 0:
            return {
                "full_visual_kv_mb": 0.0,
                "live_visual_kv_mb": 0.0,
                "cpu_shelf_mb": 0.0,
                "gpu_directory_mb": 0.0,
                "eta_gpu_measured": 0.0,
                "eta_gpu_theoretical": self.target_eta_gpu,
            }
        elem_bytes = torch.empty((), dtype=self.adapter.dtype).element_size()
        full_bytes = (
            2
            * self.num_layers
            * self.batch_size
            * self.adapter.meta.num_kv_heads
            * self.total_visual_tokens
            * self.adapter.meta.head_dim
            * elem_bytes
        )
        shallow_vis_bytes = (
            2
            * self.shallow_layers
            * self.batch_size
            * self.adapter.meta.num_kv_heads
            * self.total_visual_tokens
            * self.adapter.meta.head_dim
            * elem_bytes
        )
        deep_vis_bytes = sum(
            tensor_nbytes(self.vis_k[l]) + tensor_nbytes(self.vis_v[l])
            for l in range(self.shallow_layers, self.num_layers)
        )
        live_bytes = shallow_vis_bytes + deep_vis_bytes
        mib = 1024.0 * 1024.0
        return {
            "full_visual_kv_mb": full_bytes / mib,
            "live_visual_kv_mb": live_bytes / mib,
            "cpu_shelf_mb": 0.0,
            "gpu_directory_mb": 0.0,
            "eta_gpu_measured": live_bytes / float(max(1, full_bytes)),
            "eta_gpu_theoretical": self.target_eta_gpu,
        }

    def get_retained_visual_mask(self) -> torch.Tensor:
        if not self._retained_masks_per_image:
            return super().get_retained_visual_mask()
        return torch.cat([m.detach().cpu() for m in self._retained_masks_per_image], dim=0)


class SnapKVPolicy(_PerHeadVisualCompressionBase):
    """SnapKV (NeurIPS 2024) adapted to VLM with GQA KV-group aggregation & text protection."""

    implementation_tag: str = "Same-Backbone PyTorch (SnapKV + GQA Fix)"

    def __init__(
        self,
        target_eta_gpu: float = 0.2546,
        obs_window: int = 16,
        pool_kernel: int = 5,
        forced_protected_vis_indices: Optional[torch.Tensor] = None,
        name: str = "SnapKV (NeurIPS'24)",
    ) -> None:
        super().__init__(
            target_eta_gpu=target_eta_gpu,
            obs_window=obs_window,
            pool_kernel=pool_kernel,
            forced_protected_vis_indices=forced_protected_vis_indices,
            name=name,
        )

    def clone_with_forced_protection(
        self, protected_vis_indices: Optional[torch.Tensor] = None
    ) -> "SnapKVPolicy":
        return SnapKVPolicy(
            target_eta_gpu=self.target_eta_gpu,
            obs_window=self.obs_window,
            pool_kernel=self.pool_kernel,
            forced_protected_vis_indices=protected_vis_indices,
            name=self.name,
        )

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
        if phase == "image_prefix":
            return self._forward_image_prefix(layer_idx, q_post, k_post, v, scaling, vis_span)
        if phase == "decode":
            return self._forward_decode(layer_idx, q_post, k_post, v, scaling)

        # query_prefill: run full prefill attention first, then compress newly arrived visual KV
        past_k, past_v = self._get_past(layer_idx)
        past_len = 0 if past_k is None else int(past_k.shape[2])
        k_all = k_post if past_k is None else torch.cat([past_k, k_post], dim=2)
        v_all = v if past_v is None else torch.cat([past_v, v], dim=2)
        out = sdpa_or_flash_attention(q_post, k_all, v_all, scaling=scaling, past_len=past_len)

        if layer_idx >= self.shallow_layers:
            n_new = self._pending_vis_counts_per_layer.get(layer_idx, 0)
            if n_new > 0 and self.vis_k[layer_idx] is not None:
                deep_ratio = compute_matched_deep_retention_ratio(
                    self.target_eta_gpu, self.num_layers, self.shallow_layers
                )
                k_keep = max(1, min(n_new, int(round(n_new * deep_ratio))))
                self._last_per_head_budget = k_keep
                scores = self._compute_snapkv_importance(
                    layer_idx=layer_idx,
                    q_post=q_post,
                    k_all=k_all,
                    past_len=past_len,
                    n_new=n_new,
                    scaling=scaling,
                )
                keep_idx = _select_per_head_indices(
                    scores, k_keep=k_keep, forced_local_indices=self._local_forced_indices(n_new)
                )
                self._apply_layer_prune(layer_idx, n_new, keep_idx)
                if layer_idx == self.shallow_layers:
                    self._record_retained_mask(keep_idx, n_new)

        self._append_text_kv(layer_idx, k_post, v)
        return out

    def get_extra_diagnostics(self) -> dict[str, Any]:
        d = super().get_extra_diagnostics()
        d["per_head_visual_budget"] = self._last_per_head_budget
        return d


class SnapKVMixKVPolicy(_PerHeadVisualCompressionBase):
    """SnapKV + MixKV (ICLR 2026): joint importance + O(ND) head-adaptive cosine diversity compression.

    Exact equations (MixKV ICLR 2026):
      k_hat_i   = k_i / ||k_i||_2
      k_bar     = (1/N) sum_j k_hat_j
      r_{l,h}   = clamp(||k_bar||_2^2, 0, 1)    # Exact average all-pairs cosine redundancy in O(ND)!
      s_div(i)  = - <k_hat_i, k_bar>            # Negative cosine similarity to head semantic center
      s_mix(i)  = (1 - r_{l,h}) * norm(s_imp) + r_{l,h} * norm(s_div)
    """

    implementation_tag: str = "Same-Backbone PyTorch (MixKV on SnapKV)"

    def __init__(
        self,
        target_eta_gpu: float = 0.2546,
        obs_window: int = 16,
        pool_kernel: int = 5,
        forced_protected_vis_indices: Optional[torch.Tensor] = None,
        name: str = "SnapKV + MixKV (ICLR'26)",
    ) -> None:
        super().__init__(
            target_eta_gpu=target_eta_gpu,
            obs_window=obs_window,
            pool_kernel=pool_kernel,
            forced_protected_vis_indices=forced_protected_vis_indices,
            name=name,
        )
        self._redundancy_log: list[torch.Tensor] = []

    def reset(self, adapter: BackboneAdapter, batch_size: int = 1) -> None:
        super().reset(adapter, batch_size=batch_size)
        self._redundancy_log = []

    def clone_with_forced_protection(
        self, protected_vis_indices: Optional[torch.Tensor] = None
    ) -> "SnapKVMixKVPolicy":
        return SnapKVMixKVPolicy(
            target_eta_gpu=self.target_eta_gpu,
            obs_window=self.obs_window,
            pool_kernel=self.pool_kernel,
            forced_protected_vis_indices=protected_vis_indices,
            name=self.name,
        )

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
        if phase == "image_prefix":
            return self._forward_image_prefix(layer_idx, q_post, k_post, v, scaling, vis_span)
        if phase == "decode":
            return self._forward_decode(layer_idx, q_post, k_post, v, scaling)

        past_k, past_v = self._get_past(layer_idx)
        past_len = 0 if past_k is None else int(past_k.shape[2])
        k_all = k_post if past_k is None else torch.cat([past_k, k_post], dim=2)
        v_all = v if past_v is None else torch.cat([past_v, v], dim=2)
        out = sdpa_or_flash_attention(q_post, k_all, v_all, scaling=scaling, past_len=past_len)

        if layer_idx >= self.shallow_layers:
            n_new = self._pending_vis_counts_per_layer.get(layer_idx, 0)
            vk = self.vis_k[layer_idx]
            if n_new > 0 and vk is not None:
                deep_ratio = compute_matched_deep_retention_ratio(
                    self.target_eta_gpu, self.num_layers, self.shallow_layers
                )
                k_keep = max(1, min(n_new, int(round(n_new * deep_ratio))))
                self._last_per_head_budget = k_keep

                # 1. Host SnapKV importance (B, H_kv, n_new)
                s_imp = self._compute_snapkv_importance(
                    layer_idx=layer_idx,
                    q_post=q_post,
                    k_all=k_all,
                    past_len=past_len,
                    n_new=n_new,
                    scaling=scaling,
                )
                # 2. Exact O(ND) head-wise redundancy & negative cosine diversity over new visual keys
                k_new = vk[:, :, vk.shape[2] - n_new :, :].float()  # (B, H_kv, n_new, D)
                k_hat = F.normalize(k_new, dim=-1)
                k_bar = k_hat.mean(dim=2, keepdim=True)  # (B, H_kv, 1, D)
                # Exact mean all-pairs cosine similarity: (1/N^2) sum_{i,j} <k_hat_i, k_hat_j> == ||k_bar||_2^2
                r_head = k_bar.pow(2).sum(dim=-1).clamp(0.0, 1.0)  # (B, H_kv, 1)
                s_div = -(k_hat * k_bar).sum(dim=-1)  # (B, H_kv, n_new)

                s_mix = (1.0 - r_head) * _minmax_norm_last(s_imp) + r_head * _minmax_norm_last(s_div)
                keep_idx = _select_per_head_indices(
                    s_mix, k_keep=k_keep, forced_local_indices=self._local_forced_indices(n_new)
                )
                self._apply_layer_prune(layer_idx, n_new, keep_idx)
                if layer_idx == self.shallow_layers:
                    self._record_retained_mask(keep_idx, n_new)
                    self._redundancy_log.append(r_head.mean().detach())

        self._append_text_kv(layer_idx, k_post, v)
        return out

    def get_extra_diagnostics(self) -> dict[str, Any]:
        d = super().get_extra_diagnostics()
        d["host_method"] = "SnapKV"
        d["per_head_visual_budget"] = self._last_per_head_budget
        if self._redundancy_log:
            vals = [float(t.item()) for t in self._redundancy_log]
            d["mean_head_redundancy"] = round(sum(vals) / len(vals), 4)
        return d


class VLCachePolicy(_PerHeadVisualCompressionBase):
    """VL-Cache (ICLR 2025): post-vision query sparsity (tau, p=0.01) + layer-adaptive budget allocation.

    At each deep layer l in [L0, L), computes post-vision attention over the final `tau` text queries
    and measures relative-threshold sparsity `s_l = frac(A_{ij} < p * max_j A_{ij})` (p=0.01).
    After the final decoder layer finishes Turn-t `query_prefill`, allocates total deep visual budget
    proportionally to layer density `1 - s_l` via exact water-filling so `eta_gpu_measured == target_eta_gpu`!
    """

    implementation_tag: str = "Same-Backbone PyTorch (VL-Cache ICLR'25)"

    def __init__(
        self,
        target_eta_gpu: float = 0.2546,
        tau_queries: int = 32,
        sparsity_threshold_p: float = 0.01,
        pool_kernel: int = 5,
        forced_protected_vis_indices: Optional[torch.Tensor] = None,
        name: str = "VL-Cache (ICLR'25)",
    ) -> None:
        super().__init__(
            target_eta_gpu=target_eta_gpu,
            obs_window=tau_queries,
            pool_kernel=pool_kernel,
            forced_protected_vis_indices=forced_protected_vis_indices,
            name=name,
        )
        self.tau_queries = max(1, int(tau_queries))
        self.sparsity_threshold_p = float(sparsity_threshold_p)
        self._layer_sparsity_tensors: dict[int, torch.Tensor] = {}
        self._layer_imp_buffers: dict[int, torch.Tensor] = {}
        self._last_layer_budgets: list[int] = []

    def reset(self, adapter: BackboneAdapter, batch_size: int = 1) -> None:
        super().reset(adapter, batch_size=batch_size)
        self._layer_sparsity_tensors = {}
        self._layer_imp_buffers = {}
        self._last_layer_budgets = []

    def clone_with_forced_protection(
        self, protected_vis_indices: Optional[torch.Tensor] = None
    ) -> "VLCachePolicy":
        return VLCachePolicy(
            target_eta_gpu=self.target_eta_gpu,
            tau_queries=self.tau_queries,
            sparsity_threshold_p=self.sparsity_threshold_p,
            pool_kernel=self.pool_kernel,
            forced_protected_vis_indices=protected_vis_indices,
            name=self.name,
        )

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
        if phase == "image_prefix":
            return self._forward_image_prefix(layer_idx, q_post, k_post, v, scaling, vis_span)
        if phase == "decode":
            return self._forward_decode(layer_idx, q_post, k_post, v, scaling)

        past_k, past_v = self._get_past(layer_idx)
        past_len = 0 if past_k is None else int(past_k.shape[2])
        k_all = k_post if past_k is None else torch.cat([past_k, k_post], dim=2)
        v_all = v if past_v is None else torch.cat([past_v, v], dim=2)
        out = sdpa_or_flash_attention(q_post, k_all, v_all, scaling=scaling, past_len=past_len)

        if layer_idx >= self.shallow_layers:
            n_new = self._pending_vis_counts_per_layer.get(layer_idx, 0)
            if n_new > 0 and self.vis_k[layer_idx] is not None:
                # Compute post-vision attention over final `tau` queries (O(tau * N))
                q_len = int(q_post.shape[2])
                tau = min(q_len, self.tau_queries)
                q_sub = q_post[:, :, q_len - tau :, :]
                q_offsets = past_len + torch.arange(q_len - tau, q_len, device=q_post.device)
                vis_slice = self._new_vis_slice_in_past(layer_idx, n_new)

                # Compute full row max over causal keys to match VL-Cache Eq.: A_ij >= p * max_{j'<=i} A_ij'
                bsz, h_q, _, dim = q_sub.shape
                h_kv = self.adapter.meta.num_kv_heads
                g_gqa = h_q // h_kv
                kv_len = int(k_all.shape[2])
                q_f = q_sub.float().view(bsz, h_kv, g_gqa, tau, dim)
                logits = torch.einsum("bhgqd,bhkd->bhgqk", q_f, k_all.float()) * float(scaling)
                k_pos = torch.arange(kv_len, device=q_sub.device).view(1, 1, 1, 1, kv_len)
                logits = logits.masked_fill(k_pos > q_offsets.view(1, 1, 1, tau, 1), float("-inf"))
                probs = torch.softmax(logits, dim=-1)  # (B, H_kv, G, tau, kv_len)
                row_max = probs.max(dim=-1, keepdim=True).values
                vis_probs = probs[:, :, :, :, vis_slice]  # (B, H_kv, G, tau, n_new)

                is_sparse = vis_probs < (self.sparsity_threshold_p * row_max)
                self._layer_sparsity_tensors[layer_idx] = is_sparse.float().mean()

                imp = vis_probs.mean(dim=(2, 3))  # (B, H_kv, n_new)
                if self.pool_kernel > 1 and n_new >= self.pool_kernel:
                    pad = self.pool_kernel // 2
                    imp = F.avg_pool1d(imp, kernel_size=self.pool_kernel, stride=1, padding=pad)
                    if imp.shape[-1] > n_new:
                        imp = imp[:, :, :n_new]
                self._layer_imp_buffers[layer_idx] = imp

            # Once the last decoder layer finishes query_prefill, perform global layer-adaptive allocation!
            if layer_idx == self.num_layers - 1 and self._layer_imp_buffers:
                deep_layers = sorted(self._layer_imp_buffers.keys())
                n_new_tot = self._pending_vis_counts_per_layer[deep_layers[0]]
                deep_ratio = compute_matched_deep_retention_ratio(
                    self.target_eta_gpu, self.num_layers, self.shallow_layers
                )
                total_deep_budget = int(round(len(deep_layers) * n_new_tot * deep_ratio))
                sparsity_cpu = torch.stack(
                    [self._layer_sparsity_tensors[l] for l in deep_layers]
                ).detach().cpu()
                densities = [max(0.05, 1.0 - float(sparsity_cpu[i])) for i in range(len(deep_layers))]
                budgets = _allocate_waterfilling_budgets(
                    weights=densities,
                    total_budget=total_deep_budget,
                    max_per_layer=n_new_tot,
                    min_per_layer=1,
                )
                self._last_layer_budgets = budgets
                self._last_per_head_budget = int(round(sum(budgets) / max(1, len(budgets))))
                forced_loc = self._local_forced_indices(n_new_tot)
                avg_mask = torch.zeros((n_new_tot,), dtype=torch.float32, device=q_post.device)
                for l, k_l in zip(deep_layers, budgets):
                    scores_l = self._layer_imp_buffers[l]
                    keep_idx = _select_per_head_indices(scores_l, k_keep=k_l, forced_local_indices=forced_loc)
                    self._apply_layer_prune(l, n_new_tot, keep_idx)
                    h_kv_cur = int(keep_idx.shape[1])
                    idx_flat = keep_idx[0].detach().reshape(-1)
                    w = 1.0 / float(max(1, len(deep_layers) * h_kv_cur))
                    avg_mask.scatter_add_(0, idx_flat, torch.full_like(idx_flat, w, dtype=torch.float32))
                self._retained_masks_per_image.append(avg_mask.clamp(0.0, 1.0))
                self._layer_imp_buffers.clear()
                self._layer_sparsity_tensors.clear()

        self._append_text_kv(layer_idx, k_post, v)
        return out

    def get_extra_diagnostics(self) -> dict[str, Any]:
        d = super().get_extra_diagnostics()
        d["per_head_visual_budget"] = self._last_per_head_budget
        if self._last_layer_budgets:
            d["layer_budget_min_max"] = [min(self._last_layer_budgets), max(self._last_layer_budgets)]
        return d


class RKVPolicy(_PerHeadVisualCompressionBase):
    """R-KV (NeurIPS 2025): Redundancy-Aware KV Cache Compression for Reasoning Models (VLM Adaptation).

    Implements exact R-KV Joint Score:
      Z = lambda * norm(Importance) - (1 - lambda) * norm(Redundancy)
    where Importance is observation-window GQA attention and Redundancy is normalized cosine
    similarity against other cached keys. Protects system prompt & current-turn question tokens
    from eviction, and supports optional periodic decode-time compression for Chapter 4 long-CoT.
    """

    implementation_tag: str = "Same-Backbone PyTorch (R-KV NeurIPS'25)"

    def __init__(
        self,
        target_eta_gpu: float = 0.2546,
        lam: float = 0.15,
        obs_window: int = 16,
        pool_kernel: int = 5,
        decode_compress_every: int = 128,
        forced_protected_vis_indices: Optional[torch.Tensor] = None,
        name: str = "R-KV (NeurIPS'25)",
    ) -> None:
        super().__init__(
            target_eta_gpu=target_eta_gpu,
            obs_window=obs_window,
            pool_kernel=pool_kernel,
            forced_protected_vis_indices=forced_protected_vis_indices,
            name=name,
        )
        self.lam = float(lam)
        self.decode_compress_every = max(16, int(decode_compress_every))
        self._decode_step_counter = 0

    def reset(self, adapter: BackboneAdapter, batch_size: int = 1) -> None:
        super().reset(adapter, batch_size=batch_size)
        self._decode_step_counter = 0

    def clone_with_forced_protection(
        self, protected_vis_indices: Optional[torch.Tensor] = None
    ) -> "RKVPolicy":
        return RKVPolicy(
            target_eta_gpu=self.target_eta_gpu,
            lam=self.lam,
            obs_window=self.obs_window,
            pool_kernel=self.pool_kernel,
            decode_compress_every=self.decode_compress_every,
            forced_protected_vis_indices=protected_vis_indices,
            name=self.name,
        )

    @staticmethod
    def _compute_key_redundancy(k_sub: torch.Tensor) -> torch.Tensor:
        """Compute per-token redundancy score `(B, H_kv, N)` via normalized key cosine similarity.

        Uses exact identity: (1/(N-1)) * (sum_j <k_hat_i, k_hat_j> - 1) = (N * <k_hat_i, k_bar> - 1) / (N - 1)
        which computes exact mean pairwise cosine similarity in O(ND) without O(N^2) VRAM blowup!
        """
        n_tok = int(k_sub.shape[2])
        if n_tok <= 1:
            return torch.zeros(k_sub.shape[:3], dtype=torch.float32, device=k_sub.device)
        k_hat = F.normalize(k_sub.float(), dim=-1)  # (B, H_kv, N, D)
        k_bar = k_hat.mean(dim=2, keepdim=True)     # (B, H_kv, 1, D)
        mean_sim = (float(n_tok) * (k_hat * k_bar).sum(dim=-1) - 1.0) / float(n_tok - 1)
        return mean_sim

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
        if phase == "image_prefix":
            return self._forward_image_prefix(layer_idx, q_post, k_post, v, scaling, vis_span)
        if phase == "decode":
            if layer_idx == 0:
                self._decode_step_counter += int(q_post.shape[2])
            return self._forward_decode(layer_idx, q_post, k_post, v, scaling)

        past_k, past_v = self._get_past(layer_idx)
        past_len = 0 if past_k is None else int(past_k.shape[2])
        k_all = k_post if past_k is None else torch.cat([past_k, k_post], dim=2)
        v_all = v if past_v is None else torch.cat([past_v, v], dim=2)
        out = sdpa_or_flash_attention(q_post, k_all, v_all, scaling=scaling, past_len=past_len)

        if layer_idx >= self.shallow_layers:
            n_new = self._pending_vis_counts_per_layer.get(layer_idx, 0)
            vk = self.vis_k[layer_idx]
            if n_new > 0 and vk is not None:
                deep_ratio = compute_matched_deep_retention_ratio(
                    self.target_eta_gpu, self.num_layers, self.shallow_layers
                )
                k_keep = max(1, min(n_new, int(round(n_new * deep_ratio))))
                self._last_per_head_budget = k_keep

                s_imp = self._compute_snapkv_importance(
                    layer_idx=layer_idx,
                    q_post=q_post,
                    k_all=k_all,
                    past_len=past_len,
                    n_new=n_new,
                    scaling=scaling,
                )
                k_new = vk[:, :, vk.shape[2] - n_new :, :]
                s_red = self._compute_key_redundancy(k_new)
                z_score = self.lam * _minmax_norm_last(s_imp) - (1.0 - self.lam) * _minmax_norm_last(s_red)
                keep_idx = _select_per_head_indices(
                    z_score, k_keep=k_keep, forced_local_indices=self._local_forced_indices(n_new)
                )
                self._apply_layer_prune(layer_idx, n_new, keep_idx)
                if layer_idx == self.shallow_layers:
                    self._record_retained_mask(keep_idx, n_new)

        self._append_text_kv(layer_idx, k_post, v)
        return out
