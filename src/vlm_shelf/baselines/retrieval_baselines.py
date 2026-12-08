"""Retrieval & Recallable Paging Baselines for Chapter 3 & 4:
Quest-Visual, ArkVale-Visual, ReKV, and PersistRoute.

Faithfully reproduces (`实验具体安排与执行手册.md` Section 零.2, 三.2, 四.3.1-3.3):
- `build_quest_visual_policy` : Quest-Visual (ICML 2024) 1D 16-token Post-RoPE offload at matched eta_GPU
                                (explicitly annotating native non-offloaded Quest = 106.25% GPU visual KV)
- `ArkValeVisualPolicy`       : ArkVale-Visual (NeurIPS 2024) GQA + cuboid-mean digest + resident GPU page
                                reuse across decode steps (transfers ONLY cache-miss pages; logs hits/misses)
- `ReKVPolicy`                : ReKV (ICLR 2025) coarse-block / image-level mean-key cosine retrieval
- `PersistRoutePolicy`        : PersistRoute (ICLR 2027 sub #20203) SMPrune + 4-group DQVR

All policies use `DeferredCudaEventLog` (zero intra-layer `cuda.synchronize()`) and `LayerDecodeWorkspace`
(zero per-step `torch.cat` during decoding).
"""
from __future__ import annotations

import math
from typing import Any, Optional

import torch
import torch.nn.functional as F

from vlm_shelf.baselines.base import VisualMemoryPolicy
from vlm_shelf.baselines.spatial_shelf_policy import SpatialShelfCh3Policy
from vlm_shelf.config import SpatialShelfConfig
from vlm_shelf.engine.backbone_adapter import BackboneAdapter, sdpa_or_flash_attention
from vlm_shelf.env_utils import (
    LayerDecodeWorkspace,
    PinnedStagingBuffer,
    allocate_cpu_tensor,
    detect_attn_backend_name,
)
from vlm_shelf.profiling import DeferredCudaEventLog, tensor_nbytes


def build_quest_visual_policy(
    target_eta_gpu: float,
    num_layers: int,
    is_qwen3_vl: bool = False,
    record_oracle_recall: bool = False,
    name: str = "Quest-Visual (ICML'24, Offload; Native=106.25%)",
) -> SpatialShelfCh3Policy:
    """Quest-Visual adapted to CPU offload at strictly matched eta_GPU (1D 16-token Post-RoPE pages)."""
    l0 = 4 if is_qwen3_vl else 2
    l0 = min(l0, max(0, num_layers - 1))
    L = float(num_layers)
    G = float(min(4, max(1, num_layers - l0)))
    fixed_overhead = (l0 / L) + (G / L) * (1.0 / 16.0)
    denom = ((L - l0) + min(2.0, max(0.0, L - l0))) / L
    rho_r = max(0.03, min(1.0, (target_eta_gpu - fixed_overhead) / max(denom, 1e-6)))
    cfg = SpatialShelfConfig(
        shallow_layers=l0,
        num_layer_groups=4,
        rho_a=0.0,
        rho_r=rho_r,
        anchor_mode="none",
        page_mode="raster_1d",
        page_h=4,
        page_w=4,
        use_valid_mask=True,
        align_remainder=False,
        scorer_mode="post_rope_bbox",
        bound_mode="hyperbox",
        gqa_mode="gqa_per_kv_head",
        use_sink_calibration=False,
        query_agg_mode="mean",
        horiz_continuation_weight=0.0,
        record_oracle_recall=record_oracle_recall,
    )
    pol = SpatialShelfCh3Policy(
        config=cfg,
        name=name,
        extra_metadata={"native_quest_eta_gpu_pct": 106.25},
    )
    pol.implementation_tag = "Same-Backbone PyTorch (Quest-Visual Offload)"
    return pol


class ArkValeVisualPolicy(VisualMemoryPolicy):
    """ArkVale-Visual (NeurIPS 2024): Recallable 1D Page Eviction with Cuboid-Mean Digest & Resident Reuse.

    Faithfully adapts ArkVale to multi-turn / multi-image GQA VLMs:
    - Protects system prefix & all turn text KV on GPU (Manual Sec 三.2).
    - Protects shallow layers `l < L0` on GPU; partitions deep layers' visual KVs into 1D `page_size`
      (default 16) pages backed up to pinned CPU RAM with GPU Post-RoPE cuboid digests `(b_min, b_max)`.
    - Scores pages per GQA KV head using `cuboid-mean`:
        `logaddexp(s_max, s_min) - ln(2)` averaged across GQA query heads.
    - Maintains a GPU resident page cache across `query_prefill` and `decode` steps (`recall_on_decode=True`):
      reuses already-resident pages with ZERO PCIe transfer and fetches ONLY cache-miss pages via
      `PinnedStagingBuffer` (`torch.index_select(..., out=...)` + non-blocking DMA).
    """

    implementation_tag: str = "Same-Backbone PyTorch (ArkVale-Visual NeurIPS'24)"

    def __init__(
        self,
        target_eta_gpu: float = 0.2546,
        page_size: int = 16,
        recall_on_decode: bool = True,
        name: str = "ArkVale-Visual (NeurIPS'24)",
    ) -> None:
        super().__init__()
        self.target_eta_gpu = float(target_eta_gpu)
        self.page_size = max(1, int(page_size))
        self.recall_on_decode = bool(recall_on_decode)
        self.name = name

        self.batch_size = 1
        self.num_layers = 0
        self.shallow_layers = 2
        self.shallow_k: list[Optional[torch.Tensor]] = []
        self.shallow_v: list[Optional[torch.Tensor]] = []
        self.prefix_text_k: dict[int, Optional[torch.Tensor]] = {}
        self.prefix_text_v: dict[int, Optional[torch.Tensor]] = {}
        self.text_k: dict[int, Optional[torch.Tensor]] = {}
        self.text_v: dict[int, Optional[torch.Tensor]] = {}

        # Deep layers' CPU shelf + GPU cuboid digests + GPU resident page caches
        self.cpu_shelf_k: dict[int, Optional[torch.Tensor]] = {}
        self.cpu_shelf_v: dict[int, Optional[torch.Tensor]] = {}
        self.b_min: dict[int, Optional[torch.Tensor]] = {}
        self.b_max: dict[int, Optional[torch.Tensor]] = {}
        self.resident_pages_cpu: dict[int, Optional[torch.Tensor]] = {}  # (H_kv, K_p) long on CPU
        self.resident_pages_gpu: dict[int, Optional[torch.Tensor]] = {}  # (H_kv, K_p) long on GPU
        self.resident_k: dict[int, Optional[torch.Tensor]] = {}          # (B, H_kv, K_p*P, D) on GPU
        self.resident_v: dict[int, Optional[torch.Tensor]] = {}
        self.resident_valid_mask: dict[int, Optional[torch.Tensor]] = {} # (B, H_kv, K_p*P) bool or None

        self.valid_mask_pages: Optional[torch.Tensor] = None  # (N_p_total, page_size) bool on CPU
        self.page_global_vis_order: Optional[torch.Tensor] = None  # (N_p_total, page_size) long on CPU
        self._has_invalid_pages: bool = False
        self._used_masked_sdpa: bool = False

        self.staging: Optional[PinnedStagingBuffer] = None
        self.decode_ws: Optional[LayerDecodeWorkspace] = None
        self.event_log: Optional[DeferredCudaEventLog] = None

        # Exact ArkVale residency & PCIe metrics
        self.page_hits: int = 0
        self.page_misses: int = 0
        self.total_pcie_bytes: int = 0
        self.total_pcie_transfers: int = 0
        self.total_routing_ms: float = 0.0
        self.total_h2d_ms: float = 0.0
        self._pending_image_nv: int = 0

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
        self.text_k = {l: None for l in range(self.shallow_layers, L)}
        self.text_v = {l: None for l in range(self.shallow_layers, L)}

        self.cpu_shelf_k = {l: None for l in range(self.shallow_layers, L)}
        self.cpu_shelf_v = {l: None for l in range(self.shallow_layers, L)}
        self.b_min = {l: None for l in range(self.shallow_layers, L)}
        self.b_max = {l: None for l in range(self.shallow_layers, L)}
        self.resident_pages_cpu = {l: None for l in range(self.shallow_layers, L)}
        self.resident_pages_gpu = {l: None for l in range(self.shallow_layers, L)}
        self.resident_k = {l: None for l in range(self.shallow_layers, L)}
        self.resident_v = {l: None for l in range(self.shallow_layers, L)}
        self.resident_valid_mask = {l: None for l in range(self.shallow_layers, L)}

        self.valid_mask_pages = None
        self.page_global_vis_order = None
        self._has_invalid_pages = False
        self._used_masked_sdpa = False

        self.staging = PinnedStagingBuffer(
            batch_size=batch_size,
            num_kv_heads=1,
            max_tokens=max(64, self.page_size * 16),
            head_dim=adapter.meta.head_dim,
            dtype=adapter.dtype,
            num_slots=1,
        )
        self.decode_ws = LayerDecodeWorkspace(num_layers=L, grow_chunk=128)
        self.event_log = DeferredCudaEventLog(device=adapter.device)

        self.page_hits = 0
        self.page_misses = 0
        self.total_pcie_bytes = 0
        self.total_pcie_transfers = 0
        self.total_routing_ms = 0.0
        self.total_h2d_ms = 0.0
        self._pending_image_nv = 0

    def on_turn_start(self, turn_idx: int, image_pils: Optional[list[Any]] = None) -> None:
        super().on_turn_start(turn_idx, image_pils=image_pils)
        self._commit_decode_workspace()

    def on_turn_end(self) -> None:
        self._commit_decode_workspace()
        if self.event_log is not None:
            totals = self.event_log.flush(synchronize_if_needed=False)
            r_ms = float(totals.get("routing", 0.0))
            h_ms = float(totals.get("h2d", 0.0))
            self.total_routing_ms += r_ms
            self.total_h2d_ms += h_ms
            self.last_routing_ms += r_ms
            self.last_h2d_ms += h_ms

    def _commit_decode_workspace(self) -> None:
        if self.decode_ws is not None:
            self.decode_ws.commit_turn(
                commit_layer_fn=lambda l, nk, nv: self._append_text_kv(l, nk, nv),
                batch_size=self.batch_size,
            )

    def prepare_image_metadata(
        self,
        grid_h: int,
        grid_w: int,
        vis_pos_ids_3d: torch.Tensor,
        vis_embeds: Optional[torch.Tensor] = None,
        image_pil: Optional[Any] = None,
    ) -> None:
        prev_total = self.total_visual_tokens
        super().prepare_image_metadata(grid_h, grid_w, vis_pos_ids_3d, vis_embeds, image_pil)
        n_v = grid_h * grid_w
        self._pending_image_nv = n_v
        if n_v == 0:
            return
        n_p = int(math.ceil(n_v / float(self.page_size)))
        tot_slots = n_p * self.page_size
        vm = torch.zeros((tot_slots,), dtype=torch.bool)
        vm[:n_v] = True
        vm_2d = vm.view(n_p, self.page_size)

        ord_1d = torch.full((tot_slots,), -1, dtype=torch.long)
        ord_1d[:n_v] = torch.arange(prev_total, prev_total + n_v, dtype=torch.long)
        ord_2d = ord_1d.view(n_p, self.page_size)

        if self.valid_mask_pages is None:
            self.valid_mask_pages = vm_2d
            self.page_global_vis_order = ord_2d
        else:
            self.valid_mask_pages = torch.cat([self.valid_mask_pages, vm_2d], dim=0)
            self.page_global_vis_order = torch.cat([self.page_global_vis_order, ord_2d], dim=0)
        self._has_invalid_pages = not bool(self.valid_mask_pages.all().item())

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

        if is_pre_image and self.cpu_shelf_k[layer_idx] is None and self.text_k[layer_idx] is None:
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

    def _ingest_visual_pages(self, layer_idx: int, vk: torch.Tensor, vv: torch.Tensor) -> None:
        if layer_idx < self.shallow_layers:
            self._append_text_kv(layer_idx, vk, vv)
            return

        bsz, h_kv, n_v, dim = vk.shape
        if n_v == 0:
            return
        n_p = int(math.ceil(n_v / float(self.page_size)))
        tot_slots = n_p * self.page_size
        pad = tot_slots - n_v
        if pad > 0:
            vk_pad = F.pad(vk, (0, 0, 0, pad), value=0.0)
            vv_pad = F.pad(vv, (0, 0, 0, pad), value=0.0)
        else:
            vk_pad, vv_pad = vk, vv

        # Build Post-RoPE bounding-cuboid digest [b_min, b_max] excluding invalid pad slots
        vk_5d = vk_pad.view(bsz, h_kv, n_p, self.page_size, dim)
        if pad > 0:
            vm = torch.ones((tot_slots,), dtype=torch.bool, device=vk.device)
            vm[n_v:] = False
            vm_5d = vm.view(1, 1, n_p, self.page_size, 1)
            b_min_new = vk_5d.masked_fill(~vm_5d, float("inf")).min(dim=3).values
            b_max_new = vk_5d.masked_fill(~vm_5d, float("-inf")).max(dim=3).values
        else:
            b_min_new = vk_5d.min(dim=3).values
            b_max_new = vk_5d.max(dim=3).values

        if self.b_min[layer_idx] is None:
            self.b_min[layer_idx] = b_min_new
            self.b_max[layer_idx] = b_max_new
        else:
            self.b_min[layer_idx] = torch.cat([self.b_min[layer_idx], b_min_new], dim=2)
            self.b_max[layer_idx] = torch.cat([self.b_max[layer_idx], b_max_new], dim=2)

        # Backup full 1D pages to pinned CPU RAM
        ck = allocate_cpu_tensor(tuple(vk_pad.shape), dtype=vk_pad.dtype, pin_if_cuda=True)
        cv = allocate_cpu_tensor(tuple(vv_pad.shape), dtype=vv_pad.dtype, pin_if_cuda=True)
        ck.copy_(vk_pad, non_blocking=False)
        cv.copy_(vv_pad, non_blocking=False)
        if self.cpu_shelf_k[layer_idx] is None:
            self.cpu_shelf_k[layer_idx] = ck
            self.cpu_shelf_v[layer_idx] = cv
        else:
            old_k = self.cpu_shelf_k[layer_idx]
            old_v = self.cpu_shelf_v[layer_idx]
            assert old_k is not None and old_v is not None
            new_shape = (bsz, h_kv, old_k.shape[2] + ck.shape[2], dim)
            mk = allocate_cpu_tensor(new_shape, dtype=ck.dtype, pin_if_cuda=True)
            mv = allocate_cpu_tensor(new_shape, dtype=cv.dtype, pin_if_cuda=True)
            mk[:, :, : old_k.shape[2], :].copy_(old_k)
            mk[:, :, old_k.shape[2] :, :].copy_(ck)
            mv[:, :, : old_v.shape[2], :].copy_(old_v)
            mv[:, :, old_v.shape[2] :, :].copy_(cv)
            self.cpu_shelf_k[layer_idx] = mk
            self.cpu_shelf_v[layer_idx] = mv

    def _compute_k_pages(self, n_pages: int) -> int:
        if n_pages <= 0:
            return 0
        L = float(self.num_layers)
        l0 = float(self.shallow_layers)
        deep_frac = max(1e-6, (L - l0) / L)
        # Digest [b_min, b_max] uses 2 key vectors per page_size tokens = 1 / page_size of K+V bytes
        digest_frac = deep_frac * (1.0 / float(self.page_size))
        active_ratio = max(0.02, min(1.0, (self.target_eta_gpu - (l0 / L) - digest_frac) / deep_frac))
        k_p = max(1, int(round(active_ratio * self.total_visual_tokens / float(self.page_size))))
        return min(n_pages, k_p)

    def _recall_layer_pages(self, layer_idx: int, q_sel: torch.Tensor, in_decode: bool = False) -> None:
        """Score cuboid-mean digests and transfer ONLY cache-miss pages from CPU pinned RAM."""
        assert self.adapter is not None and self.staging is not None and self.event_log is not None
        b_min = self.b_min[layer_idx]
        b_max = self.b_max[layer_idx]
        shelf_k = self.cpu_shelf_k[layer_idx]
        shelf_v = self.cpu_shelf_v[layer_idx]
        if b_min is None or b_max is None or shelf_k is None or shelf_v is None:
            return

        n_pages = int(b_min.shape[2])
        k_pages = self._compute_k_pages(n_pages)
        if k_pages <= 0:
            return

        bsz, h_q, q_len, dim = q_sel.shape
        h_kv = self.adapter.meta.num_kv_heads
        g_gqa = h_q // h_kv
        inv_sqrt_d = 1.0 / (dim**0.5)

        with self.event_log.record_span("routing"):
            # Cuboid-mean scoring (ArkVale NeurIPS 2024): logaddexp(s_max, s_min) - ln(2)
            # Tile along N_p (chunk=128) so multi-image long queries never allocate multi-GiB 6-D temporaries.
            q_f = q_sel.float().view(bsz, h_kv, g_gqa, q_len, dim).unsqueeze(4)  # (B, H_kv, G, Q, 1, D)
            page_chunk = 128
            if n_pages <= page_chunk:
                bmin_f = b_min.float().unsqueeze(2).unsqueeze(3)                 # (B, H_kv, 1, 1, N_p, D)
                bmax_f = b_max.float().unsqueeze(2).unsqueeze(3)
                qb_min = q_f * bmin_f
                qb_max = q_f * bmax_f
                s_max = torch.maximum(qb_min, qb_max).sum(dim=-1) * inv_sqrt_d
                s_min = torch.minimum(qb_min, qb_max).sum(dim=-1) * inv_sqrt_d
                cuboid_mean = torch.logaddexp(s_max, s_min) - math.log(2.0)      # (B, H_kv, G, Q, N_p)
                kv_scores = cuboid_mean.mean(dim=(2, 3))                         # (B, H_kv, N_p)
            else:
                kv_scores = torch.empty((bsz, h_kv, n_pages), dtype=torch.float32, device=q_sel.device)
                for p0 in range(0, n_pages, page_chunk):
                    p1 = min(n_pages, p0 + page_chunk)
                    bmin_c = b_min[:, :, p0:p1, :].float().unsqueeze(2).unsqueeze(3)
                    bmax_c = b_max[:, :, p0:p1, :].float().unsqueeze(2).unsqueeze(3)
                    qb_min = q_f * bmin_c
                    qb_max = q_f * bmax_c
                    s_max = torch.maximum(qb_min, qb_max).sum(dim=-1) * inv_sqrt_d
                    s_min = torch.minimum(qb_min, qb_max).sum(dim=-1) * inv_sqrt_d
                    c_mean = torch.logaddexp(s_max, s_min) - math.log(2.0)
                    kv_scores[:, :, p0:p1] = c_mean.mean(dim=(2, 3))
            sel_gpu = torch.topk(kv_scores, k=k_pages, dim=-1, largest=True, sorted=False).indices
            sel_gpu, _ = torch.sort(sel_gpu, dim=-1)

        prev_gpu = self.resident_pages_gpu[layer_idx]
        prev_cpu = self.resident_pages_cpu[layer_idx]
        prev_k = self.resident_k[layer_idx]
        prev_v = self.resident_v[layer_idx]

        # Fast-path 100% resident hit on GPU: ZERO D2H index copy & ZERO PCIe transfer!
        if (
            prev_gpu is not None
            and prev_cpu is not None
            and prev_k is not None
            and prev_v is not None
            and prev_gpu.shape == sel_gpu[0].shape
            and bool(torch.equal(prev_gpu, sel_gpu[0]))
        ):
            self.page_hits += h_kv * k_pages
            return

        sel_cpu = sel_gpu[0].detach().to("cpu", dtype=torch.long)  # (H_kv, K_p)

        # Compute per-KV-head hits vs misses and transfer ONLY missing pages from CPU!
        page_sz = self.page_size
        offsets = torch.arange(page_sz, dtype=torch.long)
        elem_bytes = shelf_k.element_size()

        with self.event_log.record_span("h2d"):
            new_k = torch.empty((bsz, h_kv, k_pages * page_sz, dim), dtype=shelf_k.dtype, device=self.adapter.device)
            new_v = torch.empty((bsz, h_kv, k_pages * page_sz, dim), dtype=shelf_v.dtype, device=self.adapter.device)
            n_hits_layer = 0
            n_misses_layer = 0

            for h in range(h_kv):
                sel_h = sel_cpu[h]  # (K_p,)
                if prev_cpu is not None and prev_k is not None and prev_v is not None:
                    prev_h = prev_cpu[h]
                    hit_mask = torch.isin(sel_h, prev_h)
                else:
                    prev_h = None
                    hit_mask = torch.zeros((k_pages,), dtype=torch.bool)

                hit_pos = torch.nonzero(hit_mask, as_tuple=False).squeeze(-1)
                miss_pos = torch.nonzero(~hit_mask, as_tuple=False).squeeze(-1)
                n_hits_layer += int(hit_pos.numel())
                n_misses_layer += int(miss_pos.numel())

                # Copy resident hit pages GPU->GPU (zero PCIe!)
                if hit_pos.numel() > 0 and prev_h is not None and prev_k is not None and prev_v is not None:
                    # Match each hit page ID to its slot index in prev_h via searchsorted (both sorted!)
                    src_page_slots = torch.searchsorted(prev_h, sel_h[hit_pos])
                    src_tok = (src_page_slots.unsqueeze(1) * page_sz + offsets.unsqueeze(0)).reshape(-1).to(
                        self.adapter.device
                    )
                    dst_tok = (hit_pos.unsqueeze(1) * page_sz + offsets.unsqueeze(0)).reshape(-1).to(
                        self.adapter.device
                    )
                    new_k[:, h, dst_tok, :] = prev_k[:, h, src_tok, :]
                    new_v[:, h, dst_tok, :] = prev_v[:, h, src_tok, :]

                # Fetch ONLY missing pages via PinnedStagingBuffer H2D DMA!
                if miss_pos.numel() > 0:
                    miss_pages = sel_h[miss_pos]
                    miss_tok_cpu = (miss_pages.unsqueeze(1) * page_sz + offsets.unsqueeze(0)).reshape(-1)
                    gk, gv = self.staging.gather_to_device(
                        shelf_k=shelf_k[:, h : h + 1, :, :],
                        shelf_v=shelf_v[:, h : h + 1, :, :],
                        token_indices_cpu=miss_tok_cpu,
                        target_device=self.adapter.device,
                    )
                    dst_tok = (miss_pos.unsqueeze(1) * page_sz + offsets.unsqueeze(0)).reshape(-1).to(
                        self.adapter.device
                    )
                    new_k[:, h, dst_tok, :] = gk[:, 0, :, :]
                    new_v[:, h, dst_tok, :] = gv[:, 0, :, :]

        self.page_hits += n_hits_layer
        self.page_misses += n_misses_layer
        if n_misses_layer > 0:
            miss_bytes = 2 * bsz * n_misses_layer * page_sz * dim * elem_bytes
            self.total_pcie_bytes += miss_bytes
            self.total_pcie_transfers += 1
            self.last_pcie_bytes += miss_bytes
            self.last_pcie_transfer_count += 1
            self.last_unique_pages += n_misses_layer

        self.resident_pages_cpu[layer_idx] = sel_cpu
        self.resident_pages_gpu[layer_idx] = sel_gpu[0].detach()
        self.resident_k[layer_idx] = new_k
        self.resident_v[layer_idx] = new_v

        if self._has_invalid_pages and self.valid_mask_pages is not None:
            vm_h = torch.stack(
                [torch.index_select(self.valid_mask_pages, 0, sel_cpu[h]).reshape(-1) for h in range(h_kv)],
                dim=0,
            )  # (H_kv, K_p*P)
            if not bool(vm_h.all().item()):
                self._used_masked_sdpa = True
                self.resident_valid_mask[layer_idx] = vm_h.unsqueeze(0).to(self.adapter.device)
            else:
                self.resident_valid_mask[layer_idx] = None
        else:
            self.resident_valid_mask[layer_idx] = None

        if in_decode and self.decode_ws is not None and self.decode_ws.is_active(layer_idx):
            pref_len = 0 if self.prefix_text_k[layer_idx] is None else int(self.prefix_text_k[layer_idx].shape[2])
            self.decode_ws.update_prefix_slice(layer_idx, offset=pref_len, k_slice=new_k, v_slice=new_v)

    def _get_past(self, layer_idx: int) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        if layer_idx < self.shallow_layers:
            return self.shallow_k[layer_idx], self.shallow_v[layer_idx]
        k_parts = [
            t
            for t in (
                self.prefix_text_k[layer_idx],
                self.resident_k[layer_idx],
                self.text_k[layer_idx],
            )
            if t is not None
        ]
        v_parts = [
            t
            for t in (
                self.prefix_text_v[layer_idx],
                self.resident_v[layer_idx],
                self.text_v[layer_idx],
            )
            if t is not None
        ]
        if not k_parts:
            return None, None
        if len(k_parts) == 1:
            return k_parts[0], v_parts[0]
        return torch.cat(k_parts, dim=2), torch.cat(v_parts, dim=2)

    def _get_past_valid_mask(
        self, layer_idx: int, total_past_len: Optional[int] = None
    ) -> Optional[torch.Tensor]:
        if layer_idx < self.shallow_layers:
            return None
        rvm = self.resident_valid_mask.get(layer_idx)
        res_k = self.resident_k[layer_idx]
        if rvm is None or res_k is None or self.adapter is None:
            return None
        h_kv = self.adapter.meta.num_kv_heads
        dev = self.adapter.device
        pref_len = 0 if self.prefix_text_k[layer_idx] is None else int(self.prefix_text_k[layer_idx].shape[2])
        res_len = int(res_k.shape[2])
        if total_past_len is not None:
            mask = torch.ones((self.batch_size, h_kv, int(total_past_len)), dtype=torch.bool, device=dev)
            end_res = min(int(total_past_len), pref_len + res_len)
            if end_res > pref_len:
                mask[:, :, pref_len:end_res] = rvm.expand(self.batch_size, -1, -1)[:, :, : end_res - pref_len]
            return mask
        parts: list[torch.Tensor] = []
        if pref_len > 0:
            parts.append(torch.ones((self.batch_size, h_kv, pref_len), dtype=torch.bool, device=dev))
        parts.append(rvm.expand(self.batch_size, -1, -1))
        if self.text_k[layer_idx] is not None:
            parts.append(torch.ones((self.batch_size, h_kv, int(self.text_k[layer_idx].shape[2])), dtype=torch.bool, device=dev))
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=2)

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
        assert self.adapter is not None and self.decode_ws is not None

        if phase == "image_prefix":
            past_k, past_v = self._get_past(layer_idx)
            past_len = 0 if past_k is None else int(past_k.shape[2])
            k_all = k_post if past_k is None else torch.cat([past_k, k_post], dim=2)
            v_all = v if past_v is None else torch.cat([past_v, v], dim=2)
            out = sdpa_or_flash_attention(q_post, k_all, v_all, scaling=scaling, past_len=past_len)
            if vis_span is not None:
                s, e = vis_span
                if s > 0:
                    self._append_text_kv(layer_idx, k_post[:, :, :s, :], v[:, :, :s, :], is_pre_image=True)
                self._ingest_visual_pages(layer_idx, k_post[:, :, s:e, :], v[:, :, s:e, :])
                if e < k_post.shape[2]:
                    self._append_text_kv(layer_idx, k_post[:, :, e:, :], v[:, :, e:, :])
            else:
                self._append_text_kv(layer_idx, k_post, v)
            return out

        if phase == "query_prefill":
            if layer_idx >= self.shallow_layers:
                q_sel = q_post
                if query_mask is not None:
                    if query_mask.dtype == torch.long:
                        q_idx = query_mask.to(q_post.device) if query_mask.device != q_post.device else query_mask
                        q_sel = torch.index_select(q_post, dim=2, index=q_idx)
                    elif bool(query_mask.any().item()):
                        q_idx = torch.nonzero(query_mask, as_tuple=False).squeeze(-1).to(q_post.device)
                        q_sel = torch.index_select(q_post, dim=2, index=q_idx)
                self._recall_layer_pages(layer_idx, q_sel=q_sel, in_decode=False)

            past_k, past_v = self._get_past(layer_idx)
            past_vm = self._get_past_valid_mask(layer_idx)
            past_len = 0 if past_k is None else int(past_k.shape[2])
            k_all = k_post if past_k is None else torch.cat([past_k, k_post], dim=2)
            v_all = v if past_v is None else torch.cat([past_v, v], dim=2)
            out = sdpa_or_flash_attention(
                q_post, k_all, v_all, scaling=scaling, past_len=past_len, past_valid_mask=past_vm
            )
            self._append_text_kv(layer_idx, k_post, v)
            return out

        # phase == "decode": ArkVale per-step cuboid-mean recall with resident cache reuse!
        # Always runs through `decode_ws.step` so decoded tokens stay contiguous even when
        # `resident_valid_mask` toggles between None and non-None across decode steps!
        if layer_idx >= self.shallow_layers and self.recall_on_decode and int(q_post.shape[2]) == 1:
            self._recall_layer_pages(layer_idx, q_sel=q_post, in_decode=True)

        k_all, v_all, past_len = self.decode_ws.step(
            layer_idx=layer_idx,
            get_base_kv_fn=self._get_past,
            k_new=k_post,
            v_new=v,
        )
        past_vm = self._get_past_valid_mask(layer_idx, total_past_len=past_len)
        return sdpa_or_flash_attention(
            q_post, k_all, v_all, scaling=scaling, past_len=past_len, past_valid_mask=past_vm
        )

    def get_turn_active_visual_mask(self) -> torch.Tensor:
        n_v = self.total_visual_tokens
        if n_v == 0 or self.page_global_vis_order is None:
            return torch.ones((n_v,), dtype=torch.float32)
        mask = torch.zeros((n_v,), dtype=torch.float32)
        active_layers = [l for l in range(self.shallow_layers, self.num_layers) if self.resident_pages_cpu[l] is not None]
        if not active_layers:
            return mask
        for l in active_layers:
            rp = self.resident_pages_cpu[l]
            assert rp is not None
            h_kv = int(rp.shape[0])
            w = 1.0 / float(len(active_layers) * max(1, h_kv))
            for h in range(h_kv):
                vis_ids = self.page_global_vis_order[rp[h]].reshape(-1)
                vis_ids = vis_ids[(vis_ids >= 0) & (vis_ids < n_v)]
                if vis_ids.numel() > 0:
                    mask.index_add_(0, vis_ids, torch.full((vis_ids.numel(),), w))
        return mask.clamp(0.0, 1.0)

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
        res_bytes = sum(
            tensor_nbytes(self.resident_k[l]) + tensor_nbytes(self.resident_v[l])
            for l in range(self.shallow_layers, self.num_layers)
        )
        dir_bytes = sum(
            tensor_nbytes(self.b_min[l]) + tensor_nbytes(self.b_max[l])
            for l in range(self.shallow_layers, self.num_layers)
        )
        cpu_bytes = sum(
            tensor_nbytes(self.cpu_shelf_k[l]) + tensor_nbytes(self.cpu_shelf_v[l])
            for l in range(self.shallow_layers, self.num_layers)
        )
        live_bytes = shallow_vis_bytes + res_bytes + dir_bytes
        mib = 1024.0 * 1024.0
        return {
            "full_visual_kv_mb": full_bytes / mib,
            "live_visual_kv_mb": live_bytes / mib,
            "cpu_shelf_mb": cpu_bytes / mib,
            "gpu_directory_mb": dir_bytes / mib,
            "eta_gpu_measured": live_bytes / float(max(1, full_bytes)),
            "eta_gpu_theoretical": self.target_eta_gpu,
        }

    def get_extra_diagnostics(self) -> dict[str, Any]:
        tot_lookups = self.page_hits + self.page_misses
        miss_rate = 100.0 * float(self.page_misses) / float(max(1, tot_lookups))
        mib = 1024.0 * 1024.0
        backend = (
            detect_attn_backend_name(
                self.adapter.device, self.adapter.dtype, has_past_mask=self._used_masked_sdpa
            )
            if self.adapter is not None
            else "sdpa"
        )
        return {
            "attn_backend": backend,
            "implementation_tag": self.implementation_tag,
            "page_hits": self.page_hits,
            "page_misses": self.page_misses,
            "page_miss_rate_pct": round(miss_rate, 2),
            "unique_pages_transferred": self.page_misses,
            "pcie_transfer_count": self.total_pcie_transfers,
            "pcie_total_mb": self.total_pcie_bytes / mib,
            "total_routing_ms": self.total_routing_ms,
            "total_h2d_ms": self.total_h2d_ms,
        }


class ReKVPolicy(VisualMemoryPolicy):
    """ReKV (ICLR 2025) internal retrieval baseline adapted to single/multi-image multi-turn VQA.

    Stores full visual KVs in pinned CPU RAM partitioned into coarse blocks (default: 4 coarse
    sub-frame blocks per image) represented by a single mean Key vector per block; retrieves
    Top-r blocks independently at each layer via cosine similarity with the mean Query vector.
    Uses `DeferredCudaEventLog` (zero intra-layer syncs) and `LayerDecodeWorkspace` (zero decode cat).
    """

    implementation_tag: str = "Same-Backbone PyTorch (ReKV ICLR'25)"

    def __init__(
        self,
        target_eta_gpu: float = 0.2546,
        blocks_per_image: int = 4,
        name: str = "ReKV (ICLR'25, Mean-Key)",
    ) -> None:
        super().__init__()
        self.target_eta_gpu = target_eta_gpu
        self.blocks_per_image = max(1, blocks_per_image)
        self.name = name
        self.batch_size = 1
        self.num_layers = 0
        self.prefix_text_k: list[Optional[torch.Tensor]] = []
        self.prefix_text_v: list[Optional[torch.Tensor]] = []
        self.text_k: list[Optional[torch.Tensor]] = []
        self.text_v: list[Optional[torch.Tensor]] = []
        self.cpu_vis_k: list[Optional[torch.Tensor]] = []
        self.cpu_vis_v: list[Optional[torch.Tensor]] = []
        self.block_mean_keys: list[list[torch.Tensor]] = []
        self.block_ranges: list[tuple[int, int]] = []
        self.active_vis_k: list[Optional[torch.Tensor]] = []
        self.active_vis_v: list[Optional[torch.Tensor]] = []
        self.active_tok_indices_cpu: list[Optional[torch.Tensor]] = []
        self.staging: Optional[PinnedStagingBuffer] = None
        self.decode_ws: Optional[LayerDecodeWorkspace] = None
        self.event_log: Optional[DeferredCudaEventLog] = None
        self.total_pcie_bytes: int = 0
        self.total_pcie_transfers: int = 0
        self.total_routing_ms: float = 0.0
        self.total_h2d_ms: float = 0.0

    def reset(self, adapter: BackboneAdapter, batch_size: int = 1) -> None:
        self.adapter = adapter
        self.batch_size = batch_size
        self.total_visual_tokens = 0
        self.image_grids = []
        L = adapter.meta.num_layers
        self.num_layers = L
        self.prefix_text_k = [None] * L
        self.prefix_text_v = [None] * L
        self.text_k = [None] * L
        self.text_v = [None] * L
        self.cpu_vis_k = [None] * L
        self.cpu_vis_v = [None] * L
        self.block_mean_keys = [[] for _ in range(L)]
        self.block_ranges = []
        self.active_vis_k = [None] * L
        self.active_vis_v = [None] * L
        self.active_tok_indices_cpu = [None] * L
        self.staging = PinnedStagingBuffer(
            batch_size=batch_size,
            num_kv_heads=adapter.meta.num_kv_heads,
            max_tokens=256,
            head_dim=adapter.meta.head_dim,
            dtype=adapter.dtype,
            num_slots=1,
        )
        self.decode_ws = LayerDecodeWorkspace(num_layers=L, grow_chunk=128)
        self.event_log = DeferredCudaEventLog(device=adapter.device)
        self.total_pcie_bytes = 0
        self.total_pcie_transfers = 0
        self.total_routing_ms = 0.0
        self.total_h2d_ms = 0.0

    def on_turn_start(self, turn_idx: int, image_pils: Optional[list[Any]] = None) -> None:
        super().on_turn_start(turn_idx, image_pils=image_pils)
        self._commit_decode_workspace()

    def on_turn_end(self) -> None:
        self._commit_decode_workspace()
        if self.event_log is not None:
            totals = self.event_log.flush(synchronize_if_needed=False)
            r_ms = float(totals.get("routing", 0.0))
            h_ms = float(totals.get("h2d", 0.0))
            self.total_routing_ms += r_ms
            self.total_h2d_ms += h_ms
            self.last_routing_ms += r_ms
            self.last_h2d_ms += h_ms

    def _commit_decode_workspace(self) -> None:
        if self.decode_ws is not None:
            self.decode_ws.commit_turn(
                commit_layer_fn=lambda l, nk, nv: self._append_text_l(l, nk, nv),
                batch_size=self.batch_size,
            )

    def _register_image_blocks(self, n_new: int) -> None:
        offset = self.block_ranges[-1][1] if self.block_ranges else 0
        n_blk = min(self.blocks_per_image, max(1, n_new))
        step = int(math.ceil(n_new / float(n_blk)))
        for b in range(n_blk):
            s = offset + b * step
            e = min(offset + n_new, s + step)
            if s < e:
                self.block_ranges.append((s, e))

    def _get_past(self, layer_idx: int) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        k_parts = [
            t
            for t in (self.prefix_text_k[layer_idx], self.active_vis_k[layer_idx], self.text_k[layer_idx])
            if t is not None
        ]
        v_parts = [
            t
            for t in (self.prefix_text_v[layer_idx], self.active_vis_v[layer_idx], self.text_v[layer_idx])
            if t is not None
        ]
        if not k_parts:
            return None, None
        if len(k_parts) == 1:
            return k_parts[0], v_parts[0]
        return torch.cat(k_parts, dim=2), torch.cat(v_parts, dim=2)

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
        assert self.adapter is not None and self.staging is not None
        assert self.decode_ws is not None and self.event_log is not None

        if phase == "image_prefix":
            past_k, past_v = self._get_past(layer_idx)
            past_len = 0 if past_k is None else int(past_k.shape[2])
            k_all = k_post if past_k is None else torch.cat([past_k, k_post], dim=2)
            v_all = v if past_v is None else torch.cat([past_v, v], dim=2)
            out = sdpa_or_flash_attention(q_post, k_all, v_all, scaling=scaling, past_len=past_len)

            if vis_span is not None:
                s, e = vis_span
                if s > 0:
                    self._append_text_l(layer_idx, k_post[:, :, :s, :], v[:, :, :s, :], is_pre_image=True)
                vk = k_post[:, :, s:e, :]
                vv = v[:, :, s:e, :]
                n_new = e - s
                if layer_idx == 0:
                    self._register_image_blocks(n_new)
                ck = allocate_cpu_tensor(tuple(vk.shape), vk.dtype, pin_if_cuda=True)
                cv = allocate_cpu_tensor(tuple(vv.shape), vv.dtype, pin_if_cuda=True)
                ck.copy_(vk)
                cv.copy_(vv)
                if self.cpu_vis_k[layer_idx] is None:
                    self.cpu_vis_k[layer_idx] = ck
                    self.cpu_vis_v[layer_idx] = cv
                else:
                    self.cpu_vis_k[layer_idx] = torch.cat([self.cpu_vis_k[layer_idx], ck], dim=2)
                    self.cpu_vis_v[layer_idx] = torch.cat([self.cpu_vis_v[layer_idx], cv], dim=2)

                n_blk_new = min(self.blocks_per_image, max(1, n_new))
                step = int(math.ceil(n_new / float(n_blk_new)))
                for b in range(n_blk_new):
                    bs = b * step
                    be = min(n_new, bs + step)
                    if bs < be:
                        mean_k = vk[:, :, bs:be, :].float().mean(dim=2)
                        self.block_mean_keys[layer_idx].append(mean_k)
                if e < k_post.shape[2]:
                    self._append_text_l(layer_idx, k_post[:, :, e:, :], v[:, :, e:, :])
            else:
                self._append_text_l(layer_idx, k_post, v)
            return out

        if phase == "decode":
            k_all, v_all, past_len = self.decode_ws.step(
                layer_idx=layer_idx,
                get_base_kv_fn=self._get_past,
                k_new=k_post,
                v_new=v,
            )
            return sdpa_or_flash_attention(q_post, k_all, v_all, scaling=scaling, past_len=past_len)

        if phase == "query_prefill" and self.cpu_vis_k[layer_idx] is not None and self.block_ranges:
            with self.event_log.record_span("routing"):
                q_sel = q_post
                if query_mask is not None:
                    if query_mask.dtype == torch.long:
                        q_idx = query_mask.to(q_post.device) if query_mask.device != q_post.device else query_mask
                        q_sel = torch.index_select(q_post, dim=2, index=q_idx)
                    elif bool(query_mask.any().item()):
                        q_idx = torch.nonzero(query_mask, as_tuple=False).squeeze(-1).to(q_post.device)
                        q_sel = torch.index_select(q_post, dim=2, index=q_idx)
                bsz, h_q, _, dim = q_sel.shape
                h_kv = self.adapter.meta.num_kv_heads
                q_mean = q_sel.float().view(bsz, h_kv, h_q // h_kv, -1, dim).mean(dim=(2, 3))
                q_flat = F.normalize(q_mean.reshape(bsz, -1), dim=-1)
                blk_mat = torch.stack(self.block_mean_keys[layer_idx], dim=1)
                blk_flat = F.normalize(blk_mat.reshape(bsz, len(self.block_ranges), -1), dim=-1)
                sims = torch.einsum("bd,bnd->bn", q_flat, blk_flat)[0]
                n_blk_total = len(self.block_ranges)
                k_blk = max(1, min(n_blk_total, int(round(n_blk_total * self.target_eta_gpu))))
                top_blks_gpu = torch.topk(sims, k=k_blk, largest=True, sorted=False).indices
                top_blks_gpu, _ = torch.sort(top_blks_gpu)

            top_blks_cpu = top_blks_gpu.detach().to("cpu", dtype=torch.long)
            max_tok = max(1, int(round(self.total_visual_tokens * self.target_eta_gpu)))
            chunks = [
                torch.arange(self.block_ranges[int(b_t)][0], self.block_ranges[int(b_t)][1], dtype=torch.long)
                for b_t in top_blks_cpu
            ]
            idx_cpu = torch.cat(chunks, dim=0)[:max_tok] if chunks else torch.empty((0,), dtype=torch.long)
            self.active_tok_indices_cpu[layer_idx] = idx_cpu

            with self.event_log.record_span("h2d"):
                gk, gv = self.staging.gather_to_device(
                    shelf_k=self.cpu_vis_k[layer_idx],
                    shelf_v=self.cpu_vis_v[layer_idx],
                    token_indices_cpu=idx_cpu,
                    target_device=self.adapter.device,
                )
            n_bytes = 2 * tensor_nbytes(gk)
            self.total_pcie_bytes += n_bytes
            self.total_pcie_transfers += 1
            self.last_pcie_bytes += n_bytes
            self.last_pcie_transfer_count += 1
            self.last_unique_pages += k_blk
            self.active_vis_k[layer_idx] = gk
            self.active_vis_v[layer_idx] = gv

        past_k, past_v = self._get_past(layer_idx)
        past_len = 0 if past_k is None else int(past_k.shape[2])
        k_all = k_post if past_k is None else torch.cat([past_k, k_post], dim=2)
        v_all = v if past_v is None else torch.cat([past_v, v], dim=2)
        out = sdpa_or_flash_attention(q_post, k_all, v_all, scaling=scaling, past_len=past_len)
        self._append_text_l(layer_idx, k_post, v)
        return out

    def _append_text_l(
        self, layer_idx: int, k: torch.Tensor, v: torch.Tensor, is_pre_image: bool = False
    ) -> None:
        if is_pre_image and self.cpu_vis_k[layer_idx] is None and self.text_k[layer_idx] is None:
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

    def get_turn_active_visual_mask(self) -> torch.Tensor:
        n_v = self.total_visual_tokens
        if n_v == 0:
            return torch.zeros((0,), dtype=torch.float32)
        active_idxs = [idx for idx in self.active_tok_indices_cpu if idx is not None and idx.numel() > 0]
        if not active_idxs:
            return torch.zeros((n_v,), dtype=torch.float32)
        mask = torch.zeros((n_v,), dtype=torch.float32)
        w = 1.0 / float(len(active_idxs))
        for idx in active_idxs:
            valid = idx[idx < n_v]
            if valid.numel() > 0:
                mask.index_add_(0, valid, torch.full((valid.numel(),), w))
        return mask.clamp(0.0, 1.0)

    def get_memory_stats(self) -> dict[str, float]:
        if self.adapter is None or self.total_visual_tokens == 0:
            return {
                "full_visual_kv_mb": 0.0,
                "live_visual_kv_mb": 0.0,
                "cpu_shelf_mb": 0.0,
                "gpu_directory_mb": 0.0,
                "eta_gpu_measured": 0.0,
                "eta_gpu_theoretical": 0.0,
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
        live_bytes = sum(
            tensor_nbytes(self.active_vis_k[l]) + tensor_nbytes(self.active_vis_v[l])
            for l in range(self.num_layers)
        )
        dir_bytes = sum(
            sum(tensor_nbytes(t) for t in self.block_mean_keys[l]) for l in range(self.num_layers)
        )
        cpu_bytes = sum(
            tensor_nbytes(self.cpu_vis_k[l]) + tensor_nbytes(self.cpu_vis_v[l])
            for l in range(self.num_layers)
        )
        mib = 1024.0 * 1024.0
        return {
            "full_visual_kv_mb": full_bytes / mib,
            "live_visual_kv_mb": (live_bytes + dir_bytes) / mib,
            "cpu_shelf_mb": cpu_bytes / mib,
            "gpu_directory_mb": dir_bytes / mib,
            "eta_gpu_measured": (live_bytes + dir_bytes) / float(max(1, full_bytes)),
            "eta_gpu_theoretical": self.target_eta_gpu,
        }

    def get_extra_diagnostics(self) -> dict[str, Any]:
        d = super().get_extra_diagnostics()
        mib = 1024.0 * 1024.0
        d.update(
            {
                "pcie_total_mb": self.total_pcie_bytes / mib,
                "pcie_transfer_count": self.total_pcie_transfers,
                "total_routing_ms": self.total_routing_ms,
                "total_h2d_ms": self.total_h2d_ms,
            }
        )
        return d


def _rank_norm(x: torch.Tensor) -> torch.Tensor:
    """Rank-normalize a 1D tensor cleanly into [0, 1] (PersistRoute Eq. 2-4)."""
    n = int(x.numel())
    if n <= 1:
        return torch.ones_like(x, dtype=torch.float32)
    order = torch.argsort(x.float(), stable=True)
    ranks = torch.empty((n,), dtype=torch.float32, device=x.device)
    ranks[order] = torch.linspace(0.0, 1.0, steps=n, device=x.device)
    return ranks


def compute_smprune_indices(
    vis_embeds: torch.Tensor,
    grid_h: int,
    grid_w: int,
    keep_ratio: float = 0.50,
    alpha: float = 0.7,
    region_grid: int = 6,
    global_k: int = 5,
    weights: tuple[float, float, float] = (0.5, 0.2, 0.3),
    tau: float = 0.5,
) -> torch.Tensor:
    """Exact PersistRoute Stage I: SMPrune (Appendix A.1.1 Eqs. 10-16)."""
    x = vis_embeds.detach().float().cpu()
    n_v = int(x.shape[0])
    m_keep = max(1, min(n_v, int(round(n_v * keep_ratio))))
    if m_keep >= n_v:
        return torch.arange(n_v, dtype=torch.long)

    salience = torch.linalg.norm(x, dim=-1)
    global_rn = _rank_norm(salience)

    region_rn = torch.zeros_like(global_rn)
    r_cells = min(region_grid, max(1, grid_h))
    c_cells = min(region_grid, max(1, grid_w))
    for rr in range(r_cells):
        h0 = int(round(rr * grid_h / r_cells))
        h1 = max(h0 + 1, int(round((rr + 1) * grid_h / r_cells)))
        for cc in range(c_cells):
            w0 = int(round(cc * grid_w / c_cells))
            w1 = max(w0 + 1, int(round((cc + 1) * grid_w / c_cells)))
            cell_ids = [h * grid_w + w for h in range(h0, h1) for w in range(w0, w1) if h * grid_w + w < n_v]
            if cell_ids:
                idx_t = torch.tensor(cell_ids, dtype=torch.long)
                region_rn[idx_t] = _rank_norm(salience[idx_t])

    p_s = _rank_norm(alpha * global_rn + (1.0 - alpha) * region_rn)

    x_norm = F.normalize(x, dim=-1)
    sim_mat = x_norm @ x_norm.t()

    local_max = torch.full((n_v,), -1.0, dtype=torch.float32)
    for idx in range(n_v):
        r, c = divmod(idx, grid_w)
        nbrs = []
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                nr, nc = r + dr, c + dc
                if 0 <= nr < grid_h and 0 <= nc < grid_w:
                    n_idx = nr * grid_w + nc
                    if n_idx < n_v:
                        nbrs.append(n_idx)
        if nbrs:
            local_max[idx] = sim_mat[idx, nbrs].max()
        else:
            local_max[idx] = 0.0
    p_r = _rank_norm(1.0 - local_max)

    k_nn = min(global_k, max(1, n_v - 1))
    sim_no_self = sim_mat.clone()
    sim_no_self.fill_diagonal_(-2.0)
    top_global = torch.topk(sim_no_self, k=k_nn, dim=-1, largest=True).values.mean(dim=-1)
    p_f = _rank_norm(1.0 - top_global)

    w_s, w_r, w_f = weights
    stacked = torch.stack([w_s * p_s / tau, w_r * p_r / tau, w_f * p_f / tau], dim=0)
    fused = tau * torch.logsumexp(stacked, dim=0)
    top_m = torch.topk(fused, k=m_keep, largest=True, sorted=False).indices
    top_m, _ = torch.sort(top_m)
    return top_m


class PersistRoutePolicy(VisualMemoryPolicy):
    """PersistRoute (ICLR 2027 submission #20203): SMPrune (M/N) + 4-group DQVR (K/N).

    Upgraded with `DeferredCudaEventLog` and `LayerDecodeWorkspace` (zero intra-layer syncs).
    """

    implementation_tag: str = "Same-Backbone PyTorch (PersistRoute Mechanism Control)"

    def __init__(
        self,
        persistent_ratio: float = 0.50,
        routed_ratio: float = 0.10,
        num_layer_groups: int = 4,
        name: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.persistent_ratio = persistent_ratio
        self.routed_ratio = min(routed_ratio, persistent_ratio)
        self.num_layer_groups = num_layer_groups
        self.name = name or f"PersistRoute (M/N={int(round(persistent_ratio*100))}%, K/N={int(round(self.routed_ratio*100))}%)"
        self.batch_size = 1
        self.num_layers = 0
        self.layer_groups: list[list[int]] = []
        self.entry_to_group: dict[int, int] = {}
        self.layer_to_group: dict[int, int] = {}

        self.persist_k: list[Optional[torch.Tensor]] = []
        self.persist_v: list[Optional[torch.Tensor]] = []
        self.active_vis_k: list[Optional[torch.Tensor]] = []
        self.active_vis_v: list[Optional[torch.Tensor]] = []
        self.prefix_text_k: list[Optional[torch.Tensor]] = []
        self.prefix_text_v: list[Optional[torch.Tensor]] = []
        self.text_k: list[Optional[torch.Tensor]] = []
        self.text_v: list[Optional[torch.Tensor]] = []
        self.decode_ws: Optional[LayerDecodeWorkspace] = None
        self.event_log: Optional[DeferredCudaEventLog] = None

        self._pending_smprune_idx: Optional[torch.Tensor] = None
        self._retained_masks: list[torch.Tensor] = []
        self._persist_global_indices: list[torch.Tensor] = []
        self._last_group_u_t: dict[int, torch.Tensor] = {}
        self.total_routing_ms: float = 0.0

    def reset(self, adapter: BackboneAdapter, batch_size: int = 1) -> None:
        self.adapter = adapter
        self.batch_size = batch_size
        self.total_visual_tokens = 0
        self.image_grids = []
        L = adapter.meta.num_layers
        self.num_layers = L
        g = min(self.num_layer_groups, max(1, L))
        base, extra = divmod(L, g)
        self.layer_groups = []
        cur = 0
        for idx in range(g):
            sz = base + (1 if idx < extra else 0)
            self.layer_groups.append(list(range(cur, cur + sz)))
            cur += sz
        self.entry_to_group = {grp[0]: gi for gi, grp in enumerate(self.layer_groups)}
        self.layer_to_group = {l: gi for gi, grp in enumerate(self.layer_groups) for l in grp}

        self.persist_k = [None] * L
        self.persist_v = [None] * L
        self.active_vis_k = [None] * L
        self.active_vis_v = [None] * L
        self.prefix_text_k = [None] * L
        self.prefix_text_v = [None] * L
        self.text_k = [None] * L
        self.text_v = [None] * L
        self.decode_ws = LayerDecodeWorkspace(num_layers=L, grow_chunk=128)
        self.event_log = DeferredCudaEventLog(device=adapter.device)
        self._pending_smprune_idx = None
        self._retained_masks = []
        self._persist_global_indices = []
        self._last_group_u_t = {}
        self.total_routing_ms = 0.0

    def on_turn_start(self, turn_idx: int, image_pils: Optional[list[Any]] = None) -> None:
        super().on_turn_start(turn_idx, image_pils=image_pils)
        self._commit_decode_workspace()
        self._last_group_u_t.clear()

    def on_turn_end(self) -> None:
        self._commit_decode_workspace()
        if self.event_log is not None:
            totals = self.event_log.flush(synchronize_if_needed=False)
            r_ms = float(totals.get("routing", 0.0))
            self.total_routing_ms += r_ms
            self.last_routing_ms += r_ms

    def _commit_decode_workspace(self) -> None:
        if self.decode_ws is not None:
            self.decode_ws.commit_turn(
                commit_layer_fn=lambda l, nk, nv: self._append_text_l(l, nk, nv),
                batch_size=self.batch_size,
            )

    def prepare_image_metadata(
        self,
        grid_h: int,
        grid_w: int,
        vis_pos_ids_3d: torch.Tensor,
        vis_embeds: Optional[torch.Tensor] = None,
        image_pil: Optional[Any] = None,
    ) -> None:
        base_off = self.total_visual_tokens
        super().prepare_image_metadata(grid_h, grid_w, vis_pos_ids_3d, vis_embeds, image_pil)
        n_v = grid_h * grid_w
        if vis_embeds is None:
            vis_embeds = torch.randn((n_v, 16))
        keep_idx = compute_smprune_indices(
            vis_embeds=vis_embeds,
            grid_h=grid_h,
            grid_w=grid_w,
            keep_ratio=self.persistent_ratio,
        )
        self._pending_smprune_idx = keep_idx
        self._persist_global_indices.append(keep_idx + base_off)
        mask = torch.zeros((n_v,), dtype=torch.float32)
        mask[keep_idx] = 1.0
        self._retained_masks.append(mask)

    def commit_image_metadata(self) -> None:
        self._pending_smprune_idx = None

    def _append_text_l(
        self, layer_idx: int, k: torch.Tensor, v: torch.Tensor, is_pre_image: bool = False
    ) -> None:
        if is_pre_image and self.persist_k[layer_idx] is None and self.text_k[layer_idx] is None:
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

    def _get_active_past(self, layer_idx: int) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        k_parts = [
            t
            for t in (self.prefix_text_k[layer_idx], self.active_vis_k[layer_idx], self.text_k[layer_idx])
            if t is not None
        ]
        v_parts = [
            t
            for t in (self.prefix_text_v[layer_idx], self.active_vis_v[layer_idx], self.text_v[layer_idx])
            if t is not None
        ]
        if not k_parts:
            return None, None
        if len(k_parts) == 1:
            return k_parts[0], v_parts[0]
        return torch.cat(k_parts, dim=2), torch.cat(v_parts, dim=2)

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
        assert self.adapter is not None and self.decode_ws is not None and self.event_log is not None

        if phase == "image_prefix":
            k_parts = [t for t in (self.prefix_text_k[layer_idx], self.persist_k[layer_idx], self.text_k[layer_idx]) if t is not None]
            v_parts = [t for t in (self.prefix_text_v[layer_idx], self.persist_v[layer_idx], self.text_v[layer_idx]) if t is not None]
            past_k = torch.cat(k_parts, dim=2) if k_parts else None
            past_v = torch.cat(v_parts, dim=2) if v_parts else None
            past_len = 0 if past_k is None else int(past_k.shape[2])
            k_all = k_post if past_k is None else torch.cat([past_k, k_post], dim=2)
            v_all = v if past_v is None else torch.cat([past_v, v], dim=2)
            out = sdpa_or_flash_attention(q_post, k_all, v_all, scaling=scaling, past_len=past_len)

            if vis_span is not None:
                s, e = vis_span
                if s > 0:
                    self._append_text_l(layer_idx, k_post[:, :, :s, :], v[:, :, :s, :], is_pre_image=True)
                vk = k_post[:, :, s:e, :]
                vv = v[:, :, s:e, :]
                if self._pending_smprune_idx is not None:
                    idx_dev = self._pending_smprune_idx.to(device=vk.device)
                    vk = torch.index_select(vk, dim=2, index=idx_dev)
                    vv = torch.index_select(vv, dim=2, index=idx_dev)
                if self.persist_k[layer_idx] is None:
                    self.persist_k[layer_idx] = vk
                    self.persist_v[layer_idx] = vv
                else:
                    self.persist_k[layer_idx] = torch.cat([self.persist_k[layer_idx], vk], dim=2)
                    self.persist_v[layer_idx] = torch.cat([self.persist_v[layer_idx], vv], dim=2)
                if e < k_post.shape[2]:
                    self._append_text_l(layer_idx, k_post[:, :, e:, :], v[:, :, e:, :])
            else:
                self._append_text_l(layer_idx, k_post, v)
            return out

        if phase == "decode":
            k_all, v_all, past_len = self.decode_ws.step(
                layer_idx=layer_idx,
                get_base_kv_fn=self._get_active_past,
                k_new=k_post,
                v_new=v,
            )
            return sdpa_or_flash_attention(q_post, k_all, v_all, scaling=scaling, past_len=past_len)

        if phase == "query_prefill" and layer_idx in self.entry_to_group and self.persist_k[layer_idx] is not None:
            g_idx = self.entry_to_group[layer_idx]
            grp_layers = self.layer_groups[g_idx]
            with self.event_log.record_span("routing"):
                kv_pers = self.persist_k[layer_idx]
                assert kv_pers is not None
                m_total = int(kv_pers.shape[2])
                k_target = max(1, min(m_total, int(round(self.total_visual_tokens * self.routed_ratio))))
                q_sel = q_post
                if query_mask is not None:
                    if query_mask.dtype == torch.long:
                        q_idx = query_mask.to(q_post.device) if query_mask.device != q_post.device else query_mask
                        q_sel = torch.index_select(q_post, dim=2, index=q_idx)
                    elif bool(query_mask.any().item()):
                        q_idx = torch.nonzero(query_mask, as_tuple=False).squeeze(-1).to(q_post.device)
                        q_sel = torch.index_select(q_post, dim=2, index=q_idx)
                bsz, h_q, q_len, dim = q_sel.shape
                h_kv = kv_pers.shape[1]
                g_gqa = h_q // h_kv
                q_f = q_sel.float().view(bsz, h_kv, g_gqa, q_len, dim)
                logits = torch.einsum("bhgqd,bhmd->bhgqm", q_f, kv_pers.float()) * float(scaling)
                probs = torch.softmax(logits, dim=-1)
                scores_m = probs.mean(dim=(0, 1, 2, 3))
                u_t = torch.topk(scores_m, k=k_target, largest=True, sorted=False).indices
                u_t, _ = torch.sort(u_t)
                self._last_group_u_t[g_idx] = u_t.detach()
                for l in grp_layers:
                    if self.persist_k[l] is not None and self.persist_v[l] is not None:
                        self.active_vis_k[l] = torch.index_select(self.persist_k[l], dim=2, index=u_t)
                        self.active_vis_v[l] = torch.index_select(self.persist_v[l], dim=2, index=u_t)

        past_k, past_v = self._get_active_past(layer_idx)
        past_len = 0 if past_k is None else int(past_k.shape[2])
        k_all = k_post if past_k is None else torch.cat([past_k, k_post], dim=2)
        v_all = v if past_v is None else torch.cat([past_v, v], dim=2)
        out = sdpa_or_flash_attention(q_post, k_all, v_all, scaling=scaling, past_len=past_len)
        self._append_text_l(layer_idx, k_post, v)
        return out

    def get_memory_stats(self) -> dict[str, float]:
        if self.adapter is None or self.total_visual_tokens == 0:
            return {
                "full_visual_kv_mb": 0.0,
                "live_visual_kv_mb": 0.0,
                "cpu_shelf_mb": 0.0,
                "gpu_directory_mb": 0.0,
                "eta_gpu_measured": 0.0,
                "eta_gpu_theoretical": self.persistent_ratio,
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
        persist_bytes = sum(
            tensor_nbytes(self.persist_k[l]) + tensor_nbytes(self.persist_v[l])
            for l in range(self.num_layers)
        )
        active_bytes = sum(
            tensor_nbytes(self.active_vis_k[l]) + tensor_nbytes(self.active_vis_v[l])
            for l in range(self.num_layers)
        )
        live_bytes = persist_bytes + active_bytes
        mib = 1024.0 * 1024.0
        return {
            "full_visual_kv_mb": full_bytes / mib,
            "live_visual_kv_mb": live_bytes / mib,
            "cpu_shelf_mb": 0.0,
            "gpu_directory_mb": 0.0,
            "eta_gpu_measured": live_bytes / float(max(1, full_bytes)),
            "eta_gpu_theoretical": min(1.0, self.persistent_ratio + self.routed_ratio),
        }

    def get_retained_visual_mask(self) -> torch.Tensor:
        if not self._retained_masks:
            return super().get_retained_visual_mask()
        return torch.cat(self._retained_masks, dim=0)

    def get_turn_active_visual_mask(self) -> torch.Tensor:
        n_v = self.total_visual_tokens
        if n_v == 0 or not self._persist_global_indices or not self._last_group_u_t:
            return self.get_retained_visual_mask()
        pers_global = torch.cat(self._persist_global_indices, dim=0)
        mask = torch.zeros((n_v,), dtype=torch.float32)
        w = 1.0 / float(max(1, len(self._last_group_u_t)))
        for u_t_dev in self._last_group_u_t.values():
            u_t = u_t_dev.detach().cpu()
            valid = u_t[u_t < pers_global.numel()]
            if valid.numel() > 0:
                g_ids = pers_global[valid]
                g_ids = g_ids[g_ids < n_v]
                if g_ids.numel() > 0:
                    mask.index_add_(0, g_ids, torch.full((g_ids.numel(),), w))
        return mask.clamp(0.0, 1.0)
