"""Chapter 3 Proposed Method Policy: SpatialShelf-Ch3.

Implements:
- Write-Once Layer-Streaming Offload (`image_prefix` phase) with causal archive visibility switch
- Shallow protection (L0=2 for Qwen2.5-VL, L0=4 for Qwen3-VL DeepStack)
- GPU-resident 2D uniform spatial anchors
- Recursive 2D KD-P + Morton zero-pad paged CPU visual shelf with dynamic multi-image append
- Pre-RoPE [m, M] directory + Page-Centroid Inverse M-RoPE query calibration + GQA per-KV-head routing
- Pre-allocated contiguous decode workspace (zero per-step `torch.cat`) & deferred CUDA Event timing
"""
from __future__ import annotations

from typing import Any, Optional

import torch

from vlm_shelf.baselines.base import VisualMemoryPolicy
from vlm_shelf.config import SpatialShelfConfig
from vlm_shelf.engine.backbone_adapter import BackboneAdapter, sdpa_or_flash_attention
from vlm_shelf.env_utils import detect_attn_backend_name
from vlm_shelf.shelf_cache import SpatialShelfMemory


class SpatialShelfCh3Policy(VisualMemoryPolicy):
    """Our proposed Chapter 3 reversible 2D spatial-paged visual memory policy."""

    implementation_tag: str = "Proposed (SpatialShelf-Ch3)"

    def __init__(
        self,
        config: SpatialShelfConfig,
        name: str = "Ours (SpatialShelf-Ch3)",
        extra_metadata: Optional[dict[str, Any]] = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.name = name
        self.extra_metadata = dict(extra_metadata or {})
        self.memory: Optional[SpatialShelfMemory] = None

    def reset(self, adapter: BackboneAdapter, batch_size: int = 1) -> None:
        self.adapter = adapter
        self.total_visual_tokens = 0
        self.image_grids = []
        self.memory = SpatialShelfMemory(
            num_layers=adapter.meta.num_layers,
            num_kv_heads=adapter.meta.num_kv_heads,
            num_q_heads=adapter.meta.num_q_heads,
            head_dim=adapter.meta.head_dim,
            dtype=adapter.dtype,
            device=adapter.device,
            config=self.config,
            is_qwen3_vl=adapter.meta.is_qwen3_vl,
            batch_size=batch_size,
        )

    def on_turn_start(self, turn_idx: int, image_pils: Optional[list[Any]] = None) -> None:
        super().on_turn_start(turn_idx, image_pils=image_pils)
        if self.memory is not None:
            self.memory.clear_active_routed_for_new_turn()

    def on_turn_end(self) -> None:
        if self.memory is not None:
            self.memory.commit_decode_workspace()
            r_ms, h_ms = self.memory.flush_event_timings()
            self.last_routing_ms += r_ms
            self.last_h2d_ms += h_ms

    def run_untimed_turn_diagnostics(self) -> None:
        if self.memory is not None:
            self.memory.run_pending_oracle_checks()

    def prepare_image_metadata(
        self,
        grid_h: int,
        grid_w: int,
        vis_pos_ids_3d: torch.Tensor,
        vis_embeds: Optional[torch.Tensor] = None,
        image_pil: Optional[Any] = None,
    ) -> None:
        super().prepare_image_metadata(grid_h, grid_w, vis_pos_ids_3d, vis_embeds, image_pil)
        assert self.memory is not None and self.adapter is not None
        self.memory.prepare_new_image(
            grid_h=grid_h,
            grid_w=grid_w,
            vis_pos_ids_3d=vis_pos_ids_3d,
            rotary_emb=self.adapter.rotary_emb,
        )

    def commit_image_metadata(self) -> None:
        if self.memory is not None:
            self.memory.commit_pending_image()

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
        assert self.memory is not None
        mem = self.memory
        prev_pcie = mem.diagnostics.pcie_bytes_transferred
        prev_pages = mem.diagnostics.unique_pages_transferred
        prev_cnt = mem.diagnostics.pcie_transfer_count

        if phase == "image_prefix":
            if (
                self.config.archive_visibility_mode == "full_visible_recall"
                and len(mem.image_layouts) > 0
            ):
                past_k, past_v = mem.get_full_archive_kv_for_layer(layer_idx)
            else:
                past_k, past_v = mem.get_active_kv(layer_idx)

            if past_k is not None and past_v is not None:
                past_len = int(past_k.shape[2])
                k_all = torch.cat([past_k, k_post], dim=2)
                v_all = torch.cat([past_v, v], dim=2)
            else:
                past_len = 0
                k_all, v_all = k_post, v

            attn_out = sdpa_or_flash_attention(q_post, k_all, v_all, scaling=scaling, past_len=past_len)

            if vis_span is not None:
                s, e = vis_span
                if s > 0:
                    mem.append_text_kv(
                        layer_idx, k_post[:, :, :s, :], v[:, :, :s, :], is_pre_image=True
                    )
                mem.ingest_image_layer_kv(
                    layer_idx=layer_idx,
                    k_pre_vis=k_pre[:, :, s:e, :],
                    k_post_vis=k_post[:, :, s:e, :],
                    v_vis=v[:, :, s:e, :],
                )
                if e < k_post.shape[2]:
                    mem.append_text_kv(layer_idx, k_post[:, :, e:, :], v[:, :, e:, :])
            else:
                mem.append_text_kv(layer_idx, k_post, v)
            return attn_out

        elif phase == "query_prefill":
            if layer_idx >= mem.shallow_layers:
                if layer_idx in mem.entry_to_group_idx:
                    k_q = int(self.config.routing_last_k_queries)
                    if k_q > 0:
                        k_eff = min(int(q_post.shape[2]), k_q)
                        q_post_sel = q_post[:, :, -k_eff:, :]
                        q_pre_sel = q_pre[:, :, -k_eff:, :]
                    elif query_mask is not None:
                        if query_mask.dtype == torch.long:
                            q_idx = query_mask.to(q_post.device) if query_mask.device != q_post.device else query_mask
                            q_post_sel = torch.index_select(q_post, dim=2, index=q_idx)
                            q_pre_sel = torch.index_select(q_pre, dim=2, index=q_idx)
                        elif bool(query_mask.any().item()):
                            q_idx = torch.nonzero(query_mask, as_tuple=False).squeeze(-1).to(q_post.device)
                            q_post_sel = torch.index_select(q_post, dim=2, index=q_idx)
                            q_pre_sel = torch.index_select(q_pre, dim=2, index=q_idx)
                        else:
                            q_post_sel = q_post
                            q_pre_sel = q_pre
                    else:
                        q_post_sel = q_post
                        q_pre_sel = q_pre
                    mem.route_group_at_entry(layer_idx, q_tilde=q_post_sel, q_pre=q_pre_sel)
                else:
                    mem.ensure_layer_routed_ready(layer_idx)

            full_pk, full_pv = mem.pop_same_turn_full_prefill_kv(layer_idx)
            if full_pk is not None and full_pv is not None:
                past_k, past_v = full_pk, full_pv
                past_vm = None
            else:
                past_k, past_v = mem.get_active_kv(layer_idx)
                past_vm = mem.get_active_past_valid_mask(layer_idx)
            if past_k is not None and past_v is not None:
                past_len = int(past_k.shape[2])
                k_all = torch.cat([past_k, k_post], dim=2)
                v_all = torch.cat([past_v, v], dim=2)
            else:
                past_len = 0
                k_all, v_all = k_post, v

            attn_out = sdpa_or_flash_attention(
                q_post, k_all, v_all, scaling=scaling, past_len=past_len, past_valid_mask=past_vm
            )
            mem.append_text_kv(layer_idx, k_post, v)

            self.last_pcie_bytes += mem.diagnostics.pcie_bytes_transferred - prev_pcie
            self.last_unique_pages += mem.diagnostics.unique_pages_transferred - prev_pages
            self.last_pcie_transfer_count += mem.diagnostics.pcie_transfer_count - prev_cnt
            return attn_out

        elif phase == "decode":
            past_vm = mem.get_active_past_valid_mask(layer_idx)
            if past_vm is None:
                # Fast zero-torch.cat contiguous pre-allocated decode workspace!
                k_all, v_all, past_len = mem.decode_ws.step(
                    layer_idx=layer_idx,
                    get_base_kv_fn=mem.get_active_kv,
                    k_new=k_post,
                    v_new=v,
                )
                return sdpa_or_flash_attention(
                    q_post, k_all, v_all, scaling=scaling, past_len=past_len, past_valid_mask=None
                )

            # Fallback ONLY for ragged non-aligned grid_2d ablation requiring per-head valid_mask
            past_k, past_v = mem.get_active_kv(layer_idx)
            if past_k is not None and past_v is not None:
                past_len = int(past_k.shape[2])
                k_all = torch.cat([past_k, k_post], dim=2)
                v_all = torch.cat([past_v, v], dim=2)
            else:
                past_len = 0
                k_all, v_all = k_post, v

            attn_out = sdpa_or_flash_attention(
                q_post, k_all, v_all, scaling=scaling, past_len=past_len, past_valid_mask=past_vm
            )
            mem.append_text_kv(layer_idx, k_post, v)
            return attn_out

        else:
            raise ValueError(f"Unknown phase: {phase}")

    def get_turn_active_visual_mask(self) -> torch.Tensor:
        if self.memory is None:
            return super().get_turn_active_visual_mask()
        return self.memory.get_turn_active_visual_mask()

    def get_memory_stats(self) -> dict[str, float]:
        if self.memory is None:
            return {
                "full_visual_kv_mb": 0.0,
                "live_visual_kv_mb": 0.0,
                "cpu_shelf_mb": 0.0,
                "gpu_directory_mb": 0.0,
                "eta_gpu_measured": 0.0,
                "eta_gpu_theoretical": 0.0,
            }
        return self.memory.measure_memory_stats()

    def get_extra_diagnostics(self) -> dict[str, Any]:
        if self.memory is None:
            return {}
        d = self.memory.diagnostics
        mean_recall = sum(d.oracle_recalls) / len(d.oracle_recalls) if d.oracle_recalls else None
        mean_bloat = sum(d.pcie_bloat_ratios) / len(d.pcie_bloat_ratios) if d.pcie_bloat_ratios else 1.0
        mean_overlap = (
            100.0 * sum(d.head_overlap_ratios) / len(d.head_overlap_ratios)
            if d.head_overlap_ratios
            else 100.0
        )
        mean_cross_kv_unique = (
            sum(d.cross_kv_unique_pages_log) / len(d.cross_kv_unique_pages_log)
            if d.cross_kv_unique_pages_log
            else 0.0
        )
        mib = 1024.0 * 1024.0
        overfetch_bytes = max(0, d.pcie_bytes_transferred - d.pcie_nominal_bytes)
        union_overfetch_bytes = max(0, d.pcie_union_coalesced_bytes - d.pcie_nominal_bytes)
        selected_lists = {
            g_idx: (t[0].tolist() if t.ndim == 2 else t[0, 0].tolist())
            for g_idx, t in d.last_selected_page_tensors.items()
        }
        attn_backend = detect_attn_backend_name(
            self.memory.device,
            self.memory.dtype,
            has_past_mask=self.memory.used_masked_sdpa,
        )
        geom = self.memory.measure_geometry_stats()
        out = {
            "oracle_page_recall": mean_recall,
            "pcie_bloat_ratio": mean_bloat,
            "head_overlap_pct": mean_overlap,
            "cross_kv_unique_pages": mean_cross_kv_unique,
            "total_shelf_pages": self.memory.total_shelf_pages,
            "unique_pages_transferred": d.unique_pages_transferred,
            "pcie_transfer_count": d.pcie_transfer_count,
            "pcie_total_mb": d.pcie_bytes_transferred / mib,
            "pcie_nominal_mb": d.pcie_nominal_bytes / mib,
            "pcie_overfetch_mb": overfetch_bytes / mib,
            "pcie_union_coalesced_mb": d.pcie_union_coalesced_bytes / mib,
            "pcie_union_overfetch_mb": union_overfetch_bytes / mib,
            "total_routing_ms": d.routing_ms,
            "total_h2d_ms": d.h2d_ms,
            "attn_backend": attn_backend,
            "implementation_tag": self.implementation_tag,
            "config_switches": self.config.switch_summary(),
            "geometry_stats": geom,
            "memory_stats": self.get_memory_stats(),
            "last_selected_pages_by_group": selected_lists,
        }
        out.update(self.extra_metadata)
        return out
