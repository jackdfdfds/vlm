"""Tests for 2D Spatial Anchors, Morton Zero-Pad Paging, PinnedStagingBuffer, Shelf Append & GQA Bloat."""
from __future__ import annotations

import torch
from transformers.models.qwen2_5_vl.configuration_qwen2_5_vl import Qwen2_5_VLConfig
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLRotaryEmbedding

from vlm_shelf.config import SpatialShelfConfig
from vlm_shelf.env_utils import LayerDecodeWorkspace, PinnedStagingBuffer
from vlm_shelf.routing.gqa_router import route_gqa_pages
from vlm_shelf.shelf_cache import SpatialShelfMemory
from vlm_shelf.spatial_paging import build_spatial_page_layout, select_spatial_anchors


def test_closed_form_eta_gpu_matches_thesis_proposal() -> None:
    """Verify Thesis Proposal Section 6.2 exact eta_GPU numbers & Qwen3-VL L0=4 DeepStack guard."""
    cfg_std = SpatialShelfConfig(shallow_layers=2, rho_a=0.08, rho_r=0.10, num_layer_groups=4, page_h=4, page_w=4)
    eta_q25_7b = cfg_std.theoretical_eta_gpu(num_layers=28, is_qwen3_vl=False)
    assert abs(eta_q25_7b - (7.13 / 28.0)) < 1e-6, f"Expected 25.4643%, got {eta_q25_7b*100:.4f}%"

    cfg_tight = SpatialShelfConfig(shallow_layers=2, rho_a=0.05, rho_r=0.05, num_layer_groups=4, page_h=4, page_w=4)
    eta_tight = cfg_tight.theoretical_eta_gpu(num_layers=28, is_qwen3_vl=False)
    assert abs(eta_tight - (4.95 / 28.0)) < 1e-6, f"Expected 17.6786%, got {eta_tight*100:.4f}%"

    # L=36 with explicit L0=2 matches proposal Table: 8.57 / 36 = 23.8056%
    eta_q3_8b_l2 = cfg_std.theoretical_eta_gpu(num_layers=36, is_qwen3_vl=True)
    assert abs(eta_q3_8b_l2 - (8.57 / 36.0)) < 1e-6, f"Expected 23.8056%, got {eta_q3_8b_l2*100:.4f}%"

    # Auto shallow_layers=None on Qwen3-VL enables L0=4 DeepStack guard: 10.21 / 36 = 28.3611%
    cfg_auto = SpatialShelfConfig(shallow_layers=None, rho_a=0.08, rho_r=0.10, num_layer_groups=4, page_h=4, page_w=4)
    eta_q3_8b_auto = cfg_auto.theoretical_eta_gpu(num_layers=36, is_qwen3_vl=True)
    assert abs(eta_q3_8b_auto - (10.21 / 36.0)) < 1e-6, f"Expected 28.3611%, got {eta_q3_8b_auto*100:.4f}%"


def test_morton_zero_pad_alignment_on_non_divisible_grids() -> None:
    """Verify Section 六 Rule 3: dynamic non-divisible grids achieve 0 padded slots via Morton alignment."""
    for grid_h, grid_w in [(13, 17), (11, 19), (15, 15), (9, 14), (16, 16)]:
        n_v = grid_h * grid_w
        pos_3d = torch.zeros((3, n_v), dtype=torch.long)
        for r in range(grid_h):
            for c in range(grid_w):
                idx = r * grid_w + c
                pos_3d[0, idx] = 5
                pos_3d[1, idx] = 5 + r
                pos_3d[2, idx] = 5 + c

        layout = build_spatial_page_layout(
            grid_h=grid_h,
            grid_w=grid_w,
            pos_ids_3d=pos_3d,
            rho_a=0.08,
            anchor_mode="uniform_2d",
            page_mode="morton_2d",
            page_h=4,
            page_w=4,
            use_valid_mask=True,
            align_remainder=True,
        )
        assert layout.num_padded_slots == 0, f"Expected 0 padded slots for {grid_h}x{grid_w}"
        n_anc = int(layout.anchor_indices.numel())
        n_rem = n_v - n_anc
        assert n_rem % 16 == 0
        # Verify anchors span all 4 spatial quadrants!
        rows = layout.anchor_indices // grid_w
        cols = layout.anchor_indices % grid_w
        assert bool(((rows < grid_h // 2) & (cols < grid_w // 2)).any())
        assert bool(((rows < grid_h // 2) & (cols >= grid_w // 2)).any())
        assert bool(((rows >= grid_h // 2) & (cols < grid_w // 2)).any())
        assert bool(((rows >= grid_h // 2) & (cols >= grid_w // 2)).any())


def test_kd_16_exact_split_zero_straddle() -> None:
    """Verify 16-multiple recursive 2D KD-bisection guarantees strictly 16-tok leaves & 0% straddling."""
    for grid_h, grid_w in [(36, 27), (38, 26), (36, 28), (13, 17), (11, 19), (29, 41)]:
        n_v = grid_h * grid_w
        pos_h = (torch.arange(n_v) // grid_w).float()
        pos_w = (torch.arange(n_v) % grid_w).float()
        pos_3d = torch.stack([torch.zeros((n_v,)), pos_h, pos_w], dim=0)

        layout = build_spatial_page_layout(
            grid_h=grid_h,
            grid_w=grid_w,
            pos_ids_3d=pos_3d,
            rho_a=0.08,
            anchor_mode="uniform_2d",
            page_mode="morton_2d",
            page_h=4,
            page_w=4,
            use_valid_mask=True,
            align_remainder=True,
        )
        assert layout.num_padded_slots == 0
        assert bool(layout.valid_mask.all().item())
        assert layout.page_token_indices.shape[1] == 16
        # Bijection onto [0, N_v) with zero duplicates or dropped tokens
        all_ids = torch.cat([layout.anchor_indices, layout.page_token_indices.reshape(-1)], dim=0)
        assert int(all_ids.numel()) == n_v
        assert torch.equal(torch.sort(all_ids).values, torch.arange(n_v, dtype=torch.long))
        # Every single page must be spatially compact (zero cross-quadrant straddling!)
        for p in range(layout.num_pages):
            v_ids = layout.page_token_indices[p]
            dh = float((pos_h[v_ids] - layout.page_centroids_3d[1, p]).abs().max().item())
            dw = float((pos_w[v_ids] - layout.page_centroids_3d[2, p]).abs().max().item())
            assert dh <= 4.0 and dw <= 4.0, (
                f"Straddling page {p} on {grid_h}x{grid_w}: max_dh={dh:.2f}, max_dw={dw:.2f}"
            )
        # Right-neighbor lookup table matches page count and points to valid page IDs or -1
        assert int(layout.right_neighbor_page.shape[0]) == layout.num_pages
        assert bool((layout.right_neighbor_page < layout.num_pages).all().item())


def test_grid_2d_valid_mask_excludes_padding() -> None:
    """Verify Ablation B valid_mask=True vs False produces different boundary centroids."""
    grid_h, grid_w = 10, 10  # Not divisible by 4!
    n_v = grid_h * grid_w
    pos_3d = torch.stack(
        [
            torch.full((n_v,), 3),
            torch.arange(n_v) // grid_w + 3,
            torch.arange(n_v) % grid_w + 3,
        ],
        dim=0,
    )
    lay_valid = build_spatial_page_layout(
        grid_h, grid_w, pos_3d, rho_a=0.0, anchor_mode="none", page_mode="grid_2d", page_h=4, page_w=4, use_valid_mask=True, align_remainder=False
    )
    lay_nopad = build_spatial_page_layout(
        grid_h, grid_w, pos_3d, rho_a=0.0, anchor_mode="none", page_mode="grid_2d", page_h=4, page_w=4, use_valid_mask=False, align_remainder=False
    )
    assert lay_valid.num_padded_slots > 0
    # Boundary pages must differ in centroid when valid_mask=False divides by 16!
    assert float((lay_valid.page_centroids_3d - lay_nopad.page_centroids_3d).abs().max().item()) > 0.5


def test_pinned_staging_buffer_reuses_memory_and_matches_exact_gather() -> None:
    """Verify Section 六 Rule 2: PinnedStagingBuffer reuses pre-allocated stage via index_select(..., out=...)."""
    torch.manual_seed(42)
    bsz, h_kv, n_tok, dim = 1, 4, 256, 32
    shelf_k = torch.randn((bsz, h_kv, n_tok, dim))
    shelf_v = torch.randn((bsz, h_kv, n_tok, dim))

    buf = PinnedStagingBuffer(batch_size=bsz, num_kv_heads=h_kv, max_tokens=64, head_dim=dim, dtype=torch.float32, num_slots=2)
    ptr_k0 = buf.stage_k_slots[0].data_ptr()
    ptr_v0 = buf.stage_v_slots[0].data_ptr()
    ptr_k1 = buf.stage_k_slots[1].data_ptr()
    ptr_v1 = buf.stage_v_slots[1].data_ptr()
    assert ptr_k0 != ptr_k1

    idx1 = torch.tensor([0, 5, 16, 17, 100, 255], dtype=torch.long)
    gk1, gv1 = buf.gather_to_device(shelf_k, shelf_v, idx1, target_device=torch.device("cpu"), slot=0)
    assert torch.allclose(gk1, shelf_k[:, :, idx1, :])
    assert torch.allclose(gv1, shelf_v[:, :, idx1, :])

    idx2 = torch.arange(0, 32, dtype=torch.long)
    gk2, gv2 = buf.gather_to_device(shelf_k, shelf_v, idx2, target_device=torch.device("cpu"), slot=1)
    assert torch.allclose(gk2, shelf_k[:, :, idx2, :])
    assert torch.allclose(gv2, shelf_v[:, :, idx2, :])
    assert buf.stage_k_slots[0].data_ptr() == ptr_k0
    assert buf.stage_v_slots[0].data_ptr() == ptr_v0
    assert buf.stage_k_slots[1].data_ptr() == ptr_k1
    assert buf.stage_v_slots[1].data_ptr() == ptr_v1
    assert buf.gather_count == 2

    # When running on live CUDA GPU, verify real pin_memory + async copy_stream + Event sync!
    if torch.cuda.is_available():
        assert buf.stage_k_slots[0].is_pinned()
        assert buf.stage_k_slots[1].is_pinned()
        dev = torch.device("cuda")
        stream = torch.cuda.Stream(device=dev)
        dst_k0 = torch.empty((bsz, h_kv, 6, dim), dtype=torch.float32, device=dev)
        dst_v0 = torch.empty((bsz, h_kv, 6, dim), dtype=torch.float32, device=dev)
        dst_k1 = torch.empty((bsz, h_kv, 32, dim), dtype=torch.float32, device=dev)
        dst_v1 = torch.empty((bsz, h_kv, 32, dim), dtype=torch.float32, device=dev)
        gk_c0, gv_c0 = buf.gather_to_device(shelf_k, shelf_v, idx1, target_device=dev, dst_k=dst_k0, dst_v=dst_v0, copy_stream=stream, slot=0)
        gk_c1, gv_c1 = buf.gather_to_device(shelf_k, shelf_v, idx2, target_device=dev, dst_k=dst_k1, dst_v=dst_v1, copy_stream=stream, slot=1)
        torch.cuda.synchronize(dev)
        assert torch.allclose(gk_c0.cpu(), shelf_k[:, :, idx1, :])
        assert torch.allclose(gv_c0.cpu(), shelf_v[:, :, idx1, :])
        assert torch.allclose(gk_c1.cpu(), shelf_k[:, :, idx2, :])
        assert torch.allclose(gv_c1.cpu(), shelf_v[:, :, idx2, :])


def test_gqa_alignment_eliminates_query_head_union_bloat() -> None:
    """Verify Ablation D: GQA group voting transfers 1.0x pages while 28-head union bloats > 2.0x."""
    torch.manual_seed(123)
    # Qwen2.5-VL-7B GQA geometry: H_q=28, H_kv=4 (G_gqa=7)
    scores_q = torch.randn((1, 28, 64))
    k_pages = 6
    dec_shared = route_gqa_pages(scores_q, num_kv_heads=4, k_pages=k_pages, gqa_mode="gqa_group_shared")
    dec_per_kv = route_gqa_pages(scores_q, num_kv_heads=4, k_pages=k_pages, gqa_mode="gqa_per_kv_head")
    dec_union = route_gqa_pages(scores_q, num_kv_heads=4, k_pages=k_pages, gqa_mode="query_head_union")

    assert dec_shared.pcie_page_bloat_ratio == 1.0
    assert dec_per_kv.pcie_page_bloat_ratio == 1.0
    assert dec_union.pcie_page_bloat_ratio > 2.0, f"Expected >2.0x bloat, got {dec_union.pcie_page_bloat_ratio:.2f}x"


def test_spatial_shelf_multi_image_dynamic_append() -> None:
    """Verify multi-image dynamic append grows CPU shelf & GPU directories cleanly (Table 3.3)."""
    cfg_m = Qwen2_5_VLConfig(
        text_config={
            "num_hidden_layers": 6,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "hidden_size": 128,
            "rope_parameters": {"rope_type": "default", "rope_theta": 1000000.0, "mrope_section": [2, 3, 3]},
        }
    )
    rot_emb = Qwen2_5_VLRotaryEmbedding(config=cfg_m.text_config)
    shelf_cfg = SpatialShelfConfig(shallow_layers=2, num_layer_groups=2, rho_a=0.08, rho_r=0.15)
    mem = SpatialShelfMemory(
        num_layers=6,
        num_kv_heads=2,
        num_q_heads=8,
        head_dim=16,
        dtype=torch.float32,
        device=torch.device("cpu"),
        config=shelf_cfg,
    )

    prev_pages = 0
    for img_i in range(3):
        gh, gw = 8, 8
        n_v = gh * gw
        pos = torch.zeros((3, 1, n_v), dtype=torch.long)
        pos[0] = 20 * img_i
        pos[1] = 20 * img_i + (torch.arange(n_v) // gw)
        pos[2] = 20 * img_i + (torch.arange(n_v) % gw)
        mem.prepare_new_image(gh, gw, pos, rot_emb)
        for l in range(6):
            k_pre = torch.randn((1, 2, n_v, 16))
            k_post = torch.randn((1, 2, n_v, 16))
            v = torch.randn((1, 2, n_v, 16))
            mem.ingest_image_layer_kv(l, k_pre, k_post, v)
        mem.commit_pending_image()
        assert mem.total_shelf_pages > prev_pages
        prev_pages = mem.total_shelf_pages

    stats = mem.measure_memory_stats()
    assert mem.total_visual_tokens == 3 * 64
    assert stats["cpu_shelf_mb"] > 0.0
    assert stats["gpu_directory_mb"] > 0.0
    assert stats["eta_gpu_measured"] < 0.70


def test_kd_paging_across_p4_p16_p64_and_coarse_image() -> None:
    """Verify Ablation B page capacity sweep P in {4, 16, 64} + centroid residual stats + coarse_image."""
    grid_h, grid_w = 24, 30
    n_v = grid_h * grid_w
    pos_h = (torch.arange(n_v) // grid_w).float()
    pos_w = (torch.arange(n_v) % grid_w).float()
    pos_3d = torch.stack([torch.zeros((n_v,)), pos_h, pos_w], dim=0)

    dh_max_by_p = {}
    for side in (2, 4, 8):
        p_tok = side * side
        lay = build_spatial_page_layout(
            grid_h, grid_w, pos_3d, rho_a=0.08, anchor_mode="uniform_2d",
            page_mode="morton_2d", page_h=side, page_w=side, align_remainder=True,
        )
        assert lay.num_padded_slots == 0
        assert lay.page_token_indices.shape[1] == p_tok
        assert lay.dh_mean <= lay.dh_p95 <= lay.dh_max + 1e-6
        assert lay.dw_mean <= lay.dw_p95 <= lay.dw_max + 1e-6
        dh_max_by_p[p_tok] = lay.dh_max
    assert dh_max_by_p[4] <= dh_max_by_p[16] <= dh_max_by_p[64] + 1.0

    lay_coarse = build_spatial_page_layout(
        grid_h, grid_w, pos_3d, rho_a=0.08, anchor_mode="uniform_2d",
        page_mode="coarse_image", coarse_num_pages=10, align_remainder=False,
    )
    assert lay_coarse.num_pages >= 8
    assert lay_coarse.dw_max > dh_max_by_p[16]


def test_layer_decode_workspace_bit_exact_and_prefix_update() -> None:
    """Verify LayerDecodeWorkspace produces bit-identical tensors to naive torch.cat with zero cat in decode."""
    torch.manual_seed(99)
    ws = LayerDecodeWorkspace(num_layers=2, grow_chunk=4)
    base_k = [torch.randn((1, 2, 6, 8)), torch.randn((1, 2, 6, 8))]
    base_v = [torch.randn((1, 2, 6, 8)), torch.randn((1, 2, 6, 8))]
    ref_k = [t.clone() for t in base_k]
    ref_v = [t.clone() for t in base_v]

    for step in range(7):  # Exceeds initial grow_chunk=4 to exercise capacity growth!
        for l in range(2):
            nk = torch.randn((1, 2, 1, 8))
            nv = torch.randn((1, 2, 1, 8))
            k_all, v_all, past_len = ws.step(l, lambda idx: (base_k[idx], base_v[idx]), nk, nv)
            assert past_len == ref_k[l].shape[2]
            ref_k[l] = torch.cat([ref_k[l], nk], dim=2)
            ref_v[l] = torch.cat([ref_v[l], nv], dim=2)
            assert torch.equal(k_all, ref_k[l])
            assert torch.equal(v_all, ref_v[l])

    # Exercise in-place visual prefix slice update (used by ArkVale on decode cache miss)
    patch_k = torch.randn((1, 2, 3, 8))
    patch_v = torch.randn((1, 2, 3, 8))
    ws.update_prefix_slice(0, offset=1, k_slice=patch_k, v_slice=patch_v)
    ref_k[0][:, :, 1:4, :] = patch_k
    ref_v[0][:, :, 1:4, :] = patch_v

    # Commit turn back into base storage and verify exact equality of newly decoded tail
    committed_k: dict[int, torch.Tensor] = {}

    def _commit(l: int, new_k: torch.Tensor, new_v: torch.Tensor) -> None:
        _ = new_v
        committed_k[l] = new_k

    ws.commit_turn(_commit, batch_size=1)
    assert torch.equal(committed_k[0], ref_k[0][:, :, 6:, :])
    assert torch.equal(committed_k[1], ref_k[1][:, :, 6:, :])
    assert not ws.is_active(0) and not ws.is_active(1)


def test_async_copy_stream_no_allocator_race_on_cuda() -> None:
    """Regression test: async copy_stream must never race with CUDACachingAllocator block reuse."""
    if not torch.cuda.is_available():
        return
    torch.manual_seed(2026)
    dev = torch.device("cuda")
    bsz, h_kv, n_tok, k_tok, dim = 1, 4, 1024, 512, 128
    shelf_k = torch.randn((bsz, h_kv, n_tok, dim), dtype=torch.bfloat16)
    shelf_v = torch.randn((bsz, h_kv, n_tok, dim), dtype=torch.bfloat16)
    buf = PinnedStagingBuffer(
        batch_size=bsz,
        num_kv_heads=h_kv,
        max_tokens=k_tok,
        head_dim=dim,
        dtype=torch.bfloat16,
        num_slots=2,
    )
    copy_stream = torch.cuda.Stream(device=dev)
    idx = torch.arange(0, k_tok, dtype=torch.long)
    ref_k = shelf_k[:, :, idx, :]
    ref_v = shelf_v[:, :, idx, :]

    # Heavy matmul operands on default stream to keep default stream busy behind Python
    a = torch.randn((1024, 1024), dtype=torch.bfloat16, device=dev)
    b = torch.randn((1024, 1024), dtype=torch.bfloat16, device=dev)

    for it in range(20):
        # Enqueue work on default stream that writes to temporary buffers of exact dst shape, then free them
        _ = a @ b
        tmp_k = torch.full((bsz, h_kv, k_tok, dim), float(it + 1), dtype=torch.bfloat16, device=dev)
        tmp_v = torch.full((bsz, h_kv, k_tok, dim), float(-(it + 1)), dtype=torch.bfloat16, device=dev)
        tmp_k = tmp_k * 2.0 + 1.0
        tmp_v = tmp_v * 2.0 - 1.0
        del tmp_k, tmp_v

        # Immediately allocate dst on default stream (recycles just-freed CUDACachingAllocator blocks!)
        dst_k = torch.empty((bsz, h_kv, k_tok, dim), dtype=torch.bfloat16, device=dev)
        dst_v = torch.empty((bsz, h_kv, k_tok, dim), dtype=torch.bfloat16, device=dev)
        gk, gv = buf.gather_to_device(
            shelf_k=shelf_k,
            shelf_v=shelf_v,
            token_indices_cpu=idx,
            target_device=dev,
            dst_k=dst_k,
            dst_v=dst_v,
            copy_stream=copy_stream,
            slot=it % 2,
        )
        ev = torch.cuda.Event()
        ev.record(copy_stream)
        torch.cuda.current_stream(dev).wait_event(ev)
        assert torch.equal(gk.cpu(), ref_k), f"Async copy_stream K race on iter {it}"
        assert torch.equal(gv.cpu(), ref_v), f"Async copy_stream V race on iter {it}"
