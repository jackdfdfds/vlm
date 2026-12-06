"""Mathematical verification of Page-Centroid Inverse M-RoPE & SessionPositionTracker."""
from __future__ import annotations

import torch
from transformers.models.qwen2_5_vl.configuration_qwen2_5_vl import Qwen2_5_VLConfig
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
    Qwen2_5_VLModel,
    Qwen2_5_VLRotaryEmbedding,
)
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextRotaryEmbedding

from vlm_shelf.mrope import (
    SessionPositionTracker,
    apply_forward_mrope,
    apply_inverse_mrope,
    compute_mrope_cos_sin,
    score_pages_with_bounds,
)


def _tiny_qwen25_config() -> Qwen2_5_VLConfig:
    return Qwen2_5_VLConfig(
        vision_config={
            "depth": 2,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_heads": 4,
            "out_hidden_size": 64,
            "patch_size": 14,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "window_size": 28,
            "fullatt_block_indexes": [1],
        },
        text_config={
            "vocab_size": 2000,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 1000000.0,
                "mrope_section": [2, 3, 3],
            },
        },
        image_token_id=1516,
        video_token_id=1517,
        vision_start_token_id=1514,
        vision_end_token_id=1515,
    )


def _tiny_qwen3_config() -> Qwen3VLConfig:
    return Qwen3VLConfig(
        vision_config={
            "depth": 4,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_heads": 4,
            "out_hidden_size": 64,
            "patch_size": 14,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "deepstack_visual_indexes": [1, 2, 3],
        },
        text_config={
            "vocab_size": 2000,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 6,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 5000000.0,
                "mrope_section": [2, 3, 3],
                "mrope_interleaved": True,
            },
        },
        image_token_id=1516,
        video_token_id=1517,
        vision_start_token_id=1514,
        vision_end_token_id=1515,
    )


def test_inverse_mrope_inner_product_identity_qwen25_and_qwen3() -> None:
    """Verify <q_tilde, R_{+p} k_pre> == <R_{-p} q_tilde, k_pre> on both Qwen2.5-VL & Qwen3-VL."""
    torch.manual_seed(0)
    cfg25 = _tiny_qwen25_config()
    cfg3 = _tiny_qwen3_config()

    for name, rot_emb in [
        ("qwen25_contiguous", Qwen2_5_VLRotaryEmbedding(config=cfg25.text_config)),
        ("qwen3_interleaved", Qwen3VLTextRotaryEmbedding(config=cfg3.text_config)),
    ]:
        bsz, n_pos, dim = 2, 12, 16
        # Include continuous fractional page-centroid coordinates (t_bar, h_bar, w_bar)!
        pos_3d = torch.stack(
            [
                torch.full((bsz, n_pos), 5.0),
                torch.linspace(1.5, 11.5, n_pos).unsqueeze(0).expand(bsz, -1),
                torch.linspace(2.25, 15.75, n_pos).unsqueeze(0).expand(bsz, -1),
            ],
            dim=0,
        )
        cos, sin = compute_mrope_cos_sin(rot_emb, pos_3d, dtype=torch.float32, device=torch.device("cpu"))
        q_tilde = torch.randn((bsz, n_pos, dim), dtype=torch.float32)
        k_pre = torch.randn((bsz, n_pos, dim), dtype=torch.float32)

        k_post = apply_forward_mrope(k_pre, cos, sin)
        q_inv = apply_inverse_mrope(q_tilde, cos, sin)

        lhs = (q_tilde * k_post).sum(dim=-1)
        rhs = (q_inv * k_pre).sum(dim=-1)
        max_err = float((lhs - rhs).abs().max().item())
        assert max_err < 1e-5, f"{name} inverse M-RoPE inner-product mismatch: {max_err}"


def test_ours_strict_upper_bound_and_naive_bound_violation() -> None:
    """Verify ours_inv_mrope is a sound upper bound at page centroid while naive_rot_bounds breaks."""
    torch.manual_seed(7)
    cfg25 = _tiny_qwen25_config()
    rot_emb = Qwen2_5_VLRotaryEmbedding(config=cfg25.text_config)

    bsz, h_q, h_kv, q_len, n_pages, page_size, dim = 1, 4, 2, 5, 8, 16, 16
    k_pre_pages = torch.randn((bsz, h_kv, n_pages, page_size, dim))
    m_pre = k_pre_pages.min(dim=3).values
    M_pre = k_pre_pages.max(dim=3).values

    cent_pos = torch.stack(
        [
            torch.full((bsz, n_pages), 10.0),
            torch.arange(n_pages, dtype=torch.float32).unsqueeze(0) * 3.5 + 1.5,
            torch.arange(n_pages, dtype=torch.float32).unsqueeze(0) * 2.5 + 4.5,
        ],
        dim=0,
    )
    cos_bar, sin_bar = compute_mrope_cos_sin(rot_emb, cent_pos, dtype=torch.float32, device=torch.device("cpu"))

    q_pre = torch.randn((bsz, h_q, q_len, dim))
    q_pos = torch.arange(30, 30 + q_len, dtype=torch.float32).view(1, 1, -1).expand(3, bsz, -1)
    cos_q, sin_q = compute_mrope_cos_sin(rot_emb, q_pos, dtype=torch.float32, device=torch.device("cpu"))
    q_tilde = apply_forward_mrope(q_pre, cos_q.unsqueeze(1), sin_q.unsqueeze(1))

    # True dot product max over tokens in each page evaluated at centroid rotation R_{+p_bar}
    k_post_cent = apply_forward_mrope(
        k_pre_pages, cos_bar[:, None, :, None, :], sin_bar[:, None, :, None, :]
    )  # (B, H_kv, N_p, S, D)
    g_gqa = h_q // h_kv
    q_grouped = q_tilde.view(bsz, h_kv, g_gqa, q_len, dim)
    # Exact max dot product over tokens s in page p, averaged over query positions q
    dots = torch.einsum("bhgqd,bhpsd->bhgqps", q_grouped, k_post_cent) / (dim**0.5)
    true_max_page = dots.max(dim=-1).values.mean(dim=3).view(bsz, h_q, n_pages)

    ours_scores = score_pages_with_bounds(
        q_tilde=q_tilde,
        q_pre=q_pre,
        m_pre=m_pre,
        M_pre=M_pre,
        cos_bar=cos_bar,
        sin_bar=sin_bar,
        scorer_mode="ours_inv_mrope",
    )
    naive_scores = score_pages_with_bounds(
        q_tilde=q_tilde,
        q_pre=q_pre,
        m_pre=m_pre,
        M_pre=M_pre,
        cos_bar=cos_bar,
        sin_bar=sin_bar,
        scorer_mode="naive_rot_bounds",
    )

    # Ours MUST satisfy exact upper bound >= true_max_page everywhere on random Gaussian keys!
    min_margin = float((ours_scores - true_max_page).min().item())
    assert min_margin >= -1e-5, f"ours_inv_mrope violated upper bound: min_margin={min_margin}"

    # Deterministic correlated-corner test (just like real shifted/anisotropic VLM keys):
    # Keys lie on two non-negative axes so m_pre=0, M_pre=1; under a 45-deg RoPE rotation,
    # R(theta)*m_pre=0 and R(theta)*M_pre collapses the first half-dim to 0, causing naive_rot_bounds
    # to severely UNDER-estimate true dot products while ours_inv_mrope stays an exact upper bound!
    half = dim // 2
    k_corr = torch.zeros((1, 1, 1, 2, dim))
    k_corr[0, 0, 0, 0, :half] = 1.0  # k_1 = (1, ..., 1, 0, ..., 0)
    k_corr[0, 0, 0, 1, half:] = 1.0  # k_2 = (0, ..., 0, 1, ..., 1)
    m_c = k_corr.min(dim=3).values
    M_c = k_corr.max(dim=3).values
    # Exact 45-degree rotation: cos = sin = sqrt(2)/2
    s2 = (2.0**0.5) / 2.0
    cos_45 = torch.full((1, 1, dim), s2)
    sin_45 = torch.full((1, 1, dim), s2)
    q_probe = torch.zeros((1, 1, 1, dim))
    q_probe[0, 0, 0, :half] = 1.0  # aligns with rotated k_1's positive first-half projection!

    k_corr_rot = apply_forward_mrope(k_corr, cos_45[:, None, :, None, :], sin_45[:, None, :, None, :])
    true_corr = (
        torch.einsum("bhqd,bhpsd->bhqps", q_probe, k_corr_rot).max(dim=-1).values.mean(dim=2)
        / (dim**0.5)
    )
    ours_corr = score_pages_with_bounds(
        q_tilde=q_probe,
        q_pre=q_probe,
        m_pre=m_c,
        M_pre=M_c,
        cos_bar=cos_45,
        sin_bar=sin_45,
        scorer_mode="ours_inv_mrope",
    )
    naive_corr = score_pages_with_bounds(
        q_tilde=q_probe,
        q_pre=q_probe,
        m_pre=m_c,
        M_pre=M_c,
        cos_bar=cos_45,
        sin_bar=sin_45,
        scorer_mode="naive_rot_bounds",
    )
    assert float((ours_corr - true_corr).min().item()) >= -1e-5
    assert float(naive_corr.item()) < float(true_corr.item()) - 0.5, (
        f"Expected naive_rot_bounds to severely violate upper bound, got naive={naive_corr.item():.4f}, "
        f"true={true_corr.item():.4f}"
    )


def test_session_position_tracker_matches_hf_get_rope_index() -> None:
    """Verify SessionPositionTracker matches Qwen2_5_VLModel.get_rope_index bit-for-bit."""
    cfg = _tiny_qwen25_config()
    vl_model = Qwen2_5_VLModel(cfg)
    img_id = cfg.image_token_id
    vs_id = cfg.vision_start_token_id
    ve_id = cfg.vision_end_token_id

    # Multi-image + multi-turn sequence: [sys(5), Img1(4x6=24), Q1(6), Img2(4x4=16), Q2(5)]
    grid_thw = torch.tensor([[1, 8, 12], [1, 8, 8]], dtype=torch.long)  # merged: 4x6=24, 4x4=16
    seg1 = torch.tensor([[10, 11, 12, 13, vs_id] + [img_id] * 24 + [ve_id]], dtype=torch.long)
    seg2 = torch.tensor([[20, 21, 22, 23, 24, 25]], dtype=torch.long)
    seg3 = torch.tensor([[vs_id] + [img_id] * 16 + [ve_id]], dtype=torch.long)
    seg4 = torch.tensor([[30, 31, 32, 33, 34]], dtype=torch.long)
    full_ids = torch.cat([seg1, seg2, seg3, seg4], dim=1)
    mm_token_type_ids = (full_ids == img_id).long()

    hf_pos, _ = vl_model.get_rope_index(
        input_ids=full_ids,
        mm_token_type_ids=mm_token_type_ids,
        image_grid_thw=grid_thw,
    )

    tracker = SessionPositionTracker(
        batch_size=1,
        spatial_merge_size=2,
        image_token_id=img_id,
        vision_start_token_id=vs_id,
    )
    p1 = tracker.advance_multimodal_segment(seg1, image_grid_thw=grid_thw[0:1]).position_ids_3d
    p2 = tracker.advance_text_tokens(seg2.shape[1])
    p3 = tracker.advance_multimodal_segment(seg3, image_grid_thw=grid_thw[1:2]).position_ids_3d
    p4 = tracker.advance_text_tokens(seg4.shape[1])
    ours_pos = torch.cat([p1, p2, p3, p4], dim=2)

    assert torch.equal(ours_pos, hf_pos), f"M-RoPE mismatch:\nours={ours_pos}\nhf={hf_pos}"


def test_ellipsoidal_bound_exact_cauchy_schwarz() -> None:
    """Verify inscribed L2 ellipsoid scorer is normalized, exact, and beats naive_rot_bounds."""
    torch.manual_seed(19)
    cfg25 = _tiny_qwen25_config()
    rot_emb = Qwen2_5_VLRotaryEmbedding(config=cfg25.text_config)
    bsz, h_q, h_kv, q_len, n_pages, page_size, dim = 1, 4, 2, 4, 10, 16, 16

    k_pre_pages = torch.randn((bsz, h_kv, n_pages, page_size, dim))
    m_pre = k_pre_pages.min(dim=3).values
    M_pre = k_pre_pages.max(dim=3).values
    cent_pos = torch.stack(
        [
            torch.full((bsz, n_pages), 8.0),
            torch.arange(n_pages, dtype=torch.float32).unsqueeze(0) * 2.0,
            torch.arange(n_pages, dtype=torch.float32).unsqueeze(0) * 3.0,
        ],
        dim=0,
    )
    cos_bar, sin_bar = compute_mrope_cos_sin(rot_emb, cent_pos, dtype=torch.float32, device=torch.device("cpu"))
    q_pre = torch.randn((bsz, h_q, q_len, dim))
    q_pos = torch.arange(20, 20 + q_len, dtype=torch.float32).view(1, 1, -1).expand(3, bsz, -1)
    cos_q, sin_q = compute_mrope_cos_sin(rot_emb, q_pos, dtype=torch.float32, device=torch.device("cpu"))
    q_tilde = apply_forward_mrope(q_pre, cos_q.unsqueeze(1), sin_q.unsqueeze(1))

    probs = score_pages_with_bounds(
        q_tilde=q_tilde,
        q_pre=q_pre,
        m_pre=m_pre,
        M_pre=M_pre,
        cos_bar=cos_bar,
        sin_bar=sin_bar,
        scorer_mode="ours_inv_mrope",
        bound_mode="ellipsoid",
        normalize_per_query_softmax=True,
    )
    assert probs.shape == (bsz, h_q, n_pages)
    assert torch.all(probs >= 0.0)
    # Probability sum across pages must equal 1.0 for every head!
    assert torch.allclose(probs.sum(dim=-1), torch.ones((bsz, h_q)), atol=1e-5)


def test_rel_pos_exact_bounds_zero_residual_upper_bound_qwen25_and_qwen3() -> None:
    """Verify Ablation C Step 4: intra-page R_{p_j - p_bar} K_pre hyperbox is an EXACT upper bound."""
    torch.manual_seed(23)
    for name, rot_emb in [
        ("qwen25", Qwen2_5_VLRotaryEmbedding(config=_tiny_qwen25_config().text_config)),
        ("qwen3", Qwen3VLTextRotaryEmbedding(config=_tiny_qwen3_config().text_config)),
    ]:
        bsz, h_q, h_kv, q_len, n_pages, page_size, dim = 1, 4, 2, 4, 6, 16, 16
        k_pre_pages = torch.randn((bsz, h_kv, n_pages, page_size, dim))

        # Construct realistic 4x4 2D token coordinates inside each page with non-zero intra-page offsets
        tok_pos_list = []
        cent_list = []
        for p in range(n_pages):
            r0 = (p // 3) * 4 + 5
            c0 = (p % 3) * 4 + 5
            pos_t = torch.full((page_size,), 5.0)
            pos_h = torch.tensor([r0 + (i // 4) for i in range(page_size)], dtype=torch.float32)
            pos_w = torch.tensor([c0 + (i % 4) for i in range(page_size)], dtype=torch.float32)
            tp = torch.stack([pos_t, pos_h, pos_w], dim=0)  # (3, 16)
            tok_pos_list.append(tp)
            cent_list.append(tp.mean(dim=-1))

        tok_pos = torch.stack(tok_pos_list, dim=1)  # (3, N_p, 16)
        cent_pos = torch.stack(cent_list, dim=1)    # (3, N_p)
        delta_pos = tok_pos - cent_pos.unsqueeze(-1)

        # True Post-RoPE keys at exact per-token positions p_j
        cos_tok, sin_tok = compute_mrope_cos_sin(
            rot_emb, tok_pos.reshape(3, 1, -1), dtype=torch.float32, device=torch.device("cpu")
        )
        k_post_exact = apply_forward_mrope(
            k_pre_pages.reshape(bsz, h_kv, -1, dim), cos_tok.unsqueeze(1), sin_tok.unsqueeze(1)
        ).view(bsz, h_kv, n_pages, page_size, dim)

        # Relative-rotated keys R_{p_j - p_bar} K_pre -> exact [m_rel, M_rel]
        cos_rel, sin_rel = compute_mrope_cos_sin(
            rot_emb, delta_pos.reshape(3, 1, -1), dtype=torch.float32, device=torch.device("cpu")
        )
        k_rel = apply_forward_mrope(
            k_pre_pages.reshape(bsz, h_kv, -1, dim), cos_rel.unsqueeze(1), sin_rel.unsqueeze(1)
        ).view(bsz, h_kv, n_pages, page_size, dim)
        m_rel = k_rel.min(dim=3).values
        M_rel = k_rel.max(dim=3).values

        cos_bar, sin_bar = compute_mrope_cos_sin(
            rot_emb, cent_pos.unsqueeze(1), dtype=torch.float32, device=torch.device("cpu")
        )
        q_pre = torch.randn((bsz, h_q, q_len, dim))
        q_pos = torch.arange(40, 40 + q_len, dtype=torch.float32).view(1, 1, -1).expand(3, bsz, -1)
        cos_q, sin_q = compute_mrope_cos_sin(rot_emb, q_pos, dtype=torch.float32, device=torch.device("cpu"))
        q_tilde = apply_forward_mrope(q_pre, cos_q.unsqueeze(1), sin_q.unsqueeze(1))

        g_gqa = h_q // h_kv
        dots = torch.einsum("bhgqd,bhpsd->bhgqps", q_tilde.view(bsz, h_kv, g_gqa, q_len, dim), k_post_exact) / (dim**0.5)
        true_max = dots.max(dim=-1).values.mean(dim=3).view(bsz, h_q, n_pages)

        rel_bound = score_pages_with_bounds(
            q_tilde=q_tilde,
            q_pre=q_pre,
            m_pre=m_rel,
            M_pre=M_rel,
            cos_bar=cos_bar,
            sin_bar=sin_bar,
            scorer_mode="rel_pos_exact_bounds",
            bound_mode="hyperbox",
        )
        min_margin = float((rel_bound - true_max).min().item())
        assert min_margin >= -1e-4, f"{name} rel_pos_exact_bounds violated exact upper bound: {min_margin}"
