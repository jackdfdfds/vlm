"""Exact 3D M-RoPE position tracking and Page-Centroid Inverse M-RoPE scoring (Chapter 3).

Supports both:
- Qwen2.5-VL contiguous M-RoPE (`mrope_section = [16, 24, 24]`)
- Qwen3-VL interleaved M-RoPE (`recomposition_frequencies` strided layout)

Implements all Ablation C single-factor scorers:
1. `ours_inv_mrope`       : Pre-RoPE [m, M] + Query inverse M-RoPE rotation R_{-p_bar} Q_tilde
2. `rel_pos_exact_bounds` : Intra-page relative-rotated [m_rel, M_rel] (R_{p_j - p_bar} K_pre) + R_{-p_bar} Q_tilde
3. `pre_rope_no_rot`      : Pre-RoPE [m, M] + Pre-RoPE Query Q_pre (loses relative position)
4. `post_rope_bbox`       : Post-RoPE [m_post, M_post] + Post-RoPE Query Q_tilde (looser bbox)
5. `naive_rot_bounds`     : Broken linear-algebra control applying R_{+p_bar} directly to [m, M]
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

from vlm_shelf.config import ScorerMode


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotates half the hidden dims of the input (identical to HuggingFace Qwen2.5/3-VL)."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_forward_mrope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Apply forward rotary embedding: R_{+theta} x = x * cos + rotate_half(x) * sin."""
    return (x * cos) + (rotate_half(x) * sin)


def apply_inverse_mrope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Apply exact inverse rotary embedding: R_{-theta} x = x * cos - rotate_half(x) * sin.

    Satisfies exact orthogonal inner-product identity for ANY `recomposition_frequencies`
    layout (Qwen2.5-VL contiguous or Qwen3-VL interleaved) and any `attention_scaling`:
        <q_tilde, k_pre * cos + rotate_half(k_pre) * sin>
        == <q_tilde * cos - rotate_half(q_tilde) * sin, k_pre>
    """
    return (x * cos) - (rotate_half(x) * sin)


def compute_mrope_cos_sin(
    rotary_emb: torch.nn.Module,
    pos_ids_3d: torch.Tensor,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute M-RoPE (cos, sin) directly via the backbone's own `rotary_emb`.

    Args:
        rotary_emb: `Qwen2_5_VLRotaryEmbedding` or `Qwen3VLTextRotaryEmbedding`.
        pos_ids_3d: Float or Long tensor of shape `(3, B, N)` (supports continuous centroids!).
        dtype: target tensor dtype.
        device: target tensor device.

    Returns:
        cos, sin of shape `(B, N, head_dim)`.
    """
    bsz, seq_len = pos_ids_3d.shape[1], pos_ids_3d.shape[2]
    dummy = torch.empty((bsz, seq_len, 1), dtype=dtype, device=device)
    cos, sin = rotary_emb(dummy, pos_ids_3d.to(device=device))
    return cos, sin


@dataclass
class SegmentPositionResult:
    position_ids_3d: torch.Tensor  # (3, B, L_seg) LongTensor
    visual_spans: list[tuple[int, int, tuple[int, int, int]]]  # (start, end, (llm_t, llm_h, llm_w))


class SessionPositionTracker:
    """Exact 3D M-RoPE position tracker across multi-turn text and dynamically appended images.

    Matches `Qwen2_5_VLModel.get_rope_index` and `Qwen3VLModel.get_rope_index` bit-for-bit
    without ever depending on compressed physical KV cache lengths.
    """

    def __init__(
        self,
        batch_size: int = 1,
        spatial_merge_size: int = 2,
        image_token_id: int = 151655,
        vision_start_token_id: int = 151652,
        device: torch.device | str = "cpu",
    ) -> None:
        self.batch_size = batch_size
        self.spatial_merge_size = spatial_merge_size
        self.image_token_id = image_token_id
        self.vision_start_token_id = vision_start_token_id
        self.device = torch.device(device)
        self.next_pos = torch.zeros((batch_size,), dtype=torch.long, device=self.device)
        self.logical_seq_len = 0

    def reset(self, batch_size: Optional[int] = None, device: Optional[torch.device] = None) -> None:
        if batch_size is not None:
            self.batch_size = batch_size
        if device is not None:
            self.device = device
        self.next_pos = torch.zeros((self.batch_size,), dtype=torch.long, device=self.device)
        self.logical_seq_len = 0

    def advance_text_tokens(self, seq_len: int) -> torch.Tensor:
        """Allocate 3D M-RoPE positions `(3, B, seq_len)` for pure text tokens."""
        offsets = torch.arange(seq_len, dtype=torch.long, device=self.device).unsqueeze(0)
        pos_1d = self.next_pos.unsqueeze(1) + offsets  # (B, seq_len)
        self.next_pos = self.next_pos + seq_len
        self.logical_seq_len += seq_len
        return pos_1d.unsqueeze(0).expand(3, -1, -1).contiguous()

    def advance_multimodal_segment(
        self,
        input_ids: torch.Tensor,
        image_grid_thw: Optional[torch.Tensor] = None,
    ) -> SegmentPositionResult:
        """Allocate exact 3D M-RoPE positions for a multimodal token segment (batch_size >= 1).

        Args:
            input_ids: `(B, L_seg)` token IDs containing zero or more contiguous image spans
                marked by `image_token_id`.
            image_grid_thw: `(N_imgs_total, 3)` tensor of `(T, H, W)` pre-merge grid sizes.
        """
        bsz, seg_len = input_ids.shape
        device = input_ids.device
        if self.device != device or self.next_pos.shape[0] != bsz:
            self.device = device
            if self.next_pos.shape[0] != bsz:
                self.next_pos = self.next_pos[:1].expand(bsz).clone().to(device)
            else:
                self.next_pos = self.next_pos.to(device)

        pos_ids = torch.zeros((3, bsz, seg_len), dtype=torch.long, device=device)
        visual_spans: list[tuple[int, int, tuple[int, int, int]]] = []
        img_cursor = 0

        for b in range(bsz):
            st_idx = int(self.next_pos[b].item())
            ids_b = input_ids[b].detach().cpu().tolist()
            pos_t: list[int] = []
            pos_h: list[int] = []
            pos_w: list[int] = []
            idx = 0
            while idx < seg_len:
                if ids_b[idx] == self.image_token_id:
                    start = idx
                    while idx < seg_len and ids_b[idx] == self.image_token_id:
                        idx += 1
                    end = idx
                    n_img_tok = end - start
                    if image_grid_thw is None or img_cursor >= image_grid_thw.shape[0]:
                        raise ValueError("Found image_token_id in segment but image_grid_thw exhausted.")
                    t_raw, h_raw, w_raw = [int(v) for v in image_grid_thw[img_cursor].tolist()]
                    img_cursor += 1
                    llm_t = t_raw
                    llm_h = h_raw // self.spatial_merge_size
                    llm_w = w_raw // self.spatial_merge_size
                    if llm_t * llm_h * llm_w != n_img_tok:
                        raise ValueError(
                            f"Image token span ({n_img_tok}) != merged grid ({llm_t}x{llm_h}x{llm_w})"
                        )
                    if b == 0:
                        visual_spans.append((start, end, (llm_t, llm_h, llm_w)))
                    for tt in range(llm_t):
                        for hh in range(llm_h):
                            for ww in range(llm_w):
                                pos_t.append(st_idx + tt)
                                pos_h.append(st_idx + hh)
                                pos_w.append(st_idx + ww)
                    st_idx += max(llm_t, llm_h, llm_w)
                else:
                    pos_t.append(st_idx)
                    pos_h.append(st_idx)
                    pos_w.append(st_idx)
                    st_idx += 1
                    idx += 1

            pos_ids[0, b] = torch.tensor(pos_t, dtype=torch.long, device=device)
            pos_ids[1, b] = torch.tensor(pos_h, dtype=torch.long, device=device)
            pos_ids[2, b] = torch.tensor(pos_w, dtype=torch.long, device=device)
            self.next_pos[b] = st_idx

        self.logical_seq_len += seg_len
        return SegmentPositionResult(position_ids_3d=pos_ids, visual_spans=visual_spans)


def score_pages_with_bounds(
    q_tilde: torch.Tensor,
    q_pre: torch.Tensor,
    m_pre: torch.Tensor,
    M_pre: torch.Tensor,
    cos_bar: torch.Tensor,
    sin_bar: torch.Tensor,
    scorer_mode: ScorerMode = "ours_inv_mrope",
    m_post: Optional[torch.Tensor] = None,
    M_post: Optional[torch.Tensor] = None,
    query_chunk_size: int = 16,
    bound_mode: str = "hyperbox",
    normalize_per_query_softmax: bool = False,
    sink_lse: Optional[torch.Tensor] = None,
    query_agg_mode: str = "mean",
    ellipsoid_beta: float = 1.0,
    page_chunk_size: int = 128,
) -> torch.Tensor:
    """Compute per-query-head page scores of shape `(B, H_q, N_p)`.

    Supports two bound geometries over the exact same `[m, M]` directory (zero extra memory):
    - `hyperbox`: coordinate-wise L1 box upper bound `sum_d max(q_d * m_d, q_d * M_d)`
      (exact worst-case L_inf upper bound over the entire axis-aligned box).
    - `ellipsoid`: L2 ellipsoidal Cauchy-Schwarz bound `<q, (M+m)/2> + beta * ||q * (M-m)/2||_2`,
      eliminating the O(sqrt(D)) corner-slack inflation of 128-D visual boxes (parameter-free exact
      upper bound over the inscribed ellipsoid E(m, M) when beta=1.0; tighter estimator when 0 < beta < 1).
    """
    bsz, h_q, q_len, dim = q_tilde.shape
    h_kv = m_pre.shape[1]
    n_pages = m_pre.shape[2]
    gqa_group = h_q // h_kv
    if h_q % h_kv != 0:
        raise ValueError(f"H_q ({h_q}) must be divisible by H_kv ({h_kv})")

    inv_sqrt_d = 1.0 / (dim**0.5)
    q_tilde_f = q_tilde.float().view(bsz, h_kv, gqa_group, q_len, dim)
    q_pre_f = q_pre.float().view(bsz, h_kv, gqa_group, q_len, dim)
    m_pre_f = m_pre.float()  # (B, H_kv, N_p, D)
    M_pre_f = M_pre.float()
    cos_f = cos_bar.float()  # (B, N_p, D)
    sin_f = sin_bar.float()

    acc = torch.zeros((bsz, h_kv, gqa_group, n_pages), dtype=torch.float32, device=q_tilde.device)
    max_acc = torch.full(
        (bsz, h_kv, gqa_group, n_pages), float("-inf"), dtype=torch.float32, device=q_tilde.device
    )
    last_q_score: Optional[torch.Tensor] = None
    sink_lse_f = sink_lse.float() if sink_lse is not None else None

    def _agg_chunk(chunk_logits: torch.Tensor, start_idx: int, end_idx: int) -> None:
        # chunk_logits: (B, H_kv, G, Qc, N_p) already scaled by 1/sqrt(d)
        nonlocal acc, max_acc, last_q_score
        if normalize_per_query_softmax:
            if sink_lse_f is not None:
                # Calibrate visual page probability mass against GPU-resident Sink + Spatial Anchors
                # so non-visual syntactic heads & stopwords naturally receive near-zero weight!
                sink_chunk = sink_lse_f[:, :, :, start_idx:end_idx].unsqueeze(-1)
                vis_lse = torch.logsumexp(chunk_logits, dim=-1, keepdim=True)
                denom = torch.logaddexp(sink_chunk, vis_lse)
                vals = torch.exp(chunk_logits - denom)
            else:
                vals = torch.softmax(chunk_logits, dim=-1)
        else:
            vals = chunk_logits

        if query_agg_mode == "max_plus_last":
            max_acc = torch.maximum(max_acc, vals.max(dim=3).values)
            if end_idx == q_len:
                last_q_score = vals[:, :, :, -1, :]
        else:
            acc += vals.sum(dim=3)

    p_step = max(16, int(page_chunk_size))

    if scorer_mode in ("ours_inv_mrope", "rel_pos_exact_bounds"):
        # Q_hat^(p) = R_{-p_bar_p} Q_tilde (exact inverse M-RoPE on query!)
        # Page-tiled along N_p (p_step=128) to avoid multi-GiB 6-D (B, H_kv, G, Qc, N_p, D)
        # transient allocations on M=20 multi-image sessions while preserving bitwise-exact scores.
        for start in range(0, q_len, query_chunk_size):
            end = min(q_len, start + query_chunk_size)
            qc = q_tilde_f[:, :, :, start:end, :].unsqueeze(4)
            qc_rot = rotate_half(qc)
            chunk_logits = torch.empty(
                (bsz, h_kv, gqa_group, end - start, n_pages),
                dtype=torch.float32,
                device=q_tilde.device,
            )
            for p0 in range(0, n_pages, p_step):
                p1 = min(n_pages, p0 + p_step)
                cos_c = cos_f[:, None, None, None, p0:p1, :]
                sin_c = sin_f[:, None, None, None, p0:p1, :]
                q_hat = (qc * cos_c) - (qc_rot * sin_c)
                m_c = m_pre_f[:, :, p0:p1, :]
                M_c = M_pre_f[:, :, p0:p1, :]
                if bound_mode == "ellipsoid":
                    mid_c = (0.5 * (M_c + m_c)).unsqueeze(2).unsqueeze(3)
                    rad_c = (0.5 * (M_c - m_c)).unsqueeze(2).unsqueeze(3)
                    dot_mid = (q_hat * mid_c).sum(dim=-1)
                    l2_rad = ((q_hat * rad_c).pow(2).sum(dim=-1) + 1e-12).sqrt()
                    chunk_logits[:, :, :, :, p0:p1] = (dot_mid + float(ellipsoid_beta) * l2_rad) * inv_sqrt_d
                else:
                    m_exp = m_c.unsqueeze(2).unsqueeze(3)
                    M_exp = M_c.unsqueeze(2).unsqueeze(3)
                    chunk_logits[:, :, :, :, p0:p1] = (
                        torch.maximum(q_hat * m_exp, q_hat * M_exp).sum(dim=-1) * inv_sqrt_d
                    )
            _agg_chunk(chunk_logits, start, end)

    elif scorer_mode == "pre_rope_no_rot":
        # Pure Pre-RoPE scoring (drops spatial relative M-RoPE position!)
        for start in range(0, q_len, query_chunk_size):
            end = min(q_len, start + query_chunk_size)
            qc = q_pre_f[:, :, :, start:end, :].unsqueeze(4)
            chunk_logits = torch.empty(
                (bsz, h_kv, gqa_group, end - start, n_pages),
                dtype=torch.float32,
                device=q_tilde.device,
            )
            for p0 in range(0, n_pages, p_step):
                p1 = min(n_pages, p0 + p_step)
                m_c = m_pre_f[:, :, p0:p1, :]
                M_c = M_pre_f[:, :, p0:p1, :]
                if bound_mode == "ellipsoid":
                    mid_c = (0.5 * (M_c + m_c)).unsqueeze(2).unsqueeze(3)
                    rad_c = (0.5 * (M_c - m_c)).unsqueeze(2).unsqueeze(3)
                    dot_mid = (qc * mid_c).sum(dim=-1)
                    l2_rad = ((qc * rad_c).pow(2).sum(dim=-1) + 1e-12).sqrt()
                    chunk_logits[:, :, :, :, p0:p1] = (dot_mid + float(ellipsoid_beta) * l2_rad) * inv_sqrt_d
                else:
                    m_exp = m_c.unsqueeze(2).unsqueeze(3)
                    M_exp = M_c.unsqueeze(2).unsqueeze(3)
                    chunk_logits[:, :, :, :, p0:p1] = (
                        torch.maximum(qc * m_exp, qc * M_exp).sum(dim=-1) * inv_sqrt_d
                    )
            _agg_chunk(chunk_logits, start, end)

    elif scorer_mode == "post_rope_bbox":
        if m_post is None or M_post is None:
            raise ValueError("post_rope_bbox requires m_post and M_post.")
        mp_f = m_post.float()
        Mp_f = M_post.float()
        for start in range(0, q_len, query_chunk_size):
            end = min(q_len, start + query_chunk_size)
            qc = q_tilde_f[:, :, :, start:end, :].unsqueeze(4)
            chunk_logits = torch.empty(
                (bsz, h_kv, gqa_group, end - start, n_pages),
                dtype=torch.float32,
                device=q_tilde.device,
            )
            for p0 in range(0, n_pages, p_step):
                p1 = min(n_pages, p0 + p_step)
                m_c = mp_f[:, :, p0:p1, :]
                M_c = Mp_f[:, :, p0:p1, :]
                if bound_mode == "ellipsoid":
                    mid_c = (0.5 * (M_c + m_c)).unsqueeze(2).unsqueeze(3)
                    rad_c = (0.5 * (M_c - m_c)).unsqueeze(2).unsqueeze(3)
                    dot_mid = (qc * mid_c).sum(dim=-1)
                    l2_rad = ((qc * rad_c).pow(2).sum(dim=-1) + 1e-12).sqrt()
                    chunk_logits[:, :, :, :, p0:p1] = (dot_mid + float(ellipsoid_beta) * l2_rad) * inv_sqrt_d
                else:
                    m_exp = m_c.unsqueeze(2).unsqueeze(3)
                    M_exp = M_c.unsqueeze(2).unsqueeze(3)
                    chunk_logits[:, :, :, :, p0:p1] = (
                        torch.maximum(qc * m_exp, qc * M_exp).sum(dim=-1) * inv_sqrt_d
                    )
            _agg_chunk(chunk_logits, start, end)

    elif scorer_mode == "naive_rot_bounds":
        # Intentionally broken linear-algebra control (Ablation C):
        # Directly rotates interval endpoint vectors m_pre, M_pre by R_{+p_bar},
        # which breaks the element-wise upper bound when cos/sin flips signs!
        cos_k = cos_f.unsqueeze(1)  # (B, 1, N_p, D)
        sin_k = sin_f.unsqueeze(1)
        m_rot_all = apply_forward_mrope(m_pre_f, cos_k, sin_k)
        M_rot_all = apply_forward_mrope(M_pre_f, cos_k, sin_k)
        for start in range(0, q_len, query_chunk_size):
            end = min(q_len, start + query_chunk_size)
            qc = q_tilde_f[:, :, :, start:end, :].unsqueeze(4)
            chunk_logits = torch.empty(
                (bsz, h_kv, gqa_group, end - start, n_pages),
                dtype=torch.float32,
                device=q_tilde.device,
            )
            for p0 in range(0, n_pages, p_step):
                p1 = min(n_pages, p0 + p_step)
                m_rot = m_rot_all[:, :, p0:p1, :].unsqueeze(2).unsqueeze(3)
                M_rot = M_rot_all[:, :, p0:p1, :].unsqueeze(2).unsqueeze(3)
                chunk_logits[:, :, :, :, p0:p1] = (
                    torch.maximum(qc * m_rot, qc * M_rot).sum(dim=-1) * inv_sqrt_d
                )
            _agg_chunk(chunk_logits, start, end)

    else:
        raise ValueError(f"Unknown scorer_mode: {scorer_mode}")

    if query_agg_mode == "max_plus_last":
        assert last_q_score is not None
        out = 0.5 * max_acc + 0.5 * last_q_score
        return out.view(bsz, h_q, n_pages)

    acc = acc / float(max(1, q_len))
    return acc.view(bsz, h_q, n_pages)
