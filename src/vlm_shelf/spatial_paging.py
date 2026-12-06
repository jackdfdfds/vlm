"""2D Uniform Spatial Anchors and 2D Morton / Grid / 1D Spatial Paging (Chapter 3)."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from vlm_shelf.config import AnchorMode, PageMode


def morton_encode_2d(h: int, w: int) -> int:
    """Interleave bits of 2D grid coordinates (h, w) to produce a 2D Morton (Z-order) index."""
    code = 0
    bit = 0
    hh, ww = int(h), int(w)
    while (hh > 0) or (ww > 0):
        code |= ((ww & 1) << (2 * bit)) | ((hh & 1) << (2 * bit + 1))
        hh >>= 1
        ww >>= 1
        bit += 1
    return code


def _kd_split_exact_pages(indices: list[int], grid_w: int, page_size: int) -> list[list[int]]:
    """Recursive 2D balanced KD-bisection partitioning strictly by integer multiples of `page_size`.

    For total page count `P = ceil(N / page_size)`:
    - Base case (`P <= 1`): sorts tokens inside the leaf in local 2D Morton order.
    - Recursive step (`P > 1`): splits along the longer spatial axis (`span_h >= span_w` vs
      `span_w > span_h`) with left child size strictly forced to `n_left = (P // 2) * page_size`.
      When `N = P * page_size` (zero-pad aligned), mathematical induction guarantees EVERY leaf
      page has strictly `page_size` tokens (zero 15/17 remainders) and compact 2D bounding boxes
      with zero cross-quadrant straddling jumps.
    """
    n = len(indices)
    if n == 0:
        return []
    n_pages = (n + page_size - 1) // page_size
    if n_pages <= 1:
        return [sorted(indices, key=lambda idx: morton_encode_2d(idx // grid_w, idx % grid_w))]

    p_left = n_pages // 2
    n_left = p_left * page_size  # Strictly an integer multiple of page_size (e.g., 16)!

    rows = [idx // grid_w for idx in indices]
    cols = [idx % grid_w for idx in indices]
    span_h = max(rows) - min(rows)
    span_w = max(cols) - min(cols)
    if span_h >= span_w:
        ordered = sorted(indices, key=lambda idx: (idx // grid_w, idx % grid_w))
    else:
        ordered = sorted(indices, key=lambda idx: (idx % grid_w, idx // grid_w))

    return (
        _kd_split_exact_pages(ordered[:n_left], grid_w, page_size)
        + _kd_split_exact_pages(ordered[n_left:], grid_w, page_size)
    )


def _compute_right_neighbor_pages(
    centroids_3d: torch.Tensor,
    page_h: int,
    page_w: int,
) -> torch.Tensor:
    """For each 2D page `p`, find its immediate horizontal right-hand neighbor page in the same row band."""
    n_pages = int(centroids_3d.shape[1])
    nbrs = torch.full((n_pages,), -1, dtype=torch.long)
    if n_pages <= 1:
        return nbrs
    h_vals = centroids_3d[1].tolist()
    w_vals = centroids_3d[2].tolist()
    max_dh = max(2.5, 0.75 * float(page_h))
    max_dw = max(6.5, 2.0 * float(page_w))
    for p in range(n_pages):
        best_q = -1
        best_score = float("inf")
        hp, wp = h_vals[p], w_vals[p]
        for q in range(n_pages):
            if q == p:
                continue
            dh = abs(h_vals[q] - hp)
            dw = w_vals[q] - wp
            if dh <= max_dh and 0.5 < dw <= max_dw:
                # Prefer horizontally closest page on the exact same reading row
                dist = dw + 0.5 * dh
                if dist < best_score:
                    best_score = dist
                    best_q = q
        nbrs[p] = best_q
    return nbrs


def select_spatial_anchors(
    grid_h: int,
    grid_w: int,
    rho_a: float,
    mode: AnchorMode = "uniform_2d",
    page_tokens: int = 16,
    align_remainder: bool = True,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select GPU-resident 2D spatial anchor token indices and complementary non-anchor indices.

    Implements Thesis Proposal Section 3.2.1 & Experiment Manual Section 六 Rule 3:
    - `uniform_2d`: Spatially uniform 2D lattice covering the image to anchor M-RoPE geometry.
    - When `align_remainder=True` and `mode != "none"` and `rho_a > 0`, micro-adjusts
      `K_anchor` so `N_rem = N_v - K_anchor` is strictly divisible by `page_tokens` (16),
      guaranteeing zero dummy padding tokens and 100% FlashAttention-2 compatibility.

    Returns:
        `(anchor_indices, non_anchor_indices)`: Sorted 1D CPU LongTensors partitioning `[0, N_v)`.
    """
    n_v = grid_h * grid_w
    if n_v == 0:
        empty = torch.empty((0,), dtype=torch.long)
        return empty, empty

    if mode == "none" or rho_a <= 0.0:
        return torch.empty((0,), dtype=torch.long), torch.arange(n_v, dtype=torch.long)

    target_k = int(round(n_v * float(rho_a)))
    target_k = max(1, min(n_v, target_k))

    if align_remainder and page_tokens > 1 and n_v >= page_tokens:
        # Micro-adjust K_anchor so (n_v - K_anchor) % page_tokens == 0
        rem_target = n_v - target_k
        rem_down = (rem_target // page_tokens) * page_tokens
        rem_up = rem_down + page_tokens
        candidates = []
        for rem_cand in (rem_down, rem_up):
            k_cand = n_v - rem_cand
            if 1 <= k_cand <= n_v:
                candidates.append(k_cand)
        if candidates:
            target_k = min(candidates, key=lambda k: (abs(k - target_k), k))
    elif align_remainder and n_v < page_tokens:
        # Tiny image smaller than one page: keep all tokens as anchors
        target_k = n_v

    if target_k >= n_v:
        return torch.arange(n_v, dtype=torch.long), torch.empty((0,), dtype=torch.long)

    if mode == "random":
        rng = np.random.default_rng(seed)
        chosen = np.sort(rng.choice(n_v, size=target_k, replace=False))
        anchor_idx = torch.tensor(chosen, dtype=torch.long)
    elif mode == "uniform_2d":
        # Choose a 2D lattice (n_rows, n_cols) matching aspect ratio H:W
        aspect = float(grid_h) / float(max(1, grid_w))
        n_rows = max(1, min(grid_h, int(round(math.sqrt(target_k * aspect)))))
        n_cols = max(1, min(grid_w, int(math.ceil(target_k / float(n_rows)))))
        while n_rows * n_cols < target_k:
            if n_rows < grid_h and (n_rows / float(grid_h)) <= (n_cols / float(grid_w)):
                n_rows += 1
            elif n_cols < grid_w:
                n_cols += 1
            else:
                break

        row_coords = np.linspace(0, grid_h - 1, num=n_rows)
        col_coords = np.linspace(0, grid_w - 1, num=n_cols)
        rows = np.unique(np.round(row_coords).astype(int))
        cols = np.unique(np.round(col_coords).astype(int))

        lattice: list[int] = []
        for r in rows:
            for c in cols:
                lattice.append(int(r * grid_w + c))
        lattice = sorted(set(lattice))

        if len(lattice) > target_k:
            # Uniformly subsample the lattice preserving endpoints/corners
            pick = np.round(np.linspace(0, len(lattice) - 1, num=target_k)).astype(int)
            # Deduplicate if rounding collides
            pick_list = sorted(set(pick.tolist()))
            if len(pick_list) < target_k:
                missing = [i for i in range(len(lattice)) if i not in set(pick_list)]
                pick_list = sorted(pick_list + missing[: target_k - len(pick_list)])
            chosen = [lattice[i] for i in pick_list[:target_k]]
        elif len(lattice) < target_k:
            chosen_set = set(lattice)
            # Fill remaining slots uniformly across the full grid
            remaining = [i for i in range(n_v) if i not in chosen_set]
            need = target_k - len(lattice)
            fill_pos = np.round(np.linspace(0, len(remaining) - 1, num=need)).astype(int)
            extras = [remaining[p] for p in sorted(set(fill_pos.tolist()))]
            for r_idx in remaining:
                if len(extras) >= need:
                    break
                if r_idx not in extras:
                    extras.append(r_idx)
            chosen = sorted(lattice + extras[:need])
        else:
            chosen = lattice

        anchor_idx = torch.tensor(chosen, dtype=torch.long)
    else:
        raise ValueError(f"Unknown anchor mode: {mode}")

    mask = torch.ones((n_v,), dtype=torch.bool)
    mask[anchor_idx] = False
    non_anchor_idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
    return anchor_idx, non_anchor_idx


@dataclass
class SpatialPageLayout:
    """Page layout metadata for a single image's non-anchor visual tokens."""

    grid_h: int
    grid_w: int
    page_mode: PageMode
    page_size: int
    use_valid_mask: bool
    anchor_indices: torch.Tensor        # (K_anchor,) local indices in [0, N_v)
    page_token_indices: torch.Tensor    # (N_pages, page_size) local indices in [0, N_v), -1 for invalid pad
    valid_mask: torch.Tensor            # (N_pages, page_size) bool
    page_centroids_3d: torch.Tensor     # (3, N_pages) float32 exact valid centroid (t, h, w)
    right_neighbor_page: torch.Tensor   # (N_pages,) long, immediate horizontal right-neighbor page or -1
    # Exact 2D centroid residual distribution stats across all valid page tokens (Ablation B)
    dh_mean: float = 0.0
    dh_p95: float = 0.0
    dh_max: float = 0.0
    dw_mean: float = 0.0
    dw_p95: float = 0.0
    dw_max: float = 0.0
    is_tiny_all_anchor: bool = False

    @property
    def num_pages(self) -> int:
        return int(self.page_token_indices.shape[0])

    @property
    def num_padded_slots(self) -> int:
        return int((~self.valid_mask).sum().item())


def build_spatial_page_layout(
    grid_h: int,
    grid_w: int,
    pos_ids_3d: torch.Tensor,
    rho_a: float = 0.08,
    anchor_mode: AnchorMode = "uniform_2d",
    page_mode: PageMode = "morton_2d",
    page_h: int = 4,
    page_w: int = 4,
    use_valid_mask: bool = True,
    align_remainder: bool = True,
    seed: int = 42,
    coarse_num_pages: int = 10,
    fixed_page_size: int | None = None,
) -> SpatialPageLayout:
    """Partition an image's `(grid_h * grid_w)` visual tokens into GPU anchors + CPU 2D pages.

    Args:
        grid_h, grid_w: Post-merge 2D spatial grid dimensions (`H_merged, W_merged`).
        pos_ids_3d: `(3, N_v)` Long/Float M-RoPE coordinates `(t, h, w)` for this image.
        rho_a: Spatial anchor ratio.
        anchor_mode: `uniform_2d`, `random`, or `none`.
        page_mode: `morton_2d` (KD-P zero-pad + Morton), `grid_2d` (rectangular tiles),
            `raster_1d` (1D sequential), or `coarse_image` (coarse whole/sub-image summary blocks).
        page_h, page_w: 2D page height/width (page_size = page_h * page_w; swept over P in {4, 16, 64}).
        use_valid_mask: If False (Ablation B control), boundary pad slots are treated as valid zero tokens.
        align_remainder: Micro-adjust anchor count so `N_rem % page_size == 0` in `morton_2d`/`raster_1d`.
        coarse_num_pages: Target coarse blocks per image when `page_mode == "coarse_image"`.
    """
    n_v = grid_h * grid_w
    if page_mode == "coarse_image":
        if fixed_page_size is not None and fixed_page_size > 0:
            page_size = int(fixed_page_size)
        else:
            n_blk = max(1, int(coarse_num_pages))
            # Compute uniform block size so K=1 coarse block ~= 1/n_blk of non-anchor tokens
            est_rem = max(1, int(round(n_v * max(0.0, 1.0 - (0.0 if anchor_mode == "none" else rho_a)))))
            page_size = max(1, int(math.ceil(est_rem / float(n_blk))))
        do_align = False
    else:
        page_size = page_h * page_w
        do_align = bool(align_remainder and page_mode in ("morton_2d", "raster_1d"))

    anchor_idx, non_anchor_idx = select_spatial_anchors(
        grid_h=grid_h,
        grid_w=grid_w,
        rho_a=rho_a,
        mode=anchor_mode,
        page_tokens=page_size,
        align_remainder=do_align,
        seed=seed,
    )

    pos_cpu = pos_ids_3d.detach().cpu().float()  # (3, N_v)

    if non_anchor_idx.numel() == 0:
        return SpatialPageLayout(
            grid_h=grid_h,
            grid_w=grid_w,
            page_mode=page_mode,
            page_size=page_size,
            use_valid_mask=use_valid_mask,
            anchor_indices=anchor_idx,
            page_token_indices=torch.empty((0, page_size), dtype=torch.long),
            valid_mask=torch.empty((0, page_size), dtype=torch.bool),
            page_centroids_3d=torch.empty((3, 0), dtype=torch.float32),
            right_neighbor_page=torch.empty((0,), dtype=torch.long),
            is_tiny_all_anchor=(n_v > 0),
        )

    pages_idx_list: list[list[int]] = []
    pages_valid_list: list[list[bool]] = []

    if page_mode == "morton_2d":
        kd_leaves = _kd_split_exact_pages(non_anchor_idx.tolist(), grid_w=grid_w, page_size=page_size)
        for chunk in kd_leaves:
            valid = [True] * len(chunk)
            if len(chunk) < page_size:
                pad_len = page_size - len(chunk)
                chunk = chunk + [-1] * pad_len
                valid = valid + [False] * pad_len
            pages_idx_list.append(chunk)
            pages_valid_list.append(valid)

    elif page_mode in ("raster_1d", "coarse_image"):
        rem_sorted = non_anchor_idx.tolist()
        for start in range(0, len(rem_sorted), page_size):
            chunk = rem_sorted[start : start + page_size]
            valid = [True] * len(chunk)
            if len(chunk) < page_size:
                pad_len = page_size - len(chunk)
                chunk = chunk + [-1] * pad_len
                valid = valid + [False] * pad_len
            pages_idx_list.append(chunk)
            pages_valid_list.append(valid)

    elif page_mode == "grid_2d":
        anchor_set = set(anchor_idx.tolist())
        n_tiles_h = int(math.ceil(grid_h / float(page_h)))
        n_tiles_w = int(math.ceil(grid_w / float(page_w)))
        for th in range(n_tiles_h):
            h0 = th * page_h
            h1 = min(grid_h, h0 + page_h)
            for tw in range(n_tiles_w):
                w0 = tw * page_w
                w1 = min(grid_w, w0 + page_w)
                chunk: list[int] = []
                for hh in range(h0, h1):
                    for ww in range(w0, w1):
                        tok_i = hh * grid_w + ww
                        if tok_i not in anchor_set:
                            chunk.append(tok_i)
                if not chunk:
                    continue
                valid = [True] * len(chunk)
                if len(chunk) < page_size:
                    pad_len = page_size - len(chunk)
                    chunk = chunk + [-1] * pad_len
                    valid = valid + [False] * pad_len
                pages_idx_list.append(chunk)
                pages_valid_list.append(valid)
    else:
        raise ValueError(f"Unknown page_mode: {page_mode}")

    page_token_indices = torch.tensor(pages_idx_list, dtype=torch.long)
    valid_mask = torch.tensor(pages_valid_list, dtype=torch.bool)

    # Compute exact 3D page centroid coordinates (t_bar, h_bar, w_bar) & per-axis residual stats
    n_pages = page_token_indices.shape[0]
    centroids = torch.zeros((3, n_pages), dtype=torch.float32)
    dh_all: list[torch.Tensor] = []
    dw_all: list[torch.Tensor] = []
    for p in range(n_pages):
        idx_p = page_token_indices[p]
        val_p = valid_mask[p]
        valid_ids = idx_p[val_p]
        if valid_ids.numel() == 0:
            continue
        if use_valid_mask:
            centroids[:, p] = pos_cpu[:, valid_ids].mean(dim=-1)
        else:
            # Hard zero-pad control: divides sum by full page_size (distorts boundary centroids!)
            centroids[:, p] = pos_cpu[:, valid_ids].sum(dim=-1) / float(page_size)
        dh_all.append((pos_cpu[1, valid_ids] - centroids[1, p]).abs())
        dw_all.append((pos_cpu[2, valid_ids] - centroids[2, p]).abs())

    if dh_all:
        dh_cat = torch.cat(dh_all, dim=0)
        dw_cat = torch.cat(dw_all, dim=0)
        dh_mean = float(dh_cat.mean().item())
        dh_p95 = float(torch.quantile(dh_cat, 0.95).item())
        dh_max = float(dh_cat.max().item())
        dw_mean = float(dw_cat.mean().item())
        dw_p95 = float(torch.quantile(dw_cat, 0.95).item())
        dw_max = float(dw_cat.max().item())
    else:
        dh_mean = dh_p95 = dh_max = dw_mean = dw_p95 = dw_max = 0.0

    right_nbr = _compute_right_neighbor_pages(centroids, page_h=page_h, page_w=page_w)

    return SpatialPageLayout(
        grid_h=grid_h,
        grid_w=grid_w,
        page_mode=page_mode,
        page_size=page_size,
        use_valid_mask=use_valid_mask,
        anchor_indices=anchor_idx,
        page_token_indices=page_token_indices,
        valid_mask=valid_mask,
        page_centroids_3d=centroids,
        right_neighbor_page=right_nbr,
        dh_mean=dh_mean,
        dh_p95=dh_p95,
        dh_max=dh_max,
        dw_mean=dw_mean,
        dw_p95=dw_p95,
        dw_max=dw_max,
        is_tiny_all_anchor=False,
    )
