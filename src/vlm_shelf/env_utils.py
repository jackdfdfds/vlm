"""Device, attention-backend, and CUDA/CPU-safe pinned staging buffer utilities.

Implements Section 六 Rule 2 of 实验具体安排与执行手册.md:
- Pre-allocates a reusable CPU pinned staging buffer `cpu_pinned_stage`
- Gathers pages on CPU via `torch.index_select(..., out=stage_slice)` (NO fancy indexing!)
- Performs non-blocking H2D DMA copy on CUDA, and transparently runs in CPU-only mode
  (`无卡模式`) when `torch.cuda.is_available()` is False.
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from typing import Callable, Optional

import torch

_HAS_FLASH_ATTN_PKG = importlib.util.find_spec("flash_attn") is not None


def cuda_is_available() -> bool:
    return torch.cuda.is_available()


def sync_device(device: torch.device | str | None = None) -> None:
    if not torch.cuda.is_available():
        return
    if device is None:
        torch.cuda.synchronize()
    else:
        dev = torch.device(device)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)


def resolve_device(requested: str = "auto") -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev = torch.device(requested)
    if dev.type == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return dev


def resolve_dtype(dtype_name: str, device: torch.device) -> torch.dtype:
    mapping = {
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp16": torch.float16,
        "float16": torch.float16,
        "fp32": torch.float32,
        "float32": torch.float32,
    }
    dtype = mapping.get(dtype_name.lower(), torch.bfloat16)
    if device.type == "cpu" and dtype == torch.float16:
        # PyTorch CPU kernels support bfloat16/float32 far better than float16
        return torch.bfloat16
    return dtype


def resolve_attn_implementation(device: torch.device, prefer_eager: bool = False) -> str:
    """Choose best supported attention backend without breaking CPU-only mode."""
    if prefer_eager:
        return "eager"
    if device.type == "cuda" and torch.cuda.is_available():
        if _HAS_FLASH_ATTN_PKG:
            return "flash_attention_2"
        if hasattr(torch.backends.cuda, "enable_flash_sdp"):
            torch.backends.cuda.enable_flash_sdp(True)
        return "sdpa"
    return "sdpa"


def detect_attn_backend_name(
    device: torch.device,
    dtype: torch.dtype,
    has_past_mask: bool = False,
    use_flash_if_cuda: bool = True,
) -> str:
    """Report the exact runtime attention kernel path used by `sdpa_or_flash_attention`."""
    if has_past_mask:
        return "masked_sdpa"
    if (
        use_flash_if_cuda
        and _HAS_FLASH_ATTN_PKG
        and device.type == "cuda"
        and torch.cuda.is_available()
        and dtype in (torch.float16, torch.bfloat16)
    ):
        return "flash_attention_2"
    return "sdpa"


def resolve_model_path(model_hint: str) -> str:
    """Resolve model path from local /model cache, VLM_DATA_DIR, or HF repo ID."""
    p = Path(model_hint)
    if p.exists():
        return str(p)
    short = model_hint.split("/")[-1]
    for base in [
        Path("/root/vlm"),
        Path("/model/HuggingFace/Qwen"),
        Path("/model/ModelScope/Qwen"),
        Path(os.environ.get("VLM_DATA_DIR", "/root/vlm_data")) / "models",
    ]:
        cand = base / short
        if cand.exists() and any(cand.glob("*.safetensors")):
            return str(cand)
    return model_hint


def allocate_cpu_tensor(
    shape: tuple[int, ...],
    dtype: torch.dtype,
    pin_if_cuda: bool = True,
) -> torch.Tensor:
    """Allocate a CPU tensor with pin_memory=True ONLY when CUDA is available."""
    use_pin = bool(pin_if_cuda and torch.cuda.is_available())
    return torch.empty(shape, dtype=dtype, device="cpu", pin_memory=use_pin)


class PinnedStagingBuffer:
    """Reusable 2-slot Ping-Pong CPU pinned staging buffer to eliminate PyTorch 'fake async copy' trap.

    Never performs fancy indexing (`cpu_shelf[sel_pages]`), which silently creates an
    unpinned temporary tensor and turns `.copy_(..., non_blocking=True)` synchronous.
    Instead, alternates across `num_slots` (default 2) pre-allocated pinned CPU slots
    guarded by per-slot `torch.cuda.Event`s:
    - Synchronizes only the target slot's prior DMA event before overwriting it on CPU via
      `torch.index_select(..., out=stage_slice)`
    - Issues a single contiguous non-blocking H2D DMA copy and records the slot's event
      so Ping/Pong gathers on `copy_stream` can overlap with compute with zero data races.
    """

    def __init__(
        self,
        batch_size: int,
        num_kv_heads: int,
        max_tokens: int,
        head_dim: int,
        dtype: torch.dtype,
        num_slots: int = 2,
    ) -> None:
        self.batch_size = batch_size
        self.num_kv_heads = num_kv_heads
        self.max_tokens = max(1, max_tokens)
        self.head_dim = head_dim
        self.dtype = dtype
        self.num_slots = max(1, num_slots)
        self.is_pinned_enabled = torch.cuda.is_available()
        self.stage_k_slots: list[torch.Tensor] = [
            allocate_cpu_tensor(
                (batch_size, num_kv_heads, self.max_tokens, head_dim),
                dtype=dtype,
                pin_if_cuda=True,
            )
            for _ in range(self.num_slots)
        ]
        self.stage_v_slots: list[torch.Tensor] = [
            allocate_cpu_tensor(
                (batch_size, num_kv_heads, self.max_tokens, head_dim),
                dtype=dtype,
                pin_if_cuda=True,
            )
            for _ in range(self.num_slots)
        ]
        self.slot_events: list[Optional[torch.cuda.Event]] = [
            torch.cuda.Event() if self.is_pinned_enabled else None
            for _ in range(self.num_slots)
        ]
        self.slot_busy: list[bool] = [False] * self.num_slots
        self.gather_count = 0

    @property
    def stage_k(self) -> torch.Tensor:
        return self.stage_k_slots[0]

    @property
    def stage_v(self) -> torch.Tensor:
        return self.stage_v_slots[0]

    def wait_slot(self, slot: int) -> None:
        s = slot % self.num_slots
        ev = self.slot_events[s]
        if self.slot_busy[s] and ev is not None:
            ev.synchronize()
            self.slot_busy[s] = False

    def wait_all(self) -> None:
        for s in range(self.num_slots):
            self.wait_slot(s)

    def ensure_capacity(self, batch_size: int, num_tokens: int) -> None:
        if batch_size <= self.batch_size and num_tokens <= self.max_tokens:
            return
        # Drain any in-flight H2D DMA before reallocating pinned staging buffers
        self.wait_all()
        self.batch_size = max(self.batch_size, batch_size)
        self.max_tokens = max(self.max_tokens, num_tokens)
        self.stage_k_slots = [
            allocate_cpu_tensor(
                (self.batch_size, self.num_kv_heads, self.max_tokens, self.head_dim),
                dtype=self.dtype,
                pin_if_cuda=True,
            )
            for _ in range(self.num_slots)
        ]
        self.stage_v_slots = [
            allocate_cpu_tensor(
                (self.batch_size, self.num_kv_heads, self.max_tokens, self.head_dim),
                dtype=self.dtype,
                pin_if_cuda=True,
            )
            for _ in range(self.num_slots)
        ]

    def gather_to_device(
        self,
        shelf_k: torch.Tensor,
        shelf_v: torch.Tensor,
        token_indices_cpu: torch.Tensor,
        target_device: torch.device,
        dst_k: Optional[torch.Tensor] = None,
        dst_v: Optional[torch.Tensor] = None,
        copy_stream: Optional[torch.cuda.Stream] = None,
        slot: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather selected token indices from CPU shelf via `torch.index_select(..., out=...)`.

        Args:
            shelf_k, shelf_v: CPU tensors of shape `(B, H_kv, N_shelf, D)`.
            token_indices_cpu: 1D CPU LongTensor of shape `(K_tok,)` (shared across heads)
                OR 2D CPU LongTensor of shape `(H_kv, K_tok)` (per-KV-head selection).
            target_device: compute device (`cuda` or `cpu`).
            dst_k, dst_v: optional pre-allocated device destination buffers of shape `(B, H_kv, K_tok, D)`.
            copy_stream: optional CUDA copy stream for asynchronous H2D transfer.
            slot: Ping-Pong pinned staging slot index (`0` or `1`).
        """
        bsz, n_kv, _, dim = shelf_k.shape
        s = slot % self.num_slots
        if token_indices_cpu.ndim == 1:
            k_tok = int(token_indices_cpu.shape[0])
            self.ensure_capacity(bsz, k_tok)
            self.wait_slot(s)
            stage_k_view = self.stage_k_slots[s][:bsz, :, :k_tok, :]
            stage_v_view = self.stage_v_slots[s][:bsz, :, :k_tok, :]
            if k_tok > 0:
                torch.index_select(shelf_k, dim=2, index=token_indices_cpu, out=stage_k_view)
                torch.index_select(shelf_v, dim=2, index=token_indices_cpu, out=stage_v_view)
        elif token_indices_cpu.ndim == 2:
            # Per-KV-head selection: token_indices_cpu has shape (H_kv, K_tok)
            k_tok = int(token_indices_cpu.shape[1])
            self.ensure_capacity(bsz, k_tok)
            self.wait_slot(s)
            stage_k_view = self.stage_k_slots[s][:bsz, :, :k_tok, :]
            stage_v_view = self.stage_v_slots[s][:bsz, :, :k_tok, :]
            if k_tok > 0:
                for h in range(n_kv):
                    idx_h = token_indices_cpu[h]
                    torch.index_select(
                        shelf_k[:, h : h + 1, :, :],
                        dim=2,
                        index=idx_h,
                        out=stage_k_view[:, h : h + 1, :, :],
                    )
                    torch.index_select(
                        shelf_v[:, h : h + 1, :, :],
                        dim=2,
                        index=idx_h,
                        out=stage_v_view[:, h : h + 1, :, :],
                    )
        else:
            raise ValueError(f"Unsupported token_indices_cpu shape: {token_indices_cpu.shape}")

        self.gather_count += 1

        if dst_k is None or dst_v is None:
            dst_k = torch.empty(
                (bsz, n_kv, k_tok, dim), dtype=shelf_k.dtype, device=target_device
            )
            dst_v = torch.empty(
                (bsz, n_kv, k_tok, dim), dtype=shelf_v.dtype, device=target_device
            )
        else:
            dst_k = dst_k[:bsz, :, :k_tok, :]
            dst_v = dst_v[:bsz, :, :k_tok, :]

        if k_tok == 0:
            return dst_k, dst_v

        non_blocking = target_device.type == "cuda" and torch.cuda.is_available()
        ev = self.slot_events[s]
        if copy_stream is not None and non_blocking:
            cur_stream = torch.cuda.current_stream(target_device)
            copy_stream.wait_stream(cur_stream)
            with torch.cuda.stream(copy_stream):
                dst_k.copy_(stage_k_view, non_blocking=True)
                dst_v.copy_(stage_v_view, non_blocking=True)
                if ev is not None:
                    ev.record(copy_stream)
                    self.slot_busy[s] = True
            dst_k.record_stream(copy_stream)
            dst_v.record_stream(copy_stream)
        else:
            dst_k.copy_(stage_k_view, non_blocking=non_blocking)
            dst_v.copy_(stage_v_view, non_blocking=non_blocking)
            if non_blocking and ev is not None:
                ev.record(torch.cuda.current_stream(target_device))
                self.slot_busy[s] = True
        return dst_k, dst_v


class LayerDecodeWorkspace:
    """Pre-allocated contiguous per-layer KV workspace eliminating per-step `torch.cat` during decode.

    Implements Experiment Manual Section 零.3 & 三.3:
    - On the first decode call of a turn at layer `l`, materializes `[base_kv]` once into a reusable
      pre-allocated contiguous GPU buffer `(B, H_kv, capacity, D)`.
    - Every subsequent decode token (and turn-closing chat template tokens) writes IN-PLACE via
      slice `.copy_()` with ZERO `torch.cat` allocations across all decoder layers!
    - At turn end (`commit_turn`), extracts the contiguous newly appended decode slice once into
      persistent text KV storage and resets `_cur_len[l] = 0` while keeping the underlying GPU
      buffers allocated for reuse on the next turn.
    """

    def __init__(self, num_layers: int, grow_chunk: int = 128) -> None:
        self.num_layers = num_layers
        self.grow_chunk = max(16, int(grow_chunk))
        self._buf_k: list[Optional[torch.Tensor]] = [None] * num_layers
        self._buf_v: list[Optional[torch.Tensor]] = [None] * num_layers
        self._base_len: list[int] = [0] * num_layers
        self._cur_len: list[int] = [0] * num_layers
        self._active: list[bool] = [False] * num_layers

    def _ensure_capacity(
        self,
        layer_idx: int,
        needed: int,
        template: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, h_kv, _, dim = template.shape
        buf_k = self._buf_k[layer_idx]
        buf_v = self._buf_v[layer_idx]
        if (
            buf_k is None
            or buf_v is None
            or buf_k.shape[0] < bsz
            or buf_k.shape[1] != h_kv
            or buf_k.shape[2] < needed
            or buf_k.shape[3] != dim
            or buf_k.device != template.device
            or buf_k.dtype != template.dtype
        ):
            new_cap = max(needed + self.grow_chunk, (buf_k.shape[2] * 2) if buf_k is not None else 0)
            new_k = torch.empty((bsz, h_kv, new_cap, dim), dtype=template.dtype, device=template.device)
            new_v = torch.empty((bsz, h_kv, new_cap, dim), dtype=template.dtype, device=template.device)
            cur = self._cur_len[layer_idx]
            if buf_k is not None and buf_v is not None and cur > 0 and self._active[layer_idx]:
                new_k[:bsz, :, :cur, :].copy_(buf_k[:bsz, :, :cur, :])
                new_v[:bsz, :, :cur, :].copy_(buf_v[:bsz, :, :cur, :])
            self._buf_k[layer_idx] = new_k
            self._buf_v[layer_idx] = new_v
            return new_k, new_v
        return buf_k, buf_v

    def is_active(self, layer_idx: int) -> bool:
        return self._active[layer_idx]

    def step(
        self,
        layer_idx: int,
        get_base_kv_fn: Callable[[int], tuple[Optional[torch.Tensor], Optional[torch.Tensor]]],
        k_new: torch.Tensor,
        v_new: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Append `k_new, v_new` in-place into the contiguous workspace and return `(k_all, v_all, past_len)`."""
        bsz = int(k_new.shape[0])
        q_len = int(k_new.shape[2])
        if not self._active[layer_idx]:
            base_k, base_v = get_base_kv_fn(layer_idx)
            l_base = 0 if base_k is None else int(base_k.shape[2])
            buf_k, buf_v = self._ensure_capacity(layer_idx, l_base + q_len, k_new)
            if base_k is not None and base_v is not None and l_base > 0:
                buf_k[:bsz, :, :l_base, :].copy_(base_k)
                buf_v[:bsz, :, :l_base, :].copy_(base_v)
            self._base_len[layer_idx] = l_base
            self._cur_len[layer_idx] = l_base
            self._active[layer_idx] = True

        cur = self._cur_len[layer_idx]
        new_len = cur + q_len
        buf_k, buf_v = self._ensure_capacity(layer_idx, new_len, k_new)
        buf_k[:bsz, :, cur:new_len, :].copy_(k_new)
        buf_v[:bsz, :, cur:new_len, :].copy_(v_new)
        self._cur_len[layer_idx] = new_len
        return buf_k[:bsz, :, :new_len, :], buf_v[:bsz, :, :new_len, :], cur

    def update_prefix_slice(
        self,
        layer_idx: int,
        offset: int,
        k_slice: torch.Tensor,
        v_slice: torch.Tensor,
    ) -> None:
        """Overwrite an in-place visual KV slice inside an active decode workspace (e.g. ArkVale miss)."""
        if not self._active[layer_idx]:
            return
        buf_k = self._buf_k[layer_idx]
        buf_v = self._buf_v[layer_idx]
        if buf_k is None or buf_v is None:
            return
        bsz = int(k_slice.shape[0])
        slen = int(k_slice.shape[2])
        if offset + slen <= self._base_len[layer_idx]:
            buf_k[:bsz, :, offset : offset + slen, :].copy_(k_slice)
            buf_v[:bsz, :, offset : offset + slen, :].copy_(v_slice)

    def commit_turn(
        self,
        commit_layer_fn: Callable[[int, torch.Tensor, torch.Tensor], None],
        batch_size: int = 1,
    ) -> None:
        """Flush newly decoded tokens once per layer into persistent storage and deactivate workspace."""
        for l in range(self.num_layers):
            if not self._active[l]:
                continue
            b_len = self._base_len[l]
            c_len = self._cur_len[l]
            buf_k = self._buf_k[l]
            buf_v = self._buf_v[l]
            if c_len > b_len and buf_k is not None and buf_v is not None:
                new_k = buf_k[:batch_size, :, b_len:c_len, :].clone()
                new_v = buf_v[:batch_size, :, b_len:c_len, :].clone()
                commit_layer_fn(l, new_k, new_v)
            self._base_len[l] = 0
            self._cur_len[l] = 0
            self._active[l] = False

    def reset(self) -> None:
        for l in range(self.num_layers):
            self._buf_k[l] = None
            self._buf_v[l] = None
            self._base_len[l] = 0
            self._cur_len[l] = 0
            self._active[l] = False
