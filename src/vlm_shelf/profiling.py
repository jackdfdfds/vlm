"""Unified latency, non-blocking CUDA Event, and MiB/GiB memory profiling utilities.

Implements Section 零.3 & Section 三.3 of 实验具体安排与执行手册.md:
- Boundary timing (`SyncTimer`) is used ONLY around coarse turn/session boundaries.
- Intra-layer / group-entry sub-step timings (`routing`, `h2d`, `gather`) use
  `DeferredCudaEventLog` (non-blocking `torch.cuda.Event(enable_timing=True)` pairs
  settled AFTER the turn/session boundary sync has already completed — ZERO intra-layer
  `cuda.synchronize()` stalls!).
- All memory capacities use binary MiB / GiB (2^20 / 2^30 bytes).
"""
from __future__ import annotations

import contextlib
import sys
import time
from dataclasses import asdict, dataclass, field
from typing import Iterator, Optional

import torch

from vlm_shelf.env_utils import sync_device

if sys.platform != "win32":
    import resource
else:
    resource = None  # type: ignore[assignment]


def get_host_rss_gb() -> float:
    """Return process peak resident set size (RSS) in GiB (Linux/Unix)."""
    if sys.platform == "win32" or resource is None:
        return 0.0
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # On Linux ru_maxrss is in KiB (1024 bytes) -> GiB = KiB / (1024^2)
    return float(usage) / (1024.0 * 1024.0)


@dataclass
class TurnProfile:
    turn_idx: int
    ttft_ms: float = 0.0
    prefill_ms: float = 0.0
    decode_ms: float = 0.0
    routing_ms: float = 0.0
    h2d_transfer_ms: float = 0.0
    generated_tokens: int = 0
    pcie_transfer_mb: float = 0.0
    pcie_transfer_count: int = 0
    active_visual_pages: int = 0
    total_shelf_pages: int = 0

    @property
    def tpot_ms(self) -> float:
        if self.generated_tokens <= 1:
            return 0.0
        return self.decode_ms / float(self.generated_tokens - 1)


@dataclass
class SessionProfile:
    method: str
    device_type: str
    ttft_ms: float = 0.0
    total_prefill_ms: float = 0.0
    total_decode_ms: float = 0.0
    total_routing_ms: float = 0.0
    total_h2d_ms: float = 0.0
    session_e2e_ms: float = 0.0
    total_generated_tokens: int = 0
    live_visual_kv_mb: float = 0.0
    full_visual_kv_mb: float = 0.0
    cpu_shelf_mb: float = 0.0
    gpu_directory_mb: float = 0.0
    peak_gpu_mem_gb: float = 0.0
    peak_host_rss_gb: float = 0.0
    pcie_total_mb: float = 0.0
    pcie_transfer_count: int = 0
    pcie_overfetch_mb: float = 0.0
    head_overlap_pct: float = 100.0
    unique_pages_transferred: int = 0
    eta_gpu_measured: float = 1.0
    eta_gpu_theoretical: float = 1.0
    attn_backend: str = "sdpa"
    implementation_tag: str = "Same-Backbone PyTorch"
    turns: list[TurnProfile] = field(default_factory=list)

    @property
    def tpot_ms(self) -> float:
        decode_steps = sum(max(0, t.generated_tokens - 1) for t in self.turns)
        if decode_steps <= 0:
            return 0.0
        return self.total_decode_ms / float(decode_steps)

    @property
    def decode_tokens_per_sec(self) -> float:
        decode_steps = sum(max(0, t.generated_tokens - 1) for t in self.turns)
        if self.total_decode_ms <= 0 or decode_steps <= 0:
            return 0.0
        return float(decode_steps) / (self.total_decode_ms / 1000.0)

    def to_flat_dict(self) -> dict:
        d = asdict(self)
        d.pop("turns", None)
        d["tpot_ms"] = self.tpot_ms
        d["decode_tokens_per_sec"] = self.decode_tokens_per_sec
        return d


class SyncTimer:
    """Context manager performing CUDA-synchronized wall-clock timing at coarse boundaries ONLY."""

    def __init__(self, device: torch.device | str | None = None) -> None:
        self.device = device
        self.elapsed_ms: float = 0.0
        self._t0: float = 0.0

    def __enter__(self) -> "SyncTimer":
        sync_device(self.device)
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        sync_device(self.device)
        self.elapsed_ms = (time.perf_counter() - self._t0) * 1000.0


class DeferredCudaEventLog:
    """Zero-stall CUDA Event profiler settled ONLY at turn/session end (after boundary sync).

    Eliminates all intra-layer `cuda.synchronize()` calls inside group entries and page gathers.
    """

    def __init__(self, device: torch.device | str | None = None) -> None:
        self.device = torch.device(device) if device is not None else torch.device("cpu")
        self._use_cuda_events = bool(self.device.type == "cuda" and torch.cuda.is_available())
        self._cuda_pairs: list[tuple[str, torch.cuda.Event, torch.cuda.Event]] = []
        self._cpu_totals: dict[str, float] = {}

    @contextlib.contextmanager
    def record_span(
        self,
        category: str,
        stream: Optional[torch.cuda.Stream] = None,
    ) -> Iterator[None]:
        if self._use_cuda_events:
            st = stream if stream is not None else torch.cuda.current_stream(self.device)
            ev_s = torch.cuda.Event(enable_timing=True)
            ev_e = torch.cuda.Event(enable_timing=True)
            ev_s.record(st)
            try:
                yield
            finally:
                ev_e.record(st)
                self._cuda_pairs.append((category, ev_s, ev_e))
        else:
            t0 = time.perf_counter()
            try:
                yield
            finally:
                dt_ms = (time.perf_counter() - t0) * 1000.0
                self._cpu_totals[category] = self._cpu_totals.get(category, 0.0) + dt_ms

    def flush(self, synchronize_if_needed: bool = False) -> dict[str, float]:
        """Settle all pending spans into elapsed milliseconds by category and clear pending queue."""
        totals: dict[str, float] = dict(self._cpu_totals)
        self._cpu_totals.clear()
        if self._cuda_pairs:
            if synchronize_if_needed:
                sync_device(self.device)
            for cat, ev_s, ev_e in self._cuda_pairs:
                if not ev_e.query():
                    ev_e.synchronize()
                totals[cat] = totals.get(cat, 0.0) + float(ev_s.elapsed_time(ev_e))
            self._cuda_pairs.clear()
        return totals

    def reset(self) -> None:
        self._cuda_pairs.clear()
        self._cpu_totals.clear()


def reset_peak_memory(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)


def read_peak_gpu_mem_gb(device: torch.device) -> float:
    if device.type == "cuda" and torch.cuda.is_available():
        return float(torch.cuda.max_memory_allocated(device)) / (1024.0**3)
    return 0.0


def tensor_nbytes(t: torch.Tensor | None) -> int:
    if t is None:
        return 0
    return int(t.numel() * t.element_size())
