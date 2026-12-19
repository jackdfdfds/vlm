"""E5 observation at the Chapter 3 pinned gather boundary, without changing its operations.

One Meter per scheduling batch on a single CUDA device. Host and CUDA event times
are inclusive and non-additive. In particular T10 includes staging, any stream wait,
and copies. Only a separate Kineto sample describes actual DMA activity. Snapshots
measure PyTorch allocator usage and NVML samples whole-device usage (including
other processes). NVML can miss brief peaks. The utilization gauge uses the
driver's own rolling window. Profiler effective_gbps is decimal GB/s of actual
CUDA activity, normalized by the union of copy intervals, not a link counter.
"""
from contextlib import contextmanager, nullcontext
from functools import partial
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import perf_counter_ns
from weakref import ref, WeakMethod


def tensor_bytes(tensor):
    return 0 if tensor is None else int(tensor.numel()) * tensor.element_size()


def workspace_bytes(memory):
    """Allocated capacity. Do not add active capacity to logical active KV again."""
    def total(*containers):
        return sum(tensor_bytes(t) for seq in containers for t in seq)

    return dict(active_capacity_bytes=total(memory._active_buf_k.values(), memory._active_buf_v.values()),
                decode_capacity_bytes=total(memory.decode_ws._buf_k, memory.decode_ws._buf_v),
                pinned_staging_bytes=total(memory.staging.stage_k_slots, memory.staging.stage_v_slots))


def _intervals(events):
    merged = []
    for lo, hi in sorted(events):
        if not merged or lo > merged[-1][1]:
            merged.append((lo, hi))
        elif hi > merged[-1][1]:
            merged[-1] = (merged[-1][0], hi)
    return merged


def _duration(intervals):
    return sum(b-a for a, b in _intervals(intervals))


def _direction(event):
    name = event["name"].lower().replace(" ", "")
    if "htod" in name or "h2d" in name:
        return "h2d"
    if "dtoh" in name or "d2h" in name:
        return "d2h"


_MARKS = ("history_kv_h2d", "kv_h2d", "archive_d2h")


def inspect_trace(events, transfers):
    """Match host launch inside gather/ingest to CUDA activity by correlation ID.

    CPU time containment by itself cannot attribute asynchronous GPU operations.
    Kineto Chrome traces use microseconds. No credit for uncorrelated activity.
    """
    windows, launches, dma, kernels = {}, {}, [], []
    by_name = {"e5."+key: key for key in _MARKS}
    for e in events:
        if e.get("ph") != "X" or "dur" not in e:
            continue
        typ, name, t = e.get("cat", ""), e["name"], e["ts"]
        pair = t, t+e["dur"]
        if name in by_name:
            windows.setdefault(e["tid"], []).append((*pair, by_name[name]))
        elif typ == "gpu_memcpy" and _direction(e):
            dma.append(e)
        elif typ == "kernel":
            kernels.append(pair)
    for e in events:
        if (e.get("cat") not in ("cuda_driver", "cuda_runtime") or "memcpy" not in e["name"].lower()
                or e.get("ph") != "X"):
            continue
        cid = e.get("args", {}).get("correlation")
        if cid is None:
            continue
        for a, b, key in windows.get(e["tid"], ()):
            if a <= e["ts"] < b:
                if launches.setdefault(cid, key) != key:
                    raise ValueError("Ambiguous CUDA launch correlation")
                break
    result = dict(annotations=sum(map(len, windows.values())), launches=len(launches),
                  all_h2d_bytes=sum(e["args"].get("bytes", 0) for e in dma if _direction(e) == "h2d"))
    kernels = _intervals(kernels)
    kernel_us = _duration(kernels)
    for key in _MARKS:
        matched = [e for e in dma if launches.get(e["args"].get("correlation")) == key
                   and key.endswith(_direction(e))]
        spans = [(e["ts"], e["ts"]+e["dur"]) for e in matched]
        us = _duration(spans)
        overlap = max(0., min(us, us+kernel_us-_duration(kernels+spans)))
        expected = transfers.get(key, {}).get("bytes", 0)
        n = sum(e["args"].get("bytes", 0) for e in matched)
        status = ("not_exercised" if not expected and not matched else
                  "unavailable" if not matched or any("bytes" not in e["args"] for e in matched) else
                  "verified" if n == expected else "mismatch")
        result[key] = dict(status=status, expected_bytes=expected, events=len(matched),
                           bytes=n if status != "unavailable" else None,
                           dma_ms=us/1e3 if matched else None,
                           overlap_kernel_ms=overlap/1e3 if matched and kernels else None,
                           effective_gbps=n/(1e3*us) if us and status == "verified" else None)
    return result


class _Board:
    """Poll device memory and NVML's rolling utilization gauge. No CUDA sync."""
    def __init__(self, period):
        self.period = period
        self.start_bytes = self.peak = self.error = self.api = self.thread = None
        self.count, self.util = 0, []
        self.done = Event()

    def poll(self):
        n, h = self.api, self.handle
        try:
            used = int(n.nvmlDeviceGetMemoryInfo(h).used)
            if not self.count:
                self.start_bytes = used
            self.peak = max(self.peak or 0, used)
            self.count += 1
            self.util.append(int(n.nvmlDeviceGetUtilizationRates(h).gpu))
        except Exception as exc:
            self.error = type(exc).__name__

    def observe(self):
        while not self.done.wait(self.period):
            self.poll()

    def start(self, torch, device):
        try:
            import pynvml
            pynvml.nvmlInit()
            self.api = pynvml
            ident = getattr(torch.cuda.get_device_properties(device), "uuid", None)
            self.handle = None
            if ident:
                ident = str(ident)
                if not ident.startswith(("GPU-", "MIG-")):
                    ident = "GPU-"+ident
                try:
                    self.handle = pynvml.nvmlDeviceGetHandleByUUID(ident)
                except Exception:
                    pass  # Some torch versions expose UUID as an opaque value.
            if self.handle is None:
                idx = device.index if device.index is not None else torch.cuda.current_device()
                visible = os.environ.get("CUDA_VISIBLE_DEVICES")
                physical = visible.split(",")[idx].strip() if visible is not None else str(idx)
                self.handle = (pynvml.nvmlDeviceGetHandleByIndex(int(physical)) if physical.isdigit()
                               else pynvml.nvmlDeviceGetHandleByUUID(physical))
            self.poll()
            self.thread = Thread(target=self.observe, name="e5_nvml", daemon=True)
            self.thread.start()
        except Exception as exc:
            self.error = type(exc).__name__

    def finish(self):
        if self.thread is not None:
            self.done.set()
            self.thread.join()
            self.poll()
        if self.api is not None:
            self.api.nvmlShutdown()
        return dict(nvml_start_bytes=self.start_bytes, nvml_peak_bytes=self.peak,
                    nvml_util_pct=sum(self.util)/len(self.util) if self.util else None,
                    nvml_samples=self.count, nvml_util_samples=len(self.util),
                    nvml_period_ms=self.period*1e3, nvml_error=self.error)


class Meter:
    """Single-use. Attach after policy.reset. At the query call mark_turn(memory, 1).

    Memory methods are wrapped only on the request's own instance. Hooks and
    GPU events retain no CUDA tensors or policies. No synchronization inside span.
    """
    def __init__(self, device, profile=False, detailed=True, period_ms=10):
        if period_ms <= 0:
            raise ValueError("Positive NVML sample period required")
        self.device, self.profile, self.detailed = device, profile, detailed
        self._board = _Board(period_ms/1e3)
        self._stages, self._events, self._attached = {}, [], {}
        self._transfers = {name: dict(calls=0, bytes=0)
                           for name in (*_MARKS, "features_d2h", "indices_d2h", "history_indices_d2h")}
        self._trace = self._result = None

    def snapshot(self):
        cuda, d = self._torch.cuda, self.device
        return dict(allocated_bytes=cuda.memory_allocated(d), reserved_bytes=cuda.memory_reserved(d),
                    peak_allocated_bytes=cuda.max_memory_allocated(d),
                    peak_reserved_bytes=cuda.max_memory_reserved(d))

    def __enter__(self):
        import torch
        if hasattr(self, "_torch"):
            raise RuntimeError("Create a new Meter per scheduling batch")
        self._torch, self.device = torch, torch.device(self.device)
        if self.device.type != "cuda":
            raise ValueError("E5 requires CUDA")
        torch.cuda.synchronize(self.device)
        if self.profile:
            activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
            self._trace = torch.profiler.profile(activities=activities)
            self._trace.start()
        self._board.start(torch, self.device)
        torch.cuda.reset_peak_memory_stats(self.device)
        self._start = self.snapshot()
        return self

    def __exit__(self, typ, exc, tb):
        try:
            self._torch.cuda.synchronize(self.device)
            end = self.snapshot()
        finally:
            for state in self._attached.values():
                self._restore(state)
            self._attached.clear()
            nvml = self._board.finish()
            if self._trace is not None:
                self._trace.stop()
        if exc is not None:
            return
        for row, start, stop in self._events:
            row["gpu_ms"] += start.elapsed_time(stop)
        self._events.clear()
        observed = None
        if self._trace is not None:
            with TemporaryDirectory() as tmp:
                f = Path(tmp)/"gpu.json"
                self._trace.export_chrome_trace(str(f))
                observed = inspect_trace(json.loads(f.read_bytes())["traceEvents"], self._transfers)
            self._trace = None
        mem = dict(start_allocated_bytes=self._start["allocated_bytes"],
                   start_reserved_bytes=self._start["reserved_bytes"],
                   end_allocated_bytes=end["allocated_bytes"], end_reserved_bytes=end["reserved_bytes"],
                   peak_allocated_bytes=end["peak_allocated_bytes"],
                   peak_reserved_bytes=end["peak_reserved_bytes"], **nvml)
        self._result = dict(stages=self._stages, transfers=self._transfers, memory=mem, profiler=observed)

    def report(self):
        if self._result is None:
            raise RuntimeError("Read report after the successful Meter context")
        return self._result

    @contextmanager
    def span(self, name, gpu=True, stream=None):
        gpu = gpu and self.detailed
        row = self._stages.setdefault(name, dict(calls=0, cpu_ms=0., gpu_ms=0. if gpu else None))
        if gpu != (row["gpu_ms"] is not None):
            raise ValueError("Use distinct stage names for CPU-only and CUDA spans")
        if gpu:
            cuda = self._torch.cuda
            stream = stream if stream is not None else cuda.current_stream(self.device)
            first, last = cuda.Event(enable_timing=True), cuda.Event(enable_timing=True)
            first.record(stream)
        begin = perf_counter_ns()
        try:
            yield
        finally:
            row["cpu_ms"] += (perf_counter_ns()-begin)/1e6
            row["calls"] += 1
            if gpu:
                last.record(stream)
                self._events.append((row, first, last))

    def _count(self, name, n):
        if n < 0:
            raise ValueError("An archive cannot shrink during E5 image ingestion")
        if n:
            row = self._transfers.setdefault(name, dict(calls=0, bytes=0))
            row["bytes"] += n
            row["calls"] += 1

    def transfer(self, name, tensor):
        """Count a completed payload at a call site outside Chapter 3 hooks."""
        self._count(name, tensor_bytes(tensor))

    def _label(self, name):
        return self._torch.profiler.record_function("e5."+name) if self.profile else nullcontext()

    def _gather(self, state, original, *args, **kw):
        stream = kw.get("copy_stream", args[6] if len(args) > 6 else None)
        prefix = state["prefix"]
        key = prefix+"kv_h2d"
        # The two returned K/V views are exactly the destinations of the two
        # non-blocking staging copies. Their storage capacity can be larger.
        scope = self.span(prefix+"T10", stream=stream) if self.detailed else nullcontext()
        with self._label(key), scope:
            pair = original()(*args, **kw)
        for target in pair:
            if target.device.type != "cuda":
                raise ValueError("Expected CUDA destinations for visual KV")
            size = tensor_bytes(target)
            self._count(key, size)
            state["bytes"] += size
        return pair

    def _archive(self, state, original, *args, **kw):
        layer = kw.get("layer_idx", args[0] if args else None)
        mem = state["ref"]()
        if layer < mem.shallow_layers:
            return original()(*args, **kw)
        slots = (mem.cpu_shelf_k, mem.cpu_shelf_v)
        before = [tensor_bytes(slot[layer]) for slot in slots]
        scope = self.span("archive") if self.detailed else nullcontext()
        with self._label("archive_d2h"), scope:
            value = original()(*args, **kw)
        for slot, old in zip(slots, before):
            if slot[layer] is not None and slot[layer].device.type != "cpu":
                raise ValueError("Expected CPU archive")
            self._count("archive_d2h", tensor_bytes(slot[layer])-old)
        return value

    def _indices(self, state, original, *args, **kw):
        prefix = state["prefix"]
        indices = kw.get("page_indices", args[0] if args else None)
        scope = self.span(prefix+"indices", gpu=False) if self.detailed else nullcontext()
        with scope:
            result = original()(*args, **kw)
        if indices.device.type == "cuda":
            self.transfer(prefix+"indices_d2h", result[2])
        return result

    def _wait(self, state, original, slot):
        staging = state["ref"]().staging
        if not staging.slot_busy[slot % staging.num_slots]:
            return original()(slot)
        with self.span(state["prefix"]+"slot_wait", gpu=False):
            return original()(slot)

    @staticmethod
    def _restore(state):
        for owner, name, hook in state["hooks"]:
            target = owner()
            if target is not None and vars(target).get(name) is hook:
                delattr(target, name)
        state["hooks"].clear()

    def attach(self, memory):
        """Instance-only hooks. Default turn 0 = neutral image history."""
        if id(memory) in self._attached:
            raise ValueError("Memory already attached")
        state = dict(ref=ref(memory), hooks=[], prefix="history_", bytes=0)
        hooks = [(memory.staging, "gather_to_device", self._gather),
                 (memory, "ingest_image_layer_kv", self._archive),
                 (memory, "_expand_page_indices_to_token_indices_cpu", self._indices)]
        if self.detailed:
            hooks.append((memory.staging, "wait_slot", self._wait))
        try:
            for owner, name, handler in hooks:
                if name in vars(owner):
                    raise ValueError("Instance method already instrumented: "+name)
                hook = partial(handler, state, WeakMethod(getattr(owner, name)))
                setattr(owner, name, hook)
                state["hooks"].append((ref(owner), name, hook))
        except Exception:
            self._restore(state)
            raise
        self._attached[id(memory)] = state

    def _state(self, memory):
        state = self._attached.get(id(memory))
        if state is None or state["ref"]() is not memory:
            raise ValueError("Unattached request")
        return state

    def mark_turn(self, memory, turn):
        if turn not in (0, 1):
            raise ValueError("Expected history (0) or actual question (1)")
        self._state(memory)["prefix"] = "" if turn else "history_"

    def h2d(self, memory):
        """Cumulative actual K/V payload for both turns of this attached request."""
        return self._state(memory)["bytes"]

    def detach(self, memory):
        self._restore(self._state(memory))
        del self._attached[id(memory)]
