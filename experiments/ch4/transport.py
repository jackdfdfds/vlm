"""Physical page replay for chapter 4, independent of model inference.

Pack only directory Top-K page IDs (no image, prompt, answer or weights):
  python -m experiments.ch4.transport --source outputs/raw/dev8 --pack pages.npz
Check preparation without torch or CUDA:
  python -m experiments.ch4.transport --source pages.npz --plan-only
On a dedicated CUDA device, use --smoke first, then run e.g.:
  python -m experiments.ch4.transport --source pages.npz --out replay.json \
      --steps 12 --repeats 3 --batch 8

The addresses follow Full-trajectory replay. The payload and compute are synthetic.
Only active slots and two transfer buffers are on the GPU. Routing, index return
and decoding are excluded. Each group starts after the preceding group completes.
"""
import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import statistics
import time

import numpy as np


GROUPS, LAYERS, HEADS = 4, 8, 8
SHAPE = (2, 4, 128)  # per head: K and V, P=4, D=128
PAGE_BYTES = 2 * int(np.prod(SHAPE))  # BF16


@dataclass
class Trajectory:
    pages: np.ndarray  # checkpoint, group, head, k
    capacity: int

    def check(self):
        p = self.pages
        if (p.ndim != 4 or p.shape[1:3] != (GROUPS, HEADS)
                or not p.shape[0] or not p.shape[3] or p.dtype.kind not in "iu"
                or p.min() < 0 or p.max() >= self.capacity
                or np.any(np.diff(np.sort(p, axis=-1), axis=-1) == 0)):
            raise ValueError("Invalid page trajectory")
        return self


def load(source):
    if source.is_dir():
        result = []
        for file in sorted(source.glob("*.npz"), key=lambda p: p.stem.zfill(8)):
            if not file.stem.isdecimal():
                continue
            k = json.loads(file.with_suffix(".json").read_text(encoding="utf-8"))["k"]
            with np.load(file, allow_pickle=False) as arrays:
                scores = arrays["trace"][:, :, 0]
                if not np.isfinite(scores).all() or not 1 <= k <= scores.shape[-1]:
                    raise ValueError(f"Invalid scores or budget in {file}")
                ids = np.argsort(-scores, axis=-1, kind="stable")[..., :k]
                result.append(Trajectory(ids.astype(np.int32), scores.shape[-1]).check())
    else:
        with np.load(source, allow_pickle=False) as a:
            result = [Trajectory(a[f"pages{i}"], int(n)).check()
                      for i, n in enumerate(a["capacities"])]
    if not result:
        raise ValueError("No trajectories found")
    return result


def pack(traces, dest):
    with dest.open("xb") as f:
        np.savez_compressed(f, capacities=[t.capacity for t in traces],
                            **{f"pages{i}": t.pages for i, t in enumerate(traces)})


def stable_slots(before, target):
    """Keep hits in place. Fill evicted slots with misses in target rank order."""
    hit = before[:, None] == target[None, :]
    updated = before.copy()
    updated[~hit.any(axis=1)] = target[~hit.any(axis=0)]
    return updated


@dataclass
class Schedule:
    initial: np.ndarray  # [G, active slots]; each value indexes a CPU bank row
    states: list         # sequence of [G, active slots] after a checkpoint
    due: list            # per-step boolean masks over active slots
    bank_rows: int

    def transfers(self, policy):
        before = self.initial
        for after, due in zip(self.states, self.due):
            mask = after != before
            if policy == "P":  # synchronous entire due set
                mask[:] = due
            elif policy == "R":  # asynchronous delta + redundant reload for non-due
                mask |= ~due
            elif policy not in ("D", "A"):
                raise ValueError("Unknown transport policy")
            for g in range(GROUPS):
                dst = np.flatnonzero(mask[g]).astype(np.int64)
                yield g, after[g, dst], dst, after[g]
            before = after

    def payload(self, policy):
        return sum(len(src) for _, src, _, _ in self.transfers(policy)) * LAYERS * PAGE_BYTES


def schedule(traces, steps=0, fraction=100):
    """One distinct CPU address range per request and KV head, even for replicas."""
    batch = len(traces)
    if (not batch or steps < 0 or fraction not in (25, 50, 100)
            or batch * fraction % 100):
        raise ValueError("Invalid schedule dimensions or due fraction")
    width = batch * fraction // 100
    base, banks = 0, []
    for tr in traces:
        offset = base + np.arange(HEADS, dtype=np.int64) * tr.capacity
        banks.append((tr.pages + offset[None, None, :, None]).reshape(len(tr.pages), GROUPS, -1))
        base += HEADS * tr.capacity
    init = np.concatenate([p[0] for p in banks], axis=1)
    states, eligible = [], []
    pos = [0] * batch
    current = init
    while steps == 0 or len(states) < steps:
        due = np.zeros(batch, dtype=bool)
        due[(len(states) * width + np.arange(width)) % batch] = True
        if any(pos[j] + 1 >= len(banks[j]) for j in np.flatnonzero(due)):
            break
        target_slots, mask, col = [], [], 0
        for j, pages in enumerate(banks):
            size = pages.shape[-1]
            before = current[:, col:col+size]
            if due[j]:
                pos[j] += 1
                target = pages[pos[j]]
                after = np.stack([stable_slots(a, b) for a, b in zip(before, target)])
            else:
                after = before
            target_slots.append(after)
            col += size
            mask.extend([due[j]] * size)
        current = np.concatenate(target_slots, axis=1)
        states.append(current)
        eligible.append(np.asarray(mask))
    return Schedule(init, states, eligible, base)


def plan_summary(traces):
    result = []
    for i, tr in enumerate(traces):
        plan = schedule([tr])
        result.append(dict(case=i, checkpoints=len(plan.states), k=tr.pages.shape[-1],
                           initial_bytes=plan.initial.size * PAGE_BYTES * LAYERS,
                           full_bytes=plan.payload("P"), delta_bytes=plan.payload("D")))
    return result


def intersection(transfers, compute):
    """Total intersection in ms of two ordered, internally disjoint interval lists."""
    j, total = 0, 0.0
    for start, end in transfers:
        while j < len(compute) and compute[j][1] <= start:
            j += 1
        for left, right in compute[j:]:
            if left >= end:
                break
            total += max(0.0, min(end, right) - max(start, left))
    return total


class Replay:
    """Use real host KV, device cache, pinned staging and a separate copy stream."""
    def __init__(self, torch, plan, args):
        self.t, self.plan, self.args = torch, plan, args
        self.copy_stream = torch.cuda.Stream()
        self.compute_stream = torch.cuda.current_stream()
        slots = plan.initial.shape[-1]
        self.bank = torch.empty((GROUPS, LAYERS, plan.bank_rows, *SHAPE),
                                dtype=torch.bfloat16).uniform_(-1, 1)
        self.live = torch.empty((GROUPS, LAYERS, slots, *SHAPE), dtype=torch.bfloat16, device="cuda")
        self.host = torch.empty((2, slots, *SHAPE), dtype=torch.bfloat16, pin_memory=True)
        self.dev = torch.empty_like(self.host, device="cuda")
        self.checksum = torch.empty((GROUPS, LAYERS, *SHAPE), device="cuda", dtype=torch.float32)
        self.a, self.b, self.c = [torch.randn(args.gemm_size, args.gemm_size,
                                             dtype=torch.bfloat16, device="cuda") for _ in range(3)]
        if self.host.element_size() * self.host[0, 0].numel() != PAGE_BYTES or not self.host.is_pinned():
            raise RuntimeError("Bad staging buffers")
        # Allocate and warm timing events once. Origin and five stamps per layer.
        self.events = [torch.cuda.Event(enable_timing=True) for _ in range(1 + LAYERS * 5)]
        for e in self.events:
            e.record()
        self.events[-1].synchronize()

    def reset(self):
        for g, src in enumerate(self.plan.initial):
            self.live[g].copy_(self.bank[g].index_select(1, self.t.from_numpy(src)))
        self.compute_stream.synchronize()

    def group(self, group, src, dst, overlap, verify, snapshot):
        t = self.t
        size = len(src)
        copy, compute = self.copy_stream, self.compute_stream
        origin = self.events[0]
        # Compute waits on all previous copies, including scatter, before a new group.
        start = time.perf_counter()
        origin.record(compute)
        gather_ms = 0.0
        for l in range(LAYERS):
            slot = l % 2
            begin, copied, ready, work, done = self.events[l*5+1:l*5+6]
            if size:
                if l >= 2:
                    # Never overwrite pinned data while DMA is reading that buffer.
                    self.events[(l-2)*5+2].synchronize()
                tick = time.perf_counter()
                t.index_select(self.bank[group, l], 0, src, out=self.host[slot, :size])
                gather_ms += (time.perf_counter() - tick) * 1000
            # Same double staging and CPU gather for all modes. Only the permitted
            # H2D + scatter overlap changes: D waits for prior compute completion,
            # A may transfer layer l while the preceding layer computes.
            dependency = origin if l == 0 else self.events[l*5 - int(overlap)]
            with t.cuda.stream(copy):
                copy.wait_event(dependency)
                begin.record(copy)
                if size:
                    self.dev[slot, :size].copy_(self.host[slot, :size], non_blocking=True)
                copied.record(copy)
                if size:
                    self.live[group, l].index_copy_(0, dst, self.dev[slot, :size])
                ready.record(copy)
            compute.wait_event(ready)
            work.record(compute)
            # Read the actual resident data, then apply a controlled arithmetic load.
            t.sum(self.live[group, l], dim=0, dtype=t.float32, out=self.checksum[group, l])
            for _ in range(self.args.gemms):
                t.mm(self.a, self.b, out=self.c)
            done.record(compute)
        done.synchronize()
        wall = (time.perf_counter() - start) * 1000
        if verify:
            expected = self.bank[group].index_select(1, t.from_numpy(snapshot))
            if not t.equal(self.live[group].cpu(), expected):
                raise AssertionError("Device KV mismatch against full host gather")
            # Re-read on device after synchronization to detect premature consumption.
            for l in range(LAYERS):
                if not t.equal(self.checksum[group, l], self.live[group, l].sum(0, dtype=t.float32)):
                    raise AssertionError("Consumer saw stale KV")
        stamps = np.asarray([origin.elapsed_time(e) for e in self.events[1:]]).reshape(LAYERS, 5)
        copy_start, copy_end, scatter_end, work_start, work_end = stamps.T
        prior = np.r_[0., work_end[:-1]]
        # Critical path from prior compute completion to data readiness. Includes
        # exposed host gathering and launch gaps, excludes compute dispatch gaps after ready.
        wait = np.maximum(0, scatter_end - prior) if size else np.zeros(LAYERS)
        return dict(wall_ms=wall, gather_cpu_ms=gather_ms,
                    h2d_ms=float((copy_end-copy_start).sum()) if size else 0.,
                    scatter_ms=float((scatter_end-copy_end).sum()) if size else 0.,
                    compute_ms=float((work_end-work_start).sum()),
                    entry_wait_ms=float(wait[0]), later_wait_ms=float(wait[1:].sum()),
                    exposed_wait_ms=float(wait.sum()),
                    h2d_overlap_ms=float(intersection(list(zip(copy_start, copy_end)),
                                                      list(zip(work_start, work_end)))) if size else 0.,
                    h2d_bytes=size * PAGE_BYTES * LAYERS), stamps.round(6).tolist()

    def run(self, policy, verify=False):
        self.reset()
        totals = {}
        sample = None
        for g, host, device, expected in self.plan.transfers(policy):
            # Replay begins with known slot maps. Their production and placement
            # on CPU/GPU are deliberately excluded from the measured interval.
            src = self.t.from_numpy(host)
            dst = self.t.from_numpy(device).to(device="cuda")
            self.compute_stream.synchronize()
            values, stamps = self.group(g, src, dst, policy in ("A", "R"), verify, expected)
            if sample is None:
                sample = stamps
            for key, value in values.items():
                totals[key] = totals.get(key, 0) + value
        if totals["h2d_bytes"] != self.plan.payload(policy):
            raise AssertionError("H2D accounting mismatch")
        return totals, sample


def benchmark(torch, plan, args, policies, **info):
    if not plan.states:
        raise ValueError("Need at least one update per case")
    engine = Replay(torch, plan, args)
    methods = {name: dict(repeats=[]) for name in policies}
    # Untimed warmup verifies every intermediate slot, layer and consumed checksum.
    for name in policies:
        engine.run(name, verify=True)
    for i in range(args.repeats):
        for name in policies[i % len(policies):] + policies[:i % len(policies)]:
            values, sample = engine.run(name)
            methods[name]["repeats"].append(values)
            if i == 0:
                methods[name]["first_group_ms"] = sample
    for item in methods.values():
        rows = item["repeats"]
        med = {k: statistics.median(r[k] for r in rows) for k in rows[0]}
        item.update(median=med, overlap_fraction=(med["h2d_overlap_ms"] / med["h2d_ms"]
                                                  if med["h2d_ms"] else None))
    if "D" in methods and methods["D"]["median"]["h2d_bytes"] != methods["A"]["median"]["h2d_bytes"]:
        raise AssertionError("Async changed the replayed payload")
    return dict(**info, updates=len(plan.states), initial_bytes=plan.initial.size*LAYERS*PAGE_BYTES,
                verified=True, methods=methods)


def summary(records):
    """Total bytes and sum of case medians for BS=1. No decode throughput estimate."""
    singles = [row for row in records if row["batch"] == 1]
    result = {}
    for method in ("P", "D", "A"):
        totals = {key: sum(row["methods"][method]["median"][key] for row in singles)
                  for key in singles[0]["methods"][method]["median"]}
        result[method] = totals
    for key, metric, base, candidate in [
            ("payload_reduction", "h2d_bytes", "P", "D"),
            ("wait_reduction", "exposed_wait_ms", "D", "A"),
            ("wall_reduction", "wall_ms", "D", "A")]:
        denom = result[base][metric]
        result[key] = 1 - result[candidate][metric] / denom if denom else None
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True, help="probe output directory or packed Top-K NPZ")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pack", type=Path)
    mode.add_argument("--plan-only", action="store_true")
    mode.add_argument("--smoke", action="store_true", help="CUDA check: one update, one request, one repeat")
    mode.add_argument("--out", type=Path, help="new JSON file for physical CUDA benchmark")
    parser.add_argument("--steps", type=int, default=12, help="BS=1 transitions per chart (0 uses all)")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--batch", type=int, choices=(0, 8, 16), default=8, help="extra replica test, 0 skips")
    parser.add_argument("--batch-steps", type=int, default=8)
    parser.add_argument("--gemm-size", type=int, default=2048)
    parser.add_argument("--gemms", type=int, default=4, help="BF16 square matrix multiplies per layer")
    args = parser.parse_args()
    if min(args.steps, args.gemms) < 0 or min(args.repeats, args.gemm_size, args.batch_steps) < 1:
        parser.error("Invalid replay dimensions")
    if args.out and args.out.exists():
        parser.error("Choose a new --out path")
    traces = load(args.source)
    if args.pack or args.plan_only:
        if args.pack:
            pack(traces, args.pack)
        print(json.dumps(plan_summary(traces), indent=2))
        return

    import torch
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("Physical timing requires a CUDA GPU with BF16")
    if args.smoke:
        args.repeats, args.steps, args.batch = 1, 1, 0
        traces = traces[:1]
    torch.set_num_threads(1)
    torch.manual_seed(42)
    digest = hashlib.sha256()
    for tr in traces:
        digest.update(str((tr.capacity, tr.pages.shape)).encode())
        digest.update(tr.pages.astype("<i4").tobytes())
    result = dict(
        scope="Physical pinned H2D + GPU scatter. Synthetic KV and compute, Full P20 page replay. "
              "Excludes routing, indices, allocation, initialization, validation and token generation.",
        policies=dict(P="reload on due requests, serial DMA", D="difference only, serial DMA",
                      A="difference only, one-layer lookahead",
                      R="A plus redundant identical non-due reloads"),
        timing="Sum over groups. CPU gather can overlap in all modes. Exposed wait is time from "
               "previous compute end (group start for entry) until page readiness, floored at zero, "
               "including host dispatch stalls. First-group times relative to group start.",
        first_group_columns=["copy_start", "copy_end", "scatter_end", "work_start", "work_end"],
        seed=42, gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
        page_bytes=PAGE_BYTES, layers_per_group=LAYERS, groups=GROUPS, kv_heads=HEADS,
        trajectory_sha256=digest.hexdigest(), gemms=args.gemms, gemm_size=args.gemm_size,
        repeats=args.repeats, steps=args.steps, records=[])
    for i, tr in enumerate(traces):
        row = benchmark(torch, schedule([tr], args.steps), args, "PDA", case=i, batch=1, due_pct=100)
        result["records"].append(row)
        print(f"Verified case {i}, {row['updates']} updates", flush=True)
    if args.batch:
        # Controlled density. Replicate the longest trace into distinct memory.
        case = max(range(len(traces)), key=lambda i: len(traces[i].pages))
        for due in (25, 50, 100):
            plan = schedule([traces[case]] * args.batch, args.batch_steps, due)
            row = benchmark(torch, plan, args, "AR", replica_case=case, batch=args.batch, due_pct=due)
            result["records"].append(row)
            print(f"Verified {args.batch} replicas, {due}% due", flush=True)
    result["single_summary"] = summary(result["records"])
    print(json.dumps(result["single_summary"], indent=2))
    if args.out:
        with args.out.open("x", encoding="utf-8") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")


if __name__ == "__main__":
    main()
