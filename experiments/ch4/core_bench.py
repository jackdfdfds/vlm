"""Serial solver microbenchmark on the sealed 82433ff mixed S1 layouts."""
from functools import partial
import json
from pathlib import Path
import platform
from time import perf_counter_ns
import tracemalloc

import numpy as np

from experiments.ch4 import core_alloc, robust_replay as rr


RELEASE = "6644712a7d8e0e01698cafc268a0eef108d874fd25872e21bff104421b5a14c5"
NAMES = ("A1", "A2", "A3", "A4", "A5", "A6", "A7",
         "A3_slack", "A4_slack", "A5_slack")
PROTOCOL = dict(
    **core_alloc.PROTOCOL,
    benchmarks="Single CPU process. All S1 local 20%/30% batches and all ten layouts. "
               "Three warm-ups per method and design, seeded method order per batch. "
               "Milliseconds per batch, per_question is pooled elapsed ms per request. "
               "No feature extraction, scoring, geometry, input loading or validation of outputs. "
               "The equality heuristics include bitset repair whenever needed.",
    references="A1 constructs a fixed-tier route. A2 computes exact random-assignment "
               "marginals, not the time for one random draw. A6 uses sealed M1 predictions "
               "and A7 uses observed labels. A2/A6/A7 outputs compared with sealed routes.",
    memory="Separate tracemalloc passes on the first batch of each of the first three "
           "seeds per design. Maximum traced incremental allocation in KiB, including "
           "the returned route, excluding inputs. Not total process RSS or GPU memory.",
)


def calls(k, v, y, total, peak, rate):
    """Build callables outside the timing window, including fixed and oracle."""
    f = {
        "A1": partial(np.full, len(k), rr.REAL.index(rate), dtype=np.int64),
        "A2": partial(rr.dp.uniform, k, total, peak),
        "A6": partial(rr.dp.optimize, k, v, total, peak),
        "A7": partial(rr.dp.optimize, k, y, total, peak),
    }
    for name in ("A3", "A4", "A5"):
        f[name] = partial(core_alloc.solve, name, k, v, total, peak)
        f[name+"_slack"] = partial(core_alloc.solve, name, k, v, total, peak, exact=False)
    return f


def check(name, route, costs, total, peak, references):
    if name == "A2":
        if not np.allclose(route, references[name], rtol=0, atol=1e-12):
            raise ValueError("A2 marginals differ from frozen replay")
        return
    if name in references and not np.array_equal(route, references[name]):
        raise ValueError(f"{name} differs from frozen replay")
    selected = costs[np.arange(len(costs)), route]
    spent = int(selected.sum())
    if (selected > peak).any() or spent > total or (not name.endswith("_slack") and spent != total):
        raise ValueError(f"{name} timing constraint mismatch")


def profile(f):
    if tracemalloc.is_tracing():
        raise RuntimeError("Run memory measurements in a process without a tracer")
    tracemalloc.start()
    try:
        result = f()
        return result, tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def measure(data, blocks, rate, size):
    m = rr.METHODS.index("M1")
    oracle = rr.METHODS.index("oracle")
    rng = np.random.default_rng([2827, size, int(rate)])
    elapsed, memory = [], []
    for seed, block in zip(rr.SEEDS, blocks, strict=True):
        offset = 0
        for n, want, total, peak, mem in block["caps"].tolist():
            if want != total:
                raise ValueError("Expected a feasible fixed allocation")
            perm = offset + np.random.default_rng(seed + offset).permutation(n)
            ix = block["order"][perm]
            k = np.where(data["kv"][ix] > mem, peak+1, data["k"][ix])
            refs = {"A2": block["random"][perm], "A6": block["routes"][m, perm],
                    "A7": block["routes"][oracle, perm]}
            funcs = calls(k, data["scores"][m, ix], data["y"][ix], total, peak, rate)
            if not elapsed:
                for f in funcs.values():
                    for _ in range(3):
                        f()
            duration = np.empty(len(NAMES))
            for i in rng.permutation(len(NAMES)):
                name = NAMES[i]
                f = funcs[name]
                start = perf_counter_ns()
                route = f()
                ns = perf_counter_ns() - start
                duration[i] = ns / 1e6
                check(name, route, k, total, peak, refs)
            elapsed.append(duration)
            if not offset and seed in rr.SEEDS[:3]:
                peaks = []
                for name in NAMES:
                    route, traced = profile(funcs[name])
                    check(name, route, k, total, peak, refs)
                    peaks.append(traced)
                memory.append(peaks)
            offset += n
        if offset != 300:
            raise ValueError("Expected the complete mixed layout")
    return dict(elapsed=np.array(elapsed), memory=np.array(memory))


def summarize(samples, queries):
    out = {}
    for j, name in enumerate(NAMES):
        t = samples["elapsed"][:, j]
        peaks = samples["memory"][:, j]
        out[name] = dict(batches=len(t), mean=float(t.mean()), p50=float(np.median(t)),
                         p95=float(np.percentile(t, 95)), per_question=float(t.sum()/queries),
                         peak_kib=float(peaks.max()/1024), memory_batches=len(peaks))
    return out


def run():
    """Cache per batch size and budget. Validate report, input and layout seals."""
    root = rr.folder()
    previous = json.loads((rr.OUT/"robust_budget.json").read_bytes())
    if previous.pop("fingerprint") != RELEASE or rr.fingerprint(previous) != RELEASE:
        raise ValueError("Expected the sealed robustness release")
    data, inputs = rr.artifact(root/"input.npz")
    if inputs != previous["protocol"]["inputs"]:
        raise ValueError("Changed input checkpoint")
    code = {Path(p).name: rr.sha(Path(p).read_bytes().replace(b"\r\n", b"\n"))
            for p in (__file__, core_alloc.__file__)}
    env = dict(python=platform.python_version(), numpy=np.__version__, cpu=platform.processor())
    stamp = rr.fingerprint([rr.config(), RELEASE, inputs, code, env])
    cache = root/"core_bench"/stamp[:16]
    cache.mkdir(parents=True, exist_ok=True)
    out = dict(protocol=dict(**PROTOCOL, code=code, environment=env), stamp=stamp, evidence={}, ms={})
    for size in rr.SIZES:
        for rate in ("20", "30"):
            job = ("S1", size, rate, "local")
            key = rr.key(job)
            sealed = previous["evidence"][key]
            expected = rr.fingerprint([stamp, job, sealed])
            path = cache/f"{key}.npz"
            if not path.exists():
                blocks, seals = zip(*(rr.artifact(root/f"{key}-{seed}.npz") for seed in rr.SEEDS))
                if rr.fingerprint(seals) != sealed:
                    raise ValueError("Frozen layout mismatch")
                samples = measure(data, blocks, rate, size)
                rr.artifact(path, dict(**samples, stamp=np.array(expected)))
            samples, seal = rr.artifact(path)
            if samples["stamp"].item() != expected:
                raise ValueError("Incompatible timing cache")
            out["evidence"][key] = seal
            for name, result in summarize(samples, len(rr.SEEDS)*len(data["image"])).items():
                out["ms"][f"{size}_{rate}_{name}"] = result
            if __name__ == "__main__":
                print(key, seal[:12], flush=True)
    return out


if __name__ == "__main__":
    results = run()
    print(json.dumps({k: v for k, v in results["ms"].items() if k.startswith("20_20_")}, indent=2))
