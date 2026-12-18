"""Auxiliary upper-bound-only DP controls for the slack allocation diagnostics."""
from functools import partial
import json
from pathlib import Path
import platform
from time import perf_counter_ns

import numpy as np

from experiments.ch4 import core_bench as cb, robust_replay as rr


METHODS = {"A6_slack": "M1", "A7_slack": "oracle"}
PROTOCOL = dict(
    constraint="Sum K <= the fixed total, same page and memory peaks as the equality benchmark. "
               "A6_slack maximizes the frozen M1 predicted sum, A7_slack the observed correct count. "
               "Same DP tie handling with no preference for spending spare pages. "
               "These are auxiliary controls, not strict equal-cost comparisons.",
    benchmarks="Single CPU process, shuffled S1 local orders, all batches in all ten layouts. "
               "Separate timing run from the equality benchmark. Three warmups per method and "
               "design, seeded method order per batch, milliseconds per batch, pooled ms per "
               "question. No scoring, loading, input geometry or output checks timed.",
    memory=cb.PROTOCOL["memory"],
)


def batches(block, seed):
    """Order matches the initial random permutation in robust_replay.solve for S1."""
    offset = 0
    for n, want, cap, peak, mem in block["caps"].tolist():
        if cap != want:
            raise ValueError("Unexpected fixed budget")
        positions = offset + np.random.default_rng(seed + offset).permutation(n)
        yield positions, block["order"][positions], cap, peak, mem
        offset += n
    if offset != 300 or not np.array_equal(np.sort(block["order"]), np.arange(300)):
        raise ValueError("Expected the complete mixed layout")


def validate(data, blocks, samples):
    """Check exact layout indexing, both caps and dominance of the feasible equality routes."""
    sizes = [len(b["caps"]) for b in blocks]
    for name in METHODS:
        z = samples[name]
        if (z.shape != (len(rr.SEEDS), 300) or z.dtype.kind not in "iu"
                or z.min() < 0 or z.max() > 3):
            raise ValueError("Invalid cached route")
    for field, n in (("elapsed", sum(sizes)), ("memory", 3)):
        a = samples[field]
        if a.shape != (n, len(METHODS)) or not np.isfinite(a).all() or (a < 0).any():
            raise ValueError("Invalid timing samples")
    for i, (seed, block) in enumerate(zip(rr.SEEDS, blocks, strict=True)):
        for pos, ix, cap, peak, mem in batches(block, seed):
            oracle = samples["A7_slack"][i, pos]
            m1 = samples["A6_slack"][i, pos]
            if data["y"][ix, m1].sum() > data["y"][ix, oracle].sum():
                raise ValueError("DP beats actual oracle")
            for name, reference in METHODS.items():
                z = samples[name][i, pos]
                k = data["k"][ix, z]
                if k.sum() > cap or k.max() > peak or (data["kv"][ix, z] > mem).any():
                    raise ValueError("At-most allocation exceeds a cap")
                m = rr.METHODS.index(reference)
                fixed = block["routes"][m, pos]
                utilities = data["scores"][m]
                if utilities[ix, z].sum()+1e-10 < utilities[ix, fixed].sum():
                    raise ValueError("At-most DP is worse than the feasible exact assignment")


def measure(data, blocks, size, rate):
    samples = {k: np.full((len(rr.SEEDS), 300), -1, dtype=np.int8) for k in METHODS}
    rng = np.random.default_rng([2827, size, int(rate)])
    names = list(METHODS)
    elapsed, memory = [], []
    for i, (seed, block) in enumerate(zip(rr.SEEDS, blocks, strict=True)):
        for j, (pos, ix, cap, peak, mem) in enumerate(batches(block, seed)):
            k = np.where(data["kv"][ix] > mem, peak+1, data["k"][ix])
            calls = [partial(rr.dp.optimize, k, data["scores"][rr.METHODS.index(ref), ix],
                             cap, peak, exact=False) for ref in METHODS.values()]
            if not elapsed:
                for f in calls:
                    for _ in range(3):
                        f()
            times = np.empty(len(names))
            for col in rng.permutation(len(names)):
                f = calls[col]
                t0 = perf_counter_ns()
                z = f()
                times[col] = (perf_counter_ns() - t0)/1e6
                samples[names[col]][i, pos] = z
            elapsed.append(times)
            if not j and i < 3:
                peaks = []
                for name, f in zip(names, calls, strict=True):
                    z, traced = cb.profile(f)
                    if not np.array_equal(z, samples[name][i, pos]):
                        raise ValueError("Peak memory pass diverged")
                    peaks.append(traced)
                memory.append(peaks)
    samples.update(elapsed=np.array(elapsed), memory=np.array(memory))
    return samples


def run():
    root = rr.folder()
    report = json.loads((rr.OUT/"robust_budget.json").read_bytes())
    if report.pop("fingerprint") != cb.RELEASE or rr.fingerprint(report) != cb.RELEASE:
        raise ValueError("Expected the sealed robustness release")
    data, inputs = rr.artifact(root/"input.npz")
    if (inputs != report["protocol"]["inputs"] or
            not np.array_equal(data["scores"][rr.METHODS.index("oracle")], data["y"])):
        raise ValueError("Changed predictions or oracle scores")
    code = {Path(p).name: rr.sha(Path(p).read_bytes().replace(b"\r\n", b"\n"))
            for p in (__file__, cb.__file__)}
    env = dict(python=platform.python_version(), numpy=np.__version__, cpu=platform.processor())
    stamp = rr.fingerprint([rr.config(), cb.RELEASE, inputs, code, env])
    cache = root/"core_slack"/stamp[:16]
    cache.mkdir(parents=True, exist_ok=True)
    benchmark = dict(protocol=dict(**PROTOCOL, code=code, environment=env),
                     stamp=stamp, evidence={}, ms={})
    routes = {}
    for size in rr.SIZES:
        for rate in ("20", "30"):
            job = ("S1", size, rate, "local")
            key = rr.key(job)
            blocks, seals = zip(*(rr.artifact(root/f"{key}-{seed}.npz") for seed in rr.SEEDS))
            if rr.fingerprint(seals) != report["evidence"][key]:
                raise ValueError("Layout differs from sealed replay")
            expected = rr.fingerprint([stamp, job, seals])
            path = cache/f"{key}.npz"
            if not path.exists():
                samples = measure(data, blocks, size, rate)
                validate(data, blocks, samples)
                rr.artifact(path, dict(**samples, stamp=np.array(expected)))
            samples, seal = rr.artifact(path)
            if samples["stamp"].item() != expected:
                raise ValueError("Incompatible slack cache")
            validate(data, blocks, samples)
            benchmark["evidence"][key] = seal
            routes[size, rate] = {name: samples[name] for name in METHODS}
            for col, name in enumerate(METHODS):
                t, peaks = samples["elapsed"][:, col], samples["memory"][:, col]
                benchmark["ms"][f"{size}_{rate}_{name}"] = dict(
                    batches=len(t), mean=float(t.mean()), p50=float(np.median(t)),
                    p95=float(np.percentile(t, 95)), per_question=float(t.sum()/samples[name].size),
                    peak_kib=float(peaks.max()/1024), memory_batches=len(peaks))
            if __name__ == "__main__":
                print(key, seal[:12], flush=True)
    return benchmark, routes


if __name__ == "__main__":
    bench, _ = run()
    print(bench["stamp"])
    print({k: v for k, v in bench["ms"].items() if k.startswith("20_20_")})
