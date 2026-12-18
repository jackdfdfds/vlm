"""Single-process timings isolated from parallel replay, with solution checks."""
from pathlib import Path
from time import perf_counter_ns
import platform

import numpy as np

from experiments.ch4 import robust_replay as rr


def run(d):
    stamp = rr.fingerprint([rr.config(), rr.signature(d), platform.python_version(),
                            rr.sha(Path(__file__).read_bytes().replace(b"\r\n", b"\n"))])
    path = rr.folder()/"timing.npz"
    if path.exists():
        times, seal = rr.artifact(path)
        if times.pop("stamp").item() != stamp:
            raise ValueError("Incompatible timing cache")
    else:
        times = {}
        for size in rr.SIZES:
            for rate in ("20", "30"):
                job = ("S1", size, rate, "local")
                elapsed = {"M1": [], "M3": []}
                for seed in rr.SEEDS:
                    b, _ = rr.artifact(rr.folder()/f"{rr.key(job)}-{seed}.npz")
                    pos = 0
                    for i, (n, want, cap, peak, mem) in enumerate(b["caps"].tolist()):
                        order = np.random.default_rng(seed+pos).permutation(n)
                        ix = b["order"][pos+order]
                        costs = np.where(d["kv"][ix] > mem, peak+1, d["k"][ix])
                        for name in (("M1", "M3") if i%2 == 0 else ("M3", "M1")):
                            m = rr.METHODS.index(name)
                            scores = d["scores"][m, ix]
                            if not elapsed[name]:
                                for _ in range(3):
                                    rr.dp.optimize(costs, scores, cap, peak)
                            start = perf_counter_ns()
                            selected = rr.dp.optimize(costs, scores, cap, peak)
                            elapsed[name].append((perf_counter_ns()-start)/1e6)
                            if want != cap or not np.array_equal(selected, b["routes"][m, pos+order]):
                                raise ValueError("Timing workload diverged from frozen replay")
                        pos += n
                times.update({f"{size}_{rate}_{m}": np.array(t) for m, t in elapsed.items()})
        _, seal = rr.artifact(path, dict(times, stamp=np.array(stamp)))
    return dict(seal=seal, ms={name: dict(batches=len(t), p50=float(np.median(t)),
                                        p95=float(np.percentile(t, 95)), per_question=float(t.sum()/3000))
                              for name, t in times.items()},
                protocol="One CPU process. Exact Python DP optimization per original shuffled batch, "
                         "three warmups per size, rate and method. No data loading, batching, uniform "
                         "counts, scoring, model or H2D time. Cached first run on this machine.")


if __name__ == "__main__":
    print(run(rr.artifact(rr.folder()/"input.npz")[0]))
