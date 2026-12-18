"""Post-benchmark synthetic guard and tie diagnostics. Original thresholds stay frozen."""
from pathlib import Path
from time import perf_counter_ns

import numba
import numpy as np
from threadpoolctl import threadpool_limits

from experiments.ch4 import risk_solver, solver_study as s


def multiplicity(*args):
    """Count all exact-optimum lane strings, including tied equal-cost lanes."""
    rows, target, _ = s.ab._prepare(*args, True)
    if len(rows)*(target+1) > 200_000:
        raise ValueError("Only use this counter on the small stress panels")
    dp = {0: (0, 1)}
    for row in rows:
        nxt = {}
        for x, (score, count) in dp.items():
            for _, c, w in row:
                if x+c > target:
                    continue
                key = x+c
                old = nxt.get(key)
                if old is None or score+w > old[0]:
                    nxt[key] = score+w, count
                elif score+w == old[0]:
                    nxt[key] = old[0], count+old[1]
        dp = nxt
    return dp[target][1] if target in dp else 0


def packed_only(*args):
    """Temporarily bypass both A4 dispatch guards on bounded, simulated cases."""
    rows, target, bits = s.ab._prepare(*args, True)
    if len(rows)*(target+1)*bits > 32*2**20:
        raise ValueError("Out of synthetic range")
    history, score = risk_solver._pack(rows, target, bits)
    return risk_solver._recover(rows, history, score, target, bits)


def experiment(n, length):
    solvers = {"B1": s.r.dp.optimize, "B4": s.jit.solve, "A4": s.ab.a4, "forced": packed_only}
    times = {name: [] for name in solvers}
    words, reasons = [], []
    for i, seed in enumerate(s.SYNTH):
        args = s.synthetic(seed, n, 1, "tokens", length)["args"]
        meta = s.ab.profile(*args)
        words.append((meta["target"]+1)*meta["bits"]*n)
        reasons.append(meta["fallback_reason"])
        ref = solvers["B1"](*args)
        for name in solvers:
            if i == 0:
                for _ in range(s.WARMUP):
                    solvers[name](*args)
        for rep in range(s.REPS):
            offset = (i+rep) % len(solvers)
            names = list(solvers)
            for name in names[offset:]+names[:offset]:
                step = solvers[name]
                start = perf_counter_ns()
                actual = step(*args)
                times[name].append(perf_counter_ns()-start)
                if not np.array_equal(ref, actual):
                    raise ValueError("Changed lanes in guard diagnostics")
    return dict(target_n=n, token_center=length, reasons=reasons, history_bits=words,
                p50_ms={k: float(np.median(v)/1e6) for k, v in times.items()})


def run():
    base, stamp = s.run.read(s.OUTPUT)
    paths = (s.__file__, s.jit.__file__, risk_solver.__file__, s.ab.__file__)
    if any(s.r.sha(Path(f).read_bytes().replace(b"\r\n", b"\n")) != base["protocol"]["code"][Path(f).name]
           for f in paths):
        raise ValueError("Benchmark source changed")
    plan = dict(study=stamp, code=s.r.sha(Path(__file__).read_bytes().replace(b"\r\n", b"\n")),
                note="Post hoc. Synthetic only. Five seeds, three repetitions, three warmups. "
                     "Forced packing on bounded synthetic stress cases, no change to frozen policy. "
                     "History bits exclude Python overhead and temporaries.")
    folder = s.ROOT/s.r.fingerprint(plan)[:16]
    folder.mkdir(exist_ok=True, parents=True)
    probes = {}
    for n, levels in [(i, [640]) for i in (3, 5, 7, 8, 10, 12)]+[(100, [512, 768, 1024, 1536])]:
        for level in levels:
            key = f"{n}-{level}"
            path = folder/(key+".json")
            if not path.exists():
                s.run.publish(path, experiment(n, level))
            probes[key], _ = s.run.read(path)
            print(key, probes[key]["p50_ms"], flush=True)
    tie = {}
    for level in s.STRESS["ties"]:
        counts = [multiplicity(*s.synthetic(seed, 20, 1, "ties", level)["args"]) for seed in s.SYNTH]
        tie[str(level)] = dict(optima=counts, tied_cases=sum(n > 1 for n in counts))
    s.run.publish(s.r.OUT/"solver_boundary.json", dict(protocol=plan, panels=probes, ties=tie))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        numba.set_num_threads(1)
        run()
