"""CPU-only, matched solver timings on dev. Validate fresh routes without using their labels."""
import argparse
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from threadpoolctl import threadpool_limits

from experiments.ch4 import risk_runtime as rt, risk_solver as packed, risk_replay as run
from experiments.ch4 import risk_report as report, robust_replay as r


def describe(times):
    ms = np.asarray(times)/1e6
    return dict(mean=float(ms.mean()), p50=float(np.median(ms)), p95=float(np.percentile(ms, 95)))


def timing(call, *args):
    begin = perf_counter_ns()
    value = call(*args)
    return value, perf_counter_ns()-begin


def routine(w, j, data, feat, seed, size, stamp):
    batches = r.layout(data, "S1", size, seed)
    start = 0
    frozen = None
    if size == 20:
        path = run.LOCAL/("risk-"+stamp[:16])/f"S1-{r.REAL[j]}-{seed}.npz"
        frozen, _ = r.artifact(path)
        if not np.array_equal(frozen["order"], np.concatenate(batches)):
            raise ValueError("Changed order")
    for group in batches:
        perm = np.random.default_rng(seed+start).permutation(len(group))
        ids = group[perm]
        inputs = (w, j, feat["length"][ids], feat["colour"][ids], feat["directory"][ids])
        matrix, total, peak = rt.problem(data["k"][ids], data["kv"][ids], j)
        expected = None if frozen is None else frozen["Risk"][start+perm]
        yield inputs, (matrix, total, peak), expected
        start += len(group)


def panel(w, j, data, feat, size, stamp, *, bench):
    solvers = {"legacy": r.dp.optimize, "packed": packed.solve}
    times = {k: [] for k in ("predict", *solvers)}
    matched = batches = 0
    for seed in r.SEEDS:
        for inputs, (cost, total, peak), expected in routine(w, j, data, feat, seed, size, stamp):
            if batches == 0:
                for _ in range(5):
                    v = rt.predict(*inputs)
                    for solver in solvers.values():
                        solver(cost, v, total, peak)
            v, elapsed = timing(rt.predict, *inputs)
            times["predict"].append(elapsed)
            result = {}
            for key in (tuple(solvers) if batches % 2 else tuple(reversed(solvers))):
                lane, elapsed = timing(solvers[key], cost, v, total, peak)
                times[key].append(elapsed)
                result[key] = lane
            lane = result["packed"]
            if (not np.array_equal(lane, result["legacy"])
                    or (expected is not None and not np.array_equal(lane, expected))
                    or cost[np.arange(len(lane)), lane].sum() != total
                    or cost[np.arange(len(lane)), lane].max() > peak):
                raise ValueError("Non-equivalent exact route")
            matched += len(lane)
            batches += 1
    out = dict(lanes=matched, batches=batches, differences=0, frozen_replay=size == 20)
    if bench:
        out["ms_per_batch"] = {name: describe(t) for name, t in times.items()}
        out["median_ratio"] = float(np.median(times["legacy"])/np.median(times["packed"]))
    return out


def main(split):
    frozen = report.lock(verify_only=True)
    if frozen["selected"] != "Risk":
        raise ValueError("Only the frozen Risk heads are supported")
    weights, _ = r.artifact(run.WEIGHTS)
    if split == "dev":
        dev, _ = run.read(run.DEV)
        x, d, _ = run.p.population(split, run.p.rf.frozen()[0])
        d.pop("y")
        evidence = dev["replay"]
    else:
        _, d, _, evidence, _, x = report.blind()
        blind, _ = run.read(run.LOCAL/"blind.json")
        if evidence != blind:
            raise ValueError("Blind routes do not match")
    for j in (1, 2):
        root = run.LOCAL/("risk-"+evidence["stamp"][:16])
        key = run.panel_id("S1", j)
        seals = [r.artifact(root/f"{key}-{seed}.npz")[1] for seed in r.SEEDS]
        if r.fingerprint(seals) != evidence["allocations"][key]:
            raise ValueError("Changed mixed reference batches")
    files = (__file__, packed.__file__, rt.__file__)
    code = {Path(f).name: r.sha(Path(f).read_bytes().replace(b"\r\n", b"\n")) for f in files}
    meta = dict(protocol=frozen["fingerprint"], split=split, code=code, routes=evidence["allocations"])
    timers = run.LOCAL/("bench-"+r.fingerprint(meta)[:16]+".json")
    if not timers.exists():
        panels, models = {}, {}
        for j in (1, 2):
            model = rt.compact(weights, j)
            models[r.REAL[j]] = dict(signature=r.signature(model), bytes=sum(a.nbytes for a in model.values()),
                                     lr_parameters=sum(a.size for k, a in model.items() if k.startswith("change")))
            for size in (r.SIZES if split == "dev" else (20,)):
                key = f"{size}-{r.REAL[j]}"
                v = panel(model, j, d, x, size, evidence["stamp"], bench=split == "dev")
                panels[key] = v
                print(key, v["lanes"], round(v.get("median_ratio", 0), 2), flush=True)
        run.publish(timers, dict(**meta, panels=panels, compact=models))
    record, _ = run.read(timers)
    if any(record[key] != v for key, v in meta.items()):
        raise ValueError("Changed solver evidence")
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-blind", action="store_true", help="Add sealed fresh checks, no scoring")
    include_blind = parser.parse_args().include_blind
    with threadpool_limits(limits=1):
        dev = main("dev")
        if include_blind:
            fresh = main("fresh")
            run.publish(r.OUT/"risk_bench.json", dict(
                dev=dev, fresh=fresh,
                description="CPU, one thread. Dev S1, 10 layouts per size, 5 warmups per size and point. "
                "Alternate solver order per batch. Time Risk on ready descriptors and exact solvers "
                "separately. Includes no feature extraction, host transfer, batching or GPU model work. "
                "Fresh only checks identical actions. Repeated decisions are not additional samples."))
