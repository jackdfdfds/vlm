"""Blind allocation of the natural holdout. Only oracle() receives outcomes."""
from functools import partial
from pathlib import Path
import platform
from time import perf_counter_ns

import numpy as np

from experiments.ch4 import budget_report, core_alloc, robust_replay as r


PREDICTORS = ("F0", "F1", "F3", "C4", "C5", "C6", "M1", "M3")
METHODS = (*PREDICTORS, "C3", "A4", "A5")
TIMED = ("M1", "A4", "A5")
RATES = ("20", "30")
MODES = ("exact", "slack")
SCENES = ("S1", "S6")
PROTOCOL = dict(
    scenes=SCENES, rates=RATES, modes=MODES, methods=METHODS, seeds=r.SEEDS, size=20,
    timing="Serial CPU milliseconds per mixed S1 batch. Three warmups per solver on the "
           "first new batch per design, seeded solver order, no input preparation or I/O. "
           "Equality timing includes repair if required.",
    random="Uniform over lane tuples satisfying both peaks and the exact or at-most sum.",
    tie="Apply the original seed + layout offset permutation before all solvers.")


def uniform_slack(cost, total, peak):
    """Count all assignments with sum <= total using the frozen equality counter.

    Each unused page count has exactly one fixed-length base-4 expansion.
    Append one four-lane auxiliary row per digit. First mask illegal real lanes
    because digit rows are bounded by the batch total, not the request peak.
    """
    _, _, total = r.dp._problem(cost, total, peak, False)
    real = np.where(np.asarray(cost) > peak, total+1, cost)
    digits = []
    weight = 1
    while weight <= total:
        digits.append(np.arange(4, dtype=np.int64)*weight)
        weight *= 4
    p = r.dp.uniform(np.vstack([real, *reversed(digits)]), total, total)
    return p[:len(real)]


def _inputs(d, pred):
    if "y" in d or set(pred) != set(PREDICTORS):
        raise ValueError("Blind replay requires the frozen predictors and no outcomes")
    # Restrict the inputs reaching layout and allocation to this explicit allow-list.
    data = {name: np.asarray(d[name]) for name in ("source", "image", "k", "kv")}
    source, image = data["source"], data["image"]
    questions = np.asarray(d["question"], dtype=str)
    if (source.shape != (300,) or source.dtype.kind not in "iu" or source.max() > 4
            or source.min() < 0 or np.bincount(source.astype(int)).tolist() != [60]*5
            or image.shape != (300,) or image.dtype.kind not in "iuU" or len(set(image)) != 180
            or questions.shape != (300,) or not all(q.strip() for q in questions)):
        raise ValueError("Unexpected natural test inputs")
    for key in ("k", "kv"):
        a = data[key]
        if (a.shape != (300, 7) or a.dtype.kind not in "iuf" or not np.isfinite(a).all()
                or (a <= 0).any() or not np.array_equal(a, a.astype(np.int64))):
            raise ValueError("Invalid cost or residency matrix")
        data[key] = a.astype(np.int64)
    scores = {name: np.asarray(pred[name]) for name in PREDICTORS}
    if any(v.shape != (300, 4) or v.dtype.kind not in "iuf" or not np.isfinite(v).all()
           for v in scores.values()):
        raise ValueError("Invalid blind score matrix")
    lanes = tuple(budget_report.RATES)
    tiers = np.array([lanes.index(budget_report.question_budget(q)) for q in questions])
    scores["C3"] = -np.abs(tiers[:, None]-np.arange(4))
    stamp = r.fingerprint(dict(protocol=PROTOCOL, python=platform.python_version(),
                               numpy=np.__version__, cpu=platform.processor(),
                               inputs=r.signature(dict(**data, question=questions)),
                               scores=r.signature(scores), code={
                                   Path(p).name: r.sha(Path(p).read_bytes().replace(b"\r\n", b"\n"))
                                   for p in (__file__, budget_report.__file__, core_alloc.__file__,
                                             r.__file__, r.dp.__file__)}))
    return data, scores, stamp


def _geometry(d, g, rate, seed, offset):
    j = r.REAL.index(rate)
    k = d["k"][g, j]
    cap, peak, mem = int(k.sum()), int(k.max()), int(d["kv"][g, j].max())
    perm = np.random.default_rng(seed+offset).permutation(len(g))
    ix = g[perm]
    cost = np.where(d["kv"][ix, :4] > mem, peak+1, d["k"][ix, :4])
    limits = [len(g), cap, cap, peak, mem]
    return ix, np.argsort(perm), cost, limits


def _solve(scores, ix, inv, cost, limits, exact, rng, warmup):
    _, _, cap, peak, _ = limits
    v = scores["M1"][ix]
    calls = [partial(r.dp.optimize, cost, v, cap, peak, exact=exact),
             *(partial(core_alloc.solve, name, cost, v, cap, peak, exact=exact)
               for name in TIMED[1:])]
    if warmup:
        for f in calls:
            for _ in range(3):
                f()
    routes = {}
    ms = np.empty(len(calls))
    for i in rng.permutation(len(calls)):
        f = calls[i]
        start = perf_counter_ns()
        route = f()
        ms[i] = (perf_counter_ns()-start)/1e6
        routes[TIMED[i]] = route[inv]
    for name, values in scores.items():
        if name != "M1":
            routes[name] = r.dp.optimize(cost, values[ix], cap, peak, exact=exact)[inv]
    marginal = r.dp.uniform if exact else uniform_slack
    return dict(routes=np.stack([routes[name] for name in METHODS]).astype(np.int8),
                random=marginal(cost, cap, peak)[inv], elapsed=ms)


def _verify(block, stamp, costs, limits, exact):
    n, _, cap, peak, _ = limits
    route, p, ms = (block[name] for name in ("routes", "random", "elapsed"))
    if (block["stamp"].item() != stamp or route.shape != (len(METHODS), n)
            or route.dtype.kind not in "iu" or route.min() < 0 or route.max() > 3
            or ms.shape != (len(TIMED),) or not np.isfinite(ms).all() or (ms < 0).any()
            or p.shape != (n, 4) or not np.isfinite(p).all() or p.min() < 0 or p.max() > 1
            or not np.allclose(p.sum(1), 1., rtol=0, atol=1e-10)):
        raise ValueError("Incompatible or invalid blind checkpoint")
    selected = costs[np.arange(n), route]
    spent = np.r_[selected.sum(1), (p*costs).sum()]
    if (selected.max() > peak or (costs[p > 0] > peak).any() or (spent > cap+1e-7).any()
            or (exact and np.max(np.abs(spent-cap)) > 1e-7)):
        raise ValueError("Budget or peak limit violated")


def _case(data, scores, root, seal, scene, rate, mode):
    exact = mode == "exact"
    ids, caps, routes, random, elapsed = [], [], [], [], []
    warmup = True
    for seed in r.SEEDS:
        batches = r.layout(data, scene, 20, seed)
        ids.append(np.concatenate(batches))
        limits, choices, weights = [], [], []
        offset = 0
        for g in batches:
            ix, inv, cost, cap = _geometry(data, g, rate, seed, offset)
            key = f"{scene}-{rate}-{mode}-{seed}-{offset}"
            stamp = r.fingerprint([seal, key, ix.tolist(), cap])
            path = root/(key+".npz")
            if path.exists():
                block, _ = r.artifact(path)
            else:
                rng = np.random.default_rng([2827, 20, int(rate), seed, offset])
                block = _solve(scores, ix, inv, cost, cap, exact, rng, warmup)
                warmup = False
                block["stamp"] = np.asarray(stamp)
                _verify(block, stamp, cost[inv], cap, exact)
                block, _ = r.artifact(path, block)
            _verify(block, stamp, cost[inv], cap, exact)
            elapsed.append(block["elapsed"])
            choices.append(block["routes"])
            weights.append(block["random"])
            limits.append(cap)
            offset += len(g)
        caps.append(limits)
        routes.append(np.concatenate(choices, axis=1))
        random.append(np.concatenate(weights))
    routes = dict(zip(METHODS, np.stack(routes, axis=1), strict=True))
    case = dict(ids=np.stack(ids), caps=np.array(caps), routes=routes, random=np.stack(random))
    times = {name: dict(mean=float(t.mean()), p50=float(np.median(t)),
                        p95=float(np.percentile(t, 95)), batches=len(t))
             for name, t in zip(TIMED, np.stack(elapsed).T, strict=True)}
    return case, times


def replay(d, pred, save_dir):
    """Return blind routes in layout order and serial S1 solver times in ms/batch."""
    data, scores, seal = _inputs(d, pred)
    root = Path(save_dir)/seal[:16]
    root.mkdir(parents=True, exist_ok=True)
    cases, timings = {}, {rate: {} for rate in RATES}
    for scene in SCENES:
        for rate in RATES:
            for mode in MODES:
                key = scene, rate, mode
                cases[key], times = _case(data, scores, root, seal, *key)
                if scene == "S1":
                    timings[rate][mode] = times
    return cases, timings


def oracle(d, case, rate, mode):
    """Add the post-hoc reference only after the blind routes are sealed."""
    y = np.asarray(d["y"])
    if (rate not in RATES or mode not in MODES or y.shape != (300, 7)
            or not np.isin(y, (0, 1)).all()):
        raise ValueError("Unknown design or invalid outcomes")
    y = y[:, :4].astype(int)
    output = np.full(case["ids"].shape, -1, dtype=np.int8)
    for t, (seed, ids, caps) in enumerate(zip(r.SEEDS, case["ids"], case["caps"], strict=True)):
        start = 0
        for n, want, total, peak, mem in caps.tolist():
            g = ids[start:start+n]
            ix, inv, cost, limits = _geometry(d, g, rate, seed, start)
            if [n, want, total, peak, mem] != limits:
                raise ValueError("Oracle resource mismatch")
            z = r.dp.optimize(cost.astype(int), y[ix], total, peak, exact=mode == "exact")
            output[t, start:start+n] = z[inv]
            start += n
        if start != len(ids):
            raise ValueError("Incomplete oracle layout")
    return output
