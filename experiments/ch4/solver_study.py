"""E1/E2 paired solver benchmark. All calibration and workloads use development or simulation."""
import argparse
from collections import Counter
from functools import partial
import gc
import json
from pathlib import Path
import platform
from time import perf_counter_ns
import tracemalloc

import numba
import numpy as np
from threadpoolctl import threadpool_limits

from experiments.ch4 import core_alloc, risk_replay as run, risk_runtime as rt
from experiments.ch4 import robust_replay as r, solver_ablate as ab, solver_array as ar, solver_jit as jit


SOLVERS = {"B1": r.dp.optimize, "B2": ar.numpy_dp, "B3": ar.rolling_dp, "B4": jit.solve,
           "B5": partial(core_alloc.solve, "A3"), "B6": partial(core_alloc.solve, "A4"),
           "B7": partial(core_alloc.solve, "A5"), "A1": ab.a1, "A2": ab.a2, "A3": ab.a3,
           "A4": ab.a4}
HEURISTICS = ("B5", "B6", "B7")
SIZES = (5, 10, 20, 30, 50, 64, 100)
REPS = 3
WARMUP = 3
SYNTH = (17, 294, 1803, 4909, 6113)
STRESS = dict(tokens=(256, 512, 1024, 2048), spread=(0, 10, 30, 60),
              ties=(0, 50, 90, 100), lattice=(1, 2, 4, 8), capacity=(0, 25, 50, 75, 100))
ROOT = r.ROOT.parent/"solver"
OUTPUT = r.OUT/"solver_study.json"
PLAN = dict(
    scope="Original 300 development questions only. Use released Risk 20/30 scores. "
          "No prior test, fresh questions or CharXiv. Synthetic scores are not answers.",
    designation="B1=A0 dictionary, B2 vectorized NumPy full table, B3 scalar rolling array + "
                "traceback, B4 Numba two-word integer DP, B5/B6 gain/gain-per-page greedy, "
                "B7 Lagrange, A1 scalar compressed, A2 absolute eager, A3 compressed eager, "
                "A4 original packed with lazy ties. B5-B7 include exact budget repair.",
    schedule="One process, single thread. Warm every algorithm on first case of each panel. "
             "Rotate and reverse method order across cases and rounds. Measure all calls including "
             "integer conversion, peak filtering and path recovery. No predictions, quality scoring, "
             "JIT compilation or memory tracing timed. Average, P50 and P95 over calls. Ratios of medians.",
    cost="Physical total pages and both per-request peaks. Same first-arrival tie rule for exact "
         "solvers. Exact common integer objective checks. Counts refer to placements, not independent "
         "questions. 64 has a final whole-image partial batch; included and separately flagged.",
    memory="Peak traced allocation increment, untimed on first and largest nominal n*(pages+1) "
           "case per panel. Includes NumPy buffers on this build. B4 NRT attribution checked via "
           "known array payload. Excludes process/JIT footprint, inputs, untraced native allocations.",
    stress="5 draws per synthetic setting. Sizing panels use heterogeneous page lengths, continuous "
           "non-monotone utilities and calibrated geometry, not generated labels. Stress panels use "
           "20 requests. Token scale varies the centre of a fixed spread. Spread varies the half range "
           "at fixed centre. Tie fraction sets scores on the specified fraction of rows to zero. "
           "Lattice perturbs non-reference costs, not total or peaks. Capacity holds costs and peak "
           "fixed and changes the share of requests assigned their highest allowable tier in the "
           "feasibility witness. Synthetic ablations carry no quality claims.",
    sizes=SIZES, seeds=r.SEEDS, synthetic=SYNTH, warmups=WARMUP, repeats=REPS, factors=STRESS)


def workload():
    """Verify original dev inputs, train-only weights and the historical comparison batches."""
    lock, _ = run.read(run.LOCK)
    dev, seal = run.read(run.DEV)
    if lock["development"] != seal or lock["selected"] != "Risk":
        raise ValueError("Unrecognized Risk reference")
    weights, stamp = r.artifact(run.WEIGHTS)
    if stamp != lock["training"]["weights"]:
        raise ValueError("Wrong weights")
    x, d, _ = run.p.population("dev", run.p.rf.frozen()[0])
    d["tokens"] = np.rint(np.exp(x["length"].ravel())).astype(np.int64)
    frozen = dev["replay"]
    folder = run.LOCAL/("risk-"+frozen["stamp"][:16])
    scores, history = {}, {}
    for j in (1, 2):
        scores[j] = rt.predict(rt.compact(weights, j), j, x["length"], x["colour"], x["directory"])
        key = run.panel_id("S1", j)
        blocks = [r.artifact(folder/f"{key}-{seed}.npz") for seed in r.SEEDS]
        if r.fingerprint([s for _, s in blocks]) != frozen["allocations"][key]:
            raise ValueError("Wrong development layouts")
        history[j] = [b for b, _ in blocks]
    return d, scores, history, dict(dev=seal, weights=stamp, data=r.signature(d),
                                    scores=r.signature({str(k): v for k, v in scores.items()}))


def repartition(ids, image, size):
    # As in robust_replay.layout, extend past the boundary if it splits an image.
    n = len(ids)
    ends = [i+int(image[ids[i-1]] == image[ids[i]]) for i in range(size, n, size)]
    return [v for v in np.split(ids, ends) if len(v)]


def case(k, mem, value, total, peak, limit, tokens, y=None, expected=None):
    cost = np.where(mem <= limit, k, peak+1).astype(np.int64)
    return dict(args=(cost, np.ascontiguousarray(value, dtype=np.float64), int(total), int(peak)),
                original=k, visual_kv=mem, limit=limit, tokens=tokens, y=y, expected=expected)


def development(d, scores, history, size, j):
    cases = []
    for seed, block in zip(r.SEEDS, history[j], strict=True):
        offset = 0
        for group in repartition(block["order"], d["image"], size):
            perm = np.random.default_rng(seed+offset).permutation(len(group))
            g = group[perm]
            k, mem = d["k"][g], d["kv"][g]
            # The original token count is read separately, never inferred from correctness.
            cases.append(case(k, mem, scores[j][g], k[:, j].sum(), k[:, j].max(), mem[:, j].max(),
                              d["tokens"][g], y=d["y"][g],
                              expected=block["Risk"][offset+perm] if size == 20 else None))
            offset += len(group)
        if offset != 300:
            raise ValueError("Incomplete layout")
    return cases


def synthetic(seed, size, j, factor="size", level=None):
    rng = np.random.default_rng(seed)
    # Pair stresses across levels. All choices are deterministic functions of seed and factor.
    direction = rng.permutation(np.linspace(-1., 1., size))
    centre = level if factor == "tokens" else 640
    spread = level/100 if factor == "spread" else .55
    n = np.maximum(64, np.rint(centre*(1+spread*direction)/4).astype(int)*4)
    a = 4*np.maximum(1, np.rint(n*.08/4).astype(int))
    pages = (n-a)//4
    k = np.asarray([[r.width(int(t), int(b), int(p), rate) for rate in r.REAL]
                    for t, b, p in zip(n, a, pages, strict=True)], dtype=np.int64)
    # Vary the stride of reachable costs without varying the reference column.
    if factor == "lattice":
        k = np.tile([[8, 16, 24, 40], [16, 48, 72, 120]], (size//2, 1))
        k[:, 0] += level*(np.arange(size) % 3 == 0)
        k = k[rng.permutation(size)]
        pages = np.where(k[:, 1] == 16, 80, 240)
        n = 4*pages+32
        a = n-4*pages
    mem = ((2*n+26*a)*2048+pages*6208)[:, None]+r.BYTES*k
    peak, limit = k[:, j].max(), mem[:, j].max()
    total = k[:, j].sum()
    value = rng.uniform(-.25, .15, k.shape)
    value[:, j] = 0.
    if factor == "ties":
        value[rng.permutation(size)[:size*level//100]] = 0.
    if factor == "capacity":
        highest = np.where((mem <= limit) & (k <= peak), k, 0).max(axis=1)
        use = rng.permutation(size)[:size*level//100]
        total = k[:, 0].sum()+(highest[use]-k[use, 0]).sum()
    return case(k, mem, value, total, peak, limit, n)


def witness(k, value, total, peak, lanes):
    """An independent exact check of the additive objective, including near ties."""
    if lanes.shape != (len(k),) or lanes.dtype.kind not in "iu" or not np.isin(lanes, range(4)).all():
        raise ValueError("Missing/invalid traceback")
    used = k[np.arange(len(k)), lanes]
    if int(used.sum()) != total or used.max() > peak:
        raise ValueError("Wrong resource allocation")
    weights = [[x.as_integer_ratio() for x in row] for row in value.tolist()]
    scale = max(b for row in weights for _, b in row)
    score = sum(row[c][0]*(scale//row[c][1]) for c, row in zip(lanes, weights))
    return score, scale


def slots(args):
    k, v, total, peak = args
    profile = ab.profile(*args)
    arr2, arr3 = ar.fallback(*args)
    _, payload = jit.run(*args)
    fallback = dict.fromkeys(SOLVERS, False)
    fallback.update(B2=arr2, B3=arr3, B4=payload == 0, A2=profile["a2_fallback"],
                    A3=profile["a3_fallback"], A4=profile["fallback"])
    return profile, fallback, payload, ar.object_mode(*args)


def footprint(args):
    measurements = {}
    for name, solver in SOLVERS.items():
        gc.collect(0)
        tracemalloc.start()
        try:
            before = tracemalloc.get_traced_memory()[0]
            result = solver(*args)
            peak = tracemalloc.get_traced_memory()[1]-before
        finally:
            tracemalloc.stop()
        if not len(result):
            raise ValueError("Missing trace")
        measurements[name] = peak
    return measurements


def timed(args, offset, order):
    out, times = {}, {}
    active = gc.isenabled()
    gc.disable()
    try:
        for rep in range(REPS):
            shift = (offset+rep) % len(order)
            rotated = order[shift:]+order[:shift]
            for name in rotated if (offset+rep)%2 == 0 else rotated[::-1]:
                fn = SOLVERS[name]
                start = perf_counter_ns()
                lane = fn(*args)
                elapsed = perf_counter_ns()-start
                times.setdefault(name, []).append(elapsed)
                if name in out and not np.array_equal(lane, out[name]):
                    raise ValueError("Nondeterministic solver")
                out[name] = lane
    finally:
        if active:
            gc.enable()
    return out, times


def evaluate(c, index):
    args = c["args"]
    k, v, total, peak = args
    out, times = timed(args, index, tuple(SOLVERS))
    optimum, scale = witness(*args, out["B1"])
    if c["expected"] is not None and not np.array_equal(out["B1"], c["expected"]):
        raise ValueError("Frozen Risk mismatch")
    s, back, payload, wide = slots(args)
    values = {}
    row = np.arange(len(k))
    for name, lane in out.items():
        score, divisor = witness(*args, lane)
        if (divisor != scale or score > optimum or (c["visual_kv"][row, lane] > c["limit"]).any()
                or int(c["original"][row, lane].sum()) != total):
            raise ValueError("Invalid comparison")
        different = int((lane != out["B1"]).sum())
        if name not in HEURISTICS and (different or score != optimum):
            raise ValueError(f"Exact comparison failed for {name} at {index}")
        hit = int(c["y"][row, lane].sum()) if c["y"] is not None else None
        values[name] = dict(objective=score/scale, gap=(optimum-score)/scale, optimal=score == optimum,
                            different=different, hit=hit, ns=times[name], fallback=bool(back[name]))
    return dict(size=len(k), total=total, peak=peak, bits=s["bits"], target=s["target"],
                reachable=s["reachable"], a4_reason=s["fallback_reason"], a3_reason=s["a3_reason"],
                a2_reason=s["a2_reason"], b2_object=wide, jit_buffer_bytes=payload,
                tokens=float(np.mean(c["tokens"])), token_cv=float(np.std(c["tokens"])/np.mean(c["tokens"])),
                cost_cv=float(np.std(c["original"][:, 1])/np.mean(c["original"][:, 1])),
                zero_rows=int(np.all(v == 0, axis=1).sum()), methods=values)


def summary(obs, memory):
    n = sum(m["size"] for m in obs)
    stats = {}
    for name in SOLVERS:
        rows = [m["methods"][name] for m in obs]
        ms = np.array([b["ns"] for b in rows])*1e-6
        baseline = np.array([b["methods"]["B1"]["ns"] for b in obs])*1e-6
        ours = np.array([b["methods"]["A4"]["ns"] for b in obs])*1e-6
        stats[name] = dict(
            mean_ms=float(ms.mean()), p50_ms=float(np.median(ms)), p95_ms=float(np.percentile(ms, 95)),
            speed_vs_B1=float(np.median(baseline)/np.median(ms)),
            relative_to_A4=float(np.median(ms)/np.median(ours)),
            call_count=ms.size, batch_optimal=sum(x["optimal"] for x in rows)/len(rows),
            lane_agreement=1-sum(x["different"] for x in rows)/n,
            assignment_agreement=sum(x["different"] == 0 for x in rows)/len(rows),
            mean_objective_per_request=sum(x["objective"] for x in rows)/n,
            mean_gap_per_request=sum(x["gap"] for x in rows)/n,
            largest_batch_gap=max(x["gap"] for x in rows),
            budget_utilization=1., fallback=sum(x["fallback"] for x in rows)/len(rows),
            accuracy=None if rows[0]["hit"] is None else sum(x["hit"] for x in rows)/n,
            traced_peak_bytes=max(m[name] for m in memory))
    fields = ("total", "peak", "target", "bits", "reachable", "tokens", "token_cv",
              "cost_cv", "b2_object", "zero_rows")
    # When A4 falls back on a subset, report matched non-fallback speed separately.
    native = [b for b in obs if not b["a4_reason"]]
    nonfallback = {}
    if native:
        for name in ("B1", "B2", "B3", "B4", "A4"):
            nonfallback[name] = float(np.median([b["methods"][name]["ns"] for b in native])/1e6)
    return dict(requests=n, batches=len(obs), sizes=dict(Counter(str(v["size"]) for v in obs)),
                averages={k: float(np.mean([b[k] for b in obs])) for k in fields},
                fallback_reasons={m: dict(Counter(b[m+"_reason"] or "native" for b in obs))
                                  for m in ("a2", "a3", "a4")},
                jit_max_static_payload=max(b["jit_buffer_bytes"] for b in obs),
                nonfallback_p50_ms=nonfallback, memory_cases=len(memory), methods=stats)


def group(cases, path, sig, size):
    if not path.exists():
        for fn in SOLVERS.values():
            for _ in range(WARMUP):
                fn(*cases[0]["args"])
        records = [evaluate(c, ix) for ix, c in enumerate(cases)]
        selected = sorted({0, max(range(len(cases)), key=lambda i:
                                  len(cases[i]["args"][0])*(cases[i]["args"][2]+1))})
        memory = [footprint(cases[i]["args"]) for i in selected]
        run.publish(path, dict(stamp=sig, records=records, memory=memory))
    saved, seal = run.read(path)
    if saved["stamp"] != sig or len(saved["records"]) != len(cases):
        raise ValueError("Changed benchmark cache")
    records = saved["records"]
    out = summary(records, saved["memory"])
    if size == 64:
        out["full_batches_p50_ms"] = {
            name: float(np.median([m["methods"][name]["ns"] for m in records if m["size"] >= 63])/1e6)
            for name in SOLVERS}
    return dict(**out, seal=seal)


def design():
    for kind in ("dev", "size"):
        for j in (1, 2):
            for size in SIZES:
                yield kind, size, j
    for factor, levels in STRESS.items():
        for level in levels:
            yield factor, level, 1


def execute(smoke):
    d, scores, history, evidence = workload()
    files = (__file__, jit.__file__, ar.__file__, ab.__file__, ab.risk_solver.__file__,
             core_alloc.__file__, r.dp.__file__, rt.__file__, r.__file__)
    code = {Path(f).name: r.sha(Path(f).read_bytes().replace(b"\r\n", b"\n")) for f in files}
    protocol = dict(PLAN, **evidence, code=code, python=platform.python_version(),
                    numpy=np.__version__, numba=numba.__version__, machine=platform.machine(),
                    system=platform.system(), mode="smoke" if smoke else "full")
    stamp = r.fingerprint(protocol)
    folder = ROOT/stamp[:16]
    folder.mkdir(exist_ok=True, parents=True)
    panels = {}
    for kind, level, j in design():
        if smoke and (level not in (20, 64) or j != 1):
            continue
        key = f"{kind}-{level}-{r.REAL[j]}"
        if kind == "dev":
            cases = development(d, scores, history, level, j)
        else:
            batch = level if kind == "size" else 20
            cases = [synthetic(s, batch, j, kind, level) for s in SYNTH]
        p = group(cases[:2] if smoke else cases, folder/(key+".json"),
                  r.fingerprint([stamp, key]), level)
        panels[key] = p
        print(key, p["batches"], "A4", round(p["methods"]["A4"]["p50_ms"], 4),
              "B4", round(p["methods"]["B4"]["p50_ms"], 4), "fallback", p["methods"]["A4"]["fallback"],
              flush=True)
    if not smoke:
        doc = run.publish(OUTPUT, dict(protocol=protocol, panels=panels))
        print(doc["fingerprint"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    with threadpool_limits(limits=1):
        numba.set_num_threads(1)
        execute(parser.parse_args().smoke)
