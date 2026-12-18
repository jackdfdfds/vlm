"""Predeclared matched-allocation experiments on the frozen development layouts."""
import json
from pathlib import Path
import platform

import numpy as np
import sklearn
from threadpoolctl import threadpool_limits

from experiments.ch4 import core_alloc as alloc, core_models as models
from experiments.ch4 import robust_replay as r, robust_report as rr
from experiments.ch4.budget_pilot import atomic_json


PRIMARY = ("F5-F1", "F7-F3", "C7-C6", "A6-A3", "A6-A4")
NEW = ("F2", "F3", "F5", "F6", "F7", "C4", "C5", "C6")
HEURISTICS = ("A3", "A4", "A5")
JOBS = [(scene, size, rate, "local") for scene in ("S1", "S6")
        for size in (r.SIZES if scene == "S1" else (20,)) for rate in ("20", "30")]


def config():
    return dict(models=models.PROTOCOL, heuristics=alloc.PROTOCOL, jobs=JOBS,
                primary=PRIMARY, condition="S1 / 20 requests / 20% exact total with fixed-reference caps",
                code={Path(p).name: models.code(p) for p in
                      (__file__, models.__file__, alloc.__file__, r.__file__, rr.__file__, r.dp.__file__)},
                versions=dict(python=platform.python_version(), numpy=np.__version__, sklearn=sklearn.__version__))


def root():
    return r.folder()/"core"/r.fingerprint(config())[:16]


def original():
    old = models.old_report()
    d, seal = r.artifact(r.folder()/"input.npz")
    if seal != old["protocol"]["inputs"]:
        raise ValueError("Unexpected development inputs")
    return old, d, seal


def predict(d, old, path):
    # Require the unmodified upstream evidence for every launch, even a resume.
    if r.signature(r.prepare()) != old["protocol"]["inputs"]:
        raise ValueError("Changed costs or raw evidence")
    preds, notes = models.prepare(d, old)
    local = path/"predictions.npz"
    if not local.exists():
        r.artifact(local, dict(**preds, info=np.array(json.dumps(notes, sort_keys=True))))
    arrays, seal = r.artifact(local)
    stored = json.loads(arrays.pop("info").item())
    if (r.signature(arrays) != r.signature(preds) or
            any(stored[k] != value for k, value in notes.items() if k != "predictor_ms")):
        raise ValueError("Changed model or training evidence")
    return arrays, seal


def shuffles(d, scene, seed):
    ids = np.arange(len(d["visual"])) if scene == "S1" else np.flatnonzero(d["source"] != 4)
    return {name: models.shuffle(d["source"], d["visual"], ids, seed, name == "F8_cond")
            for name in ("F8_global", "F8_cond")}


def solve(d, preds, block, job, seed):
    scene, size, rate, _ = job
    order = block["order"]
    extras = {}
    routes = {}
    if size == 20:
        extras = {name: preds[name] for name in NEW}
        # Permute the frozen predictions: identical to applying the row-wise LR to moved inputs.
        extras.update({name: preds["F4"][shuffle] for name, shuffle in shuffles(d, scene, seed).items()})
        routes.update({name: [] for name in extras})
    if scene == "S1":
        routes.update({name+suffix: [] for name in HEURISTICS for suffix in ("", "_slack")})
    offset = 0
    for n, want, total, peak, mem in block["caps"].tolist():
        group = order[offset:offset+n]
        if want != total:
            raise ValueError("Primary comparisons require exact reference totals")
        perm = np.random.default_rng(seed+offset).permutation(n)
        ix = group[perm]
        cost = np.where(d["kv"][ix] > mem, peak+1, d["k"][ix])
        inv = np.argsort(perm)
        for name in routes:
            if name in extras:
                route = r.dp.optimize(cost, extras[name][ix], total, peak)
            else:
                route = alloc.solve(name[:2], cost, preds["F4"][ix], total, peak,
                                    exact=not name.endswith("_slack"))
            if ((route < 0).any() or (route > 3).any()
                    or (cost[np.arange(n), route] > peak).any()):
                raise ValueError("Invalid lane or peak violation")
            spent = d["k"][ix, route].sum()
            if spent > total or (spent != total and not name.endswith("_slack")):
                raise ValueError("Unmatched total")
            routes[name].extend(route[inv].tolist())
        offset += n
    if offset != len(order):
        raise ValueError("Wrong number of allocations")
    return {name: np.array(lanes, dtype=np.int8) for name, lanes in routes.items()}


def stamp(job, seed, upstream, prediction_seal):
    return r.fingerprint([config(), job, seed, upstream, prediction_seal])


def run():
    old, d, inputs = original()
    path = root()
    path.mkdir(parents=True, exist_ok=True)
    preds, seal = predict(d, old, path)
    plan = dict(config(), inputs=inputs, predictions=seal)
    atomic_json(path/"plan.json", plan)
    print(path, "locked", seal, flush=True)
    new = 0
    for job in JOBS:
        blocks, upstream = rr.read_blocks(job, r.folder(), inputs)
        if upstream != old["evidence"][r.key(job)]:
            raise ValueError("Unverified original layouts")
        for seed, block in zip(r.SEEDS, blocks, strict=True):
            file = path/f"{r.key(job)}-{seed}.npz"
            expected = stamp(job, seed, upstream, seal)
            if not file.exists():
                result = solve(d, preds, block, job, seed)
                r.artifact(file, dict(**result, stamp=np.array(expected)))
                new += 1
            if r.artifact(file)[0]["stamp"].item() != expected:
                raise ValueError("Incompatible replay checkpoint")
        print(r.key(job), "checked", len(blocks), "new cumulative", new, flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
