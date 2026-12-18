"""Seal all fresh allocations before allowing the scorer to see reference answers."""
import json
from pathlib import Path
import platform

import numpy as np
import scipy
import sklearn

from experiments.ch4 import core_replay, fresh_data as fd, risk_policy as p, risk_reference
from experiments.ch4 import robust_replay as r, robust_report as rr
from experiments.ch4.budget_pilot import atomic_json


LOCAL = fd.DEST/"local"
LOCK = r.OUT/"risk_protocol.json"
DEV = r.OUT/"risk_dev.json"
FRESH = r.OUT/"risk_fresh.json"
COMPARE = dict(F0="B8", length="B7", semantic="B9", M1="M1")
JOBS = [(scene, j) for scene in ("S1", "S6") for j in (1, 2)]
WEIGHTS = LOCAL/"risk_weights.npz"


def config():
    files = ("risk_policy", "floor_policy", "risk_reference", "risk_replay", "risk_report",
             "budget_learn", "budget_dp", "robust_replay", "robust_report", "unified_budget",
             "unified_labels", "natural_format", "natural_score", "instruct_report",
             "fresh_data", "fresh_probe", "fresh_collect", "final_probe", "budget_report",
             "natural_probe", "directory_limits", "instruct_probe", "natural_pack", "pair_probe",
             "natural_policy", "natural_ablation", "natural_dataset", "unified_capture")
    code = {f: r.sha(Path(__file__).with_name(f+".py").read_bytes().replace(b"\r\n", b"\n"))
            for f in files}
    if r.sha((fd.DEST/"manifest.json").read_bytes()) != fd.MANIFEST_SHA:
        raise ValueError("Unexpected fresh manifest")
    return dict(base="89b3cd7835842578f7a022f8caedddb751ec894a", release=p.rf.RELEASE,
                code=code, model=p.ub.PROTOCOL["model"], revision=p.ub.PROTOCOL["revision"],
                backbone_code="721b651", fresh_manifest=fd.MANIFEST_SHA, plan=p.PROTOCOL,
                floor=p.floor.PLAN, reference=risk_reference.PROTOCOL,
                runtime=dict(python=platform.python_version(), numpy=np.__version__,
                             scipy=scipy.__version__, sklearn=sklearn.__version__))


def publish(path, body):
    doc = dict(body, fingerprint=r.fingerprint(body))
    if path.exists():
        if r.fingerprint(json.loads(path.read_bytes())) != r.fingerprint(doc):
            raise ValueError("Will not replace a different frozen record: "+path.name)
    else:
        atomic_json(path, doc)
    return doc


def read(path):
    data = json.loads(path.read_bytes())
    seal = data.pop("fingerprint")
    if r.fingerprint(data) != seal:
        raise ValueError("Damaged evidence: "+path.name)
    return data, seal


def separate(*splits):
    for name in ("images", "pixels", "documents"):
        groups = [s[name] for s in splits]
        if len(set().union(*groups)) != sum(map(len, groups)):
            raise ValueError("Overlapping "+name)


def training():
    release, _ = p.rf.frozen()
    train, t, train_ids = p.population("train", release)
    dev, d, dev_ids = p.population("dev", release)
    separate(train_ids, dev_ids)
    if len(train_ids["images"]) != 360 or len(dev_ids["images"]) != 180:
        raise ValueError("Unexpected number of images")
    state = p.fit(train, t["y"])
    if not WEIGHTS.exists():
        r.artifact(WEIGHTS, state)
    weights, stamp = r.artifact(WEIGHTS)
    if stamp != r.signature(state):
        raise ValueError("Training replication failed")
    old, frozen, seal = core_replay.original()
    for key in d:
        if not np.array_equal(d[key], frozen[key]):
            raise ValueError("Mismatched development inputs: "+key)
    values, _, _ = p.predict(weights, dev, 1)
    for method, key in COMPARE.items():
        if not np.array_equal(values[method][0], frozen["scores"][r.METHODS.index(key)]):
            raise ValueError("Changed frozen probabilities: "+key)
    info = dict(weights=stamp, training=r.signature(dict(**train, **t)),
                cohorts=r.fingerprint([train_ids, dev_ids]), old_dev=seal)
    return weights, dev, d, info, old


def validate(k, kv, ids, caps, routes, j):
    if (routes.shape != ids.shape or routes.dtype.kind not in "iu"
            or not np.isin(routes, np.arange(4)).all()):
        raise ValueError("Missing or invalid route")
    start = 0
    for n, target, actual, peak, memory in caps.tolist():
        g = ids[start:start+n]
        lane = routes[start:start+n]
        used = k[g, lane]
        if ((target, actual, peak, memory) !=
                (int(k[g, j].sum()), int(used.sum()), int(k[g, j].max()), int(kv[g, j].max()))
                or target != actual or used.max() > peak or kv[g, lane].max() > memory):
            raise ValueError("Reference budget or peak violated")
        start += n
    if start != len(ids):
        raise ValueError("Truncated layout")


def layout(d, scene, j, seed):
    batches = r.layout(d, scene, 20, seed)
    ids = np.concatenate(batches)
    caps = []
    for g in batches:
        widths = d["k"][g, j]
        caps.append([len(g), widths.sum(), widths.sum(), widths.max(), d["kv"][g, j].max()])
    return ids, np.asarray(caps, dtype=np.int64)


def panel_id(scene, j):
    return scene+"-"+r.REAL[j]


def replay(weights, x, d, plan, split, old=None):
    if set(d) != {"k", "kv", "image", "source"} or split not in ("dev", "fresh"):
        raise ValueError("Only blind costs and grouping metadata allowed")
    if (split == "dev") != (old is not None):
        raise ValueError("Wrong comparison binding")
    stamp = r.fingerprint([plan, split, r.signature(weights), r.signature(d), r.signature(x)])
    root = LOCAL/("risk-"+stamp[:16])
    root.mkdir(exist_ok=True)
    preds = {j: p.predict(weights, x, j) for j in (1, 2)}
    panels, evidence = {}, {}
    for scene, j in JOBS:
        key = panel_id(scene, j)
        blocks, seals = [], []
        if old is not None:
            job = (scene, 20, r.REAL[j], "local")
            hist, prev = rr.read_blocks(job, r.folder(), old["protocol"]["inputs"])
            if prev != old["evidence"][r.key(job)]:
                raise ValueError("Changed original assignments")
        for i, seed in enumerate(r.SEEDS):
            ids, caps = layout(d, scene, j, seed)
            mark = r.fingerprint([stamp, scene, j, seed])
            path = root/f"{key}-{seed}.npz"
            if not path.exists():
                routes = p.allocate(d["k"], d["kv"], j, preds[j], ids, caps, seed)
                raw = dict(order=ids, caps=caps, mark=np.asarray(mark), **routes)
                r.artifact(path, raw)
            block, seal = r.artifact(path)
            if (block["mark"].item() != mark or not np.array_equal(ids, block["order"])
                    or not np.array_equal(caps, block["caps"])
                    or not (block["fixed"] == j).all()):
                raise ValueError("Changed allocation checkpoint")
            for name in p.NAMES:
                validate(d["k"], d["kv"], ids, caps, block[name], j)
            if old is not None:
                h = hist[i]
                if (not np.array_equal(ids, h["order"]) or not np.array_equal(caps, h["caps"])
                        or any(not np.array_equal(block[name], h["routes"][r.METHODS.index(tag)])
                               for name, tag in COMPARE.items())):
                    raise ValueError("Frozen comparator policy not reproduced")
            blocks.append(block)
            seals.append(seal)
        panels[key] = {tag: np.stack([b[tag] for b in blocks]) for tag in ("order", "caps", *p.NAMES)}
        evidence[key] = r.fingerprint(seals)
        print(split, key, evidence[key][:16], flush=True)
    return panels, dict(stamp=stamp, allocations=evidence)


def oracle(d, y, block, j):
    """A strict-equality accuracy ceiling. Never exposed to fitting or allocation."""
    result = []
    for ids, caps, seed in zip(block["order"], block["caps"], r.SEEDS, strict=True):
        start = 0
        parts = []
        for n, _, total, peak, mem in caps.tolist():
            perm = np.random.default_rng(seed+start).permutation(n)
            ix = ids[start:start+n][perm]
            cost = np.where(d["kv"][ix] <= mem, d["k"][ix], peak+1)
            parts.append(r.dp.optimize(cost, y[ix], total, peak)[np.argsort(perm)])
            start += n
        route = np.concatenate(parts)
        validate(d["k"], d["kv"], ids, caps, route, j)
        result.append(route)
    return np.stack(result)
