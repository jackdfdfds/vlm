"""Frozen unified replay: whole-image layouts, exact group totals and checkpointed DP."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments.ch4 import budget_dp as dp


SEEDS = (42, 123, 2026, 777, 31415, 2718, 1618, 2027, 901, 65537)
SIZES = (5, 10, 20, 30, 50)
RATES = ("8.3", "10", "15", "20", "25", "30", "40", "50")
REAL = ("8.3", "20", "30", "50")
SOURCES = ("VQAv2", "ChartQA", "TextVQA", "DocVQA", "TabMWP")
SCENES = ("S1", "S1_60", *(f"S{i}_{p}" for i in (2, 3, 4) for p in (40, 60, 80)),
          "S5", "S6", "S7", "S7_split", "S8", "S8_wide")
METHODS = ("B7", "B8", "B9", "B10", "B11", "M1", "M2", "M3", "M4", "oracle")
BYTES = 212992
ROOT = Path("outputs/raw/budget/natural_v1/local/robust")
OUT = Path("outputs/ch4_probe")
BASE_SHA = "b2f757eb71a4cc806aa13259969cbb8d5f110c582de5bd607e3f37fd67c08939"
PLAN = dict(base="fc13223", report=BASE_SHA, seeds=SEEDS, sizes=SIZES, rates=RATES,
            scenes=SCENES, methods=METHODS, primary="S1, 20 requests, local 20%, M1 vs fixed/B7/B8",
            nearest="Closest reachable total after both caps, prefer lower at equal distance",
            geometry="Original aligned widths. Local per-batch target peaks or common 50% peaks.",
            sampling="Complete images without replacement within each seed. S2-S4 use 60 questions "
                     "in three batches, balancing the source quotas within each batch. "
                     "S5 has one table in every 19 or 21 requests. "
                     "S7 keeps mixed batch peaks and locks source budgets. S7_split regroups. "
                     "S8 stable sort after image shuffle. S8_wide same grouping with 50% caps.")


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def fingerprint(obj):
    return sha(json.dumps(obj, sort_keys=True, allow_nan=False).encode())


def signature(arrays):
    return fingerprint({k: (str(v.dtype), v.shape, sha(v.tobytes())) for k, v in arrays.items()})


def config():
    return dict(PLAN, code={Path(f).name: sha(Path(f).read_bytes().replace(b"\r\n", b"\n"))
                           for f in (__file__, dp.__file__)})


def artifact(path, values=None):
    if values is not None:
        tmp = path.with_suffix(".part")
        with tmp.open("wb") as f:
            np.savez_compressed(f, **values, seal=signature(values))
        tmp.replace(path)
    with np.load(path, allow_pickle=False) as f:
        arrays = dict(f)
    seal = arrays.pop("seal").item()
    if signature(arrays) != seal:
        raise ValueError(f"Changed checkpoint {path.name}")
    return arrays, seal


def width(n, a, p, rate):
    rho = float(rate)/100 if rate != "8.3" else .083
    if n != a+4*p or min(a, p) <= 0:
        raise ValueError("Bad image geometry")
    return min(p, max(1, round(max(round(n*rho), round(n*(.08+rho))-a)/4)))


def prepare():
    from experiments.ch4 import unified_budget as ub
    from experiments.ch4.budget_report import question_budget

    blob = (OUT/"unified_budget.json").read_bytes().replace(b"\r\n", b"\n")
    if sha(blob) != BASE_SHA:
        raise ValueError("Changed fc13223 report")
    previous = json.loads(blob)
    path = ub.ex.LOCAL/"unified_routes.npz"
    with np.load(path, allow_pickle=False) as f:
        saved = dict(f)
    if ub.freeze(path, saved, verify_only=True) != previous["evidence"]["routes"]:
        raise ValueError("Changed frozen predictions")
    rows, e = ub.labels.load("dev")
    train, t = ub.labels.load("train")
    if e != previous["evidence"]["dev"]["labels"] or t != previous["evidence"]["train"]["labels"]:
        raise ValueError("Labels or costs changed")
    scores = {}
    for name in ub.NAMES:
        v = saved["p."+name]
        if v.shape != (5, 300, 4) or not np.isfinite(v).all() or not (v == v[0]).all():
            raise ValueError("Expected seed-invariant frozen LR scores")
        scores[name] = v[0]
    refs = ub.dx.references("dev")
    tiers = np.array([ub.dx.pol.LANES.index(question_budget(q["question"])) for q in refs])
    scores["B10"] = -np.abs(tiers[:, None]-np.arange(4))
    scores["B11"] = ub.prompt_prior([r["protocol"] for r in train],
                                   ub.ex.labels(train, "correct"), [r["protocol"] for r in rows])
    k = ub.ex.labels(rows, "k").astype(int)
    kv = (ub.ex.labels(rows, "live_visual_kv_mb")*2**20).astype(np.int64)
    y = ub.ex.labels(rows, "correct").astype(int)
    visual = np.array([r["visual"] for r in rows])
    if (any(q["uid"] != r["uid"] or q["image_sha256"] != r["image_sha256"]
            for q, r in zip(refs, rows, strict=True)) or
            not np.array_equal(k*BYTES, ub.ex.labels(rows, "pcie_bytes"))
            or ub.ex.labels(rows, "truncated", ub.dx.LABELS).any()):
        raise ValueError("Mismatched outcomes or truncation")
    pages = ub.ex.labels(rows, "k", ("F",)).ravel().astype(int)
    anchors = visual-4*pages
    virtual = np.array([[width(int(n), int(a), int(p), r) for r in RATES]
                        for n, a, p in zip(visual, anchors, pages, strict=True)])
    base = (2*visual+26*anchors)*2048 + pages*6208
    if (not np.array_equal(k, virtual[:, [RATES.index(r) for r in REAL]])
            or not np.array_equal(kv, base[:, None]+k*BYTES)):
        raise ValueError("Mismatch with original physical lanes")
    scores["oracle"] = y
    arr = dict(k=k, kv=kv, virtual=virtual, base=base, visual=visual, y=y, tier=tiers,
               full=ub.ex.labels(rows, "correct", ("F",)).ravel().astype(int),
               full_mem=ub.ex.labels(rows, "live_visual_kv_mb", ("F",)).ravel(),
               pages=pages, image=np.array([r["image"] for r in rows]),
               source=np.array([SOURCES.index(r["dataset"]) for r in rows]),
               task=np.array([r["task"] for r in rows]),
               scores=np.stack([scores[name] for name in METHODS]).astype(float))
    if len(set(arr["image"])) != 180 or np.bincount(arr["source"]).tolist() != [60]*5:
        raise ValueError("Wrong dev population")
    return arr


def quotas(scene, seed):
    """Per-draw question counts. Even numbers keep all non-table pairs intact."""
    if scene == "S1_60":
        return [12]*5
    if scene.startswith(("S2_", "S3_", "S4_")):
        group, pct = scene.split("_")
        count = int(pct)*60//100
        if group == "S2":
            small = (60-count)//8*2
            rest = [small]*4
            for i in np.roll(np.arange(4), 2*(SEEDS.index(seed) % 2))[:(60-count-4*small)//2]:
                rest[i] += 2
            return [count, *rest]
        majority = (1, 4) if group == "S3" else (2, 3)
        return [count//2 if i in majority else (60-count)//3 for i in range(5)]
    if scene == "S5":
        sizes = [48]*4+[10]
        sizes[SEEDS.index(seed) % 4] -= 2
        return sizes
    if scene == "S6":
        return [60]*4+[0]
    return [60]*5


def balanced_batches(data, idx, scene, size, seed):
    """Distribute the sampled whole images, so sparse sources never accumulate in the first batch."""
    src = data["source"]
    count, tail = divmod(len(idx), size)
    if tail or size != 20:
        raise ValueError("Stratified panels require target size 20")
    rng = np.random.default_rng([seed, 212])
    batches = [[] for _ in range(count)]
    # Non-table images have two questions each. Cycle any leftover pairs
    # across the shortest batches; randomize ties, preserving the input pairs.
    for s in range(4):
        images = idx[src[idx] == s].reshape(-1, 2)
        ranks = sorted(rng.permutation(count), key=lambda j: len(batches[j]))
        for j, pair in enumerate(images):
            batches[ranks[j % count]].append(pair)
    tables = iter(idx[src[idx] == 4])
    result = []
    for batch in batches:
        singles = 1 if scene == "S5" else size-2*len(batch)
        if singles < 0:
            raise ValueError("Overfilled stratified batch")
        batch.extend(np.array([next(tables)]) for _ in range(singles))
        result.append(np.concatenate([batch[i] for i in rng.permutation(len(batch))]))
    if sorted(np.concatenate(result)) != sorted(idx):
        raise ValueError("Stratified allocation does not cover the sampled images")
    return result


def layout(data, scene, size, seed):
    if scene not in SCENES or size not in SIZES:
        raise ValueError("Unknown design")
    image, source = data["image"], data["source"]
    blocks = defaultdict(list)
    for i, key in enumerate(image):
        blocks[key].append(i)
    limit = quotas(scene, seed)
    left = list(limit)
    groups, order = list(blocks.values()), []
    for i in np.random.default_rng(seed).permutation(len(groups)):
        g = groups[i]
        ds = source[g[0]]
        if len(g) != (1 if ds == 4 else 2) or not (source[g] == ds).all():
            raise ValueError("Broken source or image")
        if left[ds]:
            order.extend(g)
            left[ds] -= len(g)
    idx = np.array(order, int)
    if (any(left) or len(np.unique(idx)) != len(idx)
            or np.bincount(source[idx], minlength=5).tolist() != limit):
        raise ValueError("Sampling failed")
    if scene in ("S1_60", "S5") or scene.startswith(("S2_", "S3_", "S4_")):
        return balanced_batches(data, idx, scene, size, seed)
    if scene.startswith("S8"):
        idx = idx[np.argsort(data["visual"][idx], kind="stable")]
    elif scene == "S7_split":
        idx = idx[np.argsort(source[idx], kind="stable")]
    ends = [i+int(image[idx[i-1]] == image[idx[i]]) for i in range(size, len(idx), size)]
    batches = np.split(idx, ends)
    if any(len(g) == 0 or (scene == "S7_split" and len(set(source[g])) > 1) for g in batches):
        raise ValueError("Bad batch partition")
    return batches


def reachable(costs, peak, target):
    """Bit i is set iff exact total i is reachable. No utility or label input."""
    bits = 1
    for row in costs.tolist():
        prev, bits = bits, 0
        for k in row:
            if k <= peak:
                bits |= prev << k
        if not bits:
            raise ValueError("No feasible tier")
    low = (bits & ((1 << (target+1))-1)).bit_length()-1
    above = bits >> target
    high = target+(above & -above).bit_length()-1 if above else None
    if high is None or (low >= 0 and target-low <= high-target):
        return low
    return high


def job_list():
    jobs = [(s, 20, r, "wide" if s == "S8_wide" else "local")
            for s in SCENES for r in ("20", "30")]
    jobs += [("S1", n, r, "local") for n in SIZES if n != 20 for r in ("20", "30")]
    jobs += [("S1", 20, r, mode) for mode in ("local", "wide") for r in RATES
             if mode == "wide" or r not in ("20", "30")]
    return jobs


def key(job):
    return "-".join(map(str, job))


def constraints(d, g, rate, mode):
    target = d["virtual"][g, RATES.index(rate)]
    widths = target if mode == "local" else d["k"][g, -1]
    peak = int(widths.max())
    mem = int((d["base"][g] + widths*BYTES).max())
    cost = np.where(d["kv"][g] > mem, peak+1, d["k"][g])
    requested = int(target.sum())
    return cost, requested, peak, mem


def solve(d, job, seed):
    scene, size, rate, mode = job
    batches = layout(d, scene, size, seed)
    output = np.full((len(METHODS), len(d["image"])), -1, dtype=np.int8)
    uniform = np.zeros_like(d["k"], dtype=float)
    caps = []
    offset = 0
    for g in batches:
        cost, want, peak, mem = constraints(d, g, rate, mode)
        actual = 0
        parts = ([np.flatnonzero(d["source"][g] == i) for i in range(5)]
                 if scene == "S7" else [np.arange(len(g))])
        for part in parts:
            if not len(part):
                continue
            ids = g[part]
            requested = int(d["virtual"][ids, RATES.index(rate)].sum())
            cap = reachable(cost[part], peak, requested)
            if rate in REAL and requested != cap:
                raise ValueError("Lost feasible fixed allocation")
            actual += cap
            p = dp.uniform(cost[part], cap, peak)
            if (not np.allclose(p.sum(1), 1) or (cost[part][p > 0] > peak).any()
                    or abs((p*d["k"][ids]).sum()-cap) > 1e-7):
                raise ValueError("Random cost mismatch")
            uniform[ids] = p
            perm = np.random.default_rng(seed + offset + int(part[0])).permutation(len(ids))
            ix = ids[perm]
            c = cost[part[perm]]
            for m, v in enumerate(d["scores"]):
                route = dp.optimize(c, v[ix], cap, peak)
                if (int(d["k"][ix, route].sum()) != cap or (d["k"][ix, route] > peak).any()
                        or (d["kv"][ix, route] > mem).any()):
                    raise ValueError("Budget mismatch")
                output[m, ix] = route
        caps.append([len(g), want, actual, peak, mem])
        offset += len(g)
    order = np.concatenate(batches)
    if (output[:, order] < 0).any():
        raise ValueError("Missing assignment")
    return dict(routes=output[:, order], random=uniform[order], order=order, caps=np.array(caps))


def folder():
    return ROOT/fingerprint(config())[:16]


def worker(args):
    job, seed = args
    root = folder()
    d, data_seal = artifact(root/"input.npz")
    stamp = fingerprint([config(), data_seal, job, seed])
    path = root/f"{key(job)}-{seed}.npz"
    if path.exists():
        block, _ = artifact(path)
        if block["stamp"].item() != stamp:
            raise ValueError("Incompatible restart")
        return False
    block = solve(d, job, seed)
    artifact(path, dict(block, stamp=np.asarray(stamp)))
    return True


def run(workers):
    root = folder()
    root.mkdir(parents=True, exist_ok=True)
    d = prepare()
    inputs = root/"input.npz"
    if inputs.exists() and artifact(inputs)[1] != signature(d):
        raise ValueError("Input fingerprint changed")
    if not inputs.exists():
        artifact(inputs, d)
    cfg = dict(config(), inputs=signature(d), jobs=job_list())
    (root/"plan.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    tasks = [(job, seed) for job in job_list() for seed in SEEDS]
    print(root, "jobs", len(tasks), "processes", workers, flush=True)
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        count = 0
        for i, result in enumerate(as_completed(pool.submit(worker, job) for job in tasks), 1):
            count += result.result()
            if i % 40 == 0 or i == len(tasks):
                print(i, "checked", count, "new", round(perf_counter()-start, 2), "s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=min(5, os.cpu_count() or 1))
    run(parser.parse_args().workers)
