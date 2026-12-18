"""E3. Reroute the original 300 dev requests, varying only the loss multiplier."""
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from experiments.ch4 import risk_policy as p, risk_replay as run, risk_solver
from experiments.ch4 import robust_replay as r, robust_report as rr


RELEASE = "4b1a0cf178708ffb1577caecedadd31ac7ac6ca26e3a4fb7d640a32fefd0282f"
LAMBDAS = {"L0": 0, "Pair": 1, "L1.5": 1.5, "Risk": 2, "L3": 3, "L5": 5}
CONTROLS = ("fixed", "F0", "WEIGHT", "semantic", "M1", "Pair", "Risk", "oracle")
PLAN = dict(
    population="Only original dev, no fitting or selection. Labels are used for evaluation "
               "and a separate accuracy oracle. Inputs and weights checked against risk_dev.",
    layout="Same seed order, ties and measured lanes for all methods. Exact K within each batch; "
           "individual K and live visual memory cannot exceed the corresponding reference peaks.",
    objective="For each lambda rerun exact DP on predicted win - lambda*loss relative to "
              "the fixed tier. Pair=1, Risk=2. Report utility always as correct minus harmed "
              "for comparability, irrespective of routing multiplier.",
    calibration="Loss ECE uses ten fixed equal-width probability bins weighted by count. "
                "Common frozen loss heads score all policies' actions, reference probability zero. "
                "Changed-only metrics omit requests staying at reference. No calibrator fitted.",
    counts="Means per layout. Accuracy, harm, ECE and conditional rates are fractions. "
           "Up/down loss rates divide by requests moving in that direction, null if none. "
           "source net, harm, rescue and pages_delta are changes relative to the fixed tier.",
    intervals="Descriptive only. Differences in pp for left minus right. Paired image bootstrap "
              "within source uses all appearances of a sampled image, holding source weights. "
              "Batch bootstrap mixes separate within-layout draws. Conditional on frozen routes, "
              "no reallocation, multiplicity correction or generalization claim.",
    seeds=r.SEEDS, draws=rr.DRAWS, rates=r.REAL, bytes_per_page=r.BYTES)


def development():
    old, seal = run.read(run.DEV)
    if seal != RELEASE or tuple(old["seeds"]) != r.SEEDS:
        raise ValueError("Changed original development evidence")
    state, stamp = r.artifact(run.WEIGHTS)
    if stamp != old["training"]["weights"] or state["y"].shape != (600, 4):
        raise ValueError("Need original frozen weights")
    x, d, _ = p.population("dev", p.rf.frozen()[0])
    refs = p.ns.references("dev")
    d["visual"] = np.rint(np.exp(x["length"].ravel())).astype(int)
    d["task"] = np.unique([v["dataset"]+"/"+v["type"] for v in refs], return_inverse=True)[1]
    if (len(refs) != 300 or len(np.unique(d["image"])) != 180
            or np.bincount(d["source"]).tolist() != [60]*5
            or not np.array_equal(d["kv"]-r.BYTES*d["k"],
                                  np.repeat((d["kv"]-r.BYTES*d["k"])[:, :1], 4, 1))):
        raise ValueError("Wrong population or physical costs")
    return old, state, x, d


def probabilities(state, x, j, sweep):
    original, _, flags = p.predict(state, x, j)
    z = p.project(state, x)
    rate = p.eval_lr(state, "change"+str(j), z["pair"], 8)
    win, loss = np.split(rate, 2, axis=1)
    scores = {tag: original[tag][0] for tag in ("F0", "semantic", "M1")}
    scores.update({tag: win-lam*loss for tag, lam in LAMBDAS.items() if sweep or tag in CONTROLS})
    if any(not np.array_equal(original[tag][0], scores[tag]) for tag in ("Pair", "Risk")):
        raise ValueError("Changed Pair or Risk predictions")
    return scores, win, loss, flags


def calibration(scores, labels):
    scores, labels = np.asarray(scores), np.asarray(labels)
    if (not scores.size or scores.shape != labels.shape or not np.isfinite(scores).all()
            or scores.min() < 0 or scores.max() > 1 or not np.isin(labels, [0, 1]).all()):
        raise ValueError("Expected probabilities paired with binary labels")
    bins = np.minimum(9, (scores*10).astype(int)).ravel()
    gap = np.bincount(bins, weights=(scores-labels).ravel(), minlength=10)
    return dict(ece=float(np.abs(gap).sum()/scores.size), brier=float(np.mean((scores-labels)**2)),
                expected=float(scores.mean()), observed=float(labels.mean()))


def verify_layout(images, batches, n):
    """Reject duplicate requests, partial images and splits across batches."""
    if not batches or any(np.asarray(g).ndim != 1 or not len(g) for g in batches):
        raise ValueError("Empty or malformed batch")
    ids = np.concatenate(batches)
    if (ids.dtype.kind not in "iu" or len(ids) != n or len(np.unique(ids)) != n
            or ids.min() < 0 or ids.max() >= len(images)):
        raise ValueError("Bad layout or duplicate question")
    seen = set()
    for batch in batches:
        used = set(images[batch])
        if used & seen:
            raise ValueError("Split image")
        seen.update(used)
    if np.isin(images, list(seen)).sum() != n:
        raise ValueError("Partial image")
    return ids


def route(k, kv, j, scores, flags, batches, seed):
    """Answer-blind allocation. The oracle is computed separately after every layout is fixed."""
    order = np.concatenate(batches)
    lanes = {name: [] for name in ("fixed", "WEIGHT", *scores)}
    caps, flexible, offset = [], 0, 0
    for g in batches:
        n = len(g)
        ref = k[g, j]
        total, peak, mem = int(ref.sum()), int(ref.max()), int(kv[g, j].max())
        caps.append([n, total, total, peak, mem])
        perm = np.random.default_rng(seed+offset).permutation(n)
        ix, inv = g[perm], np.argsort(perm)
        cost = np.where(kv[ix] > mem, peak+1, k[ix])
        marginal = r.dp.uniform(cost, total, peak)
        flexible += int(np.any((marginal > 0) & (k[ix] != k[ix, [j]][:, None]), axis=1).sum())
        lanes["fixed"].append(np.full(n, j))
        lanes["WEIGHT"].append(p.floor.route(k[g], kv[g], flags[g], j, perm, "WEIGHT"))
        for name, v in scores.items():
            lanes[name].append(risk_solver.solve(cost, v[ix], total, peak)[inv])
        offset += n
    caps = np.asarray(caps, dtype=np.int64)
    for name, blocks in lanes.items():
        lanes[name] = np.concatenate(blocks)
        run.validate(k, kv, order, caps, lanes[name], j)
    return dict(**lanes, order=order, caps=caps, flexible=flexible)


def entropy(counts):
    proportions = counts[counts > 0]/counts.sum()
    return 0. if len(counts) < 2 else float(-(proportions*np.log(proportions)).sum()/np.log(len(counts)))


def diversity(d, j, layouts):
    measures = []
    for layout in layouts:
        for g in layout:
            v, k = d["visual"][g], d["k"][g, j]
            sources = np.bincount(d["source"][g], minlength=len(r.SOURCES))
            tasks = np.bincount(d["task"][g], minlength=d["task"].max()+1)
            measures.append((v.std()/v.mean(), k.std()/k.mean(), entropy(sources), entropy(tasks),
                             np.count_nonzero(sources), v.max()/v.min()))
    names = ("visual_cv", "cost_cv", "source_entropy", "task_entropy", "mean_sources", "visual_ratio")
    return {key: float(v) for key, v in zip(names, np.mean(measures, axis=0), strict=True)}


def count(x):
    return float(x.sum()/len(x))


def metrics(d, j, ids, lanes, win, loss):
    k, y = d["k"], d["y"]
    used, base = k[ids, lanes], k[ids, j]
    up, down = used > base, used < base
    hit, ref = y[ids, lanes], y[ids, j]
    rescued, harmed = hit > ref, hit < ref
    if np.any((rescued | harmed) & (used == base)) or np.any((used-base).sum(1)):
        raise ValueError("Question changed without a budget change, or unequal K")
    q = loss[ids, lanes]
    cal = calibration(q, harmed)
    change = up | down
    source = d["source"][ids]
    by_source = {}
    for i, name in enumerate(r.SOURCES):
        mask = source == i
        if mask.any():
            by_source[name] = dict(n=count(mask), correct=count(hit*mask), net=count((hit-ref)*mask),
                                   harmed=count(harmed & mask), rescued=count(rescued & mask),
                                   pages_delta=count((used-base)*mask))
    result = dict(correct=count(hit), accuracy=float(hit.mean()), harmed=count(harmed),
                  rescued=count(rescued), utility=count(hit-harmed), loss_rate=float(harmed.mean()),
                  loss_ece=cal["ece"], brier=cal["brier"], predicted_loss=count(q),
                  predicted_gain=count(win[ids, lanes]),
                  changed_calibration=calibration(q[change], harmed[change]) if change.any() else None,
                  mean_k=float(used.mean()), peak_k=int(used.max()),
                  mean_refill_mib=float(used.mean()*r.BYTES/2**20),
                  mean_kv_mib=float(d["kv"][ids, lanes].mean()/2**20),
                  peak_kv_mib=float(d["kv"][ids, lanes].max()/2**20),
                  seed_correct=hit.sum(1).tolist(), seed_harmed=harmed.sum(1).tolist(),
                  accuracy_sd_pp=float(hit.mean(1).std(ddof=1)*100), sources=by_source)
    for name, mask in (("up", up), ("down", down)):
        result[name] = count(mask)
        result[name+"_lost"] = count(mask & harmed)
        result[name+"_loss_rate"] = float(harmed[mask].mean()) if mask.any() else None
    return result, np.stack([hit, harmed, hit-harmed], axis=-1)


def contrasts(d, ids, caps, outcomes, sweep):
    names = list(outcomes)
    samples = np.concatenate(list(outcomes.values()), axis=-1)
    draws = [rr.repeated_image_draws(d["image"][ids], d["source"][ids], samples),
             rr.batch_draws(caps, samples)]
    pairs = [(m, "fixed") for m in names if m != "fixed"]
    pairs += [("Risk", m) for m in names if m not in ("fixed", "Risk")]
    if sweep:
        pairs += list(zip(list(LAMBDAS)[1:], list(LAMBDAS)[:-1], strict=True))
    result = {}
    for a, b in dict.fromkeys(pairs):
        row = {}
        for h, tag in enumerate(("accuracy", "harm", "utility")):
            i, k = 3*names.index(a)+h, 3*names.index(b)+h
            delta = samples[..., i]-samples[..., k]
            ci = [np.percentile((v[:, i]-v[:, k])*100, [2.5, 97.5]).tolist() for v in draws]
            row[tag] = dict(estimate=float(delta.mean()*100), image95=ci[0], batch95=ci[1])
        result[a+"-"+b] = row
    return result


def panel(d, j, inputs, layouts, n, *, sweep):
    scores, win, loss, flags = inputs
    blocks = []
    for seed, groups in zip(r.SEEDS, layouts, strict=True):
        verify_layout(d["image"], groups, n)
        blocks.append(route(d["k"], d["kv"], j, scores, flags, groups, seed))
    data = {key: np.stack([v[key] for v in blocks]) for key in blocks[0]}
    ids, caps = data["order"], data["caps"]
    data["oracle"] = run.oracle(d, d["y"], data, j)
    methods, outcomes = {}, {}
    for name in dict.fromkeys((*CONTROLS, *scores)):
        methods[name], outcomes[name] = metrics(d, j, ids, data[name], win, loss)
    if any(np.any(np.subtract(row["seed_correct"], methods["oracle"]["seed_correct"]) > 0)
           for row in methods.values()):
        raise ValueError("Exceeded accuracy oracle")
    if sweep:
        # The optimal *predicted* loss cannot increase with lambda. Actual harm may.
        predicted = [methods[name]["predicted_loss"] for name in LAMBDAS]
        if (np.diff(predicted) > 1e-9).any():
            raise ValueError("Predicted loss increased under stronger penalty")
    tables = d["source"][ids] == 4
    return dict(n=n, unique_questions=len(np.unique(ids)), unique_images=len(np.unique(d["image"][ids])),
                batches_per_seed=int(caps.shape[1]), min_batch=int(caps[:, :, 0].min()),
                max_batch=int(caps[:, :, 0].max()), table_fraction=float(tables.mean()),
                tables_per_seed=tables.sum(1).tolist(), appearances=int(ids.size),
                flexible_rate=float(data["flexible"].sum()/ids.size), methods=methods,
                contrasts=contrasts(d, ids, caps, outcomes, sweep), **diversity(d, j, layouts),
                assignments=r.signature(data))


def reproduce(result, previous):
    for name in CONTROLS:
        now = result["methods"][name]
        old = previous["methods"][name]
        if (any(now["seed_"+k] != old["per_seed"][k] for k in ("correct", "harmed"))
                or any(not np.isclose(now[k], old[k]) for k in
                       ("correct", "harmed", "rescued", "utility", "up", "down", "peak_k",
                        "mean_k", "mean_kv_mib", "peak_kv_mib", "down_lost", "up_lost"))):
            raise ValueError("Did not reproduce frozen development results for "+name)


def protocol(extra, extra_code=()):
    code = {Path(v).name: r.sha(Path(v).read_bytes().replace(b"\r\n", b"\n")) for v in
            (__file__, p.__file__, p.floor.__file__, risk_solver.__file__, r.__file__,
             r.dp.__file__, rr.__file__, run.__file__, *extra_code)}
    return dict(**PLAN, **extra, development=RELEASE, code=code)


def resume(config, key, work):
    root = r.ROOT/"risk_dev"/r.fingerprint(config)[:16]
    root.mkdir(exist_ok=True, parents=True)
    path = root/(key+".json")
    stamp = r.fingerprint([config, key])
    if not path.exists():
        run.publish(path, dict(stamp=stamp, result=work()))
    saved, _ = run.read(path)
    if stamp != saved["stamp"]:
        raise ValueError("Different checkpoint protocol")
    return saved["result"]


def save(name, **data):
    result = dict(**data, fingerprint=r.fingerprint(data))
    run.atomic_json(r.OUT/(name+".json"), result)
    print(name, result["fingerprint"], flush=True)


def main():
    old, state, x, d = development()
    config = protocol(dict(experiment="E3", lambdas=LAMBDAS, weights=old["training"]["weights"]))
    panels = {}
    layouts = [r.layout(d, "S1", 20, seed) for seed in r.SEEDS]
    for j in (1, 2):
        key = run.panel_id("S1", j)
        inputs = probabilities(state, x, j, True)
        result = resume(config, key, lambda: panel(d, j, inputs, layouts, 300, sweep=True))
        reproduce(result, old["panels"][key])
        result["loss_calibration_by_tier"] = {
            rate: calibration(inputs[2][:, l], d["y"][:, l] < d["y"][:, j])
            for l, rate in enumerate(r.REAL) if l != j}
        panels[key] = result
        print(key, {m: (v["correct"], v["harmed"]) for m, v in result["methods"].items()}, flush=True)
    save("risk_sensitivity", protocol=config, panels=panels)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
