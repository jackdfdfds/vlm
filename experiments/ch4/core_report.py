"""Paired quality, prediction and cost accounting for the three core controls."""
import json

import numpy as np
from threadpoolctl import threadpool_limits

from experiments.ch4 import core_bench, core_models as models, core_replay as run
from experiments.ch4 import robust_mechanism as mechanism, robust_replay as r, robust_report as rr
from experiments.ch4.budget_pilot import atomic_json


PROTOCOL = dict(
    outcomes="Only observed four-lane correctness. Nonmonotone iff any 1 precedes a 0. "
             "Class breakdown and oracle see dev outcomes only after prediction. C2/A2 are exact "
             "expectations, with maximal feasible peaks. Predicted = sum of frozen M1 probabilities "
             "on chosen lanes per layout, including fixed and oracle routes.",
    inference="Primary family of five at S1, 20 requests, 20%, exact totals. Paired percentile "
              "intervals in percentage points. Same 5000 source-stratified image-cluster draws "
              "as 82433ff with all appearances kept together; batch intervals mix 500 bootstrap "
              "samples of whole batches per layout. 99% Bonferroni intervals for the five contrasts "
              "separately by resampling unit. Conditional on fitted models and assignments. All other "
              "tests exploratory. Layouts are not independent test sets.",
    allocation="Reused 82433ff exact routes, caps and A2 marginals. New routes see the same "
               "seeded tie permutation. Slack only: upper bound instead of exact total for A3-A7. "
               "Do not compare different feasibility sets as if both optimized the same problem.",
    metrics="Accuracy, utilization and rates are fractions; counts averaged over ten layouts. "
            "Peak_K and peak resident MiB are single-request maxima. Prediction objective units are "
            "expected correct counts. K is width per head, measured refill cost 212992 bytes per K. "
            "False downgrade is a lost answer under less K than the fixed reference. "
            "AUC ranks 20 to 50 wrong-to-right outcomes by the utility difference.",
    swap="Conditional on each same-image pair's two assigned tiers. Random orientation averages "
         "the two possible orientations. Tier difference alone is not evidence of better routing.")


def trials(job, old, inputs, prediction_seal, folder):
    blocks, upstream = rr.read_blocks(job, r.folder(), inputs)
    if upstream != old["evidence"][r.key(job)]:
        raise ValueError("Changed base assignments")
    parts, seals = [], []
    for seed in r.SEEDS:
        a, seal = r.artifact(folder/f"{r.key(job)}-{seed}.npz")
        if a.pop("stamp").item() != run.stamp(job, seed, upstream, prediction_seal):
            raise ValueError("Mismatched replay stamp")
        parts.append(a)
        seals.append(seal)
    extra = {key: np.stack([a[key] for a in parts]) for key in parts[0]}
    return blocks, extra, r.fingerprint(seals)


def contrasts(d, ids, caps, hits, primary):
    names = list(hits)
    vals = np.stack(list(hits.values()), axis=-1)
    image = rr.repeated_image_draws(d["image"][ids], d["source"][ids], vals)
    batch = rr.batch_draws(caps, vals)
    fixed = "C1" if "C1" in hits else "A1"
    contrasts = [f"{a}-{fixed}" for a in names if a != fixed]
    if fixed == "C1":
        contrasts += ["F5-F1", "F7-F3", "F4-F1", "F4-F3", "F6-F2", "F4-F8_global", "F4-F8_cond"]
        contrasts += ["C7-"+n for n in ("C2", "C3", "C4", "C5", "C6", "C8", "C9")]
    else:
        contrasts += ["A6-"+n for n in ("A2", "A3", "A4", "A5", "A7")]
        contrasts += ["A6_slack-"+n+"_slack" for n in ("A3", "A4", "A5", "A7")]
    out = {}
    for key in contrasts:
        a, b = key.split("-")
        i, j = names.index(a), names.index(b)
        diff = hits[a]-hits[b]
        seed_delta = diff.mean(1)*100
        row = dict(estimate=float(100*diff.mean()), seed_delta_pp=seed_delta.tolist(),
                   wins=int((seed_delta > 1e-9).sum()), ties=int((np.abs(seed_delta) <= 1e-9).sum()))
        for kind, draws in (("image", image), ("batch", batch)):
            delta = 100*(draws[:, i]-draws[:, j])
            row[kind+"_ci"] = np.percentile(delta, [2.5, 97.5]).tolist()
            if primary and key in run.PRIMARY:
                alpha = 2.5/len(run.PRIMARY)
                row["bonferroni_"+kind] = np.percentile(delta, [alpha, 100-alpha]).tolist()
        out[key] = row
    return out


def paired_swaps(d, ids, routes, j):
    pairs = mechanism._pairs(d)
    if not np.isin(pairs, ids[0]).all():
        raise ValueError("Missing pair")
    a = np.full(len(d["image"]), -1, int)
    records = []
    for ix, lanes in zip(ids, routes, strict=True):
        a[ix] = lanes
        records.append(mechanism._swap(d["y"], a, j, pairs))
    return mechanism._average(records)


def masks(y):
    negative = (np.diff(y.astype(int), axis=-1) < 0).any(-1)
    return dict(nonmonotone=negative, monotone=~negative, never=~y.any(-1))


def subgroup(z, mask):
    use = int(mask.sum())
    return dict(n=use//len(z), correct=float(z[mask].sum()/len(z)),
                accuracy=float(z[mask].mean()) if use else None)


def at_most_space(d, ids, caps):
    """A lane can appear if it fits alongside every other row's cheapest feasible lane."""
    movable = []
    for order, batches in zip(ids, caps, strict=True):
        offset, count = 0, 0
        for n, _, total, peak, mem in batches:
            g = order[offset:offset+n]
            k = d["k"][g]
            valid = (k <= peak) & (d["kv"][g] <= mem)
            minimum = np.where(valid, k, total+1).min(1)
            if minimum.sum() > total:
                raise ValueError("Unreachable upper bound")
            space = valid & (k <= (total-minimum.sum()+minimum)[:, None])
            count += int((space.sum(1) >= 2).sum())
            offset += n
        movable.append(count)
    return dict(flexible_by_seed=movable, flexible_rate=float(sum(movable)/ids.size))


def split_routes(blocks, extras, j, kind):
    routes = np.stack([a["routes"] for a in blocks])
    def get(name):
        return routes[:, r.METHODS.index(name)]
    fixed = np.full_like(routes[:, 0], j)
    if kind == "panels":
        return dict(F0=get("B8"), F1=get("B7"), F4=get("M1"), C1=fixed, C2=None, C3=get("B10"),
                    C7=get("M1"), C8=get("M3"), C9=get("oracle"),
                    **{k: a for k, a in extras.items() if k.startswith(("F", "C"))})
    return dict(A1=fixed, A2=None, A6=get("M1"), A7=get("oracle"),
                **{k: a for k, a in extras.items() if k.startswith("A")})


def check_and_measure(d, ids, caps, routes, random, j):
    """Validate realized costs batch by batch, then evaluate observed outcomes."""
    k, kv, y = (d[key][ids] for key in ("k", "kv", "y"))
    frozen = d["scores"][r.METHODS.index("M1")][ids]
    groups = masks(y)
    src = np.array(r.SOURCES)[d["source"][ids]]
    tasks = np.char.add(np.char.add(src, "/"), d["task"][ids])
    baseline = k[:, :, j]
    hits, costs, memory, pred = {}, {}, {}, {}
    out = {}
    for name, lanes in routes.items():
        if lanes is not None and (lanes.shape != ids.shape or lanes.min() < 0 or lanes.max() > 3):
            raise ValueError("Invalid route")
        p = random if lanes is None else np.eye(4)[lanes]
        if p.min() < 0 or not np.allclose(p.sum(2), 1):
            raise ValueError("Invalid assignment")
        hits[name], costs[name], memory[name], pred[name] = [
            (p*v).sum(-1) for v in (y, k, kv, frozen)]
        slack = name.endswith("_slack")
        unused = []
        for t, batch in enumerate(caps):
            offset = 0
            for n, want, total, peak, mem in batch:
                g = slice(offset, offset+n)
                possible = p[t, g] > 0
                left = total-costs[name][t, g].sum()
                if (want != total or left < -1e-7 or (not slack and abs(left) > 1e-7)
                        or k[t, g][possible].max() > peak or kv[t, g][possible].max() > mem):
                    raise ValueError(f"Budget violation {name}")
                unused.append(float(left) if abs(left) > 1e-7 else 0.)
                offset += n
            if offset != ids.shape[1]:
                raise ValueError("Incomplete layout")
        stats = rr.measures(name, hits, costs, memory, k[:, :, -1].mean(), src, tasks)
        down = p*(k < baseline[:, :, None])
        loss = float((down*(y < y[:, :, j, None])).sum())
        stats.update(peak_k=int(k[p > 0].max()), peak_kv_mib=float(kv[p > 0].max()/rr.MIB),
                     predicted=float(pred[name].sum(1).mean()),
                     predicted_by_seed=pred[name].sum(1).tolist(),
                     utilization=float(costs[name].sum()/baseline.sum()),
                     unused_k=float(sum(unused)/len(ids)), unused_per_batch=float(np.mean(unused)),
                     underfilled_batches=int(np.count_nonzero(unused)), max_unused_k=max(unused),
                     downgrade=dict(count=float(down.sum()/len(ids)), lost=loss/len(ids),
                                    rate=loss/ids.size, conditional=loss/down.sum() if down.sum() else None),
                     tiers=p.mean((0, 1)).tolist(),
                     subgroups={k: subgroup(hits[name], v) for k, v in groups.items()})
        if lanes is not None:
            stats["same_image"] = paired_swaps(d, ids, lanes, j)
        out[name] = stats
    for name in routes:
        opt, oracle = ("C7", "C9") if "C7" in routes else ("A6", "A7")
        if name.endswith("_slack"):
            opt, oracle = opt+"_slack", oracle+"_slack"
        for t, batch in enumerate(caps):
            start = np.r_[0, np.cumsum(batch[:, 0])[:-1]]
            for matrix, best in ((pred, opt), (hits, oracle)):
                if np.any(np.add.reduceat(matrix[best][t]-matrix[name][t], start) < -1e-7):
                    raise ValueError(f"Expected batch optimum {best} violated by {name}")
        out[name]["oracle_gap_pp"] = float(100*(hits[oracle]-hits[name]).mean())
    return out, hits


def prediction_metrics(d, ids, scene, preds):
    y = d["y"][ids]
    rescue = y[:, :, 3] > y[:, :, 1]
    scores = {k: v[ids] for k, v in preds.items()}
    scores.update(C7=scores["F4"], C8=d["scores"][r.METHODS.index("M3")][ids],
                  C3=d["scores"][r.METHODS.index("B10")][ids])
    diagnostic = {}
    for name in ("F8_global", "F8_cond"):
        orders = np.stack([run.shuffles(d, scene, seed)[name][ix]
                           for seed, ix in zip(r.SEEDS, ids, strict=True)])
        if not all(np.array_equal(np.sort(ix), np.sort(sh)) for ix, sh in zip(ids, orders, strict=True)):
            raise ValueError("Permutation outside this panel")
        scores[name] = preds["F4"][orders]
        diagnostic[name] = dict(moved=float((ids != orders).mean()),
                                same_source=float((d["source"][ids] == d["source"][orders]).mean()),
                                mean_abs_log_ratio=float(np.abs(np.log(d["visual"][ids]/d["visual"][orders])).mean()))
    out = {}
    for name, v in scores.items():
        gap = v[:, :, 3]-v[:, :, 1]
        stats = dict(auc=rr.auc(gap, rescue))
        if name not in ("C3", "C4", "C5"):
            stats["net_mse"] = float(((gap-(y[:, :, 3]-y[:, :, 1]))**2).mean())
            if name != "C8":
                stats["brier"] = float(((v-y)**2).mean())
                stats["brier_by_tier"] = ((v-y)**2).mean((0, 1)).tolist()
        out[name] = stats
    return out, diagnostic


def panel(job, d, blocks, extras, kind, preds):
    scene, size, rate, _ = job
    ids, caps, random = (np.stack([a[k] for a in blocks]) for k in ("order", "caps", "random"))
    j = r.REAL.index(rate)
    if not (np.sort(ids, axis=1) == np.sort(ids[0])).all():
        raise ValueError("Changing evaluation panels")
    routes = split_routes(blocks, extras, j, kind)
    stats, hits = check_and_measure(d, ids, caps, routes, random, j)
    counts = rr.describe(d, ids, caps, random)
    primary = job == ("S1", 20, "20", "local")
    paired = contrasts(d, ids, caps, hits, primary)
    base, best = ("C1", "C9") if kind == "panels" else ("A1", "A7")
    output = dict(methods=stats, comparisons=paired, n=counts["n"], flexible_rate=counts["flexible_rate"],
                  flexible_by_seed=counts["flexible_by_seed"], unique_images=counts["unique_images"],
                  batches=counts["batches"], batch_sizes=counts["sizes"], target_k=counts["budget"]["target_k"],
                  oracle_gain_pp=paired[best+"-"+base]["estimate"])
    if kind == "panels":
        subgroups = {}
        for name, mask in masks(d["y"][ids]).items():
            diff = hits["C7"]-hits["C6"]
            portion = diff*mask
            subgroups[name] = dict(delta_correct=float(portion.sum()/len(ids)),
                                   gained=float(((diff > 0) & mask).sum()/len(ids)),
                                   lost=float(((diff < 0) & mask).sum()/len(ids)))
        output.update(supervision=subgroups, labels=models.monotonicity(d["y"][ids[0]]))
        output["predictions"], output["permutation"] = prediction_metrics(d, ids, scene, preds)
    else:
        output["slack_space"] = dict(**at_most_space(d, ids, caps),
                                    oracle_gain_pp=paired["A7_slack-A1"]["estimate"])
    return output


def main():
    from experiments.ch4 import core_slack
    old, d, inputs = run.original()
    root = run.root()
    preds, seal = r.artifact(root/"predictions.npz")
    info = json.loads(preds.pop("info").item())
    plan = json.loads((root/"plan.json").read_bytes())
    if r.fingerprint(plan) != r.fingerprint(dict(run.config(), inputs=inputs, predictions=seal)):
        raise ValueError("Incompatible plan or predictions")
    bench = core_bench.run()
    extra_bench, slack = core_slack.run()
    bench["ms"].update(extra_bench["ms"])
    bench["slack"] = {k: v for k, v in extra_bench.items() if k != "ms"}
    result = dict(protocol=dict(**PROTOCOL, plan=plan, report=models.code(__file__)),
                  evidence={}, panels={}, sizes={}, diagnostics=info, benchmark=bench)
    for job in run.JOBS:
        scene, size, rate, _ = job
        blocks, extra, checksum = trials(job, old, inputs, seal, root)
        result["evidence"][r.key(job)] = checksum
        if size == 20:
            result["panels"].setdefault(scene, {})[rate] = panel(job, d, blocks, extra, "panels", preds)
        if scene == "S1":
            extra.update(slack[size, rate])
            result["sizes"].setdefault(str(size), {})[rate] = panel(job, d, blocks, extra, "sizes", preds)
    result["fingerprint"] = r.fingerprint(result)
    atomic_json(r.OUT/"core_budget.json", result)
    print(result["fingerprint"], flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
