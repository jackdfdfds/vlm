"""Development-only diagnostics. Reuse verified routes, four observed tiers and physical costs."""
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from experiments.ch4 import core_report as core, core_replay as run
from experiments.ch4 import robust_replay as r, robust_report as rr
from experiments.ch4.budget_pilot import atomic_json


RELEASE = "28b817a51eaa3e8d1015749d490e09baedfab7e44b78bd5cc2d3863d41266df9"
ALPHAS = {"P2": 0., "a25": .25, "P3": .5, "a75": .75, "a100": 1., "P4": "log"}
REUSED = dict(P1="C1", P6="F0", P7="F1", P8="F4", P9="C9", D4="F8_global", conditional="F8_cond")
CONTROL = ("P5", "P6", "P8", "D4", "P7", "P9")
EQUAL = np.array([5, 12, 18, 30])
SENSITIVITY = ("no_K_cap", "no_KV_cap", "no_caps")
PLAN = dict(
    data="natural_v1 unified train 600 aggregate prior, dev 300. S1 mixed, S6 rebatched without tables.",
    design="Frozen layouts and tie permutations, 10 seeds, ~20 requests, 20 and 30%, exact totals. "
           "Only original four observations. Descriptive comparisons on an already-used development set.",
    projection="Choose lambda by bisection to match the batch K sum after clipping lambda*N**alpha "
               "to each row's feasible min and max. Exact DP minimizes summed squared deviation in pages. "
               "The continuous targets are never graded. P1 is the original physical fixed ratio.",
    alpha=ALPHAS, reused=REUSED, D1_to_D6=CONTROL,
    utility="D1/P5: one identical reward per tier step [0,1,2,3]. P6: training mean. "
            "D4: earlier global permutation of whole M1 rows within panel. Shift by each row's constant "
            "baseline is immaterial. flat: zero for every tier with ordinary DP ties.",
    explanation="Reverse the seeded within-batch tie order or use original layout order. "
                "Also average uniformly over exactly optimal P6 assignments. Test dropping either or "
                "both peak constraints at fixed real total. Neither relaxation is an operating point.",
    equal="Separate mechanism diagnostic. Common tier costs [5,12,18,30] in units of 1/60, "
          "sum = n times reference tier cost. No physical peak masks; compare to uncapped real K. "
          "Also test common costs with the original physical availability mask. May violate real limits.",
    counterfactual="Post-hoc only. Hold every actual upgrade in place and re-optimize only downgrades "
                   "using outcomes, or vice versa. Exact batch totals and both physical peaks. "
                   "These conditional upper bounds do not add up to total regret.",
    boot="Paired 95% exploratory intervals in pp. 5000 source-stratified whole-image draws and 5000 "
         "whole-batch draws mixed across layouts. Conditional on realized allocations, no multiplicity claims.",
    seeds=r.SEEDS, release=RELEASE)


def projection(k, visual, allowed, total, alpha):
    """Exact sum in continuous space. The caller enforces discrete quotas in DP."""
    if (k.shape != allowed.shape or not allowed.any(1).all() or len(visual) != len(k)
            or (visual <= 1).any() or (alpha != "log" and not 0 <= alpha <= 1)):
        raise ValueError("Unusable geometry")
    lo = np.where(allowed, k, np.inf).min(1)
    hi = np.where(allowed, k, -np.inf).max(1)
    if total < lo.sum() or total > hi.sum():
        raise ValueError("Infeasible continuous total")
    w = np.log(visual.astype(float)) if alpha == "log" else visual.astype(float)**alpha
    low, high = 0., float((hi/w).max())
    for _ in range(60):
        mid = (low+high)/2
        target = np.clip(mid*w, lo, hi)
        if target.sum() < total:
            low = mid
        else:
            high = mid
    if abs(target.sum()-total) > 1e-8:
        raise ValueError("Failed to match target")
    return target


def prior_marginals(cost, prior, total, peak):
    """Count tied optima at the exact binary precision used in budget_dp.optimize."""
    options, bounds, total = r.dp._problem(cost, total, peak, True)
    fractions = [float(v).as_integer_ratio() for v in prior]
    denominator = max(b for _, b in fractions)
    weights = [a*(denominator//b) for a, b in fractions]
    prefix = [{0: (0, 1)}]
    for row, (lo, hi) in zip(options, bounds, strict=True):
        nxt = {}
        for spent, (val, count) in prefix[-1].items():
            for j, width in row:
                new = spent+width
                if lo <= new <= hi:
                    value = val+weights[j]
                    old = nxt.get(new)
                    if old is None or value > old[0]:
                        nxt[new] = value, count
                    elif value == old[0]:
                        nxt[new] = value, old[1]+count
        prefix.append(nxt)
    if total not in prefix[-1]:
        raise ValueError("No solution")
    optimum, ways = prefix[-1][total]
    marginal = np.zeros(cost.shape, float)
    suffix = {total: 1}
    for i in reversed(range(len(options))):
        previous = {}
        scores = [0]*4
        for spent, (val, paths) in prefix[i].items():
            for j, width in options[i]:
                new = spent+width
                if new in suffix and val+weights[j] == prefix[i+1][new][0]:
                    scores[j] += paths*suffix[new]
                    previous[spent] = previous.get(spent, 0)+suffix[new]
        suffix = previous
        marginal[i] = [count/ways for count in scores]
    if suffix != {0: ways} or not np.allclose(marginal.sum(1), 1):
        raise ValueError("Inconsistent optimal path count")
    return marginal, ways, optimum/denominator


def load():
    old, d, inputs = run.original()
    release = json.loads((r.OUT/"core_budget.json").read_bytes())
    if release.pop("fingerprint") != RELEASE or r.fingerprint(release) != RELEASE:
        raise ValueError("Wrong core release")
    preds, seal = r.artifact(run.root()/"predictions.npz")
    plan = dict(run.config(), inputs=inputs, predictions=seal)
    if r.fingerprint(plan) != r.fingerprint(release["protocol"]["plan"]):
        raise ValueError("Lost baseline binding")
    hist = release["diagnostics"]["training"]["patterns"]
    counts = sum(n*np.array(list(map(int, s))) for s, n in hist.items())
    prior = counts/600
    if sum(hist.values()) != 600 or not (d["scores"][r.METHODS.index("B8")] == prior).all():
        raise ValueError("Incorrect train-only F0 prior")
    if any(not np.array_equal(preds[k], d["scores"][r.METHODS.index(v)])
           for k, v in (("F0", "B8"), ("F1", "B7"), ("F4", "M1"))):
        raise ValueError("Changed predicted probabilities")
    return d, preds, old, release, plan


def batch(k, kv, visual, scores, perm, j):
    total = int(k[:, j].sum())
    peak, mem = int(k[:, j].max()), int(kv[:, j].max())
    allowed = (kv <= mem) & (k <= peak)
    mask = np.where(allowed, k, total+1)
    prior = scores["P6"][0]
    if not (scores["P6"] == prior).all():
        raise ValueError("Nonconstant F0")

    def solve(cost, v, cap=total, order=perm):
        ix = r.dp.optimize(cost[order], v[order], cap, cap)
        return ix[np.argsort(order)]

    routes, errors = {}, []
    for name, alpha in ALPHAS.items():
        target = projection(k, visual, allowed, total, alpha)
        routes[name] = solve(mask, -(k-target[:, None])**2)
        errors.append(abs(k[np.arange(len(k)), routes[name]]-target))
    routes.update(P5=solve(mask, scores["P5"]), flat=solve(mask, np.zeros_like(k)),
                  reverse=solve(mask, scores["P6"], order=perm[::-1]),
                  natural=solve(mask, scores["P6"], order=np.arange(len(k))))
    marginal, ways, optimum = prior_marginals(mask, prior, total, total)
    routes["no_K_cap"] = solve(np.where(kv <= mem, k, total+1), scores["P6"])
    routes["no_KV_cap"] = solve(np.where(k <= peak, k, total+1), scores["P6"])
    equal = np.broadcast_to(EQUAL, k.shape)
    common = int(len(k)*EQUAL[j])
    for key in CONTROL:
        value = scores[key]
        routes["unrestricted."+key] = solve(k, value)
        routes["equal."+key] = solve(equal, value, common)
        routes["masked."+key] = solve(np.where(allowed, equal, common+1), value, common)
    routes["no_caps"] = routes.pop("unrestricted.P6")
    return routes, marginal, np.array(errors), (ways, optimum)


def one(d, preds, block, scene, seed, j):
    order = block["order"]
    sh = run.shuffles(d, scene, seed)["F8_global"]
    cols = dict(P5=np.broadcast_to(np.arange(4), d["k"].shape), P6=preds["F0"], P8=preds["F4"],
                D4=preds["F4"][sh], P7=preds["F1"], P9=d["y"])
    rows, start = [], 0
    for n, want, total, peak, mem in block["caps"].tolist():
        ix = order[start:start+n]
        k, kv = d["k"][ix], d["kv"][ix]
        if (want, total, peak, mem) != (k[:, j].sum(), k[:, j].sum(), k[:, j].max(), kv[:, j].max()):
            raise ValueError("Inconsistent resource caps")
        perm = np.random.default_rng(seed+start).permutation(n)
        rows.append(batch(k, kv, d["visual"][ix], {a: v[ix] for a, v in cols.items()}, perm, j))
        start += n
    if start != len(order):
        raise ValueError("Incomplete layout")
    return dict(marginal=np.concatenate([x[1] for x in rows]), error=np.hstack([x[2] for x in rows]),
                ways=np.array([x[3][0] for x in rows], np.int64), optimum=np.array([x[3][1] for x in rows]),
                **{name: np.concatenate([x[0][name] for x in rows]) for name in rows[0][0]})


def validate(d, ids, caps, j, routes, p, opts, prior):
    if (p.shape != (*ids.shape, 4) or (p < 0).any() or not np.allclose(p.sum(-1), 1.)
            or not np.isfinite(p).all() or any(
                v.shape != ids.shape or v.dtype.kind not in "iu" or v.min() < 0 or v.max() > 3
                for v in routes.values())):
        raise ValueError("Damaged assignments")
    for t, limits in enumerate(caps):
        start = 0
        for b, (n, _, total, peak, mem) in enumerate(limits):
            sl = slice(start, start+n)
            ix = ids[t, sl]
            k, kv = d["k"][ix], d["kv"][ix]
            pp = p[t, sl]
            if (k[pp > 0].max() > peak or kv[pp > 0].max() > mem
                    or abs((k*pp).sum()-total) > 1e-7 or abs((pp@prior).sum()-opts[t, b]) > 1e-9):
                raise ValueError("Optimal tie expectation changed")
            for name, all_routes in routes.items():
                a = all_routes[t, sl]
                used, resident = k[np.arange(n), a], kv[np.arange(n), a]
                equal = name.startswith(("equal.", "masked."))
                uncapped = name.startswith(("unrestricted.", "equal.")) or name == "no_caps"
                if (equal and EQUAL[a].sum() != n*EQUAL[j]
                        or not equal and used.sum() != total
                        or not uncapped and name != "no_K_cap" and used.max() > peak
                        or not uncapped and name != "no_KV_cap" and resident.max() > mem):
                    raise ValueError("Cost violation: "+name)
                if name in ("P6", "reverse", "natural") and abs(prior[a].sum()-opts[t, b]) > 1e-9:
                    raise ValueError("Incorrect F0 optimum")
            start += n


def comparisons(d, ids, caps, hits):
    pairs = [(m, "P1") for m in hits if m != "P1"]
    pairs += [("P8", m) for m in ("P2", "P3", "P4", "P5", "P6", "P7", "D4", "conditional")]
    pairs += [("P6", m) for m in ("P2", "P5", "flat", "tie_mean", "reverse", "natural", "no_caps")]
    pairs += [(f"{kind}.P8", f"{kind}.P6") for kind in ("masked", "equal")]
    v = np.stack([hits[a]-hits[b] for a, b in pairs], -1)
    image = rr.repeated_image_draws(d["image"][ids], d["source"][ids], v)
    batch = rr.batch_draws(caps, v)
    out = {}
    for idx, (a, b) in enumerate(pairs):
        z = v[:, :, idx]
        out[a+"-"+b] = dict(delta_pp=float(100*z.mean()), correct=float(z.sum(1).mean()),
                            wins=int((z.sum(1) > 1e-8).sum()), losses=int((z.sum(1) < -1e-8).sum()),
                            image_ci=np.percentile(100*image[:, idx], [2.5, 97.5]).tolist(),
                            batch_ci=np.percentile(100*batch[:, idx], [2.5, 97.5]).tolist())
    return out


def describe(d, ids, j, probs):
    k, y = d["k"][ids], d["y"][ids]
    spent = (probs*k).sum(-1)
    hits = (probs*y).sum(-1)
    delta = hits-y[:, :, j]
    base = k[:, :, j, None]
    added = np.maximum(k-base, 0)
    released = np.maximum(base-k, 0)
    up = (probs*(added > 0)).sum(-1)
    down = (probs*(released > 0)).sum(-1)
    def group(g):
        total = len(ids)
        return dict(n=int(g.sum()/total), correct=float(hits[g].sum()/total),
                    delta_correct=float(delta[g].sum()/total), accuracy=float(hits[g].mean()),
                    base_k=float(base[g].mean()), mean_k=float(spent[g].mean()),
                    transfer_k=float((spent[g]-base[g].ravel()).sum()/total),
                    added_k=float((probs[g]*added[g]).sum()/total),
                    released_k=float((probs[g]*released[g]).sum()/total),
                    up=float(up[g].sum()/total), down=float(down[g].sum()/total))
    z = group(np.ones(ids.shape, bool))
    v = d["visual"][ids]
    src = d["source"][ids]
    z["sources"] = {name: group(src == code) for code, name in enumerate(r.SOURCES) if (src == code).any()}
    z["length"] = {name: group(mask) for name, mask in (("<=256", v <= 256),
                   ("257-512", (v > 256) & (v <= 512)), (">512", v > 512)) if mask.any()}
    # The cost buckets are diagnostic and do not enter routing. Include all requests in denominators.
    step = k[:, :, j+1]-k[:, :, j]
    bounds = np.percentile(step[0], [25, 75])
    # A single repeated quartile boundary cannot distinguish two cost extremes.
    cheap = step <= bounds[0] if bounds[0] < bounds[1] else step < bounds[0]
    expensive = step >= bounds[1] if bounds[0] < bounds[1] else step > bounds[1]
    z["step_cost"] = dict(cuts=bounds.tolist(), **{name: group(mask) for name, mask in
        (("cheap", cheap), ("middle", ~(cheap | expensive)), ("expensive", expensive)) if mask.any()})
    z.update(seed_correct=hits.sum(1).tolist(), sd_pp=float(hits.mean(1).std(ddof=1)*100),
             tiers=probs.mean((0, 1)).tolist(), mean_refill_mib=z["mean_k"]*r.BYTES/2**20,
             mean_kv_mib=float((d["kv"][ids]*probs).sum(-1).mean()/2**20),
             peak_k=int(k[probs > 0].max()), peak_kv_mib=float(d["kv"][ids][probs > 0].max()/2**20),
             up_win=float((probs*(added > 0)*(y > y[:, :, j, None])).sum()/len(ids)),
             down_loss=float((probs*(released > 0)*(y < y[:, :, j, None])).sum()/len(ids)))
    return z, hits


def one_side(k, kv, y, a, j, adjust_up):
    """Fix the opposite side, including its tiers. Keep the transferred page count unchanged."""
    cap, peak, mem = int(k[:, j].sum()), int(k[:, j].max()), int(kv[:, j].max())
    fixed = a < j if adjust_up else a > j
    tiers = np.arange(4)
    mask = np.where(fixed[:, None], tiers == a[:, None], tiers >= j if adjust_up else tiers <= j)
    cost = np.where(mask & (kv <= mem), k, peak+1)
    route = r.dp.optimize(cost, y, cap, peak)
    idx = np.arange(len(a))
    if (not np.array_equal(route[fixed], a[fixed]) or k[idx, route].sum() != cap
            or k[idx, route].max() > peak or kv[idx, route].max() > mem):
        raise ValueError("Conditional oracle failed")
    return route


def counterfactual(d, ids, caps, hits, routes, j):
    result = {}
    for name in ("P6", "P8"):
        record = {}
        for adjust_up, label in ((True, "upgrade"), (False, "downgrade")):
            answer = np.zeros_like(hits[name])
            for t, limits in enumerate(caps):
                start = 0
                for n, *_ in limits:
                    sl = slice(start, start+n)
                    ix = ids[t, sl]
                    selected = one_side(d["k"][ix], d["kv"][ix], d["y"][ix],
                                        routes[name][t, sl], j, adjust_up)
                    answer[t, sl] = d["y"][ix, selected]
                    value = answer[t, sl].sum()
                    if not hits[name][t, sl].sum() <= value <= hits["P9"][t, sl].sum():
                        raise ValueError("Conditional optimum must lie between observed and full oracle")
                    start += n
            delta = (answer-hits[name]).sum(1)
            record[label] = dict(correct=float(answer.sum(1).mean()), extra=float(delta.mean()),
                                 seed_extra=delta.tolist())
        result[name] = record
    return result


def panel(d, preds, old, release, plan, root, scene, rate, config):
    job = scene, 20, rate, "local"
    j = r.REAL.index(rate)
    blocks, extras, digest = core.trials(job, old, plan["inputs"], plan["predictions"], run.root())
    if digest != release["evidence"][r.key(job)]:
        raise ValueError("Lost core checkpoints")
    base = core.split_routes(blocks, extras, j, "panels")
    ids, caps = (np.stack([b[key] for b in blocks]) for key in ("order", "caps"))
    trials, seals = [], []
    for seed, block in zip(r.SEEDS, blocks, strict=True):
        file = root/f"{scene}-{rate}-{seed}.npz"
        stamp = r.fingerprint([config, job, seed, digest])
        if not file.exists():
            r.artifact(file, dict(one(d, preds, block, scene, seed, j), stamp=np.array(stamp)))
        row, seal = r.artifact(file)
        if row.pop("stamp").item() != stamp:
            raise ValueError("Wrong diagnostic checkpoint")
        trials.append(row)
        seals.append(seal)
    matrix = {k: np.stack([row[k] for row in trials]) for k in trials[0]}
    marginal, error, ways, optimum = [matrix.pop(key) for key in ("marginal", "error", "ways", "optimum")]
    matrix.update({key: base[v] for key, v in REUSED.items()})
    validate(d, ids, caps, j, matrix, marginal, optimum, preds["F0"][0])
    methods, hits = {}, {}
    for key, lane in dict(matrix, tie_mean=None).items():
        p = marginal if lane is None else np.eye(4)[lane]
        methods[key], hits[key] = describe(d, ids, j, p)
        if key in REUSED:
            ref = release["panels"][scene][rate]["methods"][REUSED[key]]
            if not np.array_equal(np.array(methods[key]["seed_correct"])/len(ids[0]), ref["seed_accuracy"]):
                raise ValueError("Changed frozen outcome")
    changes = {}
    for key in ("reverse", "natural", *SENSITIVITY):
        via = matrix[key] != matrix["P6"]
        changes[key] = dict(changed_per_layout=float(via.sum(1).mean()),
                            batches_changed=int(sum(row[s:s+n].any()
                                for row, c in zip(via, caps, strict=True)
                                for s, n in zip(np.cumsum(c[:, 0])-c[:, 0], c[:, 0], strict=True))))
    if (ways < 1).any():
        raise ValueError("No F0 solution")
    return dict(methods=methods, comparisons=comparisons(d, ids, caps, hits),
                counterfactual=counterfactual(d, ids, caps, hits, matrix, j),
                tied_batches=int((ways > 1).sum()), median_optima=float(np.median(ways)),
                maximum_optima=int(ways.max()), changes=changes, batches=ways.size,
                mean_abs_projection_error_k={m: float(error[:, i].mean()) for i, m in enumerate(ALPHAS)},
                seals=r.fingerprint(seals))


def main():
    d, preds, old, release, plan = load()
    config = dict(PLAN, code={Path(f).name: run.models.code(f) for f in
                             (__file__, run.__file__, core.__file__, r.__file__, rr.__file__, r.dp.__file__)})
    root = run.root()/"diagnostics"/r.fingerprint(config)[:16]
    root.mkdir(exist_ok=True, parents=True)
    panels = {}
    for scene in ("S1", "S6"):
        panels[scene] = {}
        for rate in ("20", "30"):
            panel_data = panel(d, preds, old, release, plan, root, scene, rate, config)
            panels[scene][rate] = panel_data
            print(scene, rate, {k: round(v["correct"], 2) for k, v in panel_data["methods"].items()}, flush=True)
    result = dict(protocol=config, train_prior=preds["F0"][0].tolist(), panels=panels)
    result["fingerprint"] = r.fingerprint(result)
    atomic_json(r.OUT/"diagnose_cost.json", result)
    print(result["fingerprint"])


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
