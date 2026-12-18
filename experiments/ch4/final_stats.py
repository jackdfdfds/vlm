"""Locked natural-300 analysis. No model fitting, allocation or file access."""
import numpy as np
from threadpoolctl import threadpool_limits

from experiments.ch4 import robust_mechanism as mech, robust_replay as r, robust_report as rr


LANES = (*r.REAL, "75", "all_pages", "F")
METHODS = ("F0", "F1", "F3", "C3", "C4", "C5", "C6", "M1", "M3", "A4", "A5", "oracle")
PRIMARY = ("20", "F0", "F1")
PROTOCOL = dict(
    inference="Source-stratified paired whole-image bootstrap, all occurrences of an image "
              "kept together, and mixture of paired whole-batch bootstraps within each layout. "
              "5000 draws each (500 batches-of-batches draws per layout), seed 2301/2302. "
              "Conditional on sealed predictions and allocations, no new independent samples.",
    decision="Only exact mixed S1 20%: M1 minus fixed 20, training prior F0, log length F1. "
             "Each comparison requires positive point estimate and both lower bounds above zero "
             "after Bonferroni 98.333% intervals. Case 1 all pass; case 2 fixed alone or "
             "fixed plus one control; case 3 fixed fails. No noninferiority claim.",
    metrics="Accuracy, usage and rates are proportions. Correct counts and costs are means over "
            "the ten layouts. Positive contrasts mean more answers correct in percentage points. "
            "Savings are one minus a ratio of mean costs, in percent. Full has zero refill "
            "and equivalent K only. Random is an exact expectation, peaks span feasible support.",
    scope="All other contrasts exploratory. Within-source counts reflect a mixed allocation. "
          "S6 is separately rebatched. Pair swaps retain both assigned widths; random orientation "
          "averages observed and swapped correctness. Oracle does not minimize cost among ties.")


def _bounds(samples, tail):
    lo, hi = np.percentile(samples, [tail, 100-tail])
    # Roundoff in weighted sums of source-specific point differences cannot certify a win.
    return [float(x) if abs(x) > 1e-10 else 0. for x in (lo, hi)]


def _comparison(values, image, batch, family=False):
    """All inputs are paired differences or savings fractions."""
    delta = np.asarray(values)*100
    row = dict(estimate=float(delta.mean()), seed_delta_pp=delta.tolist(),
               sd_pp=float(delta.std(ddof=1)), wins=int((delta > 1e-10).sum()),
               ties=int((np.abs(delta) <= 1e-10).sum()), losses=int((delta < -1e-10).sum()))
    for label, draws in (("image", image), ("batch", batch)):
        if not np.isfinite(draws).all() or not draws.size:
            raise ValueError("Empty or invalid paired bootstrap")
        row[label+"_ci"] = _bounds(draws*100, 2.5)
        if family:
            row["bonferroni_"+label] = _bounds(draws*100, 2.5/len(PRIMARY))
    return row


def decision(comparisons):
    passed = {}
    for ref in PRIMARY:
        a = comparisons["M1-"+ref]
        numbers = [a["estimate"], a["bonferroni_image"][0], a["bonferroni_batch"][0]]
        if not np.isfinite(numbers).all():
            raise ValueError("Missing primary evidence")
        passed[ref] = bool(min(numbers) > 0)
    return dict(case=1 if all(passed.values()) else (2 if passed["20"] else 3), passed=passed)


def _paired(d, ids, caps, hits, costs, rate, primary):
    # One shared set of clustered draws for quality, cost, and source effects.
    pairs = [(name, rate) for name in hits if name not in LANES]
    pairs.extend(("M1", name) for name in hits if name not in ("M1", rate))
    cols = {a+"-"+b: hits[a]-hits[b] for a, b in pairs}
    fields = list(cols)
    for metric, table in costs.items():
        for name in ("M1", "A4", "A5", *LANES):
            cols[metric+"."+name] = table[name]
    source = d["source"][ids]
    for code in np.unique(source):
        group = source == code
        tag = r.SOURCES[code]
        cols[tag+".n"] = group
        cols[tag+".gain"] = group*cols["M1-"+rate]
    values = np.stack(list(cols.values()), axis=-1)
    draws = [rr.repeated_image_draws(d["image"][ids], source, values),
             rr.batch_draws(caps, values)]
    if any(len(a) != 5000 for a in draws):
        raise ValueError("Unfrozen bootstrap count")
    index = {k: i for i, k in enumerate(cols)}
    comparisons = {}
    for key in fields:
        row = _comparison(cols[key].mean(1), *(v[:, index[key]] for v in draws),
                          family=primary and key in {"M1-"+k for k in PRIMARY})
        row["delta_correct"] = float(cols[key].sum(1).mean())
        comparisons[key] = row
    savings = {}
    for method in ("M1", "A4", "A5"):
        for ref in LANES:
            record = {}
            for metric in costs:
                x, y = metric+"."+method, metric+"."+ref
                if metric == "refill" and ref == "F":
                    record[metric] = None
                    continue
                i, j = index[x], index[y]
                sample = [_bounds(100*(1-v[:, i]/v[:, j]), 2.5) for v in draws]
                record[metric] = dict(estimate=float(100*(1-cols[x].mean()/cols[y].mean())),
                                      image_ci=sample[0], batch_ci=sample[1],
                                      seed_pct=(100*(1-cols[x].mean(1)/cols[y].mean(1))).tolist())
            savings[method+"-"+ref] = record
    source_comparisons = {}
    for code in np.unique(source):
        tag = r.SOURCES[code]
        x, y = tag+".gain", tag+".n"
        i, j = index[x], index[y]
        # Empty source-specific batch draws are undefined. The overall draws are never dropped.
        sample = [v[v[:, j] > 0, i]/v[v[:, j] > 0, j] for v in draws]
        record = _comparison(cols[x].sum(1)/cols[y].sum(1), *sample)
        record.update(delta_correct=float(cols[x].sum(1).mean()), valid_batch_draws=len(sample[1]))
        source_comparisons[tag] = record
    return comparisons, savings, source_comparisons


def _check(d, ids, caps, routes, random, scene, rate, exact):
    if (scene not in ("S1", "S6") or rate not in ("20", "30") or type(exact) is not bool
            or set(routes) != set(METHODS) or rr.DRAWS != 5000):
        raise ValueError("Unrecognized test protocol")
    n = 300 if scene == "S1" else 240
    if (ids.shape != (len(r.SEEDS), n) or ids.dtype.kind not in "iu"
            or caps.shape != (len(r.SEEDS), n//20, 5) or caps.dtype.kind not in "iu"
            or any(d[k].shape != (300, 7) for k in ("k", "kv", "y", "cut"))
            or any(d[k].shape != (300,) for k in ("source", "image", "task", "visual"))
            or d["m1"].shape != (300, 4) or not np.isfinite(d["m1"]).all()
            or d["m1"].min() < 0 or d["m1"].max() > 1):
        raise ValueError("Invalid population, cost or probability matrix")
    if (not np.isin(d["cut"], [0, 1]).all() or not np.isin(d["y"], [0, 1]).all()
            or (d["cut"]*d["y"]).any() or d["k"].dtype.kind not in "iu"
            or d["k"].min() <= 0 or not np.isfinite(d["kv"]).all() or d["kv"].min() <= 0
            or not np.array_equal(d["k"][:, 5], d["k"][:, 6])
            or (np.diff(d["k"].astype(int), axis=1) < 0).any()):
        raise ValueError("Invalid generation, truncation or accounting")
    if (d["source"].dtype.kind not in "iu"
            or np.bincount(d["source"].astype(int)).tolist() != [60]*5
            or len(set(d["image"])) != 180):
        raise ValueError("Unexpected source or image population")
    if (random.shape != (*ids.shape, 4) or not np.isfinite(random).all()
            or random.min() < 0 or random.max() > 1
            or not np.allclose(random.sum(2), 1., rtol=0, atol=1e-10)
            or any(a.shape != ids.shape or a.dtype.kind not in "iu" or a.min() < 0 or a.max() > 3
                   for a in routes.values())):
        raise ValueError("Invalid lane weights")
    j = LANES.index(rate)
    for seed, order, limits in zip(r.SEEDS, ids, caps, strict=True):
        groups = r.layout(d, scene, 20, seed)
        if not np.array_equal(order, np.concatenate(groups)):
            raise ValueError("Shuffled order differs from frozen whole-image layout")
        for g, vals in zip(groups, limits, strict=True):
            k = d["k"][g, j]
            if not np.array_equal(vals, [len(g), k.sum(), k.sum(), k.max(), d["kv"][g, j].max()]):
                raise ValueError("Unmatched reference caps")
    return j


def _verify_budget(ids, caps, k, kv, p, spent, exact):
    leftovers = []
    for t, groups in enumerate(caps):
        start = 0
        for size, _, total, peak, mem in groups:
            g = slice(start, start+size)
            support = p[t, g] > 0
            unused = float(total-spent[t, g].sum())
            if (unused < -1e-7 or (exact and abs(unused) > 1e-7)
                    or k[t, g][support].max() > peak or kv[t, g][support].max() > mem):
                raise ValueError("Batch page or per-request peak violation")
            leftovers.append(0. if abs(unused) < 1e-7 else unused)
            start += size
        if start != ids.shape[1]:
            raise ValueError("Incomplete batch")
    return leftovers


def _metrics(z, k, kv, transfer, cut, src, task, base, peaks):
    accuracy = z.mean(1)
    def by(labels):
        groups = {str(key): labels == key for key in np.unique(labels)}
        means = {key: float(z[g].mean()) for key, g in groups.items()}
        changes = {key: float((z-base)[g].sum()/len(z)) for key, g in groups.items()}
        return means, changes
    sources, gains = by(src)
    tasks, changes = by(task)
    return dict(accuracy=float(z.mean()), correct=float(z.sum(1).mean()),
                seed_accuracy=accuracy.tolist(), seed_correct=z.sum(1).tolist(),
                sd_pp=float(100*accuracy.std(ddof=1)), mean_k=float(k.mean()),
                peak_k=int(peaks[0]), kv_mib=float(kv.mean()/rr.MIB),
                peak_kv_mib=float(peaks[1]/rr.MIB), refill_mib=float(transfer.mean()/rr.MIB),
                peak_refill_mib=float(peaks[2]/rr.MIB), total_refill_bytes=float(transfer.sum(1).mean()),
                truncated_rate=float(cut.mean()), truncated=float(cut.sum(1).mean()),
                by_source=sources, by_task=tasks, delta_by_source=gains, delta_by_task=changes)


def _swaps(d, ids, lanes, j, pairs):
    a = np.full(len(d["image"]), -1, int)
    records = []
    for order, selected in zip(ids, lanes, strict=True):
        a[order] = selected
        if (a[pairs] < 0).any():
            raise ValueError("Incomplete same-image pair")
        records.append(mech._swap(d["y"].astype(int), a, j, pairs))
    return mech._average(records)


def _counts(names):
    return {str(label): int((names[0] == label).sum()) for label in np.unique(names)}


def panel(d, ids, caps, routes, random, scene, rate, exact):
    """Analyze sealed routes in shuffled layout order. KV is in bytes, cuts are per lane."""
    j = _check(d, ids, caps, routes, random, scene, rate, exact)
    pairs = mech._pairs(d)
    src = np.asarray(r.SOURCES)[d["source"][ids]]
    task = np.char.add(np.char.add(src, "/"), np.asarray(d["task"], dtype=str)[ids])
    k, kv, y, cut = (d[key][ids].astype(np.int64) for key in ("k", "kv", "y", "cut"))
    refill = k*r.BYTES
    refill[:, :, -1] = 0
    if "pcie_bytes" in d and not np.array_equal(d["pcie_bytes"][ids], refill):
        raise ValueError("Inconsistent measured transfer")
    baseline = y[:, :, j]
    hits, resident, transferred, predicted = {}, {}, {}, {}
    fixed, methods = {}, {}
    for i, lane in enumerate(LANES):
        z, spent, mem, move, censored = [m[:, :, i] for m in (y, k, kv, refill, cut)]
        hits[lane], resident[lane], transferred[lane] = z, mem, move
        peaks = (spent.max(), mem.max(), move.max())
        fixed[lane] = _metrics(z, spent, mem, move, censored, src, task, baseline, peaks)
    k4, kv4, y4, move4, cut4 = (m[:, :, :4] for m in (k, kv, y, refill, cut))
    for name in (*METHODS, "random"):
        p = random if name == "random" else np.eye(4)[routes[name]]
        z, spent, mem, move, censored, score = [
            (p*v).sum(-1) for v in (y4, k4, kv4, move4, cut4, d["m1"][ids])]
        hits[name], resident[name], transferred[name], predicted[name] = z, mem, move, score
        unused = _verify_budget(ids, caps, k4, kv4, p, spent, exact)
        peaks = (k4[p > 0].max(), kv4[p > 0].max(), move4[p > 0].max())
        record = _metrics(z, spent, mem, move, censored, src, task, baseline, peaks)
        down = p*(k4 < k[:, :, j, None])
        lost = float((down*(y4 < baseline[:, :, None])).sum())
        record.update(predicted=float(score.sum(1).mean()), predicted_by_seed=score.sum(1).tolist(),
                      utilization=float(spent.sum()/k[:, :, j].sum()), unused_k=float(sum(unused)/len(ids)),
                      unused_per_batch=float(np.mean(unused)), underfilled_batches=int(np.count_nonzero(unused)),
                      tiers=p.mean((0, 1)).tolist(), delta_fixed_pp=float(100*(z-baseline).mean()),
                      downgrade=dict(count=float(down.sum()/len(ids)), lost=lost/len(ids),
                                     rate=lost/ids.size, conditional=lost/float(down.sum()) if down.sum() else None))
        if name != "random":
            record["same_image"] = _swaps(d, ids, routes[name], j, pairs)
        methods[name] = record
    predicted[rate] = d["m1"][ids, j]
    for name in (*methods, rate):
        for t, group in enumerate(caps):
            starts = np.r_[0, np.cumsum(group[:, 0])[:-1]]
            for matrix, best in ((hits, "oracle"), (predicted, "M1")):
                if np.any(np.add.reduceat(matrix[best][t]-matrix[name][t], starts) < -1e-7):
                    raise ValueError(f"Batch optimum {best} violated by {name}")
        if name in methods:
            methods[name]["oracle_gap_pp"] = float(100*(hits["oracle"]-hits[name]).mean())
    primary = scene == "S1" and rate == "20" and exact
    with threadpool_limits(limits=1):
        comparisons, savings, by_source = _paired(d, ids, caps, hits,
                                                 dict(refill=transferred, kv=resident), rate, primary)
    flexible = (random > 0).sum(2) > 1
    return dict(scene=scene, rate=rate, exact=exact, n=ids.shape[1], seeds=list(r.SEEDS),
                unique_images=len(np.unique(d["image"][ids])), source_counts=_counts(src),
                task_counts=_counts(task), batch_sizes=caps[:, :, 0].tolist(),
                batches=int(np.prod(caps.shape[:2])), target_k=float(k[:, :, j].sum(1).mean()),
                flexible_rate=float(flexible.mean()), flexible_by_seed=flexible.sum(1).tolist(),
                oracle_gain_pp=comparisons["oracle-"+rate]["estimate"], methods=methods, fixed=fixed,
                comparisons=comparisons, savings=savings, source_comparisons=by_source,
                decision=decision(comparisons) if primary else None)
