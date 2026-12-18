"""Descriptive paired inference and resource summaries on frozen development allocations."""
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from experiments.ch4 import robust_replay as r, robust_timing
from experiments.ch4.budget_pilot import atomic_json


DRAWS = 5000
MIB = 2**20
METHODS = ("B6", *r.METHODS)
ANCHORS = (*r.REAL, "F")


def read_blocks(job, root, data_seal):
    blocks, seals = [], []
    for seed in r.SEEDS:
        a, seal = r.artifact(root/f"{r.key(job)}-{seed}.npz")
        if a["stamp"].item() != r.fingerprint([r.config(), data_seal, job, seed]):
            raise ValueError("Unexpected input fingerprint")
        blocks.append(a)
        seals.append(seal)
    return blocks, r.fingerprint(seals)


def repeated_image_draws(ids, sources, values):
    """Draw each unique image as a cluster, including ALL its appearances. Fix source weights."""
    rng = np.random.default_rng(2301)
    totals = np.zeros((DRAWS, values.shape[-1]))
    for s in np.unique(sources):
        use = sources == s
        keys, inverse, counts = np.unique(ids[use], return_inverse=True, return_counts=True)
        sums = np.zeros((len(keys), values.shape[-1]))
        np.add.at(sums, inverse, values[use])
        freq = rng.multinomial(len(keys), np.full(len(keys), 1/len(keys)), size=DRAWS)
        totals += (freq@sums)/(freq@counts)[:, None] * use.mean()
    return totals


def batch_draws(caps, values):
    """Mixture of conditional cluster bootstraps. Never pool repeated layouts as new batches."""
    rng = np.random.default_rng(2302)
    all_draws = []
    for block, v in zip(caps, values, strict=True):
        sizes = block[:, 0]
        sums = np.add.reduceat(v, np.r_[0, np.cumsum(sizes)[:-1]], axis=0)
        m = len(sizes)
        freq = rng.multinomial(m, np.full(m, 1/m), size=DRAWS//len(values))
        all_draws.append((freq@sums)/(freq@sizes)[:, None])
    return np.concatenate(all_draws)


def paired(data, ids, caps, hits, costs, mem, point, primary):
    """Resample hits and costs together. Saving is a ratio of means, in percent."""
    cols = {**hits}
    for name in ("M1", "M3", "30", "50"):
        cols[name+".k"] = costs[name]
        cols[name+".kv"] = mem[name]
    keys = list(cols)
    values = np.stack(list(cols.values()), axis=-1)
    sampled = np.stack([repeated_image_draws(data["image"][ids], data["source"][ids], values),
                        batch_draws(caps, values)])
    means = values.mean((0, 1))
    def contrast(name, ref, *, savings=False, family=False):
        i, j = keys.index(name), keys.index(ref)
        if savings:
            avg = 1-means[i]/means[j]
            draws = 1-sampled[:, :, i]/sampled[:, :, j]
        else:
            avg = means[i]-means[j]
            draws = sampled[:, :, i]-sampled[:, :, j]
        def bounds(alpha):
            return np.percentile(draws*100, [alpha/2, 100-alpha/2], axis=1).T
        im, ba = bounds(5).tolist()
        out = dict(estimate=100*avg, image_ci=im, batch_ci=ba)
        if family:
            out["bonferroni_image"], out["bonferroni_batch"] = bounds(5/3).tolist()
        return out
    out = {}
    for name in METHODS:
        refs = [point] if point in r.REAL else ["20", "30"]
        if name in ("M1", "M3"):
            refs = [*r.REAL, "F", "B6", "B7", "B8", "B9", "B10", "B11", "M3" if name == "M1" else "M1"]
        out[name] = {ref: contrast(name, ref, family=primary and name == "M1"
                                   and ref in ("20", "B7", "B8")) for ref in refs}
        if name in ("M1", "M3"):
            for ref in ("30", "50"):
                for measure in ("k", "kv"):
                    out[name][f"save_{measure}_vs_{ref}"] = contrast(
                        f"{name}.{measure}", f"{ref}.{measure}", savings=True)
    return out


def auc(values, event):
    """Mean of per-layout empirical AUCs, half credit on ties. No pseudo-replication."""
    samples = []
    for scores, positive in zip(values, event, strict=True):
        if positive.any() and not positive.all():
            diff = scores[positive, None]-scores[None, ~positive]
            samples.append(float((diff > 0).mean()+.5*(diff == 0).mean()))
    return dict(mean=float(np.mean(samples)) if samples else None, defined_seeds=len(samples))


def measures(name, hits, k, kv, k50, src, task):
    z = hits[name]
    seed_acc = z.mean(1)
    def per_group(labels):
        return {str(key): float(z[labels == key].mean()) for key in np.unique(labels)}
    return dict(correct=float(z.sum(1).mean()), accuracy=float(z.mean()), seed_accuracy=seed_acc.tolist(),
                sd_pp=float(seed_acc.std(ddof=1)*100), mean_k=float(k[name].mean()),
                peak_k=int(k[name].max()), kv_mib=float(kv[name].mean()/MIB),
                peak_kv_mib=float(kv[name].max()/MIB),
                refill_mib=0. if name == "F" else float(k[name].mean()*r.BYTES/MIB),
                total_refill_bytes=0. if name == "F" else float(k[name].sum(1).mean()*r.BYTES),
                save_vs_50=None if name == "F" else 1-float(k[name].mean()/k50),
                by_source=per_group(src), by_task=per_group(task), truncated_rate=0.)


def describe(d, ids, caps, uniform):
    delta = caps[:, :, 2] - caps[:, :, 1]
    flexible = (uniform > 0).sum(-1) > 1
    source, visual = d["source"], d["visual"]
    spread, nsource, forced = [], [], 0
    batch_counts = []
    for block, order, movable in zip(caps, ids, flexible, strict=True):
        batch_counts.append([])
        start = 0
        for size in block[:, 0]:
            g = order[start:start+size]
            batch_counts[-1].append(np.bincount(source[g], minlength=5).tolist())
            spread.append(visual[g].std()/visual[g].mean())
            nsource.append(len(np.unique(source[g])))
            forced += int(not movable[start:start+size].any())
            start += size
        if start != len(order):
            raise ValueError("Wrong number of requests")
    return dict(n=int(ids.shape[1]), unique_images=len(np.unique(d["image"][ids])),
                source_counts=[np.bincount(source[ix], minlength=5).tolist() for ix in ids],
                sizes=caps[:, :, 0].tolist(), batch_counts=batch_counts,
                mean_length_cv=float(np.mean(spread)),
                mean_sources=float(np.mean(nsource)), one_source_batches=nsource.count(1),
                flexible_rate=float(flexible.mean()), flexible_by_seed=flexible.sum(1).tolist(),
                forced_batches=forced, batches=int(delta.size),
                budget=dict(target_k=float(caps[:, :, 1].sum(1).mean()),
                            actual_k=float(caps[:, :, 2].sum(1).mean()),
                            batch_deltas=delta.tolist(), deviations=int((delta != 0).sum()),
                            excess=int((delta > 0).sum()), max_abs_error=int(np.abs(delta).max()),
                            total_k_by_seed=caps[:, :, 2].sum(1).tolist()))


def summary(d, job, blocks, timing):
    scene, size, rate, mode = job
    ids, caps, routes, random = (np.stack([b[n] for b in blocks]) for n in ("order","caps","routes","random"))
    source = np.array(r.SOURCES)[d["source"][ids]]
    task = np.char.add(np.char.add(source, "/"), d["task"][ids])
    group = describe(d, ids, caps, random)
    weights = {n: np.eye(4)[routes[:, i]] for i, n in enumerate(r.METHODS)}
    weights["B6"] = random
    hits, k, kv = {}, {}, {}
    for result, field, full in ((hits, "y", "full"), (k, "k", "pages"), (kv, "kv", "full_mem")):
        v = d[field][ids]
        for i, name in enumerate(r.REAL):
            result[name] = v[:, :, i]
        result["F"] = d[full][ids]*(MIB if field == "kv" else 1)
        for name, p in weights.items():
            result[name] = (p*v).sum(-1)
    baseline = rate if rate in r.REAL else "20"
    event = d["y"][ids, 3] > d["y"][ids, 1]
    fixed = {}
    methods = {}
    for name in (*ANCHORS, *METHODS):
        item = measures(name, hits, k, kv, k["50"].mean(), source, task)
        if name in ANCHORS:
            fixed[name] = item
            continue
        if (not np.allclose(k[name].sum(1), caps[:, :, 2].sum(1), atol=1e-7, rtol=0)
                or (hits[name].sum(1) > hits["oracle"].sum(1)+1e-7).any()):
            raise ValueError("Unequal replay or higher than oracle")
        item["oracle_gap_pp"] = float(100*(hits["oracle"]-hits[name]).mean())
        if rate in r.REAL:
            item["delta_fixed_pp"] = float(100*(hits[name]-hits[rate]).mean())
        if name == "B6":
            item["peak_k"] = int(d["k"][ids][random > 0].max())
            item["peak_kv_mib"] = float(d["kv"][ids][random > 0].max()/MIB)
        if name in r.METHODS[:-1]:
            s = d["scores"][r.METHODS.index(name)]
            item["auc"] = auc(s[ids, 3]-s[ids, 1], event)
        p = weights[name]
        down = p*(d["k"][ids] < k[baseline][:, :, None])
        miss = float((down*(d["y"][ids] < hits[baseline][:, :, None])).sum())
        item["downgrade"] = dict(reference=baseline, count=float(down.sum()/len(ids)),
                                 lost=miss/len(ids), overall_rate=miss/ids.size,
                                 conditional_rate=miss/down.sum() if down.sum() else None)
        item["tier_fractions"] = p.mean((0, 1)).tolist()
        if name in ("M1", "M3") and scene == "S1" and rate in ("20", "30") and mode == "local":
            item["solver_ms"] = timing["ms"][f"{size}_{rate}_{name}"]["p50"]
        methods[name] = item
    primary = job == ("S1", 20, "20", "local")
    comparisons = paired(d, ids, caps, hits, k, kv, rate, primary)
    return dict(**group, fixed=fixed, methods=methods, comparisons=comparisons)


def replay_check(job, blocks, d, previous):
    scene, size, rate, mode = job
    if size != 20 or rate not in ("20", "30") or mode != "local" or scene not in ("S1", "S7"):
        return
    p = previous["rebatch"]["mixed" if scene == "S1" else "within_source"]["R"+rate]
    if p["seeds"] != list(r.SEEDS[:5]):
        raise ValueError("Mismatched reference seeds")
    for i, block in enumerate(blocks[:5]):
        order, routes = block["order"], block["routes"]
        hits = d["y"][order, routes].sum(1)
        for key in (*("B7", "B8", "B9"), "M1", "M2", "M3", "M4", "oracle"):
            if int(hits[r.METHODS.index(key)]) != p["correct"][key][i]:
                raise ValueError("Stored five-run result changed")
        if not np.isclose((d["y"][order]*block["random"]).sum(), p["correct"]["random"][i]):
            raise ValueError("Random control changed")


def tradeoffs(curves):
    """Mark nearest lower-cost measured point post hoc. No noninferiority threshold."""
    picked = {}
    for model in ("M1", "M3"):
        picked[model] = {}
        for ref in ("30", "50"):
            base = curves[ref]["fixed"][ref]
            eligible = [rate for rate, record in curves.items()
                        if record["methods"][model]["mean_k"] < base["mean_k"]-1e-8]
            best = min(eligible, key=lambda p: (abs(curves[p]["methods"][model]["accuracy"]-base["accuracy"]),
                                                curves[p]["methods"][model]["mean_k"]))
            comparisons = curves[best]["comparisons"][model]
            picked[model][ref] = dict(rate=best, delta_pp=comparisons[ref],
                                      saved_refill_pct=comparisons["save_k_vs_"+ref],
                                      saved_memory_pct=comparisons["save_kv_vs_"+ref])
    return picked


def gain_clusters(data, blocks, point):
    """Per-source image totals for comparing gains across overlapping panels."""
    ids = np.stack([b["order"] for b in blocks])
    routes = np.stack([b["routes"][r.METHODS.index("M1")] for b in blocks])
    change = data["y"][ids, routes]-data["y"][ids, r.REAL.index(point)]
    totals = {}
    for src, image, delta in zip(data["source"][ids].ravel(), data["image"][ids].ravel(),
                                 change.ravel(), strict=True):
        cell = totals.setdefault(src, {}).setdefault(image, [0, 0])
        cell[0] += delta
        cell[1] += 1
    return totals


def mixture_contrast(panel, reference):
    """Use one common image multiplicity per source, retaining both panels' own source weights."""
    rng = np.random.default_rng(491)
    estimates = np.zeros(DRAWS)
    point = 0.
    for sample, sign in ((panel, 1), (reference, -1)):
        point += sign*sum(v[0] for g in sample.values() for v in g.values())/sum(
            v[1] for g in sample.values() for v in g.values())
    for source in sorted(set(panel) | set(reference)):
        a, b = panel.get(source, {}), reference.get(source, {})
        union = sorted(set(a) | set(b))
        n = len(union)
        freq = rng.multinomial(n, np.full(n, 1/n), DRAWS)
        for group, sign, sample in ((a, 1, panel), (b, -1, reference)):
            if not group:
                continue
            values = np.array([group.get(i, [0, 0]) for i in union])
            num, den = (freq@values).T
            if (den == 0).any():
                raise ValueError("Empty bootstrap stratum")
            mass = values[:, 1].sum()/sum(v[1] for g in sample.values() for v in g.values())
            estimates += sign*mass*num/den
    return dict(delta_pp=100*point, image_ci=np.percentile(100*estimates, [2.5, 97.5]).tolist())


def comparison_reference(scene):
    if scene.startswith(("S2_", "S3_", "S4_")):
        return "S1_60"
    return "S1_wide" if scene == "S8_wide" else "S1"


def run():
    from experiments.ch4 import robust_features, robust_mechanism, robust_plot
    root = r.folder()
    d, seal = r.artifact(root/"input.npz")
    cfg = dict(r.config(), inputs=seal, jobs=r.job_list())
    if r.fingerprint(json.loads((root/"plan.json").read_bytes())) != r.fingerprint(cfg):
        raise ValueError("Replay plan or data changed")
    if r.signature(r.prepare()) != seal:
        raise ValueError("Input checkpoint no longer matches raw evidence")
    timing = robust_timing.run(d)
    previous = json.loads((r.OUT/"unified_budget.json").read_bytes())
    features = robust_features.run()
    result = dict(protocol=dict(
        **cfg, source_order=r.SOURCES, reference_order=ANCHORS,
        baselines="B1-B5=8.3/20/30/50 and Full resident, reported outside optimization. "
                  "B6 exact uniform expectation. B7 length, B8 global prior, B9 shallow. "
                  "B10 maximize negative absolute distance to heuristic tier. "
                  "B11 four training priors conditional on the two output instructions. "
                  "M1 correctness, M2 rescue, M3 net, M4 early+directory rescue. "
                  "Frozen score arrays. Oracle only sees outcomes. Full has equivalent K and no refill.",
        inference="Averaged over ten layouts. No additional independent observations. "
                  "5000 paired draws, conditional on routes. Image: resample unique images inside "
                  "source with all their appearances, ratio per source, then fixed mean source weights. "
                  "Batch: mixture of ten within-layout paired bootstraps, 500 whole-batch draws per "
                  "layout. Never pool layouts as independent samples. Main contrasts also have "
                  "Bonferroni 98.333% intervals (3 comparisons). Everything else exploratory.",
        units="Accuracy, shares and rates are fractions; correct counts and total K averaged per "
              "layout. Peak is maximum realized (B6 maximum attainable). Truncation zero verified. "
              "Comparison estimates are signed percentage points or percent savings. AUC is mean "
              "within-layout 20->50 rescue ranking. Intermediate downgrade uses 20% reference only.",
        frontier="Compare only actual outcomes. Savings mark the nearest mean accuracy at strictly "
                 "lower realized mean K (tie lower cost) for each fixed reference. Post hoc, no "
                 "noninferiority margin. Intervals do not account for picking the closest point.",
        code_summary={Path(p).name: r.sha(Path(p).read_bytes().replace(b"\r\n", b"\n"))
                      for p in (__file__, robust_timing.__file__, robust_mechanism.__file__,
                                robust_features.__file__, robust_plot.__file__)}),
        timings=timing, features=features, sizes={}, scenes={}, budgets={"local": {}, "wide": {}},
        mechanism={}, evidence={}, composition=dict(
            protocol="Exploratory difference of M1 minus fixed gains, panel minus same-size balanced "
                     "60 for S2-S4, minus S1 with the same cap rule for all others. "
                     "S1_wide refers to budgets.wide. Paired whole-image draws over the union "
                     "within each source, preserving panel-specific source weights. Different batches "
                     "and peaks, no causal claim. S3_40 and S4_40 duplicate S1_60."))
    panels = {}
    for job in r.job_list():
        scene, size, rate, mode = job
        blocks, result["evidence"][r.key(job)] = read_blocks(job, root, seal)
        replay_check(job, blocks, d, previous)
        record = summary(d, job, blocks, timing)
        if scene == "S1" and size == 20:
            result["budgets"][mode][rate] = record
        if rate in ("20", "30"):
            if scene == "S1" and mode == "local":
                result["sizes"].setdefault(str(size), {})[rate] = record
                if size == 20:
                    result["mechanism"][rate] = robust_mechanism.analyze(d, blocks, rate)
            if size == 20 and (mode == "local" or scene == "S8_wide"):
                result["scenes"].setdefault(scene, {})[rate] = record
                panels[scene, rate] = gain_clusters(d, blocks, rate)
            elif size == 20 and scene == "S1" and mode == "wide":
                panels["S1_wide", rate] = gain_clusters(d, blocks, rate)
    for (scene, rate), panel in panels.items():
        if scene not in ("S1", "S1_60", "S1_wide"):
            ref = comparison_reference(scene)
            comp = mixture_contrast(panel, panels[ref, rate])
            result["composition"].setdefault(scene, {})[rate] = dict(reference=ref, **comp)
    result["sizes"] = {str(n): result["sizes"][str(n)] for n in r.SIZES}
    for mode in result["budgets"]:
        group = result["budgets"][mode]
        result["budgets"][mode] = {rate: group[rate] for rate in r.RATES}
    result["savings"] = {m: tradeoffs(c) for m, c in result["budgets"].items()}
    result["fingerprint"] = r.fingerprint(result)
    atomic_json(r.OUT/"robust_budget.json", result)
    print(result["fingerprint"])


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
