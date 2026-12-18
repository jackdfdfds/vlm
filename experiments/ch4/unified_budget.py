"""One protocol per source. Train on 600, lock allocations, then replay on the 300 dev questions."""
import numpy as np
from threadpoolctl import threadpool_limits

from experiments.ch4 import budget_learn as learn, directory_experiment as dx
from experiments.ch4 import directory_heads as heads, natural_experiment as ex
from experiments.ch4 import unified_capture as capture, unified_labels as labels
from experiments.ch4.budget_pilot import atomic_json, digest
from experiments.ch4.instruct_lock import fingerprint, freeze, numeric_hash
from experiments.ch4.instruct_report import directory_stats


BASE = capture.limits.BASE
LAYOUTS = ("mixed", "within_source")
PRIMARY = ("M1", "M2", "M3", "M4")
NAMES = ("B7", "B8", "B9", *PRIMARY)
POINTS = dx.pol.TARGETS
PROTOCOL = dict(
    model=capture.limits.probe.p.MODEL, revision=capture.limits.probe.p.REVISION,
    scope="600 train / 300 previously explored dev. No holdout. One 64-token protocol per source. "
          "TabMWP uses only the number prompt, others original short answer. Frozen formatted grade.",
    feature="Only first routed group, 11 head-mean statistics. Shallow question span: first 6 PCs. "
            "All transforms learned on train alone. No source features. Table inputs re-extracted "
            "and checked at R20 and all_pages, with numeric reply first token verified separately.",
    seeds=dx.SEEDS, candidates=dx.pol.LANES, labels=dx.LABELS, layouts=LAYOUTS,
    methods=dict(B1="R083", B2="R20", B3="R30", B4="R50", B5="F", B6="uniform feasible random expectation",
                 B7="log image length, correctness", B8="train correctness prior",
                 B9="shallow 6, correctness", M1="directory 11, correctness",
                 M2="directory 11, rescue", M3="directory 11, signed net",
                 M4="directory 11 + shallow 6, rescue", oracle="observed labels"),
    targets="LR C=0.2. Correctness per tier or direct 8.3->20, 20->30 and 20->50 contrasts "
            "anchored at 20. Rescue = Pr(+1), net = Pr(+1) - Pr(-1). AUC for 20->50 rescues.",
    allocation="Each original batch has the fixed point's exact total K, ceiling on per-question K "
               "and peak live visual KV. Within_source fixes per-source totals inside the same batches. "
               "All costs replay measured lanes, no online speed claim.",
    analysis="Primary: mixed R20 compared with fixed and between M1-M4. Secondary: R30 and both "
             "within-source controls. Prefer a simpler input if the incremental benefit is inconclusive. "
             "95% paired percentile intervals, 5000 stratified whole-image and 5000 whole-batch draws "
             "on seed means, conditional on routes, no selection correction. LR fits deterministic. "
             "DP ties use the five seeds. Rebatching is a separate sensitivity analysis.",
    metrics="false_downgrade = reduced K and lost correctness vs fixed divided by all questions. "
            "conditional_error uses reduced-K questions only. AUC targets positive gains, "
            "rescue Brier targets binary rescue, net MSE uses signed outcomes.")


def inputs(split):
    """Assemble question inputs without any correctness labels or generated text as predictors."""
    if split not in capture.limits.KEYS:
        raise ValueError("Train and dev only")
    items, x, k, kv, runs = ex.blind(split)
    refs = dx.references(split)
    _, identity = ex.ab.cohorts(refs, split)
    if any(any(q[t] != ref[t] for t in q) for q, ref in zip(items, refs, strict=True)):
        raise ValueError("Wrong question identity")
    jobs = capture.limits.read_jobs((BASE/"limits/jobs.json").read_bytes(), capture.JOBS)
    stamps, replaced, new_scores, changed_early, changed_dir = [], set(), 0, 0, 0
    for pack, key in enumerate(capture.limits.KEYS[split]):
        block = jobs[key]
        if block["pack_sha256"] != runs[key]["pack_sha256"]:
            raise ValueError("Mismatched feature pack")
        for job in block["jobs"]:
            i = pack*100+job["index"]
            name = f"{job['index']:03d}.npz"
            if i in replaced or refs[i]["dataset"] != "TabMWP" or refs[i]["uid"] != f"{key}-{name[:-4]}":
                raise ValueError("Question lacks a unique matching table")
            lanes, pages, stamp = capture.binding(key, block, job, BASE/"limits/run")
            blob = (capture.ROOT/key/name).read_bytes()
            early, scores = capture.read(blob, pages, stamp)
            if lanes[0]["k"] != k[i, 1] or pages <= k[i, -1]:
                raise ValueError("Table geometry changed")
            with np.load(BASE/"run"/key/name, allow_pickle=False) as old:
                if old["scores"].shape != scores.shape:
                    raise ValueError("Inconsistent score geometry")
                new_scores += int(not np.array_equal(scores, old["scores"]))
            desc = directory_stats(scores, k[i])
            changed_dir += int(not np.array_equal(desc, x["directory"][i]))
            changed_early += int(not np.array_equal(early, x["early"][i]))
            x["directory"][i], x["early"][i] = desc, early
            stamps.append([refs[i]["uid"], stamp, digest(blob)])
            replaced.add(i)
    if replaced != {i for i, ref in enumerate(refs) if ref["dataset"] == "TabMWP"}:
        raise ValueError("Missing number-prompt replacements")
    features = {n: x[n] for n in ("length", "directory", "early")}
    if any(not np.isfinite(a).all() for a in features.values()):
        raise ValueError("Non-finite model input")
    evidence = dict(runs=runs, bindings=fingerprint(stamps), replaced=len(replaced),
                    changed_scores=new_scores, changed_directory=changed_dir, changed_early=changed_early,
                    features={n: numeric_hash(a) for n, a in features.items()},
                    geometry=fingerprint([numeric_hash(k), numeric_hash(kv)]))
    meta = [dict(uid=r["uid"], dataset=r["dataset"], image=r["image_sha256"]) for r in refs]
    return features, k, kv, meta, identity, evidence


def fit(x, y, z):
    """Use the previous LR settings. No hyperparameter selection or dev-outcome input."""
    y = np.asarray(y)
    if (y.shape != (len(x["directory"]), 4) or not np.isin(y, (0, 1)).all()
            or any(v["directory"].shape[1] != 11 for v in (x, z))):
        raise ValueError("Expected four outcomes and 11 descriptors")
    y = y.astype(int)
    a, b = ex.ab.project(x, z, np.arange(len(y)), dict(length=1, directory=11, early=6))
    scores = {"B8": np.tile(y.mean(0), (len(b["directory"]), 1))}
    for name, key in (("B7", "length"), ("B9", "early"), ("M1", "directory")):
        model = learn.fit_model("lr", a[key], y, dx.SEEDS[0])
        scores[name] = learn.predict(model, b[key])
    learn.check_probs(scores, len(b["directory"]))
    for name in ("M2", "M3", "M4"):
        u = np.zeros_like(scores["M1"])
        train, dev = (np.hstack((v["early"], v["directory"])) if name == "M4" else v["directory"]
                      for v in (a, b))
        for low, high in heads.PAIRS:
            delta = y[:, high]-y[:, low]
            target = delta if name == "M3" else (delta > 0).astype(int)
            gain = heads._expectation(train, target, dev)
            u[:, 0 if low == 0 else high] = -gain if low == 0 else gain
        scores[name] = u
    if any(not np.isfinite(v).all() for v in scores.values()):
        raise ValueError("Nonfinite decision value")
    return {name: heads._repeat(scores[name]) for name in NAMES}


def outcomes(split, meta, k, kv, source):
    rows, evidence = labels.load(split)
    if (evidence["runs"] != source["runs"]
            or any(r["uid"] != m["uid"] or r["image_sha256"] != m["image"]
                   or r["dataset"] != m["dataset"] for r, m in zip(rows, meta, strict=True))
            or not np.array_equal(k, ex.labels(rows, "k"))
            or not np.array_equal(k*dx.BYTES, ex.labels(rows, "pcie_bytes"))
            or not np.array_equal(kv, ex.labels(rows, "live_visual_kv_mb")*2**20)):
        raise ValueError("Wrong evaluation partition or costs")
    return rows, ex.labels(rows, "correct").astype(int), evidence


def lock(scores, rows, k, kv, stamp):
    """All model decisions are frozen before joining dev scores. Oracle runs separately."""
    arrays = {"signature": np.asarray(stamp), **{"p."+n: v for n, v in scores.items()}}
    decisions = {}
    for layout in LAYOUTS:
        for j, point in enumerate(POINTS, 1):
            routes, random = dx.allocate(k, kv, scores, rows, j, layout)
            decisions[layout, point] = routes, random
            for name, a in dict(routes, random=random).items():
                arrays[f"{layout}.{point}.{name}"] = a
    seal = freeze(ex.LOCAL/"unified_routes.npz", arrays)
    print("Locked", seal, flush=True)
    return decisions, seal


def gain_report(scores, y, k, rows):
    # The established gain reporter distinguishes binary probabilities from
    # signed gains by suffix. Never apply signed MSE to a rescue probability.
    keys = {n: n+"_rescue" if n in ("M2", "M4") else n for n in scores}
    report = dx.gains({keys[n]: v for n, v in scores.items()}, y, k, rows)
    report["methods"] = {n: report["methods"][key] for n, key in keys.items()}
    return report


def compare(routes, y, j, records, draws):
    hits = {n: y[np.arange(len(y)), a] for n, a in routes.items()}
    for name, h in hits.items():
        record = records[name]
        delta = h-y[:, j]
        record["gained"] = float((delta > 0).sum(1).mean())
        record["lost"] = float((delta < 0).sum(1).mean())
        if name in PRIMARY:
            for ref in (*PRIMARY, "B7", "B8", "B9"):
                if ref != name:
                    record["comparisons"][ref] = dx.contrasts((h-hits[ref]).mean(0), *draws)


def space(layout, rows, k, kv, j, random):
    groups = dx.make_groups(rows, layout)
    batches = dx.make_groups(rows, "mixed")
    change = (random > 0).sum(1) > 1
    return dict(groups=len(groups), flexible_questions=int(change.sum()),
                forced_groups=sum(not change[g].any() for g in groups),
                flexible_by_source={ds: int(sum(change[i] for i, r in enumerate(rows) if r["dataset"] == ds))
                                    for ds in dx.SOURCES},
                caps=[dict(n=len(g), total_k=int(k[g, j].sum()), peak_k=int(k[g, j].max()),
                           peak_kv_mib=float(kv[g, j].max()/2**20)) for g in batches])


def prompt_prior(train_protocols, train_y, dev_protocols):
    """Diagnostic only. How far can a known output format and geometry alone go?"""
    train_protocols = np.asarray(train_protocols)
    names = {"legacy_64", "number_64"}
    if (set(train_protocols) != names or not set(dev_protocols) <= names
            or train_y.shape != (len(train_protocols), 4) or not np.isin(train_y, [0, 1]).all()):
        raise ValueError("Unexpected protocol or outcome shape")
    means = {key: train_y[train_protocols == key].mean(0) for key in names}
    return np.stack([means[key] for key in dev_protocols])


def attribution(rows, k, kv, j, layout, routes, y, draws, prior):
    """Post-hoc control kept outside the main roster and its decision seal."""
    control, _ = dx.allocate(k, kv, {"format": prior}, rows, j, layout)
    ix = np.arange(len(rows))
    model = routes["M1"]
    hits = y[ix, model]
    base = y[ix, control["format"]]
    spent = k[ix, model]
    flows = {}
    for ds in dx.SOURCES:
        use = np.array([r["dataset"] == ds for r in rows])
        flows[ds] = dict(fixed_k=int(k[use, j].sum()), M1_k=float(spent[:, use].sum(1).mean()),
                         M1_tiers=np.eye(4)[model[:, use]].sum(1).mean(0).tolist(),
                         fixed_correct=int(y[use, j].sum()),
                         M1_correct=float(hits[:, use].sum(1).mean()),
                         prior_correct=float(base[:, use].sum(1).mean()))
    return dict(prior_correct=float(base.sum(1).mean()), per_seed=base.sum(1).tolist(),
                M1_minus_prior=dx.contrasts((hits-base).mean(0), *draws), by_source=flows)


def run():
    from experiments.ch4 import unified_batches
    x, tk, tkv, meta, train_groups, train_features = inputs("train")
    train_rows, train_y, train_evidence = outcomes("train", meta, tk, tkv, train_features)
    z, k, kv, dev, dev_groups, dev_features = inputs("dev")
    if any(set(train_groups[key]).intersection(dev_groups[key]) for key in train_groups):
        raise ValueError("Cross-split image, pixel or document overlap")
    scores = fit(x, train_y, z)
    stamp = fingerprint([PROTOCOL, train_features, dev_features, train_evidence["labels_sha256"]])
    choices, seal = lock(scores, dev, k, kv, stamp)
    rows, y, dev_evidence = outcomes("dev", dev, k, kv, dev_features)
    groups = dx.make_groups(rows, "mixed")
    if any(not np.array_equal(a, b) for a, b in zip(groups, dx.make_groups(dev, "mixed"), strict=True)):
        raise ValueError("Image grouping changed after scoring")
    draws = (dx.pol.boot_draws(rows), groups,
             np.random.default_rng(43).integers(len(groups), size=(5000, len(groups))))
    fixed = dx.unmatched(rows, np.ones(len(rows), dtype=int))
    prior = prompt_prior([r["protocol"] for r in train_rows], train_y, [r["protocol"] for r in rows])
    report = dict(protocol=PROTOCOL,
                  evidence=dict(routes=seal, inputs=stamp,
                                train=dict(labels=train_evidence, inputs=train_features),
                                dev=dict(labels=dev_evidence, inputs=dev_features)),
                  training=dict(correct=ex.labels(train_rows, "correct", dx.LABELS).sum(0).tolist(),
                                truncated=ex.labels(train_rows, "truncated", dx.LABELS).sum(0).tolist()),
                  unmatched={n: fixed[n] for n in (*dx.pol.LANES, "F")},
                  allocation_space={}, gain=gain_report(scores, y, k, rows),
                  attribution=dict(protocol="Post hoc only. Prior = four training means by answer "
                                   "format, same DP. Numeric format identifies TabMWP here. "
                                   "Format ID is not an explicit input to B7-B9 or M1-M4."),
                  same_image=dx.pair_metrics(rows, scores, y, k))
    for layout in LAYOUTS:
        report[layout] = {}
        report["allocation_space"][layout] = {}
        report["attribution"][layout] = {}
        for j, point in enumerate(POINTS, 1):
            routes, random = choices[layout, point]
            oracle, check = dx.allocate(k, kv, {"oracle": y}, rows, j, layout)
            if not np.array_equal(check, random) or not np.array_equal(oracle["fixed"], routes["fixed"]):
                raise ValueError("Different feasible regions")
            routes = dict(routes, oracle=oracle["oracle"])
            records = dx.assess(routes, random, rows, k, kv, y, j, draws)
            if (records["fixed"]["correct"] != fixed[point]["correct"]
                    or max(v["correct"] for v in records.values()) > records["oracle"]["correct"]+1e-8
                    or any(not np.isclose(v["total_bytes"], fixed[point]["total_bytes"], rtol=0, atol=1e-5)
                           for v in records.values())):
                raise ValueError("Inconsistent replay, optimum or bytes")
            compare(routes, y, j, records, draws)
            report[layout][point] = records
            report["allocation_space"][layout][point] = space(layout, rows, k, kv, j, random)
            report["attribution"][layout][point] = attribution(rows, k, kv, j, layout, routes, y, draws, prior)
            print(layout, point, {n: round(v["correct"], 3) for n, v in records.items()}, flush=True)
    report["rebatch"] = unified_batches.run(rows, k, kv, scores, y)
    target = dx.OUT/"unified_budget.json"
    atomic_json(target, report)
    print(target, digest(target.read_bytes().replace(b"\r\n", b"\n")))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
