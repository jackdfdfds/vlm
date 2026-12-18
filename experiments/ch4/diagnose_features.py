"""Development-only mechanism checks on the locked unified short-answer runs."""
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from threadpoolctl import threadpool_limits

from experiments.ch4 import robust_features as rf, unified_budget as ub
from experiments.ch4.budget_pilot import atomic_json, digest
from experiments.ch4.budget_report import _unique
from experiments.ch4.instruct_lock import fingerprint


LABELS = ub.dx.LABELS
SOURCES = ub.dx.SOURCES
PAIRS = ((0, 1), (1, 2), (2, 3), (1, 3))
HISTORY = "f53cd780c064b15e069d1872b14728f8081b8e88c7abb0a2b0c099f0971b0946"
PROTOCOL = dict(
    scope="Exploratory. Original unified number-only tables and legacy short answers elsewhere. "
          "600 train, 300 dev. Only the first routing group. Outcomes never enter any dev predictor.",
    variables="Original decoded width and height, width/height, pixels, question characters "
              "and whitespace-delimited words (not tokenizer counts), actual visual tokens, "
              "non-anchor pages, seven real outcomes, K, measured refill bytes and 11 head means. "
              "Full's K is its equivalent page count. No spatial evidence annotations.",
    changes="01 rescue, 11 stays correct, 00 stays wrong, 10 reversal. delta is signed correctness "
            "gain. Per-K uses observed integer cost differences. Zero increments excluded only "
            "from ratios. Pooled rate is a ratio of sums on positive-cost requests.",
    controls="Spearman with midranks, then Pearson on residuals after regressing both rank columns "
             "on source dummies, or on those dummies and ranked visual token count. Constant or "
             "undefined statistics are null. First-correct ordinal correlation excludes never-correct. "
             "Across-image distances use all different-image question pairs, plus same-source and "
             "same training-quartile length. Raw descriptors standardized by train means and SDs. "
             "Distances are Euclidean divided by sqrt(11).",
    pages="First-group per-head Top-K reconstructed from saved 4xP scores. Equal scores use ascending "
          "page ID. Report K-boundary ties and mean Jaccard across six head pairs, or four matched "
          "heads across questions on the same image. Closest quarter means smallest same-image "
          "descriptor distances. No inter-image page-ID matching or evidence coverage claims.",
    probes="Frozen M1 probability differences rank rescues only. They are not binary rescue "
           "probabilities. Binary rescue probes use L2 LR C=.2 on training data for all contrasts. "
           "Check original M2 where available. D: train-whitened directory, L: standardized log length, "
           "S: source one-hot (diagnostic only). Prior: training rescue prevalence. Source classifier "
           "is a diagnostic multinomial LR. PR-AUC is average precision. Within-source AUC pools "
           "same-source positive-negative pairs, image AUC only pairs on the same image. "
           "Brier measures P(rescue). Zero-positive or zero-negative rank metrics are null.",
    uncertainty="5000 paired source-stratified image bootstrap draws, seed 4631, fixed fitted "
                "predictors, dev only. Report percentile 95% intervals for S+L+D minus S+L. "
                "AUC/AP draws require both classes. No multiple-comparison claims.")


def read_scores(split, refs, k, descriptors):
    """Bind every raw matrix to the verified input and the exact descriptor used by M1."""
    if split not in ("train", "dev"):
        raise ValueError("Unexpected partition")
    cap = ub.capture
    jobs = cap.limits.read_jobs((ub.BASE/"limits/jobs.json").read_bytes(), cap.JOBS)
    blocks = []
    for ref, widths, expected in zip(refs, k, descriptors, strict=True):
        key, slot = f"{split}-{ref['shard']:02d}", ref["index"]
        file = f"{slot:03d}.npz"
        if ref["dataset"] == "TabMWP":
            block = jobs[key]
            job, = (j for j in block["jobs"] if j["index"] == slot)
            _, pages, stamp = cap.binding(key, block, job, ub.BASE/"limits/run")
            _, scores = cap.read((cap.ROOT/key/file).read_bytes(), pages, stamp)
        else:
            path = ub.BASE/"run"/key/file
            blob = path.with_suffix(".json").read_bytes()
            pages = json.loads(blob, object_pairs_hook=_unique)["pages"]
            _, scores, _ = ub.dx.read_features(path, blob, dict(pages=pages))
        if not np.array_equal(ub.directory_stats(scores, widths), expected):
            raise ValueError("Unmatched directory or wrong prompt")
        blocks.append(scores)
    return blocks


def load(split, release):
    if split not in ("train", "dev"):
        raise ValueError("Unexpected partition")
    features, k, kv, meta, groups, evidence = ub.inputs(split)
    rows, y, outcomes = ub.outcomes(split, meta, k, kv, evidence)
    if dict(inputs=evidence, labels=outcomes) != release["evidence"][split]:
        raise ValueError("Changed unified inputs or labels")
    refs = ub.dx.references(split)
    x = features["directory"]
    scores = read_scores(split, refs, k, x)
    visual = np.array([r["visual"] for r in rows])
    source = np.array([SOURCES.index(r["dataset"]) for r in rows])
    data = dict(x=x, scores=scores, y=y, k=k, source=source, visual=visual,
                image=np.array([r["image"] for r in rows]),
                task=np.array([r["dataset"]+"/"+r["task"] for r in rows]),
                width=np.array([r["width"] for r in refs]), height=np.array([r["height"] for r in refs]),
                chars=np.array([len(r["question"]) for r in refs]),
                words=np.array([len(r["question"].split()) for r in refs]))
    for key in ("correct", "k", "pcie_bytes"):
        data["all_"+key] = ub.ex.labels(rows, key, LABELS).astype(np.int64)
    pages = np.array([s.shape[1] for s in scores])
    if (not np.array_equal(pages, data["all_k"][:, -1])
            or not np.array_equal(pages, data["all_k"][:, -2])
            or not np.array_equal(data["all_pcie_bytes"][:, :-1], ub.dx.BYTES*data["all_k"][:, :-1])
            or data["all_pcie_bytes"][:, -1].any() or min(data["height"].min(), data["width"].min()) <= 0):
        raise ValueError("Unbound geometry")
    data["pages"] = pages
    return data, groups


def summary(a):
    a = np.asarray(a)
    if not a.size:
        return None
    return dict(mean=float(a.mean()), p25=float(np.percentile(a, 25)),
                median=float(np.median(a)), p75=float(np.percentile(a, 75)),
                minimum=float(a.min()), maximum=float(a.max()))


def corr(x, y):
    x, y = np.array(x, float), np.array(y, float)
    if len(x) < 2 or x.std() < 1.e-9 or y.std() < 1.e-9:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def rankcorr(x, y):
    return corr(rankdata(x), rankdata(y))


def association(v, target, source, length):
    """Return unadjusted rank association and partial rank associations on complete pairs."""
    ok = np.isfinite(v) & np.isfinite(target)
    x, y = rankdata(v[ok]), rankdata(target[ok])
    code, size = source[ok], length[ok]
    s = np.eye(len(SOURCES))[code]
    both = np.column_stack((s, rankdata(size)))

    def partial(controls):
        if len(x) < 2:
            return None
        a = np.column_stack((x, y))
        residual = a-controls @ np.linalg.lstsq(controls, a, rcond=None)[0]
        return corr(*residual.T)

    return dict(n=int(ok.sum()), raw=corr(x, y), within_source=partial(s),
                source_length=partial(both))


def contrast(y, k, lo, hi):
    y = np.asarray(y, int)
    dk = np.asarray(k[:, hi], int)-np.asarray(k[:, lo], int)
    if dk.min() < 0 or not np.isin(y, (0, 1)).all():
        raise ValueError("Invalid labels or negative page increments")
    delta = y[:, hi]-y[:, lo]
    g = np.divide(delta, dk, out=np.full(len(y), np.nan), where=dk > 0)
    return delta, dk, g


def gain(y, k, lo, hi):
    delta, dk, g = contrast(y, k, lo, hi)
    code = y[:, lo].astype(int)*2+y[:, hi]
    positive = dk > 0
    n = int(positive.sum())
    return dict(transitions={f"{v:02b}": int((code == v).sum()) for v in range(4)},
                net=int(delta.sum()), mean_delta=float(delta.mean()), zero_cost=len(y)-n,
                zero_cost_net=int(delta[~positive].sum()), mean_increment_k=float(dk.mean()),
                mean_increment_bytes=float(dk.mean()*ub.dx.BYTES),
                mean_gain_per_k=float(g[positive].mean()) if n else None,
                pooled_gain_per_k=float(delta[positive].sum()/dk.sum()) if n else None)


def pair_name(lo, hi):
    return LABELS[lo]+"_"+LABELS[hi]


def variables(d):
    v = {key: d[key] for key in ("width", "height", "visual", "pages", "chars", "words")}
    v.update(aspect=d["width"]/d["height"], pixels=d["height"]*d["width"])
    v.update(dict(zip(rf.NAMES, d["x"].T, strict=True)))
    return v


def describe(d, idx):
    y, k = d["y"][idx], d["k"][idx]
    return dict(n=len(idx), images=len(np.unique(d["image"][idx])),
                visual=summary(d["visual"][idx]), pages=summary(d["pages"][idx]),
                correct=d["all_correct"][idx].sum(0).tolist(), mean_k=d["all_k"][idx].mean(0).tolist(),
                mean_bytes=d["all_pcie_bytes"][idx].mean(0).tolist(),
                gains={pair_name(a, b): gain(y, k, a, b) for a, b in PAIRS})


def describe_split(d, edges, disagreement):
    y, k, source, length = d["y"], d["k"], d["source"], d["visual"]
    size = np.searchsorted(edges, length, side="right")
    v = dict(variables(d), head_disagreement=disagreement)
    first = np.where(y.any(1), y.argmax(1), np.nan)
    associations = {}
    for lo, hi in PAIRS:
        delta, dk, g = contrast(y, k, lo, hi)
        all_v = dict(v, k_low=k[:, lo], k_high=k[:, hi], increment_k=dk)
        associations[pair_name(lo, hi)] = {
            name: {target: association(values, response, source, length)
                   for target, response in (("delta", delta), ("per_k", g), ("rescue", delta > 0))}
            for name, values in all_v.items()}

    def groups_by(arr):
        return {str(key): describe(d, np.flatnonzero(arr == key)) for key in np.unique(arr)}

    composition = {str(i): {name: int(((size == i) & (source == j)).sum())
                            for j, name in enumerate(SOURCES)} for i in range(len(edges)+1)}
    return dict(all=describe(d, np.arange(len(y))), by_source=groups_by(np.array(SOURCES)[source]),
                source_counts_by_length_bin=composition,
                by_task=groups_by(d["task"]), by_length_bin=groups_by(size),
                variable_summary={key: summary(a) for key, a in v.items()},
                directory_length={name: association(v[name], length, source, length)
                                  for name in rf.NAMES},
                first_correct={name: association(a, first, source, length) for name, a in v.items()},
                never_correct=int(np.isnan(first).sum()), upgrade=associations)


def masks(scores, width):
    """Reconstructed per-head top-K. Keep a separate ambiguity indicator."""
    s = np.asarray(scores)
    if (s.ndim != 2 or s.shape[0] != 4 or not np.isfinite(s).all()
            or not 0 < width <= s.shape[1]):
        raise ValueError("Invalid first-group scores or K")
    order = np.argsort(-s, axis=1, kind="stable")
    active = np.zeros_like(s, bool)
    np.put_along_axis(active, order[:, :width], True, axis=1)
    sorted_s = np.take_along_axis(s, order, axis=1)
    tied = 0 if width == s.shape[1] else int((sorted_s[:, width-1] == sorted_s[:, width]).sum())
    return active, tied


def jac(a, b):
    return (a & b).sum(-1)/(a | b).sum(-1)


def page_sets(scores, widths, pairs):
    choices, ambiguity = zip(*(masks(s, w) for s, w in zip(scores, widths, strict=True)))
    i, j = np.array(list(combinations(range(4), 2))).T
    heads = np.array([jac(mask[i], mask[j]) for mask in choices])
    questions = np.array([jac(choices[a], choices[b]) for a, b in pairs])
    stats = dict(total_heads=4*len(scores), boundary_ties=sum(ambiguity),
                 any_tie_questions=int(np.count_nonzero(ambiguity)),
                 head_pairs=summary(heads.mean(1)), head_pair_means=heads.mean(0).tolist(),
                 same_image=summary(questions.mean(1)), same_image_by_head=questions.mean(0).tolist())
    return stats, questions.mean(1), 1-heads.mean(1)


def same_pairs(d):
    pairs = []
    for image in np.unique(d["image"]):
        indices = np.flatnonzero(d["image"] == image)
        if len(indices) != (1 if SOURCES[d["source"][indices[0]]] == "TabMWP" else 2):
            raise ValueError("Broken image pairing")
        if len(indices) == 2:
            i, j = indices
            for key in ("source", "k", "visual", "pages"):
                if not np.array_equal(d[key][i], d[key][j]):
                    raise ValueError("Cost or source mismatch within image")
            pairs.append(indices)
    return np.asarray(pairs)


def distance(d, center, scale, edges):
    z = (d["x"]-center)/scale
    pairs = same_pairs(d)
    a, b = pairs.T
    ids = np.triu_indices(len(z), k=1)
    different = d["image"][ids[0]] != d["image"][ids[1]]
    size = np.searchsorted(edges, d["visual"], side="right")
    source = d["source"]
    matched = different & (size[ids[0]] == size[ids[1]]) & (source[ids[0]] == source[ids[1]])
    dist = np.sqrt(np.square(z[ids[0]]-z[ids[1]]).mean(1))
    within = np.sqrt(np.square(z[a]-z[b]).mean(1))
    closest = np.argsort(within, kind="stable")[:len(within)//4]
    y = d["y"]
    delta = y[:, 3]-y[:, 1]
    mismatch = delta[a] != delta[b]
    out = dict(same_image=summary(within), different_image=summary(dist[different]),
               different_matched=summary(dist[matched]), different_n=int(different.sum()),
               different_matched_n=int(matched.sum()), pairs=len(a), closest_n=len(closest),
               exact_equal=int((within == 0).sum()), different_labels=int((y[a] != y[b]).any(1).sum()),
               net20_50_mismatch=int(mismatch.sum()),
               closest_net20_50_mismatch=int(mismatch[closest].sum()), budgets={})
    for j, label in enumerate(LABELS[:4]):
        stats, overlap, spread = page_sets(d["scores"], d["k"][:, j], pairs)
        stats.update(closest_jaccard=summary(overlap[closest]),
                     closest_under_half=int((overlap[closest] < .5).sum()),
                     mismatch_jaccard=summary(overlap[mismatch]),
                     rho_distance_jaccard=rankcorr(within, overlap))
        out["budgets"][label] = stats
        if label == "R20":
            disagreement = spread
    return out, disagreement


def auc_in_groups(event, score, group):
    i, j = np.flatnonzero(event), np.flatnonzero(~event)
    same = group[i, None] == group[j]
    diff = (score[i, None]-score[j])[same]
    return dict(eligible=len(diff), auc=float(((diff > 0)+.5*(diff == 0)).mean()) if len(diff) else None)


def classification(event, score, d, probability):
    event = np.asarray(event, bool)
    if not np.isfinite(score).all() or (probability and ((score < 0) | (score > 1)).any()):
        raise ValueError("Malformed event score")
    both = event.any() and not event.all()
    return dict(roc_auc=float(roc_auc_score(event, score)) if both else None,
                pr_auc=float(average_precision_score(event, score)) if both else None,
                brier=float(np.square(score-event.astype(float)).mean()) if probability else None,
                within_source=auc_in_groups(event, score, d["source"]),
                within_image=auc_in_groups(event, score, d["image"]))


def image_draws(d, draws=5000):
    """Within each source all images have the same number of questions."""
    rng = np.random.default_rng(4631)
    w = np.empty((draws, len(d["source"])), dtype=np.int16)
    for s in np.unique(d["source"]):
        take = d["source"] == s
        ids, inverse, sizes = np.unique(d["image"][take], return_inverse=True, return_counts=True)
        if np.ptp(sizes) or np.isin(ids, d["image"][~take]).any():
            raise ValueError("Inconsistent image strata")
        m = len(ids)
        w[:, take] = rng.multinomial(m, np.full(m, 1/m), size=draws)[:, inverse]
    return w


def drawn_metrics(event, p, draws):
    """Evaluate average precision and ROC with tied scores aggregated before accumulation."""
    order = np.argsort(-p, kind="stable")
    labels, scores = event[order].astype(float), p[order]
    starts = np.flatnonzero(np.r_[True, np.diff(scores) != 0])
    w = draws[:, order].astype(float)
    pos = np.add.reduceat(w*labels, starts, axis=1)
    total = np.add.reduceat(w, starts, axis=1)
    neg = total-pos
    tp, n = pos.cumsum(1), total.cumsum(1)
    positives, negatives = tp[:, -1], n[:, -1]-tp[:, -1]
    valid = (positives > 0) & (negatives > 0)
    precision = np.divide(tp, n, out=np.zeros_like(tp), where=n > 0)
    roc_num = (neg*(tp-.5*pos)).sum(1)
    return dict(roc_auc=roc_num[valid]/(positives[valid]*negatives[valid]),
                pr_auc=(precision*pos).sum(1)[valid]/positives[valid],
                brier=w @ np.square(scores-labels)/n[:, -1])


def paired_probe(event, baseline, augmented, draws):
    a, b = (drawn_metrics(event, p, draws) for p in (baseline, augmented))
    return {name: dict(valid=len(a[name]), ci95=np.percentile(b[name]-a[name], [2.5, 97.5]).tolist()
                       if len(a[name]) else None) for name in a}


def probes(train, dev, predictions):
    columns = {"length": 1, "directory": 11}

    def input_arrays(d):
        return dict(length=np.log(d["visual"])[:, None], directory=d["x"])

    a, b = ub.ex.ab.project(input_arrays(train), input_arrays(dev), np.arange(len(train["x"])), columns)
    for x, d in ((a, train), (b, dev)):
        x["source"] = np.eye(len(SOURCES))[d["source"]]
    designs = dict(D=("directory",), L=("length",), S=("source",),
                   SL=("source", "length"), SLD=("source", "length", "directory"))
    probes = {}
    for name in ("D", "L"):
        key, = designs[name]
        classifier = LogisticRegression(C=.2, max_iter=1000, random_state=ub.dx.SEEDS[0])
        src = classifier.fit(a[key], train["source"]).predict(b[key])
        probes[name] = dict(accuracy=float((src == dev["source"]).mean()),
                            confusion=confusion_matrix(dev["source"], src).tolist())
    draws = image_draws(dev)
    gains = {}
    for lo, hi in PAIRS:
        (delta_t, _, _), (delta, _, _) = [contrast(d["y"], d["k"], lo, hi) for d in (train, dev)]
        event = delta > 0
        target = (delta_t > 0).astype(int)
        results = {}
        by_method = {"prior": np.full(len(event), target.mean())}
        for key, parts in designs.items():
            u, v = (np.hstack([x[k] for k in parts]) for x in (a, b))
            score = ub.heads._expectation(u, target, v)
            if key == "D" and (lo, hi) in ub.heads.PAIRS:
                original = predictions["M2"][:, hi]-predictions["M2"][:, lo]
                if not np.allclose(score, original, rtol=0, atol=1.e-12):
                    raise ValueError("Archived M2 rescue probability mismatch")
                score = original
            by_method[key] = score
        for key, p in by_method.items():
            results[key] = classification(event, p, dev, True)
        for name in ("M1", "B7", "B8"):
            estimate = predictions[name][:, hi]-predictions[name][:, lo]
            record = classification(event, estimate, dev, False)
            record["net_mse"] = float(np.square(delta-estimate).mean())
            results[name+"_gap"] = record
        gains[pair_name(lo, hi)] = dict(train_events=int(target.sum()), dev_events=int(event.sum()),
                                        prevalence=float(event.mean()), methods=results,
                                        SLD_minus_SL=paired_probe(event, by_method["SL"],
                                                                by_method["SLD"], draws))
    return dict(source_classification=probes, gains=gains)


def history():
    """Old prompt experiments only. Do not fit head variants again or pool old results."""
    raw = (ub.dx.OUT/"directory_heads.json").read_bytes().replace(b"\r\n", b"\n")
    if digest(raw) != HISTORY:
        raise ValueError("Prior head comparison changed")
    p = json.loads(raw, object_pairs_hook=_unique)
    summary = {}
    for tag, width in ub.heads.WIDTHS.items():
        key = "lr_"+tag
        summary[tag] = dict(dim=width, roc20_50=p["gain"]["methods"][key]["auc"],
                            mixed={j: p["mixed"][j][key]["correct"] for j in ("R20", "R30")})
    return dict(scope=p["protocol"]["population"], digest=HISTORY, prior=summary)


def run():
    release, _ = rf.frozen()
    with np.load(ub.ex.LOCAL/"unified_routes.npz", allow_pickle=False) as obj:
        predictions = {key: obj["p."+key][0] for key in ("M1", "M2", "B7", "B8")}
    train, first = load("train", release)
    dev, other = load("dev", release)
    if any(set(first[key]) & set(other[key]) for key in first):
        raise ValueError("Cross-partition leakage")
    center, scale = train["x"].mean(0), train["x"].std(0)
    if (scale < 1.e-10).any():
        raise ValueError("Constant descriptor")
    edges = np.quantile(train["visual"], [.25, .5, .75])
    evidence = dict(release=rf.RELEASE, predictions=release["evidence"]["routes"],
                    code=digest(Path(__file__).read_bytes().replace(b"\r\n", b"\n")))
    report = dict(protocol=PROTOCOL, evidence=evidence, labels=LABELS, sources=SOURCES,
                  length_bin_lower_inclusive=edges.tolist(), bytes_per_k=ub.dx.BYTES,
                  earlier_heads=history(), partitions={})
    for which, d in (("train", train), ("dev", dev)):
        geometry, disagreement = distance(d, center, scale, edges)
        report["partitions"][which] = dict(geometry=geometry, **describe_split(d, edges, disagreement))
    report["prediction"] = probes(train, dev, predictions)
    report["fingerprint"] = fingerprint(report)
    atomic_json(ub.dx.OUT/"diagnose_features.json", report)
    print(report["fingerprint"])


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
