"""Frozen-protocol feature and supervision controls, fit only on training questions."""
from pathlib import Path
from time import perf_counter_ns
import json

import numpy as np
from sklearn.linear_model import LogisticRegression

from experiments.ch4 import robust_features as rf, robust_replay as r
from experiments.ch4 import unified_budget as ub


RELEASE = "6644712a7d8e0e01698cafc268a0eef108d874fd25872e21bff104421b5a14c5"
FEATURES = {"F1": ("length",), "F2": ("source",), "F3": ("length", "source"),
            "F4": ("directory",), "F5": ("length", "directory"),
            "F6": ("source", "directory"), "F7": ("length", "source", "directory")}
PROTOCOL = dict(
    release=RELEASE, seeds=r.SEEDS, regularization="LR L2 C=0.2; train-only original affine "
    "projection for log visual token count and 11 first-group head-mean descriptors. Raw one-hot "
    "source is diagnostic only. F0 is the intercept-only train mean, F4 = C7 = A6.",
    features=FEATURES,
    permutation="F8_global and F8_cond move entire directory rows jointly in dev, using the frozen "
    "directory-only predictor. Conditional groups are ten consecutive requests in the stable "
    "visual-length order of each source. Same seeds for both caps, no donor outside its panel. "
    "Each layout has one independent shuffle per kind. Permutation is a diagnostic, not training.",
    C1="Fixed reference", C2="Exact uniform expectation over feasible assignments",
    C3="Existing question rule, negative absolute lane distance",
    C4="High normalized first-group entropy gets more pages. Target tiers use train entropy "
       "quartiles, utility is negative absolute lane distance.",
    C5="First of four candidate widths whose head-mean cumulative mass reaches P, else highest. "
       "P is the pooled median of the four mass columns in train. Same utility as C3 and C4.",
    C6="Five-class multinomial LR on F4. First correct tier or never. Cumulative probability "
       "of success by tier, never contributes zero to each tier. No secondary correctness labels.",
    C7="Frozen M1, four independent LR heads", C8="Frozen M3 net utility", C9="Observed oracle",
    panels="S1: all 300 development questions. S6: 240 non-table questions rebatched from scratch. "
           "Identical 600-row training population including tables for both evaluations.",
    timing="CPU projection plus prediction on prepared features. 20 warmups, 100 repeats, first "
           "20 dev rows. Excludes extraction, model loading, shuffle and allocation. M3 uses the "
           "original independently measured head timing from the frozen report.")


def code(path):
    return r.sha(Path(path).read_bytes().replace(b"\r\n", b"\n"))


def old_report():
    result = json.loads((r.OUT/"robust_budget.json").read_bytes())
    if (result.pop("fingerprint") != RELEASE or r.fingerprint(result) != RELEASE
            or result["protocol"]["code"] != r.config()["code"]):
        raise ValueError("Expected the verified 82433ff robustness release")
    return result


def labels(y):
    """Index 4 represents no correct candidate, including cases where only Full was right."""
    if y.ndim != 2 or y.shape[1] != 4 or not np.isin(y, [0, 1]).all():
        raise ValueError("Expected binary four-tier outcomes")
    return np.where(y.any(axis=1), y.argmax(axis=1), 4)


def cumulative(classes, probabilities):
    q = np.zeros((len(probabilities), 5))
    q[:, classes] = probabilities
    return q[:, :4].cumsum(1)


def monotonicity(y):
    target = labels(y)
    negative = (np.diff(y.astype(int), axis=1) < 0).any(1)
    return dict(n=len(y), first_or_never=np.bincount(target, minlength=5).tolist(),
                nonmonotone=int(negative.sum()), fraction=float(negative.mean()),
                patterns={"".join(map(str, row)): int(count) for row, count in
                          zip(*np.unique(y.astype(int), axis=0, return_counts=True), strict=True)})


def calibrate(train):
    if train.ndim != 2 or train.shape[1] != 11 or not np.isfinite(train).all():
        raise ValueError("Unexpected directory shape")
    return dict(entropy=np.quantile(train[:, 1], [.25, .50, .75]).tolist(),
                mass=float(np.median(train[:, 4:8])))


def rule(name, x, thresholds):
    if name == "C4":
        lane = np.searchsorted(thresholds["entropy"], x[:, 1], side="right")
    elif name == "C5":
        lane = np.minimum((x[:, 4:8] < thresholds["mass"]).sum(1), 3)
    else:
        raise ValueError("Unknown rule")
    return -np.abs(lane[:, None]-np.arange(4))


def shuffle(source, visual, ids, seed, conditional):
    """Permute feature rows only, never image groups, costs, labels or denominators."""
    rng = np.random.default_rng([709, seed, int(conditional)])
    order = np.arange(len(source))
    if not conditional:
        order[ids] = rng.permutation(ids)
    else:
        for s in np.unique(source[ids]):
            take = ids[source[ids] == s]
            ranked = take[np.argsort(visual[take], kind="stable")]
            for start in range(0, len(ranked), 10):
                group = ranked[start:start+10]
                order[group] = rng.permutation(group)
    return order


def predictors(x, y):
    """No evaluation outcomes, costs or panel membership enter the estimator."""
    project = {n: ub.learn.project_fit(n, x[n], dims=x[n].shape[1]) for n in ("length", "directory")}
    thresholds = calibrate(x["directory"])

    def design(name, data):
        return np.hstack([data[t] if t == "source"
                          else ub.learn.transform({t: project[t]}, data, slice(None))
                          for t in FEATURES[name]])

    seed = ub.dx.SEEDS[0]
    fitted = {name: ub.learn.fit_model("lr", design(name, x), y, seed) for name in FEATURES}
    clf = LogisticRegression(C=.2, max_iter=1000, random_state=seed).fit(design("F4", x), labels(y))
    prior = y.mean(0)

    def score(name, z):
        if name == "F0":
            return np.tile(prior, (len(z["length"]), 1))
        if name in FEATURES:
            return ub.learn.predict(fitted[name], design(name, z))
        if name == "C6":
            return cumulative(clf.classes_, clf.predict_proba(design("F4", z)))
        return rule(name, z["directory"], thresholds)
    return score, thresholds


def profile(score, z, names):
    part = {k: v[:20] for k, v in z.items()}
    times = {}
    for name in names:
        for _ in range(20):
            score(name, part)
        elapsed = []
        for _ in range(100):
            start = perf_counter_ns()
            score(name, part)
            elapsed.append((perf_counter_ns()-start)/1e6)
        times[name] = dict(mean=float(np.mean(elapsed)), p50=float(np.median(elapsed)),
                           p95=float(np.percentile(elapsed, 95)))
    return times


def inputs(split):
    features, k, kv, meta, ids, evidence = ub.inputs(split)
    source = np.array([r.SOURCES.index(m["dataset"]) for m in meta])
    data = {key: features[key] for key in ("length", "directory")}
    data["source"] = np.eye(len(r.SOURCES))[source]
    return data, k, kv, meta, ids, evidence


def prepare(d, old):
    release, frozen = rf.frozen()
    evidence = release["evidence"]
    x, tk, tv, tm, train, te = inputs("train")
    _, y, tl = ub.outcomes("train", tm, tk, tv, te)
    z, k, kv, meta, dev, de = inputs("dev")
    overlap = {key: len(set(train[key]) & set(dev[key])) for key in train}
    if (any(overlap.values()) or dict(inputs=te, labels=tl) != evidence["train"]
            or de != evidence["dev"]["inputs"]
            or rf.fingerprint([ub.PROTOCOL, te, de, tl["labels_sha256"]]) != evidence["inputs"]
            or not np.array_equal(k, d["k"]) or not np.array_equal(kv, d["kv"])
            or not np.array_equal(z["source"].argmax(1), d["source"])
            or not np.allclose(z["length"].ravel(), np.log(d["visual"]), atol=1e-12, rtol=0)):
        raise ValueError("Changed or overlapping prediction inputs")

    score, thresholds = predictors(x, y)
    names = ("F0", *FEATURES, "C4", "C5", "C6")
    prediction = {name: score(name, z) for name in names}
    for name, stored in (("F0", "B8"), ("F1", "B7"), ("F4", "M1")):
        if not np.array_equal(prediction[name], d["scores"][r.METHODS.index(stored)]):
            raise ValueError(f"{name} does not reproduce 82433ff")
    if not np.array_equal(frozen["M1"][0], prediction["F4"]):
        raise ValueError("Different directory score release")
    for name in ("F0", *FEATURES, "C6"):
        p = prediction[name]
        if (p.shape != (300, 4) or not np.isfinite(p).all() or p.min() < 0 or p.max() > 1+1e-12):
            raise ValueError("Invalid probability")
    timing = profile(score, z, names)
    timing["C7"] = timing["F4"]
    original = old["features"]["models"]["M3"]["timing"]["batch_us_p50_p95"]["20"]
    timing["C8"] = dict(p50=original[0]/1000, p95=original[1]/1000)
    association = old["features"]["association"]
    info = dict(overlap=overlap, replacements=[te["replaced"], de["replaced"]],
                samples=[len(tm), len(meta)], training=monotonicity(y), calibration=thresholds,
                train_inputs=evidence["inputs"], predictor_ms=timing,
                associations={key: association[key] for key in rf.NAMES})
    return prediction, info
