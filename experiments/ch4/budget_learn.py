"""Chapter 4 only. Fit four correctness probabilities without monotonicity constraints."""
from pathlib import Path
import json
import time

import numpy as np
import sklearn
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

from experiments.ch4.budget_pilot import LANES, digest, read_pack
from experiments.ch4.directory_audit import load_evidence
from experiments.ch4.semantic_probe import load_semantic


SEEDS = (42, 123, 2026, 777, 31415)
MODELS = ("lr", "gbt", "mlp")
BLOCKS = {
    "length": ("length",), "directory": ("directory",), "text": ("text",),
    "text_dir": ("text", "directory"), "prefill": ("prefill",),
    "prefill_dir": ("prefill", "directory")
}
DIMS = 6


def directory_features(scores, k):
    """44 descriptors averaged across heads within group, then 6 pairwise overlaps."""
    s = np.asarray(scores, dtype=float)
    pages = s.shape[-1]
    if (s.shape != (4, 8, pages) or pages < 2 or not np.isfinite(s).all() or s.min() < 0
            or len(k) != 4 or not 0 < min(k) <= max(k) <= pages):
        raise ValueError("Bad directory or widths")
    mass = s.sum(-1)
    p = s / np.maximum(mass[..., None], 1e-30)
    order = np.argsort(-p, axis=-1, kind="stable")
    top = np.take_along_axis(p, order, axis=-1)
    entropy = -(p * np.log(np.maximum(p, 1e-30))).sum(-1) / np.log(pages)
    cumulative = np.cumsum(top, axis=-1)
    stats = [mass, entropy, top[..., 0] * pages, top[..., :3].sum(-1)]
    stats.extend(cumulative[..., j-1] for j in k)
    stats.extend(np.quantile(p * pages, [.5, .9, .99], axis=-1))
    selected = np.zeros_like(p, dtype=bool)
    np.put_along_axis(selected, order[..., :k[1]], True, axis=-1)
    overlap = []
    for i in range(4):
        for j in range(i):
            count = (selected[i] & selected[j]).sum(-1)
            overlap.append(np.mean(count / (2*k[1] - count)))
    return np.r_[np.stack(stats, axis=-1).mean(axis=1).ravel(), overlap]


def prepare(root):
    scores, _, audit = load_evidence(root)
    items, _ = read_pack(root/"inputs.zip")
    text, prefill, sem = load_semantic(root)
    rows = json.loads((root.parents[1]/"ch4_probe/budget.json").read_bytes())["records"]
    groups = np.array([i["image_sha256"] for i in items])
    if len(set(groups)) != 32 or not np.array_equal(groups[::2], groups[1::2]):
        raise ValueError("Image identity mismatch")
    source = np.array([r["dataset"] for r in rows])
    k = np.array([[r["k_by_label"][l] for l in LANES] for r in rows])
    y = np.array([[r["results"][l]["correct"] for l in LANES] for r in rows], dtype=int)
    x = dict(length=np.log([[r["visual"]] for r in rows]),
             text=text.astype(float), prefill=prefill.astype(float),
             directory=np.stack([directory_features(s, w[:4]) for s, w in zip(scores, k)]))
    return x, y, k, source, rows, dict(semantic=sem, **audit)


def partitions(source, seed):
    """Inputs are adjacent, hash-verified question pairs. Stratify by source only."""
    source = np.asarray(source)
    if not np.array_equal(source[::2], source[1::2]):
        raise ValueError("Split source within an image")
    rng = np.random.default_rng(seed)
    by_source = [rng.permutation(np.flatnonzero(source[::2] == tag)).reshape(4, -1)
                 for tag in np.unique(source)]
    for fold in range(4):
        images = np.concatenate([block[fold] for block in by_source])
        test = rng.permutation(np.r_[images*2, images*2+1])
        train = np.setdiff1d(np.arange(len(source)), test)
        yield train, test


def project_fit(name, train, dims=DIMS):
    """Learn an affine PCA transform using training features alone."""
    if type(dims) is not int or dims < 1:
        raise ValueError("Expected a positive number of principal components")
    unit = name in ("text", "prefill")
    x = normalized(train, unit)
    center = x.mean(axis=0)
    scale = x.std(axis=0) if name == "directory" else np.ones(x.shape[1])
    scale = np.where(scale > 1e-10, scale, 1.)
    centered = (x-center) / scale
    if name == "length":
        axes = np.eye(1)
    else:
        axes = np.linalg.svd(centered, full_matrices=False)[2][:dims].T
    sd = (centered @ axes).std(axis=0)
    weights = (axes / scale[:, None]) / np.where(sd > 1e-10, sd, 1.)
    return unit, weights, -center @ weights


def normalized(x, unit):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-30) if unit else x


def transform(parts, x, indices):
    return np.hstack([normalized(x[name][indices], unit) @ weight + bias
                      for name, (unit, weight, bias) in parts.items()])


def fit_model(family, train, y, seed):
    if family == "mlp":
        return MLPClassifier(hidden_layer_sizes=(8,), activation="tanh", solver="lbfgs",
                             alpha=2., random_state=seed, max_iter=1000).fit(train, y)
    heads = []
    for t in y.T:
        if t.min() == t.max():
            heads.append(float(t[0]))
            continue
        if family == "lr":
            head = LogisticRegression(C=.2, max_iter=1000, random_state=seed)
        elif family == "gbt":
            head = GradientBoostingClassifier(n_estimators=24, max_depth=1, learning_rate=.05,
                                              min_samples_leaf=5, random_state=seed)
        else:
            raise ValueError(family)
        heads.append(head.fit(train, t))
    return heads


def predict(model, features):
    if isinstance(model, list):
        return np.column_stack([np.full(len(features), h) if isinstance(h, float)
                                else h.predict_proba(features)[:, 1] for h in model])
    return model.predict_proba(features)


def profile(model, parts, x, idx):
    """Single CPU request. Exclude backbone, feature construction and batch allocation."""
    if isinstance(model, list):
        counts = dict(parameters=0, tree_nodes=0)
        for h in model:
            if isinstance(h, float):
                counts["parameters"] += 1
            elif isinstance(h, LogisticRegression):
                counts["parameters"] += h.coef_.size + h.intercept_.size
            else:
                counts["tree_nodes"] += sum(est.tree_.node_count for est in h.estimators_.flat)
        if counts["tree_nodes"]:
            counts["parameters"] = None
    else:
        counts = dict(parameters=sum(w.size for w in model.coefs_ + model.intercepts_), tree_nodes=0)
    counts["projection_scalars"] = sum(w.size + b.size for _, w, b in parts.values())
    times = []
    for _ in range(55):
        t = time.perf_counter_ns()
        predict(model, transform(parts, x, slice(idx, idx+1)))
        times.append((time.perf_counter_ns()-t)/1000)
    counts["cpu_us_p50_p95"] = np.percentile(times[5:], [50, 95]).tolist()
    return counts


def fit_fold(x, y_train, train, test, seed, bench=False):
    if y_train.shape != (len(train), 4) or np.intersect1d(train, test).size:
        raise ValueError("Need disjoint split and four training targets")
    transforms = {n: project_fit(n, a[train]) for n, a in x.items()}
    pred, costs = {}, {}
    for features, names in BLOCKS.items():
        parts = {name: transforms[name] for name in names}
        a, b = transform(parts, x, train), transform(parts, x, test)
        for family in MODELS:
            key = family + "_" + features
            model = fit_model(family, a, y_train, seed)
            pred[key] = predict(model, b)
            if bench:
                costs[key] = profile(model, parts, x, test[0])
    return pred, costs


def run_fold(folder, evidence, x, y, train, test, seed, fold):
    """Local checkpoint. Any source, input or split change forces a fresh fit."""
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / f"{seed}_{fold}.npz"
    meta = dict(semantic=evidence["semantic"]["semantic_sha256"], scores=evidence["signals_sha256"],
                labels=evidence["budget_sha256"], sklearn=sklearn.__version__, numpy=np.__version__,
                code=digest(Path(__file__).read_bytes().replace(b"\r\n", b"\n")),
                seed=seed, test=test.tolist(), train=train.tolist())
    signature = json.dumps(meta, sort_keys=True)
    names = [f+"_"+b for b in BLOCKS for f in MODELS]
    if path.exists():
        with np.load(path, allow_pickle=False) as a:
            if a["signature"].item() == signature:
                pred = {key: a[key] for key in names}
                costs = json.loads(a["profile"].item())
                check_probs(pred, len(test))
                return pred, costs
    pred, costs = fit_fold(x, y[train, :4], train, test, seed, bench=seed == SEEDS[0] and fold == 0)
    check_probs(pred, len(test))
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as out:
        np.savez(out, signature=signature, profile=json.dumps(costs), **pred)
    temp.replace(path)
    return pred, costs


def check_probs(pred, n):
    for a in pred.values():
        if a.shape != (n, 4) or not np.isfinite(a).all() or a.min() < 0 or a.max() > 1:
            raise ValueError("Invalid probabilities")
