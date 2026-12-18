"""First-group 7B directory ablations. Fit on train only, with no dev outcomes."""
from itertools import combinations

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge

from experiments.ch4 import budget_learn as learn
from experiments.ch4.instruct_report import directory_stats
from experiments.ch4.pair_probe import BYTES


WIDTHS = {"D1": 6, "D2": 11, "D3": 22, "D4": 44, "D5": 50}
PAIRS = ((0, 1), (1, 2), (1, 3))
TARGETS = ("rescue", "net", "cost")
MIB_PER_K = BYTES / 2**20


def features(scores, k):
    """Raw descriptors for one question, before train-only standardization/PCA.

    D1 uses the first 6 components of D2. D4 is head-major. D5 appends
    Jaccards in lexicographic head-pair order at the candidate R20 width.
    Equal scores use ascending page number, independent of the routed budget.
    """
    s, k = np.asarray(scores, dtype=float), np.asarray(k)
    if (s.ndim != 2 or s.shape[0] != 4 or s.shape[1] < 2
            or not np.isfinite(s).all() or s.min() < 0 or (s.sum(1) <= 0).any()
            or k.shape != (4,) or k.dtype.kind not in "iu" or k.min() < 1
            or k.max() > s.shape[1] or (k[1:] <= k[:-1]).any()):
        raise ValueError("Expected first-group scores [4,P] and increasing four candidate widths")
    heads = np.stack([directory_stats(row[None], k) for row in s])
    # Keep the same arithmetic order as the original 11-descriptor extractor.
    mean = directory_stats(s, k)
    flat = heads.ravel()
    chosen = np.zeros_like(s, dtype=bool)
    np.put_along_axis(chosen, np.argsort(-s, axis=1, kind="stable")[:, :k[1]], True, axis=1)
    overlap = [(chosen[i] & chosen[j]).sum() / (chosen[i] | chosen[j]).sum()
               for i, j in combinations(range(4), 2)]
    return dict(D1=mean.copy(), D2=mean, D3=np.r_[mean, heads.std(0)],
                D4=flat, D5=np.r_[flat, overlap])


def _project(train_x, dev_x, rows, ndev, stage):
    # Reproduce the previous six-component semantic prefixes: the shared
    # transforms in natural_ablation were computed for up to 64 components.
    widths = (dict(length=1, text=64, early=64, D2=11, D3=22, D4=44, D5=50)
              if stage == 1 else dict(D2=11, D5=50))
    train, dev = {}, {}
    for name, dimensions in widths.items():
        a, b = train_x[name], dev_x[name]
        width = WIDTHS.get(name, 1 if name == "length" else 3584)
        if (a.shape != (len(rows), width) or b.shape != (ndev, width)
                or not np.isfinite(a).all() or not np.isfinite(b).all()):
            raise ValueError("Unexpected features for "+name)
        if name == "D2":
            for x in (train_x, dev_x):
                if not np.array_equal(x["D2"], x["D1"]) or (
                        "directory" in x and not np.array_equal(x["D2"], x["directory"])):
                    raise ValueError("D1/D2 must share the original head mean")
        kind = "directory" if name in WIDTHS else "prefill" if name == "early" else name
        part = learn.project_fit(kind, a[rows], dims=dimensions)
        train[name] = learn.transform({name: part}, train_x, rows)
        dev[name] = learn.transform({name: part}, dev_x, slice(None))
    if stage == 1:
        for block in (train, dev):
            block["D1"] = block["D2"][:, :6]
            for key in ("early", "text"):
                block[key] = block[key][:, :6]
    return train, dev


def _repeat(values):
    """lbfgs LR and SVD ridge are deterministic. Seed variation can enter via DP ties."""
    return np.repeat(values[None], len(learn.SEEDS), axis=0)


def _correctness(train, dev, y):
    n = len(dev["D2"])
    result = {"prior": _repeat(np.tile(y.mean(0), (n, 1)))}
    blocks = {name: (name,) for name in ("length", "text", "early", *WIDTHS)}
    blocks.update({"early_"+d: ("early", d) for d in WIDTHS})
    for key, names in blocks.items():
        a, b = (np.hstack([x[name] for name in names]) for x in (train, dev))
        families = learn.MODELS if key in ("D2", "D5") else ("lr",)
        for family in families:
            predictions = [learn.predict(learn.fit_model(family, a, y, seed), b)
                           for seed in (learn.SEEDS[:1] if family == "lr" else learn.SEEDS)]
            learn.check_probs(dict(enumerate(predictions)), n)
            result[family+"_"+key] = _repeat(predictions[0]) if family == "lr" else np.stack(predictions)
    return result


def _expectation(a, target, b):
    """Regularized class probabilities averaged over observed labels (-1/0/1 or 0/1)."""
    if target.min() == target.max():
        return np.full(len(b), float(target[0]))
    model = LogisticRegression(C=.2, max_iter=1000, random_state=learn.SEEDS[0]).fit(a, target)
    return model.predict_proba(b) @ model.classes_


def _gains(train, dev, y, train_k, dev_k):
    """Fit direct 8.3→20, 20→30 and 20→50 gains; zero utility is anchored at R20.

    Rescue ignores losses. Net includes reversals. The cost target is continuous
    net gain per incremental MiB, fitted by ridge (alpha=5). Convert a predicted
    rate back to gains using known widths, clipping to [-1,1] only afterwards.
    No constant cost assumption or second cost penalty inside the allocator.
    """
    result = {}
    for name in ("D2", "D5"):
        a, b = train[name], dev[name]
        values = {t: np.zeros((len(b), 4)) for t in TARGETS}
        for low, high in PAIRS:
            delta = y[:, high] - y[:, low]
            dest, sign = (0, -1) if low == 0 else (high, 1)
            values["rescue"][:, dest] = sign * _expectation(a, (delta > 0).astype(int), b)
            values["net"][:, dest] = sign * _expectation(a, delta, b)
            train_mib = (train_k[:, high] - train_k[:, low]) * MIB_PER_K
            dev_mib = (dev_k[:, high] - dev_k[:, low]) * MIB_PER_K
            model = Ridge(alpha=5., solver="svd").fit(a, delta / train_mib)
            values["cost"][:, dest] = sign * np.clip(model.predict(b)*dev_mib, -1., 1.)
        for target, array in values.items():
            if not np.isfinite(array).all():
                raise ValueError("Nonfinite estimated gains")
            result["lr_"+name+"_"+target] = _repeat(array)
    return result


def fit(train_x, train_y, train_k, dev_x, dev_k, *, stage=1):
    """Return [seed, question, candidate] scores, for a separate constrained allocator.

    Stage 1 has 18 predeclared correctness models including the prior. Stage 2
    adds six direct-gain controls at D2 and D5. Use single-threaded BLAS when
    comparing with frozen natural_ablation predictions.
    """
    y, k, costs = map(np.asarray, (train_y, train_k, dev_k))
    if (stage not in (1, 2) or y.ndim != 2 or y.shape[1] != 4 or len(y) < 50
            or not np.isin(y, [0, 1]).all() or k.shape != y.shape or costs.ndim != 2
            or costs.shape[1] != 4 or not len(costs)
            or any(c.dtype.kind not in "iu" or c.min() < 1 or (c[:, 1:] <= c[:, :-1]).any()
                   for c in (k, costs))):
        raise ValueError("Expected four binary training labels and strictly increasing integer costs")
    train, dev = _project(train_x, dev_x, np.arange(len(y)), len(costs), stage)
    y = y.astype(int)
    if stage == 1:
        return _correctness(train, dev, y)
    return _gains(train, dev, y, k, costs)
