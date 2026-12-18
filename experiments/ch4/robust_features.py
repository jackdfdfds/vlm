"""Post-hoc, CPU-only explanation of the frozen fc13223 M1 and M3 decisions."""
import json
from pathlib import Path
import platform
from time import perf_counter_ns

import numpy as np
from scipy.stats import rankdata
import sklearn
from threadpoolctl import threadpool_limits

from experiments.ch4 import unified_budget as ub
from experiments.ch4.budget_pilot import atomic_json, digest
from experiments.ch4.budget_report import _unique
from experiments.ch4.instruct_lock import fingerprint


RELEASE = "b2f757eb71a4cc806aa13259969cbb8d5f110c582de5bd607e3f37fd67c08939"
OUT = ub.ex.LOCAL/"robust_features.json"
MODELS = ("M1", "M3")
# Order is defined by instruct_report.directory_stats before standardization.
NAMES = ("mass", "entropy", "peak", "top3", "top083", "top20", "top30", "top50",
         "q50", "q90", "q99")
SEEDS = tuple(range(101, 121))
SIZES = (1, 5, 10, 20, 30, 50)
WARMUP, REPEATS = 30, 200


def frozen():
    blob = (ub.dx.OUT/"unified_budget.json").read_bytes().replace(b"\r\n", b"\n")
    if digest(blob) != RELEASE:
        raise ValueError("Changed fc13223 report")
    report = json.loads(blob, object_pairs_hook=_unique)
    evidence = report["evidence"]
    path = ub.ex.LOCAL/"unified_routes.npz"
    with np.load(path, allow_pickle=False) as archive:
        arrays = dict(archive)
    if (ub.freeze(path, arrays, verify_only=True) != evidence["routes"]
            or arrays["signature"].item() != evidence["inputs"]
            or fingerprint(ub.PROTOCOL) != fingerprint(report["protocol"])):
        raise ValueError("Different generation or prediction release")
    return report, {name: arrays["p."+name] for name in MODELS}


def rebuild(x, y):
    """Recreate the sealed LR heads using training rows alone."""
    part = {"directory": ub.learn.project_fit("directory", x, dims=11)}
    a = ub.learn.transform(part, {"directory": x}, slice(None))
    seed = ub.dx.SEEDS[0]
    models = {"M1": ub.learn.fit_model("lr", a, y, seed), "M3": []}
    for lo, hi in ub.heads.PAIRS:
        target = y[:, hi]-y[:, lo]
        head = (float(target[0]) if target.min() == target.max() else
                ub.heads.LogisticRegression(C=.2, max_iter=1000, random_state=seed).fit(a, target))
        models["M3"].append(head)
    return part, models


def predict(fit, name, x):
    parts, heads = fit
    model = heads[name]
    z = ub.learn.transform(parts, {"directory": x}, slice(None))
    if name == "M1":
        return ub.learn.predict(model, z)
    u = np.zeros((len(x), 4))
    for (lo, hi), h in zip(ub.heads.PAIRS, model, strict=True):
        d = h if isinstance(h, float) else h.predict_proba(z) @ h.classes_
        u[:, 0 if lo == 0 else hi] = -d if lo == 0 else d
    return u


def verify(fit, z, saved):
    for name in MODELS:
        if not np.array_equal(ub.heads._repeat(predict(fit, name, z)), saved[name]):
            raise ValueError(f"Reconstructed {name} differs from frozen predictions")


def blocks(x):
    """Predefined families and connected components of high TRAIN rank correlation."""
    groups = {name: [i] for i, name in enumerate(NAMES)}
    groups.update(shape=[1, 2, 3], cumulative=[4, 5, 6, 7], quantiles=[8, 9, 10],
                  all=list(range(len(NAMES))))
    rho = np.corrcoef(rankdata(x, axis=0).T)
    unseen = set(range(len(NAMES)))
    while unseen:
        group = {min(unseen)}
        while more := {j for j in unseen-group if any(abs(rho[i, j]) >= .90 for i in group)}:
            group.update(more)
        unseen -= group
        if len(group) > 1:
            groups["cluster_"+NAMES[min(group)]] = sorted(group)
    return groups, rho


def _corr(a, b):
    if min(a.std(), b.std()) < 1e-10:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def association(x, z, length, source, delta, groups):
    """Descriptive ranks. Control source and length in rank space, without fitting a predictor."""
    _, codes = np.unique(source, return_inverse=True)
    strata = np.eye(codes.max()+1)[codes]
    size = rankdata(length)
    controls = np.column_stack((strata, size))
    def residual(v):
        return v-controls @ np.linalg.lstsq(controls, v, rcond=None)[0]
    net, rescue = rankdata(delta), rankdata(delta > 0)
    out = {}
    for key, cols in groups.items():
        if len(cols) == 1:
            score, direction = z[:, cols[0]], [1.]
        else:
            train = x[:, cols]
            center, sd = train.mean(0), train.std(0)
            sd = np.where(sd > 1e-10, sd, 1.)
            pc = np.linalg.svd((train-center)/sd, full_matrices=False)[2][0]
            pc *= np.sign(pc[np.argmax(abs(pc))])
            direction = pc.tolist()
            score = ((z[:, cols]-center)/sd) @ pc
        r = rankdata(score)
        means = (strata.T @ r / strata.sum(0))[codes]
        adj = residual(r)
        out[key] = dict(direction=direction, net=_corr(r, net), rescue=_corr(r, rescue),
                        adjusted_net=_corr(adj, residual(net)), adjusted_rescue=_corr(adj, residual(rescue)),
                        length=_corr(r, size), source_eta2=float(means.var()/r.var()) if r.var() else None)
    return out


def shuffles(source, length, breaks):
    """One shared row permutation per seed. All selected columns move together."""
    cells = np.column_stack((np.unique(source, return_inverse=True)[1], np.digitize(length, breaks)))
    _, ids = np.unique(cells, axis=0, return_inverse=True)
    strata = [np.flatnonzero(ids == i) for i in range(ids.max()+1)]
    orders = dict(global_rows=[], source_length=[])
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        orders["global_rows"].append(rng.permutation(len(source)))
        a = np.arange(len(source))
        for g in strata:
            a[g] = rng.permutation(g)
        orders["source_length"].append(a)
    return {k: np.stack(v) for k, v in orders.items()}


def metrics(gap, delta, source):
    gap = np.atleast_2d(gap)
    p, n = np.flatnonzero(delta > 0), np.flatnonzero(delta <= 0)
    same = source[p, None] == source[None, n]
    if not same.any():
        raise ValueError("Need same-source positive and negative pairs")
    d = gap[:, p, None]-gap[:, None, n]
    hits = (d > 0)+.5*(d == 0)
    return dict(auc=hits.mean((1, 2)), within_auc=hits[:, same].mean(1),
                net_mse=np.square(gap-delta).mean(1))


def changes(base, metrics):
    """Positive change means worse after perturbing the feature(s)."""
    result = {}
    for key, values in metrics.items():
        diff = (values-base[key])*(1 if key == "net_mse" else -1)
        result[key] = dict(mean=float(diff.mean()), sd=float(diff.std()))
    return result


def importance(fit, name, x, z, delta, source, cols, base, orders):
    masked = z.copy()
    masked[:, cols] = x[:, cols].mean(0)
    def score(values):
        u = predict(fit, name, values.reshape(-1, z.shape[1]))
        gap = (u[:, 3]-u[:, 1]).reshape(-1, len(z))
        return changes(base, metrics(gap, delta, source))
    result = {"mean_mask": score(masked)}
    for kind, idx in orders.items():
        a = np.repeat(z[None], len(idx), axis=0)
        a[:, :, cols] = z[:, cols][idx]
        result[kind] = score(a)
    return result


def profile(fit, name, z):
    heads = fit[1][name]
    parameters = sum(1 if isinstance(h, float) else h.coef_.size+h.intercept_.size for h in heads)
    stats = {}
    for n in SIZES:
        x = z[:n]
        for _ in range(WARMUP):
            predict(fit, name, x)
        elapsed = []
        for _ in range(REPEATS):
            start = perf_counter_ns()
            predict(fit, name, x)
            elapsed.append((perf_counter_ns()-start)/1000)
        stats[str(n)] = np.percentile(elapsed, [50, 95]).tolist()
    return dict(lr_parameters=parameters, projection_scalars=132, batch_us_p50_p95=stats)


def _checkpoint(stamp, result=None):
    if result is not None:
        result["checksum"] = fingerprint({k: v for k, v in result.items() if k != "checksum"})
        atomic_json(OUT, result)
    elif OUT.exists():
        result = json.loads(OUT.read_bytes(), object_pairs_hook=_unique)
        if result["checksum"] != fingerprint({k: v for k, v in result.items() if k != "checksum"}):
            raise ValueError("Corrupt feature diagnostic checkpoint")
        if result["stamp"] != stamp:
            return None
    return result


def run():
    with threadpool_limits(limits=1):
        return _run()


def _run():
    release, saved = frozen()
    evidence = release["evidence"]
    train, tk, tv, tm, tr_ids, te = ub.inputs("train")
    _, train_y, tl = ub.outcomes("train", tm, tk, tv, te)
    dev, k, kv, meta, ids, de = ub.inputs("dev")
    if (any(set(tr_ids[key]).intersection(ids[key]) for key in ids)
            or dict(inputs=te, labels=tl) != evidence["train"]
            or fingerprint([ub.PROTOCOL, te, de, tl["labels_sha256"]]) != evidence["inputs"]):
        raise ValueError("Changed inputs, labels or split overlap")
    x, z = train["directory"], dev["directory"]
    fit = rebuild(x, train_y)
    verify(fit, z, saved)
    rows, y, dl = ub.outcomes("dev", meta, k, kv, de)
    if dict(inputs=de, labels=dl) != evidence["dev"]:
        raise ValueError("Changed dev evidence")
    source = np.array([r["dataset"] for r in rows])
    length = dev["length"].ravel()
    delta = y[:, 3]-y[:, 1]
    groups, rho = blocks(x)
    breaks = np.quantile(train["length"], [.25, .50, .75])
    orders = shuffles(source, length, breaks)
    env = dict(cpu=platform.processor(), python=platform.python_version(),
               numpy=np.__version__, sklearn=sklearn.__version__)
    stamp = fingerprint([RELEASE, digest(Path(__file__).read_bytes().replace(b"\r\n", b"\n")), env])
    result = _checkpoint(stamp)
    if result is None:
        protocol = dict(
            release=RELEASE, routes=evidence["routes"], exact_replay=True, environment=env,
            descriptor_order=NAMES, groups=groups, seeds=SEEDS, train_log_length_quartiles=breaks.tolist(),
            scope="Exploratory dev-only R20 to R50. Rebuilt on train; exact four-score equality required "
                  "for every dev row and seed. No new model selection or allocation.",
            correlations="Spearman with ties. Group score is training-standardized PC1 with largest "
                         "absolute loading positive. Cluster links use absolute train rho >=0.90. "
                         "Adjusted = residualize both ranks on source dummies and log-length rank. "
                         "Eta2 is the share of rank variance between sources.",
            metrics="Rescue AUC vs all other cases, same-source case-control AUC, signed net MSE. "
                    "Positive importance means baseline minus perturbed AUC, perturbed minus baseline MSE.",
            perturbation="Train mean mask or joint permutation of selected raw columns across dev "
                         "questions, globally or within source x training length quartile. Mean and SD "
                         "over permutations, not inference intervals. Correlated questions, dependent "
                         "features and off-manifold inputs preclude causal interpretation.",
            timing=f"Single-thread CPU, projection and sklearn heads only. First n rows, {WARMUP} warmups "
                   f"and {REPEATS} timed batches per size. No feature extraction, DP, transfers or backbone.")
        result = dict(stamp=stamp, protocol=protocol, train_spearman=rho.tolist(),
                      dev_spearman=np.corrcoef(rankdata(z, axis=0).T).tolist(),
                      association=association(x, z, length, source, delta, groups), models={})
    for name in MODELS:
        u = saved[name][0]
        base = {k: float(v[0]) for k, v in metrics(u[:, 3]-u[:, 1], delta, source).items()}
        old = release["gain"]["methods"][name]
        if not np.allclose(list(base.values()), [old["auc"], old["same_source"]["auc"], old["net_mse"]],
                           rtol=0, atol=1e-14):
            raise ValueError("Gain metric mismatch")
        item = result["models"].setdefault(name, dict(base=base, importance={}))
        if "timing" not in item:
            item["timing"] = profile(fit, name, z)
        for key, cols in groups.items():
            if key not in item["importance"]:
                item["importance"][key] = importance(fit, name, x, z, delta, source, cols, base, orders)
                _checkpoint(stamp, result)
    return result


if __name__ == "__main__":
    print(run()["checksum"])
