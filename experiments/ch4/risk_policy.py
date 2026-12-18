"""Paired changes relative to a physical reference, with exact batch page budgets."""
from io import BytesIO
from zipfile import ZipFile

import numpy as np
from PIL import Image
from scipy.spatial.distance import cdist
from scipy.special import expit

from experiments.ch4 import floor_policy as floor, natural_score as ns
from experiments.ch4 import robust_features as rf, robust_replay as r, unified_budget as ub


DIMS = {"length": 1, "early": 6, "directory": 11}
CANDIDATES = ("GUARD", "PriorGuard", "Pair", "Risk", "Local", "Cap", "Query")
DIAGNOSTIC = ("RiskPrior", "RiskGeo", "RiskDir", "AccJoint")
CONTROLS = ("fixed", "F0", "length", "M1", "semantic", "TQRA", "logK", "WEIGHT", *DIAGNOSTIC)
NAMES = (*CONTROLS, *CANDIDATES)
PROTOCOL = dict(
    data="Unified training 600. Development 300. New, disjoint fresh_v1 only after policy freeze. "
         "Never pool prior holdout. No online system conclusions.",
    design="20% primary, 30% secondary; approx 20 per batch, ten original whole-image permutations. "
           "Equal total measured K and both per-request peaks. S6 removes tables and re-batches.",
    candidates=CANDIDATES, controls=CONTROLS, seeds=r.SEEDS, dims=DIMS,
    diagnostic="Post-development explanatory controls, excluded from selection. RiskPrior uses "
               "mean paired training events. RiskGeo keeps log length and the binary layout flag, "
               "RiskDir the directory only. AccJoint estimates independent correctness from "
               "exactly the same inputs as Pair and Risk. No retuning.",
    labels="For each reference j and lane l: win = 1[Y_l>Y_j], loss = 1[Y_l<Y_j]. "
           "Includes adverse upgrades and helpful downgrades. Both are zero at j.",
    estimators="M1, length and early use original train-only affine projection and independent LR. "
               "Pair fits binary win and loss by direction on log length, majority colour and "
               "whitened first-group directory (L2 logistic C=.2). Utility = win-loss. "
               "Risk uses win-2*loss with exactly the same probabilities.",
    local="Match training cases by log length and dominant colour fraction, each standardized "
          "on train, plus mean squared distance on the 11 whitened first-group directory features. "
          "Query also includes mean squared distance on six train-whitened shallow coordinates. "
          "Average sqrt(n) nearest rows (rounded up) with sqrt(neighbours) global pseudo-observations. "
          "Local, Cap and Query use win-2*loss. Cap and Query forbid a downgrade if its estimated loss "
          "probability exceeds that of the same downgrade over all training rows. The gate concerns "
          "estimated risk only. It makes no guarantee about the actual outcome.",
    other="F0: population mean. PriorGuard: prohibit going below reference on majority-bin requests "
          "then optimize F0. GUARD/WEIGHT use the original page floors. logK maximizes sum log pages. "
          "TQRA is a discrete idea adaptation. No source, task or reference answer as inputs.",
    selection="One choice, dev S1 20. Require mean correct >= fixed on S1/20 and S6/20, "
              "S1/30 >= fixed minus 3 questions. Maximize mean(correct - lost vs fixed), tie by "
              "more correct then listed order. Fixed fallback. No tuning on new data.",
    inference="Fresh S1 20 only: selected policy minus fixed and F0 on (accuracy - fraction harmed). "
              "Two paired comparisons, Bonferroni 97.5% intervals by stratified image and whole batch. "
              "Call a comparison supported only if both lower bounds >0 and raw accuracy point "
              "estimate does not fall. 5000 draws each, fixed allocations; all other contrasts "
              "exploratory. Penalty sensitivity 0, 0.5, 1, 2. One extra cost per harmed answer "
              "is a research preference, not an empirically established user cost.")


def colour(image):
    pixels = np.asarray(image.convert("RGB").resize((32, 32), Image.Resampling.BOX))
    codes = (pixels >> 6).reshape(-1, 3) @ np.array([16, 4, 1])
    return np.bincount(codes, minlength=64).max()/1024


def colours(path, items):
    by_image = {}
    out = []
    with ZipFile(path) as z:
        for q in items:
            key = q["image_sha256"]
            if key not in by_image:
                with Image.open(BytesIO(z.read(key))) as image:
                    by_image[key] = colour(image)
            out.append(by_image[key])
    return np.array(out)


def population(split, release):
    if split not in ("train", "dev"):
        raise ValueError("Only original training and development are permitted")
    x, k, kv, meta, groups, evidence = ub.inputs(split)
    rows, y, labels = ub.outcomes(split, meta, k, kv, evidence)
    if dict(inputs=evidence, labels=labels) != release["evidence"][split]:
        raise ValueError("Unexpected statement of input identity")
    packs = {p["path"]: p["sha256"] for p in ns.manifest()["shards"]}
    parts, hashes = [], []
    for s in range(1, len(rows)//100+1):
        key = f"upload/{split}/{split}-{s:02d}.zip"
        items = ns.read_shard(ns.BASE/key, packs[key])
        hashes.extend(q["image_sha256"] for q in items)
        parts.append(colours(ns.BASE/key, items))
    if hashes != [v["image"] for v in meta]:
        raise ValueError("Wrong image order")
    x.update(colour=np.concatenate(parts), pages=ub.ex.labels(rows, "k", ("F",)).ravel().astype(int))
    d = dict(k=k.astype(int), kv=kv.astype(np.int64), image=np.array([m["image"] for m in rows]),
             source=np.array([r.SOURCES.index(m["dataset"]) for m in rows]), y=y.astype(int))
    return x, d, groups


def events(y, j):
    if j not in (1, 2) or y.ndim != 2 or y.shape[1] != 4 or not np.isin(y, (0, 1)).all():
        raise ValueError("Expected four binary outcomes and reference 1 or 2")
    return np.hstack((y > y[:, j, None], y < y[:, j, None])).astype(int)


def put_lr(out, name, x, y):
    heads = ub.learn.fit_model("lr", x, y, ub.dx.SEEDS[0])
    for i, h in enumerate(heads):
        if isinstance(h, float):
            out[name+str(i)] = np.asarray(h)
        else:
            out[name+str(i)] = np.r_[h.coef_[0], h.intercept_[0]]


def eval_lr(a, name, z, count):
    columns = []
    for i in range(count):
        h = a[name+str(i)]
        columns.append(np.full(len(z), h.item()) if h.ndim == 0 else expit(z @ h[:-1]+h[-1]))
    return np.column_stack(columns)


def project(a, x):
    z = {key: ub.learn.normalized(x[key], key == "early") @ a[key+"_w"]+a[key+"_b"]
         for key in DIMS}
    z["geo"] = np.column_stack((z["length"], (x["colour"]-a["centre"])/a["scale"]))
    z["pair"] = np.column_stack((z["length"], x["colour"] >= .5, z["directory"]))
    return z


def fit(x, y):
    from experiments.ch4 import risk_reference as ref
    if len(x["length"]) != 600 or y.shape != (600, 4):
        raise ValueError("Use the original training split")
    a = dict(y=y, centre=np.asarray(x["colour"].mean()), scale=np.asarray(max(1e-8, x["colour"].std())))
    for key, dims in DIMS.items():
        source = "prefill" if key == "early" else key
        unit, a[key+"_w"], a[key+"_b"] = ub.learn.project_fit(source, x[key], dims=dims)
        if unit != (key == "early"):
            raise ValueError("Unexpected normalization contract")
    t = project(a, x)
    for key in DIMS:
        put_lr(a, key, t[key], y)
    put_lr(a, "joint", t["pair"], y)
    for tag in ("geo", "directory", "early"):
        a["train_"+tag] = t[tag]
    for j in (1, 2):
        put_lr(a, "change"+str(j), t["pair"], events(y, j))
        put_lr(a, "geo"+str(j), t["pair"][:, :2], events(y, j))
        put_lr(a, "dir"+str(j), t["directory"], events(y, j))
    for key, v in ref.fit(x["directory"], x["pages"], y).items():
        a["ref_"+key] = np.asarray(v)
    return a


def neighbours(a, z, query=False):
    distance = cdist(z["geo"], a["train_geo"], "sqeuclidean")
    for tag in (("directory", "early") if query else ("directory",)):
        distance += cdist(z[tag], a["train_"+tag], "sqeuclidean")/DIMS[tag]
    count = int(np.ceil(np.sqrt(distance.shape[1])))
    return np.argsort(distance, kind="stable")[:, :count]


def local_rate(target, ix):
    shrink = np.sqrt(ix.shape[1])
    return (target[ix].sum(axis=1)+shrink*target.mean(0))/(ix.shape[1]+shrink)


def utility(rate, penalty, j, maximum=None):
    win, loss = np.split(rate, 2, axis=1)
    if (rate.shape[1] != 8 or not np.isfinite(rate).all() or rate.min() < 0 or rate.max() > 1
            or np.any(win[:, j]) or np.any(loss[:, j])):
        raise ValueError("Invalid transition probability")
    score = win-(1+penalty)*loss
    valid = np.ones_like(score, bool)
    if maximum is not None:
        valid[:, :j] &= loss[:, :j] <= maximum[:j]
    return score, valid


def predict(a, x, j):
    from experiments.ch4 import risk_reference as ref
    if set(x) != {"length", "early", "directory", "colour", "pages"}:
        raise ValueError("Non-causal or missing input")
    z = project(a, x)
    flags = x["colour"] >= .5
    target = events(a["y"], j)
    pair = eval_lr(a, "change"+str(j), z["pair"], 8)
    near = local_rate(target, neighbours(a, z))
    query = local_rate(target, neighbours(a, z, True))
    prior = np.tile(a["y"].mean(0), (len(flags), 1))
    cap = target.mean(0)[4:]
    values = dict(Pair=utility(pair, 0, j), Risk=utility(pair, 1, j), Local=utility(near, 1, j),
                  RiskGeo=utility(eval_lr(a, "geo"+str(j), z["pair"][:, :2], 8), 1, j),
                  RiskDir=utility(eval_lr(a, "dir"+str(j), z["directory"], 8), 1, j),
                  RiskPrior=utility(np.tile(target.mean(0), (len(flags), 1)), 1, j),
                  AccJoint=(eval_lr(a, "joint", z["pair"], 4), None),
                  Cap=utility(near, 1, j, cap), Query=utility(query, 1, j, cap),
                  PriorGuard=(prior, (~flags[:, None]) | (np.arange(4) >= j)),
                  F0=(prior, None))
    for key, label in (("length", "length"), ("directory", "M1"), ("early", "semantic")):
        values[label] = (eval_lr(a, key, z[key], 4), None)
    state = {k[4:]: v for k, v in a.items() if k.startswith("ref_")}
    credit = ref.prepare(state, x["directory"], x["pages"], j)
    return values, credit, flags


def allocate(k, kv, j, batch_inputs, order, caps, seed):
    from experiments.ch4 import risk_reference as ref
    if (order.ndim != 1 or order.dtype.kind not in "iu" or not len(order)
            or len(np.unique(order)) != len(order) or order.min() < 0 or order.max() >= len(k)
            or caps.ndim != 2 or caps.shape[1] != 5 or caps.dtype.kind not in "iu"
            or (caps[:, 0] <= 0).any() or caps[:, 0].sum() != len(order)):
        raise ValueError("Invalid batch partition")
    values, credit, flags = batch_inputs
    out = {name: [] for name in NAMES}
    start = 0
    for n, request, total, peak, mem in caps.tolist():
        ids = order[start:start+n]
        perm = np.random.default_rng(seed+start).permutation(n)
        ix = ids[perm]
        inv = np.argsort(perm)
        widths = k[ix, j]
        if (request, total, peak, mem) != (widths.sum(), widths.sum(), widths.max(), kv[ix, j].max()):
            raise ValueError("Reference mismatch")
        cost = np.where(kv[ix] <= mem, k[ix], peak+1)
        out["fixed"].append(np.full(n, j))
        out["TQRA"].append(ref.route(k[ids], kv[ids], credit[ids], j, perm))
        out["logK"].append(r.dp.optimize(cost, np.log(k[ix]), total, peak)[inv])
        for tag in ("GUARD", "WEIGHT"):
            out[tag].append(floor.route(k[ids], kv[ids], flags[ids], j, perm, tag))
        for tag, (score, allow) in values.items():
            matrix = cost if allow is None else np.where(allow[ix], cost, peak+1)
            out[tag].append(r.dp.optimize(matrix, score[ix], total, peak)[inv])
        start += n
    return {name: np.concatenate(v).astype(np.int8) for name, v in out.items()}
