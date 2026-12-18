"""Nested, source-balanced training ablations on natural_v1. Score only after locking."""
from collections import defaultdict
from pathlib import Path

import numpy as np
import sklearn

from experiments.ch4 import budget_learn as learn, natural_policy as policy
from experiments.ch4.budget_pilot import digest
from experiments.ch4.budget_report import question_budget
from experiments.ch4.instruct_lock import BLOCKS, fingerprint, numeric_hash
from experiments.ch4.natural_score import SOURCES


SIZES = (100, 200, 400, 600)
SEMANTIC = (2, 6, 12, 32, 64)
DIRECTORY = (1, 3, 6, 11)
WIDTHS = dict(length=1, early=3584, text=3584, directory=11)


def cohorts(rows, split):
    """Every source document has exactly one image in the frozen release."""
    expected = {"train": 600, "dev": 300}[split]
    groups = defaultdict(lambda: defaultdict(list))
    images, pixels = {}, {}
    for i, r in enumerate(rows):
        ds, group = r["dataset"], str(r["group_id"])
        image, pixel = r["image_sha256"], r["pixel_sha256"]
        if (r["split"] != split or r["uid"] != f"{split}-{i//100+1:02d}-{i%100:03d}"
                or not r["group_id"] or not image or not pixel
                or images.setdefault(image, (ds, group, pixel)) != (ds, group, pixel)
                or pixels.setdefault(pixel, image) != image):
            raise ValueError("Changed split, order, image, pixels or document")
        groups[ds][group].append(i)
    if (len(rows) != expected or set(groups) != set(SOURCES)
            or len(images) != sum(map(len, groups.values()))):
        raise ValueError("Missing source or duplicate document")
    strata = {}
    for ds, by_group in groups.items():
        width = 1 if ds == "TabMWP" else 2
        if (len(by_group)*width*len(SOURCES) != expected
                or any(len(v) != width or v[-1]-v[0] != width-1 for v in by_group.values())):
            raise ValueError("Split image or unbalanced source")
        strata[ds] = np.array(list(by_group.values()))
    identities = dict(images=sorted(images), pixels=sorted(pixels),
                      documents=sorted(fingerprint([ds, g]) for ds in groups for g in groups[ds]))
    return strata, identities


def subsets(strata, seed):
    """Keep the same nested sample for every modality. Full-size LR varies only by DP ties."""
    rng = np.random.default_rng(seed)
    shuffled = [rng.permutation(strata[ds]) for ds in SOURCES]
    return {n: np.sort(np.concatenate([a[:n//len(SOURCES)//a.shape[1]].ravel()
                                      for a in shuffled])) for n in SIZES}


def specifications():
    """Vary one width at a time. Equal total width: 12 semantic versus 6 + 6."""
    specs = {}

    def add(block, *, n=600, family="lr", semantic=6, directory=6, suffix=""):
        dims = {key: {"length": 1, "directory": directory}.get(key, semantic) for key in BLOCKS[block]}
        specs[family+"_"+block+suffix] = dict(n=n, family=family, dims=dims,
                                               head_inputs=sum(dims.values()))

    for block, keys in BLOCKS.items():
        for n in SIZES[:-1]:
            add(block, n=n, suffix=f"_n{n}")
        for family in learn.MODELS:
            add(block, family=family)
        if "early" in keys or "text" in keys:
            for d in SEMANTIC:
                if d != 6:
                    add(block, semantic=d, suffix=f"_d{d}")
        if "directory" in keys:
            for d in DIRECTORY:
                if d != 6:
                    add(block, directory=d, suffix=f"_dir{d}")
    return specs


def project(train_x, eval_x, indices, widths, *, parts=None):
    """Compute all prefixes from one train-only decomposition per feature source."""
    train, dev = {}, {}
    for key, d in widths.items():
        part = learn.project_fit("prefill" if key == "early" else key, train_x[key][indices], dims=d)
        if parts is not None:
            parts[key] = part
        train[key] = learn.transform({key: part}, train_x, indices)
        dev[key] = learn.transform({key: part}, eval_x, slice(None))
        if train[key].shape[1] != d:
            raise ValueError("Insufficient principal components")
    return train, dev


def predictions(train_x, train_y, eval_x, samples, *, profiles=None):
    specs = specifications()
    results = {key: np.empty((len(learn.SEEDS), len(eval_x["early"]), 4)) for key in specs}
    for n in SIZES:
        models = {k: v for k, v in specs.items() if v["n"] == n}
        widths = {k: max(v["dims"].get(k, 0) for v in models.values()) for k in WIDTHS
                  if any(k in v["dims"] for v in models.values())}
        for s, seed in enumerate(learn.SEEDS):
            rows = samples[n][s]
            reuse = n == 600 and s > 0
            if not reuse:
                parts = {}
                train, dev = project(train_x, eval_x, rows, widths, parts=parts)
            for key, spec in models.items():
                if reuse and spec["family"] == "lr":
                    results[key][s] = results[key][0]
                    continue
                a, b = (np.hstack([data[k][:, :d] for k, d in spec["dims"].items()])
                        for data in (train, dev))
                model = learn.fit_model(spec["family"], a, train_y[rows], seed)
                results[key][s] = learn.predict(model, b)
                if profiles is not None and s == 0:
                    projection = {}
                    for feature, dim in spec["dims"].items():
                        unit, w, bias = parts[feature]
                        projection[feature] = (unit, w[:, :dim].copy(), bias[:dim].copy())
                    profiles[key] = learn.profile(model, projection, eval_x, 0)
    for values in results.values():
        learn.check_probs(dict(enumerate(values)), len(eval_x["early"]))
    return results


def fit_and_lock(train_x, train_y, train_meta, eval_x, items, k, kv, *, profiles=None):
    """Produce instruct_lock.freeze arrays. Optional CPU timings go outside the seal."""
    strata, identities = cohorts(train_meta, "train")
    images = [q["image_sha256"] for q in items]
    if (len(items) != 300 or len(set(images)) != 180 or set(images).intersection(identities["images"])
            or any(set(q) != {"index", "image_sha256", "question"} or q["index"] != i % 100
                   for i, q in enumerate(items))):
        raise ValueError("Expected three disjoint blind development shards")
    for features, size in ((train_x, 600), (eval_x, 300)):
        if set(features) != set(WIDTHS) or any(
                features[key].shape != (size, d) or not np.isfinite(features[key]).all()
                for key, d in WIDTHS.items()):
            raise ValueError("Unexpected features or lengths")
    if (train_y.shape != (600, 4) or not np.isin(train_y, [0, 1]).all()
            or any(a.shape != (300, 4) or a.dtype.kind not in "iu" or (a <= 0).any()
                   for a in (k, kv))):
        raise ValueError("Expected four independent targets and four integer costs")
    samples = [subsets(strata, seed) for seed in learn.SEEDS]
    indices = {n: np.stack([s[n] for s in samples]) for n in SIZES}
    values = predictions(train_x, train_y, eval_x, indices, profiles=profiles)
    groups = policy.batches(images)
    arrays = dict(k=k, kv=kv, images=images, seeds=learn.SEEDS, numpy=np.__version__,
                  sklearn=sklearn.__version__, code=digest(Path(__file__).read_bytes().replace(b"\r\n", b"\n")),
                  labels=numeric_hash(train_y), questions=fingerprint(items),
                  features=fingerprint([{key: numeric_hash(a) for key, a in x.items()}
                                        for x in (train_x, eval_x)]))
    arrays.update({"train."+key: a for key, a in identities.items()})
    arrays.update({f"subset.{n}": a for n, a in indices.items()})
    arrays.update({"p."+key: a for key, a in values.items()})
    tier = np.array([policy.LANES.index(question_budget(q["question"])) for q in items])
    values["adapted_rule"] = -np.abs(tier[:, None]-np.arange(4))
    for target in policy.TARGETS:
        choices, random = policy.decide(k, kv, groups, values, policy.LANES.index(target))
        arrays[target+".random"] = random
        arrays.update({target+"."+key: a for key, a in choices.items()})
    return {name: np.asarray(v) for name, v in arrays.items()}


def check_dev(arrays, rows):
    """Use reference metadata only to validate isolation and to stratify reporting."""
    _, identities = cohorts(rows, "dev")
    if (any(set(arrays["train."+key]).intersection(ids) for key, ids in identities.items())
            or not np.array_equal(arrays["images"], [r["image_sha256"] for r in rows])):
        raise ValueError("Split overlap or changed dev questions")

    def matrix(field):
        return np.array([[r["results"][lane][field] for lane in policy.LANES] for r in rows])

    y, cut = matrix("correct"), matrix("truncated")
    if (not np.isin(y, [0, 1]).all() or cut.dtype.kind != "b" or y[cut].any()
            or not np.array_equal(matrix("k"), arrays["k"])
            or not np.array_equal(matrix("pcie_bytes"), arrays["k"]*policy.BYTES)
            or not np.array_equal(matrix("live_visual_kv_mb")*2**20, arrays["kv"])):
        raise ValueError("Labels or measured costs do not match the locked decisions")
    return y.astype(int), cut


def comparators(name, spec):
    """Pair each variant with the corresponding main model and matched single modality."""
    family, dims = spec["family"], spec["dims"]
    block = next(k for k, keys in BLOCKS.items() if tuple(dims) == keys)
    main = family+"_"+block
    refs = {main, "lr_"+block}
    if family == "lr" and spec["n"] > 100:
        refs.add(main+"_n100")
    if len(dims) == 2:
        semantic = next(iter(dims))
        base = family+"_"+semantic
        suffix = f"_n{spec['n']}" if spec["n"] < 600 else ""
        if dims[semantic] != 6:
            suffix = f"_d{dims[semantic]}"
        refs.add(base+suffix)
        if name == main and family == "lr":
            refs.add(base+"_d12")
    return sorted(refs-{name})


def evaluate(arrays, eval_rows):
    """Evaluate locked routes. Oracle is computed separately for each grading convention."""
    y, cut = check_dev(arrays, eval_rows)
    groups = policy.batches(arrays["images"])
    sources = np.array([r["dataset"] for r in eval_rows])
    draws = policy.boot_draws([dict(dataset=r["dataset"], image=r["image_sha256"]) for r in eval_rows])
    specs = specifications()
    gain = y[:, 3]-y[:, 1]
    for name, spec in specs.items():
        p = arrays["p."+name]
        spec.update(brier=float(np.mean((p-y)**2)),
                    r50_minus_r20_mse=float(np.mean((p[:, :, 3]-p[:, :, 1]-gain)**2)))
    protocol = dict(
        scope="Natural train 600, dev 300. Exploratory validation, no holdout.",
        primary="R20 lr_early vs fixed, lr_early_dir vs lr_early. R30 and sweeps exploratory.",
        lanes=policy.LANES, seeds=learn.SEEDS, sizes=SIZES, semantic=SEMANTIC, directory=DIRECTORY,
        sampling="Equal source counts, entire images/documents, nested within seed. "
                 "At n=600 LR seeds vary only DP ties. MLP and GBT also vary model seed.",
        features="Train-only PCA, SD scaling after projection. L2-normalized question embeddings "
                 "or standardized first-group directory descriptors. Length is log visual tokens.",
        profiles="If enabled, first seed, first dev input, 5 warmups then 50 calls. CPU time "
                 "covers projection and predictor only, excluding feature extraction and DP.",
        metrics="Brier averaged over seeds, samples and four lanes. Gain MSE compares P50-P20 "
                "to y50-y20. False downgrade counts fewer pages and wrong where fixed was right.",
        constraints="Exact batch K, peak K and peak visual KV capped at the fixed target. "
                    "Rule minimizes tier distance. Random is uniform feasible expectation. "
                    "Oracle uses outcomes. Timing gains are not inferred.",
        uncertainty="5000 paired image bootstraps stratified by source, conditional on locked "
                    "allocations, averaging seed outcomes within question. No multiplicity adjustment.",
        batch_sizes=[len(g) for g in groups], zero_gain_mse=float(np.mean(gain**2)))
    result = dict(protocol=protocol, models=specs)
    k, kv = arrays["k"], arrays["kv"]
    for target in policy.TARGETS:
        j = policy.LANES.index(target)
        choices = {name: arrays[target+"."+name] for name in (*specs, "adapted_rule")}
        random = arrays[target+".random"]
        point = policy.evaluate(k, kv, groups, y, j, choices, random, sources, draws)
        result[target] = point
        scores = {name: y[np.arange(len(y)), a].mean(0) for name, a in choices.items()}
        for name, a in choices.items():
            entry = point["methods"][name]
            idx = (np.arange(len(y)), a)
            down = k[idx] < k[:, j]
            lost = down & (y[idx] < y[:, j])
            entry.update(truncated_rate=float(cut[idx].mean()), downgraded=float(down.mean(0).sum()),
                         false_downgrade_rate=float(lost.mean()),
                         error_given_downgrade=float(lost.sum()/down.sum()) if down.any() else None)
            if name not in specs:
                continue
            for ref in comparators(name, specs[name]):
                if ref not in entry["comparisons"]:
                    delta = scores[name]-scores[ref]
                    entry["comparisons"][ref] = dict(
                        delta_pp=float(100*delta.mean()),
                        ci_pp=np.percentile(delta[draws].mean(1)*100, [2.5, 97.5]).tolist(),
                        batch_deltas=[float(delta[g].sum()) for g in groups])
    return result
