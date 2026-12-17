"""Train only on 000-029. Freeze predictions and decisions without scoring 030-299."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random

import numpy as np
import sklearn
from threadpoolctl import threadpool_limits

from experiments.ch4.budget_dp import optimize
from experiments.ch4.budget_expansion import SOURCES
from experiments.ch4.budget_learn import (
    MODELS, SEEDS, check_probs, fit_model, predict, profile, project_fit, transform,
)
from experiments.ch4.budget_pilot import ENV_KEYS, LANES, ROOT, digest
from experiments.ch4.budget_report import _unique, question_budget
from experiments.ch4.expansion_probe import SIZE, read_inputs
from experiments.ch4.expansion_report import BLOCK, TARGETS
from experiments.ch4.instruct_features import read as read_early
from experiments.ch4.instruct_probe import COUNT, LABELS, LIMIT, PROMPT, SUFFIX, validate
from experiments.ch4.instruct_report import directory_stats, native_k

PILOT = Path("outputs/ch4_probe/instruct7b.json")
PILOT_SHA = "9708d88aec82e9bc2bd039f3fd3310607fed2f1a188930f65e1706324fb0cd7f"
BLOCKS = dict(length=("length",), text=("text",), early=("early",), directory=("directory",),
              text_dir=("text", "directory"), early_dir=("early", "directory"))
POINTS = (*TARGETS, *("source_"+l for l in TARGETS))
SWEEP = ("R083", "mix01", "R20", "mix12", "R30", "mix23", "R50")
CURVES = ("lr_early", "lr_early_dir", "lr_text", "lr_length", "adapted_rule")
FIT = "development7b.npz"
DECISIONS = "decisions7b.npz"


def fingerprint(parts):
    return digest(json.dumps(parts, sort_keys=True, allow_nan=False).encode())


def numeric_hash(a):
    a = np.asarray(a)
    return fingerprint((str(a.dtype), a.shape, digest(a.tobytes())))


def pilot():
    blob = PILOT.read_bytes().replace(b"\r\n", b"\n")
    if digest(blob) != PILOT_SHA:
        raise ValueError("Need the original 7B development summary")
    return json.loads(blob, object_pairs_hook=_unique)


def input_block(folder, items, start, stop, evidence):
    """Whitelist the predictors. Response tokens are used only for integrity checks."""
    env = {k: evidence[k] for k in (*ENV_KEYS, "revision", "config", "pack_sha256")}
    meta = dict(**env, prompt=PROMPT, suffix=SUFFIX, limit=LIMIT)
    features = dict(length=[], text=[], early=[], directory=[])
    costs, hashes, archives = [], [], []
    for i in range(start, stop):
        q = items[i]
        path = folder/"instruct7b"/f"{i:03d}.json"
        blob = path.read_bytes()
        raw = json.loads(blob, object_pairs_hook=_unique)
        validate(raw, q, meta)
        order = list(LABELS)
        random.Random(i+42).shuffle(order)
        if raw["order"] != order or q["index"] != i:
            raise ValueError(f"Wrong order at {i}")
        k = native_k(raw)
        path = path.with_suffix(".npz")
        h, s = read_early(path, blob, k[-1])
        features["length"].append([np.log(raw["visual"])])
        features["text"].append(raw["text"])
        features["early"].append(h)
        features["directory"].append(directory_stats(s, k))
        costs.append(k)
        hashes.append(digest(blob))
        archives.append(digest(path.read_bytes()))
    x = {key: np.asarray(rows, dtype=float) for key, rows in features.items()}
    k = np.asarray(costs)
    if (not np.array_equal(k[::2], k[1::2]) or not np.array_equal(x["length"][::2], x["length"][1::2])
            or any(not np.isfinite(v).all() for v in x.values()) or not x["text"].any(1).all()):
        raise ValueError("Invalid features or paired geometry")
    audit = dict(raw_sha256=fingerprint(hashes), features_sha256=fingerprint(archives))
    return x, k, audit


def source_ids(folder, items):
    """Identify sources by image bytes only. No manifest, task or answer lookup."""
    names = {}
    for directory, tag in SOURCES.items():
        for path in (folder/directory).iterdir():
            if path.suffix.lower() in (".jpg", ".png"):
                names[digest(path.read_bytes())] = tag
    ids = np.asarray([names[q["image_sha256"]] for q in items])
    if (len(ids) != SIZE or not np.array_equal(ids[::2], ids[1::2])
            or any(Counter(batch) != {tag: 10 for tag in SOURCES.values()}
                   for batch in ids.reshape(-1, BLOCK))):
        raise ValueError("Need ten questions per source per batch")
    return ids[COUNT:]


def fit(x, y):
    """Fit on development only. Keep the four targets independent, including reversals."""
    if (y.shape != (COUNT, 4) or not np.isin(y, [0, 1]).all()
            or any(len(v) != COUNT for v in x.values())):
        raise ValueError("Expected the original 30 by 4 training labels and aligned features")
    parts = {n: project_fit("prefill" if n == "early" else n, a) for n, a in x.items()}
    heads, params = {}, {"prior": y.mean(0)}
    for n, (unit, w, b) in parts.items():
        params.update({n+"_unit": unit, n+"_projection": w, n+"_offset": b})
    for block, inputs in BLOCKS.items():
        proj = {n: parts[n] for n in inputs}
        a = transform(proj, x, slice(None))
        for family in MODELS:
            key = family+"_"+block
            fitted = [fit_model(family, a, y, seed) for seed in SEEDS]
            heads[key] = (proj, fitted)
            # Commit to the numerical model state, without unpickling external objects.
            if family == "lr":
                params[key+"_W"] = np.stack([np.stack([h.coef_[0] for h in m]) for m in fitted])
                params[key+"_b"] = np.stack([[h.intercept_[0] for h in m] for m in fitted])
            elif family == "mlp":
                for j in range(2):
                    params[f"{key}_W{j}"] = np.stack([m.coefs_[j] for m in fitted])
                    params[f"{key}_b{j}"] = np.stack([m.intercepts_[j] for m in fitted])
            else:
                params[key+"_ensemble"] = fingerprint([
                    [h.learning_rate, h.init_.class_prior_.tolist(), [
                        [numeric_hash(v) for v in (t.tree_.feature, t.tree_.threshold,
                                                    t.tree_.children_left, t.tree_.children_right,
                                                    t.tree_.value)] for t in h.estimators_.flat]]
                    for m in fitted for h in m])
    return heads, params


def freeze(path, arrays, *, verify_only=False):
    """Refuse to overwrite a different model, feature fingerprint or decision."""
    content = {name: numeric_hash(value) for name, value in arrays.items()}
    signature = fingerprint(content)
    if path.exists():
        with np.load(path, allow_pickle=False) as old:
            if {name: numeric_hash(old[name]) for name in old.files} != content:
                raise ValueError(f"Frozen artifact changed: {path.name}")
    elif verify_only:
        raise FileNotFoundError(f"Missing frozen artifact: {path.name}")
    else:
        tmp = path.with_suffix(".part")
        with tmp.open("wb") as out:
            np.savez_compressed(out, **arrays)
        tmp.replace(path)
    return signature


def train(folder, items, *, verify_only=False):
    saved = pilot()
    train_x, k, audit = input_block(folder, items, 0, COUNT, saved["evidence"])
    if (any(saved["evidence"][n] != v for n, v in audit.items())
            or not np.array_equal(saved["k"], k) or list(LANES) != saved["protocol"]["labels"]):
        raise ValueError("Changed development inputs")
    train_y = np.array(saved["y"])[:, :4]
    heads, params = fit(train_x, train_y)
    params.update(pilot=PILOT_SHA, seeds=SEEDS, sklearn=sklearn.__version__, numpy=np.__version__)
    signature = freeze(folder/FIT, params, verify_only=verify_only)
    print("Development parameters", signature, flush=True)
    return heads, params["prior"], signature, saved["evidence"]


def probabilities(heads, prior, x):
    n = len(x["length"])
    out = {"prior": np.broadcast_to(prior, (len(SEEDS), n, 4))}
    for key, (proj, models) in heads.items():
        z = transform(proj, x, slice(None))
        out[key] = np.stack([predict(model, z) for model in models])
    for a in out.values():
        check_probs(dict(enumerate(a)), n)
    return out


def groups(point, k, source, seed):
    """Permute tie order only, keeping the physical 30-question batches unchanged."""
    if point.startswith("curve_"):
        v = SWEEP.index(point.removeprefix("curve_"))
        # All seven points share one peak. At half-steps use the cost of
        # one question per tier within each equal-size image pair.
        j = 3
        target = k[np.arange(len(k)), (v+np.arange(len(k)) % 2)//2]
    else:
        j = LANES.index(point.removeprefix("source_"))
        target = k[:, j]
    rng = np.random.default_rng(seed)
    for batch in np.arange(len(k)).reshape(-1, BLOCK):
        peak = int(k[batch, j].max())
        order = rng.permutation(batch)
        parts = ([order[source[order] == tag] for tag in np.unique(source)]
                 if point.startswith("source_") else [order])
        for idx in parts:
            yield idx, int(target[idx].sum()), peak


def assignments(k, source, tier, pred):
    """No reference answer or observed accuracy enters this optimizer."""
    n = len(k)
    rule = -np.abs(tier[:, None]-np.arange(4))
    scores = dict(pred, adapted_rule=np.broadcast_to(rule, (len(SEEDS), n, 4)))
    decisions = {}
    for point in (*POINTS, *("curve_"+p for p in SWEEP)):
        methods = CURVES if point.startswith("curve_") else scores
        lanes = {key: np.full((len(SEEDS), n), -1, dtype=np.int8) for key in methods}
        for s, seed in enumerate(SEEDS):
            for idx, total, peak in groups(point, k, source, seed):
                cost = k[idx, :4]
                for name in methods:
                    choice = optimize(cost, scores[name][s, idx], total, peak)
                    spent = cost[np.arange(len(idx)), choice]
                    if spent.sum() != total or spent.max() > peak:
                        raise ValueError("Unmatched budget")
                    lanes[name][s, idx] = choice
        if any((a < 0).any() for a in lanes.values()):
            raise ValueError("Missing question")
        decisions[point] = lanes
    return decisions


def lock(folder, stage):
    if stage not in {"train", "lock", "score"}:
        raise ValueError("Expected train, lock or score")
    if stage == "score" and not (folder/DECISIONS).is_file():
        raise FileNotFoundError("Run lock before score")
    if stage != "train" and not (folder/FIT).is_file():
        raise FileNotFoundError("Run train before lock")
    items = read_inputs(folder/"inputs.zip")
    heads, prior, fit_id, env = train(folder, items, verify_only=stage != "train")
    if stage == "train":
        return
    x, k, audit = input_block(folder, items, COUNT, SIZE, env)
    pred = probabilities(heads, prior, x)
    source = source_ids(folder, items)
    tier = np.array([LANES.index(question_budget(q["question"])) for q in items[COUNT:]])
    choices = assignments(k, source, tier, pred)
    arrays = dict(**audit, fit_id=fit_id, source=source, tier=tier, k=k, **pred)
    for point, methods in choices.items():
        arrays.update({point+"."+name: a for name, a in methods.items()})
    signature = freeze(folder/DECISIONS, arrays, verify_only=stage == "score")
    print("Unscored predictions and assignments", signature, flush=True)
    if stage == "score":
        from experiments.ch4.instruct_holdout import evaluate
        overhead = {key: profile(models[0], proj, x, 0) for key, (proj, models) in heads.items()}
        evaluate(folder, items, choices, arrays, signature, overhead)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "lock", "score"))
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        lock(args.root/"expansion", args.stage)
