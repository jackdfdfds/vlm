"""Transfer the old 300-question LR heads to train-01. Lock before joining scores."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from experiments.ch4 import budget_dp as dp, natural_probe as probe, pair_fit as fit
from experiments.ch4.budget_learn import SEEDS
from experiments.ch4.budget_pilot import ROOT, atomic_json, digest
from experiments.ch4.budget_report import _unique, question_budget
from experiments.ch4.instruct_lock import freeze
from experiments.ch4.instruct_report import directory_stats
from experiments.ch4.natural_pack import read_shard
from experiments.ch4.pair_audit import multi_hint
from experiments.ch4.pair_probe import BYTES, read_features


BASE = ROOT/"natural_v1"
OUT = Path("outputs/ch4_probe")
PACK = "ed6c42e05ed43dc983530c934537144c805bc2cb14efe24308e50d6bdd35aab1"
HEAD = "41a9343cf553d922c967ee67cae7b5e321af9fbd47249aead2462c02c07d3e43"
LOW = "b7fbf3a7b3360d0c5e81e13b1a6f1abed9927a0d9da7d4ccab3556982cefa8c0"
LANES = ("R083", "R20", "R30", "R50")
TARGETS = ("R20", "R30")


def frozen_heads(name, expected, tiers):
    path = fit.FOLDER/name
    with np.load(path, allow_pickle=False) as file:
        params = dict(file)
    if tuple(params["tiers"]) != tiers or freeze(path, params, verify_only=True) != expected:
        raise ValueError("Wrong frozen 300-question model")
    return params


def predictions(x):
    high = fit.probabilities(frozen_heads("heads.npz", HEAD, fit.TRAIN), x)
    low = fit.probabilities(frozen_heads("low_heads.npz", LOW, fit.LOW), x)
    # Never route to all_pages or F. Head coordinates follow fit.TRAIN and fit.LOW.
    return {k: np.column_stack((low[k][:, 0], v[:, 0], low[k][:, 1], v[:, 1]))
            for k, v in high.items()}


def batches(images):
    """Shift a boundary to the right if it would split a two-question image."""
    ends = [i + int(images[i] == images[i-1]) for i in range(20, len(images), 20)]
    return np.split(np.arange(len(images)), ends)


def inputs(base, *, split="train", shard=1, sha=PACK):
    if split not in ("train", "dev") or not 1 <= shard <= (6 if split == "train" else 3):
        raise ValueError("Out of scope")
    key = f"{split}-{shard:02d}"
    items = read_shard(base/f"upload/{split}/{key}.zip", sha)
    hashes, geom, images = [], [], {}
    x = dict(length=[], text=[], early=[], directory=[])
    static = probe.static_meta(sha)
    for item in items:
        path = base/"run"/key/f"{item['index']:03d}.json"
        blob = path.read_bytes()
        # Discard every generated field. Only identity and pre-selection geometry enter.
        row = {k: v for k, v in json.loads(blob, object_pairs_hook=_unique).items()
               if k in {*static, *item, "visual", "anchors", "pages"}}
        if any(row[k] != v for k, v in {**static, **item}.items()):
            raise ValueError("Wrong blinded inputs")
        n, a, p = row["visual"], row["anchors"], row["pages"]
        if images.setdefault(row["image_sha256"], (n, a, p)) != (n, a, p):
            raise ValueError("Geometry differs within image")
        widths = probe.widths(n, a, p)
        k = [widths[t] for t in LANES]
        feature = path.with_suffix(".npz")
        h, scores, text = read_features(feature, blob, row)
        x["length"].append([np.log(n)])
        x["text"].append(text)
        x["early"].append(h)
        x["directory"].append(directory_stats(scores, k))
        # Two shallow layers, 26 deep, 2048 BF16 bytes per token/layer.
        # Four INT8 directories, each with two extrema, scales and RoPE terms.
        base_bytes = (2*n+26*a)*2048 + p*6208
        geom.append([*k, base_bytes])
        hashes.append([digest(blob), digest(feature.read_bytes())])
    g = np.asarray(geom, dtype=np.int64)
    return (items, {name: np.asarray(a, dtype=float) for name, a in x.items()},
            g[:, :4], g[:, 4:] + BYTES*g[:, :4], digest(json.dumps(hashes).encode()))


def problem(k, kv, j):
    total = int(k[:, j].sum())
    peak = int(k[:, j].max())
    limit = int(kv[:, j].max())
    # dp excludes any cell costing more than peak. Mask the independent KV cap too.
    return np.where(kv > limit, peak+1, k), total, peak


def decide(k, kv, groups, values, j):
    """Accept either one common score matrix or a separate matrix for each seed."""
    n = len(k)
    if any(a.shape not in ((n, 4), (len(SEEDS), n, 4)) for a in values.values()):
        raise ValueError("Expected four scores per request, optionally per seed")
    choices = {name: np.full((len(SEEDS), n), -1, dtype=np.int8) for name in values}
    random = np.zeros((n, 4))
    for idx in groups:
        cost, cap, peak = problem(k[idx], kv[idx], j)
        random[idx] = dp.uniform(cost, cap, peak)
        for s, seed in enumerate(SEEDS):
            perm = np.random.default_rng(seed + int(idx[0])).permutation(len(idx))
            for name, scores in values.items():
                matrix = scores[s] if scores.ndim == 3 else scores
                selected = dp.optimize(cost[perm], matrix[idx[perm]], cap, peak)
                spent = cost[perm, selected]
                if spent.sum() != cap or spent.max() > peak:
                    raise ValueError("Mismatched allocation")
                choices[name][s, idx[perm]] = selected
    if any((a < 0).any() for a in choices.values()) or not np.allclose(random.sum(1), 1):
        raise ValueError("Incomplete allocation")
    return choices, random


def fallback_choices(items, high):
    """Unmatched transfer of the old 50% or full-refill rule to independent prompts."""
    hints = np.asarray([multi_hint(q["question"]) for q in items])
    # A single exploratory threshold, set before scoring, for all old LR heads.
    return dict(multi_copy=hints, **{name: v[:, 2]-v[:, 1] > .05 for name, v in high.items()})


def compare_quality(rows, choices, draws):
    results = {}
    for method, full in choices.items():
        selected = [row["results"]["all_pages" if flag else "R50"]
                    for row, flag in zip(rows, full, strict=True)]
        measured = lambda key: np.array([s[key] for s in selected])
        correct = measured("correct")
        labels = np.array([row["dataset"] for row in rows])
        out = dict(correct=int(correct.sum()), all_pages=int(sum(full)),
                   differs_from_full=int(measured("differs_from_full").sum()),
                   mean_k=float(measured("k").mean()), peak_k=int(measured("k").max()),
                   pcie_mib=float(measured("pcie_bytes").mean()/2**20),
                   kv_mib=float(measured("live_visual_kv_mb").mean()),
                   peak_kv_mib=float(measured("live_visual_kv_mb").max()),
                   by_source={ds: dict(correct=int(correct[labels == ds].sum()),
                                       all_pages=int(full[labels == ds].sum()))
                              for ds in np.unique(labels)})
        for ref in ("all_pages", "F"):
            delta = correct - np.array([row["results"][ref]["correct"] for row in rows])
            out["vs_"+ref] = dict(gain=int((delta > 0).sum()), loss=int((delta < 0).sum()),
                                  delta_pp=float(100*delta.mean()),
                                  ci_pp=np.percentile(delta[draws].mean(1)*100, [2.5, 97.5]).tolist())
        results[method] = out
    return results


def lock(verify_only=False):
    items, x, k, kv, raw = inputs(BASE)
    groups = batches([q["image_sha256"] for q in items])
    values = predictions(x)
    high = fit.probabilities(frozen_heads("heads.npz", HEAD, fit.TRAIN), x)
    fallback = fallback_choices(items, high)
    tier = np.asarray([LANES.index(question_budget(q["question"])) for q in items])
    values["adapted_rule"] = -np.abs(tier[:, None]-np.arange(4))
    arrays = dict(**values, raw=raw, pack=PACK, model=HEAD, low=LOW, seeds=SEEDS,
                  k=k, kv=kv, ends=[int(idx[-1])+1 for idx in groups])
    arrays.update({"fallback."+key: a for key, a in fallback.items()})
    points = {}
    for name in TARGETS:
        choices, random = decide(k, kv, groups, values, LANES.index(name))
        points[name] = (choices, random)
        arrays[name+".random"] = random
        arrays.update({name+"."+key: v for key, v in choices.items()})
    seal = freeze(BASE/"local/policy_01.npz", arrays, verify_only=verify_only)
    print("Allocation seal", seal, flush=True)
    return items, k, kv, groups, points, raw, seal, fallback


def boot_draws(rows):
    """Paired descriptive intervals conditional on the frozen allocations."""
    strata = defaultdict(lambda: defaultdict(list))
    for i, r in enumerate(rows):
        strata[r["dataset"]][r["image"]].append(i)
    rng = np.random.default_rng(42)
    return np.concatenate([np.asarray(list(g.values()))[
        rng.integers(len(g), size=(5000, len(g)))].reshape(5000, -1) for g in strata.values()], axis=1)


def evaluate(k, kv, groups, y, j, choices, random, sources, draws):
    n = len(k)
    oracle = np.empty(n, dtype=int)
    for idx in groups:
        cost, total, peak = problem(k[idx], kv[idx], j)
        oracle[idx] = dp.optimize(cost, y[idx], total, peak)
    methods = dict(fixed=np.full((1, n), j), **choices, oracle=oracle[None])
    weights = {m: np.eye(4)[a].mean(0) for m, a in methods.items()}
    weights["random"] = random
    outcomes = {name: (w*y).sum(1) for name, w in weights.items()}
    results = {}
    for name, w in weights.items():
        sums = outcomes[name]
        support = w > 0
        for idx in groups:
            if (not np.isclose((w[idx]*k[idx]).sum(), k[idx, j].sum())
                    or k[idx][support[idx]].max() > k[idx, j].max()
                    or kv[idx][support[idx]].max() > kv[idx, j].max()):
                raise ValueError("Unmatched realized cost")
        comparisons = {}
        for ref in ("fixed", "random", "adapted_rule", "lr_length", "lr_early"):
            delta = sums-outcomes[ref]
            comparisons[ref] = dict(delta_pp=100*delta.mean(), ci_pp=np.percentile(
                delta[draws].mean(axis=1)*100, [2.5, 97.5]).tolist(),
                batch_deltas=[float(delta[idx].sum()) for idx in groups])
        results[name] = dict(
            correct=float(sums.sum()), accuracy=float(sums.mean()),
            by_source={ds: float(sums[sources == ds].sum()) for ds in np.unique(sources)},
            tiers=w.sum(0).tolist(), comparisons=comparisons,
            peak_k=int(k[support].max()), peak_kv_mib=float(kv[support].max()/2**20),
            per_seed=[int(y[np.arange(n), a].sum()) for a in choices[name]] if name in choices else [])
    return dict(methods=results, total_k=int(k[:, j].sum()), mean_k=float(k[:, j].mean()),
                pcie_mib=k[:, j].mean()*BYTES/2**20, kv_mib=kv[:, j].mean()/2**20,
                batch_caps=[dict(total_k=int(k[i, j].sum()), peak_k=int(k[i, j].max()),
                                 peak_kv_mib=kv[i, j].max()/2**20) for i in groups])


def score(items, k, kv, groups, points, raw, seal, fallback):
    from experiments.ch4.natural_score import load
    report = json.loads((OUT/"natural_train_01.json").read_bytes(), object_pairs_hook=_unique)
    if report["evidence"] != {"train-01": dict(pack_sha256=PACK, runs_sha256=raw)}:
        raise ValueError("Scores belong to a different run")
    rows = report["records"]
    if load([1]) != (rows, report["evidence"]):
        raise ValueError("Scored records changed after joining the blinded questions")
    ids = {}
    for q, r in zip(items, rows, strict=True):
        if ids.setdefault(q["image_sha256"], len(ids)) != r["image"]:
            raise ValueError("Wrong image ordering")
    lanes = [[r["results"][t] for t in LANES] for r in rows]
    def matrix(key):
        return np.array([[l[key] for l in rr] for rr in lanes])
    if (not np.array_equal(matrix("k"), k) or not np.array_equal(matrix("pcie_bytes"), k*BYTES)
            or not np.array_equal(matrix("live_visual_kv_mb")*2**20, kv)):
        raise ValueError("Predicted costs do not match measured resources")
    y = matrix("correct")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("Nonbinary scores")
    sources = np.asarray([r["dataset"] for r in rows])
    draws = boot_draws(rows)
    protocol = dict(
        scope="Exploratory, train-01. Old 300-question LR, no new fitting. Offline batch allocation only.",
        primary="R20 lr_early vs fixed, random, lr_length and adapted_rule. R30 secondary.",
        lanes=LANES, batch_sizes=[len(b) for b in groups], tie_seeds=SEEDS,
        constraints="Exact batch K, at most fixed peak K and peak live visual KV including directory.",
        controls="Question rule minimizes absolute tier distance. Exact uniform feasible assignment expectation. "
                 "Random peak reports the maximum possible. Oracle uses outcomes.",
        uncertainty="5000 paired image draws within source conditional on allocations. Seeds only break ties.")
    protocol["fallback"] = ("Separate replay with unequal costs. Use R50 unless explicit multi-copy "
                            "or, for each separate LR, predicted P(all_pages)-P(R50) > 0.05. "
                            "Compare to all_pages and resident F separately. No equivalence claim.")
    result = dict(protocol=protocol, evidence=dict(head=HEAD, low_head=LOW, pack=PACK, runs=raw, seal=seal),
                  fallback=compare_quality(rows, fallback, draws))
    for name, (choices, random) in points.items():
        result[name] = evaluate(k, kv, groups, y, LANES.index(name), choices, random, sources, draws)
        print(name, {key: round(data["correct"], 3) for key, data in result[name]["methods"].items()})
    atomic_json(OUT/"natural_policy_01.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("lock", "score"))
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        locked = lock(verify_only=args.stage == "score")
        if args.stage == "score":
            score(*locked)
