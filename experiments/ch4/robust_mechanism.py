"""S1 route accounting and same-image swaps on already sealed dev checkpoints."""
from collections import defaultdict

import numpy as np

from experiments.ch4 import robust_replay as r


MODELS = ("M1", "M3")
LENGTHS = ("<=256", "257-512", "513-768", ">=769")


def _partitions(d):
    source, task = d["source"], d["task"]
    bins = np.digitize(d["visual"], (256, 512, 768), right=True)
    return dict(
        by_source={name: np.flatnonzero(source == i) for i, name in enumerate(r.SOURCES)},
        by_task={f"{name}/{label}": np.flatnonzero((source == i) & (task == label))
                 for i, name in enumerate(r.SOURCES) for label in np.unique(task[source == i])},
        by_length={name: np.flatnonzero(bins == i) for i, name in enumerate(LENGTHS)})


def _pairs(d):
    images = defaultdict(list)
    for i, image in enumerate(d["image"]):
        images[image].append(i)
    pairs = []
    for ids in images.values():
        ds = d["source"][ids[0]]
        if len(ids) != (1 if r.SOURCES[ds] == "TabMWP" else 2):
            raise ValueError("Wrong image multiplicity")
        if len(ids) == 2:
            a, b = ids
            if any(not np.array_equal(d[key][a], d[key][b])
                   for key in ("source", "visual", "k", "kv")):
                raise ValueError("Cannot swap unmatched image budgets")
            pairs.append(ids)
    if len(pairs) != 120:
        raise ValueError("Expected 120 double-question images")
    return np.asarray(pairs).T


def _verify(d, block, seed, rate, j, config, seal):
    job = ("S1", 20, rate, "local")
    batches = r.layout(d, "S1", 20, seed)
    order = np.concatenate(batches)
    a = block["routes"]
    if (block["stamp"].item() != r.fingerprint([config, seal, job, seed])
            or not np.array_equal(block["order"], order)
            or a.shape != (len(r.METHODS), len(order)) or a.dtype.kind not in "iu"
            or (a < 0).any() or (a >= 4).any()):
        raise ValueError("Wrong S1 local checkpoint, seed order or route")
    # Checkpoints are stored in shuffled order. Restore original row positions.
    selected = {name: a[r.METHODS.index(name), np.argsort(order)] for name in MODELS}
    for ids, caps in zip(batches, block["caps"], strict=True):
        total, peak = int(d["k"][ids, j].sum()), int(d["k"][ids, j].max())
        memory = int(d["kv"][ids, j].max())
        if not np.array_equal(caps, [len(ids), total, total, peak, memory]):
            raise ValueError("Changed batch caps")
        for route in selected.values():
            k = d["k"][ids, route[ids]]
            if k.sum() != total or k.max() > peak or d["kv"][ids, route[ids]].max() > memory:
                raise ValueError("Infeasible allocation")
    return selected


def _counts(d, route, j, ids):
    lane = route[ids]
    base = d["k"][ids, j]
    k = d["k"][ids, lane]
    y0, y = d["y"][ids, j], d["y"][ids, lane]
    up, down = k > base, k < base
    diff = k-base
    return dict(n=len(ids), tiers=np.bincount(lane, minlength=4), fixed_k=base.sum(),
                selected_k=k.sum(), received_k=diff[up].sum(), released_k=-diff[down].sum(),
                net_k=diff.sum(), fixed_correct=y0.sum(), correct=y.sum(),
                up=up.sum(), down=down.sum(), unchanged=(k == base).sum(),
                up_gain=(up & (y > y0)).sum(), up_loss=(up & (y < y0)).sum(),
                down_gain=(down & (y > y0)).sum(), down_loss=(down & (y < y0)).sum(),
                down_still_correct=(down & (y == 1) & (y0 == 1)).sum(),
                down_still_wrong=(down & (y == 0) & (y0 == 0)).sum(),
                up_still_correct=(up & (y == 1) & (y0 == 1)).sum(),
                up_still_wrong=(up & (y == 0) & (y0 == 0)).sum())


def _swap(y, route, j, pairs):
    """Each pair keeps its observed unordered pair of tiers and its realized costs."""
    a, b = pairs
    tier_a, tier_b = route[a], route[b]
    actual = y[a, tier_a]+y[b, tier_b]
    swapped = y[a, tier_b]+y[b, tier_a]
    informative = actual != swapped
    different = tier_a != tier_b
    expected = (actual+swapped).sum()/2
    return dict(pairs=len(a), different_tiers=different.sum(), same_tiers=(~different).sum(),
                informative=informative.sum(), tie=(~informative).sum(),
                different_tiers_tie=(different & ~informative).sum(),
                better=(actual > swapped).sum(), worse=(actual < swapped).sum(),
                actual=actual.sum(), swapped=swapped.sum(), fixed_correct=y[pairs, j].sum(),
                random=expected, oracle=np.maximum(actual, swapped).sum(),
                delta_vs_random=actual.sum()-expected, delta_vs_swap=actual.sum()-swapped.sum())


def _average(records):
    return {k: np.mean([row[k] for row in records], axis=0).tolist() for k in records[0]}


def _summary(d, routes, j, ids):
    counts = _average([_counts(d, a, j, ids) for a in routes])
    counts["n"] = len(ids)
    counts["shares"] = [n/len(ids) for n in counts["tiers"]] if len(ids) else [None]*4
    return counts


def analyze(d, blocks, rate):
    """No prediction or optimization. Count per permutation before taking seed means."""
    if (rate not in ("20", "30") or len(blocks) != len(r.SEEDS)
            or len(d["image"]) != 300 or np.bincount(d["source"]).tolist() != [60]*5
            or d["y"].shape != (300, 4) or not np.isin(d["y"], [0, 1]).all()
            or (np.diff(d["k"], axis=1) <= 0).any()):
        raise ValueError("Expected ten full S1 dev replays at a fixed physical rate")
    j = r.REAL.index(rate)
    config, seal = r.config(), r.signature(d)
    pairs, strata = _pairs(d), _partitions(d)
    trials = [_verify(d, block, seed, rate, j, config, seal)
              for block, seed in zip(blocks, r.SEEDS, strict=True)]
    report = dict(protocol=dict(
        scene="S1", size=20, mode="local", rate=rate, tiers=list(r.REAL), seeds=list(r.SEEDS),
        accounting="Counts and page flows per run, averaged over ten orderings of the same 300 "
                   "questions. Shares use group size. Length is visual token count. Up/down compare "
                   "page count to fixed. Gain/loss mean wrong to right/right to wrong.",
        swaps="120 two-question images only. Each pair retains its actual two tiers. Compare "
              "observed vs swapped correct answers. Random is their mean, oracle their pairwise "
              "maximum. Better/worse count images. Tie includes equal tiers. No new optimization."))
    all_rows = np.arange(len(d["image"]))
    for name in MODELS:
        routes = [trial[name] for trial in trials]
        summary = _summary(d, routes, j, all_rows)
        swaps = [_swap(d["y"], a, j, pairs) for a in routes]
        item = report[name] = dict(overall=summary, same_image=_average(swaps), per_seed=[])
        for seed, a, swap in zip(r.SEEDS, routes, swaps, strict=True):
            c = _counts(d, a, j, all_rows)
            item["per_seed"].append(dict(
                seed=seed, correct=int(c["correct"]), received_k=int(c["received_k"]),
                different_tiers=int(swap["different_tiers"]), informative=int(swap["informative"]),
                actual=int(swap["actual"]), swapped=int(swap["swapped"]),
                random=float(swap["random"]), oracle=int(swap["oracle"])))
        for section, groups in strata.items():
            item[section] = {key: _summary(d, routes, j, ids) for key, ids in groups.items()}
    return report
