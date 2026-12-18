"""Dev-only sensitivity to alternative image orders, with no refitting.

Each seed selects one stored score slice and one shuffled order. With repeated
LR scores, only the tie order and batch composition vary.
"""
from collections import defaultdict

import numpy as np

from experiments.ch4 import budget_dp as dp, directory_experiment as dx


MODELS = ("B7", "B8", "B9", "M1", "M2", "M3", "M4")
LAYOUTS = ("mixed", "within_source")


def _order(rows, seed):
    images = defaultdict(list)
    for i, r in enumerate(rows):
        images[r["image"]].append(i)
    blocks = list(images.values())
    for block in blocks:
        ds = rows[block[0]]["dataset"]
        if (ds not in dx.SOURCES or len(block) != (1 if ds == "TabMWP" else 2)
                or any(rows[i]["dataset"] != ds for i in block)):
            raise ValueError("Invalid image group")
    indices = np.random.default_rng(seed).permutation(len(blocks))
    return np.concatenate([blocks[i] for i in indices])


def _point(rows, k, kv, values, y, j, layout, seed):
    """Single-seed equivalent of dx.allocate. Indices refer to shuffled positions."""
    groups = dx.make_groups(rows, layout)
    parent = dx.make_groups(rows, "mixed")
    caps = {}
    for batch in parent:
        pair = int(k[batch, j].max()), kv[batch, j].max()
        caps.update(dict.fromkeys(batch, pair))
    correct = dict(fixed=int(y[:, j].sum()), **dict.fromkeys(values, 0))
    uniform = np.zeros_like(k, dtype=float)
    for g in groups:
        peak, mem = caps[g[0]]
        cap = int(k[g, j].sum())
        # Within-source subgroups retain their parent's page and memory peaks.
        costs = np.where(kv[g] > mem, peak+1, k[g])
        p = dp.uniform(costs, cap, peak)
        if (not np.allclose(p.sum(1), 1) or not np.isclose((p*k[g]).sum(), cap, rtol=0, atol=1e-8)
                or (costs[p > 0] > peak).any()):
            raise ValueError("Infeasible uniform baseline")
        uniform[g] = p
        perm = np.random.default_rng(seed+int(g[0])).permutation(len(g))
        ix = g[perm]
        for method, scores in values.items():
            choice = dp.optimize(costs[perm], scores[ix], cap, peak)
            if (k[ix, choice].sum() != cap or k[ix, choice].max() > peak
                    or kv[ix, choice].max() > mem):
                raise ValueError("Mismatched subgroup total or parent peak")
            correct[method] += int(y[ix, choice].sum())
    correct["random"] = float((uniform*y).sum())
    if max(correct.values()) > correct["oracle"]+1e-8:
        raise ValueError("Oracle bound violated")
    flexible = int(((uniform > 0).sum(1) > 1).sum())
    return correct, flexible


def run(rows, k, kv, values, y):
    """Recompute fixed caps per new batch. KV is in bytes. Random is exact in expectation."""
    if (len(rows) != 300 or len({r["image"] for r in rows}) != 180
            or any("uid" in r and not r["uid"].startswith("dev-") for r in rows)
            or any(a.shape != (300, 4) for a in (k, kv, y))
            or not np.isin(y, (0, 1)).all() or not np.isfinite(kv).all()
            or any(name not in values or values[name].shape != (len(dx.SEEDS), 300, 4)
                   for name in MODELS)):
        raise ValueError("Expected 300 dev questions with four lanes and five predictions per model")
    report = {
        layout: {
            target: dict(seeds=list(dx.SEEDS), total_k=int(k[:, j].sum()), peak_k=int(k[:, j].max()),
                         peak_kv_mib=float(kv[:, j].max()/2**20), flexible_questions=[],
                         correct={m: [] for m in ("fixed", "oracle", "random", *MODELS)})
            for j, target in enumerate(dx.pol.TARGETS, 1)}
        for layout in LAYOUTS}
    for s, seed in enumerate(dx.SEEDS):
        idx = _order(rows, seed)
        ordered = [rows[i] for i in idx]
        pages, memory, outcomes = k[idx], kv[idx], y[idx]
        scores = {m: values[m][s, idx] for m in MODELS}
        scores["oracle"] = outcomes
        for layout in LAYOUTS:
            for j, target in enumerate(dx.pol.TARGETS, 1):
                correct, flexible = _point(ordered, pages, memory, scores, outcomes, j, layout, seed)
                dest = report[layout][target]
                dest["flexible_questions"].append(flexible)
                for key, value in correct.items():
                    dest["correct"][key].append(value)
    return report
