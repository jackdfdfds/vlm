"""Discrete adaptation of Yan et al.'s TQRA, https://arxiv.org/abs/2612.12334v1.

We reuse the four observed K choices and frozen selector. No wireless channel,
continuous interpolation, replacement token selector or online QoS guarantee.
"""
import numpy as np

from experiments.ch4 import budget_dp, robust_replay


BETA = .4
Z = 1.6448536269514722
PROTOCOL = dict(
    reference="Yan et al., arXiv:2612.12334v1, IV-C, VI, VII-B and VII-D2. Adaptation only.",
    demand="exp(mean head entropy)/P from the first group's P non-anchor pages. "
           "Group by training 33rd and 67th percentiles, ties go right.",
    utility="Per group and tier: clip(mean - z*sample SD/sqrt(n),0,1), then prefix maximum. "
            "Groups of size below 2 use the pooled curve. This is a smoothing heuristic, "
            "not a simultaneous or cluster-adjusted confidence bound.",
    decision="Target = overall training accuracy at the fixed resource tier. Fulfillment "
             "is capped at one. Retain beta times the highest attainable minimum fulfillment. "
             "Exact total K and both reference peaks. Lexicographically maximize the number "
             "meeting the target then total capped fulfillment, using discrete DP in place "
             "of bandwidth admission and continuous residual water filling.",
    beta=BETA, z=Z)


def _tier(j):
    if type(j) is bool or not isinstance(j, (int, np.integer)) or j not in (1, 2):
        raise ValueError("Expected tier index 1 (20%) or 2 (30%)")


def _demand(directory, pages):
    x, p = np.asarray(directory), np.asarray(pages)
    if (p.ndim != 1 or not p.size or x.shape != (len(p), 11)
            or x.dtype.kind not in "iuf" or p.dtype.kind not in "iuf"
            or not np.isfinite(x).all() or not np.isfinite(p).all()
            or (p < 2).any() or (np.floor(p) != p).any()
            or x[:, 1].min() < -1e-7 or x[:, 1].max() > 1+1e-7):
        raise ValueError("Expected raw first-group descriptors and non-anchor page counts")
    # Column 1 is the across-head mean of Shannon entropies normalized by log(P).
    return np.exp((x[:, 1].astype(float).clip(0., 1.)-1.)*np.log(p.astype(float)))


def _curve(labels):
    lower = labels.mean(0)-Z*labels.std(0, ddof=1)/np.sqrt(len(labels))
    return np.maximum.accumulate(np.clip(lower, 0., 1.))


def fit(directory, pages, y):
    """Training-only calibration. All state entries can be saved with allow_pickle=False."""
    demand = _demand(directory, pages)
    labels = np.asarray(y)
    if (labels.shape != (len(demand), 4) or len(labels) < 2
            or labels.dtype.kind not in "biuf" or not np.isin(labels, [0, 1]).all()):
        raise ValueError("Expected training correctness for all four tiers")
    labels = labels.astype(float)
    edges = np.quantile(demand, [.33, .67])
    group = np.searchsorted(edges, demand, side="right")
    counts = np.bincount(group, minlength=3)
    pooled = _curve(labels)
    curve = np.stack([_curve(labels[group == g]) if n > 1 else pooled for g, n in enumerate(counts)])
    return dict(edges=edges, curve=curve, target=labels.mean(0), counts=counts)


def prepare(state, directory, pages, j):
    """Convert calibrated utility into capped target fulfillment, without answers."""
    _tier(j)
    demand = _demand(directory, pages)
    edges, curve, target = (np.asarray(state[k]) for k in ("edges", "curve", "target"))
    if (edges.shape != (2,) or curve.shape != (3, 4) or target.shape != (4,)
            or any(not np.isfinite(x).all() or x.min() < 0 or x.max() > 1 for x in (edges, curve, target))
            or edges[0] > edges[1] or (np.diff(curve, axis=1) < 0).any()):
        raise ValueError("Unexpected TQRA calibration")
    value = curve[np.searchsorted(edges, demand, side="right")]
    return np.minimum(1., value/target[j]) if target[j] > 0 else np.ones_like(value)


def _maximin(k, available, credit, total, peak):
    """Bisection over attainable credit levels, with discrete exact-sum feasibility."""
    levels = np.unique(credit[available])
    low, high = 0, len(levels)  # The reference assignment witnesses feasibility at low.
    while high-low > 1:
        i = (low+high)//2
        legal = available & (credit >= levels[i])
        costs = np.where(legal, k, peak+1)
        if legal.any(1).all() and robust_replay.reachable(costs, peak, total) == total:
            low = i
        else:
            high = i
    return levels[low]


def route(k, kv, credit, j, perm):
    """Allocate one real tier per request, applying the same tie order as the other solvers."""
    _tier(j)
    k, kv, credit, perm = map(np.asarray, (k, kv, credit, perm))
    if (k.ndim != 2 or not k.size or k.shape[1] != 4 or kv.shape != k.shape
            or any(a.dtype.kind not in "iu" or a.min() <= 0 for a in (k, kv))
            or credit.shape != k.shape or credit.dtype.kind not in "fiu"
            or not np.isfinite(credit).all() or credit.min() < 0 or credit.max() > 1
            or perm.dtype.kind not in "iu" or not np.array_equal(np.sort(perm), np.arange(len(k)))):
        raise ValueError("Malformed four-tier reference inputs")
    total, peak, mem = int(k[:, j].sum()), int(k[:, j].max()), int(kv[:, j].max())
    available = (k <= peak) & (kv <= mem)
    floor = BETA*_maximin(k, available, credit, total, peak)
    cost = np.where(available & (credit >= floor), k, peak+1)
    # Even one additional admission dominates the entire secondary sum in [0, n].
    value = (credit == 1)*(len(k)+1)+credit
    selected = budget_dp.optimize(cost[perm], value[perm], total, peak)
    return selected[np.argsort(perm)]
