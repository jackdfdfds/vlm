"""Single-pass upgrade heuristics and a price relaxation for four-tier replay."""
from heapq import heappop, heappush

import numpy as np

from experiments.ch4 import budget_dp


PROTOCOL = {
    "A3": "Start at the cheapest lane. Heap of all positive direct upgrades scored "
          "by gain. Refresh a row's upgrades after each accepted move.",
    "A4": "As A3, ranking direct upgrades by gain per extra page.",
    "A5": "Maximize value minus price times cost per row. Bisect for up to 40 "
          "iterations, keeping the best feasible side of the cost bracket. "
          "Only equality permits negative prices.",
    "tie": "Among same-cost lanes keep highest value then earliest lane. Heap "
           "ties use shuffled row then cheaper lane. Price ties use cheaper lane.",
    "exact": "If needed, protect accepted upgrades by last priority (A5 by "
             "reduced-score margin). Keep each preferred lane if suffix page "
             "counts can complete the total. Otherwise take the feasible lane "
             "of greatest value (A5 reduced score), then cheaper lane. The "
             "suffix bitsets encode only reachability, never values.",
    "slack": "Use the native at-most solution without equality repair.",
}


def _distinct(options, v):
    """Ascending cost, descending utility on ties. Never remove a cost level."""
    result = []
    for row, scores in zip(options, v, strict=True):
        by_cost = {}
        for j, cost in row:
            if cost not in by_cost or scores[j] > scores[by_cost[cost]]:
                by_cost[cost] = j
        result.append([(cost, by_cost[cost]) for cost in sorted(by_cost)])
    return result


def _greedy(rows, v, target, density):
    selected = [row[0] for row in rows]
    left = target - sum(cost for cost, _ in selected)
    priority = [0.] * len(rows)
    heap = []

    def upgrades(i):
        base, lane = selected[i]
        for cost, j in rows[i]:
            increment = cost - base
            gain = v[i][j] - v[i][lane]
            if 0 < increment <= left and gain > 0:
                score = gain/increment if density else gain
                heappush(heap, (-score, i, cost, j, lane))

    for i in range(len(rows)):
        upgrades(i)
    while heap and left:
        neg, i, cost, j, lane = heappop(heap)
        base, current = selected[i]
        if lane != current or cost - base > left:
            continue
        left -= cost - base
        selected[i] = cost, j
        priority[i] = -neg
        upgrades(i)
    return selected, priority, 0.


def _price(rows, v, target, exact):
    # Each row's demand is nonincreasing in price. With integer page gaps >= 1,
    # this finite price magnitude puts every row at its cheapest / costliest lane.
    values = np.array(v, dtype=float)
    bound = float(np.ptp(values, axis=1).max()) + 1.
    active = np.full_like(values, -np.inf)
    costs = np.zeros_like(values)
    lanes = np.zeros(values.shape, dtype=int)
    for i, row in enumerate(rows):
        for pos, (cost, j) in enumerate(row):
            active[i, pos] = values[i, j]
            costs[i, pos] = cost
            lanes[i, pos] = j
    index = np.arange(len(rows))

    def demand(price):
        choice = np.argmax(active - price*costs, axis=1)
        return int(costs[index, choice].sum()), choice

    spent, choice = demand(0.)
    price = 0.
    if spent > target or (spent < target and exact):
        low, high = (0., bound) if spent > target else (-bound, 0.)
        _, choice = demand(high)
        for _ in range(40):
            mid = (low + high) / 2
            spent, current = demand(mid)
            if spent <= target:
                high, choice = mid, current
                if spent == target:
                    break
            else:
                low = mid
        price = high
    best = active - price*costs
    top = best[index, choice]
    best[index, choice] = -np.inf
    priority = (top - best.max(axis=1)).tolist()
    selected = list(zip(costs[index, choice].astype(int).tolist(),
                        lanes[index, choice].tolist(), strict=True))
    return selected, priority, price


def _repair(rows, v, selected, priority, price, target):
    """Lock higher-priority choices first if any completion exists."""
    order = sorted(range(len(rows)), key=lambda i: -priority[i])
    suffix = [0] * (len(rows)+1)
    suffix[-1] = 1
    for pos in reversed(range(len(rows))):
        bits = suffix[pos+1]
        for cost, _ in rows[order[pos]]:
            suffix[pos] |= bits << cost
    if not (suffix[0] >> target) & 1:
        raise ValueError("No feasible assignment at the requested total")
    remaining = target
    for pos, i in enumerate(order):
        bits = suffix[pos+1]
        cost, lane = selected[i]
        if cost > remaining or not (bits >> (remaining-cost)) & 1:
            viable = ((c, j) for c, j in rows[i] if c <= remaining
                      and (bits >> (remaining-c)) & 1)
            cost, lane = max(viable, key=lambda x: v[i][x[1]] - price*x[0])
            selected[i] = cost, lane
        remaining -= cost


def solve(name, k, values, total, peak, exact=True):
    """Select one lane per row. Costs above peak mark inadmissible lanes.

    We use the same input validation and peak filtering as the DP reference.
    Utilities are finite predicted scores. This function never receives labels.
    """
    if name not in ("A3", "A4", "A5"):
        raise ValueError("Unknown allocation heuristic")
    options, _, target = budget_dp._problem(k, total, peak, exact)
    x = np.asarray(values)
    if x.shape != (len(options), 4) or x.dtype.kind not in "fiu" or not np.isfinite(x).all():
        raise ValueError("Expected a finite real score matrix of shape [requests, 4]")
    v = x.tolist()
    rows = _distinct(options, v)
    if name == "A5":
        selected, priority, price = _price(rows, v, target, exact)
    else:
        selected, priority, price = _greedy(rows, v, target, name == "A4")
    if exact and sum(c for c, _ in selected) != target:
        _repair(rows, v, selected, priority, price, target)
    spent = sum(c for c, _ in selected)
    if spent > target or (exact and spent != target):
        raise ValueError("Heuristic budget mismatch")
    return np.array([j for _, j in selected], dtype=np.int64)
