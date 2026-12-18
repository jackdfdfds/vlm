"""Exact array baselines for four-way page allocation (E1).

B2 stores a full NumPy score table. Its traceback shares only the reference
tie-order routine risk_solver._first_reached, never the packed score updates.
B3 keeps two scalar score rows plus one byte per cell for the chosen lane.
Both use the closer cost endpoint, exact integer utilities and suffix bounds.
"""
from math import gcd

import numpy as np

from experiments.ch4 import budget_dp
from experiments.ch4.risk_solver import _first_reached


# Conservative estimate for dense working sets, not a limit on process RSS.
_MAX_BYTES = 64 << 20


def _prepare(k, value, total, peak):
    options, _, total = budget_dp._problem(k, total, peak, True)
    v = np.asarray(value)
    if v.shape != (len(options), 4) or v.dtype.kind not in "iuf" or not np.isfinite(v).all():
        raise ValueError("Expected one finite real value per candidate")
    lower = [min(c for _, c in row) for row in options]
    upper = [max(c for _, c in row) for row in options]
    extra, saved = total-sum(lower), sum(upper)-total
    target, bases, sign = (extra, lower, 1) if extra <= saved else (saved, upper, -1)
    # Binary denominators are powers of two. Any common multiplier remaining
    # after subtracting row constants can be dropped without changing ties.
    values = v.tolist()
    ratios = [[(j, (c-base)*sign, *w[j].as_integer_ratio()) for j, c in row
               if (c-base)*sign <= target] for row, base, w in zip(options, bases, values)]
    scale = max(d for row in ratios for _, _, _, d in row)
    rows, spread, span, factor = [], [], 0, 0
    for row in ratios:
        scores = [a*(scale//d) for _, _, a, d in row]
        low = min(scores)
        shifted = [(j, c, score-low) for (j, c, _, _), score in zip(row, scores)]
        rows.append(shifted)
        spread.append(max(c for _, c, _ in shifted))
        span += max(scores)-low
        if factor != 1:
            factor = gcd(factor, *(weight for _, _, weight in shifted))
    if factor > 1:
        rows = [[(j, c, w//factor) for j, c, w in row] for row in rows]
        span //= factor
    return rows, target, spread, span


def _fallback(n, target, span):
    width = target+1
    bits = span.bit_length()
    integer = 32+4*((bits+29)//30)
    full = width*(n+2)*(8 if bits <= 63 else 8+integer)
    rolling = width*(n+2*(64+integer))
    return full > _MAX_BYTES, rolling > _MAX_BYTES


def fallback(k, value, total, peak):
    """Whether B2 and B3 respectively delegate a very large dense case to B1."""
    rows, target, _, span = _prepare(k, value, total, peak)
    return _fallback(len(rows), target, span)


def object_mode(k, value, total, peak):
    """True only if B2 actually runs a NumPy object table with Python integer scores."""
    rows, target, _, span = _prepare(k, value, total, peak)
    return span.bit_length() > 63 and not _fallback(len(rows), target, span)[0]


def _trace(rows, table, target):
    lanes = np.empty(len(rows), dtype=np.int64)
    for i in range(len(rows)-1, -1, -1):
        score = int(table[i+1, target])
        prev = table[i]
        tied = {}
        for j, cost, weight in rows[i]:
            before = target-cost
            if before >= 0 and int(prev[before]) == score-weight:
                tied.setdefault(before, (j, before))
        # The dict reference compares predecessor costs in first-visit
        # order, which may differ from the order of their optimal paths.
        lanes[i], target = (next(iter(tied.values())) if len(tied) == 1
                            else _first_reached(rows, i, tied))
    return lanes


def numpy_dp(k, value, total, peak):
    """B2. Max-plus shifts on full score rows, exact even across extreme scales."""
    rows, target, spread, span = _prepare(k, value, total, peak)
    if _fallback(len(rows), target, span)[0]:
        return budget_dp.optimize(k, value, total, peak)
    # A reachable score is in [0, span]. Even if all remaining increments
    # are added to an unreachable cell its score stays strictly negative.
    # For span <= 2**63-1 the sentinel and all intermediate sums fit int64.
    dtype = np.int64 if span.bit_length() <= 63 else object
    table = np.full((len(rows)+1, target+1), -span-1, dtype=dtype)
    table[0, 0] = 0
    upper, remaining = 0, sum(spread)
    for i, (row, step) in enumerate(zip(rows, spread)):
        prev, curr = table[i], table[i+1]
        remaining -= step
        lower = max(0, target-remaining)
        for _, c, w in row:
            begin, end = max(c, lower), min(target, upper+c)+1
            if begin < end:
                src = prev[begin-c:end-c]
                dst = curr[begin:end]
                np.maximum(dst, src+w if w else src, out=dst)
        upper = min(target, upper+step)
    if table[-1, target] < 0:
        raise ValueError("No feasible assignment at the requested total")
    return _trace(rows, table, target)


def rolling_dp(k, value, total, peak):
    """B3. Rolling Python integer arrays with active states in first-visit order."""
    rows, target, spread, span = _prepare(k, value, total, peak)
    if _fallback(len(rows), target, span)[1]:
        return budget_dp.optimize(k, value, total, peak)
    best, order, choices = [0], [0], []
    remaining = sum(spread)
    for row, step in zip(rows, spread):
        remaining -= step
        lower = max(0, target-remaining)
        width = min(target+1, len(best)+step)
        curr, pending, selected = [None]*width, [], bytearray(width)
        for spent in order:
            base = best[spent]
            for j, cost, weight in row:
                new = spent+cost
                if lower <= new < width:
                    score = base+weight
                    old = curr[new]
                    if old is None:
                        pending.append(new)
                    elif score <= old:
                        continue
                    curr[new], selected[new] = score, j
        best, order = curr, pending
        choices.append(selected)
    if not order:
        raise ValueError("No feasible assignment at the requested total")
    lanes = np.empty(len(rows), dtype=np.int64)
    for i in range(len(rows)-1, -1, -1):
        lane = choices[i][target]
        lanes[i] = lane
        target -= next(c for j, c, _ in rows[i] if j == lane)
    return lanes
