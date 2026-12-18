"""Exact page allocation using packed integer scores and lazy recovery of DP ties.

The frozen evaluator continues to use budget_dp.optimize. This independent solver
preserves its chosen lanes, including ties. No reordering, rounding or retraining.
"""
import numpy as np

from experiments.ch4 import budget_dp


def _first_reached(rows, stop, ties):
    """Recover dict insertion order among equally good predecessor expenditures.

    A prefix cost was inserted at its *first* visit, regardless of the value then
    stored there. Its winning path may have arrived later. By induction over rows,
    cost insertion order equals the order of earliest lane strings in a depth-first
    traversal. Only strings leading to a tied cost are needed. Each can complete
    the exact total, so none was removed by the reference solver's prefix bounds.
    """
    valid = sum(1 << c for c in ties)
    suffix = []
    for i in range(stop-1, -1, -1):
        suffix.append(valid)
        previous = 0
        for _, cost, _ in rows[i]:
            previous |= valid >> cost
        valid = previous
    spent = 0
    for i, mask in enumerate(reversed(suffix)):
        for _, cost, _ in rows[i]:
            if (mask >> (spent+cost)) & 1:
                spent += cost
                break
    return ties[spent]


def _pack(rows, target, bits):
    """One slot per expenditure, least significant slot first.

    All shifts are nonnegative multiples of the slot width. A valid score starts
    with a bonus larger than the sum of all row ranges. Empty slots can thus
    receive the same row increments without ever beating a feasible path. Every
    score stays strictly below the top bit, reserved for lane-wise comparison.
    """
    bonus = 1 << (bits-2)
    limit = (1 << ((target+1)*bits))-1
    units = limit // ((1 << bits)-1)
    guard = units << (bits-1)
    state = bonus  # Only zero expenditure is initially feasible.
    history = []
    for row in rows:
        history.append(state)
        _, cost, weight = row[0]
        best = ((state << (cost*bits)) & limit) + units*weight
        for _, cost, weight in row[1:]:
            candidate = ((state << (cost*bits)) & limit) + units*weight
            # No borrow across slots. A surviving guard selects the previous max.
            marks = ((best | guard)-candidate) & guard
            keep = marks - (marks >> (bits-1))
            best = candidate ^ ((best ^ candidate) & keep)
        state = best
    score = state >> (target*bits)
    if score < bonus:
        raise ValueError("No feasible assignment at the requested total")
    return history, score


def _recover(rows, history, score, target, bits):
    mask = (1 << bits)-1
    lanes = np.empty(len(rows), dtype=np.int64)
    for i in range(len(rows)-1, -1, -1):
        tied = {}
        for j, cost, weight in rows[i]:
            before = target-cost
            if before >= 0 and ((history[i] >> (before*bits)) & mask) == score-weight:
                # Same predecessor and same value: keep the first lane.
                tied.setdefault(before, (j, before, score-weight))
        chosen = next(iter(tied.values())) if len(tied) == 1 else _first_reached(rows, i, tied)
        lanes[i], target, score = chosen
    return lanes


def solve(k, value, total, peak):
    """Same exact-total contract as budget_dp.optimize, including binary float sums."""
    k = np.asarray(k)
    if k.ndim == 2 and len(k) < 8:
        return budget_dp.optimize(k, value, total, peak)
    options, _, total = budget_dp._problem(k, total, peak, True)
    v = np.asarray(value)
    if v.shape != (len(options), 4) or v.dtype.kind not in "iuf" or not np.isfinite(v).all():
        raise ValueError("Expected one finite real value per candidate")

    # Measure extra pages from all-minimum, or pages saved from all-maximum.
    # Both offsets are bijections on prefix sums and keep the input lane order.
    lower = [min(c for _, c in row) for row in options]
    upper = [max(c for _, c in row) for row in options]
    extra, saved = total-sum(lower), sum(upper)-total
    target, bases, sign = (extra, lower, 1) if extra <= saved else (saved, upper, -1)
    ratios = [[x.as_integer_ratio() for x in row] for row in v.tolist()]
    scale = max(b for row in ratios for _, b in row)
    rows = []
    span = 0
    for row, base, ratio in zip(options, bases, ratios, strict=True):
        choices = [(j, (c-base)*sign, ratio[j][0]*(scale//ratio[j][1]))
                   for j, c in row if (c-base)*sign <= target]
        low = min(w for _, _, w in choices)
        span += max(w for _, _, w in choices)-low
        rows.append([(j, cost, w-low) for j, cost, w in choices])
    bits = span.bit_length()+2
    # Avoid giant dense words on sparse costs, extreme floats or very long batches.
    if (target+1)*bits*len(rows) > 8*2**20:
        return budget_dp.optimize(k, value, total, peak)
    history, score = _pack(rows, target, bits)
    return _recover(rows, history, score, target, bits)
