"""E2 exact-total solver ablations. All tie choices follow budget_dp.optimize.

A1 changes only the scalar cost coordinates. A2 and A3 resolve every cell's
predecessor during the forward sweep, in absolute and compressed coordinates
respectively. A4 is the original solver with on-demand tie recovery.
"""
import numpy as np

from experiments.ch4 import budget_dp, risk_solver


a4 = risk_solver.solve
_LIMIT = 8*2**20  # A4 score history in bits, as in risk_solver.solve


def _prepare(k, value, total, peak, compress):
    options, _, total = budget_dp._problem(k, total, peak, True)
    v = np.asarray(value)
    if v.shape != (len(options), 4) or v.dtype.kind not in "iuf" or not np.isfinite(v).all():
        raise ValueError("Expected one finite real value per candidate")
    target, bases, sign = total, [0]*len(options), 1
    if compress:
        lower = [min(c for _, c in row) for row in options]
        upper = [max(c for _, c in row) for row in options]
        extra, saved = total-sum(lower), sum(upper)-total
        target, bases, sign = (extra, lower, 1) if extra <= saved else (saved, upper, -1)
    ratios = [[x.as_integer_ratio() for x in row] for row in v.tolist()]
    scale = max(b for row in ratios for _, b in row)
    rows, span = [], 0
    for row, base, ratio in zip(options, bases, ratios, strict=True):
        choices = [(j, (c-base)*sign, ratio[j][0]*(scale//ratio[j][1]))
                   for j, c in row if (c-base)*sign <= target]
        low = min(w for _, _, w in choices)
        span += max(w for _, _, w in choices)-low
        rows.append([(j, c, w-low) for j, c, w in choices])
    return rows, target, span.bit_length()+2


def a1(k, value, total, peak):
    """Compressed coordinates, scalar dictionary and first-visit paths as in A0."""
    rows, target, _ = _prepare(k, value, total, peak, True)
    # Each compressed row contains a zero-cost lane. Bound the remaining sum.
    lower = []
    remaining = 0
    for row in reversed(rows):
        lower.append(target-remaining)
        remaining += max(c for _, c, _ in row)
    best = {0: (0, ())}
    for row, low in zip(rows, reversed(lower), strict=True):
        nxt = {}
        for spent, (score, path) in best.items():
            for j, cost, weight in row:
                new = spent+cost
                if low <= new <= target:
                    old = nxt.get(new)
                    if old is None or score+weight > old[0]:
                        nxt[new] = (score+weight, path+(j,))
        best = nxt
    if target not in best:
        raise ValueError("No feasible assignment at the requested total")
    return np.asarray(best[target][1], dtype=np.int64)


def _width(n, bits):
    # Whole bytes let us retain just one predecessor byte per slot and row.
    return ((bits+2*n+7)//8)*8


def _reason(n, target, bits, eager):
    if n < 8:
        return "small_batch"
    if not eager and (target+1)*n*bits > _LIMIT:
        return "score_history"
    if eager and (target+1)*_width(n, bits) > _LIMIT:
        return "packed_word"
    if eager and (target+1)*n*8 > _LIMIT:
        return "predecessors"
    return None


def _eager(k, value, total, peak, compress):
    k = np.asarray(k)
    if k.ndim == 2 and len(k) < 8:
        return budget_dp.optimize(k, value, total, peak)
    rows, target, bits = _prepare(k, value, total, peak, compress)
    n = len(rows)
    if _reason(n, target, bits, True):
        return budget_dp.optimize(k, value, total, peak)

    # Slot order (high to low): guard, padding, feasibility, score, 2n tie bits.
    # The secondary key is the reverse lexicographic code of the FIRST path to
    # the predecessor, then the current lane. This is not the code of the best
    # path to that predecessor. The two maxima are updated independently.
    width = _width(n, bits)
    stride = width//8
    ranks = 2*n
    bonus = 1 << (bits-2+ranks)
    limit = (1 << ((target+1)*width))-1
    units = limit // ((1 << width)-1)
    guard = units << (width-1)
    rank_mask = units*((1 << ranks)-1)
    arrival_mask = rank_mask | (units*bonus)
    score_mask = limit ^ rank_mask
    state = bonus
    history = []
    for i, row in enumerate(rows):
        shift = 2*(n-i-1)
        # Each new digit occupies two previously unused bits, including in
        # unreachable slots. No tie key can carry into the score.
        best = arrival = 0
        for j, cost, weight in row:
            inc = (weight << ranks) | ((3-j) << shift)
            candidate = ((state << (cost*width)) & limit) + units*inc
            marks = ((best | guard)-candidate) & guard
            keep = marks - (marks >> (width-1))
            best = candidate ^ ((best ^ candidate) & keep)
            first = candidate & arrival_mask
            marks = ((arrival | guard)-first) & guard
            keep = marks - (marks >> (width-1))
            arrival = first ^ ((arrival ^ first) & keep)
        history.append((best >> shift).to_bytes((target+1)*stride, "little")[::stride])
        state = (best & score_mask) | (arrival & rank_mask)
    if not ((state >> (target*width)) & bonus):
        raise ValueError("No feasible assignment at the requested total")
    lanes = np.empty(n, dtype=np.int64)
    for i in range(n-1, -1, -1):
        lane = 3-(history[i][target] & 3)
        lanes[i] = lane
        target -= next(c for j, c, _ in rows[i] if j == lane)
    return lanes


def a2(k, value, total, peak):
    """Packed scores over actual costs with ordinary per-cell predecessor recovery."""
    return _eager(k, value, total, peak, False)


def a3(k, value, total, peak):
    """Packed scores over compressed costs with the same recovery as A2."""
    return _eager(k, value, total, peak, True)


def _count(rows, target):
    """Count (prefix length, cost) states on at least one exact feasible path."""
    suffix = []
    if (target+1)*(len(rows)+1) > _LIMIT:
        # Very large sparse page counts must not cause a shift by the total.
        valid = {target}
        for row in reversed(rows):
            suffix.append(valid)
            valid = {x-c for x in valid for _, c, _ in row if x >= c}
        if 0 not in valid:
            return 0
        active = {0}
        result = 1
        for row, allowed in zip(rows, reversed(suffix), strict=True):
            active = {x+c for x in active for _, c, _ in row if x+c in allowed}
            result += len(active)
        return result
    valid = 1 << target
    for row in reversed(rows):
        suffix.append(valid)
        prev = 0
        for _, c, _ in row:
            prev |= valid >> c
        valid = prev
    if not valid & 1:
        return 0
    active = result = 1
    for row, allowed in zip(rows, reversed(suffix), strict=True):
        nxt = 0
        for _, c, _ in row:
            nxt |= active << c
        active = nxt & allowed
        result += active.bit_count()
    return result


def profile(k, value, total, peak):
    """Untimed structural statistics. Unprefixed fields describe A4.

    reachable counts distinct (prefix length, expenditure) pairs lying on any
    exact path, including the initial and terminal states. A2/A3 widths include
    the eager path key and byte padding. A4 limits full score history to 8 Mbit
    (8*2**20). A2/A3 roll scores and limit each word and the predecessor table
    separately to that same number of bits. All three delegate n<8 to A0.
    """
    rows, target, bits = _prepare(k, value, total, peak, True)
    _, raw, raw_bits = _prepare(k, value, total, peak, False)
    n = len(rows)
    reason = _reason(n, target, bits, False)
    result = dict(bits=bits, target=target, fallback=reason is not None,
                  fallback_reason=reason, reachable=_count(rows, target))
    for name, width, size in (("a2", raw_bits, raw), ("a3", bits, target)):
        reason = _reason(n, size, width, True)
        result.update({name+"_target": size, name+"_bits": _width(n, width),
                       name+"_score_bits": width, name+"_fallback": reason is not None,
                       name+"_reason": reason})
    return result
