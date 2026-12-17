"""Four candidate page counts per question, with fold-local total and peak caps."""
import numpy as np


def _problem(k, total, peak, exact):
    k = np.asarray(k)
    if k.ndim != 2 or k.shape[0] == 0 or k.shape[1] != 4 or k.dtype.kind not in "iu" or (k < 0).any():
        raise ValueError("Expected a nonempty [questions, 4] matrix of nonnegative integer costs")
    if not all(isinstance(x, (int, np.integer)) and not isinstance(x, bool) and x >= 0
               for x in (total, peak)):
        raise ValueError("Total and peak must be nonnegative integers")
    if not isinstance(exact, (bool, np.bool_)):
        raise ValueError("Expected a boolean exact flag")
    total, peak = int(total), int(peak)
    options = [[(j, c) for j, c in enumerate(row) if c <= peak] for row in k.tolist()]
    if not all(options):
        raise ValueError("No feasible assignment under peak")

    # Keep only prefix expenditures that the remaining rows could complete.
    # Sparse states avoid allocating an array proportional to an arbitrary cap.
    bounds = []
    low = high = 0
    for row in reversed(options):
        bounds.append((total-high if exact else 0, total-low))
        low += min(c for _, c in row)
        high += max(c for _, c in row)
    if total < low or (exact and total > high):
        raise ValueError("No feasible assignment under total")
    return options, bounds[::-1], total


def optimize(k, value, total, peak, *, exact=True):
    """Maximize additive value under exact total K (or at most K if exact=False).

    Return one integer lane per input row. Ties retain the first optimum in
    traversal order. The caller can shuffle inputs and undo that permutation.
    No order-based score bonus, rounding or numerical tie tolerance is applied.
    """
    options, bounds, total = _problem(k, total, peak, exact)
    v = np.asarray(value)
    if (v.shape != (len(options), 4) or v.dtype.kind not in "iuf"
            or not np.isfinite(v).all()):
        raise ValueError("Expected one finite real value per candidate")
    # A common power-of-two denominator preserves exact sums of the input
    # binary floats, even when large positive and negative scores cancel.
    ratios = [[x.as_integer_ratio() for x in row] for row in v.tolist()]
    scale = max(d for row in ratios for _, d in row)
    best = {0: (0, ())}
    for row, (low, high), weights in zip(options, bounds, ratios):
        next_best = {}
        choices = [(j, c, weights[j][0] * (scale // weights[j][1])) for j, c in row]
        for spent, (score, path) in best.items():
            for j, c, w in choices:
                new = spent+c
                if low <= new <= high:
                    old = next_best.get(new)
                    if old is None or score+w > old[0]:
                        next_best[new] = (score+w, path+(j,))
        best = next_best
    if not best:
        raise ValueError("No feasible assignment at the requested total")
    result = best[total] if exact else max(best.values(), key=lambda x: x[0])
    return np.asarray(result[1], dtype=np.int64)


def uniform(k, total, peak):
    """Marginal probabilities [n,4] for uniform feasible exact-K assignments.

    Distinct lanes with the same cost remain distinct choices. Counts are Python
    integers. Only the final ratios are rounded to float64.
    """
    options, bounds, total = _problem(k, total, peak, True)
    prefixes = [{0: 1}]
    for row, (low, high) in zip(options, bounds):
        counts = {}
        for spent, count in prefixes[-1].items():
            for _, c in row:
                new = spent+c
                if low <= new <= high:
                    counts[new] = counts.get(new, 0) + count
        prefixes.append(counts)
    ways = prefixes[-1].get(total, 0)
    if not ways:
        raise ValueError("No feasible assignment at the requested total")

    # completions[u] counts feasible suffixes after spending u on the prefix.
    result = np.zeros((len(options), 4), dtype=np.float64)
    completions = {total: 1}
    for i in reversed(range(len(options))):
        marginal = [0]*4
        previous = {}
        for spent, prefix_count in prefixes[i].items():
            count = 0
            for j, c in options[i]:
                suffix_count = completions.get(spent+c, 0)
                marginal[j] += prefix_count * suffix_count
                count += suffix_count
            if count:
                previous[spent] = count
        result[i] = [n/ways for n in marginal]
        completions = previous
    return result
