"""Single-thread compiled exact DP, with two-word signed scores and ordered traceback.

Numba is an E1 benchmark dependency only. JIT compilation is excluded from timing.
Reference inputs are binary64. Wider exponent ranges use the Python exact fallback.
"""
import math

import numpy as np
from numba import njit

from experiments.ch4 import budget_dp


@njit
def _frontier(k, v, total, peak):
    n = len(k)
    # Allocate only after checking dimensions and value range in the wrapper.
    low = np.empty(n, np.int64)
    high = np.empty(n, np.int64)
    min_exp, max_exp = 1025, -1100
    for i in range(n):
        lo, hi = peak+1, -1
        for j in range(4):
            c, value = k[i, j], v[i, j]
            if not math.isfinite(value) or c < 0:
                raise ValueError("Negative cost or nonfinite score")
            if c <= peak:
                lo, hi = min(lo, c), max(hi, c)
                if value != 0.:
                    _, e = math.frexp(value)
                    min_exp, max_exp = min(min_exp, e), max(max_exp, e)
        if hi < 0:
            raise ValueError("Empty row")
        low[i], high[i] = lo, hi
    extra, saved = total-low.sum(), high.sum()-total
    target = min(extra, saved)
    if target < 0:
        raise ValueError("Impossible total")
    # At most 2^11 requests; each absolute scaled score <2^(53+60).
    # Every prefix fits in signed 128 bits, with room for a sign and carry.
    if max_exp-min_exp > 60 or (target+1)*(n+48) > 64*2**20:
        return np.empty(0, np.int64), 0
    cost = np.empty((n, 4), np.int64)
    weight_hi = np.zeros((n, 4), np.int64)
    weight_lo = np.zeros((n, 4), np.uint64)
    remaining = (high-low).sum()
    for i in range(n):
        for j in range(4):
            c = k[i, j]
            if c > peak:
                cost[i, j] = target+1
                continue
            cost[i, j] = c-low[i] if extra <= saved else high[i]-c
            val = v[i, j]
            if val == 0.:
                continue
            frac, exp = math.frexp(abs(val))
            mag = np.uint64(frac*9007199254740992.)
            shift = exp-min_exp
            a = mag << np.uint64(shift)
            b = np.int64(mag >> np.uint64(64-shift)) if shift else np.int64(0)
            if val < 0.:
                a = np.uint64(0)-a
                b = -b-int(a != 0)
            weight_lo[i, j], weight_hi[i, j] = a, b
    scores = np.empty((2, target+1), np.int64)
    tails = np.empty((2, target+1), np.uint64)
    active = np.empty((2, target+1), np.int64)
    track = np.full((n, target+1), -1, np.int8)
    active[0, 0], scores[0, 0], tails[0, 0] = 0, 0, 0
    count = 1
    for i in range(n):
        prev, cur = i % 2, 1-i % 2
        remaining -= high[i]-low[i]
        minimum = max(0, target-remaining)
        size = 0
        # Visit predecessors in order of first insertion just like the dict DP.
        for ix in range(count):
            before = active[prev, ix]
            for j in range(4):
                after = before+cost[i, j]
                if after < minimum or after > target:
                    continue
                tail = tails[prev, before]+weight_lo[i, j]
                score = scores[prev, before]+weight_hi[i, j]+int(tail < tails[prev, before])
                if track[i, after] < 0:
                    active[cur, size] = after
                    size += 1
                elif (score < scores[cur, after] or
                      (score == scores[cur, after] and tail <= tails[cur, after])):
                    continue
                scores[cur, after], tails[cur, after], track[i, after] = score, tail, j
        count = size
    if not count:
        raise ValueError("Target is not reachable")
    lanes = np.empty(n, np.int64)
    spent = target
    for i in range(n-1, -1, -1):
        lane = track[i, spent]
        lanes[i] = lane
        spent -= cost[i, lane]
    # Peak live payload of numeric work buffers including returned lanes (excludes headers).
    return lanes, 16*n + 96*n + (target+1)*(48+n) + 8*n


def run(k, value, total, peak):
    k, v = np.asarray(k), np.asarray(value)
    if (k.ndim != 2 or not len(k) or k.shape[1] != 4 or k.shape != v.shape or k.dtype.kind != "i"
            or not k.dtype.isnative or v.dtype != np.float64 or len(k) > 2048
            or any(isinstance(t, bool) or not isinstance(t, (int, np.integer))
                   or t < 0 or t > 2**40 for t in (total, peak))):
        return budget_dp.optimize(k, v, total, peak), 0
    result, space = _frontier(k, v, int(total), int(peak))
    if not space:
        return budget_dp.optimize(k, v, total, peak), 0
    return result, space


def solve(k, value, total, peak):
    return run(k, value, total, peak)[0]
