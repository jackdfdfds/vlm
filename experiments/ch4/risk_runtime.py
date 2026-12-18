"""Label-free CPU implementation of the frozen Risk policy on ready-to-use descriptors."""
import numpy as np

from experiments.ch4 import budget_dp, risk_policy


def valid_reference(j):
    return not isinstance(j, bool) and isinstance(j, (int, np.integer)) and j in (1, 2)


def compact(state, j):
    """One reference point. Do not retain train rows, outcomes, early states or other models."""
    if not valid_reference(j):
        raise ValueError("Reference must be 20% or 30%")
    keys = ["length_w", "length_b", "directory_w", "directory_b"]
    keys.extend("change"+str(j)+str(i) for i in range(8) if i % 4 != j)
    return {k: state[k].copy() for k in keys}


def predict(weights, j, length, colour, directory):
    """length is log visual tokens. colour is the maximum thumbnail-bin frequency."""
    n = len(length)
    if (not valid_reference(j) or n == 0 or length.shape != (n, 1) or colour.shape != (n,)
            or directory.shape != (n, 11) or not all(np.isfinite(v).all() for v in (length, colour, directory))
            or colour.min() < 0 or colour.max() > 1):
        raise ValueError("Invalid pre-decision feature batch")
    z = np.column_stack((length @ weights["length_w"]+weights["length_b"], colour >= .5,
                         directory @ weights["directory_w"]+weights["directory_b"]))
    name = "change"+str(j)
    heads = {**weights, name+str(j): np.asarray(0.), name+str(j+4): np.asarray(0.)}
    rate = risk_policy.eval_lr(heads, name, z, 8)
    return risk_policy.utility(rate, 1, j)[0]


def problem(k, kv, j):
    if (not valid_reference(j) or k.ndim != 2 or not len(k) or k.shape[1] != 4 or k.shape != kv.shape
            or k.dtype.kind not in "iu" or kv.dtype.kind not in "iu" or (k <= 0).any() or (kv <= 0).any()):
        raise ValueError("Expected four positive page and memory costs")
    if int(k.max()) >= np.iinfo(np.int64).max//len(k):
        raise ValueError("Unrepresentable physical cost")
    peak = int(k[:, j].max())
    masked = np.where(kv <= kv[:, j].max(), k.astype(np.int64), peak+1)
    return masked, int(k[:, j].sum()), peak


def choose(weights, j, length, colour, directory, k, kv, *, solver=budget_dp.optimize):
    """Input order defines deterministic DP ties. No baseline decoding, labels or source needed."""
    matrix, total, peak = problem(k, kv, j)
    if len(k) != len(length):
        raise ValueError("Costs and descriptors are not aligned")
    value = predict(weights, j, length, colour, directory)
    return solver(matrix, value, total, peak)
