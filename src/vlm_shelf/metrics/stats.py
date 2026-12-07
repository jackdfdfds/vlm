"""Statistical inference utilities required by Experiment Manual Section 2.2.

Provides session-level 95% bootstrap confidence intervals, two-sided paired bootstrap
significance tests, and exact two-sided McNemar tests on binary paired outcomes.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def bootstrap_ci_95(
    values: Sequence[float],
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Compute mean and percentile 95% bootstrap CI `(lo, hi, half_width)` over sessions."""
    arr = np.asarray([float(v) for v in values if not math.isnan(float(v))], dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return {"mean": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"), "half_width": float("nan"), "n": 0}
    mean = float(arr.mean())
    if n == 1:
        return {"mean": mean, "ci_lo": mean, "ci_hi": mean, "half_width": 0.0, "n": 1}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_means = arr[idx].mean(axis=1)
    lo = float(np.percentile(boot_means, 2.5))
    hi = float(np.percentile(boot_means, 97.5))
    return {
        "mean": mean,
        "ci_lo": lo,
        "ci_hi": hi,
        "half_width": 0.5 * (hi - lo),
        "n": n,
    }


def paired_bootstrap_test(
    values_a: Sequence[float],
    values_b: Sequence[float],
    n_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Two-sided paired bootstrap test for `H0: mean(A - B) == 0` over matched sessions."""
    a = np.asarray([float(v) for v in values_a], dtype=np.float64)
    b = np.asarray([float(v) for v in values_b], dtype=np.float64)
    valid = (~np.isnan(a)) & (~np.isnan(b))
    a = a[valid]
    b = b[valid]
    n = int(a.size)
    if n == 0:
        return {"diff": float("nan"), "p_value": 1.0, "ci_lo": float("nan"), "ci_hi": float("nan"), "n": 0}
    diffs = a - b
    obs_diff = float(diffs.mean())
    if n == 1 or float(diffs.std()) == 0.0:
        p = 1.0 if abs(obs_diff) < 1e-12 else 0.0
        return {"diff": obs_diff, "p_value": p, "ci_lo": obs_diff, "ci_hi": obs_diff, "n": n}

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_diffs = diffs[idx].mean(axis=1)
    ci_lo = float(np.percentile(boot_diffs, 2.5))
    ci_hi = float(np.percentile(boot_diffs, 97.5))
    # Centered bootstrap null distribution for two-sided p-value
    centered = boot_diffs - obs_diff
    p_val = float((np.sum(np.abs(centered) >= abs(obs_diff)) + 1.0) / float(n_resamples + 1))
    return {
        "diff": obs_diff,
        "p_value": min(1.0, p_val),
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "n": n,
    }


def exact_mcnemar_test(outcomes_a: Sequence[int], outcomes_b: Sequence[int]) -> dict[str, float | int]:
    """Exact two-sided binomial McNemar test on paired binary outcomes (`1=correct, 0=wrong`)."""
    b = sum(1 for a, bb in zip(outcomes_a, outcomes_b) if int(a) == 1 and int(bb) == 0)
    c = sum(1 for a, bb in zip(outcomes_a, outcomes_b) if int(a) == 0 and int(bb) == 1)
    n = b + c
    if n == 0:
        return {"p_value": 1.0, "a_only_wins": 0, "b_only_wins": 0, "discordant": 0}
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5**n)
    return {
        "p_value": float(min(1.0, 2.0 * tail)),
        "a_only_wins": int(b),
        "b_only_wins": int(c),
        "discordant": int(n),
    }


def fmt_ci(val_pct: float, hw_pct: float) -> str:
    if math.isnan(val_pct):
        return "nan"
    return f"{val_pct:.2f} ± {hw_pct:.2f}"
