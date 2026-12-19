"""E5 online CPU policy. The decision path uses only pre-selection descriptors.

Run python -m experiments.ch4.e5_route locally to export the frozen, inference-only
bundle. Only that bundle is needed on the worker. This module never reads an
allocation trace. Full KV residency bypasses the page-allocation interface.
"""
import hashlib
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from PIL import Image
from scipy.special import expit

from experiments.ch4 import budget_dp, core_alloc, floor_policy, risk_solver


TRAINING = "baf487ff891d9591af938a4c4b0b50d8ee06d02eacdf27718a9f36ada1846aa5"
RELEASE = "4c7ef0e2dd7f5116a9abd51e5cc481b1d8ef752b71ce541f2940092357680d3a"
SHAPES = {
    "length_w": (1, 1), "length_b": (1,), "directory_w": (11, 11), "directory_b": (11,),
    "early_w": (3584, 6), "early_b": (6,), "F0": (4,),
    **{f"early{i}": (7,) for i in range(4)},
    **{f"change{j}{i}": (14,) for j in (1, 2) for i in range(8) if i % 4 != j},
}
RISK = ("Risk", "RiskDP", "RiskPacked", "RiskGreedy")
METHODS = (*RISK, "F0", "WEIGHT", "semantic", "fixed")
RATES = (.083, .20, .30, .50)


def export(path=Path("outputs/raw/budget/e5/weights.npz")):
    """Local export. Extract coefficients by name and aggregate the F0 prior once."""
    from experiments.ch4 import robust_replay as r

    src = Path("outputs/raw/budget/fresh_v1/local/risk_weights.npz")
    model, seal = r.artifact(src)
    if seal != TRAINING or model["y"].shape != (600, 4):
        raise ValueError("Changed frozen train model")
    data = {k: model[k] for k in SHAPES if k != "F0"}
    data["F0"] = model["y"].mean(0)
    if r.signature(data) != RELEASE:
        raise ValueError("Changed model export")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    r.artifact(path, data)
    return load(path)


def load(path):
    """Check a numeric, training-row-free artifact by schema and content digest."""
    with np.load(path, allow_pickle=False) as f:
        if set(f.files) != set(SHAPES) | {"seal"} or len(f.files) != len(SHAPES)+1:
            raise ValueError("Unexpected bundle members")
        if f["seal"].item() != RELEASE:
            raise ValueError("Unknown model release")
        data = {k: f[k] for k in SHAPES}
    checksum = {}
    for k, x in data.items():
        if x.shape != SHAPES[k] or x.dtype != np.float64 or not np.isfinite(x).all():
            raise ValueError("Malformed frozen parameter")
        checksum[k] = (str(x.dtype), x.shape, hashlib.sha256(x.tobytes()).hexdigest())
        x.setflags(write=False)
    if hashlib.sha256(json.dumps(checksum, sort_keys=True).encode()).hexdigest() != RELEASE:
        raise ValueError("Different model coefficients")
    return data


def colour(image):
    """Frozen risk_policy.colour without any offline dependencies."""
    thumb = image.convert("RGB").resize((32, 32), Image.Resampling.BOX)
    codes = (np.asarray(thumb) >> 6).reshape(-1, 3) @ np.array([16, 4, 1])
    return float(np.bincount(codes, minlength=64).max()/1024)


def _int(v):
    return not isinstance(v, bool) and isinstance(v, (int, np.integer))


def costs(visual, anchors, pages):
    """Frozen aligned P=4 costs. Admission estimates, not measured PCIe traffic."""
    if not all(_int(v) and 0 < v <= 2**30 for v in (visual, anchors, pages)):
        raise ValueError("Invalid visual geometry")
    n, a, p = map(int, (visual, anchors, pages))
    if n != a+4*p:
        raise ValueError("Expected 4 visual tokens per non-anchor page")
    k = np.array([min(p, max(1, round(max(round(n*r), round(n*(.08+r))-a)/4)))
                  for r in RATES], dtype=np.int64)
    kv = (2*n+26*(a+4*k))*2048+p*6208
    return k, kv


def directory_stats(scores, k):
    """Same arithmetic as instruct_report.directory_stats, on the first group's heads."""
    s, k = np.asarray(scores, dtype=np.float64), np.asarray(k)
    if (s.ndim != 2 or s.shape[0] != 4 or s.shape[1] < 2 or not np.isfinite(s).all()
            or s.min() < 0 or (s.sum(1) <= 0).any() or k.shape != (4,)
            or k.dtype.kind not in "iu" or k.min() < 1 or k.max() > s.shape[1]
            or (k[1:] < k[:-1]).any()):
        raise ValueError("Expected four heads and four valid page counts")
    pages = s.shape[1]
    mass = s.sum(-1)
    p = s / np.maximum(mass[:, None], 1e-30)
    top = np.sort(p, axis=-1)[:, ::-1]
    entropy = -(p*np.log(np.maximum(p, 1e-30))).sum(-1) / np.log(pages)
    stats = [mass, entropy, top[:, 0]*pages, top[:, :3].sum(1)]
    stats.extend(top[:, :j].sum(1) for j in k)
    stats.extend(np.quantile(p*pages, [.5, .9, .99], axis=-1))
    return np.stack(stats, axis=1).mean(0)


def _input(x, shape):
    v = np.asarray(x, dtype=np.float64)
    if v.shape != shape or not np.isfinite(v).all():
        raise ValueError(f"Expected finite features of shape {shape}")
    return v


def _head(z, params):
    return expit(z @ params[:-1]+params[-1])


def _predict(weights, method, j, k, length, colour, directory, early):
    n = len(k)
    if method == "F0":
        return np.tile(weights["F0"], (n, 1)), None, None, None
    if method == "semantic":
        x = _input(early, (n, 3584))
        unit = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-30)
        z = unit @ weights["early_w"] + weights["early_b"]
        value = np.column_stack([_head(z, weights[f"early{i}"]) for i in range(4)])
        return value, None, None, None
    colour = _input(colour, (n,))
    if colour.min() < 0 or colour.max() > 1:
        raise ValueError("Expected thumbnail-bin fractions")
    flags = colour >= .5
    if method == "WEIGHT":
        floor = floor_policy.page_floor(k, flags, j, "WEIGHT")
        return np.log(k.astype(float))*(1+flags.astype(int))[:, None], None, None, floor
    length = _input(length, (n,))[:, None]
    directory = _input(directory, (n, 11))
    z = np.column_stack((length @ weights["length_w"]+weights["length_b"], flags,
                         directory @ weights["directory_w"]+weights["directory_b"]))
    rate = np.column_stack([np.zeros(n) if i % 4 == j else _head(z, weights[f"change{j}{i}"])
                            for i in range(8)])
    win, loss = np.split(rate, 2, axis=1)
    return win-2*loss, win, loss, None


def _packed_fallback(k, v, total, peak):
    """Audit A4's guard after timing. For these bounded values, first try a cheap bound."""
    if len(k) < 8:
        return True
    # Each Risk score lies in [-2,1], with at most 1074 fractional bits.
    if (total+1)*len(k)*(1077+(3*len(k)).bit_length()) <= 8*2**20:
        return False
    valid = k <= peak
    lo = np.where(valid, k, peak+1).min(1)
    hi = np.where(valid, k, 0).max(1)
    extra, saved = total-int(lo.sum()), int(hi.sum())-total
    t = min(extra, saved)
    ok = valid & ((k-lo[:, None] if extra <= saved else hi[:, None]-k) <= t)
    ratios = [[x.as_integer_ratio() for x in row] for row in v.tolist()]
    scale = max(b for row in ratios for _, b in row)
    span = 0
    for row, keep in zip(ratios, ok, strict=True):
        w = [x*(scale//b) for (x, b), use in zip(row, keep, strict=True) if use]
        span += max(w)-min(w)
    return (t+1)*len(k)*(span.bit_length()+2) > 8*2**20


def warmup():
    """Time a first JIT call separately from three further warm calls on synthetic data."""
    from experiments.ch4 import solver_jit

    k = np.tile([[2, 4, 5, 9], [4, 9, 13, 22]], (10, 1)).astype(np.int64)
    v = np.random.default_rng(22).normal(size=k.shape)
    args = k, v, int(k[:, 1].sum()), int(k[:, 1].max())
    ref = budget_dp.optimize(*args)
    before = len(solver_jit._frontier.signatures)
    ms = []
    for _ in range(4):
        start = perf_counter_ns()
        lane, size = solver_jit.run(*args)
        ms.append((perf_counter_ns()-start)/1e6)
        if not size or not np.array_equal(lane, ref):
            raise ValueError("Compiled DP warmup failed")
    compiled = len(solver_jit._frontier.signatures) > before
    return dict(compiled=compiled, first_ms=ms[0], warm_ms=ms[1:])


def route(weights, method, j, k, kv, *, seed=42, offset=0, length=None, colour=None,
          directory=None, early=None):
    """Choose lanes from live, unshuffled inputs. Offset counts prior requests in this layout.

    Inputs k and kv are positive integer matrices [n,4] in physical pages and bytes.
    Optional arrays are log visual tokens [n], dominant-bin fractions [n], first-group
    descriptors [n,11], or shallow multimodal features [n,3584]. No answer inputs.
    All returned arrays are in request order. 'Risk' is the compiled exact solver.
    """
    started = perf_counter_ns()
    k, kv = np.asarray(k), np.asarray(kv)
    if (method not in METHODS or not _int(j) or j not in (range(4) if method == "fixed" else (1, 2))
            or not _int(offset) or offset < 0 or not _int(seed) or seed < 0
            or k.ndim != 2 or not len(k) or k.shape[1] != 4 or k.shape != kv.shape
            or any(x.dtype.kind not in "iu" or x.min() < 1 or x.max() > 2**55
                   or (x[:, 1:] < x[:, :-1]).any() for x in (k, kv))
            or int(k.max())*len(k) > 2**31):
        raise ValueError("Invalid online batch, costs, method or reference")
    n, j = len(k), int(j)
    peak, limit, total = int(k[:, j].max()), int(kv[:, j].max()), int(k[:, j].sum())
    value = win = loss = None
    predict_ms = solve_ms = 0.
    fallback = False
    if method == "fixed":
        lanes = np.full(n, j, dtype=np.int64)
    else:
        start = perf_counter_ns()
        value, win, loss, floor = _predict(weights, method, j, k, length, colour, directory, early)
        predict_ms = (perf_counter_ns()-start)/1e6
        perm = np.random.default_rng(int(seed)+int(offset)).permutation(n)
        allowed = kv <= limit
        if floor is not None:
            allowed &= k >= floor[:, None]
        matrix = np.where(allowed, k.astype(np.int64), peak+1)
        args = matrix[perm], np.ascontiguousarray(value[perm], dtype=np.float64), total, peak
        if method == "Risk":
            from experiments.ch4 import solver_jit
        start = perf_counter_ns()
        if method == "Risk":
            lanes, size = solver_jit.run(*args)
            fallback = not bool(size)
        elif method == "RiskPacked":
            lanes = risk_solver.solve(*args)
        elif method == "RiskGreedy":
            lanes = core_alloc.solve("A4", *args)
        else:
            lanes = budget_dp.optimize(*args)
        solve_ms = (perf_counter_ns()-start)/1e6
        if method == "RiskPacked":
            fallback = _packed_fallback(*args)
        lanes = lanes[np.argsort(perm)]
        if not allowed[np.arange(n), lanes].all():
            raise ValueError("Violated admissible mask")
    used = k[np.arange(n), lanes]
    if used.sum() != total or used.max() > peak or kv[np.arange(n), lanes].max() > limit:
        raise ValueError("Online solution violates frozen resource caps")
    other_ms = (perf_counter_ns()-started)/1e6-predict_ms-solve_ms
    return dict(lanes=lanes, value=value, win=win, loss=loss, predict_ms=predict_ms,
                solve_ms=solve_ms, other_ms=other_ms, fallback=fallback)


if __name__ == "__main__":
    print("Exported frozen E5 parameters", len(export()), RELEASE)
