"""Export a single-request 7B LR policy calibrated on development questions only."""
from io import BytesIO
from itertools import combinations

import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits

from experiments.ch4.budget_dp import optimize
from experiments.ch4.budget_learn import SEEDS, fit_model, normalized, predict, project_fit, transform
from experiments.ch4.budget_pilot import ROOT, digest
from experiments.ch4.expansion_probe import SIZE, read_inputs
from experiments.ch4.instruct_lock import (
    COUNT, DECISIONS, FIT, PILOT_SHA, freeze, groups, input_block, pilot,
)


FIT_SHA = "6311bb9566fd0d0cf55617cd81ce346b696d4174cee7b1fbdef31517a335eac9"
DECISIONS_SHA = "ed2950a3ec883259512728da2137df46479fa69037ce9f90dce050f4d002ede3"
OUTPUT = "online7b.npz"


def locked(path, signature):
    data = path.read_bytes()
    if digest(data) != signature:
        raise ValueError(f"Changed archive: {path.name}")
    return np.load(BytesIO(data), allow_pickle=False)


def merge(archive):
    if (archive["pilot"].item() != PILOT_SHA or not archive["early_unit"].item()
            or archive["seeds"][0] != SEEDS[0]):
        raise ValueError("Expected the original normalized 7B early-state LR")
    head = archive["lr_early_W"][0].T
    w = archive["early_projection"] @ head
    b = archive["early_offset"] @ head + archive["lr_early_b"][0]
    if (w.shape != (3584, 4) or b.shape != (4,) or w.dtype != np.float64 or b.dtype != np.float64
            or not np.isfinite(w).all() or not np.isfinite(b).all()):
        raise ValueError("Invalid folded parameters")
    return w, b


def choose(p, k, price, cap):
    if not (k <= cap).any(1).all():
        raise ValueError("A request exceeds the cap even at minimum recall")
    return np.argmax(np.where(k <= cap, p-price*k, -np.inf), axis=1).astype(np.int64)


def calibrate(p, k, cap, target):
    """Select the earliest midpoint attaining the closest non-overspending page count."""
    if (p.shape != k.shape or p.ndim != 2 or p.shape[1] != 4 or not len(p)
            or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any()
            or k.dtype.kind not in "iu" or (k <= 0).any()):
        raise ValueError("Expected four probabilities and four page costs per question")
    k = k.astype(np.int64)
    # All positive intersections are <= 1 because page widths are integers.
    # Include an interval after the final intersection for minimum-cost choices.
    bounds = {0., 2.}
    for i, j in combinations(range(4), 2):
        dk = k[:, i]-k[:, j]
        use = (dk != 0) & (k[:, i] <= cap) & (k[:, j] <= cap)
        cross = (p[use, i]-p[use, j])/dk[use]
        bounds.update(cross[cross > 0].tolist())
    bounds = sorted(bounds)
    best, price = -1, None
    for a, b in zip(bounds, bounds[1:]):
        mid = (a+b)/2
        lanes = choose(p, k, mid, cap)
        spent = int(k[np.arange(len(k)), lanes].sum())
        if best < spent <= target:
            best, price = spent, mid
    if price is None:
        raise ValueError("Insufficient development budget")
    return price, best


def verify_holdout(archive, k, audit, p, price, cap):
    if (not np.array_equal(archive["k"], k) or k.shape != (SIZE-COUNT, 5)
            or any(archive[key].item() != value for key, value in audit.items())):
        raise ValueError("Changed held-out geometry or feature hashes")
    prior = archive["lr_early"][0]
    np.testing.assert_allclose(p, prior, atol=1e-11, rtol=0)
    # Reproduce the frozen offline R20 decisions separately. They share a
    # batch budget, whereas the online timing control is per request.
    saved = archive["R20.lr_early"][0]
    for ids, total, peak in groups("R20", k, archive["source"], SEEDS[0]):
        np.testing.assert_array_equal(optimize(k[ids, :4], prior[ids], total, peak), saved[ids])
    expected = choose(p, k[:, :4], price, cap)
    np.testing.assert_array_equal(expected, choose(prior, k[:, :4], price, cap))
    return expected


def run(folder):
    items = read_inputs(folder/"inputs.zip")
    dev = pilot()
    x, k, audit = input_block(folder, items, 0, COUNT, dev["evidence"])
    if (not np.array_equal(k, dev["k"]) or any(dev["evidence"][n] != h for n, h in audit.items())
            or (k[:, 1].max(), k[:, 1].sum()) != (36, 516)):
        raise ValueError("Changed development inputs or R20 budget")
    cap, target = int(k[:, 1].max()), int(k[:, 1].sum())
    with locked(folder/FIT, FIT_SHA) as archive:
        w, b = merge(archive)
    # Independent seed-0 refit for verification only. Export the pinned parameters.
    projection = {"early": project_fit("prefill", x["early"])}
    model = fit_model("lr", transform(projection, x, slice(None)), np.asarray(dev["y"])[:, :4], SEEDS[0])

    def probabilities(features):
        p = expit(normalized(features["early"], True) @ w + b)
        refit = predict(model, transform(projection, features, slice(None)))
        np.testing.assert_allclose(p, refit, atol=1e-11, rtol=0)
        return p

    price, spent = calibrate(probabilities(x), k[:, :4], cap, target)
    print("Development price", price, "pages", spent, "target", target, "peak cap", cap, flush=True)
    # Price and cap are now fixed. No private held-out references are loaded.
    x, k, audit = input_block(folder, items, COUNT, SIZE, dev["evidence"])
    with locked(folder/DECISIONS, DECISIONS_SHA) as archive:
        expected = verify_holdout(archive, k, audit, probabilities(x), price, cap)
    out = folder/OUTPUT
    freeze(out, dict(w=w, b=b, price=np.float64(price), cap=np.int64(cap), expected=expected))
    print("Timing controls", np.bincount(expected, minlength=4).tolist(),
          "pages", int(k[np.arange(len(k)), expected].sum()), flush=True)
    print(out, "sha256", digest(out.read_bytes()), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run(ROOT/"expansion")
