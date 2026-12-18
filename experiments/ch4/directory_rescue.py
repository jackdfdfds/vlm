"""Post-hoc input controls with the same rescue target. Legacy 64-token train/dev only."""
import json

import numpy as np
from threadpoolctl import threadpool_limits

from experiments.ch4 import directory_experiment as dx, directory_heads as heads
from experiments.ch4 import natural_experiment as ex


D2 = "lr_D2_rescue"
BLOCKS = {"prior_rescue": (), "lr_length_rescue": ("length",),
          "lr_early_rescue": ("early",), D2: ("D2",), "lr_early_D2_rescue": ("early", "D2")}


def scores(train, dev, y):
    """Fit probabilities of a wrong-to-right transition, with R20 utility set to zero."""
    y = np.asarray(y)
    if y.shape != (len(train["D2"]), 4) or not np.isin(y, (0, 1)).all():
        raise ValueError("Expected four binary training labels")
    values = {}
    for key, names in BLOCKS.items():
        u = np.zeros((len(dev["D2"]), 4))
        if names:
            a, b = (np.hstack([x[n] for n in names]) for x in (train, dev))
        for low, high in heads.PAIRS:
            event = (y[:, high] > y[:, low]).astype(int)
            p = heads._expectation(a, event, b) if names else event.mean()
            u[:, 0 if low == 0 else high] = -p if low == 0 else p
        values[key] = heads._repeat(u)
    return values


def compare(choices, y, draws, frozen):
    if not np.array_equal(choices[D2], frozen):
        raise ValueError("D2 routes differ from stage 2")
    hits = {key: y[np.arange(len(y)), choices[key]] for key in BLOCKS}
    return {key: dict(correct=float(h.sum(1).mean()), per_seed=h.sum(1).tolist(),
                      vs_D2=dx.contrasts((h-hits[D2]).mean(0), *draws))
            for key, h in hits.items()}


def run(old=None):
    previous, _, (x, train_y, _, z, k), kv = dx.data()
    rows = previous["records"]
    with threadpool_limits(limits=1):
        a, b = heads._project(x, z, np.arange(len(train_y)), len(k), 1)
        values = scores(a, b, train_y)
    if old is None:
        old = json.loads((dx.OUT/"directory_heads.json").read_bytes(), object_pairs_hook=dx._unique)
    evidence = old["evidence"]
    fit = evidence["fits"]["2"]
    with np.load(ex.LOCAL/f"head_fits_2_{fit['inputs'][:12]}.npz", allow_pickle=False) as cache:
        hashes = {key: dx.numeric_hash(cache[key]) for key in cache.files if key not in ("stamp", "signature")}
        if (dx.fingerprint(hashes) != fit["predictions"] or fit["inputs"] != cache["stamp"].item()
                or not np.array_equal(values[D2], cache[D2])):
            raise ValueError("D2 predictions differ from stage 2")
    y = np.asarray([r["formatted"][:4] for r in rows], dtype=int)
    groups = dx.make_groups(rows, "mixed")
    draws = (dx.pol.boot_draws(rows), groups,
             np.random.default_rng(43).integers(len(groups), size=(5000, len(groups))))
    report = dict(protocol="Post hoc, 64-token formatted. Five rescue inputs. Intervals in pp vs D2.",
                  gain=dx.gains(values, y, k, rows), routes_seal=evidence["routes"])
    if report["gain"]["methods"][D2] != old["gain"]["methods"][D2]:
        raise ValueError("D2 metrics differ from stage 2")
    path = ex.LOCAL/"head_routes_stage2.npz"
    with np.load(path, allow_pickle=False) as archive:
        if dx.freeze(path, dict(archive), verify_only=True) != evidence["routes"]:
            raise ValueError("Changed stage 2 route archive")
        for layout in ("mixed", "within_source"):
            report[layout] = {}
            for j, target in enumerate(dx.pol.TARGETS, 1):
                choices, _ = dx.allocate(k, kv, values, rows, j, layout)
                result = compare(choices, y, draws, archive[f"{layout}.{target}.{D2}"])
                if result[D2]["per_seed"] != old[layout][target][D2]["per_seed"]:
                    raise ValueError("D2 accuracy differs from stage 2")
                report[layout][target] = result
    return report


if __name__ == "__main__":
    dx.atomic_json(ex.LOCAL/"rescue_controls.json", run())
