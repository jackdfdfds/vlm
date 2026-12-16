"""Fit a frozen page ranking rule on Dev indices 0..31, then evaluate a disjoint slice.

python -m experiments.ch4.window_predictor fit DIR --out outputs/raw/window_fit.json
python -m experiments.ch4.window_predictor evaluate DIR --fit outputs/raw/window_fit.json \
    --start 64 --count 32 --out outputs/raw/window_results.json
python -m experiments.ch4.window_predictor fit-controls DIR --out outputs/raw/temporal/control_fit.json
python -m experiments.ch4.window_predictor evaluate-controls DIR \
    --fit outputs/raw/temporal/control_fit.json --start 64 --count 32 --out outputs/raw/control_results.json

Teacher-forced coverage diagnostic only. No free generation, timing or Test data.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from experiments.ch4.temporal_replay import (
    BONUS, DRAWS, PAGE_BYTES, PERIOD, SEED, matched_update, normalize, topk,
)


VERSION = "window-ridge-v1"
FEATURES = ("current", "mean", "ema8", "trend", "peak", "raw_mean", "ema_rank",
            "reciprocal_rank", "topk_frequency", "peer_mean", "peer_ema", "peer_topk")
RIDGE = 0.01
REFS = ("EMA8", "H5", "P20")
MATCHES = {ref: (f"Window_{ref}_matched", f"{ref}_matched") for ref in REFS}
PRIMARY = "Window_minus_EMA8_matched"
METHODS = ("Window", *REFS, *(name for pair in MATCHES.values() for name in pair))
IDENTIFIERS = ("row", "paper_sha256", "image_sha256", "trace_sha256")
CONTROL_VERSION = "window-controls-v1"
TRAINED_CONTROLS = ("Current", "FutureOnly", "NoPeers")
CONTROL_REFS = (*TRAINED_CONTROLS, "PRR", *REFS, "Bonus")
CONTROL_MATCHES = {ref: (f"Window_{ref}_matched", f"{ref}_matched")
                   for ref in (*TRAINED_CONTROLS, "PRR")}
CAP_METHODS = ("Window", *CONTROL_REFS)
CONTROL_METHODS = (*CAP_METHODS, *(name for pair in CONTROL_MATCHES.values() for name in pair),
                   *(f"{name}_cap" for name in CAP_METHODS))
LOCAL_WIDTH = FEATURES.index("peer_mean")


def _unique_samples(samples, training=()):
    """No duplicate charts within a slice and no identity overlap across slices."""
    for key in IDENTIFIERS:
        ids = [r[key] for r in samples]
        if key != "paper_sha256" and len(set(ids)) != len(ids):
            raise ValueError(f"Duplicate {key} within slice")
        if set(ids).intersection(r[key] for r in training):
            raise ValueError(f"Training overlap on {key}")


def samples(folder, start, count, training=()):
    if start < 0 or count < 1 or start + count > 200:
        raise ValueError("Invalid Dev slice")
    seen = []
    for i in range(start, start + count):
        meta = json.loads((folder / f"{i}.json").read_text(encoding="utf-8-sig"))
        if (meta.get("teacher_forced") is not True or meta.get("sample_every") != 1
                or any(type(meta.get(f)) is not int for f in
                       ("row_idx", "k", "sampled_decode_steps", "full_tokens"))
                or not 0 < meta["sampled_decode_steps"] < meta["full_tokens"]
                or not isinstance(meta.get("image_id"), str) or not meta["image_id"].strip()
                or not re.fullmatch(r"[0-9a-f]{64}", meta.get("image_sha256", ""))
                or meta["row_idx"] < 0):
            raise ValueError(f"Invalid Full metadata at {i}")
        with np.load(folder / f"{i}.npz", allow_pickle=False) as data:
            trace = data["trace"]
        n, k = meta["sampled_decode_steps"], meta["k"]
        if (trace.ndim != 5 or trace.shape[:4] != (n+1, 4, 2, 8) or not 0 < k <= trace.shape[-1]
                or trace.dtype.kind != "f" or not np.isfinite(trace).all() or (trace < 0).any()
                or (trace.sum(-1, dtype=np.float64) > 1.0001).any()):
            raise ValueError(f"Invalid dense G4 trace at {i}")
        identity = dict(index=i, row=meta["row_idx"], tokens=n, k=k,
                        paper_sha256=hashlib.sha256(meta["image_id"].strip().encode()).hexdigest(),
                        image_sha256=meta["image_sha256"],
                        trace_sha256=hashlib.sha256(trace.tobytes()).hexdigest())
        seen.append(identity)
        _unique_samples(seen, training)
        yield identity, trace


def features(observations, previous, k):
    """Use exactly four observations t-15,t-10,t-5,t, in that order."""
    if len(observations) != 4:
        raise ValueError("Expected 4 observations")
    norm = normalize(observations)
    now, mean = norm[-1], norm.mean(0)
    ema = previous
    for value in norm:
        ema = 0.8 * ema + 0.2 * value
    rank = np.argsort(np.argsort(-ema, kind="stable"), kind="stable")
    fraction = topk(norm, k).mean(0)

    def peers(x):
        return (x.sum(axis=1, keepdims=True) - x) / (x.shape[1] - 1)

    x = np.stack((now, mean, ema, now - norm[0], norm.max(0), observations.mean(0),
                  rank / ema.shape[-1], 1 / (1 + rank), fraction,
                  peers(mean), peers(ema), peers(fraction)), axis=-1)
    return x, dict(EMA8=ema, H5=now + mean, P20=observations[-1])


def decisions(directory, k):
    """Full masses are not an input. Each decision uses only past and current scores."""
    ema = np.zeros_like(directory[0], dtype=np.float64)
    for t in range(PERIOD, len(directory), PERIOD):
        x, refs = features(directory[t-15:t+1:5].astype(np.float64), ema, k)
        ema = refs["EMA8"]
        yield t, x, refs


def masses(trace):
    raw = trace[:, :, 1].astype(np.float64)
    total = raw.sum((-1, -2), keepdims=True)
    valid = total > 1e-9
    return raw, np.divide(raw, total, out=np.zeros_like(raw), where=valid), valid


def _ridge(gram, rhs, n, width):
    """Fit standardized ridge and return coefficients in the original units."""
    mean, target_mean = gram[..., :width, -1] / n, rhs[..., -1] / n
    cov = gram[..., :width, :width] / n - mean[..., None] * mean[..., None, :]
    cross = rhs[..., :width] / n - mean * target_mean[..., None]
    # In original units, a ridge penalty on standardized features is diagonal
    # with the feature variances. Fold scaling into the coefficients at fit time.
    scale2 = np.diagonal(cov, axis1=-2, axis2=-1).clip(min=1e-18)
    penalty = RIDGE * scale2[..., None] * np.eye(width)
    coef = np.linalg.solve(cov + penalty, cross[..., None])[..., 0]
    intercept = target_mean - (coef * mean).sum(-1)
    # Refit on the local submatrix before padding, never zero post-fit weights.
    if width < len(FEATURES):
        coef = np.pad(coef, ((0, 0), (0, 0), (0, len(FEATURES)-width)))
    return dict(weights=coef.tolist(), intercept=intercept.tolist())


def _encode(model):
    return json.dumps(model, indent=2, allow_nan=False) + "\n"


def fit(training, controls=False):
    """Accumulate moments per (group, head) over complete window-page observations."""
    width = len(FEATURES)
    gram = np.zeros((4, 8, width+1, width+1))
    labels = ("Window", "Current", "FutureOnly") if controls else ("Window",)
    rhs = {label: np.zeros((4, 8, width+1)) for label in labels}
    charts = []
    for item, trace in training:
        _, shares, valid = masses(trace)
        windows = 0
        for t, x, _ in decisions(trace[:, :, 0], item["k"]):
            if t + PERIOD > len(trace):
                break
            if not valid[t:t+PERIOD].all():
                raise ValueError("Undefined training target in a complete service window")
            targets = {"Window": shares[t:t+PERIOD].mean(0)}
            if controls:
                targets["Current"] = shares[t]
                targets["FutureOnly"] = shares[t+1:t+PERIOD].mean(0)
            # Sufficient statistics for ridge with a separate unpenalized intercept.
            design = np.concatenate((x, np.ones_like(x[..., :1])), axis=-1)
            transposed = design.swapaxes(-1, -2)
            gram += transposed @ design
            for name, target in targets.items():
                rhs[name] += (transposed @ target[..., None])[..., 0]
            windows += 1
        charts.append(dict(item, windows=windows))
    n = int(gram[0, 0, -1, -1])
    if not n:
        raise ValueError("No complete training windows")
    model = dict(version=VERSION, features=list(FEATURES), ridge=RIDGE, examples_per_head=n,
                 **_ridge(gram, rhs["Window"], n, width), training=charts)
    if controls:
        # Keep an independently verifiable copy of the original fitted rule.
        model["window_fit_sha256"] = hashlib.sha256(_encode(model).encode()).hexdigest()
        model["control_version"] = CONTROL_VERSION
        model["controls"] = dict(Current=_ridge(gram, rhs["Current"], n, width),
                                 FutureOnly=_ridge(gram, rhs["FutureOnly"], n, width),
                                 NoPeers=_ridge(gram, rhs["Window"], n, LOCAL_WIDTH))
    return model


def load_model(path, controls=False):
    raw = path.read_bytes()
    model = json.loads(raw)
    if (model["version"] != VERSION or model["features"] != list(FEATURES)
            or model["ridge"] != RIDGE or model["examples_per_head"] <= 0
            or [r["index"] for r in model["training"]] != list(range(32))):
        raise ValueError("Unexpected frozen model or training slice")
    for r in model["training"]:
        if any(not re.fullmatch(r"[0-9a-f]{64}", r[key]) for key in IDENTIFIERS[1:]):
            raise ValueError("Invalid training fingerprint")
    _unique_samples(model["training"])
    if controls != ("controls" in model):
        raise ValueError("Wrong fit type for this command")
    if controls:
        original = {k: v for k, v in model.items()
                    if k not in ("window_fit_sha256", "control_version", "controls")}
        if (model.get("control_version") != CONTROL_VERSION
                or set(model["controls"]) != set(TRAINED_CONTROLS)
                or hashlib.sha256(_encode(original).encode()).hexdigest() != model["window_fit_sha256"]):
            raise ValueError("Inconsistent frozen controls")
    for rule in [model, *model.get("controls", {}).values()]:
        for key, shape in (("weights", (4, 8, len(FEATURES))), ("intercept", (4, 8))):
            rule[key] = np.asarray(rule[key], dtype=np.float64)
            if rule[key].shape != shape or not np.isfinite(rule[key]).all():
                raise ValueError("Bad frozen parameters")
    if controls and model["controls"]["NoPeers"]["weights"][..., LOCAL_WIDTH:].any():
        raise ValueError("NoPeers must omit all peer features")
    return model, hashlib.sha256(raw).hexdigest()


def prr_observe(state, observations):
    """PRR trend mechanism only, arXiv:2606.30389 §4.1, eqs. (2) and (3).

    Observe normalized directory scores every five steps. The initial level
    is the first such observation. Use the old level for the velocity update.
    """
    for s in normalize(observations):
        if state is None:
            state = s, np.zeros_like(s)
        else:
            level, velocity = state
            state = 0.2*s + 0.8*level, 0.2*(s - level) + 0.8*velocity
    return state


def capped_update(old, scores, k):
    """Independent per-head greedy exchanges, capped by floor(K/4) or one."""
    if old.shape != scores.shape or old.dtype != bool or not np.all(old.sum(-1) == k):
        raise ValueError("Inconsistent capacity")
    cap = min(max(1, k//4), old.shape[-1] - k)
    if cap == 0:
        return old.copy()
    # As in matched_update, keep smaller page IDs first among ties.
    keep = np.argsort(np.where(old, -scores, np.inf), kind="stable")[..., :k]
    evict = keep[..., ::-1][..., :cap]
    admit = np.argsort(np.where(old, np.inf, -scores), kind="stable")[..., :cap]
    positive = np.take_along_axis(scores, admit, -1) > np.take_along_axis(scores, evict, -1)
    new = old.copy()
    np.put_along_axis(new, evict, ~positive, axis=-1)
    np.put_along_axis(new, admit, positive, axis=-1)
    if not np.all(new.sum(-1) == k) or ((new & ~old).sum(-1) > cap).any():
        raise AssertionError("Cap or capacity violated")
    return new


def replay(trace, k, model):
    raw, shares, valid = masses(trace)
    denom = int(valid[1:].sum())
    if not denom:
        raise ValueError("No evaluable group")
    directory = trace[:, :, 0]
    controls = "controls" in model
    methods = CONTROL_METHODS if controls else METHODS
    matches = CONTROL_MATCHES if controls else MATCHES
    prr = None
    initial = topk(directory[0], k)
    active = {name: initial for name in methods}
    added, coverage, captured = defaultdict(int), defaultdict(float), defaultdict(float)

    def measure(start):
        window = slice(max(1, start), start + PERIOD)
        fraction, attention = shares[window].sum(0), raw[window].sum(0)
        for name, pages in active.items():
            coverage[name] += float(fraction[pages].sum())
            captured[name] += float(attention[pages].sum())

    measure(0)
    for t, x, scores in decisions(directory, k):
        for name, rule in {"Window": model, **model.get("controls", {})}.items():
            scores[name] = ((x * rule["weights"][:, :, None]).sum(-1)
                            + rule["intercept"][:, :, None])
        old = active
        if controls:
            prr = prr_observe(prr, directory[t-15:t+1:5].astype(np.float64))
            scores["PRR"] = prr[0] + prr[1]
            scores["Bonus"] = scores["P20"] + BONUS * old["Bonus"]
        active = {name: topk(s, k) for name, s in scores.items()}
        for ref, pair in matches.items():
            both = matched_update(np.stack([old[name] for name in pair]),
                                  np.stack([scores["Window"], scores[ref]]), k)
            active.update(zip(pair, both))
        if controls:
            for name in CAP_METHODS:
                label = name + "_cap"
                # The residency bonus is conditional on this policy's own state.
                score = scores["P20"] + BONUS * old[label] if name == "Bonus" else scores[name]
                active[label] = capped_update(old[label], score, k)
        for name in methods:
            added[name] += int((active[name] & ~old[name]).sum())
        measure(t)
    return {name: dict(added=added[name], coverage_pct=100 * coverage[name] / denom,
                       captured_mass_pct=100 * captured[name] / ((len(trace)-1) * 32))
            for name in methods}


def evaluate(folder, start, count, fit_path, controls=False):
    model, digest = load_model(fit_path, controls)
    if start < 32:
        raise ValueError("Training slice reserved")
    rows = [dict(meta, methods=replay(trace, meta["k"], model))
            for meta, trace in samples(folder, start, count, model["training"])]
    papers, idx = np.unique([row["paper_sha256"] for row in rows], return_inverse=True)
    idx = idx.reshape(-1)
    draws = np.random.default_rng(SEED).integers(0, len(papers), size=(DRAWS, len(papers)))
    weights = np.bincount(idx)[draws].sum(1)
    tokens = sum(r["tokens"] for r in rows)
    totals, contrasts = {}, {}
    for name in (CONTROL_METHODS if controls else METHODS):
        v = [row["methods"][name] for row in rows]
        added = sum(r["added"] for r in v)
        totals[name] = dict(added=added, modeled_incremental_bytes=added * PAGE_BYTES,
                            modeled_incremental_MiB_per_1000_tokens=added*PAGE_BYTES*1000/(tokens*2**20),
                            coverage_pct=float(np.mean([r["coverage_pct"] for r in v])),
                            captured_mass_pct=float(np.mean([r["captured_mass_pct"] for r in v])))
    matches = CONTROL_MATCHES if controls else MATCHES
    pairs = {f"Window_minus_{ref}_matched": pair for ref, pair in matches.items()}
    refs = CONTROL_REFS if controls else REFS
    pairs.update({f"Window_minus_{ref}": ("Window", ref) for ref in refs})
    if controls:
        pairs.update({f"Window_minus_{ref}_cap": ("Window_cap", ref+"_cap") for ref in refs})
    for name, (left, right) in pairs.items():
        comparison = {"left": left, "right": right}
        for key in ("coverage_pct", "captured_mass_pct"):
            d = np.array([r["methods"][left][key] - r["methods"][right][key] for r in rows])
            dist = np.bincount(idx, weights=d)[draws].sum(1) / weights
            wins, losses = int((d > 1e-12).sum()), int((d < -1e-12).sum())
            comparison[key] = dict(mean_diff_pp=float(d.mean()), wins=wins, losses=losses,
                                   ties=count-wins-losses, bootstrap_95_pp=(
                                       np.quantile(dist, [.025, .975]).tolist() if len(papers)>1 else None))
        if controls:
            # Unlike the token-weighted total, these paired differences average charts.
            traffic = np.array([(r["methods"][left]["added"] - r["methods"][right]["added"])
                                * PAGE_BYTES * 1000 / (r["tokens"] * 2**20) for r in rows])
            dist = np.bincount(idx, weights=traffic)[draws].sum(1) / weights
            comparison["modeled_incremental_MiB_per_1000_tokens"] = dict(
                mean_diff=float(traffic.mean()), lower=int((traffic < 0).sum()),
                higher=int((traffic > 0).sum()), equal=int((traffic == 0).sum()),
                bootstrap_95=np.quantile(dist, [.025, .975]).tolist() if len(papers)>1 else None)
        contrasts[name] = comparison
    protocol = dict(version=VERSION, fit_sha256=digest, start=start, images=count, papers=len(papers),
                    steps=tokens, bootstrap_seed=SEED, bootstrap_draws=DRAWS,
                    primary=PRIMARY + ".coverage_pct", bytes_per_head_group_page=PAGE_BYTES,
                    scope="Full teacher trajectories. All decode steps, partial tails included. "
                          "Matched pairs use identical per-head swap counts, an offline control. "
                          "Modeled new KV only. No answer, compute or throughput claims.")
    if controls:
        protocol.update(
            version=CONTROL_VERSION, window_fit_sha256=model["window_fit_sha256"],
            primary="Window_minus_Current_matched.coverage_pct",
            targets="Same complete windows. Current uses t, FutureOnly uses t+1..t+19. "
                    "Window and NoPeers use t..t+19. NoPeers refits without peer features.",
            prr="PRR trend adaptation only, initialized at step 5 with zero velocity. "
                "Observe normalized page scores every 5 steps. alpha=beta=0.2, gamma=1.",
            cap="Independent resident sets. At most max(1, floor(K/4)) positive exchanges "
                "per head at each refresh. Equal ceilings do not imply equal bytes.",
            resident_bonus=BONUS,
            aggregation="Coverage, captured mass and paired differences average charts. "
                        "Traffic totals pool tokens. Intervals are unadjusted paper bootstrap.")
    return dict(protocol=protocol, totals=totals, comparisons=contrasts, records=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("fit", "evaluate", "fit-controls", "evaluate-controls"):
        cmd = commands.add_parser(command)
        cmd.add_argument("folder", type=Path)
        cmd.add_argument("--out", type=Path, required=True)
        if command.startswith("evaluate"):
            cmd.add_argument("--fit", type=Path, required=True)
            cmd.add_argument("--start", type=int, default=64)
            cmd.add_argument("--count", type=int, default=32)
    a = parser.parse_args()
    if a.out.exists():
        parser.error("Specify a new output path")
    controls = a.command.endswith("-controls")
    if a.command.startswith("fit"):
        result = fit(samples(a.folder, 0, 32), controls)
    else:
        result = evaluate(a.folder, a.start, a.count, a.fit, controls)
    encoded = _encode(result)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("x", encoding="utf-8", newline="\n") as out:
        out.write(encoded)
    print(a.out, hashlib.sha256(a.out.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
