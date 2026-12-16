"""Temporal page selection on dense, teacher-forced Full trajectories.

Example: python -m experiments.ch4.temporal_replay outputs/raw/layers32_a/dense32 \
    --start 0 --count 32 --out outputs/raw/temporal32.json

All strategies begin with the same prefill set. Only explicit diagnostic
controls see Full attention or future observations. Four matched contrasts
couple the candidate and comparator budgets. They are offline controls.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from experiments.ch4.budget_replay import PAGE_BYTES, topk


PERIOD = 20
BONUS = 1e-4
STRIDES = (1, 5, 10, 20)
EMA_STRIDES = {"EMA8": 5, "EMA8_dense": 1}
ONLINE = ("P20", "H1", "H5", "H10", "H20", "mean5", "Bonus", "EMA", *EMA_STRIDES)
DIAGNOSTIC = ("true_now", "futureNorm", "oracle")
MATCHES = {"P20": ("H5_matched", "P20_matched"),
           "mean5": ("H5_mean5_matched", "mean5_matched"),
           "EMA8": ("H5_EMA8_matched", "EMA8_matched"),
           "EMA8_dense": ("H5_EMA8_dense_matched", "EMA8_dense_matched")}
METHODS = ONLINE + DIAGNOSTIC + tuple(name for pair in MATCHES.values() for name in pair)
PRIMARY = "H5_minus_P20_matched"
SEED, DRAWS = 42, 5000


def normalize(scores):
    """Independently normalize each KV head's page scores."""
    return scores / scores.sum(axis=-1, keepdims=True).clip(min=1e-18)


def current_scores(history, old_bonus, previous):
    """Accept exactly the last 20 steps ending at t, no future observations."""
    if len(history) != PERIOD:
        raise ValueError("Expected one complete observation window")
    norm = normalize(history)
    now = norm[-1]
    measures = {"P20": history[-1], "Bonus": history[-1] + BONUS * old_bonus,
                "EMA": (now + previous["EMA"]) / 2, "mean5": norm[4::5].mean(axis=0)}
    # EMA mechanism only, no replication of the RCR retrieval pipeline.
    for name, stride in EMA_STRIDES.items():
        smoother = previous[name]
        for observation in norm[stride-1::stride]:
            smoother = 0.8 * smoother + 0.2 * observation
        measures[name] = smoother
    for stride in STRIDES:
        # At t=20 and stride=5 sample 5,10,15,20. The current observation
        # contributes both directly and as one element of the mean.
        measures[f"H{stride}"] = now + norm[stride-1::stride].mean(axis=0)
    return measures


def matched_update(old, scores, k):
    """Couple a pair of strategies without aligning their resident identities.

    For each policy, group and head, rank nonresidents best first and compare
    them to the worst residents. Swap the smaller positive count in both arms.
    Tied residents retain the smaller page ID, as do tied incoming pages.
    """
    if (old.shape != scores.shape or old.shape[0] != 2 or old.dtype != bool
            or not 0 < k <= old.shape[-1] or not np.all(old.sum(-1) == k)):
        raise ValueError("Expected two equal-capacity resident sets")
    width = min(k, old.shape[-1] - k)
    if width == 0:
        return old.copy()
    stay = np.argsort(np.where(old, -scores, np.inf), kind="stable")[..., :k]
    incoming = np.argsort(np.where(old, np.inf, -scores), kind="stable")[..., :width]
    gains = (np.take_along_axis(scores, incoming, axis=-1)
             - np.take_along_axis(scores, stay[..., ::-1][..., :width], axis=-1))
    count = (gains > 0).sum(-1).min(0)
    result = np.zeros_like(old)
    np.put_along_axis(result, stay, np.arange(k) < (k - count[..., None]), axis=-1)
    np.put_along_axis(result, incoming, np.arange(width) < count[..., None], axis=-1)
    if not np.all(result.sum(-1) == k) or not np.all((result & ~old).sum(-1) == count):
        raise AssertionError("Mismatched per-head traffic or capacity")
    return result


def replay(trace, k):
    """Score every decode step including the final partial service interval."""
    if (trace.ndim != 5 or trace.shape[2] != 2 or min(trace.shape) < 1 or len(trace) < 2
            or type(k) is not int or not 0 < k <= trace.shape[-1]
            or trace.dtype.kind != "f" or not np.isfinite(trace).all() or (trace < 0).any()
            or (trace.sum(-1, dtype=np.float64) > 1.0001).any()):
        raise ValueError("Expected dense nonnegative sub-probabilities and a valid K")
    steps, groups, _, heads, _ = trace.shape
    directory = trace[:, :, 0].astype(np.float64)
    mass = trace[:, :, 1].astype(np.float64)
    total = mass.sum((-1, -2), keepdims=True)
    valid = total > 1e-9
    denominator = int(valid[1:].sum())
    if not denominator:
        raise ValueError("No evaluable non-anchor mass")
    weighted = np.divide(mass, total, out=np.zeros_like(mass), where=valid)
    initial = topk(directory[0], k)
    active = {name: initial for name in METHODS}
    state = {name: np.zeros_like(directory[0]) for name in EMA_STRIDES}
    state["EMA"] = normalize(directory[0])
    added, covered, captured = defaultdict(int), defaultdict(float), defaultdict(float)
    for t in range(0, steps, PERIOD):
        window = slice(max(t, 1), t + PERIOD)
        weight = weighted[window].sum(0)
        raw = mass[window].sum(0)
        if t:
            scores = current_scores(directory[t-PERIOD+1:t+1], active["Bonus"], state)
            state = {name: scores[name] for name in state}
            old = active
            active = {name: topk(scores[name], k) for name in ONLINE}
            for ref, pair in MATCHES.items():
                both = matched_update(np.stack([old[name] for name in pair]),
                                      np.stack([scores["H5"], scores[ref]]), k)
                active.update(zip(pair, both))
            # Never pass these controls into current_scores or matched_update.
            active["true_now"] = topk(mass[t], k)
            active["futureNorm"] = topk(normalize(directory[window]).mean(0), k)
            active["oracle"] = topk(weight, k)
            for name in METHODS:
                added[name] += int((active[name] & ~old[name]).sum())
        for name in METHODS:
            covered[name] += float(weight[active[name]].sum())
            captured[name] += float(raw[active[name]].sum())
    return {
        "refreshes": (steps - 1) // PERIOD,
        "zero_mass_groups": (steps - 1) * groups - denominator,
        "methods": {
            name: dict(added=added[name], coverage_pct=100 * covered[name] / denominator,
                       captured_mass_pct=100 * captured[name] / ((steps-1) * groups * heads))
            for name in METHODS
        },
    }


def summarize(records):
    """Chart-weighted estimates with paired paper-cluster percentile intervals."""
    tokens = sum(r["tokens"] for r in records)
    totals = {}
    for name in METHODS:
        values = [r["methods"][name] for r in records]
        added = sum(v["added"] for v in values)
        totals[name] = dict(
            added=added, modeled_incremental_bytes=added * PAGE_BYTES,
            modeled_incremental_MiB_per_1000_tokens=added * PAGE_BYTES * 1000 / (2**20 * tokens),
            coverage_pct=float(np.mean([v["coverage_pct"] for v in values])),
            captured_mass_pct=float(np.mean([v["captured_mass_pct"] for v in values])))
    papers, idx = np.unique([r["paper"] for r in records], return_inverse=True)
    idx = idx.reshape(-1)
    draw = np.random.default_rng(SEED).integers(0, len(papers), size=(DRAWS, len(papers)))
    weights = np.bincount(idx)[draw].sum(1)
    comparisons = {}
    contrasts = {f"H5_minus_{name}_matched": pair for name, pair in MATCHES.items()}
    contrasts.update({f"H5_minus_{name}": ("H5", name) for name in ONLINE if name != "H5"})
    for label, (left, right) in contrasts.items():
        comparison = {"left": left, "right": right}
        for key in ("coverage_pct", "captured_mass_pct"):
            delta = np.array([r["methods"][left][key] - r["methods"][right][key] for r in records])
            dist = np.bincount(idx, weights=delta)[draw].sum(1) / weights
            wins, losses = int((delta > 1e-12).sum()), int((delta < -1e-12).sum())
            comparison[key] = dict(
                mean_diff_pp=float(delta.mean()), wins=wins, losses=losses,
                ties=len(delta)-wins-losses,
                bootstrap_95_pp=np.quantile(dist, [.025, .975]).tolist() if len(papers) > 1 else None)
        comparisons[label] = comparison
    return dict(totals=totals, comparisons=comparisons)


def analyze(folder, start, count):
    if start < 0 or count < 1 or start+count > 200:
        raise ValueError("Expected a nonempty slice of the 200 Dev charts")
    seen_rows, seen_images = set(), set()
    records = []
    for i in range(start, start+count):
        meta = json.loads((folder / f"{i}.json").read_text(encoding="utf-8-sig"))
        ints = ("full_tokens", "sampled_decode_steps", "k", "sample_every", "row_idx")
        if (any(type(meta.get(key)) is not int for key in ints)
                or meta.get("teacher_forced") is not True or meta["sample_every"] != 1
                or not 0 < meta["sampled_decode_steps"] < meta["full_tokens"]
                or meta["row_idx"] < 0 or type(meta.get("full_eos")) is not bool
                or not isinstance(meta.get("image_id"), str) or not meta["image_id"].strip()
                or not re.fullmatch(r"[0-9a-f]{64}", meta.get("image_sha256", ""))):
            raise ValueError(f"Invalid dense Full metadata at index {i}")
        if meta["row_idx"] in seen_rows or meta["image_sha256"] in seen_images:
            raise ValueError("Duplicate chart or row")
        seen_rows.add(meta["row_idx"])
        seen_images.add(meta["image_sha256"])
        n = meta["sampled_decode_steps"]
        with np.load(folder / f"{i}.npz", allow_pickle=False) as data:
            trace = data["trace"]
        if trace.ndim != 5 or trace.shape[:4] != (n+1, 4, 2, 8):
            raise ValueError(f"Wrong G4 geometry or missing steps at index {i}")
        result = replay(trace, meta["k"])
        records.append(dict(index=i, row=meta["row_idx"], paper=meta["image_id"],
                            image_sha256=meta["image_sha256"], tokens=n, k=meta["k"],
                            full_tokens=meta["full_tokens"], eos=meta["full_eos"],
                            trace_sha256=hashlib.sha256(trace.tobytes()).hexdigest(), **result))
    protocol = dict(
        start=start, images=count, papers=len({r["paper"] for r in records}),
        steps=sum(r["tokens"] for r in records), refresh_period=PERIOD, resident_bonus=BONUS,
        bytes_per_head_group_page=PAGE_BYTES, bootstrap_draws=DRAWS, bootstrap_seed=SEED,
        primary=PRIMARY + ".coverage_pct",
        source="Dense Full teacher-forced traces. All policies start with prefill Top-K. "
               "Score every decode step, including short prefixes and final partial windows.",
        scoring="P20 uses current page scores. Hs uses normalized current scores plus their "
                "mean at stride s over t-19..t, ending at t. Normalize per head. mean5 uses "
                "only the four-sample mean. Bonus adds a resident constant to raw scores. "
                "EMA mixes current and previous estimates equally at refreshes, seeded at prefill. "
                "EMA8 and EMA8_dense start at zero, use 0.8*previous + 0.2*normalized scores "
                "every 5 steps or every step from decode onset. EMA mechanism only, not full RCR.",
        controls="true_now uses current Full attention. futureNorm averages normalized directory "
                 "scores and oracle maximizes coverage over t..min(t+19, prefix end). "
                 "These controls require Full attention or lookahead.",
        matching="Each matched pair swaps the minimum positive-gain count across its two states "
                 "per refresh, group and head. Each pair evolves separately. Offline controls only.",
        metrics="Coverage divides selected mass by non-anchor image mass per step and group, "
                "omitting groups with denominator <=1e-9 from this metric only. "
                "Captured mass is unnormalized attention per step, group and head. Chart means, "
                "paired paper-cluster bootstrap, unadjusted intervals. Traffic is modeled new "
                "BF16 KV only, excluding prefill, indices and compute. No speed or answer claims.")
    return dict(protocol=protocol, **summarize(records), records=records)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--count", type=int, default=32)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    result = analyze(args.folder, args.start, args.count)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(PRIMARY, result["comparisons"][PRIMARY])


if __name__ == "__main__":
    main()
