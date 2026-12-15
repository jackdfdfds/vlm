"""Stateful page replacement on sampled Full trajectories, using NumPy only.

python -m experiments.ch4.budget_replay outputs/raw/dev8 --count 8 \
    --output outputs/ch4_probe/budget_replay.json

Each policy starts from identical per-head Top-K pages and then evolves its own
active set. Decisions see only the current directory scores and the old set.
Full attention mass is used only for evaluation. An exchange is one KV head
page in one group, not a page covering all heads.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


# Qwen3-VL-4B-Thinking, K and V, BF16, 4 tokens per page, 8 layers per group.
PAGE_BYTES = 2 * 2 * 4 * 128 * 8
POLICIES = ("fixed", "shared", "resident", "fixed_matched", "shared_matched")
METHODS = POLICIES + ("turn_only", "topk", "bonus_only")


def trigger_schedule(scores, k, window, seed, entropy=None):
    """Causal schedules, one refresh per full window.

    The last partial window is discarded only for matched-frequency evaluation.
    The missing-mass trigger can use the current first-group directory but not
    downstream groups or Full attention. Entropy at t-1 decides step t.
    """
    if window < 1 or not 0 < k <= scores.shape[-1]:
        raise ValueError("Invalid trigger window")
    if entropy is not None and (entropy.shape != (len(scores),) or not np.isfinite(entropy).all()):
        raise ValueError("Expected one finite pre-sampling entropy per checkpoint")
    rng = np.random.default_rng(seed)
    steps = {"fixed": [], "window_random": [], "missing_mass": []}
    signals = {"missing_mass": []}
    if entropy is not None:
        steps["previous_entropy"] = []
        signals["previous_entropy"] = []
    active = topk(scores[0, 0], k)
    for start in range(1, len(scores) - window + 1, window):
        end = start + window - 1
        steps["fixed"].append(end)
        steps["window_random"].append(int(rng.integers(start, end + 1)))
        for t in range(start, end + 1):
            for name, prior in signals.items():
                if name == "missing_mass":
                    score = float((scores[t, 0] * ~active).sum(axis=-1).mean())
                else:
                    score = float(entropy[t - 1])
                # No fitted thresholds. Use the most recent two windows for
                # an empirical upper-quantile cutoff, forcing the last step.
                if not steps[name] or steps[name][-1] < start:
                    if t == end or (len(prior) >= 3 and
                                    score > np.quantile(prior[-2 * window:], 1 - 1 / window)):
                        steps[name].append(t)
                        if name == "missing_mass":
                            active = topk(scores[t, 0], k)
                prior.append(score)
    return steps


def trigger_replay(trace, k, window, seed, entropy=None):
    """Compare refresh times at equal event counts on complete windows only."""
    length = (len(trace) - 1) // window * window
    if not length:
        return None
    schedules = trigger_schedule(trace[:, :, 0], k, window, seed, entropy)
    methods = {}
    for name, events in schedules.items():
        if len(events) != length // window:
            raise ValueError("Schedule violated one event per window")
        pages = topk(trace[0, :, 0], k)
        swaps, denominator, coverage, captured = 0, 0, 0.0, 0.0
        due = set(events)
        for t in range(1, length + 1):
            if t in due:
                chosen = topk(trace[t, :, 0], k)
                swaps += int((chosen & ~pages).sum())
                pages = chosen
            mass = trace[t, :, 1]
            total = mass.sum(axis=(1, 2), dtype=np.float64)
            selected = (pages * mass).sum(axis=(1, 2), dtype=np.float64)
            valid = total > 1e-9
            coverage += float((selected[valid] / total[valid]).sum())
            denominator += int(valid.sum())
            captured += float(selected.sum())
        if not denominator:
            raise ValueError("No evaluable groups in complete windows")
        methods[name] = {
            "added": swaps,
            "coverage_pct": 100 * coverage / denominator,
            "captured_mass_pct": 100 * captured / (length * trace.shape[1] * trace.shape[3]),
        }
    return {"steps": length, "refreshes": length // window, "methods": methods}


def summarize_triggers(records):
    if not records:
        return {"images": 0}
    out = {"images": len(records), "steps": sum(r["steps"] for r in records),
           "events_per_method": sum(r["refreshes"] for r in records), "methods": {}}
    methods = records[0]["methods"]
    if any(r["methods"].keys() != methods.keys() for r in records):
        raise ValueError("Inconsistent availability of entropy traces")
    for name in methods:
        values = [r["methods"][name] for r in records]
        added = sum(v["added"] for v in values)
        out["methods"][name] = {
            "added": added,
            "modeled_incremental_bytes": added * PAGE_BYTES,
            **{key: float(np.mean([v[key] for v in values]))
               for key in ("coverage_pct", "captured_mass_pct")},
        }
    return out


def topk(scores, k):
    """Use a deterministic tie break by ascending page ID."""
    out = np.zeros_like(scores, dtype=bool)
    idx = np.argsort(-scores, axis=-1, kind="stable")[..., :k]
    np.put_along_axis(out, idx, True, axis=-1)
    return out


def advance(old, scores, k, m, bonus):
    """Advance [policy, group, head, page] masks at one due checkpoint.

    Natural policies use their own number of positive swaps up to the cap.
    Matched policies have a separate state. For every group at every checkpoint,
    jointly limit the matched pair to the smaller feasible positive swap count.
    This last comparison is a controlled replay, not a deployable scheduler.
    """
    groups, heads, pages = scores.shape
    width = min(k, pages - k)
    if not width:
        return old.copy()
    # Within each head, pair progressively weaker entrants with stronger
    # incumbents. Marginal gains are monotone, so tied gains use head/rank order.
    evict = np.argsort(np.where(old, scores, np.inf), kind="stable")[..., :width]
    admit = np.argsort(np.where(old, np.inf, -scores), kind="stable")[..., :width]
    s = scores[None, ...]
    gains = np.take_along_axis(s, admit, -1) - np.take_along_axis(s, evict, -1)
    gains[POLICIES.index("resident")] -= bonus
    eligible = gains > 0
    for name in ("fixed", "fixed_matched"):
        eligible[POLICIES.index(name), ..., m:] = False

    counts = np.minimum(eligible.sum(axis=(-1, -2)), heads * m)
    fixed, shared = POLICIES.index("fixed_matched"), POLICIES.index("shared_matched")
    counts[[fixed, shared]] = np.minimum(counts[fixed], counts[shared])
    # If the matched fixed arm has to trim, retain its highest-gain feasible
    # pairs subject to the same per-head cap. No head gets more than m pages.
    priorities = np.where(eligible, -gains, np.inf).reshape(len(old), groups, -1)
    order = priorities.argsort(axis=-1, kind="stable")
    take = np.zeros_like(order, dtype=bool)
    np.put_along_axis(take, order, np.arange(heads * width) < counts[..., None], -1)
    positions = np.nonzero(take.reshape(gains.shape))
    new = old.copy()
    new[positions[:-1] + (evict[positions],)] = False
    new[positions[:-1] + (admit[positions],)] = True
    if not np.array_equal((new & ~old).sum(axis=(-1, -2)), counts):
        raise ValueError("Actual set differences disagree with planned swap counts")
    if not (new.sum(-1) == k).all():
        raise ValueError("Per-head capacity changed")
    return new


def replay(trace, k, stride=1, fraction=0.5, bonus=1e-4):
    """Score at *all* recorded checkpoints after step zero, even between updates."""
    if (trace.ndim != 5 or trace.shape[2] != 2 or not 0 < k <= trace.shape[-1]
            or min(trace.shape) <= 0 or len(trace) < 2 or stride < 1
            or not 0 < fraction <= 1 or not np.isfinite(bonus) or bonus < 0):
        raise ValueError("Invalid trace shape, capacity, interval, or budget")
    if (not np.isfinite(trace).all() or (trace < 0).any()
            or (trace.sum(-1) > 1.0001).any()):
        raise ValueError("Expected nonnegative sub-probabilities per head")
    steps, groups, _, heads, _ = trace.shape
    m = max(1, int(k * fraction))
    scores = trace[:, :, 0].astype(np.float64)
    masses = trace[:, :, 1].astype(np.float64)
    start = topk(scores[0], k)
    active = np.repeat(start[None], len(METHODS), axis=0)
    swaps = np.zeros(len(METHODS), dtype=np.int64)
    coverage = np.zeros(len(METHODS))
    capture = np.zeros(len(METHODS))
    valid_groups = 0
    for step in range(1, steps):
        if step % stride == 0:
            old = active.copy()
            active[:len(POLICIES)] = advance(old[:len(POLICIES)], scores[step], k, m, bonus)
            active[METHODS.index("topk")] = topk(scores[step], k)
            simple = METHODS.index("bonus_only")
            active[simple] = topk(scores[step] + bonus * old[simple], k)
            swaps += (active & ~old).sum(axis=(1, 2, 3))
        mass = masses[step]
        total = mass.sum(axis=(1, 2))
        selected = (active * mass).sum(axis=(2, 3))
        capture += selected.sum(axis=1)
        valid = total > 1e-9
        coverage += (selected[:, valid] / total[valid]).sum(axis=1)
        valid_groups += int(valid.sum())
    if not valid_groups:
        raise ValueError("No visual attention at any evaluation checkpoint")
    return {
        "m": m,
        "evaluation_groups": (steps - 1) * groups,
        "zero_mass_groups": (steps - 1) * groups - valid_groups,
        "due_groups": ((steps - 1) // stride) * groups,
        "methods": {
            name: {
                "added": int(swaps[i]),
                "coverage_pct": float(100 * coverage[i] / valid_groups),
                "captured_mass_pct": float(100 * capture[i] / ((steps - 1) * groups * heads)),
            }
            for i, name in enumerate(METHODS)
        },
    }


def summarize(records):
    """Image-weighted means and paper-clustered paired resampling."""
    totals = {}
    tokens = sum(row["tokens"] for row in records)
    for name in METHODS:
        values = [row["methods"][name] for row in records]
        added = sum(v["added"] for v in values)
        totals[name] = {
            "added": added,
            "modeled_incremental_bytes": added * PAGE_BYTES,
            "modeled_incremental_MiB_per_1000_tokens": added * PAGE_BYTES / 2**20 * 1000 / tokens,
            **{key: float(np.mean([v[key] for v in values]))
               for key in ("coverage_pct", "captured_mass_pct")},
        }
    ids, idx = np.unique([row["paper"] for row in records], return_inverse=True)
    idx = idx.reshape(-1)
    draw = np.random.default_rng(42).integers(0, len(ids), size=(5000, len(ids)))
    weights = np.bincount(idx)[draw].sum(axis=1)
    paired = {}
    for key in ("coverage_pct", "captured_mass_pct"):
        diff = np.array([r["methods"]["shared_matched"][key] -
                         r["methods"]["fixed_matched"][key] for r in records])
        dist = np.bincount(idx, weights=diff)[draw].sum(axis=1) / weights
        paired[key] = {
            "mean_diff_pp": float(diff.mean()),
            "wins": int((diff > 1e-12).sum()),
            "losses": int((diff < -1e-12).sum()),
            "bootstrap_95_pp": np.quantile(dist, [0.025, 0.975]).tolist() if len(ids) > 1 else None,
        }
    return {"totals": totals, "matched_shared_minus_fixed": paired}


def analyze(folder, count, intervals=(20, 40, 80), sample_every=20, fraction=0.5, bonus=1e-4):
    if (count < 1 or sample_every <= 0 or not intervals
            or len(set(intervals)) != len(intervals)
            or any(t <= 0 or t % sample_every for t in intervals)):
        raise ValueError("Expected distinct positive multiples of the trace sampling interval")
    by_period = {period: [] for period in intervals}
    images, skipped = set(), []
    initial = 0
    for i in range(count):
        item = json.loads((folder / f"{i}.json").read_text(encoding="utf-8"))
        if item["image_sha256"] in images:
            raise ValueError("Duplicate image")
        images.add(item["image_sha256"])
        teacher = item.get("teacher_forced", False)
        if teacher:
            n = item["sampled_decode_steps"]
            if (item["sample_every"] != sample_every or n < 1
                    or n >= item["full_tokens"] or n % sample_every):
                raise ValueError("Mismatched teacher prefix")
            expected = n // sample_every + 1
            eos = item["full_eos"]
        else:
            full = item["results"]["F"]
            n = len(full["tokens"])
            if not n or n > item["limit"] or (not full["eos"] and n != item["limit"]):
                raise ValueError("Unexpected Full stop length")
            expected = (n - 1) // sample_every + 1
            eos = full["eos"]
        with np.load(folder / f"{i}.npz", allow_pickle=False) as archive:
            trace = archive["trace"]
            entropy = archive["entropy"] if "entropy" in archive else None
        if (trace.ndim != 5 or trace.shape[1:4] != (4, 2, 8)
                or len(trace) != expected):
            raise ValueError(f"Wrong Qwen3-VL-4B shape or incomplete Full trajectory at image {i}")
        if len(trace) == 1:
            skipped.append(item["row_idx"])
            continue
        k = item["k"]
        initial += k * 4 * 8
        meta = {"row": item["row_idx"], "paper": item["image_id"], "tokens": n,
                "k": k, "eos": eos, "trace_sha256": hashlib.sha256(trace.tobytes()).hexdigest()}
        for period in intervals:
            result = replay(trace, k, period // sample_every, fraction, bonus)
            if sample_every == 1:
                result["triggers"] = trigger_replay(trace, k, period, 42 + item["row_idx"], entropy)
            by_period[period].append({**meta, **result})
    if len(skipped) == count:
        raise ValueError("No post-prefill checkpoint")
    output = {
        "protocol": {
            "source": str(folder.as_posix()),
            "images": count,
            "omitted_no_checkpoint_rows": skipped,
            "papers_included": len({r["paper"] for r in by_period[intervals[0]]}),
            "sample_every": sample_every,
            "fraction": fraction,
            "resident_bonus": bonus,
            "bytes_per_head_group_page": PAGE_BYTES,
            "initial_pages_excluded": initial,
            "traffic": "Modeled BF16 KV only: 2*2*4*128*8 bytes per entering page. "
                       "Excludes initial load, indexing, alignment, staging and overhead. No measured PCIe.",
            "state": "Independent active states on fixed Full queries. All methods start at Top-K. "
                     "No generation feedback or answer scoring. Truncated Full prefixes included.",
            "methods": "m=max(1,floor(K*fraction)). Fixed: m positive swaps/head. Shared: "
                       "up to heads*m swaps/group ranked by directory gain. Resident: shared with a "
                       "constant additive bonus on incumbent scores. Bonus_only: per-head Top-K on "
                       "boosted scores, no group cap or shared ranking. Matched arms clip fixed and "
                       "shared counts to their common feasible number in every due group. "
                       "Turn-only and unconstrained Top-K are traffic endpoints.",
            "metrics": "At all sampled steps after zero, coverage_pct is non-anchor mass covered / "
                       "all non-anchor mass per group (skip <=1e-9); captured_mass_pct is mean "
                       "covered probability per KV head in full context. Average within image then "
                       "across images. Traffic sums pages over images and divides by Full output tokens "
                       "including EOS for probe.py, sampled decode steps for teacher-forced groups.py. "
                       "Paired exploratory percentile intervals: 5000 paper resamples, seed 42.",
        },
        "intervals": {str(t): {**summarize(rows), "records": rows} for t, rows in by_period.items()},
    }
    if sample_every == 1:
        output["protocol"]["triggers"] = (
            "Exactly one Top-K refresh per full window. Ignore final partial window. Fixed uses the "
            "last step. Random uses seed 42+row. Causal triggers compare current first-group "
            "nonresident directory mass (RCR-inspired only) or previous raw Full logit entropy "
            "against the prior two windows' rolling 1-1/window quantile after 3 observations. "
            "Fallback at window end. This matches events, not transferred bytes.")
        for result in output["intervals"].values():
            result["triggers"] = summarize_triggers([r["triggers"] for r in result["records"] if r["triggers"]])
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--sample-every", type=int, default=20)
    parser.add_argument("--intervals", nargs="+", type=int, default=[20, 40, 80])
    parser.add_argument("--fraction", type=float, default=0.5)
    parser.add_argument("--bonus", type=float, default=1e-4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = analyze(args.folder, args.count, args.intervals, args.sample_every, args.fraction, args.bonus)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for t, result in report["intervals"].items():
        print(t, result["matched_shared_minus_fixed"])
