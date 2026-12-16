"""Four-group schedules evaluated on all 32 deep layers of a fixed Full trace.

Inputs are NumPy [layer, step, KV head, page] arrays, with prefill at step 0.
Only entry-layer directory scores determine selections. Full attention across
the eight layers sharing each selection is used after the decision, for scoring.
"""
import hashlib

import numpy as np

from experiments.ch4.budget_replay import PAGE_BYTES, topk
from experiments.ch4.phase_policy import SCHEDULES, due_group
from experiments.ch4.temporal_replay import DRAWS, SEED, matched_update, normalize


FOCUS = ("Focus3", "Focus4")
PAIRS = {name: (name + "_matched", "Even_" + name + "_matched") for name in FOCUS}
NATURAL = ("P20", "EMA8", "Even", *FOCUS)
METHODS = NATURAL + tuple(side for pair in PAIRS.values() for side in pair)
PRIMARY = "Focus3_minus_Even_matched"
METRICS = ("coverage_pct", "entry_coverage_pct", "follow_coverage_pct",
           "captured_mass_pct", "entry_captured_mass_pct", "follow_captured_mass_pct")


def _paired_slots(a, b):
    """Pair common groups first, then remaining groups by increasing depth."""
    common = sorted(set(a).intersection(b))
    return tuple(common + sorted(set(x).difference(common)) for x in (a, b))


def _advance(step, directory, ema, k, active, added, decisions):
    due = {name: [g for g in range(4) if due_group(name, step, g)] for name in SCHEDULES}
    masks = topk(ema, k)

    def replace(name, groups, new):
        added[name] += int((new & ~active[name][groups]).sum())
        decisions[name] += len(groups)
        active[name][groups] = new

    if step % 20 == 0:
        replace("P20", list(range(4)), topk(directory, k))
        replace("EMA8", list(range(4)), masks)
    for name, groups in due.items():
        replace(name, groups, masks[groups])
    for name, pair in PAIRS.items():
        indices = _paired_slots(due[name], due["Even"])
        prev = np.stack([active[m][g] for m, g in zip(pair, indices)])
        nxt = matched_update(prev, ema[np.asarray(indices)], k)
        for m, g, updated in zip(pair, indices, nxt):
            replace(m, g, updated)


def _fingerprints(scores, masses):
    # Stream contiguous layer slices without a second full trace allocation.
    full = hashlib.sha256()
    for tensor in (scores, masses):
        for layer in tensor:
            full.update(np.ascontiguousarray(layer))
    # Match groups.save_trace's exact [step, group, source, head, page] layout.
    entry = hashlib.sha256()
    for t in range(0, scores.shape[1], 10):
        a, b = (x[::8, t:t+10].swapaxes(0, 1) for x in (scores, masses))
        entry.update(np.ascontiguousarray(np.stack((a, b), axis=2)))
    return full.hexdigest(), entry.hexdigest()


def evaluate(scores, masses, k):
    """Replay one chart. Include incomplete tails and exclude prefill from metrics."""
    if (scores.shape != masses.shape or scores.ndim != 4 or scores.shape[0] != 32
            or scores.shape[1] < 2 or scores.shape[2] != 8
            or scores.dtype != masses.dtype or scores.dtype.kind != "f"
            or type(k) is not int or not 0 < k <= scores.shape[3]):
        raise ValueError("Expected matching [32, tokens+1, 8, pages] float arrays and valid K")
    for x in (scores, masses):
        # A NaN minimum fails this check, as does any negative entry.
        if not (x.min() >= 0 and x.sum(-1, dtype=np.float64).max() <= 1.0001):
            raise ValueError("Expected nonnegative, finite, per-head sub-probabilities")
    n = scores.shape[1] - 1
    first = topk(scores[::8, 0], k)
    active = {name: first.copy() for name in METHODS}
    added = dict.fromkeys(METHODS, 0)
    decisions = dict.fromkeys(METHODS, 0)
    ema = np.zeros_like(first, dtype=np.float64)
    valid = np.zeros((4, 8), dtype=np.int64)
    covered = np.zeros((len(METHODS), 4, 8))
    captured = np.zeros_like(covered)
    for step in range(0, n + 1, 10):
        if step:
            # All groups observe even when only two refresh this time.
            for t in (step - 5, step):
                current = scores[::8, t].astype(np.float64)
                ema = .8 * ema + .2 * normalize(current)
            _advance(step, current, ema, k, active, added, decisions)

        # Accumulate over each constant-selection interval. Never materialize
        # a policy x layer x token x head x page array.
        window = masses[:, max(1, step):step+10]
        block = window.reshape(4, 8, *window.shape[1:])
        total = block.sum((-1, -2), dtype=np.float64)
        mask = total > 1e-9
        valid += mask.sum(2)
        inv = np.divide(1., total, out=np.zeros_like(total), where=mask)
        norm = np.einsum("glt,glthp->glhp", inv, block)
        raw = block.sum(2, dtype=np.float64)
        pages = np.stack([active[m] for m in METHODS])
        covered += np.einsum("mghp,glhp->mgl", pages, norm)
        captured += np.einsum("mghp,glhp->mgl", pages, raw)

    if not valid[:, 0].sum() or not valid[:, 1:].sum():
        raise ValueError("Missing evaluable attention at entries or following layers")
    methods = {}
    for i, name in enumerate(METHODS):
        values = dict(added=added[name], group_decisions=decisions[name])
        for prefix, layers in (("", slice(None)), ("entry_", slice(1)), ("follow_", slice(1, None))):
            count = valid[:, layers].sum()
            values[prefix + "coverage_pct"] = float(100 * covered[i, :, layers].sum() / count)
            values[prefix + "captured_mass_pct"] = float(
                100 * captured[i, :, layers].mean() / (n * 8))
        values["group_coverage_pct"] = [
            float(100 * cov.sum() / cnt.sum()) if cnt.sum() else None
            for cov, cnt in zip(covered[i], valid)
        ]
        methods[name] = values
    full_sha, entry_sha = _fingerprints(scores, masses)
    return dict(tokens=n, k=k, trace_sha256=full_sha, entry_trace_sha256=entry_sha,
                zero_mass_layer_steps=int(n * 32 - valid.sum()), methods=methods)


def summarize(records):
    """Paired chart means with unadjusted paper-cluster percentile intervals."""
    if not records:
        raise ValueError("Empty phase replay")
    for field in ("index", "row", "image_sha256"):
        if len({r[field] for r in records}) != len(records):
            raise ValueError("Duplicate chart in phase replay")
    for r in records:
        if not r["paper"] or r["tokens"] <= 0 or set(r["methods"]) != set(METHODS):
            raise ValueError("Incomplete phase replay")
        for name, m in r["methods"].items():
            count = (4 * (r["tokens"] // 20) if name in ("P20", "EMA8")
                     else 2 * (r["tokens"] // 10))
            if m["group_decisions"] != count or not 0 <= m["added"] <= count * 8 * r["k"]:
                raise ValueError("Invalid event or swap count")
            if any(not 0 <= m[key] <= 100.01 for key in METRICS):
                raise ValueError("Invalid coverage or captured mass")
        for left, right in PAIRS.values():
            if r["methods"][left]["added"] != r["methods"][right]["added"]:
                raise ValueError("Matched trajectories have unequal payloads")
    tokens = sum(r["tokens"] for r in records)
    totals = {}
    for name in METHODS:
        values = [r["methods"][name] for r in records]
        added = sum(v["added"] for v in values)
        totals[name] = dict(
            added=added, group_decisions=sum(v["group_decisions"] for v in values),
            modeled_incremental_bytes=added * PAGE_BYTES,
            modeled_incremental_MiB_per_1000_tokens=added * PAGE_BYTES * 1000 / (2**20 * tokens),
            **{key: float(np.mean([v[key] for v in values])) for key in METRICS})
    papers, index = np.unique([r["paper"] for r in records], return_inverse=True)
    index = index.reshape(-1)
    draw = np.random.default_rng(SEED).integers(0, len(papers), size=(DRAWS, len(papers)))
    weights = np.bincount(index)[draw].sum(1)
    comparisons = {}
    contrasts = {f"{name}_minus_Even_matched": pair for name, pair in PAIRS.items()}
    contrasts.update({f"{left}_minus_{right}": (left, right)
                      for i, left in enumerate(NATURAL) for right in NATURAL[:i]})
    for label, (left, right) in contrasts.items():
        result = dict(left=left, right=right)
        for key in METRICS:
            delta = np.array([r["methods"][left][key] - r["methods"][right][key] for r in records])
            dist = np.bincount(index, weights=delta)[draw].sum(1) / weights
            wins, losses = int((delta > 1e-12).sum()), int((delta < -1e-12).sum())
            result[key] = dict(
                mean_diff_pp=float(delta.mean()), wins=wins, losses=losses,
                ties=len(delta)-wins-losses,
                bootstrap_95_pp=np.quantile(dist, [.025, .975]).tolist() if len(papers) > 1 else None)
        comparisons[label] = result
    protocol = dict(
        start=min(r["index"] for r in records), images=len(records), papers=len(papers),
        steps=tokens, layers=32, group_width=8, entries=[4, 12, 20, 28], schedules=SCHEDULES,
        bytes_per_head_group_page=PAGE_BYTES, bootstrap_draws=DRAWS, bootstrap_seed=SEED,
        primary=PRIMARY + ".coverage_pct",
        source="Full teacher trajectories. Step 0 Top-K sets, score all decode steps including tails. "
               "trace_sha256 hashes C-ordered scores then masses. entry_trace_sha256 matches groups.save_trace.",
        scoring="Every layer in a group uses its entry's per-head page IDs. P20 uses the current "
                "directory at multiples of 20. Others observe every 5 steps with 0.8 EMA from zero. "
                "EMA8 updates every 20 steps, schedules give zero-based groups at steps 10/20/30/40 mod 40.",
        matching="At each staggered decision, pair common groups first and remaining groups in order. "
                 "Per paired slot and head exchange the smaller positive count. Each contrast evolves "
                 "independently. Matched results are offline controls only.",
        metrics="Coverage averages selected / total non-anchor attention over valid layer-steps (>1e-9). "
                "Captured mass averages absolute attention over layer-step-heads. Entry and following "
                "layers reported separately. Chart means, paired paper bootstrap, unadjusted intervals. "
                "Modeled traffic only counts incremental BF16 pages. No speed or answer claims.")
    return dict(protocol=protocol, totals=totals, comparisons=comparisons, records=records)
