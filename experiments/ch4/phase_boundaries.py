"""Auxiliary calibration of four layer boundaries on teacher-forced Full traces.

Collect all 19 layouts without looking at any aggregate. Pick one on Even
coverage for Dev 128..143 only, then evaluate its 2x2 contrast on Dev 144..159.
No online scheduler, answer scoring or system timing is performed here.
"""
import itertools

import numpy as np

from experiments.ch4.budget_replay import PAGE_BYTES, topk
from experiments.ch4.phase_policy import SCHEDULES, due_group
from experiments.ch4.temporal_replay import DRAWS, SEED, normalize


WIDTHS = tuple(w for w in itertools.product((6, 8, 10), repeat=4) if sum(w) == 32)
LAYOUTS = {"-".join(map(str, w)): w for w in WIDTHS}
UNIFORM = "8-8-8-8"
RULES = ("Even", "Focus3")
BYTES_PER_LAYER = PAGE_BYTES // 8   # BF16 K and V, 4 tokens, head dimension 128.


def _entries(widths):
    """Each candidate uses only its own four directory entry layers."""
    return tuple(enumerate(itertools.accumulate((0, *widths[:-1]))))


# At fixed K, a group decision depends on its ordinal and entry, not its
# length. Reuse these independent trajectories, including their page counts.
SLOTS = sorted({slot for widths in WIDTHS for slot in _entries(widths)})
SOURCES = np.array([layer for _, layer in SLOTS])


def collect(scores, masses, k):
    """Collect lightweight per-chart metrics from [32, steps+1, 8, pages]."""
    if (scores.ndim != 4 or scores.shape != masses.shape or scores.shape[0] != 32
            or scores.shape[1] < 2 or scores.shape[2] != 8
            or scores.dtype != masses.dtype or scores.dtype.kind != "f"
            or type(k) is not int or not 0 < k <= scores.shape[3]):
        raise ValueError("Expected matching full depth traces and a valid integer K")
    for a in (scores, masses):
        if not (a.min() >= 0 and a.sum(-1, dtype=np.float64).max() <= 1.0001):
            raise ValueError("Scores and masses must be finite sub-probabilities")

    n = scores.shape[1] - 1
    initial = topk(scores[SOURCES, 0], k)
    active = np.stack([initial for _ in RULES])
    ema = np.zeros_like(initial, dtype=np.float64)
    added = np.zeros(active.shape[:2], dtype=np.int64)
    captured = np.zeros((*active.shape[:2], 32), dtype=np.float64)
    count = 0
    for step in range(0, n + 1, 10):
        if step:
            for t in (step - 5, step):
                ema = .8 * ema + .2 * normalize(scores[SOURCES, t].astype(np.float64))
            wanted = topk(ema, k)
            for i, rule in enumerate(RULES):
                due = [due_group(rule, step, group) for group, _ in SLOTS]
                added[i, due] += (wanted[due] & ~active[i, due]).sum((-1, -2))
                active[i, due] = wanted[due]
        # Score the current set until just before the next update, including
        # the final short interval. Each valid layer-step gets equal weight.
        block = masses[:, max(step, 1):step+10]
        total = block.sum((-1, -2), dtype=np.float64)
        valid = total > 1e-9
        count += int(valid.sum())
        inv = np.divide(1., total, out=np.zeros_like(total), where=valid)
        mass = np.einsum("lt,lthp->lhp", inv, block)
        captured += np.einsum("ishp,lhp->isl", active, mass)
    if not count:
        raise ValueError("No valid non-anchor attention")

    candidates = {}
    for label, widths in LAYOUTS.items():
        slots = [SLOTS.index(slot) for slot in _entries(widths)]
        covered = sum(captured[:, s, SOURCES[s]:SOURCES[s]+width].sum(-1)
                      for s, width in zip(slots, widths))
        swaps = added[:, slots]
        payload = (swaps @ np.array(widths, dtype=np.int64)) * BYTES_PER_LAYER
        candidates[label] = {
            rule: dict(coverage_pct=float(100 * covered[i] / count),
                       added=int(swaps[i].sum()), modeled_incremental_bytes=int(payload[i]))
            for i, rule in enumerate(RULES)
        }
    return dict(tokens=n, k=k, candidates=candidates)


def _check(row, label, rule):
    b = row["boundaries"]
    metrics = b["candidates"][label][rule]
    added, size = metrics["added"], metrics["modeled_incremental_bytes"]
    if (not 0 <= metrics["coverage_pct"] <= 100.00001 or type(added) is not int
            or not 0 <= added <= 2 * (b["tokens"] // 10) * 8 * b["k"]
            or type(size) is not int or size % BYTES_PER_LAYER
            or not (min(LAYOUTS[label]) * added <= size // BYTES_PER_LAYER
                    <= max(LAYOUTS[label]) * added)):
        raise ValueError("Invalid per-chart boundary metrics")
    if label == UNIFORM and "methods" in row:
        original = row["methods"][rule]
        if (added != original["added"]
                or abs(original["coverage_pct"] - metrics["coverage_pct"]) > 1e-8):
            raise ValueError("Uniform result disagrees with the fixed-boundary replay")
    return metrics


def _select(calibration):
    means = {name: float(np.mean([_check(r, name, "Even")["coverage_pct"] for r in calibration]))
             for name in LAYOUTS}
    best = max(means.values())
    # Treat round-off from summing equal layer values in different groups as a tie.
    winners = [name for name, score in means.items() if best - score <= 1e-12]
    return (UNIFORM if UNIFORM in winners else winners[0]), means


def _paired(delta, index, draw, weights):
    dist = np.bincount(index, weights=delta)[draw].sum(1) / weights
    return dict(mean_diff=float(delta.mean()),
                bootstrap_95=np.quantile(dist, [.025, .975]).tolist() if index.max() > 0 else None,
                positive=int((delta > 1e-12).sum()), negative=int((delta < -1e-12).sum()),
                ties=int((np.abs(delta) <= 1e-12).sum()))


def summarize(records):
    """Only calibration Even coverage enters the boundary selection."""
    rows = sorted(records, key=lambda r: r["index"])
    if [r["index"] for r in rows] != list(range(128, 160)):
        raise ValueError("Exactly one record for each Dev index 128..159 is required")
    if len({r["row"] for r in rows}) != len(rows) or any(not r["paper"] for r in rows):
        raise ValueError("Duplicate chart or missing paper identity")
    images = [r.get("image_sha256") for r in rows]
    if any(images) and (not all(images) or len(set(images)) != len(rows)):
        raise ValueError("Missing or duplicate image")
    for r in rows:
        b = r["boundaries"]
        if (type(b["tokens"]) is not int or b["tokens"] < 1 or type(b["k"]) is not int or b["k"] < 1
                or any(key in r and r[key] != b[key] for key in ("tokens", "k"))):
            raise ValueError("Invalid or mismatched token count or capacity")

    fit, check = rows[:16], rows[16:]
    if {r["paper"] for r in fit}.intersection(r["paper"] for r in check):
        raise ValueError("Paper overlap between calibration and held-out records")
    selected, means = _select(fit)
    cells = {f"{tag}_{rule}": (label, rule)
             for tag, label in (("Uniform", UNIFORM), ("Selected", selected)) for rule in RULES}
    # Emit only the four predeclared held-out cells; the other 18 or 17
    # possible layouts cannot be used to rank alternatives on this split.
    out = [dict(index=r["index"], row=r["row"], paper=r["paper"],
                tokens=r["boundaries"]["tokens"], k=r["boundaries"]["k"],
                methods={name: _check(r, *spec) for name, spec in cells.items()}) for r in check]
    steps = sum(r["tokens"] for r in out)
    totals = {}
    for name in cells:
        values = [r["methods"][name] for r in out]
        payload = sum(m["modeled_incremental_bytes"] for m in values)
        totals[name] = dict(coverage_pct=float(np.mean([m["coverage_pct"] for m in values])),
                            added=sum(m["added"] for m in values),
                            modeled_incremental_bytes=payload,
                            modeled_incremental_MiB_per_1000_tokens=1000 * payload / (2**20 * steps))

    papers, index = np.unique([r["paper"] for r in out], return_inverse=True)
    index = index.reshape(-1)
    draw = np.random.default_rng(SEED).integers(0, len(papers), size=(DRAWS, len(papers)))
    weights = np.bincount(index)[draw].sum(1)
    # Columns: Uniform Even, Uniform Focus3, Selected Even, Selected Focus3.
    contrasts = {
        "Selected_Even_minus_Uniform_Even": (-1, 0, 1, 0),
        "Selected_Focus3_minus_Uniform_Focus3": (0, -1, 0, 1),
        "Uniform_Focus3_minus_Uniform_Even": (-1, 1, 0, 0),
        "Selected_Focus3_minus_Selected_Even": (0, 0, -1, 1),
        "Selected_Focus3_minus_Uniform_Even": (-1, 0, 0, 1),
        "interaction": (1, -1, -1, 1),
    }
    comparisons = {key: {} for key in contrasts}
    for metric in ("coverage_pct", "modeled_incremental_bytes"):
        matrix = np.array([[r["methods"][m][metric] for m in cells] for r in out], dtype=np.float64)
        for key, coef in contrasts.items():
            comparisons[key][metric] = _paired(matrix @ np.array(coef), index, draw, weights)
    protocol = dict(calibration_indices=[128, 143], held_out_indices=[144, 159],
                    held_out_papers=len(papers), steps=steps, candidates=len(LAYOUTS),
                    layer_page_bytes=BYTES_PER_LAYER, bootstrap_draws=DRAWS, bootstrap_seed=SEED,
                    schedules={rule: SCHEDULES[rule] for rule in RULES},
                    selection="Maximize calibration Even mean coverage. Ties within 1e-12 prefer "
                              "uniform then lexicographic widths. K and four directories fixed per chart.",
                    coverage="Chart means of selected / total non-anchor mass across valid deep "
                             "layer-steps. Step 0 excluded. All 32 layers use their own group's entry "
                             "Top-K, EMA decay 0.8 every 5 steps, starting from zero.",
                    inference="Unadjusted paired paper-cluster percentile intervals on held-out charts. "
                              "Mean differences are percentage points or modeled bytes per chart. "
                              "Interaction is the Focus3 minus Even change for Selected minus Uniform. "
                              "No answer, measured time, or measured PCIe claims.")
    return dict(protocol=protocol, calibration=means, selected=list(LAYOUTS[selected]),
                totals=totals, comparisons=comparisons, records=out)
