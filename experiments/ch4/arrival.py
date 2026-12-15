"""Offline deadline sensitivity for dense G4 teacher-forced Full trajectories.

python -B -m experiments.ch4.arrival --output outputs/ch4_probe/arrival.json
Add --pack-dir outputs/raw/arrival_pages to export no_deadline.npz and
deadline_020.npz for transport.py. These contain page IDs and capacities only.

Regress the mean *entry-layer* wait per group against the mean number of
entering KV-head pages. Hold out one chart at a time. Aggregate calibration
cannot establish whether an individual arrival met a deadline.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.ch4.budget_replay import PAGE_BYTES, topk
from experiments.ch4.transport import Trajectory, load, pack, schedule


DEADLINES = {"no_deadline": None, "0.20": .20, "0.21": .21, "0.22": .22, "0.25": .25}
INTERVAL = 20


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def calibrate(points):
    """Unweighted per-chart OLS with no held-out observations in the fit."""
    xy = np.asarray(points, dtype=np.float64)
    if (xy.ndim != 2 or xy.shape[1] != 2 or len(xy) < 3
            or not np.isfinite(xy).all() or (xy <= 0).any()):
        raise ValueError("Expected at least three positive page-count/wait pairs")
    folds = []
    for i, (pages, wait) in enumerate(xy):
        x, y = np.delete(xy, i, axis=0).T
        model, _, rank, _ = np.linalg.lstsq(np.column_stack([np.ones_like(x), x]), y, rcond=None)
        intercept, slope = map(float, model)
        if rank != 2 or intercept < 0 or slope <= 0:
            raise ValueError("Non-identifiable or nonphysical per-page model")
        prediction = float(intercept + slope * pages)
        folds.append(dict(intercept_ms=intercept, ms_per_page=slope,
                          training_min_pages=float(x.min()), training_max_pages=float(x.max()),
                          held_pages=float(pages), held_ms=float(wait), predicted_ms=prediction,
                          error_ms=prediction - float(wait), extrapolated=bool(pages < x.min() or pages > x.max())))
    errors = np.array([f["error_ms"] for f in folds])
    summary = dict(charts=len(folds), held_extrapolations=sum(f["extrapolated"] for f in folds),
                   mae_ms=float(abs(errors).mean()), rmse_ms=float(np.sqrt((errors**2).mean())),
                   max_abs_error_ms=float(abs(errors).max()), mean_error_ms=float(errors.mean()),
                   thresholds={})
    for label, deadline in DEADLINES.items():
        if deadline is None:
            continue
        late = xy[:, 1] > deadline
        predicted_late = np.array([f["predicted_ms"] for f in folds]) > deadline
        summary["thresholds"][label] = {
            "observed_late": int(late.sum()),
            "predicted_late": int(predicted_late.sum()),
            "missed_late": int((late & ~predicted_late).sum()),
            "false_alarm": int((~late & predicted_late).sum()),
        }
    return folds, summary


def route(active, scores, k, cap):
    """Retain highest positive gains up to both limits, never move between heads."""
    groups, heads, pages = scores.shape
    width = min(k, pages - k)
    if width == 0:
        return active.copy(), np.zeros(groups, dtype=int), np.zeros(groups, dtype=int)
    evict = np.argsort(np.where(active, scores, np.inf), kind="stable")[..., :width]
    admit = np.argsort(np.where(active, np.inf, -scores), kind="stable")[..., :width]
    gains = np.take_along_axis(scores, admit, -1) - np.take_along_axis(scores, evict, -1)
    budget = heads * max(1, k // 2)
    demand = np.minimum((gains > 0).sum(axis=(1, 2)), budget)
    counts = demand if cap is None else np.minimum(demand, cap)
    order = np.argsort(-gains.reshape(groups, -1), kind="stable")
    take = np.zeros_like(order, dtype=bool)
    np.put_along_axis(take, order, np.arange(heads*width) < counts[:, None], -1)
    g, h, rank = np.nonzero(take.reshape(gains.shape))
    updated = active.copy()
    updated[g, h, evict[g, h, rank]] = False
    updated[g, h, admit[g, h, rank]] = True
    added = (updated & ~active).sum(axis=(1, 2))
    if not np.array_equal(added, counts) or not (updated.sum(axis=-1) == k).all():
        raise ValueError("Incorrect exchange count or KV-head capacity")
    return updated, added, demand - counts


def simulate(trace, k, fold, deadline, page_history=None):
    """Apply a fixed per-group deadline each period. Evaluate all decode steps."""
    cap = None
    if deadline is not None:
        cap = max(0, int(np.floor((deadline - fold["intercept_ms"]) / fold["ms_per_page"] + 1e-10)))
    if (trace.ndim != 5 or trace.shape[2] != 2 or not 0 < k <= trace.shape[-1]
            or len(trace) < 2 or not np.isfinite(trace).all() or (trace < 0).any()):
        raise ValueError("Invalid trajectory")
    active = topk(trace[0, :, 0], k)
    if page_history is not None:
        page_history.append(np.nonzero(active)[-1].reshape(*active.shape[:2], k).astype(np.int32))
    counts, denied = [], []
    numerator, valid, captured = 0., 0, 0.
    for t in range(1, len(trace)):
        if t % INTERVAL == 0:
            active, added, skipped = route(active, trace[t, :, 0].astype(np.float64), k, cap)
            if page_history is not None:
                page_history.append(np.nonzero(active)[-1].reshape(*active.shape[:2], k).astype(np.int32))
            counts.extend(added)
            denied.extend(skipped)
        mass = trace[t, :, 1].astype(np.float64)
        total = mass.sum(axis=(1, 2))
        mask = total > 1e-9
        taken = (mass * active).sum(axis=(1, 2))
        numerator += (taken[mask] / total[mask]).sum()
        valid += int(mask.sum())
        captured += taken.sum()
    if not valid:
        raise ValueError("No evaluable visual mass")
    counts = np.asarray(counts, dtype=int)
    denied = np.asarray(denied, dtype=int)
    # A zero-page update incurs no DMA. No latency prediction is made for it.
    outside = (counts < fold["training_min_pages"]) | (counts > fold["training_max_pages"])
    return dict(deadline_page_cap=cap, due_groups=len(counts), added=int(counts.sum()),
                modeled_incremental_bytes=int(counts.sum()) * PAGE_BYTES,
                skipped_swaps=int(denied.sum()), clipped_groups=int((denied > 0).sum()),
                fully_skipped_groups=int(((denied > 0) & (counts == 0)).sum()),
                nonempty_groups=int((counts > 0).sum()),
                outside_calibration_groups=int((outside & (counts > 0)).sum()),
                coverage_pct=float(100 * numerator / valid),
                captured_mass_pct=float(100 * captured / ((len(trace)-1) * trace.shape[1] * trace.shape[3])))


def summarize(records):
    summary = {}
    for name in DEADLINES:
        vals = [r["methods"][name] for r in records]
        row = {key: sum(v[key] for v in vals) for key in (
            "added", "modeled_incremental_bytes", "skipped_swaps", "clipped_groups",
            "fully_skipped_groups", "due_groups", "nonempty_groups", "outside_calibration_groups")}
        row["outside_calibration_pct"] = (100 * row["outside_calibration_groups"] / row["nonempty_groups"]
                                           if row["nonempty_groups"] else None)
        for metric in ("coverage_pct", "captured_mass_pct"):
            row[metric] = float(np.mean([v[metric] for v in vals]))
        summary[name] = row
    return summary


def trace_digest(traces):
    digest = hashlib.sha256()
    for tr in traces:
        digest.update(str((tr.capacity, tr.pages.shape)).encode())
        digest.update(tr.pages.astype("<i4").tobytes())
    return digest.hexdigest()


def verify_replay(run, calibration, pack_traces, expected):
    """Validate measured A transfers against each fresh schedule, not just totals."""
    for key in ("gpu", "groups", "layers_per_group", "page_bytes", "kv_heads",
                "gemms", "gemm_size", "repeats", "torch", "cuda"):
        if run[key] != calibration[key]:
            raise ValueError(f"Changed replay configuration: {key}")
    if run["trajectory_sha256"] != trace_digest(pack_traces):
        raise ValueError("Different page trajectory")
    cases = run["records"]
    if len(cases) != len(expected) or len(cases) != len(pack_traces):
        raise ValueError("Incomplete physical replay")
    by_chart = []
    for i, (row, target) in enumerate(zip(cases, expected)):
        a = row["methods"]["A"]
        fields = ("h2d_bytes", "entry_wait_ms", "exposed_wait_ms", "wall_ms")
        if (row["case"] != i or not row["verified"] or row["batch"] != 1 or row["due_pct"] != 100
                or row["updates"] * 4 != target["due_groups"]
                or len(a["repeats"]) != run["repeats"]
                or any(t["h2d_bytes"] != target["modeled_incremental_bytes"] for t in a["repeats"])):
            raise ValueError(f"Physical replay diverged at case {i}")
        stats = {k: float(np.median([t[k] for t in a["repeats"]])) for k in fields}
        if any(stats[k] != a["median"][k] for k in fields):
            raise ValueError("Median disagrees with logged trials")
        by_chart.append(dict(case=i, **stats,
                             mean_entry_ms=stats["entry_wait_ms"] / target["due_groups"]))
    return dict(trajectory_sha256=run["trajectory_sha256"], charts=by_chart,
                totals={k: sum(x[k] for x in by_chart) for k in fields},
                charts_over_020_ms=sum(x["mean_entry_ms"] > .20 for x in by_chart))


def analyze(transport, source, dense, pack_dir=None, measured=None):
    experiment = read_json(transport)
    if (experiment["groups"] != 4 or experiment["kv_heads"] != 8
            or experiment["layers_per_group"] * experiment["page_bytes"] != PAGE_BYTES):
        raise ValueError("Unexpected KV layout")
    cases = sorted((r for r in experiment["records"] if r["batch"] == 1), key=lambda r: r["case"])
    traces = load(source)
    digest = trace_digest(traces)
    if digest != experiment["trajectory_sha256"] or len(cases) != len(traces):
        raise ValueError("Calibration trajectory provenance mismatch")
    points, inputs = [], []
    for i, (tr, case) in enumerate(zip(traces, cases)):
        if (not case["verified"] or case["case"] != i or case["due_pct"] != 100 or case["updates"] <= 0):
            raise ValueError("Expected verified, fully due BS=1 cases")
        observed = case["methods"]["A"]["median"]
        plan = schedule([tr], case["updates"])
        if len(plan.states) != case["updates"] or plan.payload("A") != observed["h2d_bytes"]:
            raise ValueError("Physical payload or number of updates disagrees with replay")
        groups = case["updates"] * 4
        points.append((observed["h2d_bytes"] / (PAGE_BYTES * groups), observed["entry_wait_ms"] / groups))
        old, info = (read_json(folder / f"{i}.json") for folder in (source, dense))
        if (not info["teacher_forced"] or info["sample_every"] != 1
                or any(old[key] != info[key] for key in ("row_idx", "image_sha256", "image_id", "k"))):
            raise ValueError(f"Mismatched calibration and teacher images for case {i}")
        inputs.append(info)
    if len({r["image_sha256"] for r in inputs}) != len(inputs):
        raise ValueError("Repeated calibration image")
    folds, validation = calibrate(points)
    records = []
    packs = {"no_deadline": [], "0.20": []} if pack_dir or measured else {}
    for i, (fold, info) in enumerate(zip(folds, inputs)):
        with np.load(dense / f"{i}.npz", allow_pickle=False) as raw:
            trace = raw["trace"]
        if trace.shape[1:4] != (4, 2, 8) or len(trace) != info["sampled_decode_steps"] + 1:
            raise ValueError("Invalid dense G4 trajectory")
        methods = {}
        for key, limit in DEADLINES.items():
            history = [] if key in packs else None
            methods[key] = simulate(trace, info["k"], fold, limit, history)
            if history is not None:
                tr = Trajectory(np.stack(history), trace.shape[-1]).check()
                if schedule([tr]).payload("A") != methods[key]["modeled_incremental_bytes"]:
                    raise ValueError("Packed payload mismatch")
                packs[key].append(tr)
        records.append(dict(case=i, row=info["row_idx"], k=info["k"], steps=len(trace)-1,
                            trace_sha256=hashlib.sha256(trace.tobytes()).hexdigest(),
                            calibration=fold, methods=methods))
    if pack_dir:
        pack_dir.mkdir(parents=True, exist_ok=False)
        pack(packs["no_deadline"], pack_dir / "no_deadline.npz")
        pack(packs["0.20"], pack_dir / "deadline_020.npz")
    result = {
        "protocol": {
            "calibration": "BS=1 A medians on synthetic KV replay. Unweighted OLS with intercept on "
                           "other charts, one chart held out. x=H2D bytes/(4*updates*16384), "
                           "y=entry wait ms/(4*updates). Errors are predicted minus observed.",
            "scope": "Offline sensitivity only. Validation labels are per-chart means, never individual "
                     "arrivals. A deadline is missed when the mean exceeds it. Physical replays, if "
                     "present, use synthetic payloads and compute, excluding routing and model inference.",
            "simulation": "Independent states on dense Full prefixes. Every 20 steps, keep the highest "
                          "positive score gains per group up to 8*max(1,floor(K/2)) swaps. Clip this "
                          "count to floor((deadline-intercept)/slope), lower bounded by zero. No banked "
                          "credits. Skips are rejected pairs in each policy's own state, not differences "
                          "of aggregate bytes. Per-head K is preserved.",
            "metrics": "Mean of per-chart means over all sampled decode steps, including between refreshes. "
                       "Coverage normalizes by non-anchor visual mass per group; captured_mass_pct uses "
                       "full-context attention per KV head. Modeled payload excludes initialization and "
                       "metadata. Extrapolation flags compare nonempty group counts against training "
                       "chart means, not the unobserved range of individual events.",
            "transport_sha256": hashlib.sha256(transport.read_bytes()).hexdigest(),
            "source_trajectory_sha256": digest, "gpu": experiment["gpu"],
            "interval": INTERVAL, "bytes_per_head_group_page": PAGE_BYTES,
        },
        "validation": validation, "summary": summarize(records), "records": records,
    }
    if measured:
        result["physical_A"] = {
            key: verify_replay(read_json(path), experiment, packs[key],
                               [r["methods"][key] for r in records])
            for key, path in zip(("no_deadline", "0.20"), measured, strict=True)}
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--transport", type=Path, default=Path("outputs/ch4_probe/transport.json"))
    p.add_argument("--source", type=Path, default=Path("outputs/raw/dev8"))
    p.add_argument("--dense", type=Path, default=Path("outputs/raw/layers_a/dense"))
    p.add_argument("--output", type=Path, default=Path("outputs/ch4_probe/arrival.json"))
    p.add_argument("--pack-dir", type=Path, help="New directory for two transport-compatible page packs")
    p.add_argument("--measured", type=Path, nargs=2, metavar=("NO_LIMIT", "LIMIT_020"),
                   help="Verify physical transport reports from both page packs")
    args = p.parse_args()
    result = analyze(args.transport, args.source, args.dense, args.pack_dir, args.measured)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(result["validation"])
    print(result["summary"])
