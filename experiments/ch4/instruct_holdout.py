"""Join private answers locally, after the 7B decisions have been verified."""
from collections import Counter
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from experiments.ch4.budget_dp import optimize, uniform
from experiments.ch4.budget_learn import MODELS, SEEDS
from experiments.ch4.budget_pilot import LANES, atomic_json, digest
from experiments.ch4.budget_report import RULE, _unique
from experiments.ch4.expansion_probe import SIZE
from experiments.ch4.expansion_report import REFERENCE_SHA
from experiments.ch4.instruct_lock import (
    BLOCKS, COUNT, CURVES, PILOT_SHA, POINTS, SWEEP, fingerprint, groups, pilot,
)
from experiments.ch4.instruct_probe import LABELS
from experiments.ch4.instruct_report import native_k, score
from experiments.ch4.instruct_stats import gate, summarize

OUT = Path("outputs/ch4_probe/instruct7b_holdout.json")
LEARNED = tuple(f+"_"+b for f in MODELS for b in BLOCKS)


def score_rows(folder, items, locked):
    blob = (folder/"references.json").read_bytes()
    if digest(blob) != REFERENCE_SHA:
        raise ValueError("Changed reference file")
    refs = json.loads(blob, object_pairs_hook=_unique)["rows"]
    if len(refs) != SIZE or len(items) != SIZE:
        raise ValueError("Missing references or public inputs")
    rows, hashes, history = [], [], []
    for i in range(COUNT, SIZE):
        data = (folder/"instruct7b"/f"{i:03d}.json").read_bytes()
        raw = json.loads(data, object_pairs_hook=_unique)
        hashes.append(digest(data))
        ref, q, t = refs[i], items[i], i-COUNT
        k = native_k(raw)
        if (q["index"] != i or any(ref[key] != v or raw[key] != v for key, v in q.items())
                or not np.array_equal(k, locked["k"][t]) or locked["source"][t] != ref["dataset"]):
            raise ValueError(f"Input mismatch at {i}")
        lanes = raw["results"]
        results = {lab: score(lanes[lab], ref, lanes["F"], lanes["R083"]) for lab in LABELS}
        history.append(lanes["R083"]["first_reply"].strip().lower() == "no")
        rows.append(dict(dataset=ref["dataset"], task=ref["task"], rule_label=RULE[ref["task"]],
                         question_label=LANES[locked["tier"][t]], visual=raw["visual"],
                         k=k, results=results))
    if fingerprint(hashes) != locked["raw_sha256"]:
        raise ValueError("Generation records changed after lock")
    return rows, np.array(history)


def comparison_weights(point, choices, k, source, y):
    """Use held-out labels exclusively for hindsight bounds. Random is an exact expectation."""
    curve = point.startswith("curve_")
    names = CURVES if curve else (*LEARNED, "adapted_rule", "prior")
    if set(choices) != set(names):
        raise ValueError("Incomplete comparison")
    weights = {}
    for name, a in choices.items():
        if (a.shape != (len(SEEDS), len(k)) or a.dtype.kind not in "iu"
                or a.min() < 0 or a.max() >= 4):
            raise ValueError("Expected one choice per question per seed")
        weights[name] = np.eye(4)[a]
    for key in (("random", "oracle") if curve else ("random", "oracle", "oracle_cap")):
        weights[key] = np.full((len(SEEDS), len(k), 4), np.nan)
    for s, seed in enumerate(SEEDS):
        for idx, total, peak in groups(point, k, source, seed):
            cost = k[idx, :4]
            if s == 0:
                weights["random"][:, idx] = uniform(cost, total, peak)
            for name in ("oracle", "oracle_cap"):
                if name not in weights:
                    continue
                lanes = optimize(cost, y[idx, :4], total, peak, exact=name == "oracle")
                weights[name][s, idx] = np.eye(4)[lanes]
            best = (weights["oracle"][s, idx]*y[idx, :4]).sum()
            for name, w in weights.items():
                selected = w[s, idx]
                gain = (selected*y[idx, :4]).sum()
                if name == "oracle_cap":
                    if gain < best:
                        raise ValueError("Relaxing the budget reduced the optimum")
                    continue
                if (not np.isclose((selected*cost).sum(), total, rtol=0, atol=1e-7)
                        or (cost[selected > 0] > peak).any() or gain > best+1e-7):
                    raise ValueError(f"Unmatched resources or invalid bound for {name}")
    return weights


def frontier(choices, k, source, y, rows):
    payload = np.array([[r["results"][l]["pcie_bytes"] for l in LANES[:4]] for r in rows])
    points = []
    for label in SWEEP:
        point = "curve_"+label
        methods = comparison_weights(point, choices[point], k, source, y)
        metrics = {name: dict(accuracy=float((w*y[:, :4]).sum(2).mean()),
                              mean_pcie_mib=float((w*payload).sum(2).mean()/2**20))
                   for name, w in methods.items()}
        batches = [dict(total=total, peak=peak) for _, total, peak in groups(point, k, source, SEEDS[0])]
        points.append(dict(target=label, batches=batches, methods=metrics))
    return points


def gain_metrics(p, y, low, high):
    """Discriminate actual benefit, and compare ranking between questions on one image."""
    gain = y[:, high]-y[:, low]
    diff = gain[::2]-gain[1::2]
    predicted = p[:, :, high]-p[:, :, low]
    order = (predicted[:, ::2]-predicted[:, 1::2])*diff
    concordance = (.5+.5*np.sign(order[:, diff != 0])).mean(1) if diff.any() else None
    both = 0 < (gain > 0).sum() < len(gain)
    return dict(gained=int((gain > 0).sum()), lost=int((gain < 0).sum()),
                gain_mse=float(((predicted-gain)**2).mean()),
                auc=[float(roc_auc_score(gain > 0, v)) for v in predicted] if both else None,
                informative_pairs=int((diff != 0).sum()),
                pair_accuracy=concordance.tolist() if diff.any() else None)


def diagnostics(weights, y, history, rows):
    tasks = np.array([r["task"] for r in rows])
    source = np.array([r["dataset"] for r in rows])
    # Inspect potential bias of the neutral first-turn response and transcription difficulty.
    masks = {"history_no": history, "history_other": ~history,
             "ordered_table": (source == "TabMWP") & (tasks == "complex")}
    result = {}
    for tag, mask in masks.items():
        if not mask.any():
            result[tag] = dict(n=0)
            continue
        scores = {}
        for label in LABELS:
            lanes = [r["results"][label] for r, keep in zip(rows, mask) if keep]
            scores[label] = dict(correct=sum(x["correct"] for x in lanes),
                                 truncated=sum(x["truncated"] for x in lanes))
        for point, decisions in weights.items():
            scores[point+"_early"] = float((decisions["lr_early"][:, mask]*y[mask, :4]).sum((1, 2)).mean())
        result[tag] = dict(n=int(mask.sum()), scores=scores)
    return result


def evaluate(folder, items, choices, locked, signature, overhead):
    if set(choices) != set(POINTS) | {"curve_"+p for p in SWEEP}:
        raise ValueError("Expected both budgets, both source controls and the complete sweep")
    rows, history = score_rows(folder, items, locked)
    source, k = locked["source"], locked["k"]
    y = np.array([[r["results"][l]["correct"] for l in LANES] for r in rows], dtype=int)
    weights = {point: comparison_weights(point, choices[point], k, source, y) for point in POINTS}
    report = summarize(rows, weights)
    report["gate"] = gate(report["points"])
    report["curve"] = frontier(choices, k, source, y, rows)
    report["diagnostics"] = diagnostics(weights, y, history, rows)
    report["probabilities"] = {key: dict(
        brier=((locked[key]-y[:, :4])**2).mean((0, 1)).tolist(),
        r083_to_r30=gain_metrics(locked[key], y, 0, 2),
        r20_to_r50=gain_metrics(locked[key], y, 1, 3)) for key in (*LEARNED, "prior")}
    report["profile"] = overhead
    env = pilot()["evidence"]
    report["evidence"] = dict(env, pilot_sha256=PILOT_SHA, development=locked["fit_id"],
                              raw_sha256=locked["raw_sha256"], features_sha256=locked["features_sha256"],
                              decisions=signature)
    report["protocol"] = dict(
        train=[0, COUNT], holdout=[COUNT, SIZE], ranges="zero based, stop exclusive",
        seeds=SEEDS, labels=LANES, control="all_pages", primary="R20 lr_early vs_fixed and vs_rule",
        correction="Holm on the two primary p_exact values only. See gate for adjusted p.",
        inputs="Early normalized layer-3 question state, text, length, first directory only. No refits on holdout.",
        scoring="Normalized whole answer, truncations incorrect. Local metrics, not official benchmarks.",
        training="Only 30 development labels per tier. Seeds vary initialization and tie order, not test images.",
        budget="Exact K and fixed-tier peak per batch. source_ also fixes source totals. Only oracle_cap may underspend.",
        curve="Seven exact totals with one peak per batch equal to the batch maximum R50 K.",
        missed="Selected tier wrong and any higher routable tier correct.",
        costs="Second turn only. KV includes directory. PCIe counts gathered tensor bytes. Full has no refills.",
        timing="Only six physical lanes timed. Adaptive means replay them without online prediction or allocation.",
        cpu="One request with PCA and sklearn prediction. Excludes backbone, feature extraction and allocation.",
        by_source=Counter(r["dataset"] for r in rows), by_task=Counter(r["task"] for r in rows))
    # Redacted numeric outcomes only, no raw tokens, questions, images or reference strings.
    report["records"] = rows
    report["selected"] = {p: {name: decisions.tolist() for name, decisions in choices[p].items()}
                          for p in POINTS}
    atomic_json(OUT, report)
    print("Fixed", {key: v["correct"] for key, v in report["fixed"].items()})
    print("Gate", report["gate"])
    for p in POINTS:
        print(p, {name: round(m["correct"], 3) for name, m in report["points"][p]["methods"].items()})
    from experiments.ch4.instruct_plot import plot
    plot(report, OUT.with_suffix(".png"))
