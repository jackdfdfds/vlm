"""Offline analysis for the paired Dev probe. Requires only NumPy."""
import argparse
import json
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path

import numpy as np


def extract(text, eos):
    if not eos or "</think>" not in text:
        return ""
    final = text.rsplit("</think>", 1)[-1].strip()
    parts = re.split(r"(?i)final\s+answer\s*[:：]", final)
    answer = parts[-1].strip(" \n*$").rstrip(".").strip(" *$")
    return re.sub(r"^\\boxed\{(.*)\}$", r"\1", answer).strip()


def exact(answer, gold):
    def clean(x):
        return " ".join(x.casefold().split()).strip(" $")
    a, b = clean(answer), clean(gold)
    if not a or not b:
        return False
    try:
        return Decimal(a) == Decimal(b)
    except InvalidOperation:
        return a == b


def exchanges(old, new, scores, mass):
    """Pair strongest incoming and weakest evicted pages within each KV head."""
    rows = []
    for src, dst, s, m in zip(old, new, scores, mass):
        inc = np.setdiff1d(dst, src)
        out = np.setdiff1d(src, dst)
        inc = inc[np.argsort(-s[inc])]
        out = out[np.argsort(s[out])]
        rows.append((s[inc] - s[out], m[inc] - m[out]))
    return rows


def screen(trace, k):
    """Trace axes: checkpoint, group, [directory, Full mass], head, page."""
    if trace.ndim != 5 or trace.shape[2] != 2 or not 0 < k <= trace.shape[-1]:
        raise ValueError("Bad trace dimensions or page budget")
    if not np.isfinite(trace).all() or (trace < 0).any():
        raise ValueError("Bad probability mass")
    scores, masses = trace[:, :, 0], trace[:, :, 1]
    pages = np.argsort(-scores, axis=-1, kind="stable")[..., :k]
    pairs, demand, fixed, shared, coverage = [], [], [], [], []
    # Counterfactual single-checkpoint comparisons, always from P20's old set.
    for t in range(1, len(trace)):
        for g, (s, mass) in enumerate(zip(scores[t], masses[t])):
            old, new = pages[t-1, g], pages[t, g]
            rows = exchanges(old, new, s, mass)
            demand.append([len(ds) for ds, _ in rows])
            if mass.sum() > 1e-9:
                coverage.append([float(np.take_along_axis(mass, p, 1).sum() / mass.sum())
                                 for p in (pages[0, g], old, new)])
            m = max(1, k // 2)
            chosen = [(ds, dm) for a, b in rows for ds, dm in zip(a[:m], b[:m])]
            pool = [(ds, dm) for a, b in rows for ds, dm in zip(a, b)]
            pairs.extend(pool)
            fixed.append(sum(float(v) for _, v in chosen))
            best = sorted(pool, key=lambda p: -p[0])[:len(chosen)]
            shared.append(sum(float(v) for _, v in best))
    if not demand:
        return {"groups": 0}
    d = np.asarray(demand)
    corr = None
    if len(pairs) > 1 and np.all(np.std(pairs, axis=0) > 0):
        corr = float(np.corrcoef(np.asarray(pairs).T)[0, 1])
    return dict(groups=len(d), swaps=len(pairs), mean_demand=float(d.mean()),
                mean_head_range=float(np.ptp(d, axis=1).mean()),
                different=float((np.ptp(d, axis=1) > 0).mean()),
                delta_r=corr, positive=float(np.mean([v > 0 for _, v in pairs])) if pairs else None,
                coverage=np.mean(coverage, axis=0).tolist() if coverage else None,
                fixed_gain=float(np.mean(fixed)/d.shape[1]),
                shared_gain=float(np.mean(shared)/d.shape[1]))


def analyze(folder, count):
    if not 1 <= count <= 200:
        raise ValueError("Expected 1 to 200 Dev images")
    records = []
    seen = set()
    methods = ("F", "T", "E", "P10", "P20", "P40")
    for i in range(count):
        item = json.loads((folder / f"{i}.json").read_text(encoding="utf-8"))
        if item["image_sha256"] in seen:
            raise ValueError("Repeated image")
        seen.add(item["image_sha256"])
        with np.load(folder / f"{i}.npz") as arrays:
            diag = screen(arrays["trace"], item["k"])
            changes = arrays["changes"]
            if (changes.ndim != 2 or changes.shape[1] != 3 or
                    np.any(changes[:, 0] < 0) or np.any(changes[:, 0] > item["k"] * arrays["trace"].shape[3])
                    or not np.isin(changes[:, 2], [2, 3, 4, 5]).all()):
                raise ValueError("Invalid page-change log")
            expected = (len(item["results"]["F"]["tokens"]) - 1) // 20 + 1
            if len(arrays["trace"]) != expected:
                raise ValueError("Incomplete Full trajectory")
        results = {}
        for j, label in enumerate(methods):
            v = item["results"][label]
            n = len(v["tokens"])
            if n == 0 or (not v["eos"] and n != item["limit"]):
                raise ValueError("Unexpected early termination")
            pred = extract(v["text"], v["eos"])
            subset = changes[changes[:, 2] == j]
            period = (0, 0, 1, 10, 20, 40)[j]
            steps = np.arange(period, n, period) if period else []
            if not np.array_equal(subset[:, 1], np.repeat(steps, 4)):
                raise ValueError(f"Wrong refresh sequence {i}/{label}")
            results[label] = dict(n=n, eos=v["eos"], parsed=bool(pred),
                                  hit=exact(pred, item["answer"]), added=int(subset[:, 0].sum()))
        records.append(dict(row=item["row_idx"], k=item["k"], diagnostics=diag, results=results))
    summary = {}
    for label in methods:
        rows = [r["results"][label] for r in records]
        summary[label] = {key: sum(r[key] for r in rows) for key in rows[0]}
    return dict(count=count, totals=summary, records=records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = analyze(args.folder, args.count)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(report["totals"])
