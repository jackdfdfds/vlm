"""Paired, local (non-official) CharXiv quality diagnostics for probe JSON shards.

Example:
    python -m experiments.ch4.quality_report shard0 shard1 --count 8 --seeds 1 \
        --labels F T E P10 P20 P40 --baseline outputs/raw/dev8 --output quality.json
    python -m experiments.ch4.quality_report --sensitivity outputs/ch4_probe/quality_dev32_8192.json

Each input directory contains per-sample JSON files, not nested subdirectories.
An explicit per-method {"error": "OOM"} counts as a failed generation. A missing
record is a data error. Pass the expected count and method list to detect omissions
that affect every shard. A seed here is the actual sample seed (e.g. 42+i).
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from decimal import Decimal
import hashlib
import inspect
from itertools import combinations
import json
from math import comb
from pathlib import Path
import re
import sys

import numpy as np

from experiments.ch4.analyze_probe import exact, extract


_NUMBER = re.compile(
    r"([+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*(%?)"
)
_SYMBOLS = {"in": "∈", "le": "≤", "leq": "≤", "ge": "≥", "geq": "≥",
            "times": "×", "pm": "±", "tau": "τ", "alpha": "α", "beta": "β"}


def _normalize(text):
    text = text.strip().strip("$").strip()
    text = text.replace("−", "-").replace(r"\%", "%")
    text = re.sub(r"\\([A-Za-z]+)", lambda m: _SYMBOLS.get(m[1], m[0]), text)
    text = re.sub(r"\s*([∈≤≥×±=,\[\]])\s*", r"\1", text)
    return " ".join(text.casefold().split())


def format_match(prediction, answer, question):
    """Strict score plus presentation equivalences, never fuzzy substring credit.

    A single variable assignment may match a bare number only if the question
    contains that variable as a standalone token. Preserve units and percentages.
    """
    if not prediction.strip() or not answer.strip():
        return False
    if exact(prediction, answer):
        return True
    pred, gold = _normalize(prediction), _normalize(answer)
    if pred and pred == gold:
        return True
    assignment = re.fullmatch(r"([^\W\d_])=(.+)", pred)
    if assignment and re.search(rf"(?<!\w){assignment[1]}(?!\w)", _normalize(question)):
        pred = assignment[2]
    a, b = _NUMBER.fullmatch(pred), _NUMBER.fullmatch(gold)
    if not a or not b or a[2] != b[2]:
        return False
    return Decimal(a[1].replace(",", "")) == Decimal(b[1].replace(",", ""))


def score(value, answer, question, limit):
    """Truncation, missing final text and explicit execution errors all score zero."""
    if not isinstance(value, dict):
        raise ValueError("Bad method record")
    if value.get("error"):
        return dict(error=str(value["error"]), tokens=0, eos=False, truncated=False,
                    think_end=False, parsed=False, strict=False, reviewed=False)
    tokens, eos, text = value["tokens"], value["eos"], value["text"]
    if (not isinstance(text, str) or type(eos) is not bool or not isinstance(tokens, list)
            or not 0 < len(tokens) <= limit or not eos and len(tokens) != limit
            or any(type(t) is not int or t < 0 for t in tokens)):
        raise ValueError("Invalid generation or inconsistent length/stop reason")
    pred = extract(text, eos)
    return dict(error=None, tokens=len(tokens), eos=eos, truncated=not eos,
                think_end="</think>" in text, parsed=bool(pred), strict=exact(pred, answer),
                reviewed=format_match(pred, answer, question))


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return obj


def _identity(item):
    return tuple(item[key] for key in ("image_id", "image_sha256", "question", "answer"))


def load_shards(folders, count=None, seeds=1, labels=None):
    """Merge disjoint method shards. No duplicate methods or silent intersections."""
    records, identities, images, repeats = {}, {}, {}, Counter()
    limits, protocols = set(), set()
    if seeds <= 0 or labels is not None and len(labels) != len(set(labels)):
        raise ValueError("Expected positive seed count and unique method names")
    for folder in folders:
        files = sorted(folder.glob("*.json"))
        if not files:
            raise ValueError(f"No sample files in {folder}")
        for path in files:
            try:
                item = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=_unique)
                row, seed, limit = item["row_idx"], item["seed"], item["limit"]
                if any(type(x) is not int or x < 0 for x in (row, seed, limit)) or not limit:
                    raise ValueError("Invalid row/seed/limit")
                identity = _identity(item)
                if (not all(isinstance(s, str) and s.strip() for s in identity)
                        or not re.fullmatch("[a-fA-F0-9]{64}", item["image_sha256"])):
                    raise ValueError("Missing chart identity, question or gold")
                if identities.setdefault(row, identity) != identity:
                    raise ValueError("Inconsistent metadata across seeds")
                if images.setdefault(item["image_sha256"].lower(), row) != row:
                    raise ValueError("Same image attached to different rows")
                limits.add(limit)
                protocols.add(tuple(json.dumps(item.get(key), sort_keys=True) for key in
                                    ("gpu", "split", "model", "sampling", "seed_mode", "fit_sha256")))
                key = row, seed
                values = item["results"]
                if not isinstance(values, dict) or not values or not all(k.strip() for k in values):
                    raise ValueError("Missing method records")
                if "Window" in values and not re.fullmatch("[0-9a-f]{64}", item.get("fit_sha256") or ""):
                    raise ValueError("Missing or invalid Window fit hash")
                if key in records:
                    prior = records[key]
                    if prior["results"].keys() & values.keys():
                        raise ValueError("Duplicate (row, seed, method)")
                    if any(prior.get(k) != item.get(k) for k in ("history", "k", "visual")):
                        raise ValueError("Different histories or budgets for method shards")
                    if not prior.get("history"):
                        raise ValueError("Cannot pair shards without history")
                    prior["results"].update(values)
                else:
                    records[key] = item
                    repeats[row] += 1
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"{path}: {exc}") from exc
    if len(protocols) != 1:
        raise ValueError("Cannot pool different devices, splits, models or sampling protocols")
    if len(limits) != 1:
        raise ValueError("Expected one generation limit per run")
    if count is not None and len(identities) != count:
        raise ValueError(f"Expected {count} charts, found {len(identities)}")
    if set(repeats.values()) != {seeds}:
        raise ValueError(f"Expected {seeds} seeds per chart, found {dict(repeats)}")
    expected = set(labels or next(iter(records.values()))["results"])
    for key, item in records.items():
        if set(item["results"]) != expected:
            raise ValueError(f"Inconsistent method set at {key}, expected {sorted(expected)}")
    return dict(sorted(records.items()))


def paired(deltas, draws=5000, random_seed=42):
    """Average seeds per chart, then bootstrap paper clusters with equal chart weight.

    Columns are paired differences of per-sample binary indicators. The unit
    reported is percentage points. CIs are marginal percentile intervals, not
    multiplicity-adjusted. A single paper cannot support an interval.
    """
    charts = defaultdict(list)
    for paper, row, diff in deltas:
        charts[paper, row].append(diff)
    papers = defaultdict(list)
    for (paper, row), values in sorted(charts.items()):
        papers[paper].append(np.mean(values, axis=0))
    sums = np.array([np.sum(v, axis=0) for v in papers.values()]) * 100
    sizes = np.array([len(v) for v in papers.values()])
    mean = sums.sum(axis=0) / sizes.sum()
    result = dict(charts=len(charts), papers=len(papers), pairs=len(deltas))
    intervals = None
    if len(papers) > 1:
        rng = np.random.default_rng(random_seed)
        samples = []
        for i in range(0, draws, 256):
            ix = rng.integers(len(papers), size=(min(256, draws-i), len(papers)))
            samples.append(sums[ix].sum(axis=1) / sizes[ix].sum(axis=1, keepdims=True))
        intervals = np.quantile(np.concatenate(samples), (0.025, 0.975), axis=0)
    for j, metric in enumerate(("strict", "reviewed", "truncated")):
        result[metric] = dict(delta_pp=float(mean[j]),
                              ci95_pp=None if intervals is None else intervals[:, j].tolist())
    return result


def _summarize(rows):
    total = {k: sum(v[k] for v in rows)
             for k in ("eos", "think_end", "truncated", "parsed", "strict", "reviewed", "tokens")}
    total.update(n=len(rows), failed=sum(v["error"] is not None for v in rows))
    for key in ("strict", "reviewed", "truncated", "parsed"):
        total[key + "_pct"] = 100 * total[key] / len(rows)
    return total


def _compare(pairs, draws, rng_seed):
    diffs = [(paper, row, [int(a[k]) - int(b[k]) for k in ("strict", "reviewed", "truncated")])
             for paper, row, a, b in pairs]
    out = paired(diffs, draws, rng_seed)
    out["both_eos"] = sum(a["eos"] and b["eos"] for _, _, a, b in pairs)
    for key in ("strict", "reviewed"):
        out[key]["wins"] = sum(a[key] > b[key] for _, _, a, b in pairs)
        out[key]["losses"] = sum(a[key] < b[key] for _, _, a, b in pairs)
    return out


def _baseline(records, baseline, scores, draws, rng_seed):
    """Compare a short run only on matching rows/seeds, with token-prefix audit."""
    if not baseline.keys() <= records.keys():
        raise ValueError("Missing baseline row or seed in current run")
    methods = sorted(set(next(iter(records.values()))["results"]) &
                     set(next(iter(baseline.values()))["results"]))
    if not methods:
        raise ValueError("No common methods for baseline")
    same_history = 0
    pairs = defaultdict(list)
    matched, recovered = Counter(), Counter()
    for key, old in baseline.items():
        new = records[key]
        if _identity(old) != _identity(new) or new["limit"] <= old["limit"]:
            raise ValueError(f"Invalid baseline identity or limits at {key}")
        matched_history = bool(old.get("history")) and old["history"] == new.get("history")
        same_history += matched_history
        for name in methods:
            before, after = old["results"][name], new["results"][name]
            a = scores[key][name]
            b = score(before, old["answer"], old["question"], old["limit"])
            pairs[name].append((old["image_id"], key[0], a, b))
            if (matched_history and not a["error"] and not b["error"]
                    and before["tokens"] == after["tokens"][:b["tokens"]]):
                matched[name] += 1
                recovered[name] += b["truncated"] and a["eos"]
    results = {}
    for name in methods:
        results[name] = dict(previous=_summarize([b for _, _, _, b in pairs[name]]),
                             current=_summarize([a for _, _, a, _ in pairs[name]]),
                             prefix_matches=matched[name], same_prefix_recovered=recovered[name],
                             change=_compare(pairs[name], draws, rng_seed))
    return dict(limit=next(iter(baseline.values()))["limit"], matched=len(baseline),
                same_history=same_history, methods=results)


def diagnostics(records, scores, methods):
    """Length sensitivity on the same sample path. Never score a truncated answer."""
    limit = next(iter(records.values()))["limit"]
    limits = [cap for cap in (2048, 4096, 8192) if cap < limit] + [limit]
    by_method = {}
    for name in methods:
        at_cap, repeats, swaps = {}, [], []
        for key, item in records.items():
            result = item["results"][name]
            if "added" in result:
                swaps.append(result["added"])
            if scores[key][name]["truncated"]:
                suffix = result["tokens"][-256:]
                if len(suffix) >= 4:
                    grams = list(zip(suffix, suffix[1:], suffix[2:], suffix[3:]))
                    repeats.append(1 - len(set(grams)) / len(grams))
        values = [v[name] for v in scores.values()]
        for cap in limits:
            complete = [v for v in values if v["eos"] and v["tokens"] <= cap]
            at_cap[str(cap)] = dict(
                truncated=sum(v["truncated"] or v["tokens"] > cap for v in values),
                strict=sum(v["strict"] for v in complete), reviewed=sum(v["reviewed"] for v in complete))
        by_method[name] = dict(
            prefix_limits=at_cap, truncated_before_think_end=sum(
                v["truncated"] and not v["think_end"] for v in values),
            truncated_tail_4gram_repeat_mean=float(np.mean(repeats)) if repeats else None,
            added_head_group_pages=sum(swaps) if len(swaps) == len(values) else None)
    peaks = [d.get("peak_bytes", d.get("peak_allocated_bytes")) for d in records.values()]
    peaks = [p for p in peaks if p is not None]
    first = next(iter(records.values()))
    return dict(gpu=first.get("gpu"), split=first.get("split"), measured_peaks=len(peaks),
                max_allocated_bytes=max(peaks, default=None),
                all_methods_eos=sum(all(v["eos"] for v in r.values()) for r in scores.values()),
                methods=by_method)


def report(records, baseline=None, draws=5000, random_seed=42):
    if draws < 1:
        raise ValueError("Positive number of bootstrap draws required")
    reference = {"E": 1, "T": 2, "F": 3}
    methods = sorted(next(iter(records.values()))["results"],
                     key=lambda name: (reference.get(name, 0), name))
    scores, rows = {}, []
    for key, item in records.items():
        scores[key] = {k: score(item["results"][k], item["answer"], item["question"], item["limit"])
                       for k in methods}
        rows.append(dict(row=key[0], seed=key[1], paper=item["image_id"], results=scores[key]))
    summary = {name: _summarize([r[name] for r in scores.values()]) for name in methods}
    comparisons = []
    for left, right in combinations(methods, 2):
        # Report the intervention minus controls, where applicable.
        pairs = [(r["paper"], r["row"], r["results"][left], r["results"][right]) for r in rows]
        comparisons.append(dict(left=left, right=right, **_compare(pairs, draws, random_seed)))
    source = Path(__file__).read_text(encoding="utf-8") + inspect.getsource(exact) + inspect.getsource(extract)
    output = dict(protocol="local-charxiv-v1 (not official); all planned pairs incl. failures",
                  scorer_sha256=hashlib.sha256(source.encode()).hexdigest(),
                  limit=next(iter(records.values()))["limit"], pairs=len(rows),
                  charts=len({r["row"] for r in rows}), papers=len({r["paper"] for r in rows}),
                  bootstrap=dict(draws=draws, seed=random_seed, unit="paper", adjusted=False),
                  totals=summary, comparisons=comparisons, records=rows,
                  diagnostics=diagnostics(records, scores, methods))
    first = next(iter(records.values()))
    if first.get("fit_sha256"):
        output["fit_sha256"] = first["fit_sha256"]
    if baseline is not None:
        output["baseline"] = _baseline(records, baseline, scores, draws, random_seed)
    return output


def _mcnemar_exact(wins, losses):
    """Two-sided conditional binomial test. No discordant pairs gives p=1."""
    n = wins + losses
    tail = sum(comb(n, i) for i in range(min(wins, losses) + 1))
    return min(1.0, 2 * tail / (2 ** n))


def sensitivity(quality):
    """Recount saved binary outcomes. The post-hoc parsed subset is descriptive only.

    The exact paired test assumes independent pairs, so reject reports with
    multiple seeds per chart or multiple charts from the same paper.
    """
    methods = ("P20", "T", "E", "F")
    metrics = ("strict", "reviewed")
    rows = quality["records"]
    n = len(rows)
    if not n or any(quality[key] != n for key in ("pairs", "charts", "papers")):
        raise ValueError("Expected complete records, one pair per chart and paper")
    if len({r["row"] for r in rows}) != n or len({r["paper"] for r in rows}) != n:
        raise ValueError("Duplicate chart or paper in sensitivity analysis")
    for row in rows:
        if not isinstance(row["results"], dict):
            raise ValueError(f"Missing method records on row {row['row']}")
        for name in methods:
            v = row["results"].get(name)
            if not isinstance(v, dict) or any(
                    type(v.get(k)) is not bool for k in ("parsed", *metrics)):
                raise ValueError(f"Missing or invalid {name} flags on row {row['row']}")
            if not v["strict"] <= v["reviewed"] <= v["parsed"]:
                raise ValueError(f"Inconsistent {name} flags on row {row['row']}")

    def counts(group):
        return {key: {name: sum(r["results"][name][key] for r in group) for name in methods}
                for key in metrics}

    shared = [r for r in rows if all(r["results"][m]["parsed"] for m in methods)]
    comparisons = {}
    for control in methods[1:]:
        comparisons[control] = {}
        for key in metrics:
            diffs = Counter(r["results"]["P20"][key] - r["results"][control][key] for r in rows)
            wins, losses = diffs[1], diffs[-1]
            comparisons[control][key] = dict(
                wins=wins, losses=losses, ties=diffs[0], delta_pp=100 * (wins - losses) / n,
                mcnemar_two_sided_p=_mcnemar_exact(wins, losses))
    return dict(all_pairs=dict(n=n, **counts(rows), P20_minus=comparisons, adjusted=False),
                common_parsed=dict(n=len(shared), **counts(shared),
                                   rows=sorted(r["row"] for r in shared)))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(description=__doc__)
    if argv and argv[0].split("=", 1)[0] == "--sensitivity":
        parser.add_argument("--sensitivity", type=Path, required=True, metavar="QUALITY_JSON")
        path = parser.parse_args(argv).sensitivity
        try:
            quality = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=_unique)
            print(json.dumps(sensitivity(quality), indent=2, allow_nan=False))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            parser.error(f"{path}: {exc}")
        return
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--count", type=int, required=True, help="expected distinct images")
    parser.add_argument("--seeds", type=int, default=1, help="expected runs per image")
    parser.add_argument("--labels", nargs="+", help="expected complete set of methods")
    parser.add_argument("--baseline", type=Path, nargs="+", help="shorter probe shard directories")
    parser.add_argument("--draws", type=int, default=5000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    records = load_shards(args.folders, args.count, args.seeds, args.labels)
    baseline = load_shards(args.baseline, seeds=args.seeds) if args.baseline else None
    output = report(records, baseline, args.draws)
    sources = args.folders + (args.baseline or [])
    if args.output.resolve().parent in {p.resolve() for p in sources}:
        parser.error("Keep the report outside the raw sample folders")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(output["totals"], indent=2))


if __name__ == "__main__":
    main()
