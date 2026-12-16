"""Validate the paired Dev 128..159 experiment and publish numeric reports.

python -m experiments.ch4.phase_report --answers outputs/raw/phase/panswers \
    --layers outputs/raw/phase/players --out outputs/ch4_probe/phase
"""
import argparse
import json
from pathlib import Path
import re

from experiments.ch4 import phase_boundaries, phase_replay, quality_report


INDICES = range(128, 160)
LABELS = ("F", "P20", "EMA8", "Even", "Focus3", "Focus4")
TEMPORAL = Path(__file__).resolve().parents[2] / "outputs/ch4_probe/temporal"
PREVIOUS = (TEMPORAL / "discovery.json", TEMPORAL / "replay.json")


def _read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=quality_report._unique)


def _sha(value):
    if not isinstance(value, str) or not re.fullmatch("[0-9a-fA-F]{64}", value):
        raise ValueError("Expected a SHA-256 digest")
    return value.lower()


def _identifiers(row):
    """Older temporal reports hashed only the four entry layers."""
    if type(row["row"]) is not int or not isinstance(row["paper"], str) or not row["paper"].strip():
        raise ValueError("Invalid row or paper")
    return {("row", row["row"]), ("paper", row["paper"].strip()),
            ("image", _sha(row["image_sha256"])),
            ("trace", _sha(row["trace_sha256"])),
            ("trace", _sha(row.get("entry_trace_sha256", row["trace_sha256"])))}


def _validate_pair(i, answer, layer):
    if (answer["split"] != "dev" or answer["limit"] != 4096 or answer["seed"] != 42 + i
            or answer.get("base_seed", 42) != 42 or answer.get("seed_mode", "legacy") != "legacy"
            or answer.get("fit_sha256") or tuple(answer["results"]) != LABELS):
        raise ValueError("Wrong split, generation settings or lane order")
    k = answer["k"]
    if (type(k) is not int or k < 1 or type(layer["index"]) is not int or layer["index"] != i
            or layer["paper"] != answer["image_id"] or layer["row"] != answer["row_idx"]
            or layer["image_sha256"] != answer["image_sha256"] or layer["k"] != k):
        raise ValueError("Chart, index or capacity mismatch")
    results = answer["results"]
    for name, item in results.items():
        if item.get("error") or not item.get("tokens"):
            raise ValueError("Missing generation")
        steps = len(item["tokens"]) - 1
        decisions = 0 if name == "F" else (4 * (steps // 20) if name in ("P20", "EMA8")
                                           else 2 * (steps // 10))
        if type(item["added"]) is not int or not 0 <= item["added"] <= decisions * 8 * k:
            raise ValueError("Impossible logical page count")
    if layer["tokens"] != min(512, len(results["F"]["tokens"]) - 1):
        raise ValueError("Replay length does not match Full")
    for length, lanes in ((1, LABELS), (10, LABELS[1:]), (20, ("P20", "EMA8")),
                          (20, ("Even", "Focus3"))):
        if len({tuple(results[name]["tokens"][:length]) for name in lanes}) != 1:
            raise ValueError(f"Different first {length} tokens before routing divergence")


def _validate_metrics(row):
    # Both numerical reporters include per-chart input dictionaries in their
    # output. Reject extra fields at every such level before publishing them.
    if set(row) != {"index", "row", "paper", "image_sha256", "k", "tokens", "methods",
                    "trace_sha256", "entry_trace_sha256", "zero_mass_layer_steps", "boundaries"}:
        raise ValueError("Unexpected layer record fields")
    if (any(type(row[key]) is not int for key in ("tokens", "k", "zero_mass_layer_steps"))
            or not 0 <= row["zero_mass_layer_steps"] <= 32 * row["tokens"]):
        raise ValueError("Invalid step or page count")
    for metrics in row["methods"].values():
        if (set(metrics) != {*phase_replay.METRICS, "added", "group_decisions", "group_coverage_pct"}
                or any(type(metrics[key]) is not int for key in ("added", "group_decisions"))
                or any(type(metrics[key]) not in (float, int) for key in phase_replay.METRICS)):
            raise ValueError("Unexpected replay metrics")
        groups = metrics["group_coverage_pct"]
        if (not isinstance(groups, list) or len(groups) != 4 or
                any(v is not None and not 0 <= v <= 100.01 for v in groups)):
            raise ValueError("Invalid group coverage")
    candidates = row["boundaries"]["candidates"]
    if set(candidates) != set(phase_boundaries.LAYOUTS):
        raise ValueError("Incomplete set of layer layouts")
    for label, rules in candidates.items():
        if set(rules) != set(phase_boundaries.RULES):
            raise ValueError("Missing boundary policy")
        for rule in rules:
            metrics = phase_boundaries._check(row, label, rule)
            if set(metrics) != {"coverage_pct", "added", "modeled_incremental_bytes"}:
                raise ValueError("Unexpected boundary metrics")


def _quality(samples):
    result = quality_report.report(samples)
    n = result["pairs"]
    if n != result["charts"] or n != result["papers"]:
        raise ValueError("Exact paired tests require one chart and seed per paper")
    # Per 1,000 decode inputs, excluding the first token sampled from prefill.
    # These logical swaps follow each lane's own output, not a common trace.
    for name, summary in result["totals"].items():
        swaps = result["diagnostics"]["methods"][name]["added_head_group_pages"]
        inputs = summary["tokens"] - n
        summary["added_pages_per_1000_inputs"] = 1000 * swaps / inputs if inputs else None
    for pair in result["comparisons"]:
        a, b = pair["left"], pair["right"]
        for key in ("strict", "reviewed", "truncated"):
            metric = pair[key]
            deltas = [int(r["results"][a][key]) - int(r["results"][b][key])
                      for r in result["records"]]
            pos, neg = deltas.count(1), deltas.count(-1)
            metric["left_only"], metric["right_only"] = pos, neg
            metric["mcnemar_exact_two_sided_p"] = quality_report._mcnemar_exact(pos, neg)
    return result


def reports(answers, layers, previous=PREVIOUS):
    expected = {f"{i}.json" for i in INDICES}
    for folder in (answers, layers):
        if {p.name for p in folder.glob("*.json")} != expected:
            raise ValueError(f"Expected exactly Dev indices 128..159 in {folder}")
    seen = set()
    for path in previous:
        old = _read(path)["records"]
        if not old:
            raise ValueError("Empty previous experiment")
        for record in old:
            seen.update(_identifiers(record))
    samples = quality_report.load_shards([answers], count=len(INDICES), labels=LABELS)
    records = []
    for i in INDICES:
        try:
            answer = _read(answers / f"{i}.json")
            row = _read(layers / f"{i}.json")
            _validate_pair(i, answer, row)
            _validate_metrics(row)
            ids = _identifiers(row)
            if ids & seen:
                raise ValueError("Repeated row, paper, image or trajectory")
            seen.update(ids)
            records.append(row)
        except (KeyError, TypeError, AttributeError, ValueError) as exc:
            raise ValueError(f"Dev {i}: {exc}") from exc
    primary = [{k: v for k, v in r.items() if k != "boundaries"} for r in records]
    return {"quality": _quality(samples), "replay": phase_replay.summarize(primary),
            "boundaries": phase_boundaries.summarize(records)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--answers", type=Path, required=True)
    parser.add_argument("--layers", type=Path, required=True)
    parser.add_argument("--previous", type=Path, nargs="+", default=PREVIOUS,
                        help="Previous replay reports with chart and trace identifiers")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out.resolve() in (args.answers.resolve(), args.layers.resolve()):
        parser.error("Write reports outside the raw shard directories")
    data = reports(args.answers, args.layers, args.previous)
    files = {args.out / f"{k}.json": json.dumps(v, indent=2, allow_nan=False) + "\n"
             for k, v in data.items()}
    if {p.resolve() for p in files}.intersection(p.resolve() for p in args.previous):
        parser.error("Refusing to overwrite previous experiment inputs")
    args.out.mkdir(exist_ok=True, parents=True)
    for path, payload in files.items():
        path.write_text(payload, encoding="utf-8")


if __name__ == "__main__":
    main()
