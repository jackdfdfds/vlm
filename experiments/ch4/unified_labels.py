"""Rebuild natural_v1 evaluation rows from the two frozen 64-token protocols.

TabMWP always uses the numeric prompt. Every other source keeps its original
prompt. This module supplies outcomes and costs only, never routing features.
"""
import json

from experiments.ch4 import directory_experiment as dx, directory_limits as limits
from experiments.ch4 import directory_limits_report as report, natural_experiment as ex
from experiments.ch4.budget_pilot import digest
from experiments.ch4.budget_report import _unique
from experiments.ch4.natural_score import LABELS, OUT, references


LIMITS_SHA = "03b1281436b448cd1d10d176de53252e7d2478462e62c5bbc511efc68d3e13d1"
# Replaying the verified assembly must preserve per-question outcomes, even
# if a lane permutation would happen to leave all aggregate scores unchanged.
LABELS_SHA = {
    "train": "3553169fc04211b2152e119d2f6efb97860a1aa86d21a8f73d600d3779083046",
    "dev": "cfec07a6cde7d211d603e1eb5e5c69c088bfc1e20176bb7900355ec62be0d166",
}


def _release(split):
    blob = (OUT/"directory_limits.json").read_bytes().replace(b"\r\n", b"\n")
    if digest(blob) != LIMITS_SHA:
        raise ValueError("Changed prompt comparison release")
    data = json.loads(blob, object_pairs_hook=_unique)
    p = data["protocol"]
    if (tuple(p["labels"]) != LABELS or tuple(p["limits"]) != limits.LIMITS
            or p["number_suffix"] != limits.NUMBER_SUFFIX or p["legacy_suffix"] != limits.LEGACY_SUFFIX
            or data[split]["previous_sha256"] != report.LEGACY[split][1]):
        raise ValueError("Changed generation protocol")
    return data[split]


def _tables(refs, raw, frozen, previous):
    """Regrade original and alternative prompts on the exact same ordered tables."""
    prior = {r["uid"]: r for r in previous if r["dataset"] == "TabMWP"}
    cell = report.join(raw, refs, prior)["number_64"]
    fixed = frozen["cells"]["number_64"]["fixed"]
    if (len(raw) != frozen["questions"] or set(fixed) != set(LABELS)
            or any(int(cell[key][:, j].sum()) != fixed[label][key]
                   for j, label in enumerate(LABELS)
                   for key in (*report.GRADES, "truncated", "empty", "number_only"))):
        raise ValueError("Frozen numeric scores did not reproduce")
    return {r["uid"]: (r["results"]["number"][64], cell["formatted"][i])
            for i, r in enumerate(raw)}


def _assemble(rows, refs, previous, tables):
    if set(tables) != {r["uid"] for r in refs if r["dataset"] == "TabMWP"}:
        raise ValueError("Wrong set of numeric replacements")
    output = []
    for row, ref, old in zip(rows, refs, previous, strict=True):
        if (any(row[k] != old[k] for k in ("uid", "dataset", "image"))
                or any(row[k] != ref[k] for k in ("uid", "dataset")) or row["task"] != ref["type"]
                or set(row["results"]) != set(LABELS)):
            raise ValueError("Changed question, image, task or lane identity")
        before = row["results"]
        for key, field in {**ex.SCORES, "truncated": "truncated"}.items():
            if [before[l][field] for l in LABELS] != old[key]:
                raise ValueError(f"Legacy {key} vector changed")
        table = row["dataset"] == "TabMWP"
        if table:
            lanes, scores = tables[row["uid"]]
        else:
            lanes, scores = before, old["formatted"]
        # Use a whitelist. Old timings, first-line correctness, token counts and
        # alternative scores are unsafe to carry over to a different prompt.
        results = {}
        for label, score in zip(LABELS, scores, strict=True):
            chosen = lanes[label]
            costs = {k: chosen[k] for k in limits.COSTS}
            if any(v != before[label][k] for k, v in costs.items()):
                raise ValueError("Unmatched visual budget, memory or refill")
            cut = chosen["truncated"]
            if type(cut) is not bool or score not in (0, 1) or (cut and score):
                raise ValueError("Invalid formatted label or truncation")
            results[label] = dict(correct=int(score), truncated=cut, **costs)
        identity = {k: row[k] for k in ("uid", "image", "dataset", "task", "visual")}
        output.append(dict(**identity, image_sha256=ref["image_sha256"], results=results,
                           protocol="number_64" if table else "legacy_64"))
    return output


def load(split):
    """Return matched rows and evidence. Only train and dev can be requested."""
    if split not in ("train", "dev"):
        raise ValueError("Only train and dev are in scope")
    refs = references(split)
    ex.ab.cohorts(refs, split)
    old = dx.release(split)
    expected = old["evidence"] if split == "train" else old["locked"]["evidence"]["dev"]
    order = old["protocol"]["labels"] if split == "train" else old["labels"]
    rows, runs = ex.fmt.load(ex.SHARDS[split], split=split)
    if runs != expected or tuple(order) != LABELS:
        raise ValueError("Changed legacy input or label order")
    frozen = _release(split)
    raw, stamps = limits.load(split)
    if stamps != frozen["evidence"]:
        raise ValueError("Changed prompt comparison checkpoints")
    tables = _tables(refs, raw, frozen, old["records"])
    assembled = _assemble(rows, refs, old["records"], tables)
    evidence = dict(runs=runs, limits=stamps, limits_sha256=LIMITS_SHA,
                    legacy_sha256=report.LEGACY[split][1], labels_sha256=digest(limits.encode(assembled)),
                    number_64=len(tables), legacy_64=len(assembled)-len(tables))
    if evidence["labels_sha256"] != LABELS_SHA[split]:
        raise ValueError("Changed per-question label or cost")
    return assembled, evidence
