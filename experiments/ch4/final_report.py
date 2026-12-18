"""Seal all non-oracle routes first, then score the fixed holdout locally exactly once."""
import argparse
from itertools import product
import json
from pathlib import Path
import platform
import sys

import numpy as np
from threadpoolctl import threadpool_limits

from experiments.ch4 import final_collect as fc, final_replay as replay, final_stats as stats
from experiments.ch4 import natural_format as fmt, natural_score as ns, robust_replay as r
from experiments.ch4 import natural_probe, natural_pack, robust_mechanism, robust_report
from experiments.ch4.budget_pilot import atomic_json
from experiments.ch4.budget_report import _unique

ROOT = fc.ROOT
RESULT = ns.OUT/"final_budget.json"
DESIGNS = tuple(product(replay.SCENES, replay.RATES, replay.MODES))


def checkpoint(path, data):
    """Idempotent save. A rerun cannot silently replace a sealed prediction or outcome."""
    expected = r.signature(data)
    _, found = r.artifact(path, None if path.exists() else data)
    if found != expected:
        raise ValueError("Would change an existing checkpoint: "+path.name)
    return found


def scripts():
    modules = [fc, replay, sys.modules[__name__], natural_probe, natural_pack,
               robust_mechanism, robust_report, fc.probe, fc.audit, stats]
    return {Path(m.__file__).stem: fc.code(m) for m in modules}


def record(path, values):
    stamp = r.fingerprint(values)
    out = dict(values, fingerprint=stamp)
    if not path.exists():
        atomic_json(path, out)
    saved = json.loads(path.read_bytes(), object_pairs_hook=_unique)
    if saved.pop("fingerprint") != stamp or r.fingerprint(saved) != stamp:
        raise ValueError("Cannot replace existing report or seal: "+path.name)
    return stamp


def flatten(cases):
    if set(cases) != set(DESIGNS):
        raise ValueError("Incomplete blind allocation")
    rows = {}
    for design in DESIGNS:
        tag = ".".join(design)+"."
        case = cases[design]
        if set(case) != {"ids", "caps", "random", "routes"} or set(case["routes"]) != set(replay.METHODS):
            raise ValueError("Incomplete or unblinded routes")
        for key in ("ids", "caps", "random"):
            rows[tag+key] = case[key]
        for name, selected in case["routes"].items():
            rows[tag+name] = selected
    return rows


def seal():
    """Only pre-decision properties reach this allocator. No scoring call in this phase."""
    d, pred, evidence = fc.collect()
    if set(d) != {"visual", "source", "image", "k", "kv", "question", "task"}:
        raise ValueError("Unexpected blind inputs")
    checkpoint(ROOT/"predictions.npz", pred)
    cases, timings = replay.replay(d, pred, ROOT/"allocations")
    evidence.update(routes=checkpoint(ROOT/"assignments.npz", flatten(cases)),
                    scripts=scripts(), numpy=np.__version__, python=platform.python_version())
    signature = record(ROOT/"blind.json", dict(evidence=evidence, timings=timings))
    print("Sealed all blind predictions and allocations", signature, flush=True)


def restore():
    """Recheck input binding, prediction and allocation digests before joining references."""
    doc = json.loads((ROOT/"blind.json").read_bytes(), object_pairs_hook=_unique)
    stamp = doc.pop("fingerprint")
    if stamp != r.fingerprint(doc):
        raise ValueError("Broken blind seal")
    d, pred, evidence = fc.collect()
    saved = doc["evidence"]
    routes, digest = r.artifact(ROOT/"assignments.npz")
    if (any(saved[k] != v for k, v in evidence.items()) or saved["routes"] != digest
            or saved["scripts"] != scripts() or saved["predictions"] != r.artifact(ROOT/"predictions.npz")[1]):
        raise ValueError("Code, data or allocations changed after sealing")
    cases = {}
    for design in DESIGNS:
        tag = ".".join(design)+"."
        cases[design] = dict(routes={k: routes[tag+k] for k in replay.METHODS},
                             **{k: routes[tag+k] for k in ("ids", "caps", "random")})
    if r.signature(flatten(cases)) != digest:
        raise ValueError("Unexpected additional routes")
    d["m1"] = pred["M1"]
    return d, cases, saved, doc["timings"], stamp


def grade(lanes, ref):
    if tuple(lanes) != ns.LABELS:
        raise ValueError("Lane order mismatch")
    return [fmt.grade(v["prediction"], v["truncated"], ref) for v in lanes.values()]


def outcomes(d, evidence):
    """Read the original seven answers, once every non-oracle choice has been sealed."""
    references = fc.audit.references("holdout")
    y, cuts, lengths, transfer, empty = [], [], [], [], []
    for number in range(1, 4):
        name = f"holdout-{number:02d}.zip"
        rows, info = fc.verify(name, ROOT/"generation-3.log")
        if info != evidence["exports"][name]:
            raise ValueError("Changed raw outputs")
        for q, raw, _ in rows:
            i = len(y)
            ref = references[i]
            if (ref["uid"] != f"holdout-{number:02d}-{q['index']:03d}"
                    or any(ref[k] != v for k, v in q.items()) or d["question"][i] != q["question"]
                    or r.SOURCES[d["source"][i]] != ref["dataset"] or d["task"][i] != ref["type"]):
                raise ValueError("Reference misalignment")
            lanes = raw["results"]
            if (not np.array_equal(d["k"][i], [v["k"] for v in lanes.values()])
                    or not np.array_equal(d["kv"][i], [v["live_visual_kv_mb"]*2**20 for v in lanes.values()])):
                raise ValueError("Recorded and pre-decision costs differ")
            y.append(grade(lanes, ref))
            cuts.append([v["truncated"] for v in lanes.values()])
            lengths.append([v["generated_tokens"] for v in lanes.values()])
            transfer.append([v["pcie_bytes"] for v in lanes.values()])
            empty.append([not v["prediction"].strip() for v in lanes.values()])
    data = dict(y=np.asarray(y), cut=np.asarray(cuts), generated=np.asarray(lengths),
                pcie_bytes=np.asarray(transfer), empty=np.asarray(empty))
    if any(v.shape != (300, 7) for v in data.values()) or (data["y"]*(data["empty"] | data["cut"])).any():
        raise ValueError("Incomplete or inconsistent answer vector")
    return data


def summarize(d, cases):
    panels = {s: {rate: {} for rate in replay.RATES} for s in replay.SCENES}
    for (scene, rate, mode), case in cases.items():
        oracle = replay.oracle(d, case, rate, mode)
        panel = stats.panel(d, case["ids"], case["caps"], dict(case["routes"], oracle=oracle),
                            case["random"], scene, rate, mode == "exact")
        panels[scene][rate][mode] = panel
    return panels


def score():
    d, cases, proof, timings, blind = restore()
    data = outcomes(d, proof)
    proof.update(blind=blind, scores=checkpoint(ROOT/"labels.npz", data))
    d.update(data)
    measurements = dict(questions=len(d["y"]), generations=d["y"].size, lanes=ns.LABELS,
                        visual_tokens=dict(mean=float(d["visual"].mean()), peak=int(d["visual"].max())),
                        empty=d["empty"].sum(0).tolist(), cut=d["cut"].sum(0).tolist(),
                        mean_generated=d["generated"].mean(0).tolist(),
                        mean_transfer_bytes=d["pcie_bytes"].mean(0).tolist(),
                        checks="Per-question exact pre-selection directory score equality for all six routed lanes. "
                               "Each lane verified against recorded transfer and live visual KV.")
    report = dict(evidence=proof, allocation=replay.PROTOCOL, inference=stats.PROTOCOL,
                  generation=measurements, timings=timings, panels=summarize(d, cases))
    print("Aggregate report", record(RESULT, report))
    print("Registered decision", report["panels"]["S1"]["20"]["exact"]["decision"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("seal", "score"))
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        (seal if args.stage == "seal" else score)()
