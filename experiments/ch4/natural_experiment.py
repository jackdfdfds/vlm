"""Fit on six training packs and lock dev allocations before joining dev references."""
import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from experiments.ch4 import natural_ablation as ab, natural_format as fmt
from experiments.ch4 import natural_policy as policy, natural_score as ns
from experiments.ch4.budget_pilot import atomic_json, digest
from experiments.ch4.budget_report import _unique
from experiments.ch4.instruct_lock import fingerprint, freeze
from experiments.ch4.natural_collect import RUNTIME


SHARDS = {"train": list(range(1, 7)), "dev": [1, 2, 3]}
SCORES = {"formatted": "formatted", "strict": "correct"}
TRAIN = ns.OUT/"natural_format_01-02-03-04-05-06.json"
LOCAL = ns.BASE/"local"
META = ("uid", "split", "dataset", "group_id", "image_sha256", "pixel_sha256")


def blind(split, base=ns.BASE):
    """No references. Recover costs from image geometry, never from a decoded answer."""
    packs = {p["path"]: p["sha256"] for p in ns.manifest()["shards"]}
    items, features, pages, memory, evidence = [], [], [], [], {}
    for s in SHARDS[split]:
        key = f"{split}-{s:02d}"
        sha = packs[f"upload/{split}/{key}.zip"]
        q, x, k, kv, raw = policy.inputs(base, split=split, shard=s, sha=sha)
        items.extend(q)
        features.append(x)
        pages.append(k)
        memory.append(kv)
        evidence[key] = dict(pack_sha256=sha, runs_sha256=raw)
    data = {name: np.concatenate([d[name] for d in features]) for name in features[0]}
    return items, data, np.concatenate(pages), np.concatenate(memory), evidence


def metadata(rows, split, base=ns.BASE):
    """Only training strata and document identities are passed to the fitter."""
    records = []
    for row, ref in zip(rows, ns.references(split, base), strict=True):
        if any(row[k] != ref[k] for k in ("uid", "dataset")) or ref["split"] != split:
            raise ValueError("Mismatched score metadata")
        records.append({k: ref[k] for k in META})
    return records


def labels(rows, field, lanes=policy.LANES):
    return np.asarray([[r["results"][k][field] for k in lanes] for r in rows])


def check_train(rows, evidence, path=TRAIN):
    report = json.loads(path.read_bytes(), object_pairs_hook=_unique)
    if (report["evidence"] != evidence or report["protocol"]["labels"] != list(ns.LABELS)
            or [r["uid"] for r in report["records"]] != [r["uid"] for r in rows]):
        raise ValueError("Changed frozen training report")
    for key, field in SCORES.items():
        if not np.array_equal(labels(rows, field, ns.LABELS), [r[key] for r in report["records"]]):
            raise ValueError("Changed training vectors")


def score_view(rows, key):
    return [dict(r, results={k: dict(v, correct=v[SCORES[key]]) for k, v in r["results"].items()})
            for r in rows]


def source_code():
    modules = [ab, ab.learn, policy, ns, fmt]
    files = [Path(m.__file__) for m in modules] + [Path(__file__)]
    return {p.name: digest(p.read_bytes().replace(b"\r\n", b"\n")) for p in files}


def lock(verify_only):
    rows, train_evidence = fmt.load(SHARDS["train"])
    check_train(rows, train_evidence)
    meta = metadata(rows, "train")
    items, x, k, kv, runs = blind("train")
    if (runs != train_evidence or [q["image_sha256"] for q in items] != [r["image_sha256"] for r in meta]
            or not np.array_equal(labels(rows, "k"), k)
            or not np.array_equal(labels(rows, "live_visual_kv_mb")*2**20, kv)):
        raise ValueError("Training inputs and scores disagree")
    items, z, k, kv, dev_evidence = blind("dev")
    evidence = dict(train=runs, dev=dev_evidence, manifest=ns.MANIFEST_SHA, runtime=RUNTIME,
                    code=source_code())
    # Both fits are frozen first. Dev answer keys are read only by report().
    fits, seals, profiles = {}, {}, {}
    for name, field in SCORES.items():
        profile = {} if name == "formatted" and not verify_only else None
        arrays = ab.fit_and_lock(x, labels(rows, field), meta, z, items, k, kv, profiles=profile)
        arrays["evidence"] = np.asarray(fingerprint(evidence))
        tag = freeze(LOCAL/f"ablation_{name}.npz", arrays, verify_only=verify_only)
        fits[name], seals[name] = arrays, tag
        print("Allocation seal", name, tag, flush=True)
        if profile:
            profiles = profile
    seal_file = LOCAL/"ablation_lock.json"
    locked = dict(evidence=evidence, seals=seals)
    if verify_only:
        saved = json.loads(seal_file.read_bytes(), object_pairs_hook=_unique)
        if saved["locked"] != locked:
            raise ValueError("Lock record changed")
        profiles = saved["profiles"]
    else:
        atomic_json(seal_file, dict(locked=locked, profiles=profiles))
    return fits, locked, profiles


def check_runtime():
    for split, numbers in SHARDS.items():
        for n in numbers:
            src = ns.BASE/"run"/f"{split}-{n:02d}"/"000.json"
            raw = json.loads(src.read_bytes(), object_pairs_hook=_unique)
            if any(raw[k] != v for k, v in RUNTIME.items()):
                raise ValueError("GPU or package versions differ")


def report(fits, locked, profiles):
    audit = []
    rows, evidence = fmt.load(SHARDS["dev"], split="dev", audit=audit)
    if evidence != locked["evidence"]["dev"]:
        raise ValueError("Dev runs changed after lock")
    for row, info in zip(rows, metadata(rows, "dev"), strict=True):
        row.update(info)
    atomic_json(LOCAL/"dev_format_audit.json", dict(evidence=evidence, lanes=audit))
    views = {name: score_view(rows, name) for name in SCORES}
    vectors = [dict(uid=r["uid"], dataset=r["dataset"], image=r["image"],
                    **{name: [r["results"][k][field] for k in ns.LABELS]
                       for name, field in {**SCORES, "truncated": "truncated"}.items()})
               for r in rows]
    result = dict(locked=locked, labels=ns.LABELS, records=vectors, profiles=profiles,
                  profile_scope="First seed, first dev question. CPU PCA + prediction only. "
                                "5 warmups, 50 measurements. No backbone, descriptor extraction or DP.",
                  overall={key: ns.summarize(v) for key, v in views.items()},
                  by_source={ds: ns.summarize([r for r in views["formatted"] if r["dataset"] == ds])
                             for ds in ns.SOURCES})
    # Full primary report. Cross-score the two locked training conventions on both
    # versions of dev to separate relabeling the metric from changing the routes.
    cross = {}
    for train, arrays in fits.items():
        cross[train] = {}
        for dev, answers in views.items():
            scores = ab.evaluate(arrays, answers)
            if dev == train == "formatted":
                result.update(scores)
            cell = {}
            for target in policy.TARGETS:
                methods = scores[target]["methods"]
                cell[target] = {m: rec["correct"] for m, rec in methods.items()}
                print(train, dev, target, {m: round(cell[target][m], 3) for m in (
                    "fixed", "random", "adapted_rule", "lr_length", "lr_text", "lr_early",
                    "lr_directory", "lr_early_dir", "mlp_early_dir", "gbt_early_dir", "oracle")})
            cross[train][dev] = cell
    result["correct_by_train_then_dev_grading"] = cross
    atomic_json(ns.OUT/"natural_ablation.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("lock", "score"))
    args = parser.parse_args()
    check_runtime()
    with threadpool_limits(limits=1):
        state = lock(verify_only=args.stage == "score")
        if args.stage == "score":
            report(*state)
