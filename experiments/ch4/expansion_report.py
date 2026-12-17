"""Transfer the locked 64-question pilot models to complete blocks of 30 new questions."""
import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from experiments.ch4.budget_evaluate import (
    baselines, bootstrap, fixed_choices, outcome_tables, paired, route, summary,
)
from experiments.ch4.budget_expansion import collect
from experiments.ch4.budget_learn import fit_fold, prepare, directory_features
from experiments.ch4.budget_pilot import ENV_KEYS, LANES, ROOT, atomic_json, digest
from experiments.ch4.budget_report import RULE, _record
from experiments.ch4.expansion_probe import PACK, SIZE, read_features, read_inputs, validate


BLOCK = 30
TARGETS = ("R20", "R30")
REFERENCE_SHA = "2e0f0087d7898c36b3a95a7242ea3121f60d9502dee964460fca8f2dd3d268f9"


def read_run(root):
    folder = root/"expansion"
    items = read_inputs(folder/"inputs.zip")
    refs, _, audit = collect(root)
    frozen = (folder/"references.json").read_bytes()
    if digest(frozen) != REFERENCE_SHA or json.loads(frozen)["rows"] != refs:
        raise ValueError("Expansion references differ from frozen selection")
    if any(any(ref[k] != v for k, v in q.items()) for q, ref in zip(items, refs)):
        raise ValueError("Public/private key mismatch")
    run = folder/"run"
    complete = 0
    for i in range(SIZE):
        if not (run/f"{i:03d}.json").exists() or not (run/f"{i:03d}.npz").exists():
            break
        complete += 1
    count = complete//BLOCK * BLOCK
    if not count:
        raise ValueError(f"{complete} complete questions. Need one balanced block of {BLOCK}.")
    env = None
    records, text, prefill, directory, hashes = [], [], [], [], []
    for i in range(count):
        path = run/f"{i:03d}.json"
        data = path.read_bytes()
        raw = json.loads(data)
        if env is None:
            env = {key: raw[key] for key in ENV_KEYS}
            env.update(pack_sha256=PACK)
        x, h, scores, history = read_features(path.with_suffix(".npz"), items[i], env)
        validate(raw, items[i], env, scores.shape[-1], history)
        r = _record({**raw, **refs[i]}, i)
        r["rule_label"] = RULE[r["task"]]
        records.append(r)
        text.append(x)
        prefill.append(h)
        directory.append(directory_features(scores, [r["k_by_label"][l] for l in LANES[:4]]))
        hashes.append([digest(data), digest(path.with_suffix(".npz").read_bytes())])
    y = np.array([[r["results"][l]["correct"] for l in LANES] for r in records], dtype=int)
    k = np.array([[r["k_by_label"][l] for l in LANES] for r in records])
    x = dict(length=np.log([[r["visual"]] for r in records]), text=np.array(text, dtype=float),
             prefill=np.array(prefill, dtype=float), directory=np.stack(directory))
    audit.update(env=env, all_sha256=digest(json.dumps(hashes).encode()), scored=count,
                 questions_ready=complete, final=count == SIZE)
    return x, y, k, records, audit


def transfer(train, targets, new):
    if (set(train) != set(new) or targets.shape != (64, 5)
            or any(len(x) != 64 for x in train.values())
            or len({len(x) for x in new.values()}) != 1):
        raise ValueError("Need 64 aligned pilot rows and matching evaluation features")
    x = {key: np.vstack([train[key], new[key]]) for key in train}
    tr = np.arange(len(targets))
    te = np.arange(len(targets), len(x["length"]))
    return fit_fold(x, targets[:, :4], tr, te, 42)[0]


def analyze(pred, y, k, rows):
    n = len(rows)
    if not n or n % BLOCK:
        raise ValueError("Only score complete blocks")
    source = np.array([r["dataset"] for r in rows])
    tasks = np.array([r["task"] for r in rows])
    choices = fixed_choices(rows)
    tables = outcome_tables(rows, y, k)
    resamples = bootstrap(source)
    base = {name: summary(np.eye(5)[idx][None], tables, tasks, source)[0] for name, idx in choices.items()}
    points = {}
    for label in TARGETS:
        j = LANES.index(label)
        w, limits = {}, []
        for b in range(0, n, BLOCK):
            batch = np.arange(b, b+BLOCK)
            if (not np.array_equal(source[batch[::2]], source[batch[1::2]])
                    or np.unique(source[batch], return_counts=True)[1].tolist() != [10, 10, 10]):
                raise ValueError("Unbalanced source block")
            te = np.random.default_rng(42+b).permutation(batch)
            total, peak = int(k[te, j].sum()), int(k[te, j].max())
            limits.append([total, peak])
            candidates = {key: value[te] for key, value in pred.items()}
            candidates["adapted_rule"] = -np.abs(choices["question_label"][te, None]-np.arange(4))
            decisions = route(k[te, :4], candidates, total, peak)
            decisions.update(baselines(k[te, :4], y[te, :4], total, peak))
            for tag in np.unique(source):
                pos = np.flatnonzero(source[te] == tag)
                ids = te[pos]
                restricted = route(k[ids, :4], {key: value[pos] for key, value in candidates.items()},
                                   int(k[ids, j].sum()), peak)
                restricted.update(baselines(k[ids, :4], y[ids, :4], int(k[ids, j].sum()), peak))
                for key, selected in restricted.items():
                    name = "within_" + key
                    if name not in decisions:
                        decisions[name] = np.zeros((BLOCK, 4))
                    decisions[name][pos] = selected
            for name, selected in decisions.items():
                cost = k[te, :4]
                spend = (cost*selected).sum()
                if (not np.allclose(selected.sum(1), 1) or cost[selected > 0].max() > peak
                        or spend > total+1e-7 or (not name.endswith("oracle_cap") and abs(spend-total) > 1e-7)):
                    raise ValueError("Page constraint failed")
                if name not in w:
                    w[name] = np.full((1, n, 4), np.nan)
                w[name][0, te] = selected
        scores, metrics = {}, {}
        for key, weights in w.items():
            metrics[key], scores[key] = summary(weights, tables, tasks, source)
        for key, score in scores.items():
            metrics[key]["vs_fixed"] = paired(score, y[None, :, j], resamples)
            rule = "within_adapted_rule" if key.startswith("within_") else "adapted_rule"
            metrics[key]["vs_rule"] = paired(score, scores[rule], resamples)
            if key.endswith("_dir"):
                metrics[key]["vs_semantic"] = paired(score, scores[key[:-4]], resamples)
        points[label] = dict(limits=limits, methods=metrics)
    return dict(fixed=base, points=points, y=y.tolist())


def run(root, out):
    train, targets, _, _, _, pilot = prepare(root)
    new, y, k, rows, audit = read_run(root)
    predictions = transfer(train, targets, new)
    results = analyze(predictions, y, k, rows)
    out.parent.mkdir(exist_ok=True, parents=True)
    atomic_json(out, dict(pilot=pilot["semantic"]["semantic_sha256"], expansion=audit, **results))
    print(audit["scored"], "scored. Final:", audit["final"])
    for label in TARGETS:
        print(label, "fixed", results["fixed"][label]["correct"],
              {key: results["points"][label]["methods"][key]["correct"] for key in
               ("lr_prefill", "lr_text", "lr_prefill_dir", "adapted_rule", "within_lr_prefill")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=ROOT/"expansion"/"evaluation.json")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.root, args.out)
