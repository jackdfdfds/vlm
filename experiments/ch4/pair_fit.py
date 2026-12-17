"""Fit on 300 old questions only. Seal the new within-image allocations before scoring."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits

from experiments.ch4 import pair_audit as audit, pair_probe as probe
from experiments.ch4.budget_learn import fit_model, predict, project_fit, transform
from experiments.ch4.budget_pilot import ENV_KEYS, LANES, ROOT, digest
from experiments.ch4.budget_report import RATES, _unique, question_budget
from experiments.ch4.instruct_lock import (
    BLOCKS, fingerprint, freeze, input_block, pilot, read_inputs,
)
from experiments.ch4.instruct_report import directory_stats

TRAIN = ("R20", "R50", "all_pages")
LOW = ("R083", "R30")
PAIRS = ((0, 1), (1, 2), (0, 2))
FOLDER = ROOT/"pairs"


def old_data(targets=TRAIN):
    """Pin both historical outcome sets and their linked pre-routing feature archives."""
    old = json.loads(audit.REPORT.read_bytes(), object_pairs_hook=_unique)
    if fingerprint({k: old[k] for k in ("evidence", "records", "k", "y")}) != audit.SCORES_SHA:
        raise ValueError("Former holdout changed")
    folder = ROOT/"expansion"
    items = read_inputs(folder/"inputs.zip")
    blocks, labels = [], []
    for a, b, report in ((0, 30, pilot()), (30, 300, old)):
        env = report["evidence"]
        x, k, identity = input_block(folder, items, a, b, env)
        if not np.array_equal(k, report["k"]) or any(env[key] != v for key, v in identity.items()):
            raise ValueError("Changed 7B training data")
        blocks.append(x)
        labels.extend([[r["results"][l]["correct"] for l in targets] for r in report["records"]])
    return {n: np.vstack([x[n] for x in blocks]) for n in blocks[0]}, np.array(labels, dtype=int)


def fit(x, y, targets=TRAIN):
    if (y.shape != (300, len(targets)) or any(len(v) != 300 for v in x.values())
            or not np.isin(y, [0, 1]).all() or (y.std(0) == 0).any()):
        raise ValueError("Expected complete, nonconstant transfer targets")
    parts = {key: project_fit("prefill" if key == "early" else key, a) for key, a in x.items()}
    params = dict(labels=fingerprint(y.tolist()), tiers=targets)
    for key, (_, w, bias) in parts.items():
        params[key+"_projection"] = w
        params[key+"_offset"] = bias
    for name, keys in BLOCKS.items():
        z = transform({key: parts[key] for key in keys}, x, slice(None))
        heads = fit_model("lr", z, y, 42)
        w = params[name+"_w"] = np.stack([head.coef_[0] for head in heads], axis=1)
        b = params[name+"_b"] = np.array([head.intercept_[0] for head in heads])
        np.testing.assert_allclose(expit(z @ w+b), predict(heads, z), atol=1e-12, rtol=0)
    return params


def probabilities(params, x):
    parts = {key: (key in ("early", "text"), params[key+"_projection"], params[key+"_offset"])
             for key in x}
    out = {}
    for name, keys in BLOCKS.items():
        z = transform({key: parts[key] for key in keys}, x, slice(None))
        p = expit(z @ params[name+"_w"]+params[name+"_b"])
        if not np.isfinite(p).all():
            raise ValueError("Invalid predictions")
        out["lr_"+name] = p
    return out


def new_features(folder, pack_sha):
    items = probe.inputs(folder/"inputs.zip", pack_sha)
    env = pilot()["evidence"]
    meta = {k: env[k] for k in (*ENV_KEYS, "revision", "config")}
    meta.update(pack_sha256=pack_sha, prompt=probe.PROMPT, suffix=probe.SUFFIX, limit=probe.LIMIT,
                script=digest(Path(probe.__file__).read_bytes().replace(b"\r\n", b"\n")))
    x = dict(length=[], text=[], early=[], directory=[])
    hashes, costs = [], []
    for q in items:
        path = folder/"run"/f"{q['index']:03d}.json"
        blob = path.read_bytes()
        r = json.loads(blob, object_pairs_hook=_unique)
        probe.check(r, q, meta)
        feature = path.with_suffix(".npz")
        early, scores, text = probe.read_features(feature, blob, r)
        n, a, pages = r["visual"], r["anchors"], r["pages"]
        # Preserve the original 11 features. Their cumulative masses always
        # refer to 8.3/20/30/50%, regardless of which tiers we measure here.
        k = [min(pages, max(1, round(max(round(n*t), round(n*(.08+t))-a)/4)))
             for t in RATES.values()]
        x["length"].append([np.log(n)])
        x["early"].append(early)
        x["text"].append(text)
        x["directory"].append(directory_stats(scores, k))
        costs.append(list(probe.widths(n, a, pages).values()))
        hashes.append((digest(blob), digest(feature.read_bytes())))
    x = {key: np.array(v, dtype=float) for key, v in x.items()}
    if (not np.array_equal(costs[::2], costs[1::2])
            or not np.array_equal(x["length"][::2], x["length"][1::2])):
        raise ValueError("Mismatched image pairs")
    return x, np.array(costs, dtype=np.int64), items, fingerprint(hashes)


def decide(items, x, p, tiers=TRAIN, pairs=PAIRS):
    """Score public prompts only. Zero splits the two possible assignments equally."""
    q = [item["question"] for item in items]
    fixed = dict(random=np.zeros(len(q)), image_length=x["length"].ravel(),
                 question_budget=[LANES.index(question_budget(v)) for v in q],
                 chars=[len(v) for v in q], multi_copy=[audit.multi_hint(v) for v in q])
    fixed["reverse_hint"] = -np.asarray(fixed["multi_copy"], dtype=int)
    choices = {}
    for low, high in pairs:
        scores = {name: values[:, high]-values[:, low] for name, values in p.items()}
        choices[tiers[low]+"_to_"+tiers[high]] = {
            key: audit._direction(v)[0].astype(np.int8) for key, v in {**fixed, **scores}.items()}
    return choices


def run(stage):
    folder = FOLDER
    old_x, labels = old_data(TRAIN+LOW)
    params = fit(old_x, labels[:, :3])
    low = fit(old_x, labels[:, 3:], LOW)
    fit_id = freeze(folder/"heads.npz", params, verify_only=stage != "train")
    low_id = freeze(folder/"low_heads.npz", low, verify_only=stage != "train")
    print("Training seals", fit_id, low_id, flush=True)
    if stage == "train":
        return
    from experiments.ch4.pair_tables import PACK as PACK_SHA
    x, k, items, evidence = new_features(folder, PACK_SHA)
    p = probabilities(params, x)
    choices = decide(items, x, p)
    p_low = probabilities(low, x)
    choices.update(decide(items, x, p_low, LOW, ((0, 1),)))
    data = dict(**p, k=k, raw=evidence, model=fit_id, low_model=low_id, pack=PACK_SHA)
    data.update({"low_"+key: v for key, v in p_low.items()})
    for point, methods in choices.items():
        data.update({point+"."+name: v for name, v in methods.items()})
    seal = freeze(folder/"decisions.npz", data, verify_only=stage == "score")
    print("Allocation seal", seal, flush=True)
    if stage == "score":
        from experiments.ch4.pair_report import evaluate
        evaluate(folder, items, k, choices, dict(inputs=PACK_SHA, raw=evidence, model=fit_id,
                                                 low_model=low_id, seal=seal))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "lock", "score"))
    with threadpool_limits(limits=1):
        run(parser.parse_args().stage)
