"""Pre-outcome natural_v1 registration. This command reads train and dev only."""
import json
from pathlib import Path

import numpy as np
from scipy.special import expit, softmax
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from experiments.ch4 import core_models as cm, robust_features as rf, unified_budget as ub
from experiments.ch4 import natural_score as ns, directory_limits as limits, robust_replay as r
from experiments.ch4.budget_pilot import atomic_json


ROOT = ns.BASE/"local"/"formal"
REG = ns.OUT/"final_protocol.json"
COMMIT = "79073bf6160d168068ec42a2a4d4820c341b6dd4"
CH3 = "721b65111c2ec38c1ac975e0b3e91b41d057777b"
MAPPING = dict(B1="20", B2="F0", B3="F1", B4="8.3", B5="30", B6="50",
               B7="random", B8="C3", B9="C4", B10="C5", B11="C6", B12="F3",
               M1="M1", M3="M3", Greedy="A4", Lagrangian="A5", Oracle="oracle", Full="F")
FILES = ("core_models", "core_alloc", "robust_replay", "robust_report", "instruct_report",
         "natural_score", "natural_format", "unified_budget", "unified_labels", "directory_limits",
         "budget_learn", "budget_report", "budget_dp", "instruct_probe", "natural_dataset", "final_lock")


def plan():
    backbone = limits.probe.p
    return dict(base=COMMIT, ch3=CH3, model=backbone.MODEL, revision=backbone.REVISION,
                ch3_config=backbone.CONFIG_SHA, raw_manifest=ns.MANIFEST_SHA,
                code={n: cm.code(Path(__file__).with_name(n+".py")) for n in FILES},
                split="Fixed natural_v1 train 600, dev 300, holdout 300 (60 per source). "
                      "Reject overlap of bytes, RGB, near-duplicate 64x64 grayscale MAE <=0.25, "
                      "normalized questions, source documents and unordered table contents. "
                      "Fail closed before inference, no outcome-based exclusions. No CharXiv.",
                labels=ns.LABELS, candidates=ns.LABELS[:4], first_prompt=backbone.PROMPT,
                suffix=limits.SUFFIX, limit=64, generation="BF16 greedy, 128-1024 visual tokens. "
                "TabMWP numeric and all others legacy. One independent session per lane, "
                "first-group pre-budget scores equal across all six routed lanes. Full resident separate.",
                scoring="Frozen natural_score.grade followed by natural_format._score, formatted only. "
                        "Empty and truncated wrong. No first-line or extended grades.",
                estimator="Train only. Unchanged PCA whitening of 11 first-group head-mean descriptors. "
                          "Four independent L2 logistic heads C=.2. Log visual length standardized. "
                          "F3 uses source only as a diagnostic. C6 first correct or never. M3 signed net.",
                rules=cm.PROTOCOL, display=MAPPING, seeds=r.SEEDS, target_size=20, rates=["20", "30"],
                layouts="S1 whole image random permutation, postpone cut by one to preserve pairs. "
                        "S6 re-batch after removing TabMWP. Identical tie order. Match batch total K "
                        "and both fixed per-request K and visual KV maxima. Secondary <= total K. "
                        "Uniform over feasible lane assignments in each domain. M1 maximizes expected "
                        "hits by exact MCKP-DP. A4 cost greedy and A5 price relaxation with bitset repair.",
                primary=["M1-20", "M1-F0", "M1-F1"],
                inference="S1 20% exact only. 5000 paired bootstraps conditional on realized routes. "
                          "Whole images stratified by source including all appearances, and mixture of "
                          "500 within-layout whole-batch draws for each of ten layouts. 95% intervals "
                          "and Bonferroni 98.333333% for each of three primary contrasts by each unit. "
                          "Pass iff point estimate and both corrected lower bounds positive. Case 1 all "
                          "pass, case 2 fixed passes but one or both diagnostics fail, case 3 fixed fails. "
                          "All other contrasts exploratory. No noninferiority margin or online claims.")


def train():
    release, old_scores = rf.frozen()
    x, k, kv, meta, identities, te = cm.inputs("train")
    _, y, tl = ub.outcomes("train", meta, k, kv, te)
    z, _, _, _, other, de = cm.inputs("dev")
    if (any(set(identities[key]) & set(other[key]) for key in other)
            or dict(inputs=te, labels=tl) != release["evidence"]["train"]
            or de != release["evidence"]["dev"]["inputs"]):
        raise ValueError("Training or development evidence mismatch")
    arrays = dict(prior=y.mean(0))
    for key in ("length", "directory"):
        _, arrays[key+"_w"], arrays[key+"_b"] = ub.learn.project_fit(key, x[key], dims=x[key].shape[1])
    design = transform(arrays, x)
    seed = ub.dx.SEEDS[0]
    for key in ("F1", "F3", "M1"):
        for j, h in enumerate(ub.learn.fit_model("lr", design[key], y, seed)):
            save_head(arrays, key+str(j), h)
    save_head(arrays, "C6", LogisticRegression(C=.2, max_iter=1000, random_state=seed).fit(
        design["M1"], cm.labels(y)))
    fit = rf.rebuild(x["directory"], y)
    rf.verify(fit, z["directory"], old_scores)
    for j, head in enumerate(fit[1]["M3"]):
        save_head(arrays, "M3"+str(j), head)
    thresholds = cm.calibrate(x["directory"])
    pred = predict(arrays, z, thresholds)
    check, _ = cm.predictors(x, y)
    for key in ("F0", "F1", "F3", "C4", "C5", "C6", "M1", "M3"):
        ref = old_scores[key][0] if key in old_scores else check(key, z)
        if not np.allclose(pred[key], ref, rtol=0, atol=1e-13):
            raise ValueError(f"Changed estimator {key}")
    return arrays, dict(training_evidence=release["evidence"]["train"], thresholds=thresholds,
                        weights=r.signature(arrays), dev_scores=r.signature(pred))


def save_head(out, name, h):
    out[name+"_w"], out[name+"_b"], out[name+"_classes"] = h.coef_, h.intercept_, h.classes_


def transform(a, x):
    length = x["length"] @ a["length_w"] + a["length_b"]
    return dict(F1=length, F3=np.hstack((length, x["source"])),
                M1=x["directory"] @ a["directory_w"] + a["directory_b"])


def proba(a, name, design):
    logits = design @ a[name+"_w"].T + a[name+"_b"]
    if logits.shape[1] == 1:
        p = expit(logits)
        return np.hstack((1-p, p))
    return softmax(logits, axis=1)


def predict(a, x, thresholds):
    design = transform(a, x)
    z = design["M1"]
    out = {k: np.column_stack([proba(a, k+str(j), v)[:, 1] for j in range(4)])
           for k, v in design.items()}
    out.update(F0=np.tile(a["prior"], (len(z), 1)),
               C6=cm.cumulative(a["C6_classes"], proba(a, "C6", z)), M3=np.zeros((len(z), 4)))
    for j, (lo, hi) in enumerate(ub.heads.PAIRS):
        name = "M3"+str(j)
        delta = proba(a, name, z) @ a[name+"_classes"]
        out["M3"][:, 0 if lo == 0 else hi] = -delta if lo == 0 else delta
    for name in ("C4", "C5"):
        out[name] = cm.rule(name, x["directory"], thresholds)
    return out


def load():
    registration = json.loads(REG.read_bytes())
    seal = registration.pop("fingerprint")
    a, weights = r.artifact(ROOT/"weights.npz")
    if (seal != r.fingerprint(registration) or weights != registration["fit"]["weights"]
            or r.fingerprint(plan()) != r.fingerprint(registration["protocol"])):
        raise ValueError("Frozen protocol or weights changed")
    return a, registration["fit"]["thresholds"], seal


def freeze():
    arrays, info = train()
    record = dict(protocol=plan(), fit=info)
    record["fingerprint"] = r.fingerprint(record)
    ROOT.mkdir(exist_ok=True, parents=True)
    path = ROOT/"weights.npz"
    if not path.exists():
        r.artifact(path, arrays)
    if r.artifact(path)[1] != info["weights"]:
        raise ValueError("Do not replace existing weights")
    if not REG.exists():
        atomic_json(REG, record)
    if load()[2] != record["fingerprint"]:
        raise ValueError("Registration differs from prior release")
    print(record["fingerprint"], info["weights"])


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        freeze()
