"""Exploratory semantics controls on frozen train/dev features and layouts only."""
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from experiments.ch4 import core_replay as cr, core_report as report
from experiments.ch4 import robust_replay as r, robust_report as rr, unified_budget as ub
from experiments.ch4.budget_pilot import atomic_json


CORE = "28b817a51eaa3e8d1015749d490e09baedfab7e44b78bd5cc2d3863d41266df9"
DIMS = dict(length=1, text=6, directory=11, early=6)
FEATURES = {
    "S1": ("length",), "S2": ("text",), "S3": ("directory",),
    "S4": ("length", "text"), "S5": ("length", "directory"),
    "S6": ("text", "directory"), "S7": ("length", "text", "directory"),
    "H2": ("early",), "H4": ("length", "early"), "H6": ("early", "directory"),
    "H7": ("length", "early", "directory"),
}
REUSED = {"S1": "B7", "S3": "M1", "S5": "F5", "H2": "B9"}
COMPARISONS = ("S4-S1", "S6-S3", "S7-S5", "H4-S1", "H6-S3", "H7-S5",
               "S2-H2", "S4-H4", "S6-H6", "S7-H7", "S3-S1", "S5-S1")
PLAN = dict(
    scope="Exploratory, frozen 600 train and 300 previously analyzed dev only. "
          "No new generation. TabMWP numeric protocol, all others short answer.",
    text="Mean last-layer state from a separate language-only pass on the bare question "
         "(no prompt suffix or image). This would require an extra forward pass online.",
    early="Mean normalized question-span input of decoder layer 3, after two visual-context "
          "layers, before first Top-K. H2/H4/H6/H7 substitute early for text in S2/S4/S6/S7.",
    model="Training-only PCA, prior normalization and whitening by block. Four independent "
          "L2 logistic correctness heads C=.2. Existing scores/allocations reused when available.",
    features=FEATURES, dims=DIMS, reused=REUSED, contrasts=COMPARISONS,
    allocation="MCKP-DP, original order and tie rules. Exact batch K, K and KV peaks capped "
               "at fixed reference. Mixed (S1 layout) and no_tables (S6 layout, rebatched); "
               "same 600 training examples in both. Only four measured lanes.",
    inference="Paired 95% percentile intervals in pp, conditional on allocation. 5000 source-"
              "stratified whole-image and 500 whole-batch draws per layout mixed into 5000. "
              "No multiplicity adjustment or model selection. Layouts reuse the same questions.",
    units="Accuracy and rates are fractions. Counts average over layouts. predicted in each "
          "method uses the same M1 utility for objective checks. Same-image swaps exchange "
          "observed tiers within a pair. Tied tiers cannot affect orientation.",
    tasks="Use existing dataset/task labels as descriptive groups, never as model features. "
          "No ground truth for evidence location, target multiplicity, or spatial coverage.",
    pairs="For each fixed two-tier contrast assign one high and one low to each double-question "
          "image. Compare two predicted gains to decide orientation. Ties average orientations. "
          "Image-pair diagnostic only. Its cost is fixed within a contrast, not equal to a batch. "
          "Gain over random in expected correct questions, 5000 stratified image draws.",
    seeds=r.SEEDS, batch=20, rates=("20", "30"), layouts={"mixed": "S1", "no_tables": "S6"})


def features(split, release):
    """Old blind packs contain prompt-independent text. Take all other fields from unified."""
    if split not in ("train", "dev"):
        raise ValueError("Expected train or dev")
    x, k, kv, meta, groups, stamp = ub.inputs(split)
    items, raw, pages, memory, runs = ub.ex.blind(split)
    if (stamp != release["evidence"][split]["inputs"] or runs != stamp["runs"]
            or not np.array_equal(k, pages) or not np.array_equal(kv, memory)
            or any(q["image_sha256"] != m["image"] for q, m in zip(items, meta, strict=True))):
        raise ValueError("Inconsistent feature evidence")
    x["text"] = raw["text"]
    if any(x[key].shape != (len(meta), width) or not np.isfinite(x[key]).all()
           for key, width in ub.ex.ab.WIDTHS.items()):
        raise ValueError("Incomplete features")
    return x, k, kv, meta, groups, stamp


def fit(x, y, z, reuse):
    """Concatenate separately projected blocks, without changing width or target across models."""
    if (set(reuse) != set(REUSED) or y.shape != (len(x["length"]), 4)
            or not np.isin(y, [0, 1]).all()):
        raise ValueError("Missing frozen score or invalid training labels")
    a, b = ub.ex.ab.project(x, z, np.arange(len(y)), DIMS)
    scores = dict(reuse)
    for name, keys in FEATURES.items():
        if name in scores:
            continue
        train, dev = (np.hstack([data[k] for k in keys]) for data in (a, b))
        model = ub.learn.fit_model("lr", train, y, ub.dx.SEEDS[0])
        scores[name] = ub.learn.predict(model, dev)
    ub.learn.check_probs(scores, len(z["length"]))
    return scores


def prepare(d, seal):
    release, _ = cr.models.rf.frozen()
    x, tk, tkv, train, a, te = features("train", release)
    _, y, labels = ub.outcomes("train", train, tk, tkv, te)
    z, k, kv, dev, b, _ = features("dev", release)
    if (labels != release["evidence"]["train"]["labels"] or any(set(a[key]) & set(b[key]) for key in a)
            or not np.array_equal(k, d["k"]) or not np.array_equal(kv, d["kv"])
            or not np.array_equal(d["source"], [r.SOURCES.index(m["dataset"]) for m in dev])
            or not np.array_equal(z["length"].ravel(), np.log(d["visual"]))):
        raise ValueError("Changed training data, cross-split overlap or dev alignment")
    core = json.loads((r.OUT/"core_budget.json").read_bytes())
    saved, tag = r.artifact(cr.root()/"predictions.npz")
    plan = dict(cr.config(), inputs=seal, predictions=tag)
    if (core.pop("fingerprint") != CORE or r.fingerprint(core) != CORE
            or r.fingerprint(core["protocol"]["plan"]) != r.fingerprint(plan)):
        raise ValueError("Unrecognized development controls")
    reuse = {key: saved[name] if name == "F5" else d["scores"][r.METHODS.index(name)]
             for key, name in REUSED.items()}
    scores = fit(x, y, z, reuse)
    evidence = dict(unified=r.BASE_SHA, core=CORE, core_predictions=tag, input_seal=seal,
                    train_features=r.signature(x), dev_features=r.signature(z),
                    predictions=r.signature(scores), train=len(train), dev=len(dev),
                    raw_widths=ub.ex.ab.WIDTHS, table_updates=[
                        release["evidence"][s]["inputs"]["replaced"] for s in ("train", "dev")])
    return scores, evidence, core


def solve(k, kv, order, caps, scores, seed):
    lanes = {key: [] for key in scores if key not in REUSED}
    offset = 0
    for n, want, cap, peak, mem in caps.tolist():
        if cap != want:
            raise ValueError("Not an exact layout")
        perm = np.random.default_rng(seed+offset).permutation(n)
        ids = order[offset:offset+n][perm]
        c = np.where(kv[ids] > mem, peak+1, k[ids])
        inv = np.argsort(perm)
        for key in lanes:
            take = r.dp.optimize(c, scores[key][ids], cap, peak)
            lanes[key].extend(take[inv].tolist())
        offset += n
    if offset != len(order):
        raise ValueError("Incomplete batches")
    return {key: np.asarray(row, np.int8) for key, row in lanes.items()}


def routes(d, scores, blocks, extras, job, root, stamp):
    scene, size, rate, _ = job
    j = r.REAL.index(rate)
    order, caps = (np.stack([b[k] for b in blocks]) for k in ("order", "caps"))
    result = {key: extras[name] if name == "F5" else np.stack(
        [b["routes"][r.METHODS.index(name)] for b in blocks]) for key, name in REUSED.items()}
    new = []
    for seed, ids, limits in zip(r.SEEDS, order, caps, strict=True):
        groups = r.layout(d, scene, size, seed)
        expected = [[len(g), d["k"][g, j].sum(), d["k"][g, j].sum(),
                     d["k"][g, j].max(), d["kv"][g, j].max()] for g in groups]
        if not np.array_equal(ids, np.concatenate(groups)) or not np.array_equal(limits, expected):
            raise ValueError("Changed batch layout or resource limits")
        path = root/f"{r.key(job)}-{seed}.npz"
        identity = r.fingerprint([stamp, job, seed])
        if not path.exists():
            data = solve(d["k"], d["kv"], ids, limits, scores, seed)
            r.artifact(path, dict(data, stamp=np.array(identity)))
        data, _ = r.artifact(path)
        if data.pop("stamp").item() != identity or set(data) != set(FEATURES)-set(REUSED):
            raise ValueError("Incompatible diagnostic checkpoint")
        new.append(data)
    result.update({key: np.stack([row[key] for row in new]) for key in new[0]})
    return order, caps, result


def contrasts(d, ids, caps, hits):
    names = [*FEATURES, "fixed", "prior"]
    values = np.stack([hits[key] for key in names], axis=-1)
    image = rr.repeated_image_draws(d["image"][ids], d["source"][ids], values)
    batch = rr.batch_draws(caps, values)
    out = {}
    for key in (*COMPARISONS, *(s+"-"+b for s in FEATURES for b in ("fixed", "prior"))):
        a, b = key.split("-")
        delta = hits[a]-hits[b]
        change = delta.mean(1)*100
        row = dict(delta_correct=float(delta.sum(1).mean()), estimate_pp=float(change.mean()),
                   sd_pp=float(change.std(ddof=1)), seed_delta_pp=change.tolist(),
                   wins=int((change > 0).sum()), ties=int((change == 0).sum()))
        for label, draws in (("image", image), ("batch", batch)):
            pp = (draws[:, names.index(a)]-draws[:, names.index(b)])*100
            row[label+"_ci"] = np.percentile(pp, [2.5, 97.5]).tolist()
        out[key] = row
    return out


def diagnostic(d, ids, scores):
    """Rank 20-to-50 upgrades for unique dev questions before any layout constraints."""
    idx = ids[0]
    y = d["y"][idx]
    delta = y[:, 3]-y[:, 1]
    out = {}
    for key, p in scores.items():
        values = p[idx]
        gap = values[:, 3]-values[:, 1]
        out[key] = dict(auc_rescue=rr.auc(gap[None], (delta > 0)[None])["mean"],
                        net_mse=float(np.mean((gap-delta)**2)), brier_tiers=float(np.mean((values-y)**2)))
    return dict(n=len(idx), rescues=int((delta > 0).sum()), reversals=int((delta < 0).sum()), models=out)


def matched_pairs(d, scores):
    """Compare semantics on a shared set of pair budgets, separate from the batch replay."""
    a, b = report.mechanism._pairs(d)
    source = d["source"][a]
    rng = np.random.default_rng(2301)
    freq = np.zeros((5000, len(a)), dtype=int)
    for s in np.unique(source):
        n = int((source == s).sum())
        freq[:, source == s] = rng.multinomial(n, np.full(n, 1/n), size=len(freq))
    rows = {}
    for lo, hi in ((0, 1), (1, 2), (2, 3), (1, 3)):
        gain = d["y"][:, hi].astype(int)-d["y"][:, lo]
        diff = gain[a]-gain[b]
        use = diff != 0
        methods = {}
        for key, p in scores.items():
            gap = p[:, hi]-p[:, lo]
            vote = np.sign(gap[a]-gap[b])
            delta = .5*vote*diff
            methods[key] = dict(
                wins=int((delta > 0).sum()), losses=int((delta < 0).sum()),
                ties_informative=int((use & (vote == 0)).sum()),
                concordance=float(((vote[use]*np.sign(diff[use])+1)/2).mean()) if use.any() else None,
                delta_vs_random=float(delta.sum()),
                image_ci=np.percentile(freq @ delta, [2.5, 97.5]).tolist(),
                by_source={r.SOURCES[s]: float(delta[source == s].sum()) for s in np.unique(source)})
        rows[r.REAL[lo]+"-"+r.REAL[hi]] = dict(
            pairs=len(a), informative=int(use.sum()), oracle_delta=float(abs(diff).sum()/2), models=methods)
    return rows


def panel(d, scores, blocks, extras, job, root, stamp):
    ids, caps, assigned = routes(d, scores, blocks, extras, job, root, stamp)
    j = r.REAL.index(job[2])
    # Reuse the upstream batch-level cost and optimality checks, including the observed oracle.
    assigned["fixed"] = np.full_like(ids, j)
    for key, name in (("prior", "B8"), ("C9", "oracle")):
        assigned[key] = np.stack([b["routes"][r.METHODS.index(name)] for b in blocks])
    assigned["C7"] = assigned.pop("S3")
    methods, hits = report.check_and_measure(d, ids, caps, assigned, None, j)
    for table in (methods, hits):
        table["S3"] = table.pop("C7")
        table["oracle"] = table.pop("C9")
    comparisons = contrasts(d, ids, caps, hits)
    tasks = np.char.add(np.char.add(np.asarray(r.SOURCES)[d["source"]], "/"), d["task"])
    labels, counts = np.unique(tasks[ids[0]], return_counts=True)
    return dict(n=ids.shape[1], task_counts=dict(zip(labels.tolist(), counts.tolist())),
                methods=methods, comparisons=comparisons, diagnostic=diagnostic(d, ids, scores),
                assignments=r.signature(assigned))


def main():
    old, d, seal = cr.original()
    scores, evidence, core = prepare(d, seal)
    evidence["code"] = {Path(p).name: cr.models.code(p) for p in
                        (__file__, report.__file__, ub.__file__, ub.ex.ab.__file__, ub.learn.__file__)}
    stamp = r.fingerprint([PLAN, evidence])
    root = r.folder()/"diagnose_semantics"/stamp[:16]
    root.mkdir(exist_ok=True, parents=True)
    output = dict(protocol=PLAN, evidence=evidence, matched_pairs=matched_pairs(d, scores), panels={})
    for design, scene in PLAN["layouts"].items():
        output["panels"][design] = {}
        for rate in PLAN["rates"]:
            job = scene, PLAN["batch"], rate, "local"
            blocks, extra, upstream = report.trials(job, old, seal, evidence["core_predictions"], cr.root())
            if upstream != core["evidence"][r.key(job)]:
                raise ValueError("Changed upstream routes")
            p = panel(d, scores, blocks, extra, job, root, stamp)
            output["panels"][design][rate] = p
            print(design, rate, {k: round(p["methods"][k]["correct"], 2) for k in FEATURES}, flush=True)
    output["fingerprint"] = r.fingerprint(output)
    atomic_json(r.OUT/"diagnose_semantics.json", output)
    print(output["fingerprint"])


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
