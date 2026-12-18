"""Local, frozen 7B replay. All training and evaluation use natural_v1 train/dev only."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from experiments.ch4 import budget_dp as dp, directory_heads as heads
from experiments.ch4.directory_limits_report import LEGACY
from experiments.ch4 import natural_experiment as ex, natural_policy as pol
from experiments.ch4.budget_learn import SEEDS
from experiments.ch4.budget_pilot import atomic_json, digest
from experiments.ch4.budget_report import _unique, question_budget
from experiments.ch4.instruct_lock import freeze, numeric_hash, fingerprint
from experiments.ch4.natural_score import BASE, OUT, LABELS, SOURCES, references
from experiments.ch4.pair_probe import BYTES, read_features


PAIRS = (("lr_D5", "lr_D2"), ("lr_D5", "fixed"), ("lr_D5", "lr_D4"),
         ("lr_early_D5", "lr_D5"), ("lr_D5_net", "lr_D5"))
OLD = {"lr_D1": "lr_directory", "lr_D2": "lr_directory_dir11",
       "lr_early_D1": "lr_early_dir", "lr_early_D2": "lr_early_dir_dir11",
       "lr_early": "lr_early", "lr_text": "lr_text", "lr_length": "lr_length",
       "adapted_rule": "adapted_rule"}


def question_inputs(split, evidence):
    items, x, k, kv, runs = ex.blind(split)
    if runs != evidence[split]:
        raise ValueError("Changed run")
    all_parts = defaultdict(list)
    for i, item in enumerate(items):
        src = BASE/"run"/f"{split}-{i//100+1:02d}"/f"{i%100:03d}.json"
        blob = src.read_bytes()
        geometry = {"pages": json.loads(blob, object_pairs_hook=_unique)["pages"]}
        _, scores, _ = read_features(src.with_suffix(".npz"), blob, geometry)
        parts = heads.features(scores, k[i])
        if not np.array_equal(parts["D2"], x["directory"][i]):
            raise ValueError("D2 must reproduce the original head mean exactly")
        for name, vector in parts.items():
            all_parts[name].append(vector)
    x.update({key: np.stack(a) for key, a in all_parts.items()})
    return items, x, k, kv


def release(split):
    filename, expected = LEGACY[split]
    blob = (OUT/filename).read_bytes().replace(b"\r\n", b"\n")
    if digest(blob) != expected:
        raise ValueError("Unexpected grading release")
    return json.loads(blob, object_pairs_hook=_unique)


def data():
    previous = release("dev")
    evidence = previous["locked"]["evidence"]
    tr, x, tk, _ = question_inputs("train", evidence)
    items, z, k, kv = question_inputs("dev", evidence)
    old = release("train")
    if old["evidence"] != evidence["train"]:
        raise ValueError("Training runs changed")
    identities = []
    # Metadata is used to check the split and to define reporting groups only.
    for split, questions, records in (("train", tr, old["records"]), ("dev", items, previous["records"])):
        refs = references(split)
        _, ids = ex.ab.cohorts(refs, split)
        identities.append(ids)
        if any(any(q[t] != ref[t] for t in q) or ref["uid"] != record["uid"]
               for q, ref, record in zip(questions, refs, records, strict=True)):
            raise ValueError("Question or label order changed")
    if any(set(identities[0][key]).intersection(identities[1][key]) for key in identities[0]):
        raise ValueError("Cross-split duplicate")
    y = np.array([r["formatted"][:4] for r in old["records"]])
    return previous, items, (x, y, tk, z, k), kv


def checked_fit(stage, args, folder=ex.LOCAL):
    """A restart may reuse scores only if the model, features, costs and labels match."""
    stamp = fingerprint([stage, list(SEEDS), *[digest(Path(m.__file__).read_bytes().replace(b"\r\n", b"\n"))
                        for m in (heads, ex.ab.learn)],
                         [{k: numeric_hash(v) for k, v in a.items()} if isinstance(a, dict)
                          else numeric_hash(a) for a in args]])
    path = folder/f"head_fits_{stage}_{stamp[:12]}.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as f:
            scores = dict(f)
        if scores.pop("stamp").item() != stamp:
            raise ValueError("Changed inputs")
        signature = scores.pop("signature").item()
        if signature != fingerprint({key: numeric_hash(a) for key, a in scores.items()}):
            raise ValueError("Model cache corruption")
    else:
        scores = heads.fit(*args, stage=stage)
        signature = fingerprint({key: numeric_hash(a) for key, a in scores.items()})
        freeze(path, dict(scores, stamp=stamp, signature=signature))
    if any(a.shape != (len(SEEDS), len(args[-1]), 4) or not np.isfinite(a).all()
           for a in scores.values()):
        raise ValueError("Malformed model output")
    return scores, dict(inputs=stamp, predictions=signature)


def contrasts(delta, image_draws, groups, batch_draws):
    """Resample either images within source or entire allocation batches, not seeds."""
    sums = np.array([delta[g].sum() for g in groups])
    sizes = np.array([len(g) for g in groups])
    batch = sums[batch_draws].sum(1)/sizes[batch_draws].sum(1)
    def ci(v):
        return np.percentile(100*v, [2.5, 97.5]).tolist()
    return dict(delta_pp=100*delta.mean(), image_ci=ci(delta[image_draws].mean(1)),
                batch_ci=ci(batch), batch_delta=sums.tolist())


def controls(values, items):
    tier = np.array([pol.LANES.index(question_budget(q["question"])) for q in items])
    values["adapted_rule"] = -np.abs(tier[:, None]-np.arange(4))
    return tier


def make_groups(rows, layout):
    mixed = pol.batches([r["image"] for r in rows])
    if layout == "mixed":
        return mixed
    if layout == "regrouped":
        # Sensitivity only. Different batches, with their own matched fixed caps.
        groups = []
        for ds in SOURCES:
            indices = np.asarray([i for i, r in enumerate(rows) if r["dataset"] == ds])
            if len(indices):
                groups.extend(indices[part] for part in pol.batches([rows[i]["image"] for i in indices]))
        return groups
    if layout != "within_source":
        raise ValueError("Unknown layout")
    # Each original batch is partitioned into independent source subproblems.
    # Enforce source-specific total K and keep the original batch peak caps.
    return [g for m in mixed for ds in SOURCES if len(g := np.array(
        [i for i in m if rows[i]["dataset"] == ds], dtype=int))]


def allocate(k, kv, values, rows, j, layout):
    groups = make_groups(rows, layout)
    batches = groups if layout == "regrouped" else make_groups(rows, "mixed")
    source = np.array([r["dataset"] for r in rows])
    if layout in ("mixed", "regrouped"):
        choices, uniform = pol.decide(k, kv, groups, values, j)
    else:
        choices = {n: np.full((len(SEEDS), len(k)), -1, dtype=int) for n in values}
        uniform = np.zeros_like(k, dtype=float)
        for g in groups:
            parent, = [b for b in batches if g[0] in b]
            peak, max_mem = int(k[parent, j].max()), kv[parent, j].max()
            cost = np.where(kv[g] > max_mem, peak+1, k[g])
            cap = int(k[g, j].sum())
            uniform[g] = dp.uniform(cost, cap, peak)
            for s, seed in enumerate(SEEDS):
                order = np.random.default_rng(seed+int(g[0])).permutation(len(g))
                for name, u in values.items():
                    x = u[s] if u.ndim == 3 else u
                    choices[name][s, g[order]] = dp.optimize(cost[order], x[g[order]], cap, peak)
    choices["fixed"] = np.full((1, len(k)), j)
    for name, routes in choices.items():
        if ((routes < 0).any() or (routes > 3).any()
                or any(not (k[g, routes[:, g]].sum(1) == k[g, j].sum()).all() for g in groups)):
            raise ValueError(f"Wrong per-group allocation for {name}")
        for g in batches:
            if k[g, routes[:, g]].max() > k[g, j].max() or kv[g, routes[:, g]].max() > kv[g, j].max():
                raise ValueError("Peak cap violated")
    if (not np.allclose(uniform.sum(1), 1) or any(
            not np.isclose((uniform[g]*k[g]).sum(), k[g, j].sum()) for g in groups)
            or any((k[g][uniform[g] > 0].max() > k[g, j].max()
                    or kv[g][uniform[g] > 0].max() > kv[g, j].max()) for g in batches)):
        raise ValueError("Random baseline cost mismatch")
    if layout != "mixed" and any(len(set(source[g])) != 1 for g in groups):
        raise ValueError("Source grouping failed")
    return choices, uniform


def breakdown(rows, outcomes):
    source = defaultdict(list)
    task = defaultdict(list)
    for i, row in enumerate(rows):
        source[row["dataset"]].append(i)
        task[row["dataset"]+"/"+row["task"]].append(i)
    def accuracy(groups):
        return {key: dict(n=len(ids), correct=float(outcomes[ids].sum()),
                          accuracy=float(outcomes[ids].mean())) for key, ids in groups.items()}
    return dict(by_source=accuracy(source), by_task=accuracy(task))


def resources(w, k, kv, xfer):
    return dict(mean_k=float((w*k).sum()/len(w)), peak_k=int(k[w > 0].max()),
                kv_mib=float((w*kv).sum()/len(w)/2**20), peak_kv_mib=float(kv[w > 0].max()/2**20),
                refill_mib=float((w*xfer).sum()/len(w)/2**20),
                total_bytes=float((w*xfer).sum()), total_k=float((w*k).sum()))


def assess(choices, uniform, rows, k, kv, y, j, draws):
    cuts = ex.labels(rows, "truncated")
    weights = {key: np.eye(4)[a].mean(0) for key, a in choices.items()}
    weights["random"] = uniform
    outcomes = {name: (w*y).sum(1) for name, w in weights.items()}
    results = {}
    for name, w in weights.items():
        down = k < k[:, j:j+1]
        lost = down & (y < y[:, j:j+1])
        count = float((w*down).sum())
        mistakes = float((w*lost).sum())
        refs = {"fixed", "random", "lr_D2", "lr_D5"}
        if name.startswith("lr_early_D"):
            refs.add("lr_"+name.split("_")[-1])
        if name.endswith(("_rescue", "_net", "_cost")):
            refs.add(name.rsplit("_", 1)[0])
        refs.update(ref for key, ref in PAIRS if key == name)
        result = outcomes[name]
        seeds = [int(y[np.arange(len(y)), a].sum()) for a in choices.get(name, [])]
        results[name] = dict(correct=float(result.sum()), accuracy=float(result.mean()),
                             per_seed=seeds, tiers=w.sum(0).tolist(),
                             truncated_rate=float((w*cuts).sum()/len(y)),
                             downgrade_count=count, false_downgrade=mistakes/len(y),
                             conditional_error=mistakes/count if count else None,
                             comparisons={ref: contrasts(result-outcomes[ref], *draws)
                                          for ref in sorted(refs-{name}) if ref in outcomes},
                             **breakdown(rows, result), **resources(w, k, kv, k*BYTES))
    return results


def pair_metrics(rows, values, y, k):
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[r["image"]].append(i)
    a, b = np.array([v for v in groups.values() if len(v) == 2]).T
    if len(a) != 120 or not np.array_equal(k[a], k[b]):
        raise ValueError("Expected 120 same-image pairs")
    a_high, b_high = y[a, 3]+y[b, 1], y[b, 3]+y[a, 1]
    rand = (a_high+b_high)/2
    valid = a_high != b_high
    methods = {}
    for name, raw in values.items():
        gap = np.atleast_2d(raw[..., 3]-raw[..., 1])
        score = np.where(gap[:, a] > gap[:, b], a_high,
                         np.where(gap[:, a] < gap[:, b], b_high, rand))
        methods[name] = dict(expected_correct=float(score.sum(1).mean()),
                             delta_vs_random=float((score-rand).sum(1).mean()),
                             tied_informative=float((gap[:, a[valid]] == gap[:, b[valid]]).sum(1).mean()))
    return dict(pairs=len(a), informative=int(valid.sum()), random=float(rand.sum()),
                oracle=int(np.maximum(a_high, b_high).sum()), methods=methods)


def auc_parts(s, event, source):
    """Exact case/control-pair weighting; report same-source and cross-source ranks."""
    pos, neg = np.flatnonzero(event == 1), np.flatnonzero(event == 0)
    diff = s[:, pos, None]-s[:, None, neg]
    credit = (diff > 0).astype(float) + .5*(diff == 0)
    within = source[pos, None] == source[None, neg]
    return {key: dict(pairs=int(mask.sum()),
                      auc=float(credit[:, mask].mean()) if mask.any() else None)
            for key, mask in (("same_source", within), ("cross_source", ~within))}


def gains(values, y, k, rows):
    """AUC ranks +1 against 0 and -1. Keep net and rescue probability errors separate."""
    delta = y[:, 3]-y[:, 1]
    event = (delta > 0).astype(int)
    mib = (k[:, 3]-k[:, 1])*BYTES/2**20
    if not (mib > 0).all():
        raise ValueError("No positive incremental cost")
    metrics = {}
    source = np.asarray([r["dataset"] for r in rows])
    for name, values4 in values.items():
        s = np.atleast_2d(values4[..., 3]-values4[..., 1])
        auc = [float(roc_auc_score(event, row)) for row in s] if len(np.unique(event)) == 2 else []
        m = dict(auc=float(np.mean(auc)) if auc else None, per_seed_auc=auc,
                 **auc_parts(s, event, source))
        source_auc = {}
        for ds in SOURCES:
            use = source == ds
            if len(np.unique(event[use])) == 2:
                source_auc[ds] = float(np.mean([roc_auc_score(event[use], row[use]) for row in s]))
        m["auc_by_source"] = source_auc
        if name.endswith("_rescue"):
            m["rescue_brier"] = float(((s-event)**2).mean())
        elif name != "adapted_rule":
            m["net_mse"] = float(((s-delta)**2).mean())
            m["rate_mse"] = float((((s-delta)/mib)**2).mean())
        metrics[name] = m
    return dict(rescues=int(event.sum()), reversals=int((delta < 0).sum()),
                events_by_source={ds: int(sum(event[i] for i, r in enumerate(rows) if r["dataset"] == ds))
                                  for ds in SOURCES},
                zero_net_mse=float((delta**2).mean()), methods=metrics)


def unmatched(rows, tier):
    y = ex.labels(rows, "correct", LABELS)
    k = ex.labels(rows, "k", LABELS)
    mem = ex.labels(rows, "live_visual_kv_mb", LABELS)*2**20
    xfer = ex.labels(rows, "pcie_bytes", LABELS)
    cuts = ex.labels(rows, "truncated", LABELS)
    result = {}
    for key in (*LABELS, "original_rule"):
        ix = tier if key == "original_rule" else np.full(len(y), LABELS.index(key))
        w = np.eye(len(LABELS))[ix]
        outcome = (w*y).sum(1)
        result[key] = dict(correct=int(outcome.sum()), accuracy=float(outcome.mean()),
                           truncated_rate=float((w*cuts).sum()/len(y)),
                           **resources(w, k, mem, xfer), **breakdown(rows, outcome))
    return result


def check_reference(previous, values, choices, target):
    with np.load(ex.LOCAL/"ablation_formatted.npz", allow_pickle=False) as old:
        if freeze(ex.LOCAL/"ablation_formatted.npz", dict(old), verify_only=True) != (
                previous["locked"]["seals"]["formatted"]):
            raise ValueError("Changed prior prediction archive")
        for key, old_name in OLD.items():
            if key != "adapted_rule" and not np.array_equal(values[key], old["p."+old_name]):
                raise ValueError("Probability mismatch: "+key)
            if not np.array_equal(choices[key], old[target+"."+old_name]):
                raise ValueError("Old DP choices differ: "+key)


def run(stage):
    previous, items, args, kv = data()
    k = args[-1]
    scores, fits = {}, {}
    for i in range(1, stage+1):
        part, fits[str(i)] = checked_fit(i, args)
        scores.update(part)
    tier = controls(scores, items)
    print("Model scores ready", len(scores)-1, flush=True)
    # This dev split was already explored in natural_ablation. No claim of unseen testing.
    rows, evidence = ex.fmt.load(ex.SHARDS["dev"], split="dev")
    if evidence != previous["locked"]["evidence"]["dev"]:
        raise ValueError("Changed dev checkpoints")
    for i, r in enumerate(rows):
        if (r["uid"] != previous["records"][i]["uid"] or
                r["dataset"] != previous["records"][i]["dataset"]):
            raise ValueError("Metadata mismatch")
    views = {key: ex.score_view(rows, key) for key in ex.SCORES}
    for key in views:
        if not np.array_equal(ex.labels(views[key], "correct", LABELS),
                              [r[key] for r in previous["records"]]):
            raise ValueError("Previously frozen grading changed")
    rows = views["formatted"]
    y = ex.labels(rows, "correct")
    if (not np.array_equal(ex.labels(rows, "k"), k)
            or not np.array_equal(ex.labels(rows, "live_visual_kv_mb")*2**20, kv)
            or not np.array_equal(ex.labels(rows, "pcie_bytes"), k*BYTES)):
        raise ValueError("Measured and predicted cost differ")
    images = pol.boot_draws(rows)
    report = dict(protocol=dict(
        stage=stage, widths=heads.WIDTHS, seeds=SEEDS, candidates=pol.LANES,
        population="600 train, 300 previously explored dev. 64-token legacy, formatted grade.",
        feature="Only first routed group. Train-only PCA. D5 Jaccard at candidate R20.",
        primary="R20 D5 vs D2 and fixed, D5 vs D4, early+D5 vs D5. Stage 2 D5 net vs D5.",
        targets="Correctness; direct rescue (ignores reversals), net LR or incremental gain/MiB "
                "ridge converted to gains. Use direct 8.3-20, 20-30 and 20-50 contrasts.",
        uncertainty="5000 source-stratified image and 5000 batch bootstraps, paired and conditional "
                    "on allocation, per-item seed mean. No selection correction. No independent test.",
        same_image="One R20 and R50 per double-question image. Ties average both orientations. "
                   "Exclude singleton tables.",
        limits="Each batch exact total K, peak K and live visual memory capped by fixed point. "
               "Within_source also enforces each source's fixed total K inside each original batch. "
               "Regrouped is post-hoc: group by source first, using ~20 questions per batch and new fixed caps.",
        gain="AUC ranks observed 20->50 rescues vs all other cases. Same/cross-source AUC weights "
             "every eligible positive-negative pair equally. Net MSE targets -1/0/1, "
             "rate MSE targets net/MiB, rescue Brier targets 0/1. Different losses are not interchangeable.",
        baselines="Original rule and fixed tiers use their own costs. Random is uniform feasible expectation. "
                  "Oracle uses outcomes. No online latency measurement."),
        evidence=dict(fits=fits, dev=evidence, legacy_seal=previous["locked"]["seals"]["formatted"]),
        unmatched=unmatched(rows, tier), gain=gains(scores, y, k, rows),
        same_image=pair_metrics(rows, scores, y, k))
    routes = {}
    report["allocation_space"] = {}
    for layout in ("mixed", "within_source", "regrouped"):
        report[layout] = {}
        report["allocation_space"][layout] = {}
        groups = make_groups(rows, "regrouped" if layout == "regrouped" else "mixed")
        batch_draws = np.random.default_rng(43).integers(len(groups), size=(5000, len(groups)))
        draws = (images, groups, batch_draws)
        for j, target in enumerate(pol.LANES[1:3], 1):
            choices, random = allocate(k, kv, dict(scores, oracle=y), rows, j, layout)
            # Under uniform feasible allocation, a nonzero marginal means that the
            # corresponding tier is attainable. Sequences here contain <=21 rows.
            can_change = (random > 0).sum(1) > 1
            subgroups = make_groups(rows, layout)
            report["allocation_space"][layout][target] = dict(
                groups=len(subgroups), flexible_questions=int(can_change.sum()),
                forced_groups=sum(not can_change[g].any() for g in subgroups),
                batch_caps=[dict(count=len(g), total_k=int(k[g,j].sum()), peak_k=int(k[g,j].max()),
                                 peak_kv_mib=float(kv[g,j].max()/2**20)) for g in groups])
            if layout == "mixed":
                check_reference(previous, scores, choices, target)
            records = assess(choices, random, rows, k, kv, y, j, draws)
            for name, route in choices.items():
                routes[f"{layout}.{target}.{name}"] = route
                if name != "oracle":
                    records[name]["regrade"] = {
                        key: float(ex.labels(v, "correct")[np.arange(len(y)), route].sum(1).mean())
                        for key, v in views.items()}
            report[layout][target] = records
            print(layout, target, {k: round(v["correct"], 2) for k, v in records.items()}, flush=True)
    routes["signature"] = fingerprint(fits)
    # Keep the original two-layout seals intact and bind the supplementary routes separately.
    regrouped = {k: routes.pop(k) for k in list(routes) if k.startswith("regrouped.")}
    report["evidence"]["regrouped"] = freeze(
        ex.LOCAL/f"head_regrouped_stage{stage}.npz", dict(regrouped, signature=routes["signature"]))
    seal = freeze(ex.LOCAL/f"head_routes_stage{stage}.npz", routes)
    report["evidence"]["routes"] = seal
    if stage == 2:
        with np.load(ex.LOCAL/"head_routes_stage1.npz", allow_pickle=False) as archive:
            for key in archive.files:
                if key != "signature" and not np.array_equal(archive[key], routes[key]):
                    raise ValueError(f"Stage 1 choice changed: {key}")
        from experiments.ch4 import directory_rescue
        report["rescue_controls"] = directory_rescue.run(report)
    out = ex.LOCAL/"heads_stage1.json" if stage == 1 else OUT/"directory_heads.json"
    atomic_json(out, report)
    print(out, seal)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=int, choices=(1, 2))
    with threadpool_limits(limits=1):
        run(parser.parse_args().stage)
