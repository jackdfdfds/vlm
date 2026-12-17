"""Offline budget audit on the original outcomes. Does not benchmark KV offload."""
import argparse
from collections import defaultdict
import io
import json
from pathlib import Path
import platform

import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score
import sklearn
from threadpoolctl import threadpool_limits

from experiments.ch4.budget_dp import optimize, uniform
from experiments.ch4.budget_learn import (
    BLOCKS, MODELS, SEEDS, fit_model, partitions, predict, prepare, project_fit, run_fold, transform,
)
from experiments.ch4.budget_pilot import LANES, ROOT, digest, read_sources
from experiments.ch4.budget_report import _record
from experiments.ch4.directory_audit import REPLICA


def fixed_choices(rows):
    choices = {l: np.full(len(rows), j) for j, l in enumerate(LANES)}
    for key in ("question_label", "rule_label"):
        choices[key] = np.array([LANES.index(r[key]) for r in rows])
    return choices


def resources(k, choices):
    ix = np.arange(len(k))
    # Matched runs constrain each fold's total K and the pilot-wide peak K.
    out = {}
    for name, choice in choices.items():
        if name != "F":
            cost = k[ix, choice]
            out[name] = (cost, int(cost.max()))
    # A separate Pareto sweep with one common peak cap across all points.
    peak = out["question_label"][1]
    if peak < out["R30"][1]:
        raise ValueError("Common peak cannot support R30")
    upper = (k[:, :4] <= peak).sum(1) - 1
    for label, lo, hi in (("mix1", 0, 1), ("mix2", 1, 2), ("mix3", 2, upper)):
        out[label] = (k[ix, np.where(ix % 2, lo, hi)], peak)
    for label in LANES[:3]:
        out["cap_"+label] = (out[label][0], peak)
    out["cap_max"] = (k[ix, upper], peak)
    return out


def route(test_k, predictions, total, peak):
    """Policy has no access to test outcomes. One row of weights per held-out question."""
    return {name: np.eye(4)[optimize(test_k, p, total, peak)] for name, p in predictions.items()}


def baselines(test_k, truth, total, peak):
    result = {"random": uniform(test_k, total, peak)}
    for exact, label in ((True, "oracle"), (False, "oracle_cap")):
        result[label] = np.eye(4)[optimize(test_k, truth, total, peak, exact=exact)]
    return result


def evaluate(x, y, k, source, grid, root, evidence):
    assignments = defaultdict(dict)
    probs, profile, splits = {}, {}, []
    shape = (len(SEEDS), len(y), 4)
    for s, seed in enumerate(SEEDS):
        splits.append([])
        for f, (tr, te) in enumerate(partitions(source, seed)):
            splits[-1].append(te.tolist())
            pred, timing = run_fold(root/"learn_folds", evidence, x, y, tr, te, seed, f)
            profile.update(timing)
            for key, p in pred.items():
                if key not in probs:
                    probs[key] = np.full(shape, np.nan)
                probs[key][s, te] = p
            for point, (target, peak) in grid.items():
                cost = k[te, :4]
                total = int(target[te].sum())
                decisions = route(cost, pred, total, peak)
                decisions.update(baselines(cost, y[te, :4], total, peak))
                for key, weights in decisions.items():
                    spent = (cost*weights).sum()
                    if ((cost[weights > 0] > peak).any() or not np.allclose(weights.sum(1), 1)
                            or spent > total+1e-7 or (key != "oracle_cap" and abs(spent-total) > 1e-7)):
                        raise AssertionError("Unmatched capacity")
                    if key not in assignments[point]:
                        assignments[point][key] = np.full(shape, np.nan)
                    assignments[point][key][s, te] = weights
        print(seed, "finished", flush=True)
    return assignments, probs, profile, splits


def bootstrap(source, draws=5000):
    """Image-cluster resampling within source. The five repeats are never counted as five images."""
    rng = np.random.default_rng(42)
    blocks = [np.flatnonzero(source[::2] == t) for t in np.unique(source)]
    ids = np.hstack([rng.choice(b, (draws, len(b))) for b in blocks])
    return np.stack([ids*2, ids*2+1], axis=-1).reshape(draws, -1)


def paired(a, b, resamples):
    d = a-b
    ci = np.percentile(d.mean(0)[resamples].mean(1)*100, [2.5, 97.5])
    delta = d.sum(1)
    return dict(delta_correct=delta.mean(), ci_pp=ci.tolist(),
                wins=int((delta > 1e-8).sum()), per_seed=delta.tolist())


def outcome_tables(rows, y, k):
    n = np.array([r["visual"] for r in rows])[:, None]
    a = np.array([r["anchors"] for r in rows])[:, None]
    # Qwen3-VL-4B, 4 full layers, 32 deep, 8 KV heads, dim=128, K+V in BF16.
    payload = (4*n + 32*(a + 4*k))*4096 / 2**20
    # One "added" is one head/group page shared over eight layers. Initial load excluded.
    added, truncated = [np.array([[r["results"][l][field] for l in LANES] for r in rows])
                        for field in ("added", "truncated")]
    missed = np.zeros_like(y)
    for j in range(3):
        missed[:, j] = (1-y[:, j])*y[:, j+1:4].max(1)
    return dict(correct=y, truncated=truncated, missed=missed, k=k, kv_MiB=payload,
                added=added, refresh_MiB=added*16384/2**20)


def summary(weights, tables, tasks, source):
    # [repeat, question, lane]. For random these are exact marginal probabilities.
    metrics = {key: (weights*matrix[:, :weights.shape[-1]]).sum(2) for key, matrix in tables.items()}
    scores = metrics["correct"]
    def group(labels):
        return {label: float(scores[:, labels == label].mean()) for label in np.unique(labels)}
    mask = (weights > 0).any(0)
    peak = {key: tables[key][:, :weights.shape[-1]][mask].max().item() for key in ("k", "kv_MiB")}
    result = dict(correct=scores.sum(1).mean(), accuracy=scores.mean(), per_seed=scores.sum(1).tolist(),
                  by_task=group(tasks), by_source=group(source), peak=peak,
                  mean={key: m.mean() for key, m in metrics.items() if key != "correct"},
                  lane_counts=weights.sum(1).mean(0).tolist())
    return result, scores


def probability_stats(probs, y):
    gain = y[:, 2] - y[:, 0]
    diff = gain[::2] - gain[1::2]
    informative = diff != 0
    result = {}
    for name, p in probs.items():
        predicted = p[:, :, 2] - p[:, :, 0]
        auc = [roc_auc_score(gain > 0, d) for d in predicted]
        # Tied predictions earn 1/2. Only compare questions on the same image
        # where the observed gains are different. Neither score changes routing.
        order = (predicted[:, ::2] - predicted[:, 1::2])*diff
        concordance = (.5 + .5*np.sign(order[:, informative])).sum(1)
        result[name] = dict(brier_by_tier=((p-y[None, :, :4])**2).mean((0, 1)).tolist(),
                            gain_mse=((predicted-gain)**2).mean(), gain_auc=auc,
                            informative_pairs=int(informative.sum()), concordant_pairs=concordance.tolist(),
                            gain_auc_mean=np.mean(auc))
    return result


def contrasts(scores, base, resamples):
    refs = {"vs_base": base, "vs_random": scores["random"]}
    stats = {}
    for name, actual in scores.items():
        comparisons = refs.copy()
        if name.split("_")[0] in MODELS:
            family, feature = name.split("_", 1)
            comparisons["vs_length"] = scores[family+"_length"]
            if feature.endswith("_dir"):
                comparisons["vs_semantic"] = scores[family+"_"+feature[:-4]]
        stats[name] = {key: paired(actual, ref, resamples) for key, ref in comparisons.items()}
    return stats


def passes(pair, delta):
    return pair["wins"] >= 4 and pair["delta_correct"] >= delta-1e-8


def gate(points):
    eligible = []
    for here, other in (("R20", "R30"), ("R30", "R20")):
        for name in ("lr_prefill", "lr_prefill_dir"):
            p = points[here]["paired"][name]
            if (passes(p["vs_base"], 2) and passes(p["vs_length"], 2)
                    and points[other]["paired"][name]["vs_base"]["delta_correct"] >= -1
                    and (name == "lr_prefill" or passes(p["vs_semantic"], 1))):
                eligible.append([here, name])
    return eligible


def aggregate(rows, y, k, source, choices, grid, assignments):
    resamples = bootstrap(source)
    tasks = np.array([r["task"] for r in rows])
    tables = outcome_tables(rows, y, k)
    fixed, references, results = {}, {}, {}
    for name, choice in choices.items():
        w = np.eye(5)[choice][None, :, :]
        fixed[name], references[name] = summary(w, tables, tasks, source)
    for point, (target, peak) in grid.items():
        metrics, scores = {}, {}
        for key, w in assignments[point].items():
            metrics[key], scores[key] = summary(w, tables, tasks, source)
            if key not in ("random", "oracle", "oracle_cap"):
                # Same image, same page cost, opposite question. Diagnostic, no rerouting.
                swap = (w[:, np.arange(len(rows)) ^ 1] * y[None, :, :4]).sum(2)
                metrics[key]["vs_pair_swap"] = paired(scores[key], swap, resamples)
        result = dict(total=int(target.sum()), peak=peak, methods=metrics)
        if point in references:
            result["paired"] = contrasts(scores, references[point], resamples)
        results[point] = result
    return fixed, results


def sensitivity(root, y, choices, assignments):
    """Rescore the original decisions only. No retraining or changing the held-out batches."""
    refs, images = read_sources(root)
    pixels, hashes = set(), []
    for blob in images.values():
        with Image.open(io.BytesIO(blob)) as image:
            pixels.add((image.size, digest(image.convert("RGB").tobytes())))
            gray = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
            hashes.append(gray[:, 1:] > gray[:, :-1])
    if len(pixels) != 32:
        raise ValueError("Repeated decoded pixels")
    closest = min(int((a != b).sum()) for i, a in enumerate(hashes) for b in hashes[:i])
    repeat = []
    for i in REPLICA:
        raw = json.loads((root/"l4_grouped"/f"{i:03d}.json").read_bytes())
        if raw["image_sha256"] != refs[i]["image_sha256"] or raw["question"] != refs[i]["question"]:
            raise ValueError("Reference mismatch")
        r = _record({**refs[i], **raw}, i)
        repeat.append([r["results"][l]["correct"] for l in LANES])
    excluded_images = np.array([1, 12, 19, 31]) // 2
    keep = np.flatnonzero(~np.isin(np.arange(len(y)) // 2, excluded_images))
    out = dict(unique_rgb=len(pixels), min_dhash_distance=closest)
    for label, ids, outcomes in (("primary16", REPLICA, y[REPLICA]),
                                 ("l4_16", REPLICA, np.array(repeat)),
                                 ("no_ambiguous_images56", keep, y[keep])):
        stats = {"fixed": {name: int(outcomes[np.arange(len(ids)), choice[ids]].sum())
                           for name, choice in choices.items()}}
        for point in ("R20", "R30", "question_label"):
            stats[point] = {name: (w[:, ids] * outcomes[None, :, :4]).sum((1, 2)).mean()
                            for name, w in assignments[point].items()
                            if name.split("_")[0] in MODELS}
        out[label] = stats
    return out


def matched_rule(y, k, source, splits, grid, assignments, choices):
    """Exploratory projection of the existing question rule onto tighter budgets.

    Minimize total absolute displacement in tier indices. Resolve ties with the
    same shuffled fold order as learned policies. No re-tuning on pilot answers.
    """
    tier = choices["question_label"]
    samples = bootstrap(source)
    result = {}
    for point in ("R20", "R30", "question_label"):
        costs, peak = grid[point]
        routed = np.empty((len(splits), len(y)), dtype=int)
        for s, folds in enumerate(splits):
            for te in folds:
                value = -np.abs(tier[te, None] - np.arange(4))
                routed[s, te] = optimize(k[te, :4], value, int(costs[te].sum()), peak)
        actual = y[np.arange(len(y)), routed]
        result[point] = dict(correct=actual.sum(1).mean(), per_seed=actual.sum(1).tolist(),
                             comparisons={name: paired((w*y[None, :, :4]).sum(2), actual, samples)
                                          for name, w in assignments[point].items()
                                          if name.split("_")[0] in MODELS})
    return result


def hold_source_out(x, y, k, source, choices):
    """Exploratory transfer test at R20. All examples from the target source stay out of fitting."""
    out = {}
    for tag in np.unique(source):
        tr = np.flatnonzero(source != tag)
        te = np.flatnonzero(source == tag)
        peak, total = int(k[:, 1].max()), int(k[te, 1].sum())
        rule = -np.abs(choices["question_label"][te, None] - np.arange(4))
        proba = {"adapted_rule": rule}
        for key, names in BLOCKS.items():
            parts = {n: project_fit(n, x[n][tr]) for n in names}
            model = fit_model("lr", transform(parts, x, tr), y[tr, :4], SEEDS[0])
            proba[key] = predict(model, transform(parts, x, te))
        # Allocate the entire held-out source as a single batch. Seeds randomize DP ties only.
        metrics = defaultdict(list)
        for seed in SEEDS:
            order = np.random.default_rng(seed).permutation(len(te))
            for name, values in proba.items():
                idx = te[order]
                lanes = optimize(k[idx, :4], values[order], total, peak)
                metrics[name].append(int(y[idx, lanes].sum()))
        out[tag] = dict(n=len(te), total=total, peak=peak, fixed=int(y[te, 1].sum()),
                        correct={key: float(np.mean(v)) for key, v in metrics.items()})
    return out


def source_accounting(y, k, source, splits, predictions, weights):
    """Same models and folds, but each source now keeps its own R20 page total."""
    result = {}
    cap = int(k[:, 1].max())
    for tag in np.unique(source):
        ids = np.flatnonzero(source == tag)
        part = dict(fixed_pages=int(k[ids, 1].sum()), fixed_correct=int(y[ids, 1].sum()))
        for key in ("lr_length", "lr_text", "lr_prefill", "lr_prefill_dir"):
            original = weights[key][:, ids]
            scores, upper = [], []
            for s, folds in enumerate(splits):
                score = ceiling = 0
                for te in folds:
                    te = np.asarray(te)[source[te] == tag]
                    local = int(k[te, 1].sum())
                    costs = k[te, :4]
                    z = optimize(costs, predictions[key][s, te], local, cap)
                    opt = optimize(costs, y[te, :4], local, cap)
                    score += int(y[te, z].sum())
                    ceiling += int(y[te, opt].sum())
                scores.append(score)
                upper.append(ceiling)
            part[key] = dict(pages=(original*k[None, ids, :4]).sum((1, 2)).mean(),
                             correct=(original*y[None, ids, :4]).sum((1, 2)).mean(),
                             restricted=scores)
            part["restricted_oracle"] = upper
        result[tag] = part
    return result


def pareto(report, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sweep = [v for p, v in report["points"].items()
             if p.startswith(("cap_", "mix")) or p == "question_label"]
    sweep.sort(key=lambda x: x["total"])
    x = np.array([v["total"]/64 for v in sweep])
    fig, (ax, detail) = plt.subplots(1, 2, figsize=(12.6, 5.45), width_ratios=[1.4, 1])
    fig.subplots_adjust(left=.068, right=.975, bottom=.24, top=.79, wspace=.22)
    title = f"Left panel: peak cap of {sweep[0]['peak']} pages per head and group"
    fig.text(.067, .926, "Visual page allocation and answer accuracy",
             fontsize=17, fontweight="bold", color="#142c45")
    fig.text(.067, .862, f"{title}   /   32 images, 64 questions   /   Mean of five grouped splits",
             fontsize=10, color="#526276")
    for box in (ax, detail):
        box.spines[["top", "right", "left"]].set_visible(False)
        box.spines["bottom"].set_color("#bfcbd4")
        box.tick_params(length=0, pad=6, colors="#3b5466")
        box.grid(axis="y", color="#e1e7ec", linewidth=.7)
        box.set_axisbelow(True)
    ax.set_xlabel("Mean non-anchor pages per head and group", labelpad=9)
    ax.set_ylabel("Accuracy (%)", labelpad=8)
    series = [("oracle", "Hindsight", "#68727f", "--"), ("random", "Random", "#a6acb3", ":"),
              ("lr_prefill", "Prefill", "#1676a8", "-"), ("lr_prefill_dir", "Prefill + directory", "#be481c", "-")]
    for method, label, color, dash in series:
        ys = np.array([v["methods"][method]["accuracy"]*100 for v in sweep])
        keep = np.r_[True, ys[1:] > np.maximum.accumulate(ys[:-1])+1e-7]
        ax.plot(x[keep], ys[keep], dash, color=color, linewidth=1.9, label=label)
        ax.scatter(x, ys, color=color, s=22, zorder=3)
    for i, label in enumerate(("R083", "R20", "R30", "question_label")):
        m = report["fixed"][label]
        ax.scatter(m["mean"]["k"], 100*m["accuracy"], s=60, marker="D" if i < 3 else "*",
                   color="#152e46", zorder=5,
                   label="Fixed" if i == 0 else ("Question rule" if i == 3 else None))
    ax.legend(ncol=3, fontsize=8.5, frameon=False, bbox_to_anchor=(.49, -.23),
              loc="upper center", borderaxespad=0)
    detail.set_title("Added value of directory features", loc="left", fontsize=11, pad=12)
    detail.axvline(0, color="#627689", linestyle=":", linewidth=1)
    names = []
    for i, point in enumerate(("R20", "R30", "question_label")):
        v = report["points"][point]
        ci = v["paired"]["lr_prefill_dir"]["vs_semantic"]
        lo, hi = ci["ci_pp"]
        value = ci["delta_correct"]*100/64
        detail.plot([lo, hi], [2-i]*2, color="#be481c", linewidth=2)
        detail.scatter(value, 2-i, color="#be481c", s=42, zorder=4)
        names.append(f"{v['total']}/{v['peak']}")
    detail.set_yticks([2, 1, 0], names)
    detail.set_ylim(-.55, 2.55)
    detail.set_xlabel("Accuracy difference (percentage points)", labelpad=9)
    fig.text(.605, .08, "Rows show total / peak cap. Bars show paired 95% image bootstrap\n"
             "intervals for fusion minus prefill. Lines at left connect each policy’s\n"
             "non-dominated points. All learned curves use logistic regression.",
             color="#526276", fontsize=8.7, va="center")
    fig.savefig(output, dpi=175, facecolor="white")
    plt.close(fig)


def run(root, output):
    x, y, k, source, rows, audit = prepare(root)
    choices = fixed_choices(rows)
    grid = resources(k, choices)
    assignments, predictions, profile, splits = evaluate(x, y, k, source, grid, root, audit)
    fixed, points = aggregate(rows, y, k, source, choices, grid, assignments)
    report = dict(
        protocol=dict(seeds=SEEDS, test_indices=splits, labels=LANES, targets=LANES[:4],
                      dimensions={n: a.shape[1] for n, a in x.items()}, sklearn=sklearn.__version__,
                      numpy=np.__version__, cpu=platform.processor(), bootstrap_images=5000,
                      measured_offload=False, estimates_only=["kv_MiB", "refresh_MiB"],
                      timings="First training fold, sklearn CPU, per request including projection only"),
        evidence=audit, nonmonotone_four=np.flatnonzero((np.diff(y[:, :4]) < 0).any(1)).tolist(),
        y=y.tolist(), profile=profile, probability=probability_stats(predictions, y),
        fixed=fixed, points=points, eligible=gate(points),
        exploratory_sources=source_accounting(y, k, source, splits, predictions, assignments["R20"]),
        exploratory_hold_source_out=hold_source_out(x, y, k, source, choices),
        exploratory_rule=matched_rule(y, k, source, splits, grid, assignments, choices),
        sensitivity=sensitivity(root, y, choices, assignments))
    output.parent.mkdir(exist_ok=True, parents=True)
    def rounded(value):
        if isinstance(value, float):
            return round(value, 7)
        if isinstance(value, dict):
            return {k: rounded(v) for k, v in value.items()}
        if isinstance(value, list):
            return [rounded(v) for v in value]
        return value
    temp = output.with_suffix(".tmp")
    temp.write_text(json.dumps(rounded(report), ensure_ascii=False, allow_nan=False,
                               separators=(",", ":"))+"\n", encoding="utf8")
    temp.replace(output)
    pareto(report, output.with_suffix(".png"))
    print("Expansion candidates", report["eligible"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=Path("outputs/ch4_probe/learned_budget.json"))
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.root, args.out)
