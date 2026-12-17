"""Offline evaluation of directory dispersion on paired visual budget runs."""
import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from experiments.ch4.budget_report import RATES

TIERS = tuple(RATES)
PAIRS = tuple(combinations(TIERS, 2))


def descriptors(scores, k):
    """Summarize each head separately. Resident mass is excluded before entropy."""
    x = np.asarray(scores, dtype=np.float64)
    if (x.ndim != 3 or x.shape[:2] != (4, 8) or not 1 <= k < x.shape[-1]
            or not np.isfinite(x).all() or x.min() < 0):
        raise ValueError("Bad directory shape or scores")
    raw = x.sum(axis=-1)
    valid = raw > 0
    if not valid.any() or raw.max() > 1.0001:
        raise ValueError("Unexpected non-anchor mass")
    p = x[valid] / raw[valid, None]
    h = -(p * np.log(p.clip(min=1e-300))).sum(axis=-1) / np.log(x.shape[-1])
    tail = np.sort(p, axis=1)[:, :-k].sum(axis=1)
    return dict(entropy=float(h.mean()), tail=float(tail.mean()), mass=float(raw.mean()),
                omitted_heads=int((~valid).sum()))


def percentiles(signal):
    """Empirical midrank against every other image. Never use either question of the same pair."""
    x = np.asarray(signal, dtype=float)
    if x.ndim != 1 or len(x) < 4 or len(x) % 2 or not np.isfinite(x).all():
        raise ValueError("Expected two or more complete pairs")
    ids = np.arange(len(x)) // 2
    different = ids[:, None] != ids[None, :]
    values = (x[:, None] > x) + .5 * (x[:, None] == x)
    return (values * different).sum(axis=1)/(len(x)-2)


def choices(text, percentile):
    # Only question tiers and numeric scores are available to this policy.
    text, percentile = np.asarray(text), np.asarray(percentile)
    change = (percentile > .75).astype(int) - (percentile < .25).astype(int)
    floor = np.where(text >= 2, 2, 0)
    return np.clip(text + change, floor, 3)


def decisions(labels, features, neutral):
    text = np.array([TIERS.index(t) for t in labels])
    entropy = np.array([r["entropy"] for r in features])
    tail = np.array([r["tail"] for r in features])
    ranks = percentiles(entropy)
    control = np.repeat([r["entropy"] for r in neutral], 2)
    if not (text.shape == ranks.shape == control.shape):
        raise ValueError("Question and control counts differ")
    scores = dict(text=text / 3., entropy=entropy, tail=tail, joint=text / 3. + ranks,
                  image_control=control)
    policies = dict(text=text, directory=np.minimum(3, (4*ranks).astype(int)),
                    joint=choices(text, ranks), text_and_image=choices(text, percentiles(control)))
    return scores, {name: [TIERS[k] for k in t] for name, t in policies.items()}


def _draws(rows):
    ids = np.array([r["dataset"] for r in rows[::2]])
    rng = np.random.default_rng(42)
    groups = [np.flatnonzero(ids == src) for src in np.unique(ids)]
    return np.hstack([rng.choice(group, (5000, len(group))) for group in groups])


def _difference(delta, draws):
    # Each element is the difference in correct counts on two questions.
    pct = 50 * np.asarray(delta)
    return dict(delta_pp=float(pct.mean()),
                ci95_pp=np.quantile(pct[draws].mean(axis=1), [.025, .975]).tolist(),
                image_wins=int((pct > 1e-9).sum()), image_losses=int((pct < -1e-9).sum()),
                image_ties=int((np.abs(pct) <= 1e-9).sum()))


def paired(rows, scores, draws, *, text_budgets=False):
    """Evaluate both orientations without refitting or choosing a threshold on outcomes."""
    outcomes, gaps = [], []
    for a, b in zip(rows[::2], rows[1::2]):
        if a["k_by_label"] != b["k_by_label"] or a["image_index"] != b["image_index"]:
            raise ValueError("Nonidentical images or capacities")
        budgets = PAIRS
        if text_budgets:
            budgets = [sorted((a["question_label"], b["question_label"]), key=TIERS.index)]
        z = []
        for low, high in budgets:
            def hits(q, name):
                return int(q["results"][name]["correct"])
            z.append((hits(a, high)+hits(b, low), hits(a, low)+hits(b, high),
                      a["k_by_label"][low]+b["k_by_label"][high]))
        outcomes.append(z)
        gaps.append([v[a["index"]] - v[b["index"]] for v in scores.values()])
    first, second, costs = np.array(outcomes, dtype=float).transpose(2, 0, 1)
    random = (first + second)*.5
    strategies = {"random": random, "hindsight": np.maximum(first, second)}
    for name, gap in zip(scores, np.array(gaps).T):
        strategies[name] = np.where(gap[:, None] > 0, first, np.where(gap[:, None] < 0, second, random))
    means = {k: v.mean(axis=1) for k, v in strategies.items()}
    detail = {}
    for k, values in means.items():
        detail[k] = dict(expected_correct=float(values.sum()), accuracy_pct=float(50*values.mean()),
                         vs_text=_difference(values-means["text"], draws),
                         vs_random=_difference(values-means["random"], draws))
    names = ["text_chosen"] if text_budgets else [f"{a}_{b}" for a,b in PAIRS]
    by_pair = {name: dict(k_sum=int(costs[:, j].sum()),
                          sensitive_images=int((first[:, j] != second[:, j]).sum()),
                          correct={k: float(v[:, j].sum()) for k, v in strategies.items()})
               for j, name in enumerate(names)}
    by_source = {}
    for src in sorted({r["dataset"] for r in rows}):
        take = [i for i, r in enumerate(rows[::2]) if r["dataset"] == src]
        by_source[src] = {k: float(values[take].sum()) for k, values in means.items()}
    return dict(images=len(rows)//2, k_sum_mean=float(costs.sum(axis=0).mean()),
                sensitive_images=int((first != second).any(axis=1).sum()),
                strategies=detail, by_pair=by_pair, correct_by_source=by_source)


def single(rows, policies, draws):
    policies = {**{k: [k]*len(rows) for k in TIERS}, **policies}
    outcomes = {key: np.array([row["results"][label]["correct"] for row, label in zip(rows, labels)],
                              dtype=int) for key, labels in policies.items()}
    stats = {}
    for key, labels in policies.items():
        results = [row["results"][label] for row, label in zip(rows, labels)]
        ks = [row["k_by_label"][label] for row, label in zip(rows, labels)]
        y = outcomes[key]
        diff = y-outcomes["text"]
        sources = {r["dataset"] for r in rows}
        stats[key] = dict(correct=int(y.sum()), accuracy_pct=float(100*y.mean()),
                          k_sum=sum(ks), k_peak=max(ks),
                          k_decode_inputs=sum(k*(r["tokens"]-1) for k,r in zip(ks, results)),
                          tokens=sum(r["tokens"] for r in results),
                          added=sum(r["added"] for r in results),
                          truncated=sum(r["truncated"] for r in results),
                          assignments={name: labels.count(name) for name in TIERS},
                          vs_text=_difference(diff.reshape(-1, 2).sum(axis=1), draws),
                          changes=[i for i, v in enumerate(labels) if v != policies["text"][i]],
                          gained=np.flatnonzero(diff > 0).tolist(), lost=np.flatnonzero(diff < 0).tolist(),
                          by_source={s: int(y[[r["dataset"] == s for r in rows]].sum())
                                     for s in sorted(sources)})
    return stats

def _auc(score, event):
    positive = np.asarray(score)[event]
    negative = np.asarray(score)[~event]
    if not len(positive) or not len(negative):
        return None
    d = positive[:, None] - negative
    return float(np.mean((d > 0) + .5*(d == 0)))


def predictive(rows, scores):
    y = np.array([int(r["results"]["R30"]["correct"]) - int(r["results"]["R083"]["correct"])
                  for r in rows])
    wins = y > 0
    delta = wins[::2].astype(int) - wins[1::2]
    active = delta != 0
    out = {}
    for key, vals in scores.items():
        direction = ((vals[::2] - vals[1::2])*delta)[active]
        within = float(np.mean((direction > 0) + .5*(direction == 0))) if len(direction) else None
        groups = {}
        for src in sorted({r["dataset"] for r in rows}):
            subset = np.array([r["dataset"] == src for r in rows])
            groups[src] = _auc(vals[subset], wins[subset])
        out[key] = dict(auc=_auc(vals, wins), by_source_auc=groups, within_pair=within,
                        within_wins=int((direction > 0).sum()), within_ties=int((direction == 0).sum()))
    return dict(improved=int(wins.sum()), harmed=int((y < 0).sum()),
                one_improved_images=int(active.sum()), scores=out)


def evaluate(rows, features, neutral):
    labels = [r["question_label"] for r in rows]
    scores, policies = decisions(labels, features, neutral)
    draws = _draws(rows)
    return dict(prediction=predictive(rows, scores),
                six_pairs=paired(rows, scores, draws),
                same_text_budget=paired(rows, scores, draws, text_budgets=True),
                single_question=single(rows, policies, draws))


def sensitivity(rows, signals, policies, audit):
    """Keep the original thresholds and assignments, including on partial subsets."""
    from experiments.ch4.budget_report import FLAGGED

    def counts(indices):
        return dict(questions=len(indices),
                    single_correct={k: sum(rows[i]["results"][labels[i]]["correct"] for i in indices)
                                    for k, labels in policies.items()})

    def pairs_excluding(removed):
        indices = [i for i in range(len(rows)) if i not in removed and (i ^ 1) not in removed]
        if not indices:
            return None
        batch = [dict(rows[i], index=j) for j, i in enumerate(indices)]
        scores = {name: x[indices] for name, x in signals.items()}
        pair = paired(batch, scores, _draws(batch))
        return dict(**counts(indices), six_pairs_joint_vs_text=pair["strategies"]["joint"]["vs_text"])

    entropy, control = signals["entropy"], signals["image_control"]
    def correlation(a, b):
        return float(np.corrcoef(a, b)[0, 1]) if a.std() and b.std() else None
    # Post-hoc: remove each image's generic-prompt baseline before adjusting the text rule.
    gap = entropy - control
    text = np.array([TIERS.index(k) for k in policies["text"]])
    residual = [TIERS[i] for i in choices(text, percentiles(gap))]
    order = np.sign(text[::2] - text[1::2])
    joint = np.sign(signals["joint"][::2] - signals["joint"][1::2])
    return dict(
        different_text_pairs=int((order != 0).sum()),
        joint_reversals=int((order * joint < 0).sum()),
        joint_new_ties=int(((order != 0) & (joint == 0)).sum()),
        joint_breaks_ties=int(((order == 0) & (joint != 0)).sum()),
        prompt_control_pearson=correlation(entropy, control),
        control_same_decisions=sum(a == b for a, b in zip(policies["joint"], policies["text_and_image"])),
        unflagged_questions=counts([i for i in range(len(rows)) if i not in FLAGGED]),
        unflagged_pairs=pairs_excluding(FLAGGED),
        matched_prefix_pairs=pairs_excluding(audit["primary_4090"]["mismatch_indices"]),
        exploratory_baseline_subtraction=dict(
            event=predictive(rows, {"residual": gap})["scores"]["residual"],
            policy=single(rows, dict(text=policies["text"], residual=residual), _draws(rows))["residual"]))


def report(root):
    from experiments.ch4.directory_audit import load_evidence
    from experiments.ch4.budget_report import report as score_report, _record

    scores, controls, audit = load_evidence(root)
    rows = score_report(root/"main_joined", 64)["records"]
    published = json.loads((root.parents[1]/"ch4_probe/budget.json").read_text(encoding="utf8"))
    if rows != published["records"]:
        raise ValueError("Previous report changed")
    features = [descriptors(x, r["k_by_label"]["R083"]) for x, r in zip(scores, rows)]
    neutral = [descriptors(x, r["k_by_label"]["R083"]) for x, r in zip(controls, rows[::2])]
    if len(features) != 64 or len(neutral) != 32:
        raise ValueError("Missing features")
    main = evaluate(rows, features, neutral)
    # Keep the 64-question reference ranks for the hardware transfer check.
    indices = published["replica"]["indices"]
    replica, subset = [], []
    for i in indices:
        name = f"{i:03d}.json"
        primary = json.loads((root/"main_joined"/name).read_text(encoding="utf8"))
        repeat = json.loads((root/"l4_grouped"/name).read_text(encoding="utf8"))
        replica.append(dict(_record({**primary, **repeat}, i), index=len(replica)))
        subset.append(dict(rows[i], index=len(subset)))
    signals, policies = decisions([r["question_label"] for r in rows], features, neutral)
    selected = {k: v[indices] for k, v in signals.items()}
    selected_policies = {k: [v[i] for i in indices] for k, v in policies.items()}
    def check(batch):
        draws = _draws(batch)
        stats = paired(batch, selected, draws)
        return dict(six_pairs={k: v["expected_correct"] for k,v in stats["strategies"].items()},
                    single={k: v["correct"] for k,v in single(batch, selected_policies, draws).items()})
    dispersion = {}
    for name in ("entropy", "tail", "mass"):
        v = np.array([r[name] for r in features])
        dispersion[name] = dict(min=float(v.min()), max=float(v.max()), sd=float(v.std()),
                                mean_abs_within_pair=float(np.abs(v[::2]-v[1::2]).mean()))
    return dict(
        protocol=dict(
            design="Exploratory offline allocation on 32 training images, 64 questions. "
                   "No answers, dataset IDs or generation statistics in the allocation rules.",
            signals="Mean per-head normalized page entropy and mass outside the initial 8.3% K, "
                    "conditional on non-anchor scores. Control uses the same generic prompt per image.",
            target="R083 incorrect and R30 correct. Within-pair is concordance conditional on "
                   "one improved question. Ties count half. Undefined AUC is null.",
            paired="One high and one low tier per image. Larger score takes high. Ties split evenly. "
                   "Six combinations equally weighted. Same_text_budget uses only the two original "
                   "text decisions per image. Hindsight sees the outcomes and is not deployable.",
            joint="Rank by tier index / 3 plus the midrank of entropy among the other 31 images. "
                  "Single-question routing adjusts one tier outside quartiles, minimum R30 for "
                  "reading or complex tasks. Counterfactual reuse of independently generated lanes.",
            inference="5000 paired image bootstrap draws stratified by source, seed 42, percentile "
                      "intervals in percentage points, fixed decisions and no multiple-testing adjustment.",
            sensitivity="Original assignments retained when excluding images or ambiguous labels. "
                        "Prefix agreement filters are descriptive. Baseline subtraction is post-hoc.",
            cost="K per head and layer group. K times decode inputs is a logical exposure count. "
                 "No claims about measured memory, speed or physical transfers."),
        audit=audit, dispersion=dispersion, **main,
        sensitivity=sensitivity(rows, signals, policies, audit),
        replica=dict(indices=indices, primary=check(subset), l4=check(replica)),
        descriptors=features, generic_descriptors=neutral)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("outputs/raw/budget"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.write_text(json.dumps(report(args.root), indent=2, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
