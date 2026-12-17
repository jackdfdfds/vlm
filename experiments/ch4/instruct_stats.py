"""Paired, batch-level analysis of the 270 held-out 7B questions."""
from itertools import product

import numpy as np

from experiments.ch4.budget_evaluate import bootstrap, fixed_choices, summary
from experiments.ch4.budget_learn import SEEDS
from experiments.ch4.budget_pilot import LANES
from experiments.ch4.instruct_probe import LABELS
from experiments.ch4.instruct_report import CONTROL, MEASURED


BATCHES, SIZE = 9, 30
N = BATCHES*SIZE
DRAWS = 5000
EVENTS = ("truncated", "differs_from_full", "first_changed_vs_r083", "first_changed_vs_full")
SIGNS = np.array(list(product((-1, 1), repeat=BATCHES)))


class Paired:
    """Common draws for all paired contrasts. Batches retain both allocation and outcome."""

    def __init__(self, source):
        self.batch_ids = np.random.default_rng(42).integers(BATCHES, size=(DRAWS, BATCHES))
        # bootstrap returns two adjacent question indices per sampled image.
        self.image_ids = bootstrap(source, draws=DRAWS)[:, ::2] // 2

    def __call__(self, a, b):
        delta = a-b
        diff = delta.mean(0)
        # Sum integer outcomes within each seed before averaging. Otherwise an
        # exact tie across seeds can turn into a spurious positive gain.
        totals = delta.sum(1)
        gain = float(totals.mean())
        batch = delta.reshape(-1, BATCHES, SIZE).sum(2).mean(0)
        image = diff.reshape(N//2, 2).mean(1)
        batch_ci = np.percentile(batch[self.batch_ids].mean(1)*100/SIZE, [2.5, 97.5])
        image_ci = np.percentile(image[self.image_ids].mean(1)*100, [2.5, 97.5])
        # Enumerate all 2^9 orientations including the observed one. Include
        # tied magnitudes and retain zero effects in the randomization space.
        eps = 1e-10
        p = (np.abs(SIGNS @ batch) >= abs(batch.sum())-eps).mean()
        return dict(delta_correct=gain, delta_pp=gain*100/N,
                    per_seed=totals.tolist(), batch_delta=batch.tolist(),
                    wins=int((batch > eps).sum()), ties=int((np.abs(batch) <= eps).sum()),
                    losses=int((batch < -eps).sum()), ci_pp=batch_ci.tolist(),
                    image_ci_pp=image_ci.tolist(), p_exact=float(p))


def _tables(rows, source):
    if (len(rows) != N or not np.array_equal(source[::2], source[1::2])
            or set(source) != {"ChartQA", "VQAv2", "TabMWP"}
            or any(not ((source == tag).reshape(BATCHES, SIZE).sum(1) == 10).all()
                   for tag in np.unique(source))):
        raise ValueError("Need nine balanced batches of 15 adjacent image pairs")
    k = np.array([r["k"] for r in rows])
    if (k.shape != (N, len(LANES)) or k.dtype.kind not in "iu" or (k <= 0).any()
            or (k[:, :-1] > k[:, 1:]).any() or not np.array_equal(k[::2], k[1::2])):
        raise ValueError("Invalid paired page widths")
    tables = {key: np.array([[r["results"][l][key] for l in LABELS] for r in rows])
              for key in ("correct", *EVENTS, *MEASURED)}
    tables["kv_MiB"] = tables.pop("live_visual_kv_mb")
    tables["k"] = np.column_stack((k, k[:, -1]))
    y = tables["correct"]
    tables["missed"] = np.zeros_like(y, dtype=bool)
    for j in range(3):
        tables["missed"][:, j] = (y[:, j] == 0) & y[:, j+1:4].any(1)
    vqa = np.array([[r["results"][l]["vqa_consensus"] for l in LABELS]
                    for r in rows if r["dataset"] == "VQAv2"], dtype=float)
    if not np.isfinite(vqa).all() or (vqa < 0).any() or (vqa > 1).any():
        raise ValueError("Invalid VQAv2 consensus")
    return tables, vqa


def _metrics(w, tables, vqa, tasks, source):
    # Preserve JSON-safe scalar types even for float32 policy exports.
    w = np.asarray(w, dtype=float)
    result, scores = summary(w, tables, tasks, source)
    width = w.shape[-1]
    avg = w.mean(0)
    result["counts"] = {key: float((avg*tables[key][:, :width]).sum())
                        for key in (*EVENTS, "missed")}
    steps = float((avg*(tables["generated_tokens"][:, :width]-1)).sum())
    result["decode_steps"] = steps
    result["tpot_ms"] = float((avg*tables["decode_ms"][:, :width]).sum()/steps) if steps else None
    result["vqa_consensus"] = float((avg[source == "VQAv2"]*vqa[:, :width]).sum(1).mean())
    result["batch_correct"] = scores.mean(0).reshape(BATCHES, SIZE).sum(1).tolist()
    pages = (avg*tables["k"][:, :width]).sum(1)
    result["pages_by_source"] = {tag: float(pages[source == tag].sum()) for tag in np.unique(source)}
    return result, scores


def _validate(w, name, k, target, peak, groups):
    if (w.shape != (len(SEEDS), N, 4) or not np.isfinite(w).all()
            or (w < 0).any() or (w > 1).any() or not np.allclose(w.sum(2), 1., rtol=0, atol=1e-9)
            or ((w > 0) & (k > np.repeat(peak, SIZE)[:, None])).any()):
        raise ValueError(f"Invalid allocation for {name}")
    if name != "random" and ((w != 0) & (w != 1)).any():
        raise ValueError(f"Expected one-hot decisions for {name}")
    spent = (w*k).sum(2)
    for mask in groups:
        excess = (spent-target)[:, mask].reshape(len(SEEDS), BATCHES, -1).sum(2)
        if (excess > 1e-7).any() or (name != "oracle_cap" and (excess < -1e-7).any()):
            raise ValueError(f"Unmatched page cost for {name}")


def gate(points):
    """Apply the predeclared two-comparison Holm test for R20 / lr_early."""
    main = points["R20"]["methods"]["lr_early"]
    within = points["source_R20"]["methods"]["lr_early"]
    raw = {key: float(main[key]["p_exact"]) for key in ("vs_fixed", "vs_rule")}
    gains = {key: float(main[key]["delta_correct"]) for key in raw}
    gains["source_vs_fixed"] = float(within["vs_fixed"]["delta_correct"])
    if not all(0 <= p <= 1 for p in raw.values()) or not all(np.isfinite(list(gains.values()))):
        raise ValueError("Invalid primary comparison")
    first, second = sorted(raw, key=raw.get)
    adjusted = {first: min(1., 2*raw[first]), second: min(1., max(2*raw[first], raw[second]))}
    return dict(raw_p=raw, adjusted_p=adjusted, delta_correct=gains,
                proceed=min(gains.values()) > 1e-10 and max(adjusted.values()) < .05)


def summarize(rows, weights):
    """Score the fixed 9x30 sequence. The caller supplies all precomputed decisions."""
    source = np.array([r["dataset"] for r in rows])
    tasks = np.array([r["task"] for r in rows])
    tables, vqa = _tables(rows, source)
    y = tables["correct"][:, :5].astype(int)
    k = tables["k"][:, :5]
    paired = Paired(source)
    fixed, points = {}, {}
    choices = fixed_choices(rows)
    choices[CONTROL] = np.full(N, LABELS.index(CONTROL))
    for name, choice in choices.items():
        w = np.eye(len(LABELS))[choice][None]
        fixed[name] = _metrics(w, tables, vqa, tasks, source)[0]

    for point, methods in weights.items():
        if point not in ("R20", "R30", "source_R20", "source_R30"):
            raise ValueError("Unknown budget point")
        j = LANES.index(point.removeprefix("source_"))
        target = k[:, j]
        batch = target.reshape(BATCHES, SIZE)
        peak = batch.max(1)
        groups = ([source == tag for tag in np.unique(source)] if point.startswith("source_")
                  else [np.ones(N, dtype=bool)])
        metrics, scores = {}, {}
        for name, w in methods.items():
            _validate(w, name, k[:, :4], target, peak, groups)
            metrics[name], scores[name] = _metrics(w, tables, vqa, tasks, source)
        for name, score in scores.items():
            m = metrics[name]
            m["vs_fixed"] = paired(score, y[None, :, j])
            m["vs_rule"] = paired(score, scores["adapted_rule"])
            m["vs_random"] = paired(score, scores["random"])
            if name not in ("random", "oracle", "oracle_cap"):
                # Reverse the two choices within each image, preserving all costs.
                swapped = (methods[name][:, np.arange(N) ^ 1]*y[None, :, :4]).sum(2)
                m["vs_pair_swap"] = paired(score, swapped)
            length = name.split("_")[0]+"_length"
            if length in scores and name != length:
                m["vs_length"] = paired(score, scores[length])
            if name.endswith("_dir"):
                m["vs_semantic"] = paired(score, scores[name[:-4]])
        limits = [dict(total=int(row.sum()), peak=int(row.max())) for row in batch]
        points[point] = dict(total=int(target.sum()), peak=int(peak.max()), batches=limits,
                             methods=metrics)
    a = tables["correct"][:, -1].astype(int)
    control = dict(different_generations=int(tables["differs_from_full"][:, -1].sum()),
                   only_all_pages=int((a > y[:, -1]).sum()), only_full=int((a < y[:, -1]).sum()),
                   vs_full=paired(a[None], y[None, :, -1]))
    inference = dict(
        batches=BATCHES, batch_size=SIZE, images=N//2, draws=DRAWS, seed=42,
        primary="lr_early vs_fixed and vs_rule. Comparisons are candidate minus comparator.",
        paired="Average seeds within question first. Wins, ties and losses count batches.",
        ci_pp="Paired 95% percentile bootstrap in percentage points, resampling whole batches.",
        image_ci_pp="Secondary paired 95% bootstrap resampling image pairs within source.",
        p_exact="Unadjusted two-sided sign flip over all 512 batch orientations, ties included.",
        scope="Conditional on recorded predictions and allocations. No refitting or rerouting.",
        vqa_consensus="Mean local VQAv2 consensus over its 90 questions only.")
    return dict(fixed=fixed, points=points, y=y.tolist(), k=k.tolist(), inference=inference,
                first_changed_four=int(tables["first_changed_vs_r083"][:, :4].any(1).sum()),
                nonmonotone_four=int((np.diff(y[:, :4]) < 0).any(1).sum()),
                all_pages_audit=control)
