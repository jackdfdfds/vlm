"""Exploratory same-image swaps on the original 135 images, with no refitting."""
from io import BytesIO
import json
from pathlib import Path
import re

import numpy as np

from experiments.ch4.budget_pilot import LANES, ROOT, digest
from experiments.ch4.budget_report import _unique, question_budget
from experiments.ch4.expansion_probe import PACK, read_inputs


REPORT = Path("outputs/ch4_probe/instruct7b_holdout.json")
DECISIONS_SHA = "ed2950a3ec883259512728da2137df46479fa69037ce9f90dce050f4d002ede3"
# Bind precisely the report sections used below. New timing appendices are independent.
SCORES_SHA = "b8cd94aeef0a40e61e56dde6ca1dc38e95bf70e0d743efb8e2b1b3bfde0affa5"
TIERS = (*LANES[:4], "all_pages")
HEADS = tuple(f"{family}_{name}" for family in ("lr", "gbt", "mlp")
              for name in ("early", "early_dir", "text", "text_dir", "length", "directory"))
BYTES_PER_PAGE = 26 * 4 * 4 * 128 * 2 * 2
DRAWS = 5000
SEED = 42

_PLURAL = r"(?:entries|values|prices|times|names|numbers|items|figures|cells|amounts|dates)"
_MULTI = re.compile(
    r"\b(?:copy|transcribe|list|write(?: down)?|return|give|provide|read(?: out)?|extract|report)"
    r"(?: (?:me|the|first|last|next|following)){0,3} "
    r"(?:both|all|each|every|multiple|several|two|three|four|five|six|seven|eight|nine|ten|"
    r"[2-9]|[1-9]\d+|" + _PLURAL + r")\b"
    r"|\b(?:all|multiple|five|six|5|6) " + _PLURAL + r"\b"
    r"|\b(?:left to right|right to left|top to bottom|bottom to top|"
    r"in (?:(?:row|column|reading|ascending|descending|chronological) )?order(?! to)|"
    r"separate|separated|separating|delimited)\b"
)


def multi_hint(question: str) -> bool:
    """Flag explicit multi-value copying, ordering or delimiter hints in English."""
    return bool(_MULTI.search(" ".join(question.casefold().replace("-", " ").split())))


def _load():
    folder = ROOT/"expansion"
    items = read_inputs(folder/"inputs.zip")[30:300]
    raw = json.loads(REPORT.read_bytes(), object_pairs_hook=_unique)
    subset = {key: raw[key] for key in ("evidence", "records", "k", "y")}
    if (digest(json.dumps(subset, sort_keys=True, allow_nan=False).encode()) != SCORES_SHA
            or raw["evidence"]["pack_sha256"] != PACK):
        raise ValueError("Unexpected 7B scores")
    archive = (folder/"decisions7b.npz").read_bytes()
    if digest(archive) != DECISIONS_SHA:
        raise ValueError("Expected the original sealed 7B probabilities")
    questions = [q["question"] for q in items]
    rows = raw["records"]
    source = np.array([r["dataset"] for r in rows])
    visual = np.array([r["visual"] for r in rows])
    k = np.array(raw["k"], dtype=np.int64)  # Last column is the entire shelf.
    # Read the physical all_pages lane, never the resident F accuracy or its zero transfers.
    y = np.array([[r["results"][l]["correct"] for l in TIERS] for r in rows], dtype=int)
    payload = np.array([[r["results"][l]["pcie_bytes"] for l in TIERS] for r in rows])
    with np.load(BytesIO(archive), allow_pickle=False) as f:
        if (not np.array_equal(f["k"], k) or not np.array_equal(f["source"], source)
                or any(f[key].item() != raw["evidence"][key] for key in ("raw_sha256", "features_sha256"))
                or not np.array_equal(f["tier"], [LANES.index(question_budget(q)) for q in questions])
                or not np.array_equal(k * BYTES_PER_PAGE, payload)
                or not np.array_equal(y[:, :4], np.array(raw["y"])[:, :4])):
            raise ValueError("Inconsistent 7B experiment inputs")
        pred = {name: f[name] for name in HEADS}
    return questions, source, visual, k, y, pred


def _draws(tags):
    # Both questions stay in their original image. Use the same resamples across methods.
    rng = np.random.default_rng(SEED)
    groups = [np.flatnonzero(tags == t) for t in np.unique(tags)]
    return np.concatenate([rng.choice(g, size=(DRAWS, len(g))) for g in groups], axis=1)


def _direction(scores):
    """Per seed and image, +1 assigns high to the first question, -1 to the second."""
    a = np.atleast_2d(np.asarray(scores, dtype=float))
    diff = a[:, ::2] - a[:, 1::2]
    return np.where(np.abs(diff) <= 1e-12, 0., np.sign(diff))


def _compare(a, b, draws):
    d = a-b  # Difference in expected correct answers per two-question image.
    return dict(delta_correct=float(d.sum()), delta_pp=float(d.mean()*50),
                ci_pp=np.percentile(d[draws].mean(1)*50, [2.5, 97.5]).tolist())


def _summary(scores, direction, gap):
    useful = gap != 0
    # Each seed contributes one decision. A tied score splits the two assignments equally.
    concordance = (1 + direction[:, useful] * np.sign(gap[useful])) / 2
    return dict(correct=float(scores.sum()), accuracy=float(scores.mean()/2),
                ties=float((direction == 0).sum(1).mean()),
                pair_accuracy=float(concordance.mean()) if useful.any() else None)


def _point(low, high, y, k, tags, baseline, pred, draws):
    # Equal page widths within each image make this budget independent of the choice.
    pages = k[::2, low].astype(np.int64) + k[::2, high]
    total_k = int(pages.sum())
    one = y[::2, high] + y[1::2, low]
    two = y[::2, low] + y[1::2, high]
    gap = one-two
    directions = dict(baseline)
    if high < 4:
        for name, p in pred.items():
            directions[name] = _direction(p[:, :, high]-p[:, :, low])
    directions["oracle"] = np.sign(gap)[None]
    outcomes = {key: (one+two+d*gap)/2 for key, d in directions.items()}
    means = {name: scores.mean(0) for name, scores in outcomes.items()}
    masks = {str(t): tags == t for t in np.unique(tags)}
    source_draws = {tag: _draws(tags[mask]) for tag, mask in masks.items()}
    methods = {}
    for name, d in directions.items():
        scores = means[name]
        m = _summary(scores, d, gap)
        m["per_seed"] = outcomes[name].sum(1).tolist()
        m["by_source"] = {tag: _summary(scores[mask], d[:, mask], gap[mask])
                          for tag, mask in masks.items()}
        for ref in ("random", "question_budget", "chars", "multi_copy", "lr_early"):
            if ref in means and name != ref:
                m["vs_"+ref] = _compare(scores, means[ref], draws)
                if ref == "random":
                    for tag, mask in masks.items():
                        m["by_source"][tag]["vs_random"] = _compare(
                            scores[mask], means[ref][mask], source_draws[tag])
        methods[name] = m
    return dict(total_k=total_k, peak_k=int(k[:, high].max()),
                mean_pcie_mib=total_k*BYTES_PER_PAGE/len(k)/2**20,
                informative_pairs=int(np.count_nonzero(gap)),
                informative_by_source={tag: int(np.count_nonzero(gap[mask]))
                                       for tag, mask in masks.items()}, methods=methods)


def analyze(questions, source, visual, k, y, pred):
    n = len(questions)
    if (not n or n % 2 or source.shape != (n,) or visual.shape != (n,)
            or k.shape != (n, 5) or k.dtype.kind not in "iu" or (k <= 0).any()
            or (k[:, 1:] < k[:, :-1]).any() or y.shape != k.shape or not np.isin(y, [0, 1]).all()
            or any(not np.array_equal(a[::2], a[1::2]) for a in (source, visual, k))):
        raise ValueError("Need adjacent same-image question pairs with equal geometry")
    if any(p.shape != (5, n, 4) or not np.isfinite(p).all() or p.min() < 0 or p.max() > 1
           for p in pred.values()):
        raise ValueError("Expected frozen four-tier probabilities for five seeds")
    baseline = dict(random=_direction(np.zeros(n)), image_length=_direction(visual),
                    question_budget=_direction([LANES.index(question_budget(q)) for q in questions]),
                    chars=_direction([len(q) for q in questions]),
                    multi_copy=_direction([multi_hint(q) for q in questions]))
    tags = source[::2]
    draws = _draws(tags)
    return {TIERS[lo]+"_to_"+TIERS[hi]: _point(
        lo, hi, y.astype(int), k, tags, baseline, pred, draws)
        for lo, hi in ((1, 3), (0, 2), (3, 4))}


def fallback(questions, source, k, y, records):
    """Post-hoc transfer of the copy rule to the mixed 270. No batch budget matching."""
    hint = np.array([multi_hint(q) for q in questions])
    idx = np.arange(len(questions))
    methods = {}
    for name, select in (("fixed_50", np.full(len(idx), 3)), ("all_pages", np.full(len(idx), 4)),
                         ("hint_20", np.where(hint, 4, 1)), ("hint_30", np.where(hint, 4, 2)),
                         ("hint_50", np.where(hint, 4, 3))):
        pages, scores = k[idx, select], y[idx, select]
        lanes = [r["results"][TIERS[t]] for r, t in zip(records, select, strict=True)]
        kv = [r["live_visual_kv_mb"] for r in lanes]
        methods[name] = dict(correct=int(scores.sum()), total_k=int(pages.sum()), peak_k=int(pages.max()),
                             by_source={tag: int(scores[source == tag].sum()) for tag in np.unique(source)},
                             mean_pcie_mib=pages.mean()*BYTES_PER_PAGE/2**20,
                             mean_kv_mib=float(np.mean(kv)), peak_kv_mib=max(kv),
                             different_from_full=sum(r["differs_from_full"] for r in lanes))
    return dict(scope="Unmatched costs, exploratory replay after the new table experiment.",
                triggers={tag: int(hint[source == tag].sum()) for tag in np.unique(source)},
                methods=methods)


def run():
    data = _load()
    return dict(
        protocol=dict(scope="Exploratory reuse of 135 previously evaluated images, indices 030-299.",
                      images=135, questions=270, images_per_source=45, draws=DRAWS, seed=SEED,
                      allocation="Each image gets one low and one high assignment. Differences <= 1e-12 split evenly.",
                      learned="Rank P(high)-P(low) per seed, then average outcomes. No all_pages head.",
                      controls="Character count, original tier heuristic, explicit copying hint, image length and uniform random.",
                      multi_copy_pattern=_MULTI.pattern,
                      cost="K per KV head, physical shelf recall including all_pages. F is excluded.",
                      pair_accuracy="Fraction picking the better assignment on images with unequal outcomes.",
                      uncertainty="Paired 95% percentile intervals in accuracy points, resampling images within source."),
        evidence=dict(pack_sha256=PACK, decisions_file_sha256=DECISIONS_SHA,
                      scores_subset_sha256=SCORES_SHA),
        points=analyze(*data),
        fallback=fallback(data[0], data[1], data[3], data[4], json.loads(REPORT.read_bytes())["records"]))


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False))
