"""Paired TabMWP prompt and token-cap diagnostics. Only train and dev are in scope."""
from collections import Counter
import json
import re

import numpy as np

from experiments.ch4 import natural_format as fmt, natural_score as ns
from experiments.ch4.budget_pilot import atomic_json, digest
from experiments.ch4.budget_report import _unique
from experiments.ch4.natural_policy import batches


LEGACY = {
    "train": ("natural_format_01-02-03-04-05-06.json",
              "b82f65497248098031cdaad9a5ac640f02b19c9e7745877a40cd2892a2b20fb9"),
    "dev": ("natural_ablation.json",
            "8001a0ea83dad27c96688eb2ef91864350877e6f7a7685f3b2f3791e74a529cf"),
}
LABELS = ns.LABELS
PROTOCOLS = ("legacy", "number")
LIMITS = (64, 128, 256)
GRADES = ("strict", "formatted", "extended")
FIELDS = (*GRADES, "truncated", "number_only", "empty", "generated_tokens")
BUDGET_PAIRS = (
    ("R083", "R20"), ("R20", "R30"), ("R20", "R50"), ("R20", "all_pages"),
    ("R20", "F"), ("R30", "F"), ("R50", "F"), ("all_pages", "F"),
)
ENDINGS = ("truncated", "single_correct", "single_wrong", "unparsed_first",
           "unparsed_last", "disagree", "agree_wrong", "agree_correct")


def conclusion(last, question, unit):
    """Extract a stated result, never the last arbitrary number in an explanation."""
    # A difference may be expressed as "$2 more than ...". "More than $2"
    # remains an inequality and is never a statement of equality.
    last = re.sub(rf"(\${fmt.AMOUNT}) more than ", r"\1 more compared to ", last)
    if fmt.UNSAFE.search(last) or re.search(r"\b(?:possible|estimat\w*|approx\w*|uncertain|cents?)\b", last):
        return None
    if unit == "kg":
        last = re.sub(r"\bkilograms?\b", "kg", last)
    # Restrict summary words to the operation asked for. In particular a total,
    # an operand or the greatest number is not a statement of mean or range.
    if re.match(r"(?:the |this )?(?:final answer|answer)(?: is |:)", last):
        return fmt.quantity(last, unit)
    for word in ("mean", "range", "difference", "frequency"):
        if re.match(rf"(?:the |this )?{word}(?: is |:)", last):
            expected = {"difference": "how much more", "frequency": "exactly"}.get(word, word)
            return fmt.quantity(last, unit) if re.search(rf"\b{expected}\b", question) else None
    if unit == "$" and "how much more" in question:
        match = re.fullmatch(
            rf"(?:[^\d$]+ (?:cost|costs|paid|spent|made|earned|raised|donated) |"
            rf"(?:in|on) [a-z ]+, )?\$\s*({fmt.AMOUNT}) more(?: [^\d$]+)?", last)
        return fmt.quantity(match[1], unit) if match else None
    if re.search(r"\b(?:mean|range) of the numbers\b", question):
        return None
    # Context years may qualify a measurement, but only a year in the
    # question can be repeated. A bare year is not a measured quantity.
    if re.fullmatch(r"(?:19|20)\d\d", last):
        return None
    for year in re.findall(r"\bin ((?:19|20)\d\d)\b", last):
        if not re.search(rf"\b{year}\b", question):
            return None
    if unit:
        # No additional amounts, operands or unrelated contextual numbers.
        rest = re.sub(r"\bin (?:19|20)\d\d\b", "", last)
        if len(fmt.TOKEN.findall(rest)) != 1:
            return None
        if unit == "kg":
            match = re.fullmatch(rf"[^\d$]+ (?:was|consumed) ({fmt.AMOUNT}) kg"
                                 rf"(?: of [a-z ]+ per capita)?", rest.strip(" ,"))
            if match:
                return fmt.quantity(match[1], unit)
    if fmt.CLAIM.match(last):
        return None
    return fmt.restatement(last, unit, question)


def endpoint_status(lane, ref):
    """Exploratory only. Extract both endpoints before consulting the reference."""
    if lane["truncated"]:
        return "truncated"
    lines = [ns.clean(t) for t in lane["prediction"].splitlines() if t.strip()]
    unit = ns.clean(ref.get("unit") or "")
    question = ns.clean(ref["question"])
    if not lines:
        return "unparsed_first"
    first = (conclusion(lines[0], question, unit) if fmt.CLAIM.match(lines[0])
             else fmt.quantity(lines[0], unit))
    if first is None:
        return "unparsed_first"
    if len(lines) == 1:
        return "single_correct" if ns.grade(str(first), False, ref)[0] else "single_wrong"
    last = re.split(r"(?<=[.!?])\s+", lines[-1])[-1]
    value = conclusion(last, question, unit)
    if value is None:
        return "unparsed_last"
    if value != first:
        return "disagree"
    return "agree_correct" if ns.grade(str(value), False, ref)[0] else "agree_wrong"


def consistency(cell, old_cuts=None):
    """Count lanes, not independent questions. A one-line answer has no second claim."""
    def count(mask):
        states = cell["ending"][mask]
        result = {key: int((states == i).sum()) for i, key in enumerate(ENDINGS)}
        agrees = states == ENDINGS.index("agree_correct")
        result.update(n=int(mask.sum()), completed=int(mask.sum())-result["truncated"],
                      unparsed=result["unparsed_first"]+result["unparsed_last"],
                      agree_correct_not_formatted=int((agrees & (cell["formatted"][mask] == 0)).sum()),
                      agree_correct_not_extended=int((agrees & (cell["extended"][mask] == 0)).sum()))
        return result

    def group(mask):
        return dict(all_lanes=count(mask), by_label={
            label: count(mask & (np.arange(len(LABELS)) == j)) for j, label in enumerate(LABELS)})

    out = group(np.ones_like(cell["ending"], dtype=bool))
    if old_cuts is not None:
        out["from_legacy_64_cuts"] = group(old_cuts.astype(bool))
    return out


def grade(lane, ref):
    """Use the existing three grading conventions without inspecting the budget."""
    text, cut = lane["prediction"], lane["truncated"]
    strict = ns.grade(text, cut, ref)[0]
    normal = fmt.grade(text, cut, ref)
    extended = normal
    if not normal:
        extra = fmt.repeated_quantity(text, cut, unit=ref.get("unit"), question=ref["question"])
        if extra is not None:
            extended = ns.grade(extra, cut, ref)[0]
    # A signed numeric error still follows the output instruction.
    bare = not cut and re.fullmatch(rf"[+−-]?{fmt.AMOUNT}", text.strip()) is not None
    return tuple(map(int, (strict, normal, extended, cut, bare, not text.strip(), lane["generated_tokens"])))


def legacy_vectors(split):
    """Freeze the previously released seven-way gold vectors, including truncation flags."""
    name, sha = LEGACY[split]
    blob = (ns.OUT/name).read_bytes().replace(b"\r\n", b"\n")
    if digest(blob) != sha:
        raise ValueError("Changed pre-existing release")
    obj = json.loads(blob, object_pairs_hook=_unique)
    order = obj["protocol"]["labels"] if split == "train" else obj["labels"]
    if tuple(order) != LABELS:
        raise ValueError("Changed previous lane order")
    return {r["uid"]: r for r in obj["records"] if r["dataset"] == "TabMWP"}


def check_prefixes(row):
    """Changing the cap must leave the greedy prefix, history-independent costs and EOS intact."""
    protocols = row["results"]
    if set(protocols) != set(PROTOCOLS):
        raise ValueError("Expected both prompt conditions")
    for runs in protocols.values():
        if set(runs) != set(LIMITS) or any(set(result) != set(LABELS) for result in runs.values()):
            raise ValueError("Incomplete cap or lane coverage")
        for label in LABELS:
            longest = runs[max(LIMITS)][label]
            base = protocols["legacy"][64][label]
            for cap in LIMITS:
                lane = runs[cap][label]
                tokens = lane["tokens"]
                if (tokens != longest["tokens"][:cap] or len(tokens) > cap
                        or lane["truncated"] is not (len(tokens) == cap)
                        or lane["generated_tokens"] != min(len(tokens)+1, cap)
                        or not isinstance(lane["prediction"], str)
                        or (not lane["truncated"] and lane["prediction"] != longest["prediction"])
                        or any(lane[k] != base[k] for k in ("k", "pcie_bytes", "live_visual_kv_mb"))):
                    raise ValueError("Inconsistent token prefix, EOS, decoded answer or costs")


def join(rows, refs, previous):
    """Validate the one-to-one image pairing and exact reproduction of the original 64-token grades."""
    table = [r for r in refs if r["dataset"] == "TabMWP"]
    if (len(rows) != len(table) or len(rows) != len(previous)
            or len({r["uid"] for r in table}) != len(table)
            or len({r["image_sha256"] for r in table}) != len(table)
            or set(previous) != {r["uid"] for r in table}):
        raise ValueError("Missing or repeated table")
    cells = {f"{p}_{cap}": [] for p in PROTOCOLS for cap in LIMITS}
    for row, ref in zip(rows, table, strict=True):
        if row["uid"] != ref["uid"] or row["image_sha256"] != ref["image_sha256"]:
            raise ValueError("Wrong table identity or order")
        check_prefixes(row)
        for p in PROTOCOLS:
            for cap in LIMITS:
                lanes = row["results"][p][cap]
                cells[f"{p}_{cap}"].append([
                    (*grade(lanes[l], ref), ENDINGS.index(endpoint_status(lanes[l], ref)))
                    for l in LABELS])
    result = {}
    for key, data in cells.items():
        arr = np.asarray(data, dtype=np.int64)
        result[key] = {name: arr[:, :, j] for j, name in enumerate((*FIELDS, "ending"))}
    for field in (*GRADES, "truncated"):
        before = [previous[r["uid"]][field] for r in table]
        if not np.array_equal(before, result["legacy_64"][field]):
            raise ValueError(f"Previous 64-token {field} labels did not reproduce")
    return result


def resamples(refs):
    """Paired table bootstrap and a sensitivity analysis on original 20-question allocation batches."""
    ids = np.asarray([r["dataset"] == "TabMWP" for r in refs])
    rng = np.random.default_rng(42)
    n = int(ids.sum())
    draws = rng.integers(n, size=(5000, n))
    groups = batches([r["image_sha256"] for r in refs])
    group_ids = np.empty(len(refs), int)
    for i, idx in enumerate(groups):
        group_ids[idx] = i
    # Exclude any allocation batch which contained no table. Each retained
    # batch is sampled as a cluster. The number of questions per draw can vary.
    _, index, size = np.unique(group_ids[ids], return_inverse=True, return_counts=True)
    cluster = rng.integers(len(size), size=(5000, len(size)))
    return draws, index, size, cluster


def contrast(a, b, draws):
    """Direction B minus A. For truncation, a negative difference is desirable."""
    delta = np.asarray(b, int)-np.asarray(a, int)
    image, idx, sizes, group = draws
    batch_sum = np.bincount(idx, weights=delta, minlength=len(sizes))
    estimates = batch_sum[group].sum(axis=1)/sizes[group].sum(axis=1)
    return dict(increased=int((delta > 0).sum()), decreased=int((delta < 0).sum()),
                delta_pp=float(100*delta.mean()),
                image_ci_pp=np.percentile(delta[image].mean(1)*100, [2.5, 97.5]).tolist(),
                batch_ci_pp=np.percentile(estimates*100, [2.5, 97.5]).tolist())


def compare_cells(a, b, draws):
    """Separate changes on old truncated cases from changes on old complete answers."""
    out = {}
    for j, label in enumerate(LABELS):
        comp = {field: contrast(a[field][:, j], b[field][:, j], draws)
                for field in (*GRADES, "truncated")}
        old_cut = a["truncated"][:, j].astype(bool)
        new_cut = b["truncated"][:, j].astype(bool)
        comp["cut_to_complete"] = int((old_cut & ~new_cut).sum())
        comp["cut_to_correct"] = int(b["formatted"][old_cut, j].sum())
        comp["completed_both_gain"] = comp["formatted"]["increased"]-comp["cut_to_correct"]
        comp["completed_both_loss"] = int(((a["formatted"][:, j] > b["formatted"][:, j]) & ~new_cut).sum())
        out[label] = comp
    return out


def budget_effects(cell, draws):
    changes = {}
    for low, high in BUDGET_PAIRS:
        i, j = LABELS.index(low), LABELS.index(high)
        change = {key: contrast(cell[key][:, i], cell[key][:, j], draws)
                  for key in (*GRADES, "truncated")}
        # A post-outcome subset, used only to check whether a budget gap remains
        # when both lanes respond with one number and neither hits the limit.
        both = (cell["number_only"][:, i] & cell["number_only"][:, j]).astype(bool)
        delta = cell["formatted"][:, j]-cell["formatted"][:, i]
        change["both_numbers"] = dict(n=int(both.sum()), gain=int((delta[both] > 0).sum()),
                                      loss=int((delta[both] < 0).sum()))
        changes[f"{low}_to_{high}"] = change
    return changes


def summary(cell, table, draws, old_cuts=None):
    fixed = {}
    for j, label in enumerate(LABELS):
        counts = {key: int(cell[key][:, j].sum()) for key in FIELDS if key != "generated_tokens"}
        counts["accuracy"] = {k: counts[k]/len(table) for k in GRADES}
        counts["mean_tokens"] = float(cell["generated_tokens"][:, j].mean())
        counts["format_recovered"] = counts["formatted"]-counts["strict"]
        counts["extra_recovered"] = counts["extended"]-counts["formatted"]
        fixed[label] = counts

    def strata(key):
        categories = np.asarray([r[key] for r in table])
        return {name: dict(n=int((categories == name).sum()),
                           **{field: cell[field][categories == name].sum(0).tolist()
                              for field in (*GRADES, "truncated")}) for name in sorted(set(categories))}

    y = cell["formatted"][:, :4]
    return dict(fixed=fixed, by_type=strata("type"), by_operation=strata("operation"),
                exploratory_consistency=consistency(cell, old_cuts),
                budget_effects=budget_effects(cell, draws), varied_first_four=int(np.ptp(y, axis=1).sum()),
                reversed_first_four=int((np.diff(y, axis=1) < 0).any(axis=1).sum()))


def evaluate(split, base=ns.BASE, *, matched_cells=None):
    if split not in LEGACY:
        raise ValueError("Natural train/dev only")
    from experiments.ch4 import directory_limits as probe
    refs = ns.references(split, base)
    table = [r for r in refs if r["dataset"] == "TabMWP"]
    n = 120 if split == "train" else 60
    if (len(table) != n or Counter(r["type"] for r in table) != {"calculation": n//2, "lookup": n//2}
            or len({r["group_id"] for r in table}) != n
            or any(r["split"] != split or r["official_split"] != "train" for r in table)):
        raise ValueError("Wrong TabMWP partition")
    rows, evidence = probe.load(split, base)
    cells = join(rows, refs, legacy_vectors(split))
    if matched_cells is not None:
        matched_cells[split] = cells
    draws = resamples(refs)
    caps = ((64, 128), (128, 256), (64, 256))
    limit_pairs = [(f"{p}_{a}", f"{p}_{b}") for p in PROTOCOLS for a, b in caps]
    prompt_pairs = [(f"legacy_{c}", f"number_{c}") for c in LIMITS]
    def comparisons(pairs):
        return {f"{a}_to_{b}": compare_cells(cells[a], cells[b], draws) for a, b in pairs}
    return dict(questions=n, evidence=evidence, previous_sha256=LEGACY[split][1],
                legacy_replays=int(cells["legacy_64"]["truncated"].sum()),
                number_runs=n*len(LABELS), table_counts_per_nonempty_batch=draws[2].tolist(),
                cells={name: summary(c, table, draws, cells["legacy_64"]["truncated"]
                                     if name in ("legacy_128", "legacy_256") else None)
                       for name, c in cells.items()},
                same_prompt=comparisons(limit_pairs), same_limit=comparisons(prompt_pairs))


def main():
    from experiments.ch4 import directory_limits as probe
    protocol = dict(
        scope="TabMWP only. One table per question, train and dev separate, no holdout.",
        labels=LABELS, limits=LIMITS, legacy_suffix=probe.LEGACY_SUFFIX, number_suffix=probe.NUMBER_SUFFIX,
        design="Greedy prefixes. Reuse complete legacy 64-token replies. Extend original truncations "
               "and check old prefixes. The number prompt runs separately for all seven budgets. "
               "Compare prompts at the same cap, lengths under the same prompt, budgets within cell.",
        scoring="Strict uses original whole-response numeric equality. Formatted primary and extended "
                "sensitivity are the frozen natural_v1 rules. Truncated and empty replies score zero. "
                "Number_only requires a completed decimal (optional sign) without wording or units. "
                "This measures output format only, independent of correctness.",
        token_accounting="Generated tokens include EOS when completed. Nested caps do not imply measured latency.",
        exploratory_consistency="Developed after inspecting train-01. Completed multiline responses only "
                                "can have two matching claims. Compare a numeric first line and an explicit "
                                "final statement, then score the shared value. Single-line values stand alone. "
                                "No checks of intermediate reasoning, visual evidence or arithmetic. "
                                "The parser can miss legitimate paraphrases. No change to any grade. "
                                "Totals count correlated question-budget lanes, not independent samples.",
        uncertainty="B minus A. Paired 95% percentile intervals in percentage points. Seed 42, 5000 "
                    "draws of images or entire nonempty original allocation batches. Unadjusted.",
        attribution="Cut_to_correct uses primary scores. Both_numbers is a post-outcome diagnostic. "
                    "A persistent budget gap does not prove visual omission. Changing the prompt can "
                    "change reasoning, generation and selected pages simultaneously.")
    result = dict(protocol=protocol)
    matched_cells = {}
    for split in LEGACY:
        data = result[split] = evaluate(split, matched_cells=matched_cells)
        for name, cell in data["cells"].items():
            print(split, name, "formatted", [x["formatted"] for x in cell["fixed"].values()],
                  "truncated", [x["truncated"] for x in cell["fixed"].values()])
    from experiments.ch4.directory_sensitivity import refit
    result["legacy_refit"] = refit(matched_cells)
    atomic_json(ns.OUT/"directory_limits.json", result)


if __name__ == "__main__":
    main()
