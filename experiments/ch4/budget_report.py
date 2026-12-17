"""Local scoring for paired, five-budget, same-image generation.

python -m experiments.ch4.budget_report --raw runs --count 64 --out summary.json

This is a screening diagnostic. Only numeric outcomes and public task metadata
are exported. No answer, question, generated string, token ID or path is copied.
"""
import argparse
from collections import Counter
from decimal import Decimal
from itertools import combinations
import json
import math
from pathlib import Path
import re

import numpy as np


RATES = {"R083": .083, "R20": .20, "R30": .30, "R50": .50}
LABELS = (*RATES, "F")
RULE = {"scene": "R083", "trend": "R20", "read": "R30", "complex": "R50"}
# Flagged by manual annotation review before inspecting generation results.
# Index-based exclusions are valid only for this exact blind pack and order.
PILOT_PACK = "e37736034639d3b9df002a682ee104908563fee898bd553587ff2e47346129a5"
FLAGGED = (1, 12, 19, 31)
NUMBER = re.compile(r"([+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+))\s*(%?)")
DIGITS = dict(zip("zero one two three four five six seven eight nine ten".split(), map(str, range(11))))


def _clean(text):
    return " ".join(text.casefold().split())


def question_budget(question):
    """Exploratory English heuristic, fixed after viewing prompts but before scoring."""
    text = _clean(question)
    if re.search(r"\b(sum|average|mean|difference|total|ratio|list|transcribe|"
                 r"how many years|separated by|in order|previous year)\b", text):
        return "R50"
    if re.search(r"\b(trend|rising|rise|higher|lower|larger|smaller|"
                 r"(?:increas|decreas|declin)(?:e|ed|ing))\b", text):
        return "R20"
    if re.search(r"\b(copy|price|value|number|year|percentage|heading|column|"
                 r"row|title|text|date|chart|graph|bar|axis|label|line)\b|\b\d{4}\b", text):
        return "R30"
    return "R083"


def _drop_sentence_period(text):
    # Preserve dots that are part of a final initialism, e.g. "the U.S.".
    if re.search(r"\b(?:[a-zA-Z]\.){2,}$", text):
        return text
    return text.removesuffix(".").strip()


def extract_answer(text, short_answer):
    # In short mode the prompt, not the generated stream, contains </think>.
    if not short_answer and "</think>" not in text:
        return ""
    text = text.rsplit("</think>", 1)[-1].strip()
    if "<think>" in text:
        return ""
    # Remove only paired bold markers around the label or the full final line.
    text = re.sub(r"(?i)\*\*final\s+answer(?:\s*[:：]\*\*|\*\*\s*[:：])", "Final Answer:", text)
    text = re.sub(r"(?i)\*\*(final\s+answer\s*[:：][^*]+)\*\*(?=\.?$)", r"\1", text)
    pieces = re.split(r"(?i)\bfinal\s+answer\s*[:：]", text)
    if len(pieces) > 2:
        return ""
    answer = _drop_sentence_period(pieces[-1].strip())
    for marker in ("**", "$$", "$", r"\(", r"\boxed{"):
        end = {r"\(": r"\)", r"\boxed{": "}"}.get(marker, marker)
        if answer.startswith(marker) and answer.endswith(end) and len(answer) >= len(marker + end):
            answer = _drop_sentence_period(answer[len(marker):-len(end)].strip())
    return answer


def normalized_match(pred, gold, answer_form):
    """Complete answer only. No tolerance, fuzzy matches or substrings."""
    if not pred or not gold.strip():
        return False
    if _clean(pred) == _clean(gold):
        return True
    if answer_form != "numeric_or_year":
        return False
    a, b = (NUMBER.fullmatch(v.strip().replace("−", "-").replace(r"\%", "%"))
            for v in (pred, gold))
    return bool(a and b and a[2] == b[2] and
                Decimal(a[1].replace(",", "")) == Decimal(b[1].replace(",", "")))


def _vqa_norm(value):
    # Local approximation to VQA normalization. Do not match answer substrings.
    value = re.sub(r"(?<=\d),(?=\d)", "", value.casefold())
    value = re.sub(r"(?<!\d)\.|\.(?!\d)|[^\w\s.'%+-]", " ", value)
    return " ".join(DIGITS.get(word, word) for word in value.split()
                    if word not in {"a", "an", "the"})


def consensus(pred, refs):
    """VQA leave-one-out formula on ten references with local normalization."""
    if len(refs) != 10:
        raise ValueError("VQA consensus requires ten answers")
    key = _vqa_norm(pred)
    if not key:
        return 0.
    hits = sum(_vqa_norm(r) == key for r in refs)
    return (hits * min(3, hits - 1) + (10 - hits) * min(3, hits)) / 30.


def _integer(value, minimum=0):
    return type(value) is int and value >= minimum


def _tokens(values):
    return isinstance(values, list) and bool(values) and all(_integer(x) for x in values)


def _lane(raw, item, label):
    ids, eos, text, added = (item[k] for k in ("tokens", "eos", "text", "added"))
    limit = raw["limit"]
    if (item.get("error") or not _tokens(ids) or type(eos) is not bool or len(ids) > limit
            or not isinstance(text, str) or not eos and len(ids) != limit):
        raise ValueError("Invalid generation or incomplete run")
    k = raw["k_by_label"][label]
    # Focus3 schedules two groups of eight KV heads every ten decode inputs.
    # The final output token is never consumed as an input.
    refreshes = 0 if label == "F" else (len(ids) - 1) // 10
    max_added = 2 * refreshes * 8 * min(k, raw["pages"] - k)
    if not _integer(added) or added > max_added:
        raise ValueError("Invalid logical swap count")
    pred = extract_answer(text, raw["short_answer"]) if eos else ""
    correct = normalized_match(pred, raw["answer"], raw["answer_form"])
    # Post-hoc diagnostic only. An unterminated reasoning block may still contain
    # one explicit final line. Never scan the rationale for a matching substring.
    missing_end = eos and not raw["short_answer"] and "</think>" not in text
    final = ""
    if missing_end and len(re.findall(r"(?i)\bfinal\s+answer\s*[:：]", text)) == 1:
        line = text.strip().split("\n")[-1].strip()
        if re.match(r"(?i)^(?:\*\*)?final\s+answer\s*[:：]", line):
            final = extract_answer(line, True)
    recovered = normalized_match(final, raw["answer"], raw["answer_form"])
    vqa = consensus(pred, raw["answers"]) if raw["answers"] else None
    full = raw["results"]["F"]
    return dict(correct=correct, vqa_consensus=vqa, parsed=bool(pred), truncated=not eos,
                unclosed_final=bool(final), unclosed_correct=recovered,
                tokens=len(ids), added=added, single_content_token=eos and len(ids) == 2,
                reached_refresh=bool(refreshes), differs_from_full=ids != full["tokens"] or eos != full["eos"])


def _record(raw, index):
    if (not _integer(raw["index"]) or raw["index"] != index or not _integer(raw["seed"])
            or not _integer(raw["limit"], 1) or type(raw["short_answer"]) is not bool
            or not _tokens(raw["history"]) or tuple(raw["results"]) != LABELS):
        raise ValueError("Unexpected run metadata or lane order")
    if (not all(isinstance(raw[k], str) and raw[k].strip()
                for k in ("question", "answer", "dataset", "image_id", "layout"))
            or not re.fullmatch(r"[A-Za-z0-9_.-]{1,50}", raw["dataset"])
            or not re.fullmatch("[0-9a-f]{64}", raw["image_sha256"]) or raw["task"] not in RULE
            or raw["answer_form"] not in {"yes_no", "numeric_or_year", "short_text", "ordered_values"}):
        raise ValueError("Invalid question or image metadata")
    vqa = re.sub(r"[^a-z0-9]", "", raw["dataset"].lower()) in {"vqav2", "vqa2"}
    refs = raw["answers"]
    if (not isinstance(refs, list) or len(refs) != (10 if vqa else 0)
            or not all(isinstance(v, str) and v.strip() for v in refs)):
        raise ValueError("Invalid VQA reference list")
    n, p, a = raw["visual"], raw["pages"], raw["anchors"]
    if not all(_integer(v, 1) for v in (n, p, a)) or 4*p+a != n:
        raise ValueError("Invalid aligned page geometry")
    k = {name: min(p, math.ceil(rate*n/4)) for name, rate in RATES.items()}
    k["F"] = p
    if (raw["k_by_label"] != k or not all(_integer(x, 1) for x in raw["k_by_label"].values())
            or raw.get("k", k["R083"]) != k["R083"]):
        raise ValueError("Incorrect budget")
    results = {m: _lane(raw, raw["results"][m], m) for m in LABELS}
    if len({raw["results"][m]["tokens"][0] for m in LABELS}) != 1:
        raise ValueError("Inconsistent common prefill token")
    scores = [r["correct"] for r in results.values()]
    first = next((name for name in LABELS if results[name]["correct"]), None)
    return dict(index=index, image_index=index//2, task=raw["task"], dataset=raw["dataset"],
                question_label=question_budget(raw["question"]),
                visual=n, anchors=a, pages=p, k_by_label=k, results=results,
                first_correct=first, nonmonotone=any(a > b for a, b in zip(scores, scores[1:])))


def _unique(items):
    d = dict(items)
    if len(d) != len(items):
        raise ValueError("Repeated JSON field")
    return d


def _load(folder, count):
    if not _integer(count, 2) or count % 2:
        raise ValueError("Need an even number of questions")
    names = [f"{i:03d}.json" for i in range(count)]
    if {p.name for p in folder.glob("*.json")} != set(names):
        raise ValueError("Missing or extra question files")
    rows, seen_keys, seen_images = [], set(), set()
    for i, name in enumerate(names):
        try:
            item = json.loads((folder/name).read_text(encoding="utf-8-sig"), object_pairs_hook=_unique)
            row = _record(item, i)
            settings = (item["short_answer"], item["limit"], item.get("pack_sha256"),
                        item.get("grouped_sdpa", False))
            if i == 0:
                common = settings
            if settings != common:
                raise ValueError("Mixed generation protocols")
            key, sha = (item["dataset"], item["image_id"]), item["image_sha256"]
            identity = key, sha, row["visual"], row["anchors"], item["layout"]
            if i % 2 == 0:
                if key in seen_keys or sha in seen_images:
                    raise ValueError("Repeated image across pairs")
                seen_keys.add(key)
                seen_images.add(sha)
                image, question = identity, _clean(item["question"])
            elif image != identity or question == _clean(item["question"]):
                raise ValueError("Expected two distinct questions for one image")
            rows.append(row)
        except (AttributeError, KeyError, ValueError, TypeError) as exc:
            raise ValueError(f"Invalid record {name}: {exc}") from exc
    return rows, common


def _totals(rows, labels=LABELS):
    totals = {}
    for label in labels:
        lane = [r["results"][label] for r in rows]
        fields = {k: sum(t[k] for t in lane) for k in (
            "correct", "truncated", "parsed", "unclosed_final", "unclosed_correct",
            "tokens", "added", "single_content_token",
            "reached_refresh", "differs_from_full")}
        vqa = [x["vqa_consensus"] for x in lane if x["vqa_consensus"] is not None]
        inputs = fields["tokens"] - len(lane)
        totals[label] = dict(**fields, n=len(lane), accuracy_pct=100*fields["correct"]/len(lane),
                             k_sum=sum(r["k_by_label"][label] for r in rows),
                             k_peak=max(r["k_by_label"][label] for r in rows),
                             vqa_n=len(vqa), vqa_consensus_pct=100*sum(vqa)/len(vqa) if vqa else None,
                             added_per_1000_inputs=1000*fields["added"]/inputs if inputs else None)
        for field in ("dataset", "task"):
            counts = Counter(r[field] for r in rows)
            balanced_hits = math.fsum(t["correct"]/counts[r[field]] for r, t in zip(rows, lane))
            totals[label][f"macro_{field}_pct"] = 100 * balanced_hits / len(counts)
    return totals


def _draws(images):
    return np.random.default_rng(42).integers(0, images, size=(5000, images))


def _compare(rows, left, right, draws, *, swapped=False):
    delta = np.array([int(r["results"][left]["correct"]) - int(r["results"][right]["correct"])
                      for r in rows]).reshape(-1, 2)
    means = delta.mean(axis=1)
    ci = (np.quantile(100*means[draws].mean(axis=1), [.025, .975]).tolist()
          if len(means) > 1 else None)
    # For two fixed budgets the change from exchanging them is d1 - d2.
    # For Rule vs Swapped the second question already has the opposite order.
    spread = np.abs(delta[:, 0] + (1 if swapped else -1)*delta[:, 1])
    return dict(left=left, right=right, delta_pp=float(100*means.mean()), ci95_pp=ci,
                wins=int((delta > 0).sum()), losses=int((delta < 0).sum()),
                ties=int((delta == 0).sum()), image_wins=int((means > 0).sum()),
                image_losses=int((means < 0).sum()), image_ties=int((means == 0).sum()),
                assignment_sensitive_images=int((spread > 0).sum()),
                hindsight_vs_random_assignment_pp=float(50*spread.sum()/len(rows)))


def _expected_mix(rows, target):
    """Question-blind lottery between adjacent ratios. Only expected total K is matched."""
    capacities = {k: sum(r["k_by_label"][k] for r in rows) for k in RATES}
    low = max((k for k in RATES if capacities[k] <= target), key=capacities.get)
    high = min((k for k in RATES if capacities[k] >= target), key=capacities.get)
    p = (target - capacities[low]) / (capacities[high] - capacities[low]) if low != high else 0.
    hits = sum((1-p)*r["results"][low]["correct"] + p*r["results"][high]["correct"]
               for r in rows)
    return dict(low=low, high=high, high_probability=p, expected_k_sum=target,
                expected_correct=hits, expected_accuracy_pct=100*hits/len(rows))


def _routing(rows, *, automatic=False):
    """Replay a predetermined rule, keeping both K values on each image."""
    paired, different = [], []
    labels = [r["question_label"] if automatic else RULE[r["task"]] for r in rows]
    for i, row in enumerate(rows):
        # Pair structure and identical per-image capacities were validated by _load.
        rule, swap = labels[i], labels[i ^ 1]
        choice = {"Rule": rule, "Swapped": swap}
        routed = dict(dataset=row["dataset"], task=row["task"],
                      results={m: row["results"][label] for m, label in choice.items()},
                      k_by_label={m: row["k_by_label"][label] for m, label in choice.items()})
        if not automatic:
            row.update(rule_label=rule, swapped_label=swap,
                       rule_minus_swapped=row["results"][rule]["correct"] - row["results"][swap]["correct"])
        paired.append(routed)
        if rule != swap:
            different.append(routed)

    def subset(selected):
        images = len(selected)//2
        if not images:
            return dict(images=0, questions=0, totals=None, comparison=None)
        totals = _totals(selected, ("Rule", "Swapped"))
        comparison = _compare(selected, "Rule", "Swapped", _draws(images), swapped=True)
        comparison["delta_vs_random_assignment_pp"] = comparison["delta_pp"]/2
        return dict(images=images, questions=len(selected), totals=totals, comparison=comparison)

    out = dict(overall=subset(paired), different_budgets=subset(different))
    out["question_blind_mix"] = _expected_mix(rows, out["overall"]["totals"]["Rule"]["k_sum"])
    delta = np.array([int(r["results"][k]["correct"]) - int(r["results"]["R30"]["correct"])
                      for r, k in zip(rows, labels)])
    sampled = delta.reshape(-1, 2).mean(axis=1)[_draws(len(rows)//2)]
    out["minus_fixed_R30"] = dict(
        delta_pp=float(100*delta.mean()), wins=int((delta > 0).sum()), losses=int((delta < 0).sum()),
        ci95_pp=np.quantile(100*sampled.mean(axis=1), [.025, .975]).tolist() if len(rows)>2 else None)
    if automatic:
        out["assigned"] = dict(Counter(labels))
        out["matches_manual"] = sum(label == RULE[r["task"]] for label, r in zip(labels, rows))
    else:
        out["rule_by_task"] = dict(RULE)
    return out


def _annotation_sensitivity(rows):
    """Keep both original decisions on each question, even if its partner is dropped."""
    affected = {i//2 for i in FLAGGED}
    policies = (*LABELS, "Rule", "Swapped")

    def subset(selected, paired):
        choices = [(*LABELS, r["rule_label"], r["swapped_label"]) for r in selected]
        scores = np.array([[r["results"][k]["correct"] for k in labels]
                           for r, labels in zip(selected, choices)], dtype=int)
        n = len(selected)
        totals = {}
        for j, name in enumerate(policies):
            hits = int(scores[:, j].sum())
            totals[name] = dict(correct=hits, accuracy_pct=100*hits/n,
                                k_sum=sum(r["k_by_label"][ks[j]] for r, ks in zip(selected, choices)))
        result = dict(questions=n, images=len({r["image_index"] for r in selected}), totals=totals)
        if not paired:
            return result
        # Share the image draws across every policy, including paired differences.
        image_hits = scores.reshape(n//2, 2, -1).sum(axis=1)
        draws = image_hits[_draws(n//2)].sum(axis=1)
        for j, name in enumerate(policies):
            totals[name]["ci95_pct"] = np.quantile(100*draws[:, j]/n, [.025, .975]).tolist()
        comparisons = {}
        for left, right in [("Rule", "Swapped")] + [(k, "F") for k in policies if k != "F"]:
            i, j = policies.index(left), policies.index(right)
            diff = scores[:, i] - scores[:, j]
            delta = 100*(draws[:, i] - draws[:, j])/n
            comparisons[f"{left}_minus_{right}"] = dict(
                delta_pp=float(100*diff.mean()), ci95_pp=np.quantile(delta, [.025, .975]).tolist(),
                wins=int((diff > 0).sum()), losses=int((diff < 0).sum()))
        result["comparisons"] = comparisons
        return result

    return dict(
        pack_sha256=PILOT_PACK, flagged_indices=list(FLAGGED), affected_image_indices=sorted(affected),
        protocol="Secondary annotation sensitivity only. Main scores retain every original reference. "
                 "Drop flagged questions without reassigning partner budgets for descriptive scores "
                 "only (K totals may differ). Drop affected images for paired image bootstrap intervals.",
        drop_questions=subset([r for r in rows if r["index"] not in FLAGGED], False),
        drop_images=subset([r for r in rows if r["image_index"] not in affected], True))


def _opportunity(rows, totals):
    first = Counter(r["first_correct"] or "none" for r in rows)
    # Each extra correct answer is worth one. Buying the cheapest successful
    # upgrade on each missed question in order is the exact binary upper bound.
    extra = sorted(r["k_by_label"][r["first_correct"]] - r["k_by_label"]["R083"]
                   for r in rows if r["first_correct"] not in (None, "R083"))
    baseline = totals["R083"]
    ceilings = {}
    for name, t in totals.items():
        spent, hits = baseline["k_sum"], baseline["correct"]
        for inc in extra:
            if spent + inc > t["k_sum"]:
                break
            spent += inc
            hits += 1
        ceilings[name] = dict(cap=t["k_sum"], used=spent, correct=hits,
                              gain_over_fixed=hits-t["correct"], accuracy_pct=100*hits/len(rows))
    return dict(all_wrong=first["none"], all_correct=sum(
        all(t["correct"] for t in r["results"].values()) for r in rows),
        nonmonotone=sum(r["nonmonotone"] for r in rows),
        first_correct={k: first[k] for k in (*LABELS, "none")},
        hindsight_at_most_k=ceilings)


def report(folder, count):
    rows, (short, limit, pack, grouped_sdpa) = _load(folder, count)
    images = count//2
    draws = _draws(images)
    totals = _totals(rows)
    def groups(field):
        return {name: _totals([r for r in rows if r[field] == name])
                for name in sorted({r[field] for r in rows})}
    comparisons = {}
    for low, high in combinations(LABELS, 2):
        for left, right in ([(high, low), (low, high)] if high == "F" else [(high, low)]):
            comparisons[f"{left}_minus_{right}"] = _compare(rows, left, right, draws)
    protocol = dict(
        questions=count, images=images, short_answer=short, limit=limit, labels=LABELS,
        grouped_sdpa=grouped_sdpa,
        scoring="Local whole-answer match, case/whitespace normalized. Numeric answers use exact "
                "decimal equivalence with matching percent units. Truncated or unparsed = wrong. "
                "Separate VQA ten-reference leave-one-out consensus uses local text normalization.",
        formatting="Post-hoc only. unclosed_final counts EOS without a reasoning end marker but "
                   "one explicit last-line Final Answer. unclosed_correct counts additional "
                   "matches under this relaxation, excluded from primary scores.",
        bootstrap="5000 paired resamples of images, seed 42, unadjusted percentile 95% intervals.",
        routing="Fixed manual task labels, no learned or online classification. Swap the two "
                "assigned budgets per image without exchanging questions or outcomes. "
                "different_budgets keeps pairs with distinct assigned labels. Random assignment "
                "is a fair coin between these two choices. Positive differences favor Rule.",
        question_blind_mix="Randomly assign either adjacent fixed rate with the same probability "
                           "for every question to match total K in expectation only. Peaks can differ.",
        question_routing="English regex on the question only. Developed on the pilot prompts "
                         "before scoring. In-sample offline selection among completed runs.",
        macro="Unweighted mean of strict accuracies over the observed datasets or tasks.",
        budget="Masked generation. K counts non-anchor pages per head and group. Full charged "
               "all non-anchor pages. k_peak is maximum per-question K. Added counts logical "
               "swaps only, excluding initialization.",
        exposure="First token shared by full prefill. single_content_token counts one such token "
                 "then EOS. reached_refresh counts compressed runs reaching a scheduled update "
                 "after ten decode inputs. differs_from_full compares complete token sequences and EOS.",
        opportunity="Exploratory single-seed hindsight only. Pooled K cap ignores duration and peak. "
                    "Within-image assignment compares better of two swaps with random allocation "
                    "of one budget of each kind per pair. Neither bound is online accuracy.")
    output = dict(protocol=protocol, totals=totals, by_dataset=groups("dataset"), by_task=groups("task"),
                  comparisons=comparisons, opportunity=_opportunity(rows, totals),
                  routing=_routing(rows), question_routing=_routing(rows, automatic=True), records=rows)
    if count == 64 and pack == PILOT_PACK:
        output["annotation_sensitivity"] = _annotation_sensitivity(rows)
        # Inspect the first-turn choice and table subtypes locally. Export counts only.
        items = [json.loads((folder/f"{i:03d}.json").read_text(encoding="utf-8-sig"))
                 for i in range(count)]
        if all(r["layout"] in ("Yes", "No") for r in items):
            output["first_turn_no_images"] = dict(Counter(
                r["dataset"] for r in items[::2] if r["layout"] == "No"))
        tables = {}
        for r, item in zip(rows, items):
            if r["dataset"] == "TabMWP":
                group = "transcription" if item["answer_form"] == "ordered_values" else "single"
                tables.setdefault(group, []).append(r)
        output["table_subtypes"] = {k: _totals(v) for k, v in tables.items()}
    return output


def replica_summary(main_folder, replica_folder):
    """Same seeds and histories on an independently run hardware/software stack."""
    from experiments.ch4.budget_pilot import check, PUBLIC_KEYS

    indices = [base+i for base in (0, 16, 32, 48) for i in range(4)]
    if {p.name for p in replica_folder.glob("*.json")} != {f"{i:03d}.json" for i in indices}:
        raise ValueError("Expected the preselected eight image pairs")
    primary, repeat = [], []
    identical = Counter()
    for i in indices:
        def read(folder):
            return json.loads((folder/f"{i:03d}.json").read_text(encoding="utf8"),
                              object_pairs_hook=_unique)

        a, b = read(main_folder), read(replica_folder)
        check(b, {k: a[k] for k in PUBLIC_KEYS}, PILOT_PACK, False, 8192, True)
        common = ("index", "seed", "limit", "short_answer", "grouped_sdpa", "model",
                  "transformers", "layout", "history", "visual", "anchors", "k_by_label", "pack_sha256")
        env = [(s["gpu"], s["pytorch"]) for s in (a, b)]
        if i == 0:
            expected = env
        if expected != env or any(a[k] != b[k] for k in common):
            raise ValueError(f"Replica mismatch at {i}")
        primary.append(_record(a, i))
        repeat.append(_record({**a, **b}, i))
        for k in LABELS:
            identical[k] += a["results"][k]["tokens"] == b["results"][k]["tokens"]

    lanes = {}
    for k in LABELS:
        x, y = ([r["results"][k] for r in batch] for batch in (primary, repeat))
        lanes[k] = dict(primary_correct=sum(r["correct"] for r in x),
                        replica_correct=sum(r["correct"] for r in y),
                        primary_truncated=sum(r["truncated"] for r in x),
                        replica_truncated=sum(r["truncated"] for r in y),
                        correctness_disagreements=sum(l["correct"] != r["correct"] for l, r in zip(x, y)),
                        identical_token_sequences=identical[k])
    def rule_hits(batch):
        stats = _routing(batch)["overall"]["totals"]
        return {k: stats[k]["correct"] for k in stats}
    return dict(indices=indices, questions=len(indices), images=len(indices)//2,
                primary_gpu_torch=expected[0], replica_gpu_torch=expected[1], lanes=lanes,
                primary_manual=rule_hits(primary), replica_manual=rule_hits(repeat),
                protocol="Same seed per question, different hardware and PyTorch. No pooling.")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--count", type=int, default=64)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--replica", type=Path, help="Optional unjoined independent 16-question rerun")
    args = p.parse_args(argv)
    if args.out.resolve().parent == args.raw.resolve():
        p.error("Write the report outside the raw question directory")
    results = report(args.raw, args.count)
    if args.replica:
        if args.count != 64 or args.out.resolve().parent == args.replica.resolve():
            p.error("Replica requires the full pilot and a separate output directory")
        results["replica"] = replica_summary(args.raw, args.replica)
    payload = json.dumps(results, indent=2, allow_nan=False)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(payload + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
