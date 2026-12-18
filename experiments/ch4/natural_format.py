"""Local, paired rescoring of natural_v1 train. Keep the original strict labels.

The rule requires a matching conclusion for multiline answers. It was designed
after inspecting train-01 and train-02. No raw question or answer goes into the public report.
"""
import argparse
from collections import Counter
from datetime import date
from decimal import Decimal
import re

from experiments.ch4 import natural_score as ns
from experiments.ch4.budget_pilot import atomic_json


# TabMWP here consists solely of non-negative integer targets. Keep exact
# decimals (e.g. $12.00), reject wrong currency, percentages and loose units.
AMOUNT = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
TOKEN = re.compile(r"(?:\$[ \t]*)?" + AMOUNT)
CLAIM = re.compile(r"^(?:the |this )?(?:final answer|answer|number|frequency|"
                   r"mean|range|difference|total)(?: is\s+|:\s*)")
UNSAFE = re.compile(r"\b(no|not|never|wrong|incorrect|instead|actually|sorry|but|"
                    r"however|or|rather|approximately|about|maybe|possibly|could|"
                    r"guess|might|probably|correction|corrected|less than|more than|"
                    r"almost|under|over|at least|at most|mistake|negative|zero|roughly|nearly)\b|"
                    r"n't\b|[%?<>≠≥≤€£¥/−+-]|(?<!\d)\.\d")
MONTHS = "january february march april may june july august september october november december".split()


def written_date(s):
    """Only ignore an optional comma after the day in a full Month D YYYY date."""
    value = ns.clean(s)
    match = re.fullmatch(r"([a-z]+) (\d{1,2}),? (\d{4})", value)
    if match and match[1] in MONTHS:
        try:
            date(int(match[3]), MONTHS.index(match[1])+1, int(match[2]))
        except ValueError:
            return None
        return value.replace(",", "")


def quantity(text, unit):
    """A complete numeric statement, optionally with exactly the declared unit."""
    value = CLAIM.sub("", text, count=1)
    if unit == "$":
        value = value.removeprefix("$").strip()
    elif unit:
        value = value.removesuffix(" " + unit)
    if re.fullmatch(AMOUNT, value):
        return Decimal(value.replace(",", ""))


def restatement(sentence, unit, question):
    """Extract just the concluding statement. Never look for a gold substring."""
    value = quantity(sentence, unit)
    if value is not None:
        return value
    if unit == "$":
        # Avoid accepting an amount just because it occurs after arbitrary prose.
        match = re.fullmatch(
            rf"(?:[^\d$]+ (?:cost|costs|made|earned|raised|donated|gave|paid|spent|sold for) )?"
            rf"(\$\s*{AMOUNT})(?: (?:was raised|was paid|was earned|in|on|from|for|to)\b.*)?",
            sentence)
        if match:
            return quantity(match[1], unit)
    elif unit:
        # One explicit count with exactly the annotated unit. Check repeated
        # calendar years and other numbers against the question in consistent().
        year = r"(?:in \d{4},? )?"
        match = re.fullmatch(
            rf"{year}(?:[^\d$]+ (?:won|had|has|have|received|earned|scored|sold) )?"
            rf"({AMOUNT}) {re.escape(unit)}(?: (?:in|on|lived in|were|was)\b.*)?", sentence)
        if match:
            return quantity(match[1], unit)
    else:
        # Frequency tables restate "How many X ... exactly N ...?" as
        # "V X ... exactly N ...". Allow joined 'exactly2' and singular nouns.
        match = re.fullmatch(rf"({AMOUNT}) (.+\bexactly\s*\d+ .+)", sentence)
        if match and "how many " in question:
            def words(s):
                return [w.removesuffix("s") for w in re.findall(r"[a-z]+|\d+", s)]
            prompt = question.rsplit("how many ", 1)[1]
            short = re.sub(r"\bin the [a-z]+ (?=[a-z]+ exactly )", "", prompt, count=1)
            if words(match[2]) in (words(prompt), words(short)):
                return quantity(match[1], unit)


def consistent(body, value, unit, question):
    """Reject uncertain language or any different amount except prompt context."""
    if UNSAFE.search(body) or ("$" in body and unit != "$"):
        return False
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", body):
        if CLAIM.match(sentence) and quantity(ns.clean(sentence), unit) != value:
            return False
    for m in TOKEN.finditer(body):
        token = m[0]
        if quantity(token, unit) == value:
            continue
        if not token.isdigit():
            return False
        prefix = body[:m.start()].rstrip()
        suffix = body[m.end():]
        # Only the condition of an "exactly N" task or an explicit calendar
        # year may be repeated. Operands of other calculations are ambiguous.
        address = ((prefix.endswith(" the") and re.match(r" (?:row|column)\b", suffix))
                   or (prefix.endswith(" number") and re.match(r" in the (?:row|column)\b", suffix)))
        if re.search(rf"\bexactly {token}\b", question):
            if address or re.search(r"\b(?:exactly|above|for|row|column)$", prefix):
                continue
            # A restated condition can omit "exactly" while keeping the
            # prompt's verb, count and object together.
            clause = re.search(rf"\b(\w+) exactly {token} ([^?]+)\?", question)
            if clause and prefix.endswith(" "+clause[1]) and suffix.startswith(" "+clause[2]):
                continue
        if (len(token) == 4 and (address or re.search(r"\bin$", prefix))
                and re.search(rf"\bin {token}\b", question)):
            continue
        return False
    return True


def extract(prediction, truncated, *, unit=None, question=""):
    """Return a candidate and reason without accepting a reference or lane ID."""
    if truncated or not prediction.strip():
        return None, "truncated_or_empty"
    lines = [ns.clean(s) for s in prediction.splitlines() if s.strip()]
    unit = ns.clean(unit or "")
    first = quantity(lines[0], unit)
    if first is None:
        return None, "no_numeric_claim"
    if len(lines) == 1:
        return str(first), "standalone"
    question = ns.clean(question)
    last = re.split(r"(?<=[.!?])\s+", lines[-1])[-1]
    confirm = restatement(last, unit, question)
    if confirm is None:
        return None, "unverified_conclusion"
    if confirm != first:
        return None, "conflicting_conclusion"
    if not consistent("\n".join(lines[1:]), first, unit, question):
        return None, "ambiguous_explanation"
    return str(first), "corroborated"


def _score(prediction, truncated, ref, strict):
    if ref["dataset"] == "DocVQA" and not truncated and not strict:
        value = written_date(prediction)
        if value is not None and any(value == written_date(a) for a in ref["answers"]):
            return 1, value, "date_comma"
    if ref["dataset"] != "TabMWP":
        return int(strict), None, "unchanged_source"
    answer, reason = extract(prediction, truncated, unit=ref.get("unit"), question=ref.get("question", ""))
    extra = answer is not None and ns.grade(answer, truncated, ref)[0]
    return int(strict or extra), answer, reason


def grade(prediction, truncated, ref):
    """Same scoring rule for any split. Only evaluation code may call this."""
    strict = ns.grade(prediction, truncated, ref)[0]
    return _score(prediction, truncated, ref, strict)[0]


def repeated_quantity(prediction, truncated, *, unit, question):
    """Supplementary extraction from training error analysis. Does not consult the target."""
    if truncated or not prediction.strip():
        return None
    lines = [ns.clean(s) for s in prediction.splitlines() if s.strip()]
    unit, prompt = ns.clean(unit or ""), ns.clean(question)
    first = quantity(lines[0], unit)
    if len(lines) < 2 or first is None:
        return None
    body = "\n".join(lines[1:])
    last = re.split(r"(?<=[.!?])\s+", lines[-1])[-1]
    if re.search(r"\b(estimat\w*|possible|approx\w*|cents?|different answer|roughly|uncertain)\b", body):
        return None
    if not unit and re.search(r"\brange\b", prompt):
        # Require the stated extrema, their exact subtraction and a final restatement.
        expr = re.fullmatch(r"(\d+) [−-] (\d+) = (\d+)", lines[-2])
        if (not expr or not re.fullmatch(r"the range is \d+", lines[-1])
                or int(expr[1])-int(expr[2]) != int(expr[3]) or int(expr[3]) != first
                or quantity(last, unit) != first):
            return None
        previous = "\n".join(lines[1:-2])
        extrema = re.findall(r"the (greatest|least) number is (\d+)\b", previous)
        if (extrema != [("greatest", expr[1]), ("least", expr[2])]
                or re.findall(r"\d+", previous) != [expr[1], expr[2]]
                or re.search(r"\brange is\b", previous) or UNSAFE.search(previous)):
            return None
        return str(first)
    if unit not in ("kg", "$"):
        return None
    # Distinguish years naming table columns from quantities. The final year must
    # match the prompt. A pair of year labels can occur in preceding sentences.
    years = re.findall(r"\b(?:19|20)\d\d\b", last)
    if any(not re.search(rf"\b{year}\b", prompt) for year in years):
        return None
    if unit == "kg":
        match = re.fullmatch(
            rf"(?:[^\n$]+(?:consumed|was|:)\s+)?({AMOUNT}) (?:kg|kilograms?)(?: of [a-z ]+ per capita)?",
            last)
        def columns(m):
            if any(re.search(rf"\b{year}\b", prompt) for year in m.groups()):
                return "in both years"
            return m[0]
        body = re.sub(r"\bin ((?:19|20)\d\d) and ((?:19|20)\d\d)\b", columns, body)
    else:
        per = " per cwt" if "per cwt" in prompt else ""
        match = re.fullmatch(
            rf"[^\d$]+(?:cost|is|:)\s+\$\s*({AMOUNT}){per}(?: in \d{{4}})?", last)
    if match and quantity(match[1], unit) == first and consistent(body, first, unit, prompt):
        return str(first)
    return None


def load(shards, base=ns.BASE, *, audit=None, split="train"):
    """Keep 'correct' untouched, add 'formatted' in the same verified pass."""
    def annotate(row, raw, ref):
        row["uid"] = ref["uid"]
        for label in ns.LABELS:
            out, lane = row["results"][label], raw["results"][label]
            text, cut = lane["prediction"], lane["truncated"]
            score, answer, reason = _score(text, cut, ref, out["correct"])
            out["formatted"] = score
            out["extended"] = score
            if not score and ref["dataset"] == "TabMWP":
                extra = repeated_quantity(text, cut, unit=ref.get("unit"), question=ref["question"])
                if extra is not None:
                    out["extended"] = int(ns.grade(extra, cut, ref)[0])
            if audit is not None and (score != out["correct"] or (
                    ref["dataset"] == "TabMWP" and (cut or reason != "standalone"))):
                audit.append(dict(uid=ref["uid"], lane=label, question=ref["question"],
                                  reference=ref["reference"], unit=ref.get("unit"), prediction=text,
                                  truncated=cut, candidate=answer, reason=reason, strict=out["correct"],
                                  first_line=out["table_first_line"], formatted=score, extended=out["extended"]))

    return ns.load(shards, base, split=split, annotate=annotate)


def report(rows, evidence, audit):
    vectors = [dict(uid=r["uid"], image=r["image"], dataset=r["dataset"],
                    **{k: [r["results"][l][field] for l in ns.LABELS]
                       for k, field in (("strict", "correct"), ("formatted", "formatted"),
                                        ("extended", "extended"), ("first_line", "table_first_line"),
                                        ("truncated", "truncated"))})
               for r in rows]
    corrected = [dict(r, results={l: dict(v, correct=v["formatted"]) for l, v in r["results"].items()})
                 for r in rows]
    extended = [dict(r, results={l: dict(v, correct=v["extended"]) for l, v in r["results"].items()})
                for r in rows]
    return dict(
        protocol=dict(labels=ns.LABELS, manifest_sha256=ns.MANIFEST_SHA,
                      scope="Natural training only. Format rule developed on train-01 and train-02.",
                      strict="Unchanged natural_score.grade on the full response.",
                      formatted="Strict plus optional comma after day in full Month D YYYY DocVQA dates, "
                                "and TabMWP explicit numeric claim with optional declared unit. "
                                "For multiline require matching concluding claim, no ambiguous amounts "
                                "other than repeated question context. Truncations/empty always zero.",
                      extended="Extra sensitivity developed after all six training shards. Also allow "
                               "confirmed kilogram, unit price and currency restatements and verified "
                               "range subtraction. The primary formatted score remains unchanged.",
                      first_line="Post-hoc sensitivity only. Never a training label.",
                      sensitivity="Original within-source diagnostics, independent of format repair."),
        evidence=evidence, records=vectors,
        changed_questions=sum(r["strict"] != r["formatted"] for r in vectors),
        changed_lanes=sum(v["formatted"] != v["correct"] for r in rows for v in r["results"].values()),
        extra_lanes=sum(v["formatted"] != v["extended"] for r in rows for v in r["results"].values()),
        first_line_disallowed=sum(v["table_first_line"] > v["formatted"]
                                  for r in rows for v in r["results"].values()),
        audit_reasons=dict(Counter(r["reason"] for r in audit)),
        strict=ns.summarize(rows), formatted=ns.summarize(corrected), extended=ns.summarize(extended),
        table_strict=ns.summarize([r for r in rows if r["dataset"] == "TabMWP"]),
        table_formatted=ns.summarize([r for r in corrected if r["dataset"] == "TabMWP"]))


def main(shards):
    audit = []
    rows, evidence = load(shards, audit=audit)
    result = report(rows, evidence, audit)
    suffix = "-".join(f"{s:02d}" for s in shards)+".json"
    atomic_json(ns.BASE/"local"/("format_"+suffix), dict(evidence=evidence, lanes=audit))
    atomic_json(ns.OUT/("natural_format_"+suffix), result)
    for name in ("strict", "formatted", "extended", "table_strict", "table_formatted"):
        print(name, [v["correct"] for v in result[name]["fixed"].values()])
    print("changed", result["changed_questions"], "questions,", result["changed_lanes"],
          "lanes. First line rejected", result["first_line_disallowed"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards", nargs="+", type=int, choices=range(1, 7), default=list(range(1, 7)))
    main(parser.parse_args().shards)
