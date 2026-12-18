"""CPU-only validation of matched TabMWP prompt/cap scoring."""
from copy import deepcopy
import json
import unittest

import numpy as np

from experiments.ch4 import directory_limits_report as report


def reference(i):
    return dict(uid=f"train-01-{i:03d}", image_sha256=f"img{i}", type="lookup", operation="frequency",
                reference="42", unit=None, question="private question", dataset="TabMWP")


def lane(value, length, cap):
    return dict(tokens=list(range(min(length, cap))), prediction=value, truncated=length >= cap,
                generated_tokens=min(length+1, cap), k=3, pcie_bytes=100, live_visual_kv_mb=2.5)


def example(i):
    ref = reference(i)
    # Legacy: one truncated answer resolved at 128 and one complete wrong answer.
    # The latter becomes correct at fixed cost with the numeric prompt.
    row = dict(uid=ref["uid"], image_sha256=ref["image_sha256"], results={})
    for p in report.PROTOCOLS:
        rows = row["results"][p] = {}
        for cap in report.LIMITS:
            rows[cap] = {k: lane("42", 1, cap) for k in report.LABELS}
            if p == "legacy":
                rows[cap]["F"] = lane("42" if cap > 64 else "private prediction", 64, cap)
                rows[cap]["R20"] = lane("41", 1, cap)
                rows[cap]["R30"] = lane("42\nThe answer is 42.", 4, cap)
    baseline = dict(strict=[1, 0, 0, 1, 1, 1, 0], truncated=[0, 0, 0, 0, 0, 0, 1],
                    formatted=[1, 0, 1, 1, 1, 1, 0], extended=[1, 0, 1, 1, 1, 1, 0])
    return row, ref, baseline


class LimitsReportTest(unittest.TestCase):
    def test_signed_number_can_be_wrong(self):
        for value in ("-42", "−42", "+3.5"):
            self.assertEqual(report.grade(lane(value, 2, 64), reference(0))[:5], (0, 0, 0, 0, 1))
        for value in ("$42", "42 dollars", "42+1", "42\n42"):
            self.assertFalse(report.grade(lane(value, 3, 64), reference(0))[4])

    def test_consistent_reconstruction(self):
        row, _, _ = example(0)
        report.check_prefixes(row)
        for field, value in (("tokens", [1]*64), ("generated_tokens", 65),
                             ("truncated", False), ("pcie_bytes", 1), ("k", 4)):
            changed = deepcopy(row)
            changed["results"]["legacy"][64]["F"][field] = value
            with self.assertRaises(ValueError):
                report.check_prefixes(changed)
        row["results"]["number"][128]["F"]["prediction"] = "41"
        with self.assertRaises(ValueError):
            report.check_prefixes(row)
        del row["results"]["legacy"][256]["F"]
        with self.assertRaises(ValueError):
            report.check_prefixes(row)

    def test_previous_vectors_and_duplicate_images(self):
        row, ref, old = example(0)
        prior = {row["uid"]: old}
        report.join([row], [ref], prior)
        old["truncated"][-1] = 0
        with self.assertRaisesRegex(ValueError, "Previous"):
            report.join([row], [ref], prior)
        with self.assertRaisesRegex(ValueError, "repeated"):
            report.join([row, row], [ref, ref], prior)
        with self.assertRaisesRegex(ValueError, "identity"):
            report.join([dict(row, image_sha256="other")], [ref], prior)
        with self.assertRaises(ValueError):
            report.evaluate("holdout")

    def test_paired_delta_attribution_and_redaction(self):
        examples = [example(i) for i in range(4)]
        rows, refs, previous = zip(*examples)
        old = {row["uid"]: vector for row, vector in zip(rows, previous, strict=True)}
        cells = report.join(rows, refs, old)
        draws = report.resamples(refs)
        base, long, short = (cells[k] for k in ("legacy_64", "legacy_128", "number_64"))
        cutoff = report.compare_cells(base, long, draws)
        change = report.compare_cells(base, short, draws)
        self.assertEqual(cutoff["F"]["truncated"]["delta_pp"], -100.)
        self.assertEqual(cutoff["F"]["cut_to_correct"], 4)
        self.assertEqual(cutoff["F"]["completed_both_gain"], 0)
        self.assertEqual(change["R20"]["completed_both_gain"], 4)
        self.assertEqual(change["R20"]["formatted"]["image_ci_pp"], [100., 100.])
        self.assertEqual(change["R20"]["formatted"]["batch_ci_pp"], [100., 100.])
        data = report.summary(long, refs, draws)
        r30 = data["fixed"]["R30"]
        self.assertEqual(r30["format_recovered"], 4)
        self.assertEqual(r30["strict"], 0)
        self.assertEqual(r30["number_only"], 0)
        self.assertEqual(data["fixed"]["F"]["mean_tokens"], 65.)
        self.assertEqual(data["budget_effects"]["R20_to_F"]["both_numbers"], dict(n=4, gain=4, loss=0))
        self.assertEqual(data["varied_first_four"], 4)
        self.assertEqual(data["reversed_first_four"], 4)
        self.assertNotIn("private", json.dumps([data, cutoff, change], allow_nan=False))

    def test_mixed_batch_intervals(self):
        refs = [reference(i) for i in range(60)]
        for i in range(20, 58):
            refs[i]["dataset"] = "DocVQA"
        draws = report.resamples(refs)
        self.assertEqual(draws[2].tolist(), [20, 2])
        a = np.zeros(22)
        b = a.copy()
        b[-2:] = 1
        comp = report.contrast(a, b, draws)
        self.assertAlmostEqual(comp["delta_pp"], 100*2/22)
        self.assertEqual(comp["batch_ci_pp"], [0., 100.])
        self.assertLess(comp["image_ci_pp"][1], 100.)

    def test_unchanged_grading_rules(self):
        ref = dict(reference(0), unit="kg", question="What quantity in 2000?")
        for text, scores in (("42", (1, 1, 1)), ("42 kg", (0, 1, 1)),
                             ("42.\nThe amount was 42 kilograms.", (0, 0, 1)),
                             ("42.\nThe answer is 43.", (0, 0, 0)), ("", (0, 0, 0))):
            self.assertEqual(report.grade(lane(text, 10, 64), ref)[:3], scores)
            self.assertEqual(report.grade(lane(text, 64, 64), ref)[:5], (0, 0, 0, 1, 0))

    def test_exploratory_amounts(self):
        ref = dict(reference(0), unit="$", question="In May, how much more did A cost than B?")
        for body, status in (
                ("42.\nA cost $42 more than B.", "agree_correct"),
                ("42.\nIn May, $42 more was raised for animals.", "agree_correct"),
                ("1.\nIn May, $42 more was raised for animals.", "disagree"),
                ("41.\nThe difference is $41.", "agree_wrong"),
                ("42.\nA cost more than $42.", "unparsed_last"),
                ("42.\nA cost $42 more than $27.", "unparsed_last"),
                ("42.\nA cost $42 more or less.", "unparsed_last"),
                ("42.\nA cost $42 more cents.", "unparsed_last"),
                ("42.\nThe difference is 42 kg.", "unparsed_last"),
                ("42.\nA did not cost $42 more than B.", "unparsed_last"),
                ("42.\nA cost $42 more at the zoo.", "agree_correct"),
                ("42.\nThe answer is $42.", "agree_correct")):
            with self.subTest(body=body):
                self.assertEqual(report.endpoint_status(lane(body, 20, 64), ref), status)

    def test_exploratory_boundaries_and_operations(self):
        ref = dict(reference(0), question="What is the range of the numbers?")
        for body, status in (
                ("42", "single_correct"), ("41", "single_wrong"),
                ("", "unparsed_first"), ("Not sure.\nThe range is 42.", "unparsed_first"),
                ("The mean is 42.\nThe range is 42.", "unparsed_first"),
                ("42\nThe mean is 42.", "unparsed_last"),
                ("42\nThe greatest number is 42.", "unparsed_last"),
                ("42\nThe total is 42.", "unparsed_last"),
                ("42\n52 - 10 = 42", "unparsed_last"),
                ("42\nThe range is 41.", "disagree")):
            with self.subTest(body=body):
                self.assertEqual(report.endpoint_status(lane(body, 20, 64), ref), status)
        # Only the two explicit claims are tested. A wrong intermediate value
        # must still block strict, formatted and extended grades.
        reply = lane("42.\n78 - 21 = 57\nThe range is 42.", 20, 64)
        self.assertEqual(report.endpoint_status(reply, ref), "agree_correct")
        self.assertEqual(report.grade(reply, ref)[:3], (0, 0, 0))
        self.assertEqual(report.endpoint_status(dict(reply, truncated=True), ref), "truncated")

    def test_exploratory_context(self):
        ref = dict(reference(0), unit="kg", question="How much was consumed in 2001?")
        for sentence, status in (
                ("In 2001, Jane consumed 42 kilograms.", "agree_correct"),
                ("In 2002, Jane consumed 42 kilograms.", "unparsed_last"),
                ("In 2001, Jane consumed 42 pounds.", "unparsed_last"),
                ("The table ends in 2001.", "unparsed_last"),
                ("2001.", "unparsed_last")):
            with self.subTest(sentence=sentence):
                self.assertEqual(report.endpoint_status(lane("42.\n"+sentence, 20, 64), ref), status)

    def test_exploratory_counts_for_previously_truncated_lanes(self):
        rows, refs, previous = zip(*(example(i) for i in range(3)))
        old = {r["uid"]: v for r, v in zip(rows, previous, strict=True)}
        for cap in (128, 256):
            rows[0]["results"]["legacy"][cap]["F"]["prediction"] = "42.\n10 + 32 = 42\nThe answer is 42."
            rows[1]["results"]["legacy"][cap]["F"]["prediction"] = "41.\nThe answer is 42."
        cells = report.join(rows, refs, old)
        base = cells["legacy_64"]["truncated"]
        for name, cell in cells.items():
            subset = name in ("legacy_128", "legacy_256")
            counts = report.consistency(cell, base if subset else None)
            all_lanes = counts["all_lanes"]
            self.assertEqual(sum(all_lanes[k] for k in report.ENDINGS), 21)
            self.assertEqual(all_lanes["n"], 21)
            for k, value in all_lanes.items():
                self.assertEqual(sum(v[k] for v in counts["by_label"].values()), value)
            self.assertEqual("from_legacy_64_cuts" in counts, subset)
            if subset:
                selected = counts["from_legacy_64_cuts"]
                n = selected["all_lanes"]
                self.assertEqual(n, selected["by_label"]["F"])
                self.assertEqual(n["completed"], 3)
                self.assertEqual(n["single_correct"], 1)
                self.assertEqual(n["disagree"], 1)
                self.assertEqual(n["agree_correct"], 1)
                self.assertEqual(n["agree_correct_not_formatted"], 1)
                self.assertEqual(n["agree_correct_not_extended"], 1)
                self.assertEqual(selected["by_label"]["R20"]["n"], 0)


if __name__ == "__main__":
    unittest.main()
