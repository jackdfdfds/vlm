"""Synthetic CPU checks for the second, conservative set of train labels."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments.ch4 import natural_format as nf, natural_score as ns
from experiments.ch4.test_natural_score import mock_shard, question


def table(gold="42", **kw):
    return question("TabMWP", gold, **kw)


class FormatTest(unittest.TestCase):
    def test_complete_claims_and_units(self):
        for text, unit in (("42.00", None), ("Final answer: $ 42.", "$"),
                           ("The answer is 42 KG.", "kg"), ("42", "girls"),
                           ("42 people per square mile", "people per square mile")):
            self.assertEqual(nf.grade(text, False, table(unit=unit)), 1, text)
            self.assertEqual(nf.grade(text, True, table(unit=unit)), 0, text)
        for text, unit in (("42.01 kg", "kg"), ("42%", None), ("42 girls", None),
                           ("$42", "kg"), ("42 lb", "kg"), ("$42 kg", "$"),
                           ("$42", None), ("42%", "$"), ("-42", None),
                           ("The answer is 42 or 43.", None), ("  ", None)):
            self.assertEqual(nf.grade(text, False, table(unit=unit)), 0, text)

    def test_corroboration_does_not_consult_gold(self):
        text = " \n42.\nFirst find the row.\n\nThis number is $42.00. $42 was raised for parks."
        self.assertEqual(nf.extract(text, False, unit="$"), ("42", "corroborated"))
        self.assertEqual(nf.grade(text, False, table("42", unit="$")), 1)
        self.assertEqual(nf.grade(text, False, table("7", unit="$")), 0)
        self.assertFalse(ns.grade(text, False, table(unit="$"))[0])
        self.assertEqual(nf.grade(text, True, table(unit="$")), 0)
        self.assertEqual(nf.grade(text, False, table()), 0)
        self.assertEqual(nf.grade("42\nFinal answer: 42 kg", False, table(unit="kg")), 1)
        self.assertEqual(nf.grade("42\nFinal answer: 42 g", False, table(unit="kg")), 0)

    def test_first_line_alone_is_insufficient(self):
        for text in ("42.\nAlmost $42.", "42.\nThe balance is under $42.",
                     "42.\n$42 was a mistake.", "42.\nThe final amount is zero.\nThe answer is $42.",
                     "42.\n42 + 7 = 49\n$49 was raised.",
                     "42.\nThe answer is 7.\nThe answer is $42.",
                     "42.\nThe answer is 42 kg.\nThe answer is $42.",
                     "42.\nThe answer is seven.\nThe answer is $42.",
                     "7.\nThe answer is $42.", "42\nActually 7", "42\nActually 42",
                     "42\nThe answer is not $42.", "42\nThe answer is $42 or $7.",
                     "42\nFind the row.", "42\n$42 was raised. But it might be $7.",
                     "42\n$42 was raised. See the notes.",
                     "42\nThe price decreased from $84 to $42.",
                     "42.\n0.42\nThe answer is 42.", "42.\nThe answer is 42%."):
            self.assertEqual(nf.grade(text, False, table(unit="$")), 0, text)

    def test_context_numbers_must_belong_to_question(self):
        text = "42.\nRead the 2003 column.\nOne item cost $42 in 2003."
        ref = table(question="How much did one item cost in 2003?", unit="$")
        self.assertEqual(nf.grade(text, False, ref), 1)
        self.assertEqual(nf.grade(text.replace("2003", "2004"), False, ref), 0)
        ref = table(question="How many students found exactly 2 shells?")
        text = "42.\nFind the row for 2 shells. The number is 42.\n42 students found exactly2 shells."
        self.assertEqual(nf.grade(text, False, ref), 1)
        self.assertEqual(nf.grade(text.replace("exactly2", "exactly3"), False, ref), 0)
        self.assertEqual(nf.grade(text.replace("number is 42", "number is 2"), False, ref), 0)

    def test_unambiguous_doc_date(self):
        ref = question("DocVQA", "March 29 2017")
        self.assertEqual(nf.grade("March 29, 2017.", False, ref), 1)
        self.assertEqual(nf.grade("March 29, 2017.", True, ref), 0)
        for text in ("March 19, 2017", "March 29, 2018", "03/29/2017", "March 29, 2017\n2018"):
            self.assertEqual(nf.grade(text, False, ref), 0)
        self.assertIsNone(nf.written_date("February 29, 2017"))

    def test_repeated_value_and_unit(self):
        ref = table(unit="medals", question="How many medals did the team win in 2000?")
        self.assertEqual(nf.grade("42\nThe team won 42 medals in 2000.", False, ref), 1)
        for text in ("42\nThe team won 42 points in 2000.", "42\nThe team won 42 medals in 2012.",
                     "42\nThe team won 42 medals in 2000 but lost 42."):
            self.assertEqual(nf.grade(text, False, ref), 0)
        self.assertEqual(nf.grade("42\nSam donated $42 to charity.", False, table(unit="$")), 1)

    def test_other_sources_unchanged(self):
        for ds in ns.SOURCES[:-1]:
            ref = dict(question(ds), answers=["42"]*10)
            for text in ("42", "42\nThe answer is 42.", "42 kg", "Final Answer: 42"):
                self.assertEqual(nf.grade(text, False, ref), int(ns.grade(text, False, ref)[0]))

    def test_supplementary_grade_does_not_change_primary(self):
        q = "How much food was consumed per capita in 2001?"
        text = "4.\nIn 2001, people consumed 4 kilograms of food per capita."
        self.assertEqual(nf.grade(text, False, table("4", unit="kg", question=q)), 0)
        self.assertEqual(nf.repeated_quantity(text, False, question=q, unit="kg"), "4")
        for bad in (text.replace("2001", "2002"), text.replace("4 kilograms", "6 kilograms"),
                    text.replace("kilograms", "pounds"), text.replace("consumed", "never consumed"),
                    text.replace("4.\n", "4.\nWe measured 9 kilograms.\n")):
            self.assertIsNone(nf.repeated_quantity(bad, False, unit="kg", question=q))
        self.assertIsNone(nf.repeated_quantity(text, True, unit="kg", question=q))
        money = "6.\nPotatoes cost $6 per cwt in 2003."
        for question, expected in (("Per cwt, how much in 2003?", "6"), ("Price in 2003?", None)):
            self.assertEqual(nf.repeated_quantity(money, False, unit="$", question=question), expected)
        self.assertIsNone(nf.repeated_quantity("6.\nThe toll is $12.", False, unit="$", question=""))
        for unit, value in (("$", "My estimate is $4."), ("$", "One possible answer is $4."),
                            ("kg", "The estimated amount was 4 kilograms."),
                            ("kg", "Look in 2002 and 2003.\nThe amount was 4 kg.")):
            self.assertIsNone(nf.repeated_quantity("4.\n"+value, False, question=q, unit=unit))

    def test_range_needs_a_consistent_equation(self):
        text = ("2.\nThe greatest number is 9.\nThe least number is 7.\n"
                "9 − 7 = 2\nThe range is 2.")
        def check(t):
            return nf.repeated_quantity(t, False, unit=None, question="What is the range?")
        self.assertEqual(check(text), "2")
        self.assertIsNone(nf.repeated_quantity(text, False, unit=None, question="How many oranges?"))
        for bad in (text.replace("9", "8"), text.replace("9 −", "8 −"), text.replace("is 7", "is 1"),
                    text.replace("is 2", "is 7"), text.replace("= 2", "= 9"), text.replace("2.\n", "6.\n")):
            self.assertIsNone(check(bad))

    def test_verified_replay_and_private_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sig = mock_shard(root)
            path = root/"run/train-01/099.json"
            obs = json.loads(path.read_bytes())
            obs["results"]["R20"]["prediction"] = "42.\nsecret explanation\nThe answer is 42."
            obs["results"]["F"]["prediction"] = "42.\nThe answer is 7."
            path.write_bytes(json.dumps(obs).encode())
            with np.load(path.with_suffix(".npz")) as f:
                data = dict(f)
            data["raw_sha"] = ns.digest(path.read_bytes())
            np.savez_compressed(path.with_suffix(".npz"), **data)
            with patch.object(ns, "OUT", root), patch.object(ns, "MANIFEST_SHA", sig):
                audit = []
                rows, evidence = nf.load([1], root, audit=audit)
                report = nf.report(rows, evidence, audit)
                self.assertEqual(report["changed_questions"], 1)
                self.assertEqual(report["changed_lanes"], 1)
                self.assertEqual(report["first_line_disallowed"], 1)
                self.assertIn("secret explanation", json.dumps(audit))
                self.assertNotIn("secret", json.dumps(report))
                last = report["records"][-1]
                self.assertEqual(last["uid"], "train-01-099")
                self.assertEqual(last["strict"], [1, 0, 1, 1, 1, 1, 0])
                self.assertEqual(last["first_line"], [1, 1, 1, 1, 1, 1, 1])
                self.assertEqual(last["formatted"], [1, 1, 1, 1, 1, 1, 0])
                self.assertEqual(rows[-1]["results"]["R20"]["correct"], 0)
                path.write_bytes(path.read_bytes()+b"\n")
                with self.assertRaisesRegex(ValueError, "feature archive"):
                    nf.load([1], root)
                (root/"local/train.jsonl").write_bytes(b"")
                with self.assertRaises(ValueError):
                    nf.load([1], root)


if __name__ == "__main__":
    unittest.main()
