"""CPU checks for the derived five-turn protocol. No model files needed."""
import unittest

import numpy as np

from experiments.ch4.dialogue import POLICIES, answerable, detail, questions, summarize


class TestDialogue(unittest.TestCase):
    def test_balance_survives_extension(self):
        for seed in (42, 123, 2026):
            allocation = [answerable(i, seed) for i in range(200)]
            for n in range(2, 201, 2):
                self.assertEqual(sum(allocation[:n]), n // 2)

    def test_data_questions(self):
        class Image:
            size = (200, 100)
        meta = dict(num_subplots=9, subplot_row=3, subplot_col=3,
                    descriptive_q1=1, descriptive_a1="Not Applicable",
                    descriptive_q2=2, descriptive_a2="x axis")
        record = dict(question="Which series?", answer="C")
        yes = questions(record, meta, Image(), True)
        no = questions(record, meta, Image(), False)
        self.assertEqual([t[1] for t in yes], ["Wide", "C", "9", "x axis", "Odd"])
        self.assertEqual(yes[:4], no[:4])
        self.assertEqual(no[-1][1], "Unknown")
        self.assertIn("row 3, column 3", yes[3][0])

    def test_fallback_is_measurable(self):
        image = np.zeros((10, 20, 3), dtype=np.uint8)
        self.assertEqual(detail(dict(num_subplots=1), image)[1], "No")
        image[0, 0, 0] = 50
        self.assertEqual(detail(dict(num_subplots=1), image)[1], "Yes")

    def test_refusal_denominators(self):
        def make_session(available):
            turns = []
            for t in range(5):
                row = dict(correct=t == 1 or t == 4 and not available,
                           refused=t == 4, eos=t != 3, refresh_steps=[])
                turns.append(dict(results={m: row for m in POLICIES}))
            return dict(turns=turns, answerable=available)

        stats = summarize([make_session(True), make_session(False)])["methods"]["F"]
        self.assertEqual(stats["correct_refusal"], 1.)
        self.assertEqual(stats["false_refusal"], 1.)
        self.assertEqual(stats["answerable_correct"], 0.)
        self.assertEqual(stats["mean_t2_4"], 1/3)
        self.assertEqual(stats["truncated_by_turn"], [0, 0, 0, 2, 0])
        with self.assertRaises(ValueError):
            summarize([make_session(False)])
