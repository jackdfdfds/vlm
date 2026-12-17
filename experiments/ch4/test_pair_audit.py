"""Synthetic checks for fixed-cost swaps between questions sharing an image."""
import json
import unittest
from unittest.mock import Mock, patch

import numpy as np

from experiments.ch4 import pair_audit as pa


def sample():
    questions = ["Copy the five times.", "Who?", "What color?", "Which animal?",
                 "Name?", "Give all prices."]
    source = np.repeat(["A", "A", "B"], 2)
    visual = np.repeat([100, 108, 116], 2)
    k = np.repeat([[2, 5, 8, 12, 23], [2, 6, 8, 14, 25], [2, 6, 9, 15, 27]], 2, axis=0)
    # Pair 1 benefits twice by selecting the first question. The second
    # question goes from correct to incorrect when promoted. Pair 2 ties.
    y = np.zeros((6, 5), dtype=bool)
    y[:, 1] = [0, 1, 1, 0, 0, 0]
    y[:, 3] = [1, 0, 1, 0, 0, 1]
    y[:, 4] = True
    pred = np.zeros((5, 6, 4))
    # Rank the expected improvement, even when P(high) alone favors question 2.
    pred[:, :2, 1] = [0., .8]
    pred[:, :2, 3] = [.3, .9]
    pred[:3, 4, 3] = 1.
    pred[3, 5, 3] = 1.
    return questions, source, visual, k, y, dict(lr_early=pred, lr_length=np.zeros_like(pred))


class PairAuditTest(unittest.TestCase):
    def test_unmatched_fallback(self):
        questions, source, _, k, y, _ = sample()
        records = [dict(results={l: dict(live_visual_kv_mb=float(j+1), differs_from_full=j < 4)
                                 for j, l in enumerate(pa.TIERS)}) for _ in questions]
        result = pa.fallback(questions, source, k, y, records)
        self.assertEqual(result["triggers"], {"A": 1, "B": 1})
        m = result["methods"]["hint_20"]
        self.assertEqual((m["total_k"], m["correct"], m["different_from_full"]), (73, 4, 4))
        self.assertEqual(result["methods"]["all_pages"]["total_k"], 150)

    def test_explicit_hints_only(self):
        for q in ("Copy the five times.", "Copy the six prices.", "Write down both values.",
                  "give 6 entries", "Transcribe all rows.", "List the names.",
                  "Top-to-bottom", "In reading order", "LEFT to  RIGHT", "comma-separated"):
            self.assertTrue(pa.multi_hint(q), q)
        for q in ("How many?", "Copy only its name.", "List price?", "What is it in order to win?",
                  "Which stop is immediately above X?", "Give the price of item five."):
            self.assertFalse(pa.multi_hint(q), q)

    def test_reversal_tied_seeds_and_budget(self):
        points = pa.analyze(*sample())
        json.dumps(points, allow_nan=False)
        p = points["R20_to_R50"]
        self.assertEqual((p["total_k"], p["peak_k"]), (58, 15))
        self.assertEqual(p["informative_pairs"], 2)
        self.assertEqual(p["informative_by_source"], {"A": 1, "B": 1})
        m = p["methods"]
        self.assertEqual(m["oracle"]["correct"], 4)
        self.assertEqual(m["multi_copy"]["correct"], 4)
        for name in ("random", "image_length", "lr_length"):
            self.assertEqual(m[name]["correct"], 2.5)
            self.assertEqual(m[name]["pair_accuracy"], .5)
            self.assertEqual(m[name]["ties"], 3)
        head = m["lr_early"]
        self.assertEqual(head["per_seed"], [3., 3., 3., 4., 3.5])
        self.assertAlmostEqual(head["correct"], 3.3)
        self.assertAlmostEqual(head["pair_accuracy"], .65)
        self.assertAlmostEqual(head["vs_random"]["delta_correct"], .8)
        self.assertAlmostEqual(head["vs_random"]["delta_pp"], 100*.8/6)
        self.assertEqual(head["by_source"]["A"]["correct"], 3)
        self.assertAlmostEqual(head["by_source"]["B"]["correct"], .3)
        self.assertAlmostEqual(head["by_source"]["B"]["vs_random"]["delta_pp"], -10.)
        self.assertEqual(m["image_length"]["vs_random"]["ci_pp"], [0., 0.])
        self.assertIsNone(points["R083_to_R30"]["methods"]["lr_early"]["pair_accuracy"])
        full = points["R50_to_all_pages"]
        self.assertEqual(set(full["methods"]), {"question_budget", "multi_copy", "random",
                                                "image_length", "chars", "oracle"})
        self.assertEqual(full["total_k"], 116)
        self.assertEqual(full["methods"]["oracle"]["correct"], 6)

    def test_swap_order_invariant_and_large_payload(self):
        questions, source, visual, k, y, pred = sample()
        k = k.astype(np.int32)*1000
        original = pa.analyze(questions, source, visual, k, y, pred)
        swap = np.arange(len(questions)) ^ 1
        flipped = pa.analyze([questions[i] for i in swap], source, visual, k, y[swap],
                             {key: v[:, swap] for key, v in pred.items()})
        self.assertEqual(original, flipped)
        self.assertAlmostEqual(original["R50_to_all_pages"]["mean_pcie_mib"],
                               116000*212992/6/2**20)

    def test_reject_corrupt_pairs_predictions_or_scores(self):
        for field in (1, 2, 3):
            args = sample()
            args[field][1] = args[field][-1]
            with self.assertRaisesRegex(ValueError, "geometry"):
                pa.analyze(*args)
        args = sample()
        args[-1]["lr_early"][0, 0, 1] = np.nan
        with self.assertRaisesRegex(ValueError, "probabilities"):
            pa.analyze(*args)
        report = Mock()
        report.read_bytes.return_value = b'{"evidence":{},"records":[],"k":[],"y":[]}'
        with patch.object(pa, "REPORT", report), patch.object(pa, "read_inputs", return_value=[]):
            with self.assertRaisesRegex(ValueError, "scores"):
                pa.run()


if __name__ == "__main__":
    unittest.main()
