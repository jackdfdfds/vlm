"""Only synthetic inputs. Do not open any benchmark files."""
import unittest
from unittest.mock import patch

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from experiments.ch4 import diagnose_features as df


class TestDiagnoseFeatures(unittest.TestCase):
    def test_signed_cost_and_zero_increments(self):
        y = np.array([[0, 1], [1, 1], [0, 0], [1, 0]], dtype=np.uint8)
        k = np.array([[3, 5], [1, 3], [2, 4], [4, 4]])
        change, dk, g = df.contrast(y, k, 0, 1)
        np.testing.assert_array_equal(change, [1, 0, 0, -1])
        np.testing.assert_array_equal(dk, [2, 2, 2, 0])
        np.testing.assert_allclose(g, [.5, 0, 0, np.nan])
        row = df.gain(y, k, 0, 1)
        self.assertEqual(row["transitions"], {"01": 1, "10": 1, "11": 1, "00": 1})
        self.assertEqual(row["zero_cost_net"], -1)
        self.assertAlmostEqual(row["pooled_gain_per_k"], 1/6)
        self.assertIsNone(df.gain(y, np.ones_like(k), 0, 1)["mean_gain_per_k"])
        with self.assertRaises(ValueError):
            df.contrast(y, k, 1, 0)

    def test_adjustment_and_undefined_ranks(self):
        src = np.repeat(np.arange(2), 4)
        x = np.array([1, 3, 4, 6, 5, 7, 8, 9])
        y = np.array([1, 1, 2, 2, 0, 0, 0, np.nan])
        adjusted = df.association(x, y, src, x)
        self.assertIsNone(adjusted["source_length"])
        self.assertEqual(adjusted["n"], 7)
        self.assertLess(adjusted["raw"], 0)
        self.assertGreater(adjusted["within_source"], 0)
        self.assertIsNone(df.association(src.astype(float), y, src, x)["within_source"])

    def test_jaccard_and_boundary_ties(self):
        s = np.tile([.5, .5, .2, .2], (4, 1))
        first, ties = df.masks(s, 1)
        self.assertEqual(ties, 4)
        self.assertTrue(first[:, 0].all())
        other = s[:, [2, 1, 0, 3]]
        stats, overlap, disagreement = df.page_sets([s, other], [2, 2], np.array([[0, 1]]))
        np.testing.assert_allclose(disagreement, [0, 0])
        self.assertAlmostEqual(overlap[0], 1/3)
        self.assertEqual(stats["boundary_ties"], 0)
        self.assertEqual(df.masks(s, 4)[1], 0)
        with self.assertRaises(ValueError):
            df.masks(s, 0)

    def test_paired_stratified_bootstrap(self):
        d = dict(source=np.array([1, 1, 1, 1, 4, 4]), image=np.array([1, 1, 2, 2, 3, 4]))
        w = df.image_draws(d, 25)
        np.testing.assert_array_equal(w[:, 0], w[:, 1])
        np.testing.assert_array_equal(w[:, :4].sum(1), 4)
        np.testing.assert_array_equal(w[:, 4:].sum(1), 2)
        with self.assertRaises(ValueError):
            df.image_draws(dict(d, image=np.array([1, 1, 2, 2, 1, 4])))

    def test_weighted_ap_and_auc_match_explicit_resampling(self):
        y = np.array([0, 1, 1, 0, 0, 1], bool)
        score = np.array([.5, .1, .5, .1, .1, .8])
        draws = np.array([[1, 2, 0, 1, 2, 0], [1, 1, 1, 1, 1, 1],
                          [0, 0, 3, 0, 0, 3], [0, 1, 0, 1, 1, 3]])
        point = df.drawn_metrics(y, score, draws)
        explicit = [(np.repeat(y, w), np.repeat(score, w)) for w in draws]
        for key, metric in (("pr_auc", average_precision_score), ("roc_auc", roc_auc_score)):
            np.testing.assert_allclose(point[key], [metric(u, v) for u, v in explicit if u.min() != u.max()])
        np.testing.assert_allclose(point["brier"], [np.square(u-v).mean() for u, v in explicit])
        for row in df.paired_probe(y, score, score, draws).values():
            self.assertEqual(row["ci95"], [0., 0.])

    def test_no_probability_loss_for_signed_or_conditional_gap(self):
        d = dict(source=np.array([0, 0, 0, 0]), image=np.array([1, 1, 2, 2]))
        score = np.array([.2, .2, -.3, -.5])
        row = df.classification(np.array([0, 1, 1, 0]), score, d, False)
        self.assertIsNone(row["brier"])
        self.assertEqual(row["within_image"], dict(eligible=2, auc=.75))
        with self.assertRaises(ValueError):
            df.classification(np.array([0, 1, 1, 0]), score, d, True)

    def test_reject_unapproved_partition_before_reading(self):
        with patch.object(df.ub, "inputs", side_effect=AssertionError):
            with self.assertRaises(ValueError):
                df.load("excluded", {})
            with self.assertRaises(ValueError):
                df.read_scores("excluded", [], [], [])


if __name__ == "__main__":
    unittest.main()
