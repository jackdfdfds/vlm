"""Synthetic checks of the paired allocation estimand and label-free policy."""
import unittest
import numpy as np

from experiments.ch4 import directory_report as d


class DirectoryReportTest(unittest.TestCase):
    def test_entropy_is_conditional_per_head(self):
        a = np.zeros((4, 8, 8))
        a[0, 0, :] = .01
        a[2, 4, 3] = .9
        f = d.descriptors(a, 2)
        self.assertEqual(f["omitted_heads"], 30)
        self.assertAlmostEqual(f["entropy"], .5)
        self.assertAlmostEqual(f["tail"], .375)
        self.assertAlmostEqual(f["mass"], .98/32)
        for invalid in (a*0, a*2, a*np.nan, a[:, 1:], -a):
            with self.assertRaises(ValueError):
                d.descriptors(invalid, 2)

    def test_leave_image_out_ranks_and_guards(self):
        np.testing.assert_allclose(d.percentiles([3, 4, 4, 1]), [.5, .75, .75, 0])
        np.testing.assert_allclose(d.percentiles([3, 4, 4, 1])[:1],
                                   d.percentiles([3, 0, 4, 1])[:1])
        np.testing.assert_array_equal(d.choices([0, 1, 2, 3], [.9, .01, .01, .01]), [1, 0, 2, 2])
        np.testing.assert_array_equal(d.choices([0, 1, 2, 3], [.75, .25, 1., 1.]), [0, 1, 3, 3])
        with self.assertRaises(ValueError):
            d.percentiles([1, 2, 3])

    @staticmethod
    def rows():
        rows = []
        for i, hits in enumerate(("0011", "1000", "1111", "1111")):
            results = {k: dict(correct=hit=="1", tokens=3, added=4, truncated=False)
                       for k, hit in zip(d.TIERS, hits)}
            rows.append(dict(index=i, image_index=i//2, dataset="sample",
                             question_label=("R083", "R30", "R20", "R20")[i],
                             k_by_label=dict(zip(d.TIERS, [2, 4, 6, 8])), results=results))
        return rows

    def test_matching_costs_and_expected_tie(self):
        rows = self.rows()
        x = np.array([1., 0., .1, .2])
        stats = d.paired(rows, {"text": -x, "entropy": x, "tie": x*0}, d._draws(rows),
                         text_budgets=True)
        self.assertEqual(stats["k_sum_mean"], 16)
        self.assertEqual(stats["sensitive_images"], 1)
        for key, hits in [("text", 2), ("entropy", 4), ("tie", 3), ("random", 3)]:
            self.assertEqual(stats["strategies"][key]["expected_correct"], hits)
        self.assertEqual(stats["strategies"]["entropy"]["vs_text"]["delta_pp"], 50)
        rows[0]["k_by_label"]["R30"] = 8
        with self.assertRaises(ValueError):
            d.paired(rows, {"text": x}, d._draws(rows))

    def test_six_budget_pairs_use_one_cluster_per_image(self):
        rows = self.rows()
        x = [dict(entropy=v, tail=v) for v in (1., .2, .3, .4)]
        generic = [dict(entropy=v) for v in (.1, .5)]
        out = d.evaluate(rows, x, generic)
        pairs = out["six_pairs"]
        self.assertEqual(len(pairs["by_pair"]), 6)
        self.assertEqual(pairs["images"], 2)
        self.assertEqual(pairs["k_sum_mean"], 20)
        self.assertEqual(pairs["strategies"]["image_control"]["expected_correct"],
                         pairs["strategies"]["random"]["expected_correct"])
        self.assertEqual(out["prediction"]["scores"]["entropy"]["auc"], 1.)
        self.assertEqual(out["prediction"]["scores"]["text"]["within_pair"], 0.)
        self.assertEqual(out["prediction"]["scores"]["image_control"]["within_pair"], .5)
        self.assertIsNone(d._auc(np.arange(4), np.ones(4, dtype=bool)))
        text = out["single_question"]["text"]
        self.assertEqual((text["correct"], text["k_decode_inputs"]), (2, 32))
        self.assertEqual(out["same_text_budget"]["strategies"]["text"]["expected_correct"], 2)
        swapped = []
        for i in range(0, len(rows), 2):
            swapped.extend([dict(rows[i+1], index=i), dict(rows[i], index=i+1)])
        other = d.evaluate(swapped, [x[i ^ 1] for i in range(4)], generic)
        self.assertEqual(out["six_pairs"], other["six_pairs"])
        self.assertEqual(out["prediction"], other["prediction"])


if __name__ == "__main__":
    unittest.main()
