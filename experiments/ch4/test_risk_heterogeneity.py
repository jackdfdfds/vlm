"""Synthetic whole-image designs for E4. No experiment files needed."""
import unittest

import numpy as np

from experiments.ch4 import risk_heterogeneity as e4


class TestHeterogeneity(unittest.TestCase):
    def setUp(self):
        images = np.r_[np.repeat(np.arange(120), 2), np.arange(120, 180)]
        self.d = dict(image=images, source=np.repeat(np.arange(5), 60), visual=100+5*images)

    def test_fixed_ratio_quotas_nested_across_conditions(self):
        for seed in e4.r.SEEDS:
            old_tables, old_others = set(), set(range(240))
            for name, pct in e4.RATIOS.items():
                batches = e4.scenarios(self.d, name, seed)
                ids = e4.e3.verify_layout(self.d["image"], batches, 60)
                self.assertEqual(list(map(len, batches)), [20]*3)
                source = self.d["source"][ids]
                counts = np.bincount(source, minlength=5)
                self.assertLessEqual(np.ptp(counts[:4]), 2)
                by_batch = (source.reshape(3, 20) == 4).sum(axis=1)
                if pct == 75:
                    self.assertEqual(set(by_batch), {14, 16})
                    self.assertEqual(counts[4], 44+2*(e4.r.SEEDS.index(seed) % 2))
                else:
                    np.testing.assert_array_equal(by_batch, pct//5)
                tables, others = set(ids[source == 4]), set(ids[source != 4])
                self.assertTrue(tables.issuperset(old_tables) and others.issubset(old_others))
                old_tables, old_others = tables, others

    def test_full_layouts_controls_and_reproducibility(self):
        for name in e4.FULL:
            batches = e4.scenarios(self.d, name, 42)
            again = e4.scenarios(self.d, name, 42)
            ids = e4.e3.verify_layout(self.d["image"], batches, 300)
            np.testing.assert_array_equal(ids, np.concatenate(again))
            self.assertEqual(len(batches), 15)
            for g in batches:
                c = np.bincount(self.d["source"][g], minlength=5)
                if name == "natural":
                    self.assertIn(len(g), (19, 20, 21))
                    continue
                self.assertEqual(len(g), 20)
                if name == "both":
                    np.testing.assert_array_equal(c, 4)
                elif name == "task":
                    self.assertGreaterEqual(np.count_nonzero(c), 2)
                else:
                    self.assertEqual(c.max(), 20)
                if name in ("both", "length"):
                    # Synthetic lengths are increasing within source.
                    self.assertEqual(int(((g % 60) < 30).sum()), 10)

    def test_missing_image_duplicate_and_split_rejected(self):
        images = self.d["image"]
        for ids in (([0], [1]), ([0, 1], [0, 1]), ([0, 2],), ([0, 1], []), ([-1, 0],)):
            with self.assertRaises(ValueError):
                e4.e3.verify_layout(images, list(map(np.array, ids)), sum(map(len, ids)))
        with self.assertRaises(ValueError):
            e4.pools(np.roll(images, 1), self.d["source"], 42)

    def test_all_lengths_tied_and_entropy_scale(self):
        self.d["visual"][:] = 500
        batches = e4.scenarios(self.d, "task", 42)
        self.assertTrue(all(len(set(self.d["source"][g])) >= 2 for g in batches))
        d = dict(**self.d, task=self.d["source"], k=np.tile([2, 3, 5, 8], (300, 1)))
        for name, expected in (("both", 1), ("homogeneous", 0)):
            row = e4.e3.diversity(d, 1, [e4.scenarios(self.d, name, 42)])
            self.assertAlmostEqual(row["source_entropy"], expected)
            self.assertEqual(row["visual_cv"], 0.)
            self.assertEqual(row["cost_cv"], 0.)


if __name__ == "__main__":
    unittest.main()
