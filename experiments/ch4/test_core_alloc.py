"""Generated small instances only. No access to study inputs or test splits."""
import itertools
import unittest
from unittest.mock import patch

import numpy as np

from experiments.ch4 import budget_dp, core_alloc as ca, core_bench as cb


HEURISTICS = ("A3", "A4", "A5")


class TestAllocation(unittest.TestCase):
    def test_crosses_negative_intermediate_and_skips_nonpositive_upgrades(self):
        k = np.array([[1, 2, 3, 4], [1, 2, 3, 4]])
        v = np.array([[.4, .1, .2, .9], [.8, .2, .7, .7]])
        for name in HEURISTICS:
            np.testing.assert_array_equal(ca.solve(name, k, v, 5, 4), [3, 0])
            np.testing.assert_array_equal(ca.solve(name, k, v, 8, 4, False), [3, 0])
            np.testing.assert_array_equal(ca.solve(name, k, v, 8, 4), [3, 3])

    def test_gain_and_density_priorities_differ(self):
        k = np.array([[1, 4, 8, 9], [1, 2, 3, 8]])
        v = np.array([[0, .7, .9, 1], [0, .5, .6, 1]])
        np.testing.assert_array_equal(ca.solve("A3", k, v, 5, 4, False), [1, 0])
        # A4 first picks the cheap one-page move, then refreshes the second row.
        np.testing.assert_array_equal(ca.solve("A4", k, v, 5, 4, False), [0, 2])
        np.testing.assert_array_equal(ca.solve("A4", k, v, 5, 4), [1, 0])

    def test_repair_never_calls_value_dp_and_can_be_suboptimal(self):
        k = np.array([[1, 3, 8, 9], [1, 2, 8, 9], [1, 2, 8, 9]])
        v = np.array([[0, .8, 1, 1], [0, .6, 1, 1], [0, .6, 1, 1]])
        with patch.object(budget_dp, "optimize", side_effect=AssertionError):
            for name in HEURISTICS:
                z = ca.solve(name, k, v, 5, 3)
                self.assertEqual(k[np.arange(3), z].sum(), 5)
            np.testing.assert_array_equal(ca.solve("A3", k, v, 5, 3), [1, 0, 0])
            np.testing.assert_array_equal(ca.solve("A4", k, v, 5, 3), [0, 1, 1])
            np.testing.assert_array_equal(ca.solve("A5", k, v, 5, 3), [0, 1, 1])

    def test_duplicate_cost_and_tie_order(self):
        k = np.array([[4, 1, 1, 1]])
        v = np.array([[1, .4, .8, .8]])
        for name in HEURISTICS:
            np.testing.assert_array_equal(ca.solve(name, k, v, 1, 2), [2])

    def test_exhaustive_feasibility_and_objective_bound(self):
        gen = np.random.default_rng(731)
        for _ in range(12):
            k = gen.integers(0, 9, (4, 4))
            v = gen.random((4, 4))
            peak = max(int(k.min(1).max()), 5)
            opt = {}
            for lanes in itertools.product(range(4), repeat=4):
                ids = np.arange(4), list(lanes)
                if k[ids].max() <= peak:
                    cost = int(k[ids].sum())
                    opt[cost] = max(opt.get(cost, 0.), v[ids].sum())
            for total in range(min(opt), max(opt)+2):
                for name in HEURISTICS:
                    z = ca.solve(name, k, v, total, peak, exact=False)
                    k_sel = k[np.arange(4), z]
                    self.assertLessEqual(k_sel.max(), peak)
                    self.assertLessEqual(k_sel.sum(), total)
                    if total not in opt:
                        with self.assertRaises(ValueError):
                            ca.solve(name, k, v, total, peak)
                        continue
                    z = ca.solve(name, k, v, total, peak)
                    k_sel = k[np.arange(4), z]
                    self.assertEqual(k_sel.sum(), total)
                    self.assertLessEqual(k_sel.max(), peak)
                    self.assertLessEqual(v[np.arange(4), z].sum(), opt[total] + 1e-10)

    def test_invalid_requests(self):
        k = np.arange(4)[None, :]
        with self.assertRaises(ValueError):
            ca.solve("oracle", k, k, 0, 1)
        for name in HEURISTICS:
            for v in (k[0], k[:, :2], [[1, 2, 3, np.nan]]):
                with self.assertRaises(ValueError):
                    ca.solve(name, k, v, 1, 1)
            with self.assertRaises(ValueError):
                ca.solve(name, k+1, k, 1, 0)

    def test_benchmark_dispatch_and_quantiles(self):
        k = np.array([[1, 2, 3, 4], [1, 2, 3, 4]])
        v = np.array([[.1, .3, .9, .9], [.7, .1, .1, .1]])
        y = np.array([[1, 0, 0, 0], [0, 0, 1, 1]])
        fs = cb.calls(k, v, y, 4, 3, "20")
        self.assertEqual(set(cb.NAMES), set(fs))
        refs = {"A2": budget_dp.uniform(k, 4, 3), "A6": [2, 0], "A7": [0, 2]}
        for name, f in fs.items():
            cb.check(name, f(), k, 4, 3, refs)
        with self.assertRaises(ValueError):
            cb.check("A6", fs["A7"](), k, 4, 3, refs)
        samples = dict(elapsed=np.tile([[1.], [3.]], (1, len(fs))),
                       memory=np.full((2, len(fs)), 2048))
        metrics = cb.summarize(samples, 8)["A3"]
        self.assertEqual(metrics["mean"], 2.)
        self.assertEqual(metrics["p50"], 2.)
        self.assertAlmostEqual(metrics["p95"], 2.9)
        self.assertEqual(metrics["peak_kib"], 2.)
        self.assertEqual(metrics["per_question"], .5)


if __name__ == "__main__":
    unittest.main()
