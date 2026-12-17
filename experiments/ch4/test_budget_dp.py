"""Independent exhaustive checks for the fold-level budget optimizer."""
from itertools import product
import unittest

import numpy as np

from experiments.ch4.budget_dp import optimize, uniform


class BudgetDPTest(unittest.TestCase):
    def test_against_exhaustive_search(self):
        rng = np.random.default_rng(11)
        for n in range(1, 6):
            rows = np.arange(n)
            assignments = np.asarray(list(product(range(4), repeat=n)))
            for _ in range(5):
                k = rng.integers(0, 11, size=(n, 4))
                value = rng.integers(-12, 12, size=k.shape)/8.
                costs = k[rows, assignments]
                scores = value[rows, assignments].sum(axis=1)
                peak = max(int(k.min(axis=1).max()), 6)
                allowed = (costs <= peak).all(axis=1)
                sums = costs.sum(axis=1)
                totals = set(sums[allowed].tolist()) | {0, 5*n, 11*n}
                for total in totals:
                    for exact in (True, False):
                        ok = allowed & ((sums == total) if exact else (sums <= total))
                        if not ok.any():
                            with self.assertRaises(ValueError):
                                optimize(k, value, total, peak, exact=exact)
                            if exact:
                                with self.assertRaises(ValueError):
                                    uniform(k, total, peak)
                            continue
                        picked = optimize(k, value, total, peak, exact=exact)
                        self.assertEqual(picked.shape, (n,))
                        self.assertEqual(picked.dtype.kind, "i")
                        self.assertTrue(((picked >= 0) & (picked < 4)).all())
                        actual = k[rows, picked]
                        self.assertTrue((actual <= peak).all())
                        self.assertLessEqual(actual.sum(), total)
                        self.assertEqual(value[rows, picked].sum(), scores[ok].max())
                        if exact:
                            self.assertEqual(actual.sum(), total)
                            probs = uniform(k, total, peak)
                            self.assertEqual(probs.dtype, np.float64)
                            expected = np.eye(4)[assignments[ok]].mean(axis=0)
                            np.testing.assert_array_equal(probs, expected)
                            self.assertAlmostEqual(float((probs*k).sum()), total)
                            self.assertAlmostEqual(float((probs*value).sum()), scores[ok].mean())

    def test_duplicate_costs_and_peak(self):
        k = [[1, 1, 3, 4], [1, 2, 2, 3]]
        p = uniform(k, np.int64(4), np.int64(3))
        np.testing.assert_array_equal(p, [[1/3, 1/3, 1/3, 0], [1/3, 0, 0, 2/3]])
        result = optimize(k, [[1, 2, -9, 100], [1, 2, 3, 4]], 4, 3)
        np.testing.assert_array_equal(result, [1, 3])

    def test_large_counts_and_sparse_costs(self):
        # 4**96 assignments overflow fixed-width integer counters.
        k = np.full((96, 4), 10**15, dtype=np.int64)
        np.testing.assert_array_equal(uniform(k, 96*10**15, 10**15), np.full_like(k, .25, dtype=float))
        picked = optimize(k, np.tile([-2, -3, -1, -5], (96, 1)), 10**30, 10**15, exact=False)
        np.testing.assert_array_equal(picked, np.full(96, 2))

    def test_tiny_differences_and_cancellation(self):
        k = np.ones((3, 4), dtype=int)
        v = np.array([[1e16]*4, [0., 1., .5, -1.], [-1e16]*4])
        self.assertEqual(optimize(k, v, 3, 1)[1], 1)
        k = np.zeros((1, 4), dtype=int)
        self.assertEqual(optimize(k, [[0., 0., 1e-15, 0.]], 0, 0)[0], 2)
        np.testing.assert_array_equal(uniform(k, 0, 0), np.full((1, 4), .25))

    def test_unreachable_exact_total(self):
        k = [[0, 2, 4, 6]]*2
        with self.assertRaises(ValueError):
            uniform(k, 3, 6)
        with self.assertRaises(ValueError):
            optimize(k, k, 3, 6)
        picked = optimize(k, k, 3, 6, exact=False)
        self.assertEqual(int(picked.sum()), 1)

    def test_invalid_inputs(self):
        good = [[1, 2, 3, 4]]
        for k, total, peak in (([1, 2, 3, 4], 1, 2), ([[1, 2]], 1, 2), (np.empty((0, 4), int), 0, 0),
                               ([[0, 1, -1, 3]], 1, 2), ([[1., 2., 3., 4.]], 1, 2),
                               (good, 1, 0), (good, -1, 2), (good, 1, False),
                               (good, 1.0, 2), (good, 2, 1.5)):
            with self.subTest(k=k, total=total, peak=peak):
                with self.assertRaises(ValueError):
                    uniform(k, total, peak)
                with self.assertRaises(ValueError):
                    optimize(k, good, total, peak)
        for value in ([[1, 2]], [[1, 2, np.nan, 4]], [[1, 2, 3, np.inf]], [[1+0j]*4], [["1"]*4]):
            with self.assertRaises(ValueError):
                optimize(good, value, 1, 2)
        with self.assertRaises(ValueError):
            optimize(good, good, 1, 2, exact=0)


if __name__ == "__main__":
    unittest.main()
