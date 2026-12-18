"""Synthetic score, assignment, memory-guard and input tests for E1 B2/B3."""
from itertools import product
import unittest
from unittest.mock import patch

import numpy as np

from experiments.ch4 import budget_dp as reference, solver_array as ar


SOLVERS = ar.numpy_dp, ar.rolling_dp


class TestSolverArray(unittest.TestCase):
    def compare(self, k, v, total, peak):
        args = k, v, total, peak
        try:
            expected = reference.optimize(*args)
        except ValueError:
            for solve in SOLVERS:
                with self.assertRaises(ValueError):
                    solve(*args)
            return
        self.assertEqual(ar.fallback(*args), (False, False))
        with patch.object(reference, "optimize", side_effect=AssertionError("Unexpected delegation")):
            for solve in SOLVERS:
                result = solve(*args)
                self.assertEqual(result.dtype, np.int64)
                np.testing.assert_array_equal(result, expected)

    def test_objective_exhaustive_and_exact_lanes(self):
        rng = np.random.default_rng(3885)
        for n in range(1, 6):
            paths = np.array(list(product(range(4), repeat=n)))
            rows = np.arange(n)
            for _ in range(3):
                k = rng.integers(0, 10, (n, 4))
                v = rng.integers(-6, 7, k.shape)/8.
                peak = max(6, int(k.min(1).max()))
                costs = k[rows, paths]
                scores = v[rows, paths].sum(1)
                valid = (costs <= peak).all(1)
                for total in range(peak*n+1):
                    ok = valid & (costs.sum(1) == total)
                    self.compare(k, v, total, peak)
                    if ok.any():
                        for solve in SOLVERS:
                            result = solve(k, v, total, peak)
                            self.assertEqual(int(k[rows, result].sum()), total)
                            self.assertLessEqual(k[rows, result].max(), peak)
                            self.assertEqual(v[rows, result].sum(), scores[ok].max())

    def test_all_batch_sizes(self):
        rng = np.random.default_rng(729)
        for n in (5, 10, 20, 30, 50, 64, 100):
            k = rng.integers(0, 15, (n, 4))
            k[::2, 2] = k[::2, 0]
            for j in (1, 2):
                total, peak = k[:, j].sum(), k[:, j].max()
                for v in (rng.normal(size=k.shape), rng.integers(-1, 2, k.shape), np.zeros_like(k)):
                    self.compare(k, v, total, peak)

    def test_first_arrival_not_the_first_optimal_path(self):
        # Earliest optimal string is (3,0,2), but the predecessor of (3,2,1)
        # was encountered earlier via a different, suboptimal prefix.
        k = np.array([[1, 0, 0, 0], [2, 0, 1, 0], [0, 1, 0, 0]])
        v = np.array([[-1, -1, -1, 1], [0, 1, 1, 0], [-1, -1, 0, -1]])
        for costs, target in ((k, 2), (3-k, 7)):
            for solve in SOLVERS:
                np.testing.assert_array_equal(solve(costs, v, target, 3), [3, 2, 1])
            self.compare(costs, v, target, 3)
        # Equal costs do not collapse distinct lane choices.
        for solve in SOLVERS:
            np.testing.assert_array_equal(solve([[4]*4], [[-1, 9, 9, 0]], 4, 4), [1])

    def test_signed_limit_subnormals_and_unreachable_holes(self):
        k = np.tile([0, 2, 4, 6], (3, 1))
        for delta, uses_object in ((2**63-1, False), (2**63, True), (2**64-1, True)):
            v = np.zeros(k.shape, np.uint64)
            v[0] = [0, 1, 7, delta]
            for t in (7, 8, 9):
                self.assertEqual(ar.object_mode(k, v, t, 6), uses_object)
                self.compare(k, v, t, 6)
        huge, epsilon = np.finfo(float).max, np.nextafter(0., 1.)
        v = np.array([[huge, -huge, 0., 1.], [0., epsilon, -epsilon, 0.], [-huge]*4])
        self.assertTrue(ar.object_mode(k, v, 2, 6))
        for solve in SOLVERS:
            np.testing.assert_array_equal(solve(k, v, 2, 6), [0, 1, 0])
        self.compare(k, v, 2, 6)
        # Common factors can bring otherwise very large weights back into int64.
        self.assertFalse(ar.object_mode(k, k.astype(float)*2.**900, 8, 6))
        self.compare(k, k.astype(float)*2.**900, 8, 6)

    def test_memory_guards_are_reported_separately(self):
        k = np.tile([0, 1, 2, 3], (80, 1))
        # n is large enough for one byte per cell to beat an int64 table.
        with patch.object(ar, "_MAX_BYTES", 40_000):
            args = k, k, 100, 3
            self.assertEqual(ar.fallback(*args), (True, False))
            with patch.object(reference, "optimize", wraps=reference.optimize) as delegate:
                a, b = (solve(*args) for solve in SOLVERS)
                np.testing.assert_array_equal(a, b)
                self.assertEqual(delegate.call_count, 1)
        k = np.tile([0, 10**15, 2*10**15, 3*10**15], (6, 1))
        args = k, -k, 9*10**15, 3*10**15
        self.assertEqual(ar.fallback(*args), (True, True))
        self.assertFalse(ar.object_mode(*args))
        for solve in SOLVERS:
            np.testing.assert_array_equal(solve(*args), reference.optimize(*args))
        fixed = np.full((10, 4), 10**15)
        self.compare(fixed, -fixed, 10**16, 10**15)

    def test_validation(self):
        k = np.ones((4, 4), dtype=int)
        for costs in (k[:, :2], k[0], k[:0], -k, k.astype(float)):
            self.compare(costs, k, 4, 1)
        for scores in (k[:, :3], k.astype(bool), k*np.nan, k*np.inf, k.astype(complex)):
            self.compare(k, scores, 4, 1)
        for total, peak in ((4., 1), (4, False), (-1, 1), (4, 0), (3, 1), (5, 1), (4, 1.0)):
            self.compare(k, k, total, peak)


if __name__ == "__main__":
    unittest.main()
