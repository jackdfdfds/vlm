"""Synthetic tests for the packed solver. No dataset, model or GPU needed."""
from itertools import product
import unittest
from unittest.mock import patch

import numpy as np

from experiments.ch4 import budget_dp as reference, risk_solver as fast


class ExactAllocationTest(unittest.TestCase):
    def check(self, k, value, total, peak):
        try:
            expected = reference.optimize(k, value, total, peak)
        except ValueError:
            with self.assertRaises(ValueError):
                fast.solve(k, value, total, peak)
            return
        result = fast.solve(k, value, total, peak)
        self.assertEqual(result.dtype, np.int64)
        np.testing.assert_array_equal(result, expected)

    def test_first_visit_is_not_the_first_optimal_lane_string(self):
        k = [[1, 0, 0, 0], [2, 0, 1, 0], [0, 1, 0, 0]] + [[0]*4]*5
        v = [[-1, -1, -1, 1], [0, 1, 1, 0], [-1, -1, 0, -1]] + [[0]*4]*5
        # (3,0,2) is lexicographically first among optimal lane strings. The
        # predecessor sum 1 was inserted earlier, so the original DP uses (3,2,1).
        np.testing.assert_array_equal(fast.solve(k, v, 2, 3), [3, 2, 1]+[0]*5)
        self.check(k, v, 2, 3)

    def test_exhaustive_scores_and_both_offset_directions(self):
        rng = np.random.default_rng(324)
        ix = np.arange(8)
        paths = np.array(list(product(range(4), repeat=8)))
        k = rng.integers(0, 6, size=(8, 4))
        v = rng.integers(-5, 6, k.shape)
        costs = k[ix, paths]
        totals = costs.sum(1)
        values = v[ix, paths].sum(1)
        with patch.object(reference, "optimize", side_effect=AssertionError("Unexpected fallback")):
            for limit in (4, 5):
                valid = (costs <= limit).all(1)
                for t in np.unique(totals[valid]):
                    a = fast.solve(k, v, t, limit)
                    self.assertEqual(k[ix, a].sum(), t)
                    self.assertLessEqual(k[ix, a].max(), limit)
                    self.assertEqual(v[ix, a].sum(), values[valid & (totals == t)].max())

    def test_equal_lanes_under_ties_nonmonotone_values_and_peak_masks(self):
        rng = np.random.default_rng(2270)
        for n in (1, 5, 8, 11, 19, 20, 21, 30, 50):
            for _ in range(6):
                k = rng.integers(0, 24, (n, 4))
                k[:, 2] = k[:, 0]
                peak = int(k[:, 1].max())
                total = int(k[:, 1].sum())
                for value in (rng.normal(size=k.shape), rng.integers(-1, 2, k.shape),
                              np.zeros_like(k), np.tile([.1, .7, .7, -.4], (n, 1))):
                    self.check(k, value, total, peak)

    def test_exact_binary_weights_and_extreme_integer_range(self):
        # The better path differs by one subnormal despite a large cancelling pair.
        k = [[1, 2, 3, 4]]*8
        tiny = np.nextafter(0., 1.)
        huge = np.finfo(float).max
        v = np.zeros((8, 4))
        v[0] = [huge, -huge, 0., -huge]
        v[1] = [0., tiny, -tiny, 0.]
        v[2] = -huge
        self.check(k, v, 9, 4)
        self.assertEqual(fast.solve(k, v, 9, 4)[1], 1)
        unsigned = np.array([[2**64-1, 0, 7, 2**63]]*8, dtype=np.uint64)
        self.check(k, unsigned, 19, 4)

    def test_zero_cost_holes_and_sparse_fallback(self):
        k = np.tile([0, 2, 4, 6], (12, 1))
        for total in (0, 1, 7, 24, 71, 72, 73):
            self.check(k, -k, total, 6)
        self.check(k*10**14, k, 24*10**14, 6*10**14)
        self.check(np.full_like(k, 10**15), k, 12*10**15, 10**15)

    def test_input_contract(self):
        k = np.ones((8, 4), dtype=int)
        for cost in (k[:, :2], k.astype(float), -k, k[0], k[:0]):
            self.check(cost, k, 8, 1)
        for score in (k[:, :3], k.astype(bool), k*float("nan"), k*float("inf")):
            self.check(k, score, 8, 1)
        for total, peak in ((8, False), (-1, 1), (8, 0), (8, 1.0), (8., 1), (8, np.int64(1))):
            self.check(k, k, total, peak)


if __name__ == "__main__":
    unittest.main()
