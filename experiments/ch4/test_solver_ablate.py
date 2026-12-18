"""Synthetic E2 checks. No question data, GPU or benchmark timing required."""
from itertools import product
import unittest
from unittest.mock import patch

import numpy as np

from experiments.ch4 import budget_dp, risk_solver, solver_ablate as ab


SOLVERS = (ab.a1, ab.a2, ab.a3, ab.a4)


class SolverAblationTest(unittest.TestCase):
    def compare(self, k, v, total, peak):
        args = k, v, total, peak
        try:
            expected = budget_dp.optimize(*args)
        except ValueError:
            for fn in SOLVERS:
                with self.assertRaises(ValueError):
                    fn(*args)
            return
        for fn in SOLVERS:
            actual = fn(*args)
            self.assertEqual(actual.dtype, np.int64)
            np.testing.assert_array_equal(actual, expected)

    def test_discovery_order_can_differ_from_best_path_order(self):
        # The first optimum by lane string is (3,0,2). The earlier-inserted
        # predecessor leads to (3,2,1) instead, even though its winner came later.
        k = [[1, 0, 0, 0], [2, 0, 1, 0], [0, 1, 0, 0]] + [[0]*4]*5
        v = [[-1, -1, -1, 1], [0, 1, 1, 0], [-1, -1, 0, -1]] + [[0]*4]*5
        self.assertIs(ab.a4, risk_solver.solve)
        with (patch.object(budget_dp, "optimize", side_effect=AssertionError("Unexpected fallback")),
              patch.object(risk_solver, "_first_reached", side_effect=AssertionError("Lazy tie"))):
            for fn in (ab.a1, ab.a2, ab.a3):
                np.testing.assert_array_equal(fn(k, v, 2, 3), [3, 2, 1]+[0]*5)

    def test_exhaustive_state_count_and_cost_reversal(self):
        rng = np.random.default_rng(9141)
        k = rng.integers(1, 6, size=(8, 4))
        v = rng.integers(-3, 3, size=k.shape)
        paths = np.array(list(product(range(4), repeat=8)))
        costs = k[np.arange(8), paths]
        scores = v[np.arange(8), paths].sum(1)
        feasible = costs.max(1) <= 4
        totals = costs.sum(1)
        lo, hi = totals[feasible].min(), totals[feasible].max()
        for t in range(lo, hi+1):
            mask = feasible & (totals == t)
            info = ab.profile(k, v, t, 4)
            self.assertEqual(info["a2_target"], t)
            self.assertEqual(info["target"], min(t-lo, hi-t))
            self.assertEqual(info["a3_target"], info["target"])
            if not mask.any():
                self.assertEqual(info["reachable"], 0)
            else:
                prefixes = np.cumsum(costs[mask], axis=1)
                count = 1+sum(len(np.unique(c)) for c in prefixes.T)
                self.assertEqual(info["reachable"], count)
                for fn in SOLVERS:
                    route = fn(k, v, t, 4)
                    self.assertEqual(v[np.arange(8), route].sum(), scores[mask].max())
            self.compare(k, v, t, 4)

    def test_ties_gaps_precision_and_masks(self):
        rng = np.random.default_rng(602)
        for n in (1, 5, 8, 9, 12, 20, 30, 50):
            for step in range(4):
                k = rng.integers(0, 20, size=(n, 4))
                k[:, 2] = k[:, 0]
                peak = int(k[:, 1].max())
                v = (np.zeros_like(k), rng.integers(-2, 2, k.shape),
                     rng.normal(size=k.shape), np.tile([.4, .4, -.1, .4], (n, 1)))[step]
                self.compare(k, v, k[:, 1].sum(), peak)
        k = np.tile([0, 2, 4, 6], (9, 1))
        self.assertEqual(ab.profile(k, k, 7, 6)["reachable"], 0)
        self.compare(k, k, 7, 6)
        huge, tiny = np.finfo(float).max, np.nextafter(0., 1.)
        v = np.array([[huge, -huge, 0., -huge], [0., tiny, -tiny, 0.]] + [[-huge]*4]*7)
        self.compare(k, v, 2, 6)
        self.compare(k, np.tile(np.array([2**64-1, 1, 0, 2**63], dtype=np.uint64), (9, 1)), 12, 6)

    def test_profile_matches_fallback(self):
        k = np.tile([3, 21, 45, 64], (100, 1))
        v = np.random.default_rng(2).normal(size=k.shape)
        info = ab.profile(k, v, 4500, 64)
        self.assertEqual(info["fallback_reason"], "score_history")
        self.assertFalse(info["a2_fallback"] or info["a3_fallback"])
        with patch.object(budget_dp, "optimize", side_effect=AssertionError("Unexpected fallback")):
            np.testing.assert_array_equal(ab.a2(k, v, 4500, 64), ab.a3(k, v, 4500, 64))
        info = ab.profile(k[:5], v[:5], 225, 64)
        self.assertEqual(info["a2_reason"], "small_batch")
        self.assertTrue(info["fallback"] and info["a3_fallback"])
        k = np.tile([0, 250, 500, 750], (100, 1))
        info = ab.profile(k, k*0, 25000, 750)
        self.assertFalse(info["fallback"])
        self.assertEqual(info["a3_reason"], "predecessors")
        self.compare(k, k*0, 25000, 750)
        # Sparse huge costs must not allocate a dense word during profiling.
        k = np.tile([0, 1, 2, 3], (10, 1))*10**13
        info = ab.profile(k, k, 12*10**13, 3*10**13)
        self.assertEqual(info["a2_reason"], "packed_word")
        self.assertEqual(info["reachable"], ab.profile(k//10**13, k, 12, 3)["reachable"])
        self.compare(k, k, 12*10**13, 3*10**13)

    def test_contract(self):
        k = np.ones((8, 4), dtype=int)
        for bad in (k[:0], -k, k[:, 1:], k.astype(bool), k.astype(float)):
            self.compare(bad, k, 8, 1)
        for bad in (k[:0], k*float("nan"), k*float("inf"), k.astype(bool)):
            self.compare(k, bad, 8, 1)
        for total, peak in ((8, True), (8, 0), (8.5, 1), (8, -1), (9, 1)):
            self.compare(k, k, total, peak)


if __name__ == "__main__":
    unittest.main()
