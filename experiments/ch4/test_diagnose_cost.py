"""Tiny fully enumerated cost-only problems. No data files or models are opened."""
from fractions import Fraction
from itertools import product
import unittest

import numpy as np

from experiments.ch4 import diagnose_cost as dc


class TestCosts(unittest.TestCase):
    def test_continuous_clip_and_scaling(self):
        k = np.tile([1, 2, 4, 10], (2, 1))
        a = np.ones_like(k, bool)
        v = np.array([16, 64])
        for exp, expected in ((0, [3, 3]), (.5, [2, 4]), (1, [1.2, 4.8]), ("log", [2.4, 3.6])):
            np.testing.assert_allclose(dc.projection(k, v, a, 6, exp), expected)
        a[1, 2:] = False
        np.testing.assert_allclose(dc.projection(k, v, a, 6, .5), [4, 2])
        with self.assertRaises(ValueError):
            dc.projection(k, v, a, 15, 1)

    def test_optimal_tie_counts_against_exact_fractions(self):
        rng = np.random.default_rng(42)
        for n in range(1, 6):
            for prior in ([0, 1, 1, 2], [0., .1, .2, .3], [1, 1, 1, 1]):
                k = rng.integers(1, 8, size=(n, 4))
                cap = int(k[:, 1].sum())
                peak = int(k[:, 1].max())
                feasible = []
                for solution in product(range(4), repeat=n):
                    cost = k[np.arange(n), solution]
                    if cost.max() <= peak and cost.sum() == cap:
                        feasible.append((sum(Fraction(prior[j]) for j in solution), solution))
                best = max(feasible)[0]
                tied = [s for v, s in feasible if v == best]
                p, count, value = dc.prior_marginals(k, prior, cap, peak)
                self.assertEqual(count, len(tied))
                self.assertEqual(value, float(best))
                np.testing.assert_array_equal(p, np.eye(4)[tied].mean(axis=0))

    def test_projection_uses_only_discrete_observations(self):
        rng = np.random.default_rng(15)
        k = np.array([[1, 2, 3, 5], [2, 5, 7, 12], [3, 6, 9, 14], [1, 3, 4, 7]])
        v = np.array([40, 100, 120, 60])
        kv = k+np.array([10, 10, 4, 4])[:, None]
        scores = {key: rng.random(k.shape) for key in dc.CONTROL}
        scores["P6"][:] = [0., 1., 1.5, 1.7]
        perm = rng.permutation(len(k))
        routes, p, errors, _ = dc.batch(k, kv, v, scores, perm, 1)
        self.assertEqual(set(dc.ALPHAS), {"P2", "P3", "P4", "a25", "a75", "a100"})
        total = k[:, 1].sum()
        valid = (k <= k[:, 1].max()) & (kv <= kv[:, 1].max())
        choices = []
        for ix in product(range(4), repeat=4):
            ids = np.arange(4), ix
            if valid[ids].all() and k[ids].sum() == total:
                choices.append(k[ids])
        for i, (name, alpha) in enumerate(dc.ALPHAS.items()):
            assigned = k[np.arange(4), routes[name]]
            target = dc.projection(k, v, valid, total, alpha)
            np.testing.assert_allclose(abs(assigned-target), errors[i])
            self.assertAlmostEqual(np.sum(errors[i]**2),
                                   min(np.sum((a-target)**2) for a in choices))
        self.assertAlmostEqual((k*p).sum(), total)
        for name in dc.CONTROL:
            for mode in ("equal", "masked"):
                assignment = routes[mode+"."+name]
                self.assertEqual(dc.EQUAL[assignment].sum(), 4*dc.EQUAL[1])

    def test_equal_cost_prior_has_no_preference_for_identity(self):
        n = 20
        prior = [.7333333333333333, .8483333333333334, .8833333333333333, .9133333333333333]
        for j in (1, 2):
            p, ways, _ = dc.prior_marginals(np.tile(dc.EQUAL, (n, 1)), prior,
                                           int(dc.EQUAL[j]*n), int(dc.EQUAL[-1]))
            self.assertEqual(ways, 1)
            np.testing.assert_array_equal(p[:, j], 1)

    def test_one_sided_oracles_preserve_exact_transfers(self):
        k = np.array([[1, 2, 4, 5], [1, 2, 4, 5], [2, 4, 6, 10], [2, 4, 6, 10]])
        kv = 10*k
        y = np.array([[0, 0, 0, 1], [0, 0, 1, 1], [0, 1, 0, 1], [1, 1, 0, 0]])
        original = np.array([2, 1, 0, 1])
        for up, expected in [(True, [1, 2, 0, 1]), (False, [2, 1, 1, 0])]:
            take = dc.one_side(k, kv, y, original, 1, up)
            np.testing.assert_array_equal(take, expected)
        for up in (True, False):
            unchanged = dc.one_side(k, kv, y, np.ones(4, int), 1, up)
            np.testing.assert_array_equal(unchanged, 1)

    def test_single_step_cost_cannot_appear_in_both_extremes(self):
        d = dict(k=np.tile([1, 2, 3, 4], (4, 1)), kv=np.tile([1, 2, 3, 4], (4, 1)),
                 visual=np.full(4, 100), source=np.zeros(4, int), y=np.zeros((4, 4)))
        result, _ = dc.describe(d, np.tile(np.arange(4), (2, 1)), 1, np.tile(np.eye(4), (2, 1, 1)))
        self.assertEqual(set(result["step_cost"]), {"cuts", "middle"})
        self.assertEqual(result["step_cost"]["middle"]["n"], 4)


if __name__ == "__main__":
    unittest.main()
