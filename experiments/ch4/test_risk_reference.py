"""Synthetic checks for the discrete target-admission baseline."""
from itertools import product
import unittest

import numpy as np

from experiments.ch4 import risk_reference as ref


class TestTargetReference(unittest.TestCase):
    def test_page_normalization_and_train_bins(self):
        x = np.zeros((9, 11))
        x[:, 1] = np.repeat([0., .5, 1.], 3)
        pages = np.full(9, 16)
        np.testing.assert_allclose(ref._demand(x, pages), np.repeat([1/16, 1/4, 1], 3))
        y = np.repeat([[1, 0, 0, 0], [0, 1, 0, 1], [0, 0, 0, 1]], 3, axis=0)
        state = ref.fit(x, pages, y)
        self.assertTrue(all(isinstance(a, np.ndarray) for a in state.values()))
        np.testing.assert_array_equal(state["counts"], [3, 3, 3])
        np.testing.assert_array_equal(state["curve"], [[1]*4, [0, 1, 1, 1], [0, 0, 0, 1]])
        np.testing.assert_allclose(state["target"], [1/3, 1/3, 0, 2/3])
        p = ref.prepare(state, x, pages, 1)
        np.testing.assert_array_equal(p, np.repeat(state["curve"], 3, axis=0))
        np.testing.assert_array_equal(p[:1], ref.prepare(state, x[:1], pages[:1], 1))
        np.testing.assert_array_equal(ref.prepare(state, x, pages, 2), np.ones((9, 4)))

    def test_lower_bound_tied_bins_and_envelope(self):
        x = np.zeros((8, 11))
        pages = np.full(8, 32)
        y = np.tile([[0, 1, 0, 1], [0, 0, 0, 1]], (4, 1))
        state = ref.fit(x, pages, y)
        np.testing.assert_array_equal(state["counts"], [0, 0, 8])
        low = .5-ref.Z*np.sqrt(.25/7)
        np.testing.assert_allclose(state["curve"], np.tile([0, low, low, 1], (3, 1)))
        out = ref.prepare(state, x, pages, 1)
        np.testing.assert_allclose(out, np.tile([0., 2*low, 2*low, 1.], (8, 1)))

    def test_exact_sum_not_merely_at_most(self):
        k = np.array([[1, 2, 4, 5], [1, 3, 5, 6]])
        available = np.ones_like(k, bool)
        credit = np.array([[.1, .2, 1., 1.], [.1, .3, 1., 1.]])
        # Costs (2,3) realize 5 but the exact total 6 only has (1,5) or (5,1).
        self.assertEqual(ref._maximin(k, available, credit, 6, 6), .1)

    def test_floor_can_exclude_cheap_admission(self):
        k = np.array([[1, 2, 3, 4], [1, 3, 4, 6]])
        credit = np.array([[.4, .8, 1., 1.], [.1, .9, 1., 1.]])
        # (3,2) cannot complete the sum. Reference (2,3) is the only feasible pair here.
        np.testing.assert_array_equal(ref.route(k, 2*k, credit, 1, [1, 0]), [1, 1])
        k[1, 0] = 2
        # (3,2) would now admit one instead of zero, but .1 is below .4 * .8.
        np.testing.assert_array_equal(ref.route(k, 2*k, credit, 1, [1, 0]), [1, 1])
        credit[1, 0] = .35
        np.testing.assert_array_equal(ref.route(k, 2*k, credit, 1, [1, 0]), [2, 0])

    def test_lexicographic_optimum_by_exhaustion(self):
        rng = np.random.default_rng(649)
        for n in range(1, 7):
            ix = np.arange(n)
            opts = np.array(list(product(range(4), repeat=n)))
            for j in (1, 2):
                for _ in range(8):
                    k = np.sort(rng.integers(1, 15, (n, 4)), axis=1)
                    kv = 10*k+rng.integers(1, 75, (n, 1))
                    credit = np.sort(rng.integers(0, 5, (n, 4))/4, axis=1)
                    order = rng.permutation(n)
                    cost = k[ix, opts]
                    valid = ((cost.sum(1) == k[:, j].sum()) & (cost.max(1) <= k[:, j].max())
                             & (kv[ix, opts].max(1) <= kv[:, j].max()))
                    feasible = credit[ix, opts[valid]]
                    floor = ref.BETA*feasible.min(1).max()
                    expected = max(((v == 1).sum(), v.sum()) for v in feasible if v.min() >= floor)
                    selected = ref.route(k, kv, credit, j, order)
                    self.assertTrue(np.any((opts[valid] == selected).all(1)))
                    actual = credit[ix, selected]
                    self.assertGreaterEqual(actual.min(), floor)
                    self.assertEqual(((actual == 1).sum(), actual.sum()), expected)

    def test_invalid_inputs_fail_closed(self):
        x, p, y = np.zeros((3, 11)), np.array([3, 4, 5]), np.zeros((3, 4))
        state = ref.fit(x, p, y)
        for bad in (p-2, -p, p+.25, p[:, None]):
            with self.assertRaises(ValueError):
                ref.fit(x, bad, y)
        with self.assertRaises(ValueError):
            ref.fit(x, p, y+2)
        with self.assertRaises(ValueError):
            ref.prepare(state, x, p, True)
        k = np.ones((3, 4), int)
        with self.assertRaises(ValueError):
            ref.route(k, k, y, 1, [1, 2, 1])
        with self.assertRaises(ValueError):
            ref.route(k, k, y+2, 1, [2, 0, 1])


if __name__ == "__main__":
    unittest.main()
