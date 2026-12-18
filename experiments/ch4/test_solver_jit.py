"""Synthetic tests for the compiled baseline. No experimental input files."""
import unittest

import numpy as np

from experiments.ch4 import budget_dp

try:
    from experiments.ch4 import solver_jit as jit
except (ImportError, ModuleNotFoundError):
    jit = None


@unittest.skipIf(jit is None, "E1 JIT baseline requires compatible numba")
class TestCompiled(unittest.TestCase):
    def compare(self, k, v, total, peak, fallback=False):
        expected = budget_dp.optimize(k, v, total, peak)
        actual, payload = jit.run(k, v, total, peak)
        self.assertEqual(payload == 0, fallback)
        np.testing.assert_array_equal(actual, expected)

    def test_precision_switch_and_exact_cancellation(self):
        for e in (0, 12, 54, 60, 61, 1022):
            k = np.tile([1, 2, 3, 4], (12, 1))
            v = np.zeros_like(k, dtype=float)
            # One extra page should go to the second row, even below the ULP of the first.
            v[0], v[2] = 1., -1.
            v[1, 1] = 2.**(-e)
            self.compare(k, v, 13, 4, e > 60)
            self.assertEqual(jit.solve(k, v, 13, 4)[1], 1)
        for tiny in (np.nextafter(0., 1.), np.finfo(float).max):
            self.compare(k, np.tile([-tiny, tiny, 0., -tiny], (12, 1)), 23, 4)

    def test_tied_predecessors_and_offsets(self):
        k = np.array([[1, 0, 0, 0], [2, 0, 1, 0], [0, 1, 0, 0]])
        v = np.array([[-1, -1, -1, 1], [0, 1, 1, 0], [-1, -1, 0, -1]], float)
        for total in range(5):
            self.compare(k, v, total, 2)
        np.testing.assert_array_equal(jit.solve(k, v, 2, 2), [3, 2, 1])
        self.compare(k.astype(">i8"), v, 2, 2, not np.dtype(">i8").isnative)
        self.compare(k.astype("uint64"), v, 2, 2, True)

    def test_random_exact_and_infeasible(self):
        gen = np.random.default_rng(1101)
        for n in (1, 5, 10, 20, 30, 50, 64, 100):
            k = gen.integers(0, 10, (n, 4), dtype=np.int64)
            vals = (gen.normal(size=k.shape), gen.integers(-1, 2, k.shape).astype(float),
                    gen.uniform(-1, 1, k.shape)*2.**gen.integers(-23, 22, k.shape))
            for v in vals:
                for j in (1, 2):
                    self.compare(k, v, k[:, j].sum(), k[:, j].max())
        k = np.tile([0, 2, 2, 6], (16, 1))
        for total in (1, 97):
            with self.assertRaises(ValueError):
                jit.solve(k, k.astype(float), total, 6)
        with self.assertRaises(ValueError):
            jit.solve(k, np.zeros_like(k)*np.nan, 2, 6)
        self.compare(k*10**11, k.astype(float), 2*10**11, 6*10**11, True)

    def test_values_are_not_rounded_to_fit_a_machine_word(self):
        rng = np.random.default_rng(1977)
        k = np.tile([0, 1, 2, 4], (21, 1))
        for exponents in ([-27, 31], [-1020, -967], [960, 1020]):
            v = np.ldexp(rng.uniform(.5, 1., k.shape), rng.choice(exponents, k.shape))
            v *= rng.choice([-1, 1], k.shape)
            self.compare(k, v, 38, 4)


if __name__ == "__main__":
    unittest.main()
