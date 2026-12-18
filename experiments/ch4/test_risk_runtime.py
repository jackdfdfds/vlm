"""Validate the compact per-reference state without reading any private evidence."""
import unittest

import numpy as np

from experiments.ch4 import risk_runtime as rt, risk_solver as packed
from experiments.ch4 import risk_policy as p
from experiments.ch4.test_risk_policy import features


class Runtime(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(39218)
        train = features(rng, 600)
        cls.x = features(rng, 20)
        cls.y = rng.integers(2, size=(600, 4))
        cls.state = p.fit(train, cls.y)
        cls.k = np.sort(rng.integers(1, 23, size=(20, 4)), axis=-1)
        cls.mem = 12*cls.k+rng.integers(1, 1000, size=(20, 1))

    def test_release_contains_only_causal_transforms_and_relevant_heads(self):
        for j in (1, 2):
            z = rt.compact(self.state, j)
            self.assertEqual(len(z), 10)
            self.assertFalse({"y", "train_geo", "train_directory", "early_w"} & z.keys())
            self.assertEqual(sum(v.size for k, v in z.items() if k.startswith("change")), 84)
            self.assertTrue(all(not np.shares_memory(z[k], self.state[k]) for k in z))
            args = (z, j, self.x["length"], self.x["colour"], self.x["directory"])
            ref = p.predict(self.state, self.x, j)[0]["Risk"][0]
            np.testing.assert_allclose(rt.predict(*args), ref, atol=1e-12)
            reference = rt.choose(*args, self.k, self.mem)
            choice = rt.choose(*args, self.k, self.mem, solver=packed.solve)
            np.testing.assert_array_equal(choice, reference)
            row = np.arange(20)
            self.assertEqual(self.k[row, choice].sum(), self.k[:, j].sum())
            self.assertLessEqual(self.k[row, choice].max(), self.k[:, j].max())
            self.assertLessEqual(self.mem[row, choice].max(), self.mem[:, j].max())

    def test_rejects_bad_geometry_or_reference(self):
        for j in (1., True, np.bool_(False), "1", 0, 3):
            with self.assertRaises(ValueError):
                rt.compact(self.state, j)
            with self.assertRaises(ValueError):
                rt.problem(self.k, self.mem, j)
        with self.assertRaises(ValueError):
            rt.problem(self.k[:-1], self.mem, 2)
        with self.assertRaises(ValueError):
            rt.problem(np.full_like(self.k, 2**63-1, dtype=np.uint64), self.mem, 1)
        with self.assertRaises(ValueError):
            rt.predict(rt.compact(self.state, 1), 1, self.x["length"],
                       self.x["colour"]+2, self.x["directory"])


if __name__ == "__main__":
    unittest.main()
