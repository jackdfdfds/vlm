"""Synthetic tests for protocol isolation, prediction orientation and matched comparisons."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from experiments.ch4 import unified_budget as ub


class BudgetTests(unittest.TestCase):
    @staticmethod
    def data(n):
        rng = np.random.default_rng(123)
        return {name: rng.normal(size=(n, width)) for name, width in
                (("directory", 11), ("early", 16), ("length", 1))}

    def test_correctness_rescue_and_signed_net(self):
        # Middle anchor correct; first upgrade is a rescue and the last a reversal.
        x, z = self.data(60), self.data(8)
        y = np.tile([False, True, True, False], (60, 1))
        out = ub.fit(x, y, z)
        self.assertEqual(set(out), set(ub.NAMES))
        for name in ("B7", "B8", "B9", "M1"):
            self.assertTrue((out[name] == [0, 1, 1, 0]).all())
        for name in ("M2", "M4"):
            self.assertTrue((out[name] == [-1, 0, 0, 0]).all())
        self.assertTrue((out["M3"] == [-1, 0, 0, -1]).all())
        with self.assertRaises(ValueError):
            ub.fit(x, y[:, :3], z)

    def test_no_dev_fit_and_feature_isolation(self):
        x, z = self.data(80), self.data(10)
        y = np.random.default_rng(21).integers(2, size=(80, 4))
        p = ub.fit(x, y, z)
        mixed = ub.fit(x, y, dict(z, early=-z["early"]))
        for name in ("B7", "B8", "M1", "M2", "M3"):
            np.testing.assert_array_equal(p[name], mixed[name])
        for name in ("B9", "M4"):
            self.assertFalse(np.allclose(p[name], mixed[name]))
        altered = {name: a.copy() for name, a in z.items()}
        for a in altered.values():
            a[-1] = 100
        q = ub.fit(x, y, altered)
        for name in ub.NAMES:
            np.testing.assert_allclose(p[name][:, :-1], q[name][:, :-1], atol=1e-13)
        with self.assertRaises(ValueError):
            ub.inputs("holdout")

    def test_probabilities_and_losses_are_not_interchangeable(self):
        scores = {name: np.array([[0, 0, 0, .1], [0, 0, 0, .9]]) for name in ub.NAMES}
        y = np.array([[1, 1, 0, 0], [1, 0, 0, 1]])
        k = np.tile([1, 2, 3, 5], (2, 1))
        report = ub.gain_report(scores, y, k, [{"dataset": "TabMWP"}]*2)
        self.assertEqual(report["reversals"], 1)
        for name in ("M2", "M4"):
            self.assertAlmostEqual(report["methods"][name]["rescue_brier"], .01)
            self.assertNotIn("net_mse", report["methods"][name])
        self.assertAlmostEqual(report["methods"]["M3"]["net_mse"], .61)

    def test_prior_is_post_hoc_and_train_only(self):
        modes = ["legacy_64", "number_64", "legacy_64"]
        y = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [1, 1, 1, 0]])
        p = ub.prompt_prior(modes, y, modes[:2])
        np.testing.assert_array_equal(p, [[1, .5, 1, 0], [0, 1, 0, 1]])
        with self.assertRaises(ValueError):
            ub.prompt_prior(modes, y, ["other"])

    def test_seal_and_post_hoc_flows(self):
        k = np.array([[1, 2, 3, 4], [1, 2, 3, 4], [1, 3, 4, 5]])
        rows = [{"image": i, "dataset": s} for i, s in enumerate(("TabMWP", "DocVQA", "ChartQA"))]
        val = np.array([[0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 0]])
        y = val.astype(int)
        with TemporaryDirectory() as td, patch.object(ub.ex, "LOCAL", Path(td)):
            locked, seal = ub.lock({"M1": val}, rows, k, k*32, "old")
            self.assertEqual(len(seal), 64)
            with self.assertRaisesRegex(ValueError, "changed"):
                ub.lock({"M1": val}, rows, k, k*32, "new")
        routes, _ = locked["mixed", "R20"]
        draws = (np.arange(3)[None], [np.arange(3)], np.array([[0]]))
        info = ub.attribution(rows, k, k*32, 1, "mixed", routes, y, draws, val)
        self.assertEqual(info["M1_minus_prior"]["delta_pp"], 0)
        self.assertEqual(info["by_source"]["TabMWP"]["M1_k"], 3)
        self.assertEqual(sum(g["M1_k"] for g in info["by_source"].values()), 7)


if __name__ == "__main__":
    unittest.main()
