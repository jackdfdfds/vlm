"""Synthetic rerouting, calibration and pairing checks for E3."""
from itertools import product
import unittest
from unittest.mock import patch

import numpy as np

from experiments.ch4 import risk_sensitivity as e3


class TestSensitivity(unittest.TestCase):
    def test_calibration_bin_boundaries_and_no_invalid_entries(self):
        p = np.array([0, .08, .1, .15, 1.])
        y = np.array([0, 1, 1, 0, 1])
        m = e3.calibration(p, y)
        self.assertAlmostEqual(m["ece"], (.92+.75)/5)
        self.assertAlmostEqual(m["brier"], (.92**2+.9**2+.15**2)/5)
        for bad in (-1, 1.1, np.nan):
            with self.assertRaises(ValueError):
                e3.calibration([bad], [0])
        for labels in ([2], [], [0, 1]):
            with self.assertRaises(ValueError):
                e3.calibration([.5], labels)

    def test_lambda_is_total_loss_price_including_zero(self):
        win = np.array([[0., 0., .4, .3], [.1, 0., .2, 0.]])
        loss = np.array([[.1, 0., .3, .1], [.4, 0., 0., .3]])
        flags = np.array([False, False])
        controls = {k: (win, None) for k in ("F0", "semantic", "M1")}
        controls.update(Pair=(win-loss, None), Risk=(win-2*loss, None))
        with (patch.object(e3.p, "predict", return_value=(controls, None, flags)),
              patch.object(e3.p, "project", return_value={"pair": None}),
              patch.object(e3.p, "eval_lr", return_value=np.hstack([win, loss]))):
            scores, _, _, _ = e3.probabilities(None, None, 1, True)
            for name, price in zip(("L0", "Pair", "L1.5", "Risk", "L3", "L5"),
                                   (0, 1, 1.5, 2, 3, 5), strict=True):
                np.testing.assert_allclose(scores[name], win-price*loss)
            simple = e3.probabilities(None, None, 1, False)[0]
            self.assertEqual(set(simple), {"F0", "semantic", "M1", "Pair", "Risk"})

    def test_every_price_reoptimizes_under_both_peaks(self):
        k = np.array([[1, 2, 3, 4], [1, 3, 4, 5], [2, 4, 6, 8]])
        kv = k*10+np.array([[10], [0], [0]])
        win = np.zeros_like(k, float)
        loss = np.zeros_like(win)
        win[0, 2:] = [.6, 1.]  # Lane 3 fits the K cap but violates live KV.
        loss[2, 0] = .4
        win[1, 2] = .1
        scores = {name: win-price*loss for name, price in e3.LAMBDAS.items()}
        ids = np.array([2, 0, 1])
        out = e3.route(k, kv, 1, scores, np.zeros(3, bool), [ids], 42)
        paths = np.array(list(product(range(4), repeat=3)))
        feasible = ((k[ids, paths].sum(1) == 9) & (k[ids, paths].max(1) <= 4)
                    & (kv[ids, paths].max(1) <= 40))
        penalties = []
        for name, value in scores.items():
            lanes = out[name]
            self.assertTrue((paths[feasible] == lanes).all(1).any())
            self.assertAlmostEqual(value[ids, lanes].sum(), value[ids, paths[feasible]].sum(1).max())
            penalties.append(loss[ids, lanes].sum())
        self.assertTrue(np.all(np.diff(penalties) <= 0))
        self.assertGreater(penalties[0], penalties[-1])
        self.assertEqual(out["flexible"], 3)

    def test_directional_harm_denominators_and_change_only_calibration(self):
        k = np.tile([1, 2, 3, 5], (5, 1))
        y = np.array([[0, 1, 0, 0], [0, 0, 1, 1], [0, 1, 0, 1], [1, 1, 0, 0], [0, 1, 0, 0]])
        d = dict(y=y, k=k, kv=k*100, source=np.arange(5))
        ids = np.tile(np.arange(5), (2, 1))
        actions = np.tile([0, 2, 2, 0, 1], (2, 1))
        est = np.zeros_like(y, float)
        row, values = e3.metrics(d, 1, ids, actions, est, est)
        self.assertEqual((row["rescued"], row["harmed"], row["correct"]), (1, 2, 3))
        self.assertEqual((row["up_loss_rate"], row["down_loss_rate"]), (.5, .5))
        self.assertEqual((row["loss_rate"], row["loss_ece"]), (.4, .4))
        self.assertEqual(row["changed_calibration"]["ece"], .5)
        self.assertEqual(values[..., 2].sum(), 2)
        fixed, _ = e3.metrics(d, 1, ids, np.ones_like(ids), est, est)
        for key in ("up_loss_rate", "down_loss_rate", "changed_calibration"):
            self.assertIsNone(fixed[key])

    def test_paired_differences_in_percentage_points(self):
        ids = np.tile(np.arange(4), (2, 1))
        d = dict(image=np.arange(4), source=np.zeros(4, int))
        caps = np.tile([2, 6, 6, 4, 70], (2, 2, 1))
        a = np.tile([1, 0, 1], (2, 4, 1))
        b = np.tile([0, 1, -1], (2, 4, 1))
        out = e3.contrasts(d, ids, caps, {"fixed": a, "Risk": b}, False)
        for name, diff in (("accuracy", -100), ("harm", 100), ("utility", -200)):
            entry = out["Risk-fixed"][name]
            self.assertEqual(entry["estimate"], diff)
            self.assertEqual(entry["image95"], [diff, diff])
            self.assertEqual(entry["batch95"], [diff, diff])


if __name__ == "__main__":
    unittest.main()
