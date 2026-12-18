"""Synthetic CPU checks for source budgets, independent AUC strata, and checkpoint integrity."""
import tempfile
from pathlib import Path
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np
from sklearn.metrics import roc_auc_score

from experiments.ch4 import directory_experiment as dx


class ExperimentTests(TestCase):
    def test_conditional_ranks(self):
        data = np.array([[1., .5, 1., 0.], [1., 1., 0., 0.]])
        event = np.array([1, 0, 0, 1])
        source = np.array(["x", "x", "y", "y"])
        result = dx.auc_parts(data, event, source)
        self.assertEqual(result["same_source"]["pairs"], 2)
        self.assertEqual(result["cross_source"]["pairs"], 2)
        empirical = np.mean([roc_auc_score(event, row) for row in data])
        self.assertAlmostEqual(sum(r["auc"]*r["pairs"] for r in result.values())/4, empirical)
        self.assertIsNone(dx.auc_parts(data, event, np.repeat("x", 4))["cross_source"]["auc"])

    def test_gain_error_and_reversals(self):
        y = np.array([[0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 0, 0]])
        costs = np.tile([1, 2, 4, 6], (3, 1))
        scores = {"lr_D2_rescue": np.array([[0, 0, 0, .1], [0, 0, 0, .9], [0, 0, 0, .2]]),
                  "lr_D2_net": y.astype(float)}
        report = dx.gains(scores, y, costs, [{"dataset": "VQAv2"}]*3)
        self.assertEqual((report["rescues"], report["reversals"]), (1, 1))
        self.assertEqual(report["methods"]["lr_D2_net"]["net_mse"], 0)
        rescue = report["methods"]["lr_D2_rescue"]
        self.assertAlmostEqual(rescue["rescue_brier"], .02)
        self.assertEqual(rescue["auc"], 1)
        self.assertNotIn("net_mse", rescue)

    def test_strict_source_caps(self):
        rows = [{"dataset": ds, "image": n} for n, ds in enumerate(["DocVQA", "VQAv2", "ChartQA"])]
        k = np.array([[1, 2, 3, 4], [1, 2, 3, 4], [1, 3, 4, 5]])
        values = {"lr_D2": np.array([[0, 0, 1, 1], [1, 0, 0, 0], [0, 1, 0, 0]])}
        mixed, _ = dx.allocate(k, k*32, values, rows, 1, "mixed")
        self.assertEqual(mixed["lr_D2"][0].tolist(), [2, 0, 1])
        for layout in ("within_source", "regrouped"):
            choices, p = dx.allocate(k, k*32, values, rows, 1, layout)
            self.assertTrue((choices["lr_D2"] == 1).all())
            self.assertTrue((p[:, 1] == 1).all())
        limited, _ = dx.allocate(k, k*32+np.array([[16], [0], [0]]), values, rows, 1, "mixed")
        self.assertTrue((limited["lr_D2"][:, 0] <= 1).all())

    def test_batch_weights(self):
        delta = np.array([1., 0., 0., 0.])
        groups = [np.array([0]), np.array([1, 2, 3])]
        metrics = dx.contrasts(delta, np.array([[0, 1, 2, 3]]), groups, np.array([[0, 1]]))
        self.assertEqual(metrics["delta_pp"], 25.)
        self.assertEqual(metrics["batch_ci"], [25., 25.])
        self.assertEqual(metrics["image_ci"], [25., 25.])

    def test_cache_rejects_mutation(self):
        fake = np.ones((len(dx.SEEDS), 3, 4))
        with tempfile.TemporaryDirectory() as temp, patch.object(dx.heads, "fit", return_value={"x": fake}) as fit:
            folder = Path(temp)
            args = (np.zeros((3, 4)),)
            _, stamp = dx.checked_fit(1, args, folder)
            _, replay = dx.checked_fit(1, args, folder)
            self.assertEqual(stamp, replay)
            self.assertEqual(fit.call_count, 1)
            path, = folder.glob("*.npz")
            with np.load(path, allow_pickle=False) as saved:
                changed = dict(saved)
            changed["x"][0, 1, 0] = 0
            np.savez(path, **changed)
            with self.assertRaisesRegex(ValueError, "corruption"):
                dx.checked_fit(1, args, folder)


if __name__ == "__main__":
    main()
