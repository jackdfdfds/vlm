"""CPU-only tests. No private answers or GPU output are required."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits

from experiments.ch4 import instruct_holdout as evaluation
from experiments.ch4 import instruct_lock as lock
from experiments.ch4.instruct_report import fit as pilot_fit
from experiments.ch4.test_instruct_stats import synthetic


def synthetic_predictions(n):
    rng = np.random.default_rng(42)
    pred = {key: rng.random((5, n, 4)) for key in evaluation.LEARNED}
    pred["prior"] = np.broadcast_to([.5, .6, .6, .8], (5, n, 4))
    return pred


class LockTest(unittest.TestCase):
    def test_seal_must_precede_scoring(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            with self.assertRaisesRegex(FileNotFoundError, "lock"):
                lock.lock(folder, "score")
            with self.assertRaisesRegex(FileNotFoundError, "train"):
                lock.lock(folder, "lock")
            path = folder/lock.DECISIONS
            p = {"a": np.eye(4), "b": "signature"}
            with self.assertRaises(FileNotFoundError):
                lock.freeze(path, p, verify_only=True)
            self.assertFalse(path.exists())
            first = lock.freeze(path, p)
            for changed in (dict(p, a=np.eye(4, dtype="f")), {"a": np.eye(4)},
                            dict(p, a=np.eye(4)[::-1]), dict(p, b="other")):
                with self.assertRaises(ValueError):
                    lock.freeze(path, changed)
            self.assertEqual(lock.freeze(path, p, verify_only=True), first)

    def test_projection_and_heads_reproduce_pilot(self):
        rng = np.random.default_rng(123)
        x = {n: rng.normal(size=(34, d)) for n, d in
             (("early", 11), ("length", 1), ("text", 10), ("directory", 11))}
        y = rng.integers(0, 2, size=(30, 4))
        train = {k: v[:30] for k, v in x.items()}
        test = {k: v[30:] for k, v in x.items()}
        with threadpool_limits(limits=1):
            heads, params = lock.fit(train, y)
            pred = lock.probabilities(heads, params["prior"], test)
            old = pilot_fit(x, y, np.arange(30), np.arange(30, 34), lock.SEEDS[0])
        self.assertEqual(set(pred), {*evaluation.LEARNED, "prior"})
        self.assertEqual(len(old), 18)
        for name, p in old.items():
            np.testing.assert_allclose(pred[name][0], p, atol=1e-12)
        np.testing.assert_allclose(pred["prior"][0, 0], y.mean(0))
        z = test["early"]/np.linalg.norm(test["early"], axis=1, keepdims=True)
        z = z @ params["early_projection"] + params["early_offset"]
        estimated = expit(z @ params["lr_early_W"][0].T + params["lr_early_b"][0])
        np.testing.assert_allclose(estimated, pred["lr_early"][0], atol=1e-12)
        with self.assertRaises(ValueError):
            lock.fit(x, y)

    def test_exact_budgets_and_curve(self):
        n = 30
        k = np.repeat([[1, 2, 3, 5, 10], [2, 4, 6, 8, 14], [1, 2, 4, 6, 12]], 10, axis=0)
        source = np.repeat(["ChartQA", "TabMWP", "VQAv2"], 10)
        tiers = np.arange(n) % 4
        pred = synthetic_predictions(n)
        lanes = lock.assignments(k, source, tiers, pred)
        y = np.eye(5, dtype=int)[tiers]
        for key, methods in lanes.items():
            weights = evaluation.comparison_weights(key, methods, k, source, y)
            self.assertIn("random", weights)
            self.assertIn("oracle", weights)
            self.assertEqual("oracle_cap" in weights, key in lock.POINTS)
            if key in lock.POINTS:
                j = 1 if key.endswith("20") else 2
                targets, peak = k[:, j], k[:, j].max()
            else:
                v = lock.SWEEP.index(key[6:])
                targets, peak = (k[:, v//2]+k[:, (v+1)//2])/2, 8
            for name, choices in methods.items():
                spent = k[np.arange(n), choices]
                self.assertLessEqual(spent.max(), peak)
                np.testing.assert_array_equal(spent.sum(1), np.full(5, targets.sum()))
                if key.startswith("source_"):
                    for tag in np.unique(source):
                        ids = source == tag
                        np.testing.assert_array_equal(spent[:, ids].sum(1), np.full(5, targets[ids].sum()))
        for p in ("R20", "R30"):
            with self.assertRaises(ValueError):
                evaluation.comparison_weights(p, {}, k, source, y)

    def test_gain_ranking_and_nonmonotone_labels(self):
        y = np.array([[0, 1, 1, 1], [1, 1, 0, 0], [0, 0, 0, 0], [1, 0, 1, 1]])
        p = np.stack([y, np.zeros_like(y)]).astype(float)
        stats = evaluation.gain_metrics(p, y, 0, 2)
        self.assertEqual((stats["gained"], stats["lost"], stats["informative_pairs"]), (1, 1, 1))
        self.assertEqual(stats["auc"], [1., .5])
        self.assertEqual(stats["pair_accuracy"], [1., .5])
        flat = evaluation.gain_metrics(p, np.zeros_like(y), 0, 2)
        self.assertIsNone(flat["auc"])
        self.assertIsNone(flat["pair_accuracy"])

    def test_all_stages_after_lock(self):
        rows, _ = synthetic()
        for i, row in enumerate(rows):
            row["k"] = [1, 2, 3, 4, 5]
            for j, lab in enumerate(lock.LABELS):
                row["results"][lab]["pcie_bytes"] = 0 if lab == "F" else 100*min(5, j+1)
        k = np.array([r["k"] for r in rows])
        source = np.array([r["dataset"] for r in rows])
        pred = synthetic_predictions(len(rows))
        choices = lock.assignments(k, source, np.arange(len(rows)) % 4, pred)
        arrays = dict(pred, k=k, source=source, fit_id="f", raw_sha256="r", features_sha256="a")
        with tempfile.TemporaryDirectory() as tmp, patch.object(
                evaluation, "OUT", Path(tmp)/"holdout.json"), patch.object(
                evaluation, "score_rows", return_value=(rows, np.zeros(len(rows), dtype=bool))), patch(
                "experiments.ch4.instruct_plot.plot"), patch("builtins.print"):
            evaluation.evaluate(None, None, choices, arrays, "decisions", {})
            report = json.loads(evaluation.OUT.read_bytes())
        self.assertEqual(len(report["y"]), 270)
        self.assertEqual(len(report["curve"]), 7)
        self.assertEqual(report["evidence"]["decisions"], "decisions")
        for i, label in ((0, "R083"), (-1, "R50")):
            for m in report["curve"][i]["methods"].values():
                self.assertAlmostEqual(m["accuracy"], report["fixed"][label]["accuracy"])
        self.assertEqual(set(report["points"]), set(lock.POINTS))
        self.assertFalse(report["gate"]["proceed"])


if __name__ == "__main__":
    unittest.main()
