"""Synthetic tests for exact replay, control strata, joint perturbation and timing."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from experiments.ch4 import robust_features as r


def features():
    rng = np.random.default_rng(4)
    def x(n):
        return dict(length=rng.random((n, 1)), early=rng.random((n, 12)),
                    directory=rng.random((n, 11)))
    return x(80), x(40), rng.integers(0, 2, (80, 4))


class RobustFeatureTests(TestCase):
    def test_exact_reconstruction_before_analysis(self):
        x, z, y = features()
        with threadpool_limits(limits=1):
            ref = r.ub.fit(x, y, z)
            fit = r.rebuild(x["directory"], y)
            r.verify(fit, z["directory"], ref)
            ref["M3"][-1, 9, 2] += 1e-11
            with self.assertRaisesRegex(ValueError, "M3"):
                r.verify(fit, z["directory"], ref)

    def test_constant_heads_and_timing(self):
        x, z, y = features()
        fit = r.rebuild(x["directory"], y*0)
        with patch.object(r, "REPEATS", 3), patch.object(r, "WARMUP", 2):
            for name in r.MODELS:
                self.assertFalse(r.predict(fit, name, z["directory"]).any())
                timing = r.profile(fit, name, x["directory"])
                self.assertEqual(set(timing["batch_us_p50_p95"]), set(map(str, r.SIZES)))
                for lo, hi in timing["batch_us_p50_p95"].values():
                    self.assertGreaterEqual(hi, lo)
                    self.assertGreater(lo, 0)

    def test_ties_and_reversals(self):
        gap = np.array([.9, .4, .4, .55, .55, .5, .05])
        delta = np.array([1, 0, -1, 1, 0, -1, 0])
        source = np.array(["A"]*3+["B"]*4)
        metrics = r.metrics(np.stack((gap, gap*0)), delta, source)
        within = r.ub.dx.auc_parts(gap[None], delta > 0, source)["same_source"]
        self.assertAlmostEqual(metrics["auc"][0], roc_auc_score(delta > 0, gap))
        self.assertAlmostEqual(metrics["within_auc"][0], within["auc"])
        self.assertAlmostEqual(metrics["net_mse"][0], np.mean((gap-delta)**2))
        self.assertEqual(metrics["within_auc"][1], .5)
        self.assertEqual(metrics["auc"][1], .5)

    def test_training_clusters_and_rank_control(self):
        x, z, _ = features()
        train = x["directory"]
        train[:, 5] = -train[:, 4]
        groups, _ = r.blocks(train)
        self.assertEqual(groups["cluster_top083"], [4, 5])
        dev = z["directory"]
        source = np.arange(len(dev)) % 2
        dev[:, 0] = source
        out = r.association(train, dev, np.arange(len(dev)), source,
                            np.arange(len(dev)) % 3-1, groups)
        self.assertAlmostEqual(out["mass"]["source_eta2"], 1)
        self.assertIsNone(out["mass"]["adjusted_net"])
        self.assertIsNone(out["mass"]["adjusted_rescue"])
        self.assertEqual(len(out["cumulative"]["direction"]), 4)

    def test_joint_shuffle_and_mean_replacement(self):
        x, z, _ = features()
        x, z = x["directory"], z["directory"]
        n = len(z)
        source, length = np.arange(n) % 2, np.arange(n)
        orders = r.shuffles(source, length, np.array([10, 20, 30]))
        for idx in orders["source_length"]:
            np.testing.assert_array_equal(np.sort(idx), length)
            np.testing.assert_array_equal(source[idx], source)
            np.testing.assert_array_equal(length[idx]//10, length//10)
        delta = np.arange(n) % 3-1
        seen = []
        def constant(fit, name, a):
            seen.append(a.reshape(-1, n, 11).copy())
            return np.zeros((len(a), 4))
        with patch.object(r, "predict", side_effect=constant):
            r.importance(None, "M1", x, z, delta, source, [0, 3],
                         dict(auc=.5, within_auc=.5, net_mse=0.), orders)
        np.testing.assert_allclose(seen[0][0][:, [0, 3]], np.tile(x[:, [0, 3]].mean(0), (n, 1)))
        for shuffled, order in zip(seen[1:], orders.values(), strict=True):
            np.testing.assert_array_equal(shuffled[:, :, [0, 3]], z[:, [0, 3]][order])
            np.testing.assert_array_equal(shuffled[:, :, 1], np.tile(z[:, 1], (len(order), 1)))

    def test_resume_and_corruption(self):
        with TemporaryDirectory() as folder, patch.object(r, "OUT", Path(folder)/"trial.json"):
            r._checkpoint("a", dict(stamp="a", foo=4))
            self.assertEqual(r._checkpoint("a")["foo"], 4)
            self.assertIsNone(r._checkpoint("b"))
            r.OUT.write_text('{"checksum":"changed","stamp":"a"}', encoding="utf8")
            with self.assertRaisesRegex(ValueError, "Corrupt"):
                r._checkpoint("a")


if __name__ == "__main__":
    main()
