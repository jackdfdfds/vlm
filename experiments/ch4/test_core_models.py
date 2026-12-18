"""No benchmark data needed. Synthetic score, allocation and inference regressions."""
import unittest
from unittest.mock import patch

import numpy as np

from experiments.ch4 import core_models as cm, core_replay as cr, core_report as report
from experiments.ch4 import robust_replay as rr


class TestModelControls(unittest.TestCase):
    def test_first_correct_or_never_and_signed_downturns(self):
        rows = np.array([[1, 0, 1, 0], [0, 1, 1, 1], [0, 0, 1, 0],
                         [0, 0, 0, 1], [0, 0, 0, 0]], dtype=np.uint8)
        np.testing.assert_array_equal(cm.labels(rows), np.arange(5))
        self.assertEqual(cm.monotonicity(rows)["nonmonotone"], 2)
        # One row with multiple losses still counts once.
        self.assertEqual(report.masks(rows)["nonmonotone"].sum(), 2)
        self.assertEqual(report.masks(rows)["never"].sum(), 1)
        for bad in (rows[:, :3], rows + 1):
            with self.assertRaises(ValueError):
                cm.labels(bad)

    def test_missing_class_and_never_are_not_highest_tier(self):
        p = cm.cumulative([0, 2, 4], np.array([[.2, .3, .5], [0., 0., 1.]]))
        np.testing.assert_allclose(p, [[.2, .2, .5, .5], [0.]*4])

    def test_train_thresholds_including_top_p_boundary(self):
        train = np.zeros((5, 11))
        train[:, 1] = np.arange(5)/4
        train[:, 4:8] = [.1, .3, .7, .9]
        limits = cm.calibrate(train)
        self.assertEqual(limits, dict(entropy=[.25, .50, .75], mass=.50))
        dev = train.copy()
        dev[:, 4:8] = [[.5, .6, .7, .8], [.1, .5, .6, .7], [.1, .4, .6, .8],
                       [.1, .2, .3, .5], [.1, .2, .3, .4]]
        for key in ("C4", "C5"):
            np.testing.assert_array_equal(cm.rule(key, dev, limits).argmax(1), [0, 1, 2, 3, 3])
        with self.assertRaises(ValueError):
            cm.calibrate(train[:, :10])

    def test_shuffled_rows_stay_in_panel_and_length_block(self):
        src = np.repeat(np.arange(3), 20)
        visual = np.arange(60)[::-1]
        ids = np.arange(40)
        for conditional in (True, False):
            ix = cm.shuffle(src, visual, ids, 42, conditional)
            np.testing.assert_array_equal(np.sort(ix[:40]), ids)
            np.testing.assert_array_equal(ix[40:], np.arange(40, 60))
            self.assertGreater((ix[:40] != ids).sum(), 20)
            if conditional:
                np.testing.assert_array_equal(ix//10, np.arange(60)//10)
        self.assertFalse(np.array_equal(ix, cm.shuffle(src, visual, ids, 123, True)))

    def test_train_only_projection_and_diagnostic_sources(self):
        rng = np.random.default_rng(121)
        x = dict(length=rng.normal(size=(80, 1)), directory=rng.normal(size=(80, 11)),
                 source=np.eye(5)[np.arange(80) % 5])
        y = rng.integers(2, size=(80, 4))
        score, _ = cm.predictors(x, y)
        z = {k: v[:12].copy() for k, v in x.items()}
        other = dict(z, source=np.roll(z["source"], 1, axis=1))
        for name in ("F0", "F1", "F4", "F5", "C6"):
            np.testing.assert_allclose(score(name, z), score(name, other))
        self.assertFalse(np.array_equal(score("F2", z), score("F2", other)))
        self.assertTrue((np.diff(score("C6", z), axis=1) >= 0).all())
        np.testing.assert_allclose(score("F0", z)[0], y.mean(0))
        moved = dict(z, directory=z["directory"].copy())
        moved["directory"][0] += 1000
        for name in cm.FEATURES:
            np.testing.assert_allclose(score(name, z)[1:], score(name, moved)[1:])
        perm = rng.permutation(12)
        np.testing.assert_allclose(score("F4", z)[perm], score("F4", {k: v[perm] for k, v in z.items()}))

    def test_release_stamp_depends_on_model_and_layout(self):
        job = cr.JOBS[0]
        self.assertNotEqual(cr.stamp(job, 42, "up", "model"), cr.stamp(job, 42, "up", "changed"))
        self.assertNotEqual(cr.stamp(job, 42, "up", "model"), cr.stamp(job, 42, "changed", "model"))
        self.assertNotEqual(cr.stamp(job, 42, "up", "model"), cr.stamp(job, 123, "up", "model"))


class TestCoreAccounting(unittest.TestCase):
    def test_main_family_is_prespecified_and_exploration_unadjusted(self):
        self.assertEqual(set(cr.PRIMARY), {"F5-F1", "F7-F3", "C7-C6", "A6-A3", "A6-A4"})
        d = dict(image=np.repeat([0, 1], 2), source=np.array([0]*4))
        ids = np.tile(np.arange(4), (10, 1))
        caps = np.tile(np.array([[2], [2]]), (10, 1, 1))
        hits = {name: np.zeros_like(ids) for name in
                ("A1", "A2", "A3", "A4", "A5", "A6", "A7", "A3_slack", "A4_slack",
                 "A5_slack", "A6_slack", "A7_slack")}
        hits["A6"] = (ids < 2).astype(float)
        out = report.contrasts(d, ids, caps, hits, True)
        self.assertEqual(out["A6-A3"]["estimate"], 50.)
        self.assertEqual(out["A6-A3"]["wins"], 10)
        self.assertEqual(out["A6-A3"]["bonferroni_batch"], [0., 100.])
        self.assertNotIn("bonferroni_image", out["A6-A5"])
        self.assertNotIn("bonferroni_batch", report.contrasts(d, ids, caps, hits, False)["A6-A3"])

    def test_no_outcomes_passed_to_new_solvers_and_dual_peak(self):
        k = np.array([[1, 2, 3, 4], [1, 2, 3, 4]])
        v = np.array([[0., .01, 1., 1.], [0., .05, .9, .9]])
        # First request cannot use tier 3 despite its predicted gain.
        d = dict(k=k, kv=np.array([[1, 3, 6, 7], [1, 2, 3, 4]]))
        block = dict(order=np.arange(2), caps=np.array([[2, 4, 4, 3, 4]]))
        a = cr.solve(d, {"F4": v}, block, ("S1", 5, "20", "local"), 42)
        for name, z in a.items():
            self.assertLessEqual(z[0], 1)
            spent = k[np.arange(2), z].sum()
            self.assertLessEqual(spent, 4)
            if not name.endswith("_slack"):
                self.assertEqual(spent, 4)
        with patch.object(cr.alloc, "solve", return_value=np.array([3, 3])):
            with self.assertRaises(ValueError):
                cr.solve(d, {"F4": v}, block, ("S1", 5, "20", "local"), 42)

    def test_flexibility_under_upper_bound_requires_feasible_companions(self):
        k = np.array([[2, 4, 6, 7], [3, 4, 6, 7], [3, 4, 6, 7]])
        data = dict(k=k, kv=np.array([[2, 4, 6, 7], [3, 4, 6, 7], [3, 9, 10, 11]]))
        caps = np.array([[[3, 9, 9, 6, 6]]])
        out = report.at_most_space(data, np.arange(3)[None, :], caps)
        self.assertEqual(out["flexible_by_seed"], [1])
        caps[:, :, 2] = 7
        with self.assertRaises(ValueError):
            report.at_most_space(data, np.arange(3)[None, :], caps)

    def test_fractional_random_hits_and_downgrade_denominator(self):
        k = np.tile([1, 2, 3, 4], (2, 1))
        data = dict(k=k, kv=k*rr.BYTES, y=np.array([[0, 1, 1, 0], [1, 1, 1, 1]]),
                    scores=np.ones((len(rr.METHODS), 2, 4))*.5,
                    source=np.array([0, 0]), task=np.array(["count", "scene"]))
        ids = np.array([[0, 1], [1, 0]])
        caps = np.tile([[2, 4, 4, 3, 3*rr.BYTES]], (2, 1, 1))
        random = np.broadcast_to([.5, 0., .5, 0.], (2, 2, 4))
        lanes = np.ones_like(ids)
        routes = {"C2": None, "C7": lanes, "C9": lanes}
        with patch.object(report, "paired_swaps", return_value={}):
            table, _ = report.check_and_measure(data, ids, caps, routes, random, 1)
        self.assertEqual(table["C2"]["correct"], 1.5)
        self.assertEqual(table["C2"]["peak_k"], 3)
        self.assertEqual(table["C2"]["downgrade"]["rate"], .25)
        self.assertEqual(table["C2"]["downgrade"]["conditional"], .5)
        self.assertEqual(table["C2"]["utilization"], 1.)


if __name__ == "__main__":
    unittest.main()
