"""Run: python -B -m unittest discover -s tests -p test_ch4_arrival.py"""
import unittest

import numpy as np

from experiments.ch4.arrival import PAGE_BYTES, calibrate, route, simulate, trace_digest, verify_replay
from experiments.ch4.transport import Trajectory
from experiments.ch4.budget_replay import replay


class ArrivalTests(unittest.TestCase):
    def test_replay_requires_matching_pages_and_all_repetitions(self):
        traces = [Trajectory(np.zeros((2, 4, 8, 1), dtype=np.int32), 2)]
        cfg = dict(gpu="test", groups=4, layers_per_group=8, page_bytes=2048, kv_heads=8,
                   gemms=4, gemm_size=2048, repeats=2, torch="x", cuda="y")
        sample = dict(h2d_bytes=0, entry_wait_ms=.84, exposed_wait_ms=.87, wall_ms=10.)
        results = dict(median=sample, repeats=[sample, sample.copy()])
        cases = [dict(case=0, verified=True, batch=1, due_pct=100, updates=1, methods={"A": results})]
        run = dict(cfg, trajectory_sha256=trace_digest(traces), records=cases)
        expect = [dict(due_groups=4, modeled_incremental_bytes=0)]
        self.assertEqual(verify_replay(run, cfg, traces, expect)["charts_over_020_ms"], 1)
        with self.assertRaisesRegex(ValueError, "trajectory"):
            verify_replay(dict(run, trajectory_sha256="wrong"), cfg, traces, expect)
        results["repeats"][1]["h2d_bytes"] = PAGE_BYTES
        with self.assertRaisesRegex(ValueError, "diverged"):
            verify_replay(run, cfg, traces, expect)

    def test_holdout_never_enters_fit(self):
        points = [(10., .19), (20., .20), (30., .21), (40., .22), (50., .23)]
        folds, stats = calibrate(points)
        self.assertLess(stats["max_abs_error_ms"], 1e-12)
        self.assertEqual(stats["held_extrapolations"], 2)
        points[2] = (30., .225)
        perturbed, stats = calibrate(points)
        self.assertEqual(perturbed[2]["predicted_ms"], folds[2]["predicted_ms"])
        self.assertAlmostEqual(perturbed[2]["intercept_ms"], .18)
        self.assertAlmostEqual(perturbed[2]["ms_per_page"], .001)
        self.assertAlmostEqual(perturbed[2]["error_ms"], -.015)
        self.assertEqual(stats["thresholds"]["0.22"]["missed_late"], 1)

    def test_invalid_fits(self):
        for points in ([(1, .1), (2, .2)], [(1, .2)] * 4, [(1, .4), (2, .3), (3, .2)],
                       [(1, .1), (2, np.nan), (3, .3)]):
            with self.assertRaises(ValueError):
                calibrate(points)

    def test_clipping_preserves_best_pairs_and_capacity(self):
        old = np.zeros((2, 2, 4), dtype=bool)
        old[..., :2] = True
        s = np.array([[[.01, .02, .1, .2], [0, 0, .3, .4]],
                      [[.02, .03, .5, .1], [.3, .4, 0, 0]]])
        new, added, skipped = route(old, s, 2, 1)
        self.assertTrue((new.sum(-1) == 2).all())
        self.assertTrue(new[0, 1, 3] and new[1, 0, 2])
        np.testing.assert_array_equal(added, [1, 1])
        np.testing.assert_array_equal(skipped, [1, 1])
        frozen, _, skipped = route(old, s, 2, 0)
        np.testing.assert_array_equal(frozen, old)
        np.testing.assert_array_equal(skipped, [2, 2])

    def test_replay_without_deadline_and_tight_limit(self):
        rng = np.random.default_rng(52)
        trace = rng.uniform(0, .04, (66, 4, 2, 8, 12)).astype(np.float32)
        fold = dict(intercept_ms=.18, ms_per_page=.001, training_min_pages=7,
                    training_max_pages=20)
        ref = replay(trace, k=4, stride=20)["methods"]
        unbounded = simulate(trace, 4, fold, None)
        self.assertEqual(unbounded["added"], ref["shared"]["added"])
        self.assertEqual(unbounded["modeled_incremental_bytes"], ref["shared"]["added"] * PAGE_BYTES)
        self.assertAlmostEqual(unbounded["coverage_pct"], ref["shared"]["coverage_pct"])
        self.assertEqual(unbounded["due_groups"], 12)
        tight = simulate(trace, 4, fold, .183)
        self.assertEqual(tight["deadline_page_cap"], 3)
        self.assertEqual(tight["added"], 36)
        self.assertEqual(tight["outside_calibration_groups"], 12)
        none = simulate(trace, 4, fold, .10)
        self.assertEqual(none["fully_skipped_groups"], 12)
        self.assertEqual(none["nonempty_groups"], 0)
        self.assertAlmostEqual(none["coverage_pct"], ref["turn_only"]["coverage_pct"])
