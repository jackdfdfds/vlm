"""Synthetic tests for the frozen mixed-request replay and paired inference."""
import itertools
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments.ch4 import robust_replay as r, robust_report as report


def population():
    # Only the last source contains singletons. Tie many visual lengths.
    image = np.r_[np.repeat(np.arange(120), 2), np.arange(120, 180)]
    return dict(image=image, source=np.repeat(np.arange(5), 60), visual=200+4*(image % 7))


class TestReplay(unittest.TestCase):
    def test_nearest_feasible_including_ties_and_endpoints(self):
        costs = np.array([[2, 4, 8, 11], [1, 3, 5, 10], [2, 4, 6, 8]])
        for peak in (2, 5, 8, 11):
            attainable = {sum(x) for x in itertools.product(*costs) if max(x) <= peak}
            for target in range(35):
                self.assertEqual(r.reachable(costs, peak, target),
                                 min(attainable, key=lambda k: (abs(k-target), k)))
        with self.assertRaises(ValueError):
            r.reachable(costs, 1, 10)

    def test_alignment_and_dual_caps(self):
        self.assertEqual([r.width(256, 20, 59, rate) for rate in r.REAL], [6, 13, 19, 32])
        with self.assertRaises(ValueError):
            r.width(257, 20, 59, "30")
        k = np.array([[1, 3, 5, 8], [1, 2, 3, 5]])
        base = np.array([1, 8])*r.BYTES
        d = dict(k=k, base=base, kv=base[:, None]+k*r.BYTES, virtual=np.zeros((2, 8), int))
        d["virtual"][:, r.RATES.index("20")] = [3, 2]
        cost, want, peak, mem = r.constraints(d, np.arange(2), "20", "local")
        self.assertEqual((want, peak, mem), (5, 3, 10*r.BYTES))
        # Second request at K=3 fits the page limit but violates the memory limit.
        self.assertGreater(cost[1, 2], peak)
        self.assertEqual(cost[0, 1], 3)
        cost, want, peak, mem = r.constraints(d, np.arange(2), "20", "wide")
        self.assertEqual((want, peak, mem), (5, 8, 13*r.BYTES))
        np.testing.assert_array_equal(cost, k)

    def test_grouping_and_source_shares(self):
        data = population()
        for seed in r.SEEDS:
            for scene in r.SCENES:
                batches = r.layout(data, scene, 20, seed)
                idx = np.concatenate(batches)
                self.assertEqual(len(set(idx)), len(idx))
                counts = np.bincount(data["source"][idx], minlength=5)
                self.assertEqual(counts.tolist(), r.quotas(scene, seed))
                for g in batches:
                    self.assertTrue(19 <= len(g) <= 21)
                    per_image = np.bincount(data["image"][g], minlength=180)[:120]
                    self.assertFalse((per_image == 1).any())
                    src = np.bincount(data["source"][g], minlength=5)
                    if scene.startswith(("S2_", "S3_", "S4_")):
                        key, share = scene.split("_")
                        group = {"S2": [0], "S3": [1, 4], "S4": [2, 3]}[key]
                        self.assertEqual(len(g), 20)
                        self.assertEqual(src[group].sum()*100, int(share)*len(g))
                    elif scene == "S5":
                        self.assertEqual(src[4], 1)
                    elif scene == "S7_split":
                        self.assertEqual(np.count_nonzero(src), 1)
                if scene.startswith("S8"):
                    self.assertTrue(np.all(np.diff(data["visual"][idx]) >= 0))

    def test_same_sample_across_caps_and_batch_sizes(self):
        data = population()
        for seed in r.SEEDS:
            for scene, sizes in (("S1", r.SIZES), ("S8", (20,))):
                ref = r.layout(data, scene, 20, seed)
                for size in sizes:
                    groups = r.layout(data, scene, size, seed)
                    self.assertTrue(all(abs(len(g)-size) <= 1 for g in groups))
                    np.testing.assert_array_equal(np.concatenate(groups), np.concatenate(ref))
            for g, h in zip(ref, r.layout(data, "S8_wide", 20, seed), strict=True):
                np.testing.assert_array_equal(g, h)

    def test_unknown_design_or_broken_pair_rejected(self):
        data = population()
        for name, size in (("unknown", 20), ("S1", 15), ("S2_40", 10)):
            with self.assertRaises(ValueError):
                r.layout(data, name, size, 42)
        data["image"][0] = 999
        with self.assertRaises(ValueError):
            r.layout(data, "S1", 20, 42)

    def test_resume_rejects_modified_values_or_incompatible_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root/"input.npz"
            _, seal = r.artifact(path, {"a": np.arange(4)})
            job = r.job_list()[0]
            checkpoint = root/f"{r.key(job)}-42.npz"
            with patch.object(r, "folder", return_value=root):
                r.artifact(checkpoint, {"stamp": np.array("wrong")})
                with self.assertRaisesRegex(ValueError, "Incompatible"):
                    r.worker((job, 42))
                good = r.fingerprint([r.config(), seal, job, 42])
                r.artifact(checkpoint, {"stamp": np.array(good)})
                self.assertFalse(r.worker((job, 42)))
            np.savez(path, a=np.arange(4)+1, seal=seal)
            with self.assertRaisesRegex(ValueError, "Changed checkpoint"):
                r.artifact(path)

    def test_unique_jobs_and_no_interpolated_tiers(self):
        jobs = r.job_list()
        self.assertEqual(len(jobs), 56)
        self.assertEqual(len(set(map(r.key, jobs))), len(jobs))
        self.assertEqual(len(set(r.SEEDS)), 10)
        self.assertEqual(r.REAL, ("8.3", "20", "30", "50"))


class TestPairedInference(unittest.TestCase):
    def test_duplicate_layouts_do_not_add_independent_images(self):
        ids = np.array([[0, 0, 1, 1, 2, 3]])
        src = np.array([[0, 0, 0, 0, 1, 1]])
        values = np.array([[1, 1, 0, 0, 0, 1]])[:, :, None]
        orig = report.repeated_image_draws(ids, src, values)
        repeated = report.repeated_image_draws(*(np.repeat(a, 10, axis=0) for a in (ids, src, values)))
        np.testing.assert_allclose(orig, repeated)
        self.assertGreater(orig.std(), .1)

    def test_batch_bootstrap_keeps_layouts_separate(self):
        caps = np.array([[[2], [3]], [[1], [4]]])
        values = np.array([np.zeros(5), np.ones(5)])[:, :, None]
        draws = report.batch_draws(caps, values).ravel()
        np.testing.assert_array_equal(draws, np.repeat([0, 1], report.DRAWS//2))

    def test_identical_and_overlapping_panels(self):
        x = {0: {1: [2, 2], 2: [0, 2]}, 1: {3: [1, 2]}}
        self.assertEqual(report.mixture_contrast(x, x), dict(delta_pp=0., image_ci=[0., 0.]))
        y = {0: {1: [2, 2], 2: [0, 2]}, 1: {3: [0, 2]}}
        contrast = report.mixture_contrast(x, y)
        self.assertAlmostEqual(contrast["delta_pp"], 100/6)
        np.testing.assert_allclose(contrast["image_ci"], [100/6]*2)
        self.assertEqual(report.comparison_reference("S8_wide"), "S1_wide")
        self.assertEqual(report.comparison_reference("S8"), "S1")
        self.assertEqual(report.comparison_reference("S3_80"), "S1_60")

    def test_auc_ties_and_no_positive_layout(self):
        score = np.array([[1, 1, 2], [0, 1, 2]])
        event = np.array([[True, False, True], [False]*3])
        self.assertEqual(report.auc(score, event), dict(mean=.75, defined_seeds=1))
        self.assertIsNone(report.auc(score, ~np.ones_like(event))["mean"])


if __name__ == "__main__":
    unittest.main()
