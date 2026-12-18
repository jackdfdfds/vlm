"""Synthetic paired-resource checks, with all experiment I/O mocked."""
from contextlib import ExitStack
import unittest
from unittest.mock import patch

import numpy as np

from experiments.ch4 import risk_cost as rc


def layout():
    # Two images, two questions per image. The second layout swaps the two batches.
    ids = np.array([[0, 1, 2, 3], [2, 3, 0, 1]])
    caps = np.tile([2, 6, 6, 4, 50], (2, 2, 1))
    return ids, ids//2, np.zeros_like(ids), caps


class TestRiskCost(unittest.TestCase):
    def test_ratios_of_totals_and_paired_cluster_intervals(self):
        ids, image, source, caps = layout()
        left = np.array([[0, 1, 11], [1, 1, 11], [1, 3, 13], [1, 3, 13]])[ids]
        right = np.array([[0, 2, 12], [0, 2, 12], [1, 8, 18], [1, 8, 18]])[ids]
        result = rc.paired(image, source, caps, left, right)
        for metric, estimate, interval in (
                ("accuracy_pp", 25., [0., 50.]),
                ("saved_refill_pct", 60., [50., 62.5]),
                ("saved_resident_pct", 20., [100/12, 500/18])):
            self.assertAlmostEqual(result[metric]["estimate"], estimate)
            for field in ("image95", "batch95"):
                np.testing.assert_allclose(result[metric][field], interval)
        # Reversing cost comparisons changes both sign and denominator.
        reverse = rc.paired(image, source, caps, right, left)
        self.assertAlmostEqual(reverse["accuracy_pp"]["estimate"], -25)
        self.assertAlmostEqual(reverse["saved_refill_pct"]["estimate"], -150)
        self.assertAlmostEqual(reverse["saved_resident_pct"]["estimate"], -25)
        left[:, :, 1] *= 212992
        right[:, :, 1] *= 212992
        self.assertEqual(result, rc.paired(image, source, caps, left, right))

    def test_rearrangements_do_not_create_independent_images(self):
        _, image, source, caps = layout()
        right = np.tile([0, 3, 7], (2, 4, 1))
        left = right.copy()
        left[0, :, 0] = 1
        diff = rc.paired(image, source, caps, left, right)["accuracy_pp"]
        np.testing.assert_allclose(diff["image95"], [50, 50])
        np.testing.assert_allclose(diff["batch95"], [0, 100])
        # One image per source: source-stratified resampling cannot change the mean.
        left[:, :, 0] = image
        right[:, :, 0] = 1-image
        diff = rc.paired(image, image, caps, left, right)["accuracy_pp"]
        np.testing.assert_allclose(diff["image95"], [0, 0])
        np.testing.assert_allclose(diff["batch95"], [-100, 100])

    def test_strict_budget_can_have_nonzero_image_interval(self):
        _, image, source, caps = layout()
        # Each batch keeps both images intact, offsetting opposite changes in K.
        caps = np.tile([4, 12, 12, 4, 10], (2, 1, 1))
        right = np.stack([np.ones_like(image), 2+2*image, 8+2*image], axis=-1)
        left = right.copy()
        left[..., 1:] += (1-2*image)[..., None]
        diff = rc.paired(image, source, caps, left, right)["saved_refill_pct"]
        self.assertEqual(diff["estimate"], 0)
        np.testing.assert_allclose(diff["batch95"], [0, 0])
        np.testing.assert_allclose(diff["image95"], [-50, 25])

    def test_bad_geometry_and_zero_refill_rejected(self):
        _, image, source, caps = layout()
        left = np.tile([1, 3, 9], (2, 4, 1))
        for column in (1, 2):
            right = left.copy()
            right[0, 0, column] = 0
            with self.assertRaises(ValueError):
                rc.paired(image, source, caps, left, right)
        with self.assertRaises(ValueError):
            rc.paired(image, source, caps, left[..., :2], left[..., :2])

    def test_nonfinite_metrics_and_nonbinary_outcomes_rejected(self):
        _, image, source, caps = layout()
        left = np.tile([1., 3., 9.], (2, 4, 1))
        for column, value in ((0, 2), (0, .6), (1, np.nan), (1, -1), (2, np.inf)):
            right = left.copy()
            right[0, 0, column] = value
            for a, b in ((left, right), (right, left)):
                with self.assertRaises(ValueError):
                    rc.paired(image, source, caps, a, b)

    def test_layout_must_cover_each_observation_once(self):
        _, image, source, caps = layout()
        left = np.tile([1, 3, 9], (2, 4, 1))
        incomplete = caps.copy()
        incomplete[1, 0, 0] -= 1
        empty = caps.copy()
        empty[0, :, 0] = [0, 4]
        for bad in (caps.astype(float), caps[:1], caps[0], caps[:, :, :0], incomplete, empty):
            with self.assertRaises(ValueError):
                rc.paired(image, source, bad, left, left)
        with self.assertRaises(ValueError):
            rc.paired(image, source[:1], caps, left, left)

    def replay(self, *, mismatch=None):
        ids, _, source, _ = layout()
        pages = np.tile([[1, 2, 3, 4], [2, 4, 5, 8]], (2, 1))
        data = dict(k=pages, kv=(pages+1)*212992, source=source[0], image=ids[0])
        y = np.tile([[0, 0, 0, 1], [1, 0, 1, 1]], (2, 1))
        seals = ["a", "b"]
        seal = rc.r.fingerprint(seals)
        log = dict(protocol="lock", stamp="fixture", allocations={"S1-20": seal, "S1-30": seal})
        panels = {}
        artifacts = {}
        for j, (route, acc, mean) in enumerate((([3, 0], 1., 3.), ([3, 1], .5, 4.)), 1):
            panel = rc.run.panel_id("S1", j)
            metrics = dict(accuracy=acc, mean_k=mean, mean_kv_mib=(mean+1)*212992/2**20)
            panels[panel] = dict(methods={"Risk": metrics})
            for i, order in enumerate(ids):
                caps = np.tile([2, 2*mean, 2*mean, pages[1, j], data["kv"][1, j]], (2, 1)).astype(int)
                block = dict(order=order, caps=caps, Risk=np.tile(route, 2))
                artifacts[f"{panel}-{i}.npz"] = block, seals[i]
        if mismatch == "seal":
            log["allocations"]["S1-20"] = "other"
        if mismatch in ("mean_kv_mib", "mean_k", "accuracy"):
            panels["S1-20"]["methods"]["Risk"][mismatch] += .5
        summary = {"fixture": True}
        fresh = dict(selected="Risk", blind=dict(fingerprint="blind"), generation=summary, panels=panels)
        records = {rc.run.FRESH: (fresh, "fresh"), rc.run.LOCK: (dict(selected="Risk"), "lock"),
                   rc.run.LOCAL/"blind.json": (log, "blind")}
        with ExitStack() as mocks:
            mocks.enter_context(patch.object(rc.run, "read", side_effect=records.__getitem__))
            mocks.enter_context(patch.object(rc.fc, "blind", return_value=({}, data, {})))
            mocks.enter_context(patch.object(rc.fc, "grade", return_value=(y, summary)))
            mocks.enter_context(patch.object(rc.r, "SEEDS", (0, 1)))
            mocks.enter_context(patch.object(rc.r, "artifact", side_effect=lambda p: artifacts[p.name]))
            publish = mocks.enter_context(patch.object(rc.run, "publish", return_value={"fingerprint": "ok"}))
            mocks.enter_context(patch("builtins.print"))
            rc.main()
        publish.assert_called_once()
        return publish.call_args.args[1]

    def test_all_five_observed_tier_comparisons(self):
        out = self.replay()
        self.assertEqual(out["fresh"], "fresh")
        comparisons = out["comparisons"]
        self.assertEqual(len(comparisons), 5)
        for left, right, delta, k, ref in ((20, 20, 100, 3, 3), (20, 30, 50, 3, 4), (20, 50, 0, 3, 6),
                                          (30, 30, 0, 4, 4), (30, 50, -50, 4, 6)):
            row = comparisons[f"risk_{left}_vs_fixed_{right}"]
            self.assertEqual(row["accuracy_pp"]["estimate"], delta)
            self.assertAlmostEqual(row["saved_refill_pct"]["estimate"], 100*(1-k/ref))
            self.assertAlmostEqual(row["saved_resident_pct"]["estimate"], 100*(1-(k+1)/(ref+1)))

    def test_mismatched_route_hash_rejected(self):
        with self.assertRaisesRegex(ValueError, "allocations"):
            self.replay(mismatch="seal")

    def test_totals_must_match_official_accuracy_pages_and_residency(self):
        for key in ("accuracy", "mean_k", "mean_kv_mib"):
            with self.assertRaisesRegex(ValueError, "official result"):
                self.replay(mismatch=key)


if __name__ == "__main__":
    unittest.main()
