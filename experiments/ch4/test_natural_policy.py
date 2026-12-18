"""Synthetic offline checks. No real inputs, model weights or references required."""
import itertools
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from experiments.ch4 import natural_policy as policy


class AllocationTests(unittest.TestCase):
    def test_replay_fallback(self):
        items = [dict(question="Copy the six prices."), dict(question="Who signed it?")]
        high = dict(lr_early=np.array([[.4, .7, .72], [.3, .5, .8]]))
        choices = policy.fallback_choices(items, high)
        self.assertEqual(choices["multi_copy"].tolist(), [True, False])
        self.assertEqual(choices["lr_early"].tolist(), [False, True])
        def lane(k, correct):
            return dict(correct=correct, k=k, pcie_bytes=k*1024, live_visual_kv_mb=k+1,
                        differs_from_full=not correct)
        rows = [dict(dataset="A", results={"all_pages": lane(5, 1), "F": lane(5, 1),
                                           "R50": lane(3, i)}) for i in (0, 1)]
        results = policy.compare_quality(rows, choices, np.array([[0, 1]]))
        self.assertEqual(results["multi_copy"]["correct"], 2)
        self.assertEqual(results["multi_copy"]["mean_k"], 4)
        self.assertEqual(results["lr_early"]["vs_F"]["loss"], 1)
        self.assertEqual(results["lr_early"]["vs_all_pages"]["delta_pp"], -50.)
        json.dumps(results, allow_nan=False)

    def test_groups(self):
        images = list(range(100))
        images[20], images[80] = 19, 79
        groups = policy.batches(images)
        self.assertEqual([len(a) for a in groups], [21, 19, 20, 21, 19])
        np.testing.assert_array_equal(np.concatenate(groups), np.arange(100))
        self.assertEqual(len({images[i] for ids in groups for i in ids}),
                         sum(len({images[i] for i in ids}) for ids in groups))

    def test_prediction_order(self):
        high = np.tile([.2, .5, .9], (2, 1))
        low = np.tile([.1, .3], (2, 1))
        with patch.object(policy, "frozen_heads", return_value=None), patch.object(
                policy.fit, "probabilities", side_effect=[{"lr": high}, {"lr": low}]):
            result = policy.predictions(None)
        np.testing.assert_allclose(result["lr"], np.tile([.1, .2, .3, .5], (2, 1)))

    def test_head_seal(self):
        with TemporaryDirectory() as folder, patch.object(policy.fit, "FOLDER", Path(folder)):
            params = dict(tiers=("a", "b"), weights=np.arange(7))
            seal = policy.freeze(Path(folder)/"x.npz", params)
            policy.frozen_heads("x.npz", seal, ("a", "b"))
            with self.assertRaises(ValueError):
                policy.frozen_heads("x.npz", "invalid", ("a", "b"))
            with self.assertRaises(ValueError):
                policy.frozen_heads("x.npz", seal, ("b", "a"))

    def test_bruteforce(self):
        k = np.array([[1, 2, 3, 5], [2, 4, 6, 8], [1, 2, 3, 5], [1, 2, 3, 5]])
        kv = k + np.array([8, 6, 5, 4])[:, None]
        y = np.array([[0, 0, 1, 0], [0, 0, 1, 1], [1, 0, 1, 1], [0, 0, 1, 1]])
        vals = {m: y for m in ("lr_early", "lr_length", "adapted_rule")}
        groups = [np.arange(len(k))]
        sources = np.array(["a", "b", "b", "a"])
        draws = np.tile(groups[0], (10, 1))
        for j in (1, 2):
            choices, random = policy.decide(k, kv, groups, vals, j)
            costs, total, peak = policy.problem(k, kv, j)
            feasible = []
            for assignment in itertools.product(range(4), repeat=len(k)):
                idx = (groups[0], list(assignment))
                if (k[idx].sum() == total and k[idx].max() <= peak
                        and kv[idx].max() <= kv[:, j].max()):
                    feasible.append(assignment)
            empirical = np.eye(4)[np.asarray(feasible)].mean(0)
            np.testing.assert_allclose(empirical, random)
            if j == 1:
                self.assertGreater(costs[0, 2], peak)
                self.assertLessEqual(k[0, 2], peak)
            best = max(y[groups[0], list(a)].sum() for a in feasible)
            report = policy.evaluate(k, kv, groups, y, j, choices, random, sources, draws)
            json.dumps(report, allow_nan=False)
            for key in ("oracle", *choices):
                self.assertEqual(report["methods"][key]["correct"], best)
            self.assertAlmostEqual(report["methods"]["random"]["correct"], np.sum(empirical*y))
            self.assertEqual(report["methods"]["fixed"]["correct"], y[:, j].sum())
            choices["lr_early"][:] = 3
            with self.assertRaises(ValueError):
                policy.evaluate(k, kv, groups, y, j, choices, random, sources, draws)

    def test_legacy_features_only(self):
        q = dict(image_sha256="a", question="example", index=0)
        meta = policy.probe.static_meta(policy.PACK)
        with TemporaryDirectory() as temp, patch.object(policy, "read_shard", return_value=[q]):
            base = Path(temp)
            root = base/"run/train-01"
            root.mkdir(parents=True)
            payload = dict(meta, **q, visual=140, anchors=12, pages=32)
            # No model predictions, generated token IDs, timings or scores at lock time.
            blob = json.dumps(payload).encode()
            (root/"000.json").write_bytes(blob)
            np.savez(root/"000.npz", text=np.ones(3584), early=np.ones(3584),
                     raw_sha=policy.digest(blob), scores=np.ones((4, 32)))
            items, x, k, kv, _ = policy.inputs(base)
            self.assertEqual(items, [q])
            self.assertEqual(x["directory"].shape, (1, 11))
            np.testing.assert_array_equal(k, [[3, 7, 10, 18]])
            np.testing.assert_array_equal(kv, (2*140+26*12)*2048 + 6208*32 + k*policy.BYTES)
            (root/"000.json").write_bytes(blob+b" ")
            with self.assertRaises(ValueError):
                policy.inputs(base)


if __name__ == "__main__":
    unittest.main()
