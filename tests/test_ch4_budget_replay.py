"""Run: python -B -m unittest discover -s tests -p test_ch4_budget_replay.py"""
import itertools
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments.ch4.budget_replay import (
    PAGE_BYTES, POLICIES, advance, analyze, replay, trigger_replay, trigger_schedule,
)


def fixture(scores, masses=None):
    """Input shape is [checkpoint, head, page]. One layer group for small tests."""
    s = np.asarray(scores, dtype=float)
    m = s if masses is None else np.asarray(masses, dtype=float)
    return np.stack([s, m], axis=1)[:, None, ...]


class BudgetReplayTests(unittest.TestCase):
    def test_causal_trigger_schedule(self):
        scores = np.tile([.5, .01], (23, 1, 1, 1))
        scores[4] = [.01, .7]
        entropy = np.zeros(23)
        entropy[5] = 2.0
        schedule = trigger_schedule(scores, 1, 10, 42, entropy)
        self.assertEqual(schedule["missing_mass"][0], 4)
        self.assertEqual(schedule["previous_entropy"][0], 6)
        self.assertEqual(schedule["fixed"], [10, 20])
        for events in schedule.values():
            self.assertEqual([(t-1)//10 for t in events], [0, 1])
        # Current entropy, future directory scores and the partial final window
        # cannot influence an earlier trigger.
        scores[7:] = .1
        entropy[6:] = 10
        updated = trigger_schedule(scores, 1, 10, 42, entropy)
        for method in schedule:
            self.assertEqual(updated[method][0], schedule[method][0])
        trace = np.stack([scores, scores], axis=2)
        result = trigger_replay(trace, 1, 10, 42, entropy)
        self.assertEqual(result["steps"], 20)
        self.assertEqual(result["refreshes"], 2)
        self.assertIsNone(trigger_replay(trace, 1, 40, 42, entropy))
        ctr = replay(trace[:21], 1, stride=10)["methods"]["topk"]
        self.assertAlmostEqual(ctr["coverage_pct"], result["methods"]["fixed"]["coverage_pct"])

    def test_teacher_metadata(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            x = fixture([[[.4, 0]], [[0, .4]], [[0, .4]]])
            np.savez(root / "0.npz", trace=np.tile(x, (1, 4, 1, 8, 1)), entropy=np.ones(3))
            data = dict(teacher_forced=True, sample_every=1, full_eos=False, full_tokens=99,
                        sampled_decode_steps=2, image_sha256="a", row_idx=99, image_id="p", k=1)
            (root / "0.json").write_text(json.dumps(data))
            report = analyze(root, 1, intervals=[1, 2], sample_every=1)
            t = report["intervals"]["2"]["triggers"]
            self.assertEqual(t["events_per_method"], 1)
            self.assertEqual(t["methods"]["previous_entropy"]["added"], 32)
            with self.assertRaises(ValueError):
                analyze(root, 1, intervals=[2], sample_every=2)

    def test_carry_forward(self):
        # First refresh changes page 1 to 2. The next one can change 0 to 3.
        # Resetting the state each time would leave only one high-mass page.
        x = fixture([[[.4, .2, 0, 0]], [[0, 0, .5, .3]], [[0, 0, .5, .3]]])
        result = replay(x, 2)["methods"]
        self.assertEqual(result["fixed"]["added"], 2)
        self.assertAlmostEqual(result["fixed"]["coverage_pct"], 81.25)
        self.assertEqual(result["turn_only"]["coverage_pct"], 0)
        self.assertAlmostEqual(result["topk"]["coverage_pct"], 100)
        # Non-refresh steps contribute to the sampled coverage estimate.
        slow = replay(x, 2, stride=2)["methods"]
        self.assertEqual(slow["fixed"]["added"], 1)
        self.assertAlmostEqual(slow["fixed"]["coverage_pct"], 31.25)

    def test_swaps_prefer_useful_heads(self):
        start = [[.2, .1, 0, 0]] * 2
        end = [[0, 0, .4, .3], [0, 0, .02, .01]]
        r = replay(fixture([start, end]), 2)["methods"]
        a, b = r["fixed_matched"], r["shared_matched"]
        self.assertEqual(a["added"], b["added"])
        self.assertEqual(a["added"], 2)
        self.assertAlmostEqual(a["captured_mass_pct"], 21)
        self.assertAlmostEqual(b["captured_mass_pct"], 35)
        # Flip Full masses while keeping the directory. Routing must not see them.
        flipped = replay(fixture([start, end], [start, end[::-1]]), 2)["methods"]
        self.assertAlmostEqual(flipped["shared_matched"]["captured_mass_pct"], 1.5)
        self.assertEqual([v["added"] for v in r.values()], [v["added"] for v in flipped.values()])

    def test_difference_between_cap_and_actual_count(self):
        start = [[.2, .1, 0, 0]] * 2
        end = [[0, 0, .4, .3], [.2, .1, 0, 0]]
        r = replay(fixture([start, end]), 2, bonus=.45)["methods"]
        self.assertEqual(r["fixed"]["added"], 1)
        self.assertEqual(r["shared"]["added"], 2)
        self.assertEqual(r["resident"]["added"], 0)
        self.assertEqual(r["bonus_only"]["added"], 0)
        self.assertEqual(r["shared_matched"]["added"], 1)

    def test_capacity_group_matching_and_optimum(self):
        # Exhaustive optimum under a two-page group cap, 2 heads, 2 of 4 pages.
        rng = np.random.default_rng(1234)
        old = np.zeros((len(POLICIES), 2, 2, 4), dtype=bool)
        old[..., :2] = True
        options = np.array(list(itertools.combinations(range(4), 2)))
        candidates = np.array(list(itertools.product(options, repeat=2)))
        for _ in range(12):
            scores = rng.uniform(0, .2, (2, 2, 4))
            new = advance(old, scores, 2, 1, 1e-4)
            self.assertTrue((new.sum(-1) == 2).all())
            incoming = new & ~old
            self.assertTrue((incoming[0].sum(-1) <= 1).all())
            totals = incoming.sum(axis=(-1, -2))
            self.assertTrue((totals <= 2).all())
            np.testing.assert_array_equal(totals[3], totals[4])
            for g in range(2):
                c = old[1, g][np.arange(2)[:, None], candidates]
                valid = candidates[(~c).sum(axis=(1, 2)) <= 2]
                optimum = scores[g][np.arange(2)[:, None], valid].sum(axis=(1, 2)).max()
                self.assertAlmostEqual((new[1, g] * scores[g]).sum(), optimum)
            old = new

    def test_static_sets_and_invalid_data(self):
        x = fixture([[[.1, .1, .1]]] * 3)
        for k in [1, 2, 3]:
            for result in replay(x, k)["methods"].values():
                self.assertEqual(result["added"], 0)
        for invalid in [np.inf, np.nan, -.1, 1.1]:
            y = x.copy()
            y[1, 0, 0, 0, 0] = invalid
            with self.assertRaises(ValueError):
                replay(y, 1)
        with self.assertRaises(ValueError):
            replay(np.zeros_like(x), 1)

    def test_summary_traffic_and_sample_validation(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            x = fixture([[[.4, 0]], [[0, .4]]])
            np.savez(root / "0.npz", trace=np.tile(x, (1, 4, 1, 8, 1)))
            data = dict(image_sha256="abc", results={"F": {"tokens": [7] * 21, "eos": True}},
                        limit=40, row_idx=99, image_id="paper", k=1)
            (root / "0.json").write_text(json.dumps(data))
            report = analyze(root, 1)
            self.assertEqual(PAGE_BYTES, 16384)
            self.assertEqual(report["protocol"]["initial_pages_excluded"], 32)
            row = report["intervals"]["20"]
            self.assertEqual(row["totals"]["fixed"]["modeled_incremental_bytes"], 32 * 16384)
            self.assertIsNone(row["matched_shared_minus_fixed"]["coverage_pct"]["bootstrap_95_pp"])
            self.assertEqual(report["intervals"]["40"]["totals"]["fixed"]["added"], 0)
            with self.assertRaises(ValueError):
                analyze(root, 1, intervals=(10,))
            with self.assertRaises(ValueError):
                analyze(root, 1, sample_every=10)
