"""CPU tests for staggered group decisions on full 32-layer trajectories."""
import copy
import hashlib
import json
import unittest

import numpy as np

from experiments.ch4.phase_replay import (
    METHODS, PAGE_BYTES, PAIRS, PRIMARY, _paired_slots, evaluate, summarize,
)
from experiments.ch4.temporal_replay import replay


def trace(n=41, pages=3):
    scores = np.zeros((32, n + 1, 8, pages), dtype=np.float32)
    scores[:, 0, :, 0] = 1
    scores[:, 1:, :, 1] = .5
    return scores, scores.copy()


class PhaseReplayTests(unittest.TestCase):
    def test_due_slots_first_and_final_steps_and_raw_mass(self):
        scores, mass = trace()
        result = evaluate(scores, mass, 1)
        methods = result["methods"]
        self.assertEqual(set(methods), set(METHODS))
        # Preselection covers page 0. From step 1 onwards every layer needs
        # page 1. The first update of each group changes all eight KV heads.
        for name, first in {"P20": [20]*4, "EMA8": [20]*4, "Even": [10, 20, 10, 20],
                            "Focus3": [10, 30, 10, 20], "Focus4": [10, 30, 20, 10]}.items():
            expected = 100 * (42 - np.array(first)) / 41
            m = methods[name]
            self.assertEqual(m["group_decisions"], 8)
            self.assertEqual(m["added"], 32)
            np.testing.assert_allclose(m["group_coverage_pct"], expected)
            self.assertAlmostEqual(m["coverage_pct"], expected.mean())
            self.assertAlmostEqual(m["captured_mass_pct"], expected.mean() / 2)
        before = evaluate(*trace(9), 1)
        for m in before["methods"].values():
            self.assertEqual((m["group_decisions"], m["added"], m["coverage_pct"]), (0, 0, 0))
        on_boundary = evaluate(*trace(10), 1)
        self.assertEqual(on_boundary["methods"]["EMA8"]["group_decisions"], 0)
        self.assertEqual(on_boundary["methods"]["Even"]["group_decisions"], 2)
        self.assertAlmostEqual(on_boundary["methods"]["Even"]["coverage_pct"], 5.)

    def test_entry_and_followers_differ_and_zero_mass_is_excluded(self):
        scores, mass = trace(8)
        scores[1:, 0] = scores[0, 0]
        scores[1::8, 0, :, :] = [0., 1., 0.]
        mass[::8, 1:] = [1., 0., 0.]
        mass[0, 1:5] = 0.
        # All followers prefer page 1 but inherit the selection of page 0.
        out = evaluate(scores, mass, 1)
        self.assertEqual(out["zero_mass_layer_steps"], 4)
        for m in out["methods"].values():
            self.assertEqual(m["entry_coverage_pct"], 100.)
            self.assertEqual(m["follow_coverage_pct"], 0.)
            self.assertAlmostEqual(m["coverage_pct"], 100 * 28 / 252)
            self.assertAlmostEqual(m["captured_mass_pct"], 100 * 28 / 256)
            self.assertAlmostEqual(m["entry_captured_mass_pct"], 100 * 28 / 32)
            self.assertEqual(m["follow_captured_mass_pct"], 0.)

    def test_all_groups_observe_even_if_not_due_and_tails_cannot_change_decisions(self):
        scores, mass = trace(24)
        # Group 2 first refreshes at t=20 under Even. Observations t=5,10,15
        # support page 1 and outweigh the current observation at t=20.
        scores[8, 20] = [1., 0., 0.]
        a = evaluate(scores, mass, 1)
        self.assertAlmostEqual(a["methods"]["Even"]["group_coverage_pct"][1], 100 * 5 / 24)
        self.assertEqual(a["methods"]["P20"]["group_coverage_pct"][1], 0.)
        scores[:, 21:] = [0., 0., 1.]
        mass[:, 1:] = [0., 0., 1.]
        b = evaluate(scores, mass, 1)
        self.assertNotEqual(a["trace_sha256"], b["trace_sha256"])
        for name in METHODS:
            self.assertEqual(a["methods"][name]["added"], b["methods"][name]["added"])

    def test_pair_by_shared_group_then_depth_and_match_individual_heads(self):
        self.assertEqual(_paired_slots([1, 2], [0, 2]), ([2, 1], [2, 0]))
        self.assertEqual(_paired_slots([3, 0], [2, 1]), ([0, 3], [1, 2]))
        scores, mass = trace(10)
        # Even and Focus4 have common group 1. Groups 3 and 4 only have
        # positive swaps on disjoint sets of heads. Only group 1 may move.
        scores[16, 1:, :4] = [1., 0., 0.]
        scores[24, 1:, 4:] = [1., 0., 0.]
        out = evaluate(scores, mass, 1)["methods"]
        self.assertEqual(out["Even"]["added"], 12)
        self.assertEqual(out["Focus4"]["added"], 12)
        for side in PAIRS["Focus4"]:
            self.assertEqual(out[side]["added"], 8)
        for side in PAIRS["Focus3"]:
            self.assertEqual(out[side]["added"], 12)

    def test_agreement_with_entry_replay_and_fingerprints(self):
        rng = np.random.default_rng(72)
        scores, mass = [rng.random((32, 64, 8, 5), dtype=np.float32) / 5 for _ in range(2)]
        source = np.stack([scores[::8], mass[::8]], axis=2).swapaxes(0, 1)
        a = evaluate(scores, mass, 2)
        b = replay(source, 2)
        self.assertEqual(a["entry_trace_sha256"], hashlib.sha256(source.tobytes()).hexdigest())
        self.assertEqual(a["trace_sha256"], hashlib.sha256(scores.tobytes() + mass.tobytes()).hexdigest())
        for name in ("P20", "EMA8"):
            self.assertEqual(a["methods"][name]["added"], b["methods"][name]["added"])
            for key in ("coverage_pct", "captured_mass_pct"):
                self.assertAlmostEqual(a["methods"][name]["entry_" + key], b["methods"][name][key])
        self.assertEqual(a["methods"]["Even"]["group_decisions"], 12)
        for left, right in PAIRS.values():
            self.assertEqual(a["methods"][left]["added"], a["methods"][right]["added"])

    def test_cluster_intervals_and_pair_payload_checks(self):
        rows = [dict(index=i, row=i+20, image_sha256=f"{i:064x}", paper="abc",
                     **evaluate(*trace(n), 1)) for i, n in enumerate((10, 20))]
        q = summarize(rows)
        json.dumps(q, allow_nan=False)
        self.assertEqual(q["protocol"]["steps"], 30)
        self.assertEqual(q["protocol"]["papers"], 1)
        self.assertIsNone(q["comparisons"][PRIMARY]["coverage_pct"]["bootstrap_95_pp"])
        self.assertEqual(q["totals"]["Even"]["modeled_incremental_bytes"], 48 * PAGE_BYTES)
        self.assertEqual(q["totals"]["Even"]["group_decisions"], 6)
        rows[0]["paper"] = "xyz"
        pair = summarize(rows)["comparisons"][PRIMARY]["coverage_pct"]
        self.assertEqual(pair["ties"], 2)
        self.assertEqual(pair["bootstrap_95_pp"], [0., 0.])
        for field in ("added", "group_decisions"):
            bad = copy.deepcopy(rows)
            bad[0]["methods"][PAIRS["Focus3"][0]][field] -= 1
            with self.assertRaises(ValueError):
                summarize(bad)
        with self.assertRaises(ValueError):
            summarize(rows * 2)
        with self.assertRaises(ValueError):
            summarize([])

    def test_invalid_inputs_and_all_pages_fit(self):
        s, m = trace()
        for args in [(s, m, 0), (s[:-1], m[:-1], 1), (s, m[:, :-1], 1),
                     (s, m * 0., 1), (s * -1., m, 1), (s, m * 3, 1)]:
            with self.assertRaises(ValueError):
                evaluate(*args)
        self.assertTrue(all(v["added"] == 0 and v["coverage_pct"] == 100.
                            for v in evaluate(s, m, 3)["methods"].values()))
        s[4, 2, 7, 1] = np.nan
        with self.assertRaises(ValueError):
            evaluate(s, m, 1)
