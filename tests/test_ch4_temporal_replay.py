"""Deterministic CPU checks for temporal scoring and paired budget controls."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments.ch4.temporal_replay import (
    MATCHES, ONLINE, PAGE_BYTES, PRIMARY, analyze, current_scores, matched_update,
    normalize, replay, summarize,
)


def fixture(steps=41):
    """One group and one head, current observation changes at step 20."""
    trace = np.zeros((steps + 1, 1, 2, 1, 2))
    trace[:20, :, :, :, 0] = .3
    trace[20:, :, :, :, 1] = .6
    return trace


class TemporalReplayTests(unittest.TestCase):
    def test_observation_strides_and_ema_state(self):
        x = fixture(20)[1:, :, 0]
        zero = np.zeros_like(x[0])
        state = dict(EMA=normalize(x[0]), EMA8=zero, EMA8_dense=zero)
        s = current_scores(x, zero.astype(bool), state)
        for name, expected in {
            "H1": [.95, 1.05], "H5": [.75, 1.25], "H10": [.5, 1.5], "H20": [0, 2],
            "mean5": [.75, .25], "EMA": [.5, .5], "EMA8": [.8 * (1 - .8**3), .2],
            "EMA8_dense": [.8 * (1 - .8**19), .2],
        }.items():
            np.testing.assert_allclose(s[name].ravel(), expected)
        scaled = x.copy()
        scaled[::2] *= .04
        scaled[9] *= .05
        np.testing.assert_allclose(current_scores(scaled, zero, state)["H5"], s["H5"])
        later = current_scores(x, zero, s)
        np.testing.assert_allclose(later["EMA8"], (1 + .8**4) * s["EMA8"])
        np.testing.assert_allclose(later["EMA8_dense"], (1 + .8**20) * s["EMA8_dense"])
        np.testing.assert_array_equal(state["EMA8"], zero)
        with self.assertRaises(ValueError):
            current_scores(x[:-1], zero, state)

    def test_future_and_full_information_do_not_change_online_choices(self):
        x = fixture(39)
        a = replay(x, 1)
        x[21:, :, 0] = [.8, 0.]
        x[20:, :, 1] = [.8, 0.]
        b = replay(x, 1)
        for name in (*ONLINE, *(n for pair in MATCHES.values() for n in pair)):
            self.assertEqual(a["methods"][name]["added"], b["methods"][name]["added"])
        for name in ("futureNorm", "oracle", "true_now"):
            self.assertNotEqual(a["methods"][name]["added"], b["methods"][name]["added"])

    def test_exact_head_local_positive_swaps_keep_smallest_ids_on_ties(self):
        old = np.zeros((2, 1, 2, 4), dtype=bool)
        old[..., :2] = True
        # Demand is (2,1) in the first arm and (1,0) in the other.
        scores = np.array([[[[0., 0., .4, .4], [.4, 0., .2, 0.]]],
                           [[[0., .2, .4, .1], [.2, .2, .2, .2]]]])
        new = matched_update(old, scores, 2)
        np.testing.assert_array_equal(new[0, 0, 0], [True, False, True, False])
        np.testing.assert_array_equal(new[1, 0, 0], [False, True, True, False])
        np.testing.assert_array_equal(new[:, :, 1], old[:, :, 1])
        np.testing.assert_array_equal((new & ~old).sum(-1), [[[1, 0]], [[1, 0]]])
        np.testing.assert_array_equal(old[..., :2], True)
        full = np.ones_like(old)
        np.testing.assert_array_equal(matched_update(full, scores, 4), full)
        with self.assertRaises(ValueError):
            matched_update(old, scores, 1)

    def test_final_partial_interval_and_prefill(self):
        raw = fixture()
        raw[0, :, 1] = [0., 1.]
        before = raw.copy()
        result = replay(raw, 1)
        np.testing.assert_array_equal(raw, before)
        self.assertEqual(result["refreshes"], 2)
        base = result["methods"]["P20"]
        self.assertEqual(base["added"], 1)
        self.assertAlmostEqual(base["coverage_pct"], 100.)
        self.assertAlmostEqual(base["captured_mass_pct"], (19 * .3 + 22 * .6) * 100 / 41)
        self.assertEqual(base, result["methods"]["H20"])
        raw[40, :, 1] = [.6, 0.]
        raw[41, :, 1] = [0., 0.]
        out = replay(raw, 1)
        self.assertEqual(out["zero_mass_groups"], 1)
        self.assertAlmostEqual(out["methods"]["P20"]["coverage_pct"], 97.5)
        self.assertAlmostEqual(out["methods"]["oracle"]["coverage_pct"], 100.)
        tiny = replay(raw[:20], 1)
        self.assertEqual(tiny["refreshes"], 0)
        for v in tiny["methods"].values():
            self.assertEqual(v["added"], 0)
            self.assertAlmostEqual(v["coverage_pct"], 100.)
            self.assertAlmostEqual(v["captured_mass_pct"], 30.)

    def test_invalid_scores(self):
        for value in (np.inf, np.nan, -.1, 1.2):
            raw = fixture()
            raw[3, 0, 0, 0, 1] = value
            with self.assertRaises(ValueError):
                replay(raw, 1)
        with self.assertRaises(ValueError):
            replay(fixture(), 0)
        with self.assertRaises(ValueError):
            replay(np.zeros_like(fixture()), 1)

    def test_g4_shards_and_clustered_pairing(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            raw = np.tile(fixture(), (1, 4, 1, 8, 1))
            for i in (64, 65):
                meta = dict(teacher_forced=True, sample_every=1, full_eos=False, full_tokens=100,
                            sampled_decode_steps=41, image_sha256=f"{i:064x}", row_idx=i + 32,
                            image_id="one-paper", k=1, text="not exported")
                (root / f"{i}.json").write_text(json.dumps(meta), encoding="utf-8")
                np.savez(root / f"{i}.npz", trace=raw)
            out = analyze(root, 64, 2)
            self.assertNotIn("not exported", json.dumps(out, allow_nan=False))
            self.assertEqual(out["protocol"]["steps"], 82)
            self.assertEqual(out["protocol"]["papers"], 1)
            self.assertEqual(out["totals"]["P20"]["modeled_incremental_bytes"], 64 * PAGE_BYTES)
            self.assertIsNone(out["comparisons"][PRIMARY]["coverage_pct"]["bootstrap_95_pp"])
            out["records"][0]["paper"] = "independent"
            boot = summarize(out["records"])
            self.assertEqual(boot["comparisons"][PRIMARY]["coverage_pct"]["bootstrap_95_pp"], [0., 0.])
            for bad in (dict(sample_every=5), dict(row_idx=96), dict(image_sha256=f"{64:064x}"),
                        dict(teacher_forced=False), dict(sampled_decode_steps=42)):
                (root / "65.json").write_text(json.dumps(dict(meta, **bad)), encoding="utf-8")
                with self.assertRaises(ValueError):
                    analyze(root, 64, 2)
