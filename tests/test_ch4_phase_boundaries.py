"""Controlled checks for the 19-layout auxiliary boundary diagnostic."""
import copy
import json
import unittest

import numpy as np

from experiments.ch4.phase_boundaries import (
    BYTES_PER_LAYER, LAYOUTS, RULES, UNIFORM, collect, summarize,
)
from experiments.ch4.phase_replay import evaluate


def fixture(n=41):
    data = np.zeros((32, n + 1, 8, 2), dtype=np.float32)
    data[:, 0, :, 0] = 1
    data[:, 1:, :, 1] = .25
    return data


def observations():
    data = fixture(10)
    base = collect(data, data, 1)
    return [dict(index=i, row=2 * i, paper=f"paper{i}", image_sha256=f"{i:064x}",
                 boundaries=copy.deepcopy(base)) for i in range(128, 160)]


def slow_reference(scores, masses, k, widths, rule):
    """Independent step-by-step implementation without trajectory reuse."""
    starts = np.cumsum((0, *widths[:-1]))
    slots = [[(0, 2), (1, 3), (0, 2), (1, 3)],
             [(0, 2), (2, 3), (1, 2), (2, 3)]][rule == "Focus3"]

    def choose(x):
        selected = np.argsort(-x, kind="stable")[..., :k]
        return np.eye(x.shape[-1], dtype=bool)[selected].any(-2)

    active = choose(scores[starts, 0])
    ema = np.zeros(active.shape, dtype=np.float64)
    covered, valid, swaps, payload = 0., 0, 0, 0
    for t in range(1, scores.shape[1]):
        if t % 5 == 0:
            x = scores[starts, t].astype("d")
            ema = .8 * ema + .2 * x / x.sum(-1, keepdims=True).clip(min=1e-18)
        if t % 10 == 0:
            for i in slots[(t//10 - 1) % 4]:
                selected = choose(ema[i])
                count = (selected & ~active[i]).sum()
                active[i] = selected
                swaps += count
                payload += count * 2048 * widths[i]
        target = masses[:, t].astype("d")
        total = target.sum((1, 2))
        hit = (target * np.repeat(active, widths, axis=0)).sum((1, 2))
        mask = total > 1e-9
        covered += (hit[mask] / total[mask]).sum()
        valid += mask.sum()
    return 100 * covered / valid, swaps, payload


class PhaseBoundaryTests(unittest.TestCase):
    def test_layouts_and_variable_payload(self):
        self.assertEqual(len(LAYOUTS), 19)
        self.assertTrue(all(sum(w) == 32 and set(w) <= {6, 8, 10} for w in LAYOUTS.values()))
        self.assertEqual(BYTES_PER_LAYER, 2048)
        # Only groups 1 and 3 update at t=10. Widths change payload, not count.
        data = fixture(10)
        results = collect(data, data, 1)["candidates"]
        for name, span in [("6-10-6-10", 12), (UNIFORM, 16), ("10-6-10-6", 20)]:
            for m in results[name].values():
                self.assertEqual(m["added"], 16)
                self.assertEqual(m["modeled_incremental_bytes"], 8 * span * 2048)
                self.assertAlmostEqual(m["coverage_pct"], 100 * span / (10 * 32))
        data = fixture(9)
        for arms in collect(data, data, 1)["candidates"].values():
            for metric in arms.values():
                self.assertEqual(metric["modeled_incremental_bytes"], 0)
                self.assertEqual(metric["coverage_pct"], 0)

    def test_all_layouts_agree_with_independent_reference(self):
        rng = np.random.default_rng(711)
        scores, masses = [rng.random((32, 64, 8, 5), dtype=np.float32) / 5 for _ in range(2)]
        masses[0, 10:15] = 0.
        scores[18, 20] = 0.
        result = collect(scores, masses, 2)
        uniform = evaluate(scores, masses, 2)["methods"]
        for name, widths in LAYOUTS.items():
            for rule in RULES:
                obs = result["candidates"][name][rule]
                cov, added, size = slow_reference(scores, masses, 2, widths, rule)
                self.assertAlmostEqual(obs["coverage_pct"], cov)
                self.assertEqual(obs["added"], added)
                self.assertEqual(obs["modeled_incremental_bytes"], size)
                if name == UNIFORM:
                    self.assertEqual(added, uniform[rule]["added"])
                    self.assertAlmostEqual(cov, uniform[rule]["coverage_pct"])

    def test_no_holdout_or_focus3_leakage_and_predeclared_contrasts(self):
        rows = observations()
        for i, row in enumerate(rows):
            c = row["boundaries"]["candidates"]
            # Only calibration Even prefers 6,10,6,10. Focus3 and held-out
            # Even favor a deliberately different candidate.
            c["10-6-10-6"]["Focus3"]["coverage_pct"] = 98.
            c["6-10-6-10"]["Even"]["coverage_pct"] = 80. if i < 16 else 11.
            if i >= 16:
                c["10-6-10-6"]["Even"]["coverage_pct"] = 99.
                c["6-10-6-10"]["Focus3"]["coverage_pct"] = 17.
                c[UNIFORM]["Even"]["coverage_pct"] = 15.
                c[UNIFORM]["Focus3"]["coverage_pct"] = 18.
        q = summarize(rows[::-1])
        self.assertEqual(q["selected"], [6, 10, 6, 10])
        self.assertEqual([r["index"] for r in q["records"]], list(range(144, 160)))
        self.assertNotIn("candidates", q["records"][0])
        self.assertEqual(len(q["totals"]), 4)
        self.assertEqual(q["totals"]["Selected_Focus3"]["coverage_pct"], 17.)
        comp = q["comparisons"]
        key = "Selected_Even_minus_Uniform_Even"
        self.assertEqual(comp[key]["coverage_pct"]["mean_diff"], -4.)
        self.assertEqual(comp[key]["modeled_incremental_bytes"]["mean_diff"], -4*8*2048)
        self.assertEqual(comp["interaction"]["coverage_pct"]["bootstrap_95"], [3., 3.])
        json.dumps(q, allow_nan=False)

    def test_tie_prefers_uniform_and_single_cluster(self):
        rows = observations()
        for r in rows[:16]:
            for pair in r["boundaries"]["candidates"].values():
                pair["Even"]["coverage_pct"] = 75.
        for r in rows[16:]:
            r["paper"] = "one"
        q = summarize(rows)
        self.assertEqual(q["selected"], [8, 8, 8, 8])
        self.assertEqual(q["protocol"]["held_out_papers"], 1)
        self.assertIsNone(q["comparisons"]["interaction"]["coverage_pct"]["bootstrap_95"])

    def test_invalid_input_or_split(self):
        data = fixture()
        for args in ((data, data, 0), (data[1:], data[1:], 1), (data, 0*data, 1),
                     (data, data*2, 1), (data, data[:, 1:], 1)):
            with self.assertRaises(ValueError):
                collect(*args)
        rows = observations()
        with self.assertRaises(ValueError):
            summarize(rows[:-1])
        for field in ("index", "paper", "row", "image_sha256"):
            bad = copy.deepcopy(rows)
            bad[-1][field] = bad[0][field]
            with self.assertRaises(ValueError):
                summarize(bad)
        rows[0]["boundaries"]["candidates"][UNIFORM]["Even"]["modeled_incremental_bytes"] = 0
        with self.assertRaises(ValueError):
            summarize(rows)
