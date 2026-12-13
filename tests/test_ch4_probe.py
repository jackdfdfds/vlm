"""CPU checks. Run with python -m unittest discover -s tests -p test_ch4_probe.py."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiments.ch4.analyze_probe import analyze, exact, exchanges, extract, screen


class TestProbe(unittest.TestCase):
    def test_final_only(self):
        self.assertEqual(extract("Final Answer: wrong</think>\nFinal Answer: 3.", True), "3")
        self.assertEqual(extract("Final Answer: 3.", False), "")
        self.assertEqual(extract("Final Answer: 3", True), "")
        self.assertEqual(extract(r"</think> $\boxed{12}$", True), "12")
        self.assertFalse(exact("13", "3"))
        self.assertFalse(exact("3%", "3"))
        self.assertTrue(exact("0.5", "0.50"))

    def test_swap_direction(self):
        src = np.array([[0, 1, 2]])
        dst = np.array([[2, 3, 4]])
        s = np.array([[.04, .01, .2, .07, .1]])
        m = np.array([[.1, .3, .2, .15, .25]])
        ds, dm = exchanges(src, dst, s, m)[0]
        np.testing.assert_allclose(ds, [.09, .03])
        np.testing.assert_allclose(dm, [-.05, .05])

    def test_shared_at_equal_cost(self):
        # Two heads, two replacements each. Both high-value swaps in head 0.
        start = [[.2, .1, 0, 0]] * 2
        end = [[0, 0, .4, .3], [0, 0, .02, .01]]
        trace = np.array([[[start, start]], [[end, end]]])
        stats = screen(trace, 2)
        self.assertEqual(stats["swaps"], 4)
        self.assertEqual(stats["mean_head_range"], 0)
        self.assertAlmostEqual(stats["delta_r"], 1.)
        self.assertAlmostEqual(stats["fixed_gain"], .21)
        self.assertAlmostEqual(stats["shared_gain"], .35)
        self.assertEqual(stats["coverage"], [0, 0, 1])

    def test_static_and_invalid(self):
        a = np.ones((2, 1, 2, 2, 3)) / 3
        self.assertIsNone(screen(a, 2)["delta_r"])
        a[0] = np.nan
        with self.assertRaises(ValueError):
            screen(a, 2)

    def test_schedule(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            result = dict(tokens=[1] * 11, eos=True, text="</think>Final Answer: 4")
            record = dict(image_sha256="abc", k=1, row_idx=100, answer="4",
                          results=dict.fromkeys(("F", "T", "E", "P10", "P20", "P40"), result))
            (folder / "0.json").write_text(json.dumps(record))
            trace = np.zeros((1, 4, 2, 1, 2))
            changes = np.repeat([[1, t, 2] for t in range(1, 11)] + [[0, 10, 3]], 4, axis=0)
            np.savez(folder / "0.npz", trace=trace, changes=changes)
            totals = analyze(folder, 1)["totals"]
            self.assertEqual(totals["E"]["added"], 40)
            self.assertEqual(totals["P10"]["added"], 0)
            np.savez(folder / "0.npz", trace=trace, changes=changes[:-1])
            with self.assertRaises(ValueError):
                analyze(folder, 1)
