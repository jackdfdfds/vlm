"""Check the matched-pair timing controls without a GPU."""
from copy import deepcopy
import unittest

from experiments.ch4 import instruct_online as online
from experiments.ch4.instruct_online_report import timings


def pair(i):
    preset = dict(history=[1], tokens=[10], generated_tokens=2, truncated=False, prediction="A",
                  k=2, pcie_bytes=425984, live_visual_kv_mb=6., gpu_directory_mb=.3,
                  ttft_ms=60., e2e_ms=150., decode_ms=60.)
    dynamic = dict(preset, setup_ms=.2, cleanup_ms=.05, ttft_ms=61., e2e_ms=151.5)
    return dict(meta={}, dynamic_first=i in online.FIRST, index=i, selected=0,
                preset=preset, dynamic=dynamic)


class PairTest(unittest.TestCase):
    def test_schedule_cost_identity_and_output_equality(self):
        self.assertEqual((len(online.INDICES), len(online.FIRST)), (54, 27))
        self.assertEqual(online.widths(100, 8, 23), [2, 5, 8, 12])
        for i in online.INDICES:
            row = pair(i)
            online.verify(row, {}, i, 0)
            for key in ("tokens", "k", "pcie_bytes", "history"):
                other = deepcopy(row)
                other["dynamic"][key] = None
                with self.assertRaises(ValueError):
                    online.verify(other, {}, i, 0)

    def test_order_and_inclusive_delta(self):
        rows = [pair(i) for i in online.INDICES]
        result = timings(rows, ["A", "A", "B", "B", "C", "C"]*9)
        self.assertAlmostEqual(result["inclusive_ttft_ms"]["mean_delta"], 1.2)
        self.assertAlmostEqual(result["inclusive_e2e_ms"]["mean_delta"], 1.75)
        self.assertEqual(result["ttft_ms"]["ci_ms"], [1., 1.])
        self.assertEqual(result["e2e_ms"]["preset_first_delta"], 1.5)
        self.assertEqual(result["dynamic_tpot_ms"], 60.)
