"""No private inputs required. Freeze, selection and cluster calculations for fresh_v1."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from experiments.ch4 import risk_report as report, risk_policy as p, risk_replay as run


def sample():
    # Two requests on each of the first two images, two singleton tables.
    d = dict(image=np.array([0, 0, 1, 1, 2, 3]), source=np.array([0, 0, 1, 1, 4, 4]),
             k=np.tile([1, 2, 3, 4], (6, 1)), kv=np.tile([5, 6, 7, 8], (6, 1)),
             y=np.array([[1, 0, 1, 0], [0, 1, 1, 1], [0, 1, 0, 0],
                         [1, 1, 0, 0], [1, 1, 1, 0], [0, 0, 1, 1]]))
    ids = np.array([[0, 1, 2, 3, 4, 5], [5, 4, 2, 3, 0, 1]])
    lane = np.array([0, 2, 2, 0, 1, 1])[ids]
    return d, ids, lane


class RiskReview(unittest.TestCase):
    def test_coverage_loss_and_pair_order(self):
        d, ids, lane = sample()
        fixed = d["y"][ids, 1]
        hit = d["y"][ids, lane]
        m = report.measure(d, ids, lane, hit, fixed, 1)
        self.assertEqual((m["rescued"], m["harmed"], m["utility"]), (1, 1, 3))
        self.assertEqual((m["down_lost"], m["up_lost"]), (0, 1))
        self.assertEqual(m["down_rescued"], 1)
        alt = lane[:, [1, 0, 3, 2, 4, 5]]
        self.assertEqual(m["same_image"]["net_vs_swap"],
                         int((hit[0]-d["y"][ids[0], alt[0]]).sum()))
        self.assertEqual(m["sources"]["VQAv2"]["net"], 1)
        self.assertEqual(m["sources"]["ChartQA"]["net"], -1)
        self.assertEqual(m["same_image"]["different_k"], 2)
        with self.assertRaises(ValueError):
            report.measure(d, ids, lane+1, hit, fixed, 1)

    def test_precommitted_ranking_and_fallback(self):
        data = {k: dict(methods={name: dict(correct=10, harmed=0) for name in p.NAMES})
                for k in ("S1-20", "S6-20", "S1-30")}
        main = data["S1-20"]["methods"]
        main["AccJoint"]["correct"] = 100
        main["Pair"].update(correct=16, harmed=5)
        main["Risk"].update(correct=15, harmed=1)
        main["GUARD"].update(correct=14, harmed=0)
        choice = report.select(data)
        self.assertEqual(choice["selected"], "Risk")
        self.assertEqual(choice["sensitivity"], {"0": "Pair", "0.5": "Risk", "1": "Risk", "2": "GUARD"})
        data["S6-20"]["methods"]["Risk"]["correct"] = 9
        self.assertEqual(report.select(data)["selected"], "GUARD")
        for name in p.CANDIDATES:
            data["S1-30"]["methods"][name]["correct"] = 6
        self.assertEqual(report.select(data)["selected"], "fixed")

    def test_cluster_inference_never_treats_seeds_as_extra_images(self):
        d, ids, _ = sample()
        caps = np.tile(np.array([[2], [2], [2]]), (2, 1, 1))
        h = np.ones_like(ids)
        mat = dict(Risk=h, fixed=h*0, F0=h*0, M1=h)
        block = dict(order=ids, caps=caps)
        a = report.intervals(d, block, mat, "Risk", True)
        for ref in ("fixed", "F0"):
            u = a[ref]["utility"]
            self.assertEqual(u["batch975"], [100, 100])
            self.assertTrue(u["supported"])
        self.assertNotIn("image975", a["M1"]["utility"])
        self.assertEqual(a["M1"]["accuracy"]["batch95"], [0, 0])
        self.assertNotIn("supported", report.intervals(d, block, mat, "Risk", False)["F0"]["utility"])
        mat["fixed"] = h
        self.assertFalse(report.intervals(d, block, mat, "Risk", True)["fixed"]["utility"]["supported"])

    def test_strict_cost_and_both_peaks(self):
        d, ids, lane = sample()
        caps = np.array([[6, 12, 12, 2, 6]])
        fixed = np.ones(6, dtype=int)
        run.validate(d["k"], d["kv"], ids[0], caps, fixed, 1)
        with self.assertRaises(ValueError):
            run.validate(d["k"], d["kv"], ids[0], caps, lane[0], 1)
        d["k"][0, 2] = 2
        fixed[0] = 2
        with self.assertRaises(ValueError):
            run.validate(d["k"], d["kv"], ids[0], caps, fixed, 1)
        with self.assertRaises(ValueError):
            run.replay({}, {}, d, {}, "fresh")

    def test_private_evidence_is_fail_closed(self):
        a = dict(images=["a"], pixels=["b"], documents=["c"])
        b = dict(images=["d"], pixels=["e"], documents=["f"])
        run.separate(a, b)
        for key in a:
            with self.assertRaises(ValueError):
                run.separate(a, dict(b, **{key: a[key]}))
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"record.json"
            seal = run.publish(path, a)["fingerprint"]
            self.assertEqual(run.read(path), (a, seal))
            run.publish(path, a)
            with self.assertRaises(ValueError):
                run.publish(path, b)
            with patch.object(run, "LOCAL", Path(tmp)), patch.object(report.fc, "grade") as score:
                with self.assertRaises(ValueError):
                    report.fresh(True)
                score.assert_not_called()

    def test_score_rejects_changed_blind_evidence(self):
        with TemporaryDirectory() as tmp:
            run.publish(Path(tmp)/"blind.json", dict(exports=["first"]))
            with (patch.object(run, "LOCAL", Path(tmp)), patch.object(report.fc, "grade") as score,
                  patch.object(report, "blind", return_value=({}, {}, {}, dict(exports=["second"]), {}, {}))):
                with self.assertRaises(ValueError):
                    report.fresh(True)
                score.assert_not_called()


if __name__ == "__main__":
    unittest.main()
