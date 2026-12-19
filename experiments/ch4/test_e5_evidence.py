"""Synthetic checks. No released questions, images, answers or CUDA required."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from experiments.ch4 import e5_evidence as e


class EvidenceTests(unittest.TestCase):
    def test_grouping_and_singleton_timing(self):
        image = np.r_[np.arange(60), np.repeat(np.arange(60, 180), 2)]
        plan = e.layouts(image)
        order = sum(plan["1"], [])
        self.assertEqual(sorted(order), list(range(300)))
        for key, batches in plan.items():
            self.assertEqual(sum(batches, []), order)
            for g in batches:
                self.assertLessEqual(abs(len(g)-int(key)), 1)
                if key != "1":
                    self.assertEqual(np.isin(image, image[g]).sum(), len(g))
                else:
                    self.assertEqual(len(g), 1)
        with self.assertRaises(ValueError):
            e.layouts([0, 0, 0])

    def test_archive_extra_entry_is_forbidden(self):
        images = {str(i): bytes([i]) for i in range(180)}
        entries = [dict(index=i, image_sha256=str(i % 180), question="test", suffix="x")
                   for i in range(300)]
        with tempfile.TemporaryDirectory() as root, patch.object(e, "blind", return_value=(entries, images)):
            path = Path(root)/"blind.zip"
            with ZipFile(path, "w") as z:
                for k, v in images.items():
                    z.writestr(k, v)
                z.writestr("inputs.json", e.limits.encode(entries))
                z.writestr("layouts.json", e.limits.encode(e.layouts([q["image_sha256"] for q in entries])))
            self.assertEqual(e.verify(path), e.r.sha(path.read_bytes()))
            with ZipFile(path, "a") as z:
                z.writestr("gold.json", b"{}")
            with self.assertRaises(ValueError):
                e.verify(path)

    def test_topk_boundary_ties_and_all_groups_checked(self):
        scores = np.tile([1, 2, 3, 2, 0], (4, 1))
        ids = np.tile([2, 3], (4, 4, 1))
        self.assertEqual(e.topk(ids, scores, 2), (True, 4))
        ids[0, 0] = [1, 2]
        self.assertEqual(e.topk(ids, scores, 2), (True, 4))
        ids[0, 0] = [1, 3]
        self.assertEqual(e.topk(ids, scores, 2), (False, 4))
        for pair in ([1, 1], [3, 2], [-1, 1], [1, 5]):
            ids[3, 0] = pair
            with self.assertRaises(ValueError):
                e.topk(ids, scores, 2)

    def test_invalid_protocol_or_order(self):
        with self.assertRaises(ValueError):
            e.audit(dict(mode="32"))
        rows = [dict(index=0), dict(index=1)]
        jobs = {"20": [[0, 1]]}
        for offset, g in ((1, rows), (0, rows[::-1]), (0, rows[:1]), (0, [rows[1], rows[1]])):
            with self.assertRaises(ValueError):
                e._membership(dict(offset=offset, j=1, rows=g), jobs)
        with self.assertRaises(ValueError):
            e.expected_lanes({}, "fixed", 4, np.array([0]), 0)
        with self.assertRaises(ValueError):
            e.error([np.nan], [0.])

    @staticmethod
    def synthetic():
        ids = np.tile([1, 2], (4, 4, 1)).tolist()
        scores = np.tile([0, 3, 5, 1], (4, 1))
        saved = dict(prediction="abc", tokens=[5], k=2, pcie_bytes=20, live_visual_kv_mb=1.0)
        archive = dict(scores=scores, hits=[0, 1, 1, 0, 1], history=[1], visual=20, pages=4, anchors=4,
                       ref=dict(dataset="VQAv2", reference="abc", answers=["abc"]*10), lanes={"R20": saved})
        q = np.zeros((1, 4))
        pred = dict(scores={"Risk": q}, win=q, loss=q)
        data = dict(k=np.array([[1, 2, 3, 4]]), kv=np.arange(1, 5)[None, :]*2**19, image=[0], source=[0])
        x = dict(directory=np.zeros((1, 11)), length=np.ones((1, 1)), colour=np.ones(1))
        source = dict(archive=[archive], jobs={"1": [[0]], "20": []}, predictions={1: pred}, x=x, data=data)
        row = dict(index=0, lane=1, k=2, history=[1], visual=20, pages=4, anchors=4, pcie_bytes=20,
                   tokens=[5], prediction="abc", kv_bytes=2**20, scores=scores.tolist(), ids=ids,
                   directory=[0]*11, length=1., colour=1., costs=[1, 2, 3, 4], value=[0]*4,
                   win=[0]*4, loss=[0]*4)
        return source, dict(rows=[row], offset=0, j=1, method="Risk", mode="natural")

    def test_separate_live_and_archived_evidence(self):
        source, batch = self.synthetic()
        with patch.object(e, "baseline", return_value=source):
            actual, = e.audit(batch)
            self.assertEqual(actual["correct"], actual["offline_correct"])
            self.assertTrue(all(x for k, x in actual.items() if k.endswith(("_match", "_topk"))))
            self.assertNotIn("prediction", actual)
            self.assertNotIn("tokens", actual)
            json.dumps(actual, allow_nan=False)
            row = batch["rows"][0]
            row.update(pcie_bytes=0, kv_bytes=2**21, history=[7], tokens=[6], prediction="def")
            row["scores"][0][3] = 4.
            row["win"][0] = .25
            actual, = e.audit(batch)
            self.assertTrue(actual["ids_topk"])
            self.assertFalse(actual["online_topk"])
            self.assertEqual(actual["scores_error"], 3.)
            self.assertEqual(actual["utility_error"], .25)
            for name in ("pcie", "kv", "history", "tokens", "prediction", "correct", "budget"):
                self.assertFalse(actual[name+"_match"])
            del row["scores"]
            with self.assertRaises(ValueError):
                e.audit(batch)

    def test_resident_is_distinct_from_recalled(self):
        source, batch = self.synthetic()
        batch.update(method="F", j=4)
        row = batch["rows"][0]
        row.update(k=4, lane=4, pcie_bytes=0, ids=None)
        source["archive"][0]["lanes"]["F"] = dict(prediction="abc", tokens=[5], k=4,
                                                   pcie_bytes=0, live_visual_kv_mb=1.0)
        with patch.object(e, "baseline", return_value=source):
            actual, = e.audit(batch)
            self.assertTrue(actual["pcie_match"])
            self.assertTrue(actual["lane_match"])
            self.assertNotIn("ids_topk", actual)


if __name__ == "__main__":
    unittest.main()
