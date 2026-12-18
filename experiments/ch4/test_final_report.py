"""Synthetic-only tests for the boundary between GPU output, blind routing and local grading."""
from copy import deepcopy
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from experiments.ch4 import final_collect as fc, final_report as report, final_lock as lock
from experiments.ch4 import test_final_probe as fixtures, test_final_replay as fake

Q = fixtures.QUESTION


class TestFinalReport(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def pair(self):
        path = self.root/"000.json"
        fc.probe.resume(path, Q, fixtures.SHA, True, fixtures.RUNTIME, fixtures.simulate)
        stream = io.BytesIO()
        with ZipFile(stream, "w") as z:
            for file in (path, path.with_suffix(".npz")):
                z.writestr(file.name, file.read_bytes())
        return stream.getvalue()

    def test_log_digest_and_zip_identity(self):
        name = "holdout-01_0_1.zip"
        blob = self.pair()
        log = f"Export run/{name} {fc.r.sha(blob)} {len(blob)}\n"
        self.assertEqual(fc.exported(blob, name, log), fc.r.sha(blob))
        for broken in ("", log.replace(name, "other"), log.replace(str(len(blob)), "0")):
            with self.assertRaises(ValueError):
                fc.exported(blob, name, broken)
        with ZipFile(io.BytesIO(blob)) as z:
            fc.members(z, 0, 1)
            with self.assertRaises(ValueError):
                fc.members(z, 0, 2)
            with self.assertRaises(ValueError):
                fc.pair(z, Q, fixtures.SHA, False)
            raw, x, env, hashes = fc.pair(z, Q, fixtures.SHA, True)
            self.assertEqual(env, fixtures.RUNTIME)
            self.assertEqual(len(hashes), 2)
            self.assertEqual(x.shape, (11,))
            self.assertEqual(raw["visual"], 256)

    def test_no_output_fields_in_predictor_or_cost(self):
        with ZipFile(io.BytesIO(self.pair())) as z:
            raw, x, _, _ = fc.pair(z, Q, fixtures.SHA, True)
        tag = dict(Q, dataset="TabMWP", type="table", reference="Fake")
        data, inputs = fc.blind_data([(Q, raw, x)], [tag])
        self.assertEqual(set(data), {"k", "kv", "visual", "image", "source", "task", "question"})
        self.assertEqual(set(inputs), {"length", "source", "directory"})
        self.assertEqual(data["kv"][0, 6], 28*256*2048)
        self.assertGreater(data["kv"][0, 5], data["kv"][0, 6])
        del raw["results"]
        tag["reference"] = "Changed"
        again, second = fc.blind_data([(Q, raw, x)], [tag])
        for a, b in ((data, again), (inputs, second)):
            self.assertEqual(fc.r.signature(a), fc.r.signature(b))
        for bad in (dict(tag, dataset="VQAv2"), dict(tag, question="Another question")):
            with self.assertRaises(ValueError):
                fc.blind_data([(Q, raw, x)], [bad])

    def test_bound_protocol_and_weight_artifact(self):
        with patch.object(lock, "ROOT", self.root), patch.object(lock, "REG", self.root/"x.json"):
            arrays = {"test": np.array([.4, .1])}
            _, weights = fc.r.artifact(lock.ROOT/"weights.npz", arrays)
            info = dict(protocol=lock.plan(), fit=dict(weights=weights, thresholds={}))
            report.record(lock.REG, info)
            self.assertEqual(lock.load()[2], fc.r.fingerprint(info))
            # A self-consistent alternate protocol file is still not the pre-registered one.
            with self.assertRaisesRegex(ValueError, "registered"):
                fc.provenance()
            fc.r.artifact(lock.ROOT/"weights.npz", dict(test=arrays["test"]+.1))
            with self.assertRaises(ValueError):
                lock.load()

    def test_grade_retains_nonmonotone_vector_and_truncated_loss(self):
        ref = dict(dataset="TabMWP", question="How many?", reference="3", answers=["3"])
        lanes = {l: dict(prediction=text, truncated=l == "R75")
                 for l, text in zip(fc.ns.LABELS, ("3", "2", "3", "", "3", "3", "0"), strict=True)}
        self.assertEqual(report.grade(lanes, ref), [1, 0, 1, 0, 0, 1, 0])
        with self.assertRaises(ValueError):
            report.grade(dict(reversed(list(lanes.items()))), ref)

    def test_no_overwrite_and_no_scoring_before_lock(self):
        path = self.root/"a.npz"
        for _ in range(2):
            report.checkpoint(path, {"x": np.array([2])})
        with self.assertRaises(ValueError):
            report.checkpoint(path, {"x": np.array([3])})
        info = self.root/"a.json"
        report.record(info, dict(n=1))
        with self.assertRaises(ValueError):
            report.record(info, dict(n=2))
        with patch.object(report, "ROOT", self.root), patch.object(report, "outcomes") as grade:
            with self.assertRaises(FileNotFoundError):
                report.score()
            grade.assert_not_called()

    def test_synthetic_seal_restore_and_corruption(self):
        d, pred, _ = fake.synthetic()
        d["task"] = np.repeat("type", 300)
        evidence = dict(predictions=fc.r.signature(pred), blind_inputs=fc.r.signature(d))
        def inputs():
            return d.copy(), pred, evidence.copy()
        with patch.object(report, "ROOT", self.root), patch.object(fc, "collect", side_effect=inputs), \
                patch.object(fc.r, "SEEDS", (42,)), patch.object(report, "grade", side_effect=AssertionError):
            report.seal()
            restored, cases, saved, _, _ = report.restore()
            self.assertNotIn("y", restored)
            self.assertEqual(saved["routes"], fc.r.signature(report.flatten(cases)))
            self.assertEqual(len(cases), 8)
            bad = deepcopy(cases)
            bad[report.DESIGNS[0]]["routes"]["oracle"] = np.zeros((1, 300))
            with self.assertRaises(ValueError):
                report.flatten(bad)
            file = self.root/"blind.json"
            obj = json.loads(file.read_bytes())
            obj["evidence"]["routes"] = "0"*64
            file.write_text(json.dumps(obj))
            with self.assertRaises(ValueError):
                report.restore()


if __name__ == "__main__":
    unittest.main()
