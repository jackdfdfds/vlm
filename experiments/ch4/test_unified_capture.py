"""CPU checks on the numeric-prompt feature checkpoint contract."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from experiments.ch4 import unified_capture as cap


class CaptureTests(unittest.TestCase):
    def setUp(self):
        self.early = np.ones(3584, np.float32)
        self.scores = np.ones((4, 20), np.float32)
        self.values = [(self.early, self.scores)]*2

    def test_replay_and_stale_binding(self):
        with TemporaryDirectory() as td:
            path = Path(td)/"000.npz"
            cap.save(path, self.values, 20, "a")
            blob = path.read_bytes()
            for got, expected in zip(cap.read(blob, 20, "a"), self.values[0], strict=True):
                np.testing.assert_array_equal(got, expected)
            with self.assertRaisesRegex(ValueError, "changed"):
                cap.read(blob, 20, "b")
            with self.assertRaisesRegex(ValueError, "Malformed"):
                cap.read(blob, 19, "a")
            with self.assertRaisesRegex(ValueError, "depend"):
                cap.save(path, [self.values[0], (self.early, self.scores+1)], 20, "a")
            self.assertEqual(path.read_bytes(), blob)

    def test_nonfinite_or_unusable_heads(self):
        for scores in (self.scores*-1, self.scores/np.nan, self.scores[:3], self.scores.astype(float)):
            with self.assertRaises(ValueError):
                cap.verify(self.early, scores, 20)
        self.scores[2] = 0.
        with self.assertRaises(ValueError):
            cap.verify(self.early, self.scores, 20)

    def test_approved_pack_and_checkpoint_collision(self):
        key = "train-01"
        jobs = {key: dict(jobs=[dict(index=0)])}
        with TemporaryDirectory() as td, patch.object(cap.limits, "read_jobs", return_value=jobs), \
                patch.object(cap, "binding", return_value=(None, 20, "a")):
            root = Path(td)
            (root/"limits").mkdir()
            (root/"limits/jobs.json").write_bytes(b"test")
            path = root/"000.npz"
            cap.save(path, self.values, 20, "a")
            export = root/"test.zip"
            with ZipFile(export, "w") as z:
                z.write(path, path.name)
            sha = cap.digest(export.read_bytes())
            cap.collect(key, export, sha, root)
            cap.collect(key, export, sha, root)
            with self.assertRaises(ValueError):
                cap.collect("holdout-01", export, sha, root)
            with self.assertRaises(ValueError):
                cap.collect(key, export, "other", root)
            (root/"unified"/key/path.name).write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Incompatible"):
                cap.collect(key, export, sha, root)
            with ZipFile(export, "w") as z:
                z.write(path, "../000.npz")
            with self.assertRaisesRegex(ValueError, "unexpected"):
                cap.collect(key, export, cap.digest(export.read_bytes()), root)


if __name__ == "__main__":
    unittest.main()
