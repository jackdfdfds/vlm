"""CPU-only generation contracts with synthetic inputs and fake lane calls."""
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock
from zipfile import ZipFile

import numpy as np

from experiments.ch4 import final_probe as fp
from experiments.ch4.instruct_report import directory_stats


QUESTION = dict(index=0, image_sha256="a"*64, question="Example?")
SHA = "f"*64
RUNTIME = dict(gpu="synthetic", pytorch="sim", transformers="sim")


def simulate(suffix, label):
    n, a, pages = 256, 20, 59
    k = fp.probe.widths(n, a, pages)[label]
    full = label == "F"
    directory = 0 if full else pages*6208
    kv = (2*n+26*(a+4*k))*2048+directory
    scores = np.random.default_rng(10).random((4, pages), dtype=np.float32)/pages
    lane = dict(history=[8], prediction="2", first_reply="Yes", tokens=[7],
                generated_tokens=2, truncated=False, k=0 if full else k, pcie_bytes=0 if full else k*fp.p.BYTES,
                gpu_directory_mb=directory/2**20, live_visual_kv_mb=kv/2**20,
                ttft_ms=10., decode_ms=1., routing_ms=0., e2e_ms=11.)
    return (None, lane, None) if full else ([n, a, pages], lane, scores)


class TestFinalProbe(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)/"mock"
        self.folder.mkdir()
        self.path = self.folder/"000.json"

    def run_one(self, call, number=True):
        return fp.resume(self.path, QUESTION, SHA, number, RUNTIME, call)

    def test_seven_distinct_paths_and_descriptors(self):
        call = Mock(side_effect=simulate)
        self.assertEqual(self.run_one(call), 7)
        self.assertEqual([args.args for args in call.call_args_list],
                         [(fp.limits.NUMBER_SUFFIX, label) for label in fp.probe.order(SHA, 0)])
        self.assertEqual(self.run_one(call), 0)
        self.assertEqual(call.call_count, 7)
        blob = self.path.read_bytes()
        raw = json.loads(blob)
        scores, feature = fp.read_features(self.path.with_suffix(".npz"), blob, raw)
        widths = [v["k"] for v in raw["results"].values()]
        np.testing.assert_array_equal(feature, directory_stats(scores, widths))
        self.assertEqual(raw["results"]["F"]["pcie_bytes"], 0)
        self.assertGreater(raw["results"]["all_pages"]["pcie_bytes"], 0)
        self.assertEqual(set(raw["score_sha256"]), set(fp.probe.RATES))
        self.assertFalse(self.path.with_suffix(".state").exists())
        with self.assertRaises(ValueError):
            self.run_one(call, False)

    def test_interruption_keeps_successful_lanes(self):
        seq = fp.probe.order(SHA, 0)
        seen = []

        def infer(suffix, label):
            self.assertEqual(suffix, fp.p.SUFFIX)
            if len(seen) == 3:
                raise TimeoutError
            seen.append(label)
            return simulate(suffix, label)

        with self.assertRaises(TimeoutError):
            self.run_one(infer, False)
        self.assertFalse(self.path.exists())
        self.assertEqual(seen, seq[:3])
        with self.assertRaises(ValueError):
            self.run_one(simulate, True)
        call = Mock(side_effect=simulate)
        self.assertEqual(self.run_one(call, False), 4)
        self.assertEqual([args.args[1] for args in call.call_args_list], seq[3:])

    def test_changed_preselection_blocked(self):
        def different(suffix, label):
            g, lane, s = simulate(suffix, label)
            if label == "R20":
                s[1, 1] += 1e-4
            return g, lane, s
        with self.assertRaisesRegex(ValueError, "First-group"):
            self.run_one(different)
        self.assertFalse(self.path.exists())

    def test_export_and_pair_binding(self):
        self.run_one(simulate)
        fp.export(self.folder, 0, 1)
        with ZipFile(self.folder.parent/"mock_0_1.zip") as archive:
            self.assertEqual(archive.namelist(), ["000.json", "000.npz"])
            feature = archive.read("000.npz")
            blob = archive.read("000.json")
        raw = json.loads(blob)
        fp.read_features(io.BytesIO(feature), blob, raw)
        with self.assertRaisesRegex(ValueError, "Changed prediction"):
            fp.read_features(io.BytesIO(feature), blob+b" ", raw)
        raw["score_sha256"]["R30"] = "b"*64
        with self.assertRaises(ValueError):
            fp.read_features(io.BytesIO(feature), blob, raw)

    def test_tampered_costs_or_identity_rejected(self):
        self.run_one(simulate)
        blob = self.path.read_bytes()
        for key in ("k", "pcie_bytes", "gpu_directory_mb", "live_visual_kv_mb"):
            raw = json.loads(blob)
            raw["results"]["all_pages"][key] += 1
            with self.assertRaises(ValueError):
                fp.check(raw, QUESTION, SHA, True)
        with self.assertRaises(ValueError):
            fp.check(json.loads(blob), dict(QUESTION, question="Changed"), SHA, True)


if __name__ == "__main__":
    unittest.main()
