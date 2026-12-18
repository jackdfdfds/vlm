"""End-to-end synthetic checks for checkpoint import, joining and label integrity."""
import base64
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from experiments.ch4 import natural_collect as nc, natural_experiment as exp
from experiments.ch4 import natural_format as fmt, natural_score as ns
from experiments.ch4.natural_ablation_plot import frontier
from experiments.ch4.test_natural_score import mock_shard


class NaturalExperimentTest(unittest.TestCase):
    def test_frontier(self):
        self.assertEqual(frontier([(3, 4), (1, 2), (1, 3), (2, 3), (3, 4), (4, 3)]),
                         [(1, 3), (3, 4)])

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        signature = mock_shard(self.base)
        for key, value in dict(OUT=self.base, MANIFEST_SHA=signature).items():
            p = patch.object(ns, key, value)
            p.start()
            self.addCleanup(p.stop)

    def test_accept_partial_idempotent_refuse_conflicting_or_damaged(self):
        folder = self.base/"run/train-01"
        archive = self.base/"train-01_0_2.zip"
        with ZipFile(archive, "w") as z:
            for name in ("000.json", "001.json", "000.npz", "001.npz"):
                z.write(folder/name, name)
        payload = archive.read_bytes()
        signature = ns.digest(payload)
        encoded = self.base/"train-01_0_2.zip.b64"
        encoded.write_bytes(base64.b64encode(payload)+b"\n")
        with patch.object(nc, "RUNTIME", {k: "mock" for k in nc.RUNTIME}):
            dest = folder/"000.json"
            dest.unlink()
            second = folder/"001.npz"
            old = second.read_bytes()
            second.write_bytes(b"conflict")
            with self.assertRaisesRegex(ValueError, "differs"):
                nc.collect(archive, signature, self.base)
            self.assertFalse(dest.exists())
            self.assertEqual(second.read_bytes(), b"conflict")
            second.write_bytes(old)
            with self.assertRaisesRegex(ValueError, "SHA"):
                nc.collect(archive, "bad", self.base)
            self.assertFalse(dest.exists())
            nc.collect(encoded, signature, self.base)
            nc.collect(archive, signature, self.base)
            self.assertTrue(dest.exists())
            self.assertFalse(list(folder.glob("*.part")))
            with ZipFile(archive, "a") as z:
                z.writestr("../bogus", "0")
            with self.assertRaisesRegex(ValueError, "members"):
                nc.collect(archive, ns.digest(archive.read_bytes()), self.base)
        with self.assertRaises(ValueError):
            nc.collect(Path("holdout-01_0_2.zip"), signature, self.base)

    def test_verified_vectors_and_blind_inputs(self):
        rows, evidence = fmt.load([1], self.base)
        with patch.object(exp, "SHARDS", {"train": [1]}):
            items, features, k, kv, stamps = exp.blind("train", self.base)
        self.assertEqual(stamps, evidence)
        self.assertEqual(features["directory"].shape, (100, 11))
        self.assertEqual(set(items[0]), {"question", "index", "image_sha256"})
        self.assertTrue((exp.labels(rows, "k") == k).all())
        self.assertGreater(kv.min(), 0)
        dest = self.base/"scores.json"
        report = fmt.report(rows, evidence, [])
        ns.atomic_json(dest, report)
        exp.check_train(rows, evidence, dest)
        report["records"][0]["formatted"][-1] = 0
        ns.atomic_json(dest, report)
        with self.assertRaisesRegex(ValueError, "vectors"):
            exp.check_train(rows, evidence, dest)
        rows[0]["results"]["F"]["formatted"] = 0
        view = exp.score_view(rows, "formatted")
        self.assertEqual(view[0]["results"]["F"]["correct"], 0)
        self.assertEqual(rows[0]["results"]["F"]["correct"], 1)

    def test_dev_only_by_explicit_request(self):
        base = self.base
        for split in ("holdout", "other"):
            with self.assertRaises(ValueError):
                ns.load([1], base, split=split)
            with self.assertRaises(ValueError):
                ns.references(split, base)
        with self.assertRaises(ValueError):
            ns.load([4], base, split="dev")
        manifest = ns.manifest()
        (base/"upload/dev").mkdir()
        (base/"upload/dev/dev-01.zip").write_bytes((base/"upload/train/train-01.zip").read_bytes())
        manifest["shards"].append(dict(manifest["shards"][0], path="upload/dev/dev-01.zip"))
        (base/"run/train-01").rename(base/"run/dev-01")
        refs = [dict(r, split="dev", uid=r["uid"].replace("train", "dev"),
                     group_id=r["image_sha256"], pixel_sha256=r["image_sha256"])
                for r in ns.references("train", base)]
        raw = "".join(json.dumps(r)+"\n" for r in refs).encode()
        (base/"local/dev.jsonl").write_bytes(raw)
        manifest["splits"]["dev"] = dict(references_sha256=ns.digest(raw))
        with patch.object(ns, "manifest", return_value=manifest):
            rows, evidence = fmt.load([1], base, split="dev")
            self.assertIn("dev-01", evidence)
            meta = exp.metadata(rows, "dev", base)
            self.assertEqual(meta[0]["uid"], "dev-01-000")
            self.assertNotIn("reference", meta[0])
            rows[0], rows[1] = rows[1], rows[0]
            with self.assertRaises(ValueError):
                exp.metadata(rows, "dev", base)


if __name__ == "__main__":
    unittest.main()
