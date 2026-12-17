"""No GPU or public files required. Validate blind packs and shard provenance."""
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import zipfile

from PIL import Image

from experiments.ch4 import budget_pilot as pilot


class BlindPackTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.raw, self.joined = self.root/"raw", self.root/"joined"
        self.raw.mkdir()
        (self.root/"charts").mkdir()
        rows = []
        for i in range(32):
            blob = io.BytesIO()
            Image.new("RGB", (3, 2), (i, i, i)).save(blob, "PNG")
            name = f"{i}.png"
            (self.root/"charts"/name).write_bytes(blob.getvalue())
            chart = i < 16
            questions = [dict(question=f"Question {j}", answer_form="numeric",
                              reference="9", type="read") for j in range(2)]
            rows.append(dict(dataset="ChartQA" if chart else "TabMWP", source="fixture",
                             split="train", image_id=name, image_path="charts/"+name,
                             image_sha256=pilot.digest(blob.getvalue()), questions=questions))
        manifest = self.root/"manifest.jsonl"
        manifest.write_bytes("\n".join(map(json.dumps, rows)).encode())
        pin = (manifest.name, pilot.digest(manifest.read_bytes()))
        manifests = patch.object(pilot, "MANIFESTS", (pin,))
        manifests.start()
        self.addCleanup(manifests.stop)
        pack_pin = patch.object(pilot, "PACK_SHA256", None)
        pack_pin.start()
        self.addCleanup(pack_pin.stop)
        pilot.prepare(self.root)
        self.items, self.sha = pilot.read_pack(self.root/"inputs.zip")
        for i, q in enumerate(self.items[:2]):
            shard = dict(q, model=pilot.MODEL, pack_sha256=self.sha, seed=i+42, short_answer=False,
                         gpu="fixture", pytorch="v1", transformers="v2", k=6, visual=256,
                         anchors=20, pages=59, layout="Yes", peak_bytes=500, elapsed_s=1,
                         k_by_label=dict(R083=6, R20=13, R30=20, R50=32, F=59),
                         limit=50, history=[9], results={k: dict(tokens=[42, 1], eos=True)
                                                       for k in pilot.LANES})
            pilot.atomic_json(self.raw/f"{i:03d}.json", shard)

    def test_prepare_and_join(self):
        with patch.object(pilot, "PACK_SHA256", "a"*64):
            with self.assertRaises(ValueError):
                pilot.read_pack(self.root/"inputs.zip")
        self.assertEqual(len(self.items), 64)
        with zipfile.ZipFile(self.root/"inputs.zip") as z:
            self.assertEqual(set(z.namelist()), {"inputs.json"} | {q["image_sha256"] for q in self.items})
        for q in self.items:
            self.assertEqual(set(q), {"index", "image_sha256", "question"})
        pilot.join(self.root, self.raw, self.joined, 2)
        for i, task in enumerate(["read", "trend"]):
            r = json.loads((self.joined/f"{i:03d}.json").read_bytes())
            self.assertEqual((r["answer"], r["task"], r["answer_form"]), ("9", task, "numeric_or_year"))

    def test_mixed_or_leaky_raw_rejected(self):
        path = self.raw/"001.json"
        base = json.loads(path.read_bytes())
        for change in [dict(index=0), dict(pack_sha256="0"*64), dict(question="other"),
                       dict(answer="9"), dict(task="trend"), dict(short_answer=True),
                       dict(reference="9"), dict(transformers="other"), dict(grouped_sdpa=True),
                       dict(seed=9), dict(limit=49), dict(results={})]:
            with self.subTest(change=change):
                pilot.atomic_json(path, {**base, **change})
                with self.assertRaises(ValueError):
                    pilot.join(self.root, self.raw, self.joined, 2)

    def test_changed_references_and_manifest_rejected(self):
        path = self.root/"references.json"
        refs = json.loads(path.read_bytes())
        refs["rows"][1]["answer"] = "changed"
        pilot.atomic_json(path, refs)
        with self.assertRaises(ValueError):
            pilot.join(self.root, self.raw, self.joined, 2)
        refs["rows"][1]["answer"] = "9"
        refs["rows"].reverse()
        pilot.atomic_json(path, refs)
        with self.assertRaises(ValueError):
            pilot.join(self.root, self.raw, self.joined, 2)
        with patch.object(pilot, "MANIFESTS", [("manifest.jsonl", "f"*64)]):
            with self.assertRaises(ValueError):
                pilot.prepare(self.root)


if __name__ == "__main__":
    unittest.main()
