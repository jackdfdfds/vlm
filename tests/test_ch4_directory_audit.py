"""Synthetic CPU-only checks. No GPU, real images or references required."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np

from experiments.ch4 import directory_audit as audit
from experiments.ch4 import budget_pilot as pilot
from experiments.ch4.directory_probe import CONTROL, fingerprint


class DirectoryAuditTest(unittest.TestCase):
    def replace(self, obj, key, value):
        p = patch.object(obj, key, value)
        p.start()
        self.addCleanup(p.stop)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)/"outputs/raw/budget"
        self.root.mkdir(parents=True)
        self.report = self.root.parents[1]/"ch4_probe/budget.json"
        self.report.parent.mkdir()
        self.config = self.root/"config.yaml"
        self.config.write_bytes(b"test: true\r\n")
        self.replace(audit, "CONFIG", self.config)
        self.replace(audit, "CONFIG_SHA", pilot.digest(b"test: true\n"))
        items = []
        with zipfile.ZipFile(self.root/"inputs.zip", "w") as z:
            for j in range(32):
                blob = f"private_image{j}".encode()
                sha = pilot.digest(blob)
                z.writestr(sha, blob)
                for i in (2*j, 2*j+1):
                    items.append(dict(index=i, image_sha256=sha, question=f"private_question{i}"))
            z.writestr("inputs.json", json.dumps(items))
        pack = pilot.digest((self.root/"inputs.zip").read_bytes())
        self.replace(pilot, "PACK_SHA256", pack)
        env = ["NVIDIA GeForce RTX 4090", "2.13.0+cu132"]
        l4 = ["NVIDIA L4", "2.14.1+cu130"]
        self.meta = dict(model=pilot.MODEL, torch=l4[1], gpu=l4[0], transformers="5.27.1",
                         config=audit.CONFIG_SHA, pack=pack, prefix=12, limit=8192,
                         control=CONTROL, records=[])
        summary = dict(protocol=dict(questions=64, grouped_sdpa=True, short_answer=False,
                                    limit=8192, labels=pilot.LANES),
                       replica=dict(indices=audit.REPLICA, primary_gpu_torch=env, replica_gpu_torch=l4),
                       records=[])
        geometry = dict(visual=40, anchors=4, pages=9, k_by_label=dict(R083=1, R20=2, R30=3, R50=5, F=9))
        self.arrays = {}
        hashes = {"grouped": [], "l4_grouped": []}
        for folder in hashes:
            (self.root/folder).mkdir()
        for i, q in enumerate(items):
            results = {k: dict(tokens=[987654, i]+[j]*10+[0], eos=True, text="private_text", added=0)
                       for j, k in enumerate(pilot.LANES)}
            row = dict(**q, **geometry, model=pilot.MODEL, gpu=env[0], pytorch=env[1],
                       transformers="5.27.1", pack_sha256=pack, seed=42+i, short_answer=False,
                       limit=8192, history=[777777, i], results=results, k=1, layout="Yes",
                       peak_bytes=100, elapsed_s=1, grouped_sdpa=True)
            summary["records"].append(dict(index=i, image_index=i//2, **geometry, results={
                k: dict(tokens=13, added=0, truncated=False) for k in pilot.LANES}))
            self.arrays[f"q{i}"] = np.full((4, 8, 9), .01, dtype="f")
            if i % 2 == 0:
                self.arrays[f"control{i//2}"] = np.full((4, 8, 9), .02, dtype="f")
            ids = {k: x["tokens"][:12] for k, x in results.items()}
            # One first-token mismatch, one later R20 mismatch.
            if i == 4:
                for seq in ids.values():
                    seq[0] += 1
            if i == 16:
                ids["R20"][11] += 1
            self.meta["records"].append(dict(index=i, seed=42+i, image_sha256=q["image_sha256"],
                **geometry, history=fingerprint(row["history"]), first=fingerprint(ids["F"][:1]),
                prefixes={k: fingerprint(v) for k, v in ids.items()}))
            for folder in hashes:
                if folder == "l4_grouped":
                    if i not in audit.REPLICA:
                        continue
                    row.update(gpu=l4[0], pytorch=l4[1])
                    if i == 0:
                        row["results"]["R20"]["tokens"][6] += 1
                data = json.dumps(row).encode()+b"\n"
                hashes[folder].append(pilot.digest(data))
                (self.root/folder/f"{i:03d}.json").write_bytes(data.replace(b"\n", b"\r\n"))
        self.replace(audit, "RAW_SHA", {k: fingerprint(v) for k, v in hashes.items()})
        public = json.dumps(summary).encode()+b"\n"
        self.report.write_bytes(public.replace(b"\n", b"\r\n"))
        self.replace(audit, "BUDGET_SHA", pilot.digest(public))

    def read(self):
        np.savez(self.root/"signals.npz", meta=json.dumps(self.meta), **self.arrays)
        return audit.load_evidence(self.root)

    def test_matching_counts_and_privacy(self):
        scores, controls, info = self.read()
        self.assertEqual((len(scores), len(controls)), (64, 32))
        np.testing.assert_array_equal(scores[0], self.arrays["q0"])
        np.testing.assert_array_equal(controls[31], self.arrays["control31"])
        for name, first, all_lanes in (("primary_4090", 63, 62), ("replica_l4", 16, 14)):
            a = info[name]
            self.assertEqual((a["first_matches"], a["all_prefix_matches"]), (first, all_lanes))
            self.assertEqual(a["prefix_matches"]["R20"], all_lanes)
            self.assertEqual(a["prefix_matches"]["F"], first)
        for private in ("private_", "987654", "777777", '"records"', '"history"'):
            self.assertNotIn(private, json.dumps(info, allow_nan=False))

    def test_reject_bad_replay_binding(self):
        entry = self.meta["records"][32]
        for data, k, wrong in ((self.meta, "control", "bad"), (self.meta, "limit", 12),
                               (self.meta, "config", "a"*64), (self.meta, "pack", "f"*64),
                               (entry, "seed", 0), (entry, "pages", 8), (entry, "index", 30),
                               (entry, "history", "f"*64), (entry, "first", "f"*64)):
            with self.subTest(k=k), patch.dict(data, {k: wrong}), self.assertRaises(ValueError):
                self.read()

    def test_reject_invalid_arrays(self):
        for key, wrong in (("q1", np.zeros((4, 8, 8), "f")), ("control31", np.ones((4, 8, 9), "f")),
                           ("q8", np.full((4, 8, 9), np.nan, "f")), ("q0", self.arrays["q0"].astype("d")),
                           ("q7", -self.arrays["q7"]), ("private_extra", np.arange(1))):
            with self.subTest(key=key), patch.dict(self.arrays, {key: wrong}), self.assertRaises(ValueError):
                self.read()
        del self.arrays["q34"]
        with self.assertRaises(ValueError):
            self.read()

    def test_reject_modified_artifacts(self):
        for path in (self.config, self.report, self.root/"inputs.zip", self.root/"l4_grouped/050.json",
                     self.root/"grouped/063.json"):
            old = path.read_bytes()
            path.write_bytes(old + b" ")
            with self.subTest(file=path.name), self.assertRaises(ValueError):
                self.read()
            path.write_bytes(old)


if __name__ == "__main__":
    unittest.main()
