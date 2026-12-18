"""Synthetic fresh_v1 archives. Never access a real answer file or GPU result."""
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from PIL import Image

from experiments.ch4 import fresh_collect as fc
from experiments.ch4.test_fresh_probe import infer


def synthetic_entry(q, sha, numeric):
    fp = fc.FP
    meta = fp.header(sha, numeric)
    lanes, hashes = {}, {}
    for label in fp.LABELS:
        geom, lane, scores, early = infer(meta["suffix"], label)
        if label == "F":
            lane["k"] = pages
        else:
            n, anchors, pages = geom
            hashes[label] = fp.validate_scores(scores, pages)
            lane["early_sha256"] = fc.fr.early_sha(early)
            directory, vec = scores, early
        lanes[label] = lane
    lanes["R20"]["prediction"] = "5"
    lanes["R50"].update(truncated=True, tokens=[7]*64, generated_tokens=64)
    lanes["F"].update(prediction="", tokens=[], generated_tokens=1)
    raw = dict(**meta, **q, **fp.limits.RUNTIME, fresh_script=fc.fr.SCRIPT,
               order=fp.probe.order(sha, q["index"]), visual=n, anchors=anchors, pages=pages,
               score_sha256=hashes, results=lanes)
    blob = json.dumps(raw).encode()
    feature = BytesIO()
    np.savez(feature, scores=directory, directory=fp.descriptors(directory, raw), raw_sha=fc.digest(blob))
    shallow = BytesIO()
    np.save(shallow, vec, allow_pickle=False)
    return blob, feature.getvalue(), shallow.getvalue()


def synthetic_release(root):
    refs, shards, exports = [], [], {}
    for directory in ("upload/fresh", "local", "run"):
        (root/directory).mkdir(parents=True)
    for s, name in enumerate(fc.FILES, 1):
        path = root/"upload/fresh"/name
        items = []
        with ZipFile(path, "w") as z:
            for i in range(60):
                buf = BytesIO()
                Image.new("RGB", (3, 3), (s, i, 0)).save(buf, format="PNG")
                h = fc.digest(buf.getvalue())
                z.writestr(h, buf.getvalue())
                for _ in range(2 if i < 40 else 1):
                    j = len(items)
                    item = dict(index=j, question=f"synthetic prompt {s} {j}", image_sha256=h)
                    refs.append(dict(**item, uid=f"fresh-{s:02d}-{j:03d}", shard=s, split="fresh",
                                     official_split="train", group_id=h, pixel_sha256=fc.digest(h.encode()),
                                     dataset=fc.ns.SOURCES[j//20], reference="2", answers=["2"]*10))
                    items.append(item)
            z.writestr("inputs.json", json.dumps(items))
        sha = fc.digest(path.read_bytes())
        shards.append(dict(path="upload/fresh/"+name, sha256=sha))
        out = root/"run"/name
        with ZipFile(out, "w") as z:
            for q in items:
                entry = synthetic_entry(q, sha, q["index"] >= 80)
                for ext, val in zip(fc.fr.EXTENSIONS, entry, strict=True):
                    z.writestr(f"{q['index']:03d}.{ext}", val)
        exports[name] = fc.digest(out.read_bytes())
    payload = b"".join(fc.fd.nd.encode(q) for q in refs)
    (root/"local/fresh.jsonl").write_bytes(payload)
    (root/"local/exports.json").write_bytes(fc.fd.nd.encode(exports))
    manifest = dict(version="fresh_v1", shards=shards, splits=dict(fresh=dict(references_sha256=fc.digest(payload))))
    data = fc.fd.nd.encode(manifest)
    (root/"manifest.json").write_bytes(data)
    return fc.digest(data)


class TestFreshCollect(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        root = Path(temp.name)
        sha = synthetic_release(root)
        scope = patch.multiple(fc.fd, DEST=root, MANIFEST_SHA=sha)
        scope.start()
        cls.addClassCleanup(scope.stop)

    def test_eligible_inputs_and_independent_scoring(self):
        with patch.object(fc.fmt, "grade", side_effect=AssertionError("Scoring during allocation")):
            x, d, groups = fc.blind()
        self.assertEqual(set(d), {"k", "kv", "image", "source"})
        self.assertEqual(set(x), {"early", "directory", "length", "colour", "pages"})
        for key, size in (("early", 3584), ("directory", 11), ("length", 1)):
            self.assertEqual(x[key].shape, (300, size))
            self.assertEqual(x[key].dtype, np.float64)
        self.assertEqual({k: len(v) for k, v in groups.items()},
                         dict(images=180, pixels=180, documents=180))
        np.testing.assert_array_equal(d["image"][:6], [0, 0, 1, 1, 2, 2])
        np.testing.assert_array_equal(np.bincount(d["source"]), [60]*5)
        np.testing.assert_array_equal(x["colour"], 1)
        np.testing.assert_array_equal(x["pages"], 59)
        np.testing.assert_array_equal(d["kv"], (2*256+26*20)*2048+59*6208+d["k"]*fc.r.BYTES)
        y, summary = fc.grade()
        np.testing.assert_array_equal(y, np.tile([1, 0, 1, 0], (300, 1)))
        self.assertEqual(summary["generations"], 2100)
        self.assertEqual(summary["truncated"], 300)
        self.assertEqual(summary["empty"], 300)
        self.assertEqual(summary["errors"], 0)
        self.assertEqual(summary["fixed"]["all_pages"]["correct"], 300)
        self.assertEqual(summary["fixed"]["F"]["mean_refill_mib"], 0)
        self.assertGreater(summary["fixed"]["all_pages"]["mean_refill_mib"], 0)
        for forbidden in ("synthetic prompt", "history", "image_sha256", "prediction", "reference"):
            self.assertNotIn(forbidden, json.dumps(summary, allow_nan=False))

    def test_tampered_exports_and_manifest(self):
        manifest, exports = fc.release()
        with patch.object(fc.fd, "MANIFEST_SHA", "a"*64):
            with self.assertRaisesRegex(ValueError, "release"):
                fc.release()
        exports[fc.FILES[0]] = "0"*64
        with self.assertRaisesRegex(ValueError, "export"):
            next(fc.records(manifest, exports, answers=False))
        manifest["splits"]["fresh"]["references_sha256"] = "0"*64
        with self.assertRaisesRegex(ValueError, "reference"):
            next(fc.records(manifest, exports, answers=True))

    def test_prompt_runtime_and_early_binding(self):
        manifest, _ = fc.release()
        sha = manifest["shards"][0]["sha256"]
        pack = fc.fd.DEST/"upload/fresh"/fc.FILES[0]
        item = fc.FP.read_shard(pack, sha)[0]
        with ZipFile(fc.fd.DEST/"run"/fc.FILES[0]) as z:
            with self.assertRaises(ValueError):
                fc.pair(z, item, sha, True)
            with patch.dict(fc.FP.limits.RUNTIME, gpu="other"):
                with self.assertRaisesRegex(ValueError, "runtime"):
                    fc.pair(z, item, sha, False)
            fields = {ext: z.read("000."+ext) for ext in fc.fr.EXTENSIONS}
        buf = BytesIO()
        np.save(buf, np.ones(3584, np.float32))
        fields["early.npy"] = buf.getvalue()
        archive = BytesIO()
        with ZipFile(archive, "w") as z:
            for ext, value in fields.items():
                z.writestr("000."+ext, value)
        with ZipFile(archive) as z, self.assertRaisesRegex(ValueError, "shallow"):
            fc.pair(z, item, sha, False)

    def test_order_and_metadata_whitelist(self):
        manifest, exports = fc.release()
        tags = fc.metadata(manifest, answers=False)
        self.assertEqual(set(tags[0]), set(fc.TAGS))
        self.assertTrue(all("answers" not in t and "reference" not in t for t in tags))
        tags[0], tags[1] = tags[1], tags[0]
        with patch.object(fc, "metadata", return_value=tags):
            with self.assertRaisesRegex(ValueError, "order"):
                next(fc.records(manifest, exports, answers=False))


if __name__ == "__main__":
    unittest.main()
