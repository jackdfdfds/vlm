"""Paired transcription checks. No model output or external downloads are needed."""
from collections import Counter
from io import BytesIO
import json
import unittest
from zipfile import ZipFile

from PIL import Image

from experiments.ch4 import pair_tables as pairs
from experiments.ch4.budget_report import extract_answer, normalized_match


class PairTableTest(unittest.TestCase):
    def test_exact_symbols_and_direction(self):
        schedule = [[f"Stop {r}"]+[f"{r+1}:{10+c} A.M." for c in range(5)] for r in range(9)]
        a, b = pairs.questions(schedule, "schedule", 1, True, True)
        self.assertEqual(a["answer"], "4:11 A.M.")
        self.assertEqual(b["answer"], "4:10 A.M. 4:11 A.M. 4:12 A.M. 4:13 A.M. 4:14 A.M.")
        prices = [[f"Item {r}", f"${r},567.00"] for r in range(1, 7)]
        b, a = pairs.questions(prices, "price_list", 0, False, False)
        self.assertEqual(a["answer"], "$3,567.00")
        self.assertEqual(b["answer"], "$1,567.00 $2,567.00 $3,567.00 $4,567.00 $5,567.00 $6,567.00")
        cells = [["Event", "Start", "Finish"]]+[[f"Event {r}", str(r), str(10+r)] for r in range(5)]
        a, b = pairs.questions(cells, "integer", 0, True, True)
        self.assertEqual((a["answer"], a["answer_form"]), ("1", "numeric_or_year"))
        self.assertEqual((b["answer"], b["answer_form"]), ("10 11 12 13 14", "ordered_values"))

    def test_recompressed_pixels_rejected(self):
        hashes, pixels = set(), set()
        buffers = []
        for level in (0, 9):
            f = BytesIO()
            Image.new("RGB", (24, 24), "blue").save(f, format="PNG", compress_level=level)
            buffers.append(f.getvalue())
        self.assertNotEqual(*buffers)
        pairs.check_image(buffers[0], hashes, pixels)
        for data in buffers:
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                pairs.check_image(data, hashes, pixels)

    @unittest.skipUnless((pairs.ROOT/"pairs"/"inputs.zip").is_file(), "Local paired inputs unavailable")
    def test_frozen_blind_pack_balance_and_disjointness(self):
        root = pairs.ROOT
        folder = root/"pairs"
        packed = (folder/"inputs.zip").read_bytes()
        private = (folder/"references.json").read_bytes()
        self.assertEqual(pairs.digest(packed), pairs.PACK)
        self.assertEqual(pairs.digest(private), pairs.REFERENCE_SHA)
        refs = json.loads(private)
        self.assertEqual(refs["pack_sha256"], pairs.PACK)
        rows = refs["rows"]
        old, hashes, pixels, prompts = pairs.previous(root)
        db = pairs.read_source(root)
        tables = {pairs.canonical(db[k]) for k in old}
        counts = Counter()
        with ZipFile(BytesIO(packed)) as z:
            public = json.loads(z.read("inputs.json"))
            self.assertEqual((len(public), len(rows), len(z.namelist())), (80, 80, 41))
            for i, (q, r) in enumerate(zip(public, rows, strict=True)):
                self.assertEqual(q, {k: r[k] for k in pairs.PUBLIC_KEYS})
                self.assertEqual(q["index"], i)
                self.assertNotIn(q["question"].casefold(), prompts)
                prompts.add(q["question"].casefold())
                answer = r["answer"]
                self.assertTrue(normalized_match(extract_answer(answer, True), answer, r["answer_form"]))
            for a, b in zip(rows[::2], rows[1::2], strict=True):
                sha = a["image_sha256"]
                self.assertEqual(sha, b["image_sha256"])
                self.assertEqual(sha, pairs.check_image(z.read(sha), hashes, pixels, require_png=True))
                k, group = a["tabmwp_id"], a["table_format"]
                self.assertEqual((k, group), (b["tabmwp_id"], b["table_format"]))
                self.assertNotIn(k, old)
                key = pairs.canonical(db[k])
                self.assertNotIn(key, tables)
                tables.add(key)
                self.assertEqual(pairs.classify(db[k], pairs.grid(db[k])), group)
                self.assertEqual({a["task"], b["task"]}, {"read", "complex"})
                first = a["task"] == "read"
                x, y = (a["question"], b["question"]) if first else (b["question"], a["question"])
                self.assertGreater((len(x)-len(y))*(len(x.split())-len(y.split())), 0)
                counts[group, first, len(x) > len(y)] += 1
        self.assertEqual(counts, Counter({(g, f, l): 2 for g in pairs.GROUPS
                                          for f in (False, True) for l in (False, True)}))


if __name__ == "__main__":
    unittest.main()
