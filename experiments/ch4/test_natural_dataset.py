"""Local CPU tests. No real questions, network, large model or historical packs required."""
from collections import Counter
from copy import deepcopy
from io import BytesIO
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

import numpy as np
from PIL import Image

from experiments.ch4 import natural_dataset as dataset, natural_doc, natural_preview
from experiments.ch4.natural_pack import read_shard


def mock_row(i, ds="DocVQA"):
    questions = [dict(question_id=f"{i}-{n}", question=f"Item {i}-{n}?", type="field",
                      reference="private", answers=["private"], shard="source.parquet")
                 for n in range(1 if ds == "TabMWP" else 2)]
    return dict(dataset=ds, split="train", source="official", group_id=f"g{i}", image_id=f"f{i}",
                image_path=f"{i}.png", image_sha256=dataset.digest(str(i).encode()),
                questions=questions, width=4, height=4)


class NaturalDatasetTest(unittest.TestCase):
    def test_dedup(self):
        db = dataset.Dedup()
        zeros = np.zeros((64, 64), dtype=np.int16)
        self.assertEqual(db.accept(mock_row(1), (4, 4, "a"), zeros), "eligible")
        self.assertEqual(db.accept(mock_row(2), (4, 4, "a"), zeros+5), "bytes_or_rgb")
        self.assertEqual(db.accept(mock_row(2), (4, 4, "b"), zeros), "similar_thumbnail")
        self.assertEqual(db.accept(dict(mock_row(2), group_id="g1"), (4, 4, "b"), zeros+1),
                         "image_or_group")
        row = mock_row(2)
        row["questions"][0]["question"] = "  ＩＴＥＭ   1-0! "
        self.assertEqual(db.accept(row, (4, 4, "b"), zeros+1), "prompt")
        row = mock_row(2)
        row["questions"][0]["question_id"] = "1-1"
        self.assertEqual(db.accept(row, (4, 4, "b"), zeros+1), "question_id")
        self.assertEqual(db.accept(mock_row(2), (4, 4, "b"), zeros+1), "eligible")

    def test_only_train_and_checked_answers(self):
        row = mock_row(1)
        dataset.validate(row, "DocVQA")
        for invalid in (dict(row, split="test"), dict(row, image_path="../f.png"),
                        dict(row, group_id=""), dict(row, questions=row["questions"][:1])):
            with self.assertRaises(ValueError):
                dataset.validate(invalid, "DocVQA")
        row["questions"][0]["answers"] = ["wrong"]
        with self.assertRaises(ValueError):
            dataset.validate(row, "DocVQA")
        with self.assertRaises(ValueError):
            dataset.validate(mock_row(1, "TextVQA"), "TextVQA")

    def test_one_pair_per_document(self):
        def item(i, p):
            return dict(question_id=i, question=f"Q{i}", answers=[f"A{i}"], data_split="train",
                        other_metadata=dict(ucsf_document_id="doc", ucsf_document_page_no=p,
                                            image=f"doc_{p}.png"))
        rows = [item(i, i//2) for i in range(4)]
        doc, page, pair = next(iter(natural_doc.pair_documents(rows)))
        self.assertEqual(len(list(natural_doc.pair_documents(rows))), 1)
        self.assertEqual({q["other_metadata"]["image"] for q in pair}, {page})
        self.assertEqual(doc, "doc")
        with self.assertRaises(ValueError):
            list(natural_doc.pair_documents(rows+rows))

    def test_shard_strata(self):
        sizes = dict(chart=120, doc=120, text=120, read=60, count=60,
                     cell=60, frequency=60, difference=60, mean=30, range=30)
        inputs = {k: [dict(image_sha256=f"{k}-{i}") for i in range(n)] for k, n in sizes.items()}
        result = list(dataset.allocate(deepcopy(inputs)))
        self.assertEqual(result, list(dataset.allocate(deepcopy(inputs))))
        self.assertEqual(Counter(s for s, _, _ in result), dataset.SPLITS)
        for split, num, records in result:
            self.assertEqual(len(records), 60)
            counts = Counter(r["image_sha256"].split("-")[0] for r in records)
            self.assertEqual(counts["mean"]+counts["range"], 5)
            self.assertEqual(counts["read"], 5)
        self.assertEqual(len({r["image_sha256"] for _, _, rows in result for r in rows}), 720)
        inputs["text"].pop()
        with self.assertRaises(ValueError):
            list(dataset.allocate(inputs))

    def test_private_join_and_blind_shard(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            records = []
            for ds in dataset.SOURCES.values():
                for _ in range(20 if ds == "TabMWP" else 10):
                    row = mock_row(len(records), ds)
                    path = root/row["image_path"]
                    Image.new("L", (4, 4), len(records)).save(path)
                    row["image_sha256"] = dataset.digest(path.read_bytes())
                    records.append(row)
            buf, private = dataset.pack(root, records, "dev", 2)
            self.assertEqual(buf, dataset.pack(root, records, "dev", 2)[0])
            self.assertEqual(len({r["uid"] for r in private}), 100)
            self.assertTrue(all(r["shard"] == 2 and r["source_shard"] == "source.parquet"
                                and r["official_split"] == "train" for r in private))
            dest = root/"data.zip"
            dataset.frozen(dest, buf, False)
            rows = read_shard(dest, dataset.digest(buf))
            self.assertEqual(rows, [{k: q[k] for k in dataset.PUBLIC_KEYS} for q in private])
            self.assertNotIn(b"private", buf)
            with self.assertRaises(ValueError):
                dataset.frozen(dest, b"changed", False)
            with self.assertRaises(ValueError):
                read_shard(dest, "unknown")
            with ZipFile(BytesIO(buf)) as z:
                files = {n: z.read(n) for n in z.namelist()}
            for bad in (dict(reference="gold"), dict(index=100), dict(question=rows[2]["question"]),
                        dict(image_sha256="a"*64), dict(question="")):
                files["inputs.json"] = dataset.encode([dict(rows[0], **bad), *rows[1:]])
                with ZipFile(dest, "w") as out:
                    for key, blob in files.items():
                        out.writestr(key, blob)
                with self.assertRaises(ValueError):
                    read_shard(dest, dataset.digest(dest.read_bytes()))

    def test_viewer_excludes_evaluation(self):
        row = dict(mock_row(1), uid="train-01-000", image_path="doc/1.png",
                   reference="a", question="</script><script>alert(1)")
        for split in ("dev", "holdout"):
            content = dataset.encode(dict(row, split=split))
            with self.assertRaises(ValueError):
                natural_preview.render(content, dataset.digest(content))
        content = dataset.encode(row)
        page = natural_preview.render(content, dataset.digest(content))
        self.assertNotIn("</script><script>alert(1)", page)
        self.assertEqual(page.count("</script>"), 1)
        with self.assertRaises(ValueError):
            natural_preview.render(content, "unexpected")
        for path in ("https://example.org/image.jpg", "doc/../train.png", "//example.org/r.png"):
            invalid = dataset.encode(dict(row, image_path=path))
            with self.assertRaises(ValueError):
                natural_preview.render(invalid, dataset.digest(invalid))


if __name__ == "__main__":
    unittest.main()
