"""Synthetic data only. No reads of project images or reference files."""
from copy import deepcopy
from io import BytesIO
import json
import unittest

import numpy as np
from PIL import Image

from experiments.ch4 import final_audit as audit


def ledger():
    return {k: set() for k in audit.KEYS}


def image(value):
    stream = BytesIO()
    Image.new("RGB", (3, 4), (value, value, value)).save(stream, format="PNG")
    return stream.getvalue()


def pair(i=0):
    blob = image(i)
    pix, _ = audit.nd.describe(blob)
    return [dict(dataset="DocVQA", image_id=str(i), group_id=i+1, width=3, height=4,
                 image_sha256=audit.nd.digest(blob), pixel_sha256=pix[2],
                 question=f"Who {i} {j}?", question_id=f"{i}-{j}") for j in range(2)], blob


class TestFinalAudit(unittest.TestCase):
    def test_blind_order_joins_reference_and_rejects_extra_keys(self):
        rows = [dict(index=i, official_split="train", split="dev", shard=2,
                     uid=f"dev-02-{i:03d}", dataset=audit.ns.SOURCES[i//20],
                     image_sha256="a"*64, question=f"Q {i}", reference="yes", answers=["yes"])
                for i in range(100)]
        public = [{k: r[k] for k in audit.nd.PUBLIC_KEYS} for r in rows]
        audit._bind(rows, public, "dev", 2)
        for change in (dict(index=1), dict(question="wrong"), dict(reference="yes")):
            with self.assertRaises(ValueError):
                audit._bind(rows, [dict(public[0], **change), *public[1:]], "dev", 2)
        with self.assertRaises(ValueError):
            audit._bind(rows, public, "train", 2)

    def test_rgb_original_order_and_singletons(self):
        rows, blob = pair()
        audit._register(ledger(), rows, blob, None)
        for invalid in (rows[:1], rows+rows, [rows[0], dict(rows[1], group_id=999)],
                        [dict(r, pixel_sha256="wrong") for r in rows]):
            with self.assertRaises(ValueError):
                audit._register(ledger(), invalid, blob, None)
        with self.assertRaises(ValueError):
            audit._register(ledger(), rows, image(10), None)

    def test_reordered_table_contents(self):
        source = dict(table="foo|10\nbar|20", split="train", question="A?", answer="4")
        data = dict(source, table="20|bar\n10|foo")
        group = json.dumps(audit.tables.canonical(source), separators=(",", ":")).encode()
        row = dict(tabmwp_id="2", image_id="TabMWP_train_2.png", question="A?", reference="4",
                   annotation_sha256=audit.tables.ANNOTATION_SHA, group_id=audit.nd.digest(group))
        self.assertEqual(audit._table_id(row, {"2": data}), row["group_id"])
        with self.assertRaises(ValueError):
            audit._table_id(row, {"2": dict(data, table="foo|10\nbar|21")})

    def test_within_split_repeated_document_or_prompt(self):
        rows, blob = pair()
        records = ledger()
        audit._register(records, rows, blob, None)
        other, blob = pair(1)
        for invalid in ([dict(r, group_id=1) for r in other],
                        [dict(other[0], question=" ＷＨＯ   0 0 !"), other[1]],
                        [dict(other[0], question_id="0-1"), other[1]]):
            with self.assertRaises(ValueError):
                audit._register(deepcopy(records), invalid, blob, None)

    def test_cross_partition_for_every_identity(self):
        for field in audit.KEYS:
            left, right = ledger(), ledger()
            left[field].add("duplicate")
            right[field].add("duplicate")
            with self.assertRaises(ValueError):
                audit._compare((left, []), (right, []))

    def test_inclusive_near_duplicate_threshold_and_counts(self):
        a = np.zeros((1, 64, 64), dtype=np.int16)
        b = a.copy()
        b[:, :16] = 1
        with self.assertRaises(ValueError):
            audit._compare((ledger(), a), (ledger(), b))
        with self.assertRaises(ValueError):
            audit._compare((ledger(), np.concatenate([a, b])))
        b[0, 16, 0] += 1
        close = audit._compare((ledger(), a), (ledger(), b))
        self.assertEqual(close["minimum_thumbnail_mae"], 1025/4096)
        three = np.concatenate([a, a+20, a+40])
        self.assertEqual(audit._compare((ledger(), three))["thumbnail_pairs"], 3)
        self.assertEqual(audit._compare((ledger(), three), (ledger(), three+5))["thumbnail_pairs"], 9)


if __name__ == "__main__":
    unittest.main()
