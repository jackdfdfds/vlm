"""Synthetic CPU checks for protocol selection, identity, scoring and costs."""
from copy import deepcopy
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np

from experiments.ch4 import unified_labels as u


def fixture():
    refs, rows, old = [], [], []
    for i, ds in enumerate(("TabMWP", "DocVQA")):
        uid = f"train-01-{i:03d}"
        refs.append(dict(uid=uid, dataset=ds, type="lookup", question="private question",
                         image_sha256=f"img{i}", reference="42", unit=None))
        base = dict(uid=uid, dataset=ds, image=i)
        lanes = {l: dict(k=j+1, live_visual_kv_mb=j+2., pcie_bytes=j*10,
                         truncated=i == 0, correct=0, formatted=i, extended=i,
                         table_first_line=1, ttft_ms=100, sensitivity=0.)
                 for j, l in enumerate(u.LABELS)}
        rows.append(dict(base, task="lookup", first_no=False, visual=40, results=lanes))
        old.append(dict(base, strict=[0]*7, formatted=[i]*7, extended=[i]*7, truncated=[1-i]*7))
    raw = dict(uid=refs[0]["uid"], image_sha256="img0", results={})
    for p in ("legacy", "number"):
        runs = raw["results"][p] = {}
        for cap in (64, 128, 256):
            runs[cap] = {}
            for j, l in enumerate(u.LABELS):
                costs = {k: rows[0]["results"][l][k] for k in u.limits.COSTS}
                n = 64 if p == "legacy" else 1
                pred = "old text" if p == "legacy" else str(42-j % 2)
                runs[cap][l] = dict(costs, prediction=pred, tokens=[j]*n, truncated=n >= cap,
                                    generated_tokens=min(cap, n+1))
    fixed = {l: dict(strict=1-j % 2, formatted=1-j % 2, extended=1-j % 2,
                     truncated=0, empty=0, number_only=1) for j, l in enumerate(u.LABELS)}
    return rows, refs, old, [raw], dict(questions=1, cells={"number_64": {"fixed": fixed}})


class LabelsTests(TestCase):
    def test_replacement_all_lanes_and_no_stale_fields(self):
        rows, refs, old, raw, frozen = fixture()
        before = deepcopy(rows)
        tables = u._tables(refs, raw, frozen, old)
        result = u._assemble(rows, refs, old, tables)
        self.assertEqual(rows, before)
        self.assertEqual([r["protocol"] for r in result], ["number_64", "legacy_64"])
        self.assertEqual(u.ex.labels(result, "correct", u.LABELS).tolist(),
                         [[1, 0, 1, 0, 1, 0, 1], [1]*7])
        self.assertFalse(u.ex.labels(result, "truncated", u.LABELS).any())
        for r in result:
            self.assertNotIn("first_no", r)
            self.assertNotIn("question", r)
            for lane in r["results"].values():
                self.assertEqual(set(lane), {"correct", "truncated", *u.limits.COSTS})
                self.assertIs(type(lane["correct"]), int)
        scores = u.dx.unmatched(result, np.array([1, 1]))
        self.assertEqual(scores["F"]["correct"], 2)
        self.assertEqual(scores["original_rule"]["correct"], 1)

    def test_wrong_image_missing_table_or_changed_score(self):
        rows, refs, old, raw, frozen = fixture()
        with self.assertRaisesRegex(ValueError, "set of numeric"):
            u._assemble(rows, refs, old, {})
        with self.assertRaisesRegex(ValueError, "identity"):
            u._tables(refs, [dict(raw[0], image_sha256="img1")], frozen, old)
        frozen["cells"]["number_64"]["fixed"]["F"]["formatted"] = 0
        with self.assertRaisesRegex(ValueError, "Frozen numeric"):
            u._tables(refs, raw, frozen, old)

    def test_wrong_lane_cost_old_grade_or_cut(self):
        rows, refs, old, raw, frozen = fixture()
        tables = u._tables(refs, raw, frozen, old)
        for key in u.limits.COSTS:
            bad = deepcopy(rows)
            bad[0]["results"]["R30"][key] += 1
            with self.assertRaisesRegex(ValueError, "Unmatched visual"):
                u._assemble(bad, refs, old, tables)
        with self.assertRaisesRegex(ValueError, "identity"):
            u._assemble(rows[::-1], refs, old, tables)
        old[1]["formatted"][3] = 0
        with self.assertRaisesRegex(ValueError, "Legacy formatted"):
            u._assemble(rows, refs, old, tables)
        old[1]["formatted"][3] = 1
        tables[rows[0]["uid"]][0]["F"]["truncated"] = True
        with self.assertRaisesRegex(ValueError, "Invalid formatted"):
            u._assemble(rows, refs, old, tables)

    def test_scope_before_io(self):
        with patch.object(u, "references") as refs:
            for split in ("holdout", "test", "", None):
                with self.assertRaisesRegex(ValueError, "Only train"):
                    u.load(split)
            refs.assert_not_called()

    def test_release_integrity(self):
        with patch.object(u, "OUT") as folder:
            folder.__truediv__.return_value.read_bytes.return_value = b"{}"
            with self.assertRaisesRegex(ValueError, "Changed prompt"):
                u._release("train")


if __name__ == "__main__":
    main()
