"""Synthetic checks for the new blind validation release, without network or private inputs."""
from collections import Counter
import unittest
from unittest.mock import patch

import numpy as np

from experiments.ch4 import fresh_data as f


def pool():
    rows = []
    for kind, count in sum((Counter(q) for q in f.QUOTAS), Counter()).items():
        key = kind if kind in ("doc", "chart", "text") else "vqa" if kind in ("read", "count") else "table"
        for i in range(count):
            rows.append((key, dict(image_sha256=f"{kind}-{i}", dataset=f.nd.SOURCES[key],
                                   questions=[dict(operation=kind)] if key == "table" else [{}, dict(type=kind)])))
    return rows


class FreshDataTest(unittest.TestCase):
    def test_allocation_preserves_images_and_strata(self):
        rows = pool()
        packs = f.allocate(rows)
        self.assertEqual(packs, f.allocate(reversed(rows)))
        self.assertEqual(len(packs), 3)
        self.assertEqual(len({r["image_sha256"] for group in packs for r in group}), 180)
        for g, q in zip(packs, f.QUOTAS, strict=True):
            self.assertEqual(Counter(r["image_sha256"].split("-")[0] for r in g), q)
            count = Counter(r["dataset"] for r in g for _ in r["questions"])
            self.assertEqual(count, {k: 20 for k in f.nd.SOURCES.values()})
        for bad in (rows[:-1], rows+[rows[0]]):
            with self.assertRaises(ValueError):
                f.allocate(bad)

    def test_thumbnail_audit_includes_cross_and_within_new_images(self):
        zero = np.zeros((64, 64), dtype=np.int16)
        edge = zero.copy()
        edge[:16] = 1
        ok = f.audit([zero, zero+8, zero+1, zero+4], 2)
        self.assertEqual((ok["cross_pairs"], ok["within_pairs"]), (4, 1))
        self.assertEqual((ok["minimum_cross_mae"], ok["minimum_within_mae"]), (1, 3))
        for bad in ([zero, edge, zero+4], [zero, zero+8, edge+8]):
            with self.assertRaises(ValueError):
                f.audit(bad, 1)

    def test_prompt_templates_are_diagnostic(self):
        self.assertEqual(f.caption("Which row １２?"), f.caption("which ROW 3"))
        self.assertNotEqual(f.nd.norm("Which row １２?"), f.nd.norm("which ROW 3"))

    def test_no_implicit_network(self):
        with self.assertRaises(ValueError):
            f.build(download=True, verify=True)
        with patch.object(f.tab, "fetch", side_effect=AssertionError("No network")):
            with self.assertRaises(FileNotFoundError):
                f.acquire("table", dict(image_path="missing_synthetic.png"), None, False)
            with self.assertRaises(ValueError):
                f.acquire("table", dict(image_path="missing_synthetic.png", tabmwp_id="../bad"), None, True)


if __name__ == "__main__":
    unittest.main()
