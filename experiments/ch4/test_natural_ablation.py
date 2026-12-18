"""Synthetic tests only. No questions, embeddings or measured answers required."""
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from threadpoolctl import threadpool_limits

from experiments.ch4 import natural_ablation as ab
from experiments.ch4.instruct_lock import freeze


def metadata(split):
    rows = []
    for shard in range(1, 7 if split == "train" else 4):
        for ds in ab.SOURCES:
            for i in range(20):
                group = f"{split}_{shard}_{ds}_{i if ds == 'TabMWP' else i//2}"
                rows.append(dict(dataset=ds, split=split, uid=f"{split}-{shard:02d}-{len(rows)%100:03d}",
                                 group_id=group, image_sha256="i"+group, pixel_sha256="p"+group))
    return rows


class AblationTests(unittest.TestCase):
    def test_nested_documents(self):
        rows = metadata("train")
        strata, _ = ab.cohorts(rows, "train")
        first = ab.subsets(strata, 42)
        previous = set()
        for n, indices in first.items():
            self.assertEqual(len(set(indices)), n)
            self.assertTrue(previous < set(indices))
            previous = set(indices)
            self.assertEqual(Counter(rows[i]["dataset"] for i in indices), {d: n//5 for d in ab.SOURCES})
            groups = {rows[i]["group_id"] for i in indices}
            self.assertEqual(previous, {i for i, r in enumerate(rows) if r["group_id"] in groups})
        other = ab.subsets(strata, 123)
        self.assertFalse(np.array_equal(first[100], other[100]))
        np.testing.assert_array_equal(first[600], other[600])
        for key in ("pixel_sha256", "group_id", "image_sha256", "uid", "split"):
            bad = deepcopy(rows)
            bad[0][key] = "bad"
            with self.assertRaises(ValueError):
                ab.cohorts(bad, "train")

    def test_pca_prefix_and_no_dev_fit(self):
        rng = np.random.default_rng(123)
        x = {"early": rng.normal(size=(44, 17)), "directory": rng.normal(size=(44, 11))}
        dev = {k: rng.normal(size=(9, v.shape[1])) for k, v in x.items()}
        rows = np.arange(35)
        widths = dict(early=12, directory=11)
        train, test = ab.project(x, dev, rows, widths)
        for k, v in x.items():
            part = ab.learn.project_fit("prefill" if k == "early" else k, v[rows])
            self.assertEqual(part[1].shape[1], 6)
            np.testing.assert_allclose(train[k][:, :6], ab.learn.transform({k: part}, x, rows), atol=1e-12)
            np.testing.assert_allclose(test[k][:, :6], ab.learn.transform({k: part}, dev, slice(None)), atol=1e-12)
            dev[k] *= -30
            v[35:] += 1e6
        new_train, _ = ab.project(x, dev, rows, widths)
        for k in x:
            np.testing.assert_array_equal(train[k], new_train[k])
        for d in (True, 0, -1):
            with self.assertRaises(ValueError):
                ab.learn.project_fit("text", x["early"], d)

    def test_sweeps(self):
        specs = ab.specifications()
        self.assertEqual(len(specs), 61)
        for name, spec in specs.items():
            self.assertTrue(set(ab.comparators(name, spec)) <= set(specs))
        self.assertEqual(specs["lr_early_dir_d64"]["dims"], {"early": 64, "directory": 6})
        self.assertEqual(specs["lr_text_dir_dir1"]["dims"], {"text": 6, "directory": 1})
        self.assertEqual(specs["lr_early_dir"]["head_inputs"], specs["lr_early_d12"]["head_inputs"])
        self.assertIn("lr_early_d12", ab.comparators("lr_early_dir", specs["lr_early_dir"]))
        self.assertIn("lr_text_n200", ab.comparators("lr_text_dir_n200", specs["lr_text_dir_n200"]))

    def test_seed_specific_dp(self):
        k = np.array([[1, 2, 3, 4], [1, 2, 3, 4], [1, 3, 4, 5]])
        scores = np.zeros((5, 3, 4))
        scores[:, 2, 1] = 1.
        scores[np.arange(5), np.arange(5) % 2, 2] = 1.
        vals = dict(common=scores[0], varying=scores)
        a, _ = ab.policy.decide(k, k+8, [np.arange(3)], vals, 1)
        np.testing.assert_array_equal(a["common"], [[2, 0, 1]]*5)
        np.testing.assert_array_equal(a["varying"], [[2, 0, 1], [0, 2, 1]]*2+[[2, 0, 1]])
        with self.assertRaises(ValueError):
            ab.policy.decide(k, k+8, [np.arange(3)], {"bad": scores[:1]}, 1)

    def test_lock_score_and_isolation(self):
        rng = np.random.default_rng(2026)
        train, dev = metadata("train"), metadata("dev")
        items = [dict(index=i % 100, question=f"How many in {i}?", image_sha256=r["image_sha256"])
                 for i, r in enumerate(dev)]
        widths = dict(early=16, text=16, length=1, directory=11)
        x, z = ({key: rng.normal(size=(n, d)) for key, d in widths.items()} for n in (600, 300))
        y = rng.integers(0, 2, size=(600, 4))
        k = np.array([[1, 2 + int(r["group_id"].endswith("1")), 3, 4] for r in dev])
        kv = k*ab.policy.BYTES+2048
        specs = {name: spec for name, spec in ab.specifications().items()
                 if name in ("lr_length", "lr_early", "lr_early_d12", "lr_early_dir",
                             "lr_length_n100", "lr_early_dir_n100") or name.startswith("lr_early_n")}
        with (threadpool_limits(limits=1), patch.object(ab, "WIDTHS", widths),
              patch.object(ab, "specifications", return_value=specs), TemporaryDirectory() as temp):
            profiles = {}
            arrays = ab.fit_and_lock(x, y, train, z, items, k, kv, profiles=profiles)
            self.assertEqual(set(profiles), set(specs))
            self.assertEqual(profiles["lr_early_dir"]["projection_scalars"], (16+1+11+1)*6)
            self.assertEqual(profiles["lr_early_d12"]["parameters"], (12+1)*4)
            json.dumps(profiles, allow_nan=False)
            path = Path(temp)/"lock.npz"
            seal = freeze(path, arrays)
            no_profile = ab.fit_and_lock(x, y, train, z, items, k, kv)
            self.assertEqual(seal, freeze(path, no_profile, verify_only=True))
            with np.load(path, allow_pickle=False) as data:
                arrays = dict(data)
            self.assertEqual(seal, freeze(path, arrays, verify_only=True))
            for i, r in enumerate(dev):
                r["results"] = {t: dict(k=int(k[i, j]), pcie_bytes=int(k[i, j]*ab.policy.BYTES),
                                        live_visual_kv_mb=float(kv[i, j])/2**20, truncated=False,
                                        correct=int((i+j) % 3 == 1)) for j, t in enumerate(ab.policy.LANES)}
            before = arrays["R20.lr_early"].copy()
            report = ab.evaluate(arrays, dev)
            json.dumps(report, allow_nan=False)
            point = report["R20"]["methods"]
            self.assertGreaterEqual(point["oracle"]["correct"], point["lr_early"]["correct"])
            self.assertEqual(point["fixed"]["correct"], 100)
            self.assertIn("lr_early_d12", point["lr_early_dir"]["comparisons"])
            self.assertIn("lr_early_n100", point["lr_early_dir_n100"]["comparisons"])
            np.testing.assert_array_equal(arrays["R20.lr_early"], before)
            bad = deepcopy(dev)
            bad[0], bad[1] = bad[1], bad[0]
            with self.assertRaises(ValueError):
                ab.check_dev(arrays, bad)
            for key in ("group_id", "pixel_sha256"):
                bad = deepcopy(dev)
                for row in bad[:2]:
                    row[key] = train[0][key]
                with self.assertRaises(ValueError):
                    ab.check_dev(arrays, bad)
            dev[0]["results"]["R20"]["k"] += 1
            with self.assertRaises(ValueError):
                ab.check_dev(arrays, dev)
            with self.assertRaises(ValueError):
                ab.fit_and_lock(x, y[:, :3], train, z, items, k, kv)
            items[0]["reference"] = "leak"
            with self.assertRaises(ValueError):
                ab.fit_and_lock(x, y, train, z, items, k, kv)


if __name__ == "__main__":
    unittest.main()
