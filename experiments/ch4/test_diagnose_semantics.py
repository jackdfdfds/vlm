"""Synthetic regression tests for feature isolation, paired routing and bootstrap units."""
from itertools import product
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from threadpoolctl import threadpool_limits

from experiments.ch4 import diagnose_semantics as ds


def example():
    image = np.r_[np.repeat(np.arange(120), 2), np.arange(120, 180)]
    # Each double-question pair is non-monotone in opposite directions.
    y = np.tile([[0, 0, 1, 1], [1, 1, 1, 0]], (150, 1))
    k = np.tile([1, 2, 3, 5], (300, 1))*(1+image[:, None] % 3)
    return dict(image=image, source=np.repeat(np.arange(5), 60), visual=k[:, 0]*80,
                k=k, kv=200+k*ds.r.BYTES, y=y)


class TestSemantics(unittest.TestCase):
    def test_reject_other_partitions(self):
        with patch.object(ds.ub, "inputs", side_effect=AssertionError):
            with self.assertRaises(ValueError):
                ds.features("unregistered", {})

    def test_train_only_fit_and_pure_text_isolation(self):
        rng = np.random.default_rng(23)
        def inputs(n):
            return {key: rng.normal(size=(n, max(width, 10) if key in ("text", "early") else width))
                    for key, width in ds.DIMS.items()}
        x, z = inputs(36), inputs(12)
        y = rng.integers(0, 2, size=(36, 4))
        frozen = {key: rng.random((12, 4)) for key in ds.REUSED}
        with threadpool_limits(limits=1):
            a = ds.fit(x, y, z, frozen)
            changed = {k: v.copy() for k, v in z.items()}
            changed["text"][1:] -= 17.
            b = ds.fit(x, y, changed, frozen)
        self.assertEqual(set(a), set(ds.FEATURES))
        for key, fields in ds.FEATURES.items():
            np.testing.assert_array_equal(a[key][0], b[key][0])
            if "text" not in fields:
                np.testing.assert_array_equal(a[key], b[key])
            else:
                self.assertFalse(np.array_equal(a[key], b[key]))
            if key in frozen:
                np.testing.assert_array_equal(a[key], frozen[key])
        with self.assertRaises(ValueError):
            ds.fit(x, y, z, {})

    def test_solver_order_peaks_and_ties(self):
        d = example()
        ix = np.array([5, 3, 0, 1])
        k, kv = d["k"], d["kv"].copy()
        # Even a cheap tier can fail the memory limit.
        kv[0, 3] = kv.max()*2
        total, peak, mem = int(k[ix, 1].sum()), int(k[ix, 1].max()), int(kv[ix, 1].max())
        caps = np.array([[len(ix), total, total, peak, mem]])
        v = np.random.default_rng(32).random((len(k), 4))
        v[0, 3] = 100
        route = ds.solve(k, kv, ix, caps, {"S2": v, "S1": v}, 42)
        self.assertEqual(set(route), {"S2"})
        candidates = [np.array(c) for c in product(range(4), repeat=len(ix))]
        valid = [c for c in candidates if k[ix, c].sum() == total and k[ix, c].max() <= peak
                 and kv[ix, c].max() <= mem]
        np.testing.assert_array_equal(route["S2"], max(valid, key=lambda c: v[ix, c].sum()))
        with self.assertRaises(ValueError):
            ds.solve(k, kv, ix, caps+np.array([[0, 1, 0, 0, 0]]), {"S2": v}, 42)

    def test_shared_pair_costs_and_signed_gain(self):
        d = example()
        p = d["y"].astype(float)
        scores = {"right": p, "wrong": 1-p, "tie": p*0}
        t = ds.matched_pairs(d, scores)
        record = t["20-50"]
        self.assertEqual(record["pairs"], 120)
        self.assertEqual(record["informative"], 120)
        self.assertEqual(record["oracle_delta"], 120)
        self.assertEqual(record["models"]["right"]["image_ci"], [120., 120.])
        self.assertEqual(record["models"]["wrong"]["delta_vs_random"], -120.)
        self.assertEqual(record["models"]["tie"]["concordance"], .5)
        self.assertIsNone(t["8.3-20"]["models"]["right"]["concordance"])
        d["k"][0, 3] += 1
        with self.assertRaises(ValueError):
            ds.matched_pairs(d, scores)

    def test_checkpoint_alignment_and_reuse(self):
        d = example()
        job = "S6", 20, "20", "local"
        seed = 42
        groups = ds.r.layout(d, *job[:2], seed)
        ix = np.concatenate(groups)
        caps = np.array([[len(g), *(int(d["k"][g, 1].sum()),)*2,
                          d["k"][g, 1].max(), d["kv"][g, 1].max()] for g in groups])
        fixed = np.full(len(ix), 1)
        block = dict(order=ix, caps=caps, routes=np.tile(fixed, (len(ds.r.METHODS), 1)))
        scores = {name: np.ones_like(d["k"], dtype=float) for name in ds.FEATURES}
        with tempfile.TemporaryDirectory() as tmp, patch.object(ds.r, "SEEDS", (seed,)):
            args = d, scores, [block], {"F5": fixed[None]}, job, Path(tmp), "signature"
            first = ds.routes(*args)[2]
            with patch.object(ds, "solve", side_effect=AssertionError):
                second = ds.routes(*args)[2]
            self.assertEqual(set(first), set(ds.FEATURES))
            for name in ds.FEATURES:
                np.testing.assert_array_equal(first[name], second[name])
            with self.assertRaises(ValueError):
                ds.routes(*args[:-1], "changed")
            caps[0, 3] += 1
            with self.assertRaises(ValueError):
                ds.routes(*args)

    def test_paired_bootstrap_constant_contrasts(self):
        d = example()
        groups = [ds.r.layout(d, "S1", 20, seed) for seed in ds.r.SEEDS]
        ids = np.stack([np.concatenate(g) for g in groups])
        caps = np.array([[[len(b)] for b in g] for g in groups])
        hits = {k: np.full_like(ids, int(k == "S4")) for k in (*ds.FEATURES, "fixed", "prior")}
        record = ds.contrasts(d, ids, caps, hits)
        np.testing.assert_allclose(record["S4-S1"]["image_ci"], [100., 100.])
        self.assertEqual(record["S4-S1"]["batch_ci"], [100., 100.])
        self.assertEqual(record["H6-S3"]["ties"], 10)


if __name__ == "__main__":
    unittest.main()
