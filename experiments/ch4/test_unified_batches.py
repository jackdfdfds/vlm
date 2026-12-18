"""CPU checks of image-preserving batch shuffles and single-seed replay."""
import json
from unittest import TestCase, main

import numpy as np

from experiments.ch4 import unified_batches as ub


def synthetic():
    rows = []
    for i in range(180):
        ds = ub.dx.SOURCES[i % 4] if i < 120 else "TabMWP"
        for _ in range(2 if i < 120 else 1):
            rows.append(dict(dataset=ds, image=i))
    image = np.array([r["image"] for r in rows])
    k = (image[:, None] % 3+1)*np.array([1, 2, 3, 5])
    kv = (k+image[:, None] % 7)*2**20
    rng = np.random.default_rng(15)
    values = {m: rng.integers(0, 3, (5, 300, 4)) for m in ub.MODELS}
    return rows, k, kv, values, rng.integers(0, 2, (300, 4))


class ShuffleTests(TestCase):
    def test_complete_images(self):
        rows = synthetic()[0]
        orders = set()
        for seed in ub.dx.SEEDS:
            order = ub._order(rows, seed)
            orders.add(tuple(order))
            np.testing.assert_array_equal(np.sort(order), np.arange(300))
            data = [rows[i] for i in order]
            groups = ub.dx.make_groups(data, "mixed")
            self.assertEqual(len(groups), 15)
            seen = set()
            for g in groups:
                self.assertIn(len(g), (19, 20, 21))
                ids = {data[i]["image"] for i in g}
                self.assertTrue(seen.isdisjoint(ids))
                seen.update(ids)
            self.assertEqual(len(seen), 180)
        self.assertEqual(len(orders), 5)

    def test_against_reference_allocator(self):
        rows, k, kv, values, y = synthetic()
        result = ub.run(rows, k, kv, values, y)
        json.dumps(result, allow_nan=False)
        # Compare to the original five-seed code at a nonzero seed index.
        s = 2
        idx = ub._order(rows, ub.dx.SEEDS[s])
        data = [rows[i] for i in idx]
        shuffled = {m: v[:, idx] for m, v in values.items()}
        shuffled["oracle"] = y[idx]
        for layout in ub.LAYOUTS:
            for j, target in enumerate(ub.dx.pol.TARGETS, 1):
                out = result[layout][target]
                self.assertEqual(out["seeds"], list(ub.dx.SEEDS))
                self.assertEqual(out["total_k"], int(k[:, j].sum()))
                self.assertEqual(out["peak_k"], int(k[:, j].max()))
                self.assertEqual(out["peak_kv_mib"], float(kv[:, j].max()/2**20))
                scores = out["correct"]
                self.assertEqual(scores["fixed"], [int(y[:, j].sum())]*5)
                for series in scores.values():
                    self.assertEqual(len(series), 5)
                    self.assertTrue(np.all(np.array(series) <= np.array(scores["oracle"])+1e-10))
                choices, p = ub.dx.allocate(k[idx], kv[idx], shuffled, data, j, layout)
                self.assertEqual(out["flexible_questions"][s], int(((p > 0).sum(1) > 1).sum()))
                self.assertAlmostEqual(scores["random"][s], float((p*y[idx]).sum()))
                for name, routes in choices.items():
                    selected = routes[0 if name == "fixed" else s]
                    self.assertEqual(scores[name][s], int(y[idx, selected].sum()))

    def test_limits_and_identity(self):
        rows, k, kv, values, y = synthetic()
        with self.assertRaises(ValueError):
            ub.run(rows, k, kv, dict(values, B9=values["B9"][0]), y)
        rows[0]["dataset"] = "TabMWP"
        with self.assertRaisesRegex(ValueError, "image group"):
            ub.run(rows, k, kv, values, y)
        rows[0]["uid"] = "test-example"
        with self.assertRaisesRegex(ValueError, "dev"):
            ub.run(rows, k, kv, values, y)


if __name__ == "__main__":
    main()
