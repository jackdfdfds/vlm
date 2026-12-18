"""CPU checks for sealed S1 seed order, page flows and same-image swaps."""
import json
from unittest import TestCase, main

import numpy as np

from experiments.ch4 import robust_mechanism as m, robust_replay as r


def fixture():
    source = np.repeat(np.arange(5), 60)
    image = np.r_[np.repeat(np.arange(120), 2), np.arange(120, 180)]
    visual = np.array([256, 257, 512, 513, 768, 769])[image % 6]
    k = np.where(image[:, None] == 0, 1, 2)*np.arange(1, 5)
    y = np.zeros_like(k)
    y[0, 0], y[1, 1:3] = 1, 1
    d = dict(k=k, kv=k*1024+10, y=y, image=image, source=source,
             task=np.where(np.arange(300) % 2, "A", "B"), visual=visual)
    blocks = []
    cfg, signature = r.config(), r.signature(d)
    for i, seed in enumerate(r.SEEDS):
        groups = r.layout(d, "S1", 20, seed)
        order = np.concatenate(groups)
        caps = [[len(g), k[g, 1].sum(), k[g, 1].sum(), 4, 4106] for g in groups]
        stamp = r.fingerprint([cfg, signature, ("S1", 20, "20", "local"), seed])
        routes = np.ones((len(r.METHODS), 300), dtype=int)
        routes[r.METHODS.index("M1"), :2] = (0, 2) if i < 6 else (2, 0)
        blocks.append(dict(routes=routes[:, order], order=order, caps=np.array(caps), stamp=np.asarray(stamp)))
    return d, blocks


class MechanismTests(TestCase):
    def test_permutation_reversed_once_before_averages(self):
        d, blocks = fixture()
        result = m.analyze(d, blocks, "20")
        json.dumps(result, allow_nan=False)
        item = result["M1"]
        c = item["overall"]
        self.assertEqual(c["tiers"], [1, 298, 1, 0])
        self.assertAlmostEqual(sum(c["shares"]), 1.)
        self.assertEqual(c["fixed_correct"], 1)
        self.assertEqual(c["correct"], 1.2)
        self.assertEqual(c["released_k"], 1)
        self.assertEqual(c["received_k"], 1)
        self.assertEqual(c["net_k"], 0)
        self.assertEqual([v["correct"] for v in item["per_seed"]], [2]*6+[0]*4)
        self.assertEqual([row["n"] for row in item["by_length"].values()], [50, 100, 100, 50])
        for section in ("by_source", "by_task", "by_length"):
            for key in ("n", "correct", "received_k", "released_k", "up_gain", "down_loss"):
                self.assertAlmostEqual(sum(r[key] for r in item[section].values()), c[key])
        swap = item["same_image"]
        self.assertEqual(swap["pairs"], 120)
        self.assertEqual(swap["informative"], 1)
        self.assertEqual(swap["tie"], 119)
        self.assertEqual(swap["better"], .6)
        self.assertEqual(swap["worse"], .4)
        self.assertEqual(swap["actual"], 1.2)
        self.assertEqual(swap["swapped"], .8)
        self.assertEqual(swap["delta_vs_random"], .2)
        self.assertEqual(swap["oracle"], 2)
        self.assertEqual(result["M3"]["same_image"]["informative"], 0)

    def test_nonmonotonic_and_unchanged_answers(self):
        k = np.tile([1, 2, 4, 6], (8, 1))
        y = np.zeros_like(k)
        y[:, 1] = [0, 1, 1, 0]*2
        y[:4, 2] = y[4:, 0] = [1, 0, 1, 0]
        c = m._counts(dict(k=k, y=y), np.repeat([2, 0], 4), 1, np.arange(8))
        for direction in ("up", "down"):
            for event in ("gain", "loss", "still_correct", "still_wrong"):
                self.assertEqual(c[f"{direction}_{event}"], 1)
        self.assertEqual((c["received_k"], c["released_k"], c["net_k"]), (8, 4, 4))
        same = m._swap(y, np.repeat([2, 0], 4), 1, np.arange(8).reshape(2, 4))
        self.assertEqual(same["different_tiers"], 4)
        self.assertEqual(same["different_tiers_tie"], 2)

    def test_wrong_seed_rate_or_caps_rejected(self):
        d, blocks = fixture()
        for rate, replay in (("30", blocks), ("20", blocks[::-1]), ("20", blocks[:-1])):
            with self.assertRaises(ValueError):
                m.analyze(d, replay, rate)
        blocks[0]["caps"][1, 2] += 1
        with self.assertRaisesRegex(ValueError, "caps"):
            m.analyze(d, blocks, "20")
        blocks[0]["caps"][1, 2] -= 1
        blocks[0]["routes"][r.METHODS.index("M3"), 0] = 3
        with self.assertRaisesRegex(ValueError, "Infeasible"):
            m.analyze(d, blocks, "20")
        d["kv"][0, 1] += 1
        with self.assertRaisesRegex(ValueError, "unmatched"):
            m.analyze(d, blocks, "20")


if __name__ == "__main__":
    main()
