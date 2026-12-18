"""Exhaustive and protocol parity checks using synthetic inputs only."""
from itertools import product
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments.ch4 import core_replay, final_replay as fr, robust_replay as r


def synthetic():
    image = np.r_[np.repeat(np.arange(120), 2), np.arange(120, 180)]
    k = np.tile([1, 2, 3, 4, 6, 8, 8], (300, 1))
    k[image % 2 == 0] *= 2
    kv = (k+np.where(image % 4 == 1, 3, 0)[:, None])*r.BYTES
    question = np.tile(["what?", "rising?", "title?", "how many years?"], 75)
    data = dict(k=k, kv=kv, question=question, source=np.repeat(np.arange(5), 60),
                image=image, visual=k[:, 6]*4+48)
    rng = np.random.default_rng(308)
    pred = {name: rng.integers(0, 4, (300, 4))/4. for name in fr.PREDICTORS}
    pred["F0"] = np.tile([.25, .5, .25, .5], (300, 1))
    y = rng.integers(0, 2, k.shape)
    return data, pred, y


class TestFinalReplay(unittest.TestCase):
    def test_slack_uniform_exhaustive(self):
        rng = np.random.default_rng(771)
        for n in range(1, 6):
            lanes = np.array(list(product(range(4), repeat=n)))
            for _ in range(3):
                k = rng.integers(0, 8, (n, 4))
                costs = k[np.arange(n), lanes]
                peak = max(4, int(k.min(1).max()))
                for total in (0, 1, 3, 4, 8, 15, 16, 28, 64):
                    valid = (costs.max(1) <= peak) & (costs.sum(1) <= total)
                    if valid.any():
                        expected = np.eye(4)[lanes[valid]].mean(0)
                        np.testing.assert_array_equal(fr.uniform_slack(k, total, peak), expected)
                    else:
                        with self.assertRaises(ValueError):
                            fr.uniform_slack(k, total, peak)
        # Of three feasible tuples, two spend one and one spends zero.
        costs = np.tile([0, 1, 2, 3], (2, 1))
        np.testing.assert_array_equal(fr.uniform_slack(costs, 1, 2), [[2/3, 1/3, 0, 0]]*2)
        np.testing.assert_array_equal(fr.uniform_slack(np.ones((80, 4), int), 100, 1),
                                      np.full((80, 4), .25))

    def test_blind_inputs_and_seals(self):
        d, p, y = synthetic()
        with self.assertRaises(ValueError):
            fr._inputs(dict(d, y=y), p)
        with self.assertRaises(ValueError):
            fr._inputs(d, dict(p, oracle=y[:, :4]))
        with self.assertRaises(ValueError):
            fr._inputs(dict(d, k=d["k"]+.1), p)
        with self.assertRaises(ValueError):
            fr._inputs(d, dict(p, M1=p["M1"]*np.nan))
        _, scores, stamp = fr._inputs(d, p)
        np.testing.assert_array_equal(scores["C3"].argmax(1), np.arange(300) % 4)
        self.assertNotEqual(fr._inputs(d, dict(p, M1=p["M1"]+.01))[2], stamp)
        self.assertNotEqual(fr._inputs(dict(d, question=d["question"][::-1]), p)[2], stamp)
        self.assertNotEqual(fr._inputs(dict(d, kv=d["kv"]+1), p)[2], stamp)

    def test_checkpoint_restart_and_corruption(self):
        d, p, _ = synthetic()
        data, scores, seal = fr._inputs(d, p)
        with tempfile.TemporaryDirectory() as directory, patch.object(r, "SEEDS", (42,)):
            params = data, scores, Path(directory), seal, "S6", "20", "exact"
            first, timings = fr._case(*params)
            with patch.object(fr, "_solve", side_effect=AssertionError("unexpected solve")):
                again, restored = fr._case(*params)
            self.assertEqual(timings, restored)
            np.testing.assert_array_equal(first["random"], again["random"])
            for name in fr.METHODS:
                np.testing.assert_array_equal(first["routes"][name], again["routes"][name])
            files = sorted(Path(directory).glob("*.npz"))
            self.assertEqual(len(files), 12)
            files[0].write_bytes(files[1].read_bytes())
            with self.assertRaises(ValueError):
                fr._case(*params)

    def test_parity_with_original_layout_rules_and_both_algorithms(self):
        d, p, y = synthetic()
        with tempfile.TemporaryDirectory() as directory, patch.object(r, "SEEDS", (42,)):
            cases, timings = fr.replay(d, p, directory)
            self.assertEqual(set(cases), set(product(fr.SCENES, fr.RATES, fr.MODES)))
            old = dict(d, k=d["k"][:, :4], kv=d["kv"][:, :4],
                       base=d["kv"][:, 0]-d["k"][:, 0]*r.BYTES,
                       virtual=np.zeros((300, len(r.RATES)), int),
                       scores=np.stack([p["M1"], p["F0"], y[:, :4],
                                        *[p["F1"]]*(len(r.METHODS)-3)]))
            for rate in fr.RATES:
                j = r.REAL.index(rate)
                old["virtual"][:, r.RATES.index(rate)] = old["k"][:, j]
                for scene in fr.SCENES:
                    job = scene, 20, rate, "local"
                    block = r.solve(old, job, 42)
                    exact = cases[scene, rate, "exact"]
                    np.testing.assert_array_equal(exact["random"][0], block["random"])
                    np.testing.assert_array_equal(exact["routes"]["M1"][0], block["routes"][0])
                    np.testing.assert_array_equal(exact["routes"]["F0"][0], block["routes"][1])
                    z = fr.oracle(dict(d, y=y), exact, rate, "exact")
                    np.testing.assert_array_equal(z[0], block["routes"][2])
                    if scene == "S1":
                        ref = core_replay.solve(old, dict(p, F4=p["M1"],
                                                **{k: p["F1"] for k in core_replay.NEW}),
                                                block, job, 42)
                    for mode in fr.MODES:
                        case = cases[scene, rate, mode]
                        self.assertEqual(set(case["routes"]), set(fr.METHODS))
                        np.testing.assert_array_equal(case["ids"][0], block["order"])
                        np.testing.assert_array_equal(case["caps"][0], block["caps"])
                        if scene == "S1":
                            for name in ("A4", "A5"):
                                key = name if mode == "exact" else name+"_slack"
                                np.testing.assert_array_equal(case["routes"][name][0], ref[key])
                        for name in fr.TIMED:
                            stats = timings[rate][mode][name]
                            self.assertEqual(stats["batches"], 15)
                            self.assertTrue(0 < stats["p50"] <= stats["p95"])
                        if mode == "slack":
                            other = fr.oracle(dict(d, y=y), case, rate, mode)
                            ids = case["ids"]
                            self.assertGreaterEqual(y[ids, other].sum(), y[ids, z].sum())


if __name__ == "__main__":
    unittest.main()
