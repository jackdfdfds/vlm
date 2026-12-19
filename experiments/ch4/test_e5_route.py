"""E5 synthetic tests. Optional --dev-check uses only original development evidence."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from experiments.ch4 import budget_dp, core_alloc, e5_route as rt, floor_policy
from experiments.ch4 import risk_policy as p, risk_runtime, robust_replay as r

try:
    import numba
except ModuleNotFoundError:
    numba = None


class TestE5Route(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(23)
        self.w = {k: rng.normal(size=shape) for k, shape in rt.SHAPES.items()}
        self.w["F0"] = np.array([.12, .31, .51, .69])
        self.src = dict(length=rng.normal(size=20), colour=rng.uniform(size=20),
                        directory=rng.normal(size=(20, 11)), early=rng.normal(size=(20, 3584)))
        self.src["colour"][0] = .5
        self.k = np.sort(rng.integers(1, 20, size=(20, 4)), axis=-1)
        self.kv = 13*self.k+rng.integers(1, 1000, size=(20, 1))
        self.prm = np.random.default_rng(42+40).permutation(20)

    def test_parameter_boundary(self):
        self.assertEqual(len(rt.SHAPES), 23)
        self.assertFalse(any(key in rt.SHAPES for key in ("y", "train_early", "order", "lanes")))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"test.npz"
            with patch.object(rt, "RELEASE", r.signature(self.w)):
                r.artifact(path, self.w)
                weights = rt.load(path)
                self.assertTrue(all(not a.flags.writeable for a in weights.values()))
                for change in ({"train_early": np.zeros((1, 6))}, {"y": np.zeros(1)},
                               {"F0": np.zeros(4)}, {"early0": np.zeros(7)}, {"early1": np.nan}):
                    np.savez(path, seal=rt.RELEASE, **{**self.w, **change})
                    with self.assertRaises(ValueError):
                        rt.load(path)

    def test_equivalent_colour_directory_and_geometry(self):
        rng = np.random.default_rng(234)
        image = Image.fromarray(rng.integers(0, 256, (99, 29, 3), dtype=np.uint8))
        self.assertEqual(rt.colour(image), p.colour(image))
        for pages in (2, 17, 117, 235):
            n, a = pages*4+24, 24
            k, kv = rt.costs(n, a, pages)
            np.testing.assert_array_equal(k, [r.width(n, a, pages, t) for t in r.REAL])
            np.testing.assert_array_equal(kv, (2*n+26*a)*2048+6208*pages+k*r.BYTES)
            s = rng.uniform(size=(4, pages)).astype(np.float32)
            np.testing.assert_array_equal(rt.directory_stats(s, k), p.ub.directory_stats(s, k))
        with self.assertRaises(ValueError):
            rt.costs(14, 2, 4)
        for bad in (s[:3], -s, s*0, np.full_like(s, np.nan)):
            with self.assertRaises(ValueError):
                rt.directory_stats(bad, k)

    def choose(self, method, j, **features):
        out = rt.route(self.w, method, j, self.k, self.kv, offset=40, **features)
        lane = out["lanes"]
        index = np.arange(len(self.k)), lane
        self.assertEqual(self.k[index].sum(), self.k[:, j].sum())
        self.assertLessEqual(self.k[index].max(), self.k[:, j].max())
        self.assertLessEqual(self.kv[index].max(), self.kv[:, j].max())
        for key in ("solve_ms", "predict_ms", "other_ms"):
            self.assertGreaterEqual(out[key], 0)
        return out

    def expected(self, j, value, greedy=False):
        masked, total, peak = risk_runtime.problem(self.k, self.kv, j)
        args = masked[self.prm], value[self.prm], total, peak
        lanes = core_alloc.solve("A4", *args) if greedy else budget_dp.optimize(*args)
        return lanes[np.argsort(self.prm)]

    def test_risk_exact_greedy_and_ties(self):
        for j in (1, 2):
            for ties in (False, True):
                if ties:
                    for h in self.w:
                        if h.startswith("change"+str(j)):
                            self.w[h][:] = 0
                expected = risk_runtime.predict(self.w, j, self.src["length"][:, None],
                                                self.src["colour"], self.src["directory"])
                for method in ("RiskDP", "RiskPacked", "RiskGreedy"):
                    out = self.choose(method, j, **self.src)
                    np.testing.assert_array_equal(out["value"], expected)
                    np.testing.assert_array_equal(out["value"], out["win"]-2*out["loss"])
                    np.testing.assert_array_equal(out["lanes"], self.expected(j, expected, method == "RiskGreedy"))
                    self.assertFalse(out["fallback"])

    @unittest.skipIf(numba is None, "Compiled E5 solver requires Numba")
    def test_numba_steady_state(self):
        warmed = rt.warmup()
        self.assertEqual(len(warmed["warm_ms"]), 3)
        self.assertFalse(rt.warmup()["compiled"])
        for j in (1, 2):
            out = self.choose("Risk", j, **self.src)
            self.assertFalse(out["fallback"])
            np.testing.assert_array_equal(out["lanes"], self.expected(j, out["value"]))

    def test_fixed_and_alternative_inputs(self):
        for j in range(4):
            np.testing.assert_array_equal(self.choose("fixed", j)["lanes"], np.full(20, j))
        for j in (1, 2):
            c = self.src["colour"]
            out = self.choose("WEIGHT", j, colour=c)
            ref = floor_policy.route(self.k, self.kv, c >= .5, j, self.prm, "WEIGHT")
            np.testing.assert_array_equal(out["lanes"], ref)
            out = self.choose("F0", j)
            np.testing.assert_array_equal(out["lanes"], self.expected(j, np.tile(self.w["F0"], (20, 1))))
            early = self.src["early"]
            z = p.ub.learn.normalized(early, True) @ self.w["early_w"] + self.w["early_b"]
            out = self.choose("semantic", j, early=early)
            np.testing.assert_array_equal(out["value"], p.eval_lr(self.w, "early", z, 4))
            np.testing.assert_array_equal(out["lanes"], self.expected(j, out["value"]))

    def test_bad_or_post_decision_inputs_rejected(self):
        for args in (("RiskDP", 1, self.k, self.kv), ("RiskPacked", 3, self.k, self.kv),
                     ("fixed", 1, self.k[:-1], self.kv), ("fixed", 1, self.k.astype(float), self.kv),
                     ("WEIGHT", True, self.k, self.kv), ("oracle", 1, self.k, self.kv)):
            with self.assertRaises(ValueError):
                rt.route(self.w, *args)
        with self.assertRaises(TypeError):
            rt.route(self.w, "RiskDP", 1, self.k, self.kv, y=np.zeros((20, 4)), **self.src)
        with self.assertRaises(ValueError):
            self.choose("WEIGHT", 1, colour=self.src["colour"]+1)
        with self.assertRaises(ValueError):
            self.choose("semantic", 1, early=np.zeros((21, 3584)))

    def test_trace_packed_fallback_at_small_batch(self):
        single = {k: x[:1] for k, x in self.src.items()}
        out = rt.route(self.w, "RiskPacked", 1, self.k[:1], self.kv[:1], **single)
        self.assertTrue(out["fallback"])
        self.assertEqual(self.k[0, out["lanes"][0]], self.k[0, 1])


def dev_check():
    """Recompute the CPU decision path and check it against frozen original-dev evidence.

    This is an optional local audit. No historical routes or labels enter rt.route.
    """
    from io import BytesIO
    from zipfile import ZipFile
    from experiments.ch4 import risk_sensitivity as s

    weights = rt.load("outputs/raw/budget/e5/weights.npz")
    rt.warmup()
    dev, state, x, d = s.development()
    refs = p.ns.references("dev")
    for pos, key in enumerate(p.ub.capture.limits.KEYS["dev"]):
        with ZipFile(p.ns.BASE/"upload"/"dev"/(key+".zip")) as archive:
            for row in range(100):
                i = pos*100+row
                ref = refs[i]
                n, pages = d["visual"][i], x["pages"][i]
                k, kv = rt.costs(n, n-4*pages, pages)
                np.testing.assert_array_equal(k, d["k"][i])
                np.testing.assert_array_equal(kv, d["kv"][i])
                with Image.open(BytesIO(archive.read(ref["image_sha256"]))) as img:
                    if rt.colour(img) != x["colour"][i]:
                        raise ValueError("Wrong thumbnail feature")
                root = p.ub.capture.ROOT if ref["dataset"] == "TabMWP" else p.ub.BASE/"run"
                with np.load(root/key/f"{row:03d}.npz", allow_pickle=False) as data:
                    np.testing.assert_array_equal(x["directory"][i], rt.directory_stats(data["scores"], k))
    result = {}
    for j in (1, 2):
        scores, win, loss, _ = s.probabilities(state, x, j, False)
        name = s.run.panel_id("S1", j)
        folder = s.run.LOCAL/("risk-"+dev["replay"]["stamp"][:16])
        checks = [r.artifact(folder/f"{name}-{seed}.npz") for seed in r.SEEDS]
        if r.fingerprint([seal for _, seal in checks]) != dev["replay"]["allocations"][name]:
            raise ValueError("Changed original development trace")
        methods = {m: dict(lane_errors=0, max_win=0., max_loss=0., max_value=0.,
                           fallbacks=0, correct=0, appearances=0) for m in rt.METHODS}
        for seed, (old, _) in zip(r.SEEDS, checks, strict=True):
            offset = 0
            ids, caps = s.run.layout(d, "S1", j, seed)
            np.testing.assert_array_equal(ids, old["order"])
            np.testing.assert_array_equal(caps, old["caps"])
            for n, _, total, peak, limit in caps:
                end = offset+n
                g = ids[offset:end]
                k, kv = d["k"][g], d["kv"][g]
                perm = np.random.default_rng(seed+offset).permutation(n)
                greedy = core_alloc.solve("A4", np.where(kv[perm] <= limit, k[perm], peak+1),
                                          scores["Risk"][g[perm]], int(total), int(peak))[np.argsort(perm)]
                for m, stats in methods.items():
                    out = rt.route(weights, m, j, k, kv, seed=seed, offset=offset, colour=x["colour"][g],
                                   length=x["length"][g].ravel(), directory=x["directory"][g],
                                   early=x["early"][g])
                    if m in rt.RISK:
                        stats["max_win"] = max(stats["max_win"], np.abs(win[g]-out["win"]).max())
                        stats["max_loss"] = max(stats["max_loss"], np.abs(loss[g]-out["loss"]).max())
                    tag = "Risk" if m in rt.RISK else m
                    if tag in scores:
                        stats["max_value"] = max(stats["max_value"], np.abs(scores[tag][g]-out["value"]).max())
                    expected = greedy if m == "RiskGreedy" else old[tag][offset:end]
                    stats["lane_errors"] += int(np.count_nonzero(out["lanes"] != expected))
                    stats["fallbacks"] += int(out["fallback"])
                    stats["correct"] += int(d["y"][g, out["lanes"]].sum())
                    stats["appearances"] += len(g)
                offset = end
        result[name] = methods
    print(json.dumps(result, indent=2))
    if any(m["lane_errors"] or m["appearances"] != 3000
           or max(m["max_win"], m["max_loss"], m["max_value"]) > 1e-12
           for methods in result.values() for m in methods.values()):
        raise ValueError("Investigate CPU/development discrepancies")


if __name__ == "__main__":
    if sys.argv[1:] == ["--dev-check"]:
        dev_check()
    else:
        unittest.main()
