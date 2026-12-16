"""CPU-only synthetic checks for the held-out service-window prediction protocol."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from experiments.ch4 import temporal_replay as baseline
from experiments.ch4.window_predictor import (
    CAP_METHODS, CONTROL_MATCHES, LOCAL_WIDTH, MATCHES, PRIMARY, REFS, RIDGE, capped_update,
    decisions, evaluate, fit, load_model, prr_observe, replay, samples,
)


def chart(index, n=43):
    trace = np.random.default_rng(index).random((n+1, 4, 2, 8, 6))
    trace *= .7 / trace.sum(-1, keepdims=True)
    return trace


def write_chart(folder, index, **changes):
    meta = dict(teacher_forced=True, sample_every=1, sampled_decode_steps=43,
                full_tokens=60, row_idx=index+30, image_id=f"p{index}",
                image_sha256=f"{index+100:064x}", k=2)
    meta.update(changes)
    (folder / f"{index}.json").write_text(json.dumps(meta), encoding="utf-8")
    np.savez(folder / f"{index}.npz", trace=chart(index))


def synthetic_model(folder):
    for index in range(32):
        write_chart(folder, index)
    model = fit(samples(folder, 0, 32))
    path = folder / "frozen.json"
    path.write_text(json.dumps(model), encoding="utf-8")
    return path


class WindowPredictorTests(unittest.TestCase):
    def test_labels_separate_present_from_future_and_nopeers_refits(self):
        trace = chart(2)
        def train(x):
            return fit([({"k": 2}, x)], controls=True)["controls"]
        original = train(trace)
        now = trace.copy()
        now[20, :, 1] = .03
        future = trace.copy()
        future[21:40, :, 1] = .03
        a, b = train(now), train(future)
        self.assertEqual(original["Current"], b["Current"])
        self.assertNotEqual(original["Current"], a["Current"])
        self.assertEqual(original["FutureOnly"], a["FutureOnly"])
        self.assertNotEqual(original["FutureOnly"], b["FutureOnly"])
        # Verify against a separate explicit standardized fit on the local columns.
        x = next(decisions(trace[:, :, 0], 2))[1][0, 0, :, :LOCAL_WIDTH]
        raw = trace[20:40, 0, 1]
        y = (raw / raw.sum((-2, -1), keepdims=True)).mean(0)[0]
        scale = x.std(0)
        z = (x - x.mean(0)) / np.where(scale > 0, scale, 1)
        coef = np.linalg.solve(z.T @ z + RIDGE * len(z) * np.eye(LOCAL_WIDTH), z.T @ (y-y.mean()))
        rule = original["NoPeers"]
        weights = np.asarray(rule["weights"])
        np.testing.assert_array_equal(weights[..., LOCAL_WIDTH:], 0)
        np.testing.assert_allclose(x @ weights[0, 0, :LOCAL_WIDTH] + rule["intercept"][0][0],
                                   z @ coef + y.mean(), atol=1e-10)

    def test_prr_initialization_velocity_and_state(self):
        obs = np.asarray([[[[.4, .1]]], [[[.1, .4]]]])
        state = prr_observe(None, obs[:1])
        np.testing.assert_allclose(state[0].ravel(), [.8, .2])
        np.testing.assert_array_equal(state[1], np.zeros_like(state[0]))
        level, velocity = prr_observe(state, obs[1:])
        np.testing.assert_allclose(level.ravel(), [.68, .32])
        np.testing.assert_allclose(velocity.ravel(), [-.12, .12])
        np.testing.assert_allclose(prr_observe(None, obs), (level, velocity))
        _, next_v = prr_observe((level, velocity), obs[1:])
        np.testing.assert_allclose(next_v.ravel(), [-.192, .192])

    def test_independent_ceiling_does_not_force_exchanges(self):
        old = np.zeros((3, 16), dtype=bool)
        old[:, :8] = True
        scores = np.zeros_like(old, dtype=float)
        scores[0, 8:] = 1
        scores[1, 9] = 1
        new = capped_update(old, scores, 8)
        np.testing.assert_array_equal((new & ~old).sum(-1), [2, 1, 0])
        np.testing.assert_array_equal(new.sum(-1), [8, 8, 8])
        np.testing.assert_array_equal(new[0].nonzero()[0], [0, 1, 2, 3, 4, 5, 8, 9])
        self.assertTrue(capped_update(old[:1, :8], scores[:1, :8], 8).all())
        np.testing.assert_array_equal(capped_update(old[[1]], scores[[1]], 8)[0], new[1])

    def test_control_fit_reconstructs_original_and_caps_keep_separate_states(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            fit_path = synthetic_model(root)
            controls = fit(samples(root, 0, 32), controls=True)
            canonical = (json.dumps(json.loads(fit_path.read_bytes()), indent=2) + "\n").encode()
            self.assertEqual(controls["window_fit_sha256"], hashlib.sha256(canonical).hexdigest())
            path = root / "controls.json"
            path.write_text(json.dumps(controls), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Wrong fit"):
                load_model(path)
            write_chart(root, 64)
            write_chart(root, 65)
            base = evaluate(root, 64, 2, fit_path)
            out = evaluate(root, 64, 2, path, controls=True)
            self.assertEqual(out["totals"]["Window"], base["totals"]["Window"])
            self.assertEqual(out["comparisons"]["Window_minus_P20"]["coverage_pct"],
                             base["comparisons"]["Window_minus_P20"]["coverage_pct"])
            for ref, (left, right) in CONTROL_MATCHES.items():
                self.assertEqual(out["totals"][left]["added"], out["totals"][right]["added"])
                pair = out["comparisons"][f"Window_minus_{ref}_matched"]
                self.assertEqual(pair["modeled_incremental_MiB_per_1000_tokens"]["equal"], 2)
            for row in out["records"]:
                for name in CAP_METHODS:
                    self.assertLessEqual(row["methods"][name+"_cap"]["added"], 2 * 4 * 8)
            controls["controls"]["NoPeers"]["weights"][0][0][-1] = .3
            path.write_text(json.dumps(controls), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "NoPeers"):
                load_model(path, controls=True)

    def test_sampling_times_and_causality(self):
        scores = chart(0)[:, :, 0]
        old = list(decisions(scores, 2))
        self.assertEqual([t for t, _, _ in old], [20, 40])
        modified = scores.copy()
        modified[21:] = .08
        modified[1:20:5] = .05
        _, x, refs = next(decisions(modified, 2))
        np.testing.assert_array_equal(old[0][1], x)
        for key in REFS:
            np.testing.assert_array_equal(old[0][2][key], refs[key])
        norm = baseline.normalize(scores[5:21:5])
        np.testing.assert_allclose(x[..., 0], norm[-1])
        np.testing.assert_allclose(x[..., 1], norm.mean(0))
        np.testing.assert_allclose(x[..., 3], norm[-1] - norm[0])
        np.testing.assert_allclose(x[:, 0, :, 9], norm[:, :, 1:].mean((0, 2)))

    def test_complete_windows_only_and_target_interval(self):
        trace = chart(0)
        base = fit([({"k": 2}, trace)])
        self.assertEqual(base["examples_per_head"], 6)
        self.assertEqual(base["training"][0]["windows"], 1)
        modified = trace.copy()
        modified[40:] = .05
        modified[:20, :, 1] = .1
        self.assertEqual(fit([({"k": 2}, modified)]), base)
        modified[39, :, 1] = .13
        self.assertNotEqual(fit([({"k": 2}, modified)])["weights"], base["weights"])
        with self.assertRaisesRegex(ValueError, "No complete"):
            fit([({"k": 2}, trace[:39])])

    def test_independent_evaluation_without_training_files(self):
        with TemporaryDirectory() as test:
            root = Path(test)
            with TemporaryDirectory() as train:
                raw = synthetic_model(Path(train)).read_bytes()
            model = root / "frozen.json"
            model.write_bytes(raw)
            write_chart(root, 64)
            write_chart(root, 65)
            result = evaluate(root, 64, 2, model)
            self.assertEqual(result["protocol"]["fit_sha256"], hashlib.sha256(raw).hexdigest())
            self.assertEqual(result["protocol"]["steps"], 86)
            self.assertEqual(result["protocol"]["primary"], PRIMARY + ".coverage_pct")
            self.assertEqual(model.read_bytes(), raw)
            for record in result["records"]:
                methods = record["methods"]
                truth = baseline.replay(chart(record["index"]), 2)["methods"]
                for key in REFS:
                    self.assertEqual(methods[key], truth[key])
                for left, right in MATCHES.values():
                    self.assertEqual(methods[left]["added"], methods[right]["added"])
            json.dumps(result, allow_nan=False)

    def test_identity_and_parameter_guards(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path = synthetic_model(folder)
            for kwargs, key in [({"row_idx": 31}, "row"),
                                ({"image_id": "p2"}, "paper_sha256"),
                                ({"image_sha256": f"{105:064x}"}, "image_sha256")]:
                write_chart(folder, 64, **kwargs)
                with self.assertRaisesRegex(ValueError, "Training overlap on " + key):
                    evaluate(folder, 64, 1, path)
            write_chart(folder, 64)
            np.savez(folder / "64.npz", trace=chart(1))
            with self.assertRaisesRegex(ValueError, "Training overlap on trace_sha256"):
                evaluate(folder, 64, 1, path)
            with self.assertRaisesRegex(ValueError, "Training slice"):
                evaluate(folder, 1, 1, path)
            saved = json.loads(path.read_bytes())
            for corrupt in (dict(features=[]), dict(training=[]), dict(ridge=0.), dict(weights=[])):
                path.write_text(json.dumps(dict(saved, **corrupt)), encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_model(path)

    def test_full_attention_does_not_influence_execution(self):
        with TemporaryDirectory() as tmp:
            model, _ = load_model(synthetic_model(Path(tmp)))
            trace = chart(97)
            a = replay(trace, 2, model)
            trace[:, :, 1] = trace[:, :, 1, :, ::-1].copy()
            b = replay(trace, 2, model)
            self.assertEqual([v["added"] for v in a.values()], [v["added"] for v in b.values()])
            self.assertNotEqual(a["Window"]["coverage_pct"], b["Window"]["coverage_pct"])
