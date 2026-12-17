"""Synthetic, CPU-only checks for model fitting and held-out budget evaluation."""
import io
from pathlib import Path
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from threadpoolctl import threadpool_limits

from experiments.ch4 import budget_evaluate as ev
from experiments.ch4 import budget_learn as learn


SOURCE = np.repeat(["chart", "scene", "table"], [32, 16, 16])


class BudgetLearningTest(unittest.TestCase):
    def test_stratification_keeps_images_intact(self):
        for seed in learn.SEEDS:
            held_out = []
            for train, test in learn.partitions(SOURCE, seed):
                self.assertFalse(set(train // 2) & set(test // 2))
                self.assertEqual(sorted([*train, *test]), list(range(64)))
                np.testing.assert_array_equal(np.unique(SOURCE[test], return_counts=True)[1], [8, 4, 4])
                held_out.extend(test)
            self.assertEqual(sorted(held_out), list(range(64)))
        with self.assertRaises(ValueError):
            list(learn.partitions(["a", "b"] * 4, 42))

    def test_directory_statistics_and_top_two_overlap(self):
        p = np.array([.4, .3, .2, .1])
        scores = np.stack([np.roll(p, i) for i in range(4)])
        scores = np.repeat(scores[:, None, :], 8, axis=1) * .5
        features = learn.directory_features(scores, [1, 2, 3, 4])
        self.assertEqual(features.shape, (50,))
        group = [.5, -p @ np.log(p) / np.log(4), 1.6, .9, .4, .7, .9, 1., 1., 1.48, 1.588]
        np.testing.assert_allclose(features[:44], group * 4)
        np.testing.assert_allclose(features[44:], np.array([1, 0, 1, 1, 0, 1]) / 3)
        with self.assertRaises(ValueError):
            learn.directory_features(scores[:, :7], [1, 2, 3, 4])

    def test_training_projection_and_prediction_dimensions(self):
        rng = np.random.default_rng(115)
        x = {name: rng.normal(size=(64, d)) for name, d in
             (("length", 1), ("directory", 50), ("text", 15), ("prefill", 20))}
        tr, te = next(learn.partitions(SOURCE, 42))
        y = rng.integers(0, 2, size=(len(tr), 4))
        with threadpool_limits(limits=1):
            with patch.object(learn, "project_fit", wraps=learn.project_fit) as fit:
                predictions, _ = learn.fit_fold(x, y, tr, te, 42)
            self.assertEqual({c.args[0] for c in fit.call_args_list}, set(x))
            for call in fit.call_args_list:
                name, data = call.args
                np.testing.assert_array_equal(data, x[name][tr])
                part = learn.project_fit(name, data)
                z = learn.transform({name: part}, x, tr)
                self.assertEqual(z.shape, (48, 1 if name == "length" else 6))
                np.testing.assert_allclose(z.mean(axis=0), 0, atol=1e-10)
                np.testing.assert_allclose(z.std(axis=0), 1)
        self.assertEqual(len(predictions), 18)
        learn.check_probs(predictions, len(te))
        with self.assertRaises(ValueError):
            learn.fit_fold(x, y, tr, tr[:1], 42)
        with self.assertRaises(ValueError):
            learn.fit_fold(x, np.ones((48, 5)), tr, te, 42)

    def test_checkpoint_fit_receives_only_training_rows_and_no_full_lane(self):
        # Keep the output entirely in memory, including the temporary archive.
        folder = MagicMock()
        path = folder.__truediv__.return_value
        path.exists.return_value = False
        path.with_suffix.return_value.open.return_value.__enter__.return_value = io.BytesIO()
        evidence = dict(semantic=dict(semantic_sha256="s"), signals_sha256="d", budget_sha256="b")
        tr, te = next(learn.partitions(SOURCE, 42))
        y = np.arange(64 * 5).reshape(64, 5)
        with patch.object(learn, "fit_fold", return_value=({"lr_text": np.zeros((16, 4))}, {})) as fit:
            learn.run_fold(folder, evidence, {}, y, tr, te, 42, 0)
        np.testing.assert_array_equal(fit.call_args.args[1], y[tr, :4])

    def test_nonmonotone_and_constant_tiers(self):
        x = np.linspace(-1, 1, 48)[:, None]
        y = np.tile([1, 0, 1, 0], (len(x), 1))
        for family in learn.MODELS:
            p = learn.predict(learn.fit_model(family, x, y, 42), x[:3])
            learn.check_probs({family: p}, 3)
            np.testing.assert_array_equal(p > .5, y[:3])
        for bad in (np.ones((3, 5)), np.full((3, 4), np.nan), np.full((3, 4), 1.01)):
            with self.assertRaises(ValueError):
                learn.check_probs({"bad": bad}, 3)


def fixture():
    rows = [dict(visual=28, anchors=4, task="a" if i % 2 == 0 else "b",
                 question_label="R30" if i % 2 == 0 else "R083", rule_label="R20",
                 results={l: dict(added=j + 3, truncated=j == 0) for j, l in enumerate(ev.LANES)})
            for i in range(16)]
    k = np.tile([1, 2, 3, 4, 6], (16, 1))
    y = np.tile([[1, 0, 0, 0, 0], [0, 0, 1, 0, 1]], (8, 1))
    return rows, k, y, np.repeat(["chart", "table"], 8)


class BudgetEvaluationTest(unittest.TestCase):
    def test_exact_fold_cap_and_pair_swap(self):
        rows, k, y, src = fixture()
        choices = ev.fixed_choices(rows)
        grid = ev.resources(k, choices)
        self.assertNotIn("F", grid)
        np.testing.assert_array_equal(grid["mix1"][0], [2, 1] * 8)
        np.testing.assert_array_equal(grid["mix3"][0], [3] * 16)
        self.assertEqual(grid["cap_max"][1], 3)

        def fake_fold(folder, evidence, x, labels, tr, te, seed, fold):
            # A held-out prediction based solely on question parity, even if labels change.
            p = np.eye(4)[2 * (te % 2)]
            return {"lr_prefill": p, "lr_length": np.full_like(p, .5)}, {}

        with patch.object(ev, "run_fold", side_effect=fake_fold), patch("builtins.print"):
            w, pred, _, splits = ev.evaluate({}, y, k, src, grid, Path("."), {})
            point = "question_label"
            flipped = ev.evaluate({}, 1 - y, k, src, {point: grid[point]}, Path("."), {})[0]
        np.testing.assert_array_equal(w[point]["lr_prefill"], flipped[point]["lr_prefill"])
        self.assertEqual(pred["lr_prefill"].shape, (5, 16, 4))
        for point, (target, peak) in grid.items():
            for key, weights in w[point].items():
                np.testing.assert_allclose(weights.sum(2), 1)
                self.assertFalse((weights[:, k[:, :4] > peak] > 0).any())
                for s, folds in enumerate(splits):
                    for te in folds:
                        spent = (weights[s, te] * k[te, :4]).sum()
                        if key == "oracle_cap":
                            self.assertLessEqual(spent, target[te].sum())
                        else:
                            self.assertAlmostEqual(spent, target[te].sum())
        fixed, results = ev.aggregate(rows, y, k, src, choices, grid, w)
        self.assertEqual(fixed["question_label"]["correct"], 0)
        routed = results["question_label"]["methods"]["lr_prefill"]
        self.assertEqual(routed["correct"], 16)
        self.assertEqual(routed["vs_pair_swap"]["delta_correct"], 16)
        self.assertEqual(results["question_label"]["paired"]["lr_prefill"]["vs_base"]["wins"], 5)

    def test_expected_counts_cost_units_and_missed_upgrades(self):
        rows, k, y, src = fixture()
        y[:2] = [[0, 1, 0, 1, 0], [0, 0, 0, 0, 1]]
        table = ev.outcome_tables(rows[:2], y[:2], k[:2])
        # A Full-only recovery is outside the four possible upgrades.
        np.testing.assert_array_equal(table["missed"], [[1, 0, 1, 0, 0], [0] * 5])
        self.assertEqual(table["kv_MiB"][0, 4], 36 * 28 * 4096 / 2**20)
        self.assertEqual(table["refresh_MiB"][0, 0], 3 * 8 * 4 * 128 * 2 * 2 / 2**20)
        w = np.array([[[.25, .75, 0, 0], [0, 0, 0, 1]]])
        result, scores = ev.summary(w, table, np.array(["a", "b"]), src[:2])
        np.testing.assert_array_equal(scores, [[.75, 0]])
        self.assertEqual(result["by_task"], {"a": .75, "b": 0.})
        self.assertEqual(result["accuracy"], .375)
        self.assertEqual(result["mean"]["k"], 2.875)
        self.assertEqual(result["mean"]["truncated"], .125)
        self.assertEqual(result["peak"]["k"], 4)

    def test_probability_metrics_and_image_bootstrap(self):
        y = np.array([[0, 0, 1, 0, 1], [1, 0, 0, 0, 1], [0] * 5, [1] * 5])
        p = y[None, :, :4] * .5 + .25
        stats = ev.probability_stats({"head": p}, y)["head"]
        self.assertEqual(stats["brier_by_tier"], [.0625] * 4)
        self.assertEqual(stats["gain_mse"], .125)
        self.assertEqual(stats["gain_auc"], [1.])
        self.assertEqual(stats["informative_pairs"], 1)
        self.assertEqual(stats["concordant_pairs"], [1.])
        indices = ev.bootstrap(SOURCE, draws=60)
        self.assertEqual(indices.shape, (60, 64))
        np.testing.assert_array_equal(indices[:, ::2] ^ 1, indices[:, 1::2])
        for sample in indices:
            np.testing.assert_array_equal(np.unique(SOURCE[sample], return_counts=True)[1], [32, 16, 16])
        a = np.repeat([[1], [0], [0], [1], [1]], 64, axis=1)
        diff = ev.paired(a, np.zeros((1, 64)), indices)
        self.assertEqual(diff["wins"], 3)
        self.assertAlmostEqual(diff["delta_correct"], 38.4)
        np.testing.assert_allclose(diff["ci_pp"], [60, 60])

    def test_unseen_source_targets_never_enter_that_fit(self):
        rng = np.random.default_rng(777)
        x = {key: rng.normal(size=(64, 10 if key != "length" else 1))
             for key in ("text", "prefill", "directory", "length")}
        y = rng.integers(0, 2, size=(64, 5))
        k = np.tile([1, 2, 3, 4, 7], (64, 1))
        choices = dict(question_label=np.ones(64, dtype=int))
        with threadpool_limits(limits=1), patch.object(ev, "fit_model", wraps=learn.fit_model) as fit:
            result = ev.hold_source_out(x, y, k, SOURCE, choices)
        for i, source in enumerate(np.unique(SOURCE)):
            self.assertEqual(result[source]["correct"]["adapted_rule"], result[source]["fixed"])
            for call in fit.call_args_list[i*6:(i+1)*6]:
                np.testing.assert_array_equal(call.args[2], y[SOURCE != source, :4])

    def test_promotion_gate_boundaries(self):
        def pair(delta, wins=4):
            return dict(wins=wins, delta_correct=delta)

        points = {tier: {"paired": {model: dict(vs_base=pair(delta), vs_length=pair(2),
                                                   vs_semantic=pair(1))
                                    for model in ("lr_prefill", "lr_prefill_dir")}}
                  for tier, delta in (("R20", 2), ("R30", -1))}
        self.assertEqual(ev.gate(points), [["R20", "lr_prefill"], ["R20", "lr_prefill_dir"]])
        for field, bad in (("vs_semantic", pair(.99)), ("vs_length", pair(2, 3)),
                           ("vs_base", pair(1.99))):
            with patch.dict(points["R20"]["paired"]["lr_prefill_dir"], {field: bad}):
                self.assertEqual(ev.gate(points), [["R20", "lr_prefill"]])
        points["R30"]["paired"]["lr_prefill"]["vs_base"] = pair(-1.01)
        self.assertEqual(ev.gate(points), [["R20", "lr_prefill_dir"]])


if __name__ == "__main__":
    unittest.main()
