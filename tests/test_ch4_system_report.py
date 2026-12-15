"""Report validation must fail on mismatched paired trials."""
from unittest import TestCase
from experiments.ch4.system_report import aggregate, METRICS, step_costs


def sample(name, status="ok"):
    return dict(dict.fromkeys(METRICS, 1), gpu="test", model="m", torch="t", transformers="hf",
                batch=1, images=1, rep=0, side=512, steps=2, step_ms=[2, 4], warmup=1,
                method=name, status=status, mode="replay", token_sha256="a", dev_rows=[1],
                visual_tokens=256, argmax_sha256="same", final_cache_verified=True,
                added_head_group_pages=1, refresh_kv_h2d_bytes=16384)


class PairedReplay(TestCase):
    def test_trial_percentile_and_rate(self):
        rows = [dict(sample("E"), rep=i, ttft_ms=10*i) for i in range(5)]
        cell = aggregate(rows, [1], [1], ["E"], 5)["cells"][0]
        self.assertEqual(cell["ttft_ms"], 20)
        self.assertAlmostEqual(cell["ttft_ms_trial_p95"], 38)
        self.assertAlmostEqual(cell["refresh_MiB_per_1k_decode_tokens"], 7.8125)

    def test_split_step_means(self):
        times = ([2] * 19 + [6]) * 2
        self.assertEqual(step_costs(times, "A20"), (2, 6, 2))
        self.assertEqual(step_costs(times, "D20"), (2, 6, 2))
        self.assertEqual(step_costs(times, "F"), (0, None, 2.2))
        self.assertEqual(step_costs(times, "E"), (40, 2.2, None))
        with self.assertRaises(ValueError):
            step_costs([float("nan")], "T")

    def test_greedy_source_and_cross_trial_stability(self):
        methods = ["F", "D20", "A20"]
        rows = [dict(sample(m), mode="full_greedy_fixed_replay", rep=rep, route_sha256="abc",
                     steps=40, step_ms=[1]*40, warmup_steps=20, warmup_schedule="each_trial",
                     refreshes_per_request=0 if m=="F" else 2, first_eos_positions=[28],
                     route_events=0 if m=="F" else 12, first_token_ids=[8], prompt_tokens=100,
                     predicted_prefix_sha256="a") for rep in range(2) for m in methods]
        report = aggregate(rows, [1], [1], methods, 2)
        self.assertEqual(report["cells"][0]["source_lanes_reaching_eos"], 1)
        self.assertIsNone(report["cells"][0]["refresh_step_mean_ms"])
        self.assertEqual(report["cells"][1]["refresh_steps_per_trial"], 2)
        for idx, change in [(0, dict(predicted_prefix_sha256="bad")), (2, dict(route_sha256="bad")),
                            (3, dict(argmax_sha256="bad")), (4, dict(route_events=8)),
                            (5, dict(first_eos_positions=[27])), (1, dict(first_token_ids=[2])),
                            (5, dict(refreshes_per_request=1)), (5, dict(route_matches_first=False))]:
            bad = list(rows)
            bad[idx] = dict(rows[idx], **change)
            with self.assertRaises(ValueError):
                aggregate(bad, [1], [1], methods, 2)

    def test_no_source_is_not_method_oom(self):
        row = dict(sample("F"), mode="full_greedy_fixed_replay", status="source_oom", token_sha256=None)
        cell = aggregate([row], [1], [1], ["F"], 1)["cells"][0]
        self.assertEqual((cell["source_oom"], cell["oom"], cell["successes"]), (1, 0, 0))
        self.assertIsNone(cell["decode_tok_s"])

    def test_oom_is_not_zero_speed(self):
        result = aggregate([sample("A20"),sample("E","oom")],[1],[1],["A20","E"],1)
        self.assertEqual(result["comparisons"][0]["n"], 0)
        self.assertIsNone(result["comparisons"][0]["decode_ratio"])
        self.assertEqual(result["cells"][1]["oom"], 1)

    def test_compare_without_changing_trajectory(self):
        methods = ["A20","D20"]
        pair = [sample(k) for k in methods]
        self.assertEqual(aggregate(pair,[1],[1],methods,1)["comparisons"][0]["decode_ratio"],1)
        for d in (dict(argmax_sha256="different"),dict(added_head_group_pages=2),
                  dict(token_sha256="other"),dict(gpu="other"),dict(final_cache_verified=False)):
            with self.assertRaises(ValueError):
                aggregate([pair[0],dict(pair[1],**d)],[1],[1],methods,1)
        with self.assertRaises(ValueError):
            aggregate(pair,[1,4],[1],methods,1)
