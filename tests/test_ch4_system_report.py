"""Report validation must fail on mismatched paired trials."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from experiments.ch4.system_decode import route_plan
from experiments.ch4.system_report import aggregate, load_trials, METRICS, step_costs


def sample(name, status="ok"):
    return dict(dict.fromkeys(METRICS, 1), gpu="test", model="m", torch="t", transformers="hf",
                batch=1, images=1, rep=0, side=512, steps=2, step_ms=[2, 4], warmup=1,
                method=name, status=status, mode="replay", token_sha256="a", dev_rows=[1],
                visual_tokens=256, argmax_sha256="same", final_cache_verified=True,
                added_head_group_pages=1, refresh_kv_h2d_bytes=16384)


class PairedReplay(TestCase):
    def test_split_group_events_bytes_and_comparisons(self):
        methods = ["A20", "EMA8", "Even", "Focus3", "Focus4"]
        rows = []
        for method in methods:
            trace = [[step, group, group+1] for step, group in route_plan(method, 50)]
            added = sum(rec[-1] for rec in trace)
            rows.append(dict(sample(method), steps=50, step_ms=[3]*50, mode="full_greedy_fixed_replay",
                             route_events=4+len(trace), route_sha256="abc", first_eos_positions=[None],
                             refreshes_per_request=2 if method in ("A20", "EMA8") else 5,
                             refresh_trace=trace, k=6, added_head_group_pages=added,
                             refresh_kv_h2d_bytes=added * 16384, cap_quarter=True,
                             indices_d2h_bytes=(4+len(trace))*6*8*8, indices_h2d_bytes=8*added,
                             prefill_archive_d2h_bytes=4096, tpot_ms=3, ttft_ms=2, wall_ms=152,
                             decode_tok_s=1000/3, end_to_end_tok_s=51000/152))
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"physical.jsonl"
            path.write_text("".join(json.dumps(r)+"\n" for r in rows), encoding="utf-8")
            samples, _ = load_trials([path], methods)
            result = aggregate(samples, [1], [1], methods, 1)
            path.write_text(json.dumps(dict(rows[3], indices_d2h_bytes=24*6*8*8)), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "index bytes"):
                load_trials([path], ["Focus3"])
        self.assertEqual(result["cells"][3]["group_refresh_counts"], [2, 1, 5, 2])
        self.assertEqual(result["cells"][3]["added_pages_by_group"], [2, 2, 15, 8])
        self.assertEqual(result["cells"][3]["refresh_steps_per_trial"], 5)
        self.assertEqual(result["cells"][1]["refresh_steps_per_trial"], 2)
        pair = next(p for p in result["comparisons"] if (p["left"],p["right"]) == ("Focus3","Even"))
        self.assertAlmostEqual(pair["refresh_ratio"], 27/24)
        trace = rows[3]["refresh_trace"]
        for change in (dict(route_events=24), dict(refresh_trace=None), dict(refreshes_per_request=2),
                       dict(refresh_trace=[[10, 3, 1]]+trace[1:]),
                       dict(refresh_trace=[[10, 0, 9]]+trace[1:]),
                       dict(refresh_trace=[[10, 0, 0]]+trace[1:]),
                       dict(refresh_trace=trace[:-1])):
            with self.assertRaises(ValueError):
                aggregate([dict(rows[3], **change)], [1], [1], ["Focus3"], 1)

    def test_window_run_identity(self):
        row = dict(sample("Window"), fit_sha256="a"*64, dev_start=64,
                   k=6, added_head_group_pages=0, refresh_kv_h2d_bytes=0)
        res = aggregate([row], [1], [1], ["Window"], 1)
        self.assertEqual(res["configuration"]["fit_sha256"], "a"*64)
        self.assertEqual(res["configuration"]["dev_start"], 64)
        for change in (dict(fit_sha256="b"*64), dict(dev_start=63),
                       dict(cap_quarter=True), dict(fit_sha256=None)):
            with self.assertRaises(ValueError):
                aggregate([row, dict(row, rep=1, **change)], [1], [1], ["Window"], 2)
        for name in ("H5", "Window", "Mean5", "Bonus", "EMA8"):
            self.assertEqual(step_costs([1]*45, name), (2, 1, 1))

    def test_checkpoint_provenance(self):
        def block(dev):
            n = len(dev)
            return [dict(sample(m), dev_rows=dev, batch=n, rep=rep, k=3,
                         refreshes_per_request=2 if m == "E" else 0,
                         indices_d2h_bytes=8 * (12 if m=="E" else 4) * n * 8 * 3,
                         prefill_archive_d2h_bytes=n*4096, added_head_group_pages=int(m=="E"),
                         indices_h2d_bytes=8*int(m=="E"), ttft_ms=2, tpot_ms=3, wall_ms=8,
                         decode_tok_s=n*2000/6, end_to_end_tok_s=n*3000/8)
                    for rep, names in enumerate((("T","E"), ("E","T"))) for m in names]

        def write(path, rows):
            path.write_text("".join(json.dumps(r)+"\n" for r in rows), encoding="utf-8")

        with TemporaryDirectory() as tmp:
            a, b = Path(tmp)/"old.jsonl", Path(tmp)/"new.jsonl"
            write(a, block([13]))
            write(b, block([13, 7]))
            rows, sources = load_trials([b,a], ("T","E"))
            self.assertEqual(len(rows), 8)
            self.assertEqual(sources[1]["sha256"], hashlib.sha256(a.read_bytes()).hexdigest())
            self.assertEqual(sources[0]["blocks"], [dict(images=1, batch=2)])
            with self.assertRaisesRegex(ValueError, "spans"):
                load_trials([a,a], ["T","E"])
            for ids in ([7,13], [13,13]):
                write(b, block(ids))
                with self.assertRaisesRegex(ValueError, "Dev row"):
                    load_trials([a,b], ["T","E"])
            for key in ("indices_d2h_bytes", "indices_h2d_bytes", "prefill_archive_d2h_bytes", "wall_ms",
                        "decode_tok_s", "end_to_end_tok_s"):
                rows = block([13,7])
                rows[1][key] += 1
                write(b, rows)
                with self.assertRaises(ValueError):
                    load_trials([b], ["T","E"])
            rows = block([13,7])
            rows[0].update(added_head_group_pages=1, indices_h2d_bytes=8)
            write(b, rows)
            with self.assertRaisesRegex(ValueError, "archive"):
                load_trials([b], ["T","E"])
            for r in rows:
                r.update(method="F", indices_d2h_bytes=0)
            write(b, rows)
            with self.assertRaisesRegex(ValueError, "Full offload"):
                load_trials([b], ["F"])
            write(b, block([13,7])[::-1][:2] + block([13,7])[:2])
            with self.assertRaisesRegex(ValueError, "rotation"):
                load_trials([b], ["T","E"])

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
