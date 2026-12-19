"""E5 plotting contract on synthetic aggregates only."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import warnings

from matplotlib import rc_context
from experiments.ch4 import e5_plot as plot, robust_replay as r


def datum(v):
    return dict(n=1, mean=v, p50=v, p95=v, max=v)


def row(key, series, counters=None):
    m, j = key
    n = 5 if series == "perf" else 1
    a = j+1 if m != "F" else 0
    check = dict(n=1, correct=1, correct_n=1, win_error=0., loss_error=0., value_error=0.,
                 same_input_match=1, same_input_match_n=1)
    metrics = {name: datum(v) for name, v in dict(
        kv_bytes=a+3, active_bytes=a, directory_bytes=1, shallow_bytes=1, anchor_bytes=1,
        pcie_bytes=a, history_h2d=2, both_turns_h2d=2+a, solve_ms=1, predict_ms=.1, weight_bytes=123,
        peak_allocated_bytes=123, nvml_peak_bytes=128+a, waiting_bytes=3, ttft_ms=10,
        service_e2e_ms=14, e2e_ms=15).items()}
    return dict(method=m, j=j, size=20, mode="natural", gpu_batch=1, workload=series, balanced=True,
                repeats=n, n=n, unique=1, batches=n, accuracy=.5, audit=check, same_machine=check,
                metrics=metrics, series=series, tokens_s=5., requests_s=.8, fallback_batches=0,
                step_weighted_tpot_ms=None, stages=counters)


def synthetic():
    methods = (*plot.PERF, ("RiskDP", 1), ("RiskDP", 2))
    times = {key: dict(cpu_ms=datum(1), gpu_ms=None) for key in
             ("history", "pool", *(f"T{i}" for i in range(1, 12)))}
    return dict(protocol=dict(seed=42, jit=[]), panels=[*(row(k, "check", times) for k in plot.CHECK),
                *(row(k, "resources") for k in plot.RESOURCES), *(row(k, "perf") for k in methods)])


class Plot(unittest.TestCase):
    def test_pareto_ties_and_dominated(self):
        pts = [(2, 70), (1, 80), (2, 90), (1, 80), (4, 90), (0, 40), (1, 70), (6, 93)]
        self.assertEqual(plot.frontier(pts), [(0, 40), (1, 80), (2, 90), (6, 93)])
        with self.assertRaises(ValueError):
            plot.frontier([(1, 200)])

    def test_digest_and_no_imputation(self):
        body = synthetic()
        with TemporaryDirectory() as folder:
            path = Path(folder)/"report.json"
            sealed = dict(body, fingerprint=r.fingerprint(body))
            path.write_text(json.dumps(sealed))
            self.assertEqual(plot.load(path), body)
            sealed["panels"].pop()
            path.write_text(json.dumps(sealed))
            with self.assertRaises(ValueError):
                plot.load(path)
        self.assertEqual(plot.fraction({"n": 300, "ids_match": 55, "ids_match_n": 61}, "ids_match"), "55 / 61")
        self.assertEqual(plot.fraction({"n": 300}, "ids_match"), "—")
        self.assertEqual(plot.fraction({"scores_error_zero": 0, "scores_error_stats": {"n": 5}},
                                       "scores_error"), "0 / 5")

    def test_reject_unequal_runs(self):
        sample = synthetic()
        for change in ({"workload": "different"}, {"mode": "64"}, {"gpu_batch": 2}, {"balanced": False}):
            v = deepcopy(sample)
            v["panels"][2].update(change)
            with self.assertRaises(ValueError):
                plot.natural(v, "check")
        sample["panels"][-1]["repeats"] = 3
        self.assertEqual(plot.timings(sample), {})
        with self.assertRaises(ValueError):
            plot.latency({})
        sample = synthetic()
        sample["panels"][-1]["workload"] = "different"
        with self.assertRaises(ValueError):
            plot.timings(sample)

    def test_live_solver_agreement_is_separate(self):
        check = plot.natural(synthetic(), "check")
        check["Risk", 1]["audit"]["same_input_match"] = 0
        fig = plot.agreement(check)
        values = [t.get_text() for t in fig.axes[0].texts]
        self.assertIn("20%    0 / 1", values)
        self.assertIn("30%    1 / 1", values)
        fig.clear()

    def test_partial_protocol_is_excluded(self):
        report = synthetic()
        extras = [dict(row(k, "perf"), size=10, mode="32") for k in plot.PERF]
        report["panels"].extend(extras[:-1])
        self.assertEqual(set(plot.timings(report)), {(20, "natural")})
        report["panels"].append(extras[-1])
        self.assertEqual(set(plot.timings(report)), {(20, "natural"), (10, "32")})

    def test_all_charts_build_without_raw_evidence(self):
        with warnings.catch_warnings(), rc_context({"font.family": "DejaVu Sans"}):
            warnings.filterwarnings("ignore", message="Glyph .* missing")
            figures = plot.plots(synthetic())
            self.assertEqual(tuple(figures), plot.SERIES)
            for figure in figures.values():
                self.assertGreater(len(figure.axes[0].texts), 5)
                figure.clear()


if __name__ == "__main__":
    unittest.main()
