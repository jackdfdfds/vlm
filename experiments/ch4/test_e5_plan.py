"""Offline checks for the fixed E5 panels, stage boundaries and queue restarts."""
from collections import Counter, defaultdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from experiments.ch4 import e5_plan as ep


class TestE5Plan(unittest.TestCase):
    def test_complete_matched_controls(self):
        with self.assertRaises(ValueError):
            ep.trials("unregistered")
        stages = ("first", "hundred", "complete", "controls")
        jobs = [a for stage in stages for a in ep.trials(stage) if a[0] == "check"]
        by_block = defaultdict(set)
        for _, method, j, size, block, mode, rep in jobs:
            self.assertEqual((size, mode, rep), (20, "natural", 0))
            by_block[block].add((method, j))
        self.assertEqual(len(jobs), 90)
        self.assertEqual(set(by_block), set(range(15)))
        for panel in by_block.values():
            self.assertEqual(panel, {("fixed", i) for i in range(4)} | {("Risk", 1), ("Risk", 2)})

    def test_measured_grid(self):
        perf = [a for a in ep.trials("perf") if a[0] == "perf"]
        self.assertEqual(len(perf), 985)
        methods = Counter()
        visits = defaultdict(list)
        for _, m, j, size, block, mode, rep in perf:
            self.assertEqual(block, 0)
            visits[size, mode, rep].append((m, j))
            methods[m, j, size, mode] += 1
        self.assertEqual(set(methods.values()), {5})
        self.assertEqual(len(visits), 75)
        for (size, mode, _), arms in visits.items():
            goal = set(ep.FIXED) | {(m, j) for m in ep.CORE for j in (1, 2)}
            if (size, mode) == (20, "natural"):
                goal.update({("RiskDP", 1), ("RiskDP", 2)})
            self.assertEqual(set(arms), goal)
            self.assertEqual(len(arms), len(goal))
        self.assertNotEqual(visits[1, "natural", 0], visits[1, "natural", 1])
        parts = [a for size in ep.SHAPES for mode in ep.MODES
                 for a in ep.trials("perf", [size], [mode]) if a[0] == "perf"]
        self.assertCountEqual(perf, parts)

    def test_no_missing_or_repeated_benchmarks(self):
        for bad in (dict(repeats=4), dict(sizes=[]), dict(sizes=[5, 5]), dict(modes=["32", "32"]),
                    dict(sizes=[6]), dict(modes=["generated"])):
            with self.assertRaises(ValueError):
                ep.trials("perf", **bad)
        all_jobs = [tuple(a) for s in ep.STAGES for a in ep.trials(s)]
        self.assertEqual(len(set(all_jobs)), len(all_jobs))
        self.assertEqual(len(ep.trials("resources")), 19)

    def test_submit_once(self):
        with TemporaryDirectory() as root:
            path = Path(root)/"queue"/"03.json"
            runs = ep.trials("first")
            ep.submit(path, runs)
            self.assertEqual(json.loads(path.read_bytes()), runs)
            self.assertFalse(path.with_suffix(".part").exists())
            for test_path in (path, path.with_suffix(".done")):
                if test_path != path:
                    path.rename(test_path)
                with self.assertRaises(FileExistsError):
                    ep.submit(path, "stop")


if __name__ == "__main__":
    unittest.main()
