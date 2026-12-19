"""CPU-only scheduler probes with fake device tensors and no saved requests."""
from contextlib import contextmanager
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np

from experiments.ch4 import e5_online as online, e5_worker


try:
    import greenlet
except ModuleNotFoundError:
    greenlet = None


def route_gqa_pages(*a, **kw):
    raise AssertionError("Replaced a global instead of an isolated request function")


def _compute_cross_kv_overlap(*a, **kw):
    raise AssertionError("Wrong overlap function")


class DeviceArray(np.ndarray):
    def view(self, *shape):
        return self.reshape(*shape)

    def float(self):
        return self.astype(np.float32)

    def cpu(self):
        return self

    def numpy(self):
        return np.asarray(self)


class Memory:
    def __init__(self):
        self.entry_to_group_idx = {2: 0, 10: 1, 18: 2, 26: 3}

    def route_group_at_entry(self, layer_idx, q_tilde, q_pre):
        # As in Chapter 3, the local K has already been computed on entry.
        ids = route_gqa_pages(scores_per_q_head=q_tilde, num_kv_heads=4,
                              k_pages=q_pre, gqa_mode="gqa_per_kv_head")
        return _compute_cross_kv_overlap(ids, 4, q_tilde.shape[-1], q_pre)


class Recorder:
    def __init__(self):
        self.active = []

    @contextmanager
    def span(self, name, gpu=True):
        self.active.append(name)
        try:
            yield
        finally:
            assert self.active.pop() == name

    def snapshot(self):
        return {"allocated_bytes": 123}

    def transfer(self, name, tensor):
        assert name == "features_d2h" and self.active[-1] == "T5"


class Probe(online.Request):
    def __init__(self, idx, meter, method="Risk"):
        super().__init__(NS(runner=NS()), meter, method, 1, {"index": idx}, None, "natural", True)
        self.feature = dict(costs=np.array([1, 2, 3, 4]), kv=np.arange(4)+123,
                            length=float(idx+1), colour=.1)
        self.row["pages"] = 8
        self.policy = NS(config=NS(rho_r=.083), current_turn_idx=1)

    def execute(self):
        self.start, self.question_start = online.ms(), online.ms()
        self.phase("T2")
        mem = Memory()
        self.bind_group(mem)
        idx = self.q["index"]
        observed = []
        for g, layer in enumerate(mem.entry_to_group_idx):
            # First group starts at lane 0. Later scores deliberately change.
            raw = np.full((1, 28, 8), .01*(idx+1)+g, np.float32).view(DeviceArray)
            k = self.feature["costs"][online.route.RATES.index(self.policy.config.rho_r)]
            observed.append(mem.route_group_at_entry(layer, raw, k))
        self.row["widths"] = observed
        self.runner.first, self.runner.last = online.ms(), online.ms()
        self.phase(None)


class TestOnline(unittest.TestCase):
    @unittest.skipIf(greenlet is None, "E5 scheduler requires greenlet")
    def test_one_barrier_per_request_prior_to_any_topk(self):
        meter, selected = Recorder(), []
        requests = [Probe(i, meter) for i in range(3)]

        def topk(raw, heads, k, mode):
            selected.append(k)
            return np.zeros((1, heads, k), dtype=np.int64)

        def overlap(ids, h, pages, k):
            self.assertEqual(k, ids.shape[-1])  # not the stale provisional K
            return k

        def allocate(weights, method, j, inputs, offset):
            self.assertEqual(offset, 19)
            self.assertEqual(meter.active, [])
            self.assertEqual(selected, [])
            self.assertEqual([r.groups for r in requests], [0, 0, 0])
            for i, data in enumerate(inputs):
                self.assertAlmostEqual(data["directory"][0], 8*.01*(i+1))
            return dict(lanes=np.array([2, 0, 1]), win=np.zeros((3, 4)), loss=np.zeros((3, 4)),
                        value=np.zeros((3, 4)), predict_ms=0., solve_ms=0., other_ms=0., fallback=False)

        module = NS(route_gqa_pages=topk, _compute_cross_kv_overlap=overlap)
        with patch.dict(sys.modules, {"vlm_shelf.routing.gqa_router": module}), \
                patch.object(online, "resolve", side_effect=allocate) as decision:
            online.schedule(requests, {}, "Risk", 1, 19, meter)
        decision.assert_called_once()
        self.assertEqual(meter.active, [])
        self.assertEqual(selected, [3]*4+[1]*4+[2]*4)
        for req, k in zip(requests, (3, 1, 2)):
            self.assertEqual(req.row["widths"], [k]*4)
            self.assertEqual(req.groups, 4)
            self.assertAlmostEqual(req.row["wait_ms"]+req.row["service_ttft_ms"], req.row["ttft_ms"])
            self.assertAlmostEqual(req.row["wait_ms"]+req.row["service_e2e_ms"], req.row["e2e_ms"])
            with self.assertRaises(RuntimeError):
                req.switch()
        with self.assertRaises(AssertionError):
            Memory().route_group_at_entry(2, None, None)

    def test_only_eligible_inputs_reach_policy(self):
        req = Probe(0, Recorder())
        inputs = dict(req.feature, directory=np.arange(11), early=np.arange(3584),
                      answer="unused", prediction="unused", uid=17, lane=3, source=2)
        with patch.object(online.route, "route") as spy:
            for method, allowed in (("F0", set()), ("WEIGHT", {"colour"}),
                                    ("semantic", {"early"}), ("Risk", {"length", "colour", "directory"})):
                online.resolve({}, method, 1, [inputs], offset=0)
                self.assertEqual(set(spy.call_args.kwargs), allowed | {"offset"})
                self.assertEqual(spy.call_args.args[3].shape, (1, 4))

    def test_frozen_archive_hash_guard(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"dev.zip"
            path.write_bytes(b"not a frozen archive")
            with self.assertRaisesRegex(ValueError, "pinned"):
                online.blind(path)

    def test_worker_commit_is_atomic_and_skips_completed_batch(self):
        class FakeEngine:
            runtime = {"revision": "synthetic"}
            warm = {}
            jobs = []

            def __init__(self, root):
                pass

            def batch(self, *args, **kwargs):
                if kwargs.get("series") != "warmup":
                    self.jobs.append(args)
                return dict(runtime=self.runtime, rows=[], decision={},
                            meter=dict(transfers={"kv_h2d": 0}, profiler=None))

        fake_torch = NS(cuda=NS(empty_cache=Mock()))
        with TemporaryDirectory() as tmp, patch.dict(sys.modules, {"torch": fake_torch}), \
                patch.object(e5_worker, "Engine", FakeEngine), patch.object(e5_worker, "signature", return_value={}):
            root = Path(tmp)
            queue = root/"queue"
            queue.mkdir()
            trial = ["perf", "fixed", 1, 20, 0, "natural", 0]
            warm = [*trial[:-1], 1]
            e5_worker.publish(queue/"a.json", [trial, trial, warm])
            e5_worker.publish(queue/"b.json", "stop")
            e5_worker.run(root)
            fake_torch.cuda.empty_cache.assert_called_once_with()
            self.assertEqual(len(FakeEngine.jobs), 2)
            self.assertEqual(len(list((root/"result/perf").glob("*.json"))), 2)
            self.assertFalse(list(root.rglob("*.tmp")))
            self.assertFalse(list(queue.glob("*.json")))
            e5_worker.publish(queue/"c.json", [trial])
            with patch.object(e5_worker, "signature", return_value={"changed": "yes"}), \
                    self.assertRaisesRegex(ValueError, "different experiment"):
                e5_worker.run(root)


if __name__ == "__main__":
    unittest.main()
