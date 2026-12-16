"""CPU invariants for the fixed-token replay's actual host and device addresses."""
import unittest
from unittest.mock import Mock, patch
from types import SimpleNamespace

import numpy as np

from experiments.ch4.system_decode import (
    Cache, due, eos_positions, greedy_tokens, page_delta, refresh_trace, route_plan, trace_hash,
)


class TestSystemDecode(unittest.TestCase):
    def test_fixed_greedy_source_past_eos(self):
        ids = Mock()
        ids.to.return_value.size.return_value = 2
        encoded = {"input_ids": ids, "pixel_values": None, "image_grid_thw": None}
        runner = SimpleNamespace(adapter=SimpleNamespace(device="cpu"))
        torch = Mock()
        torch.stack.side_effect = lambda seq, dim: np.stack(seq, axis=dim)
        with patch.dict("sys.modules", {"torch": torch}), patch(
                "experiments.ch4.system_decode.Cache") as cache:
            forward = cache.return_value.forward
            forward.side_effect = [np.array([0, 6]), np.array([2, 3]), np.array([0, 1])]
            tokens = greedy_tokens(runner, None, encoded, 3)
            np.testing.assert_array_equal(tokens, [[0, 2, 0], [6, 3, 1]])
            np.testing.assert_array_equal(forward.call_args_list[1].args[0], [[0], [6]])
            np.testing.assert_array_equal(forward.call_args_list[2].args[0], [[2], [3]])
            self.assertEqual([call.kwargs["step"] for call in forward.call_args_list[1:]], [1, 2])
            self.assertEqual(eos_positions(tokens, {0, 2}), [1, None])
            self.assertEqual(eos_positions(tokens, {2, 1}), [2, 3])
            torch.cuda.synchronize.assert_called_once()

    def test_history_hash_follows_physical_slot_order(self):
        a = np.array([[1, 2]], dtype=np.int32)
        trace = [(0, 4, a), (20, 4, a)]
        self.assertEqual(trace_hash(trace), trace_hash([(0, 4, a.astype(np.int64)), (20, 4, a)]))
        for bad in [(20, 4, a[:, ::-1]), (20, 12, a), (40, 4, a)]:
            self.assertNotEqual(trace_hash(trace), trace_hash([trace[0], bad]))

    def test_frequency(self):
        for name, values in {"F": [], "T": [], "E": list(range(1, 42)),
                             "D20": [20, 40], "A20": [20, 40]}.items():
            self.assertEqual([i for i in range(42) if due(name, i)], values)

    def test_group_calendar_and_slot_accounting(self):
        entries = (4, 12, 20, 28)
        for method, calendar in {"Even": ("13", "24", "13", "24"),
                                 "Focus3": ("13", "34", "23", "34"),
                                 "Focus4": ("14", "34", "24", "34")}.items():
            plan = [(t, int(g)-1) for t, pair in zip(range(10, 100, 10), 2*calendar+calendar[:1])
                    for g in pair]
            self.assertEqual(route_plan(method, 91), plan)
            self.assertEqual(len(route_plan(method, 240)), len(route_plan("EMA8", 240)))
            active = np.zeros((4, 8, 2), dtype=int)
            active[:, :, 1] = 11
            history = [(0, entry, active[g].copy()) for g, entry in enumerate(entries)]
            for t, g in plan:
                active[g, :g, 0] += 1
                history.append((t, entries[g], active[g].copy()))
            cache = SimpleNamespace(method=method, directory=dict.fromkeys(entries),
                                    history=history, changes=sum(g for t, g in plan))
            self.assertEqual(refresh_trace(cache, 91), [[s, g, g] for s, g in plan])
            cache.changes += 1
            with self.assertRaisesRegex(AssertionError, "Addition count"):
                refresh_trace(cache, 91)
            history[-1], history[-2] = history[-2], history[-1]
            with self.assertRaisesRegex(AssertionError, "route order"):
                refresh_trace(cache, 91)

    def test_idle_layers_observe_without_copying_stale_group_delta(self):
        # Exercise the real append and prefetch gates without a CUDA dependency.
        cache = Cache.__new__(Cache)
        cache.method, cache.observer, cache.cap = "Focus3", "EMA8", False
        cache.shallow, cache.deep_len, cache.prompt, cache.offset, cache.k = 4, 2, 2, 1, 1
        cache.entry = {i: 4 + 8*((i-4)//8) for i in range(4, 36)}
        cache.group_id = {4: 0, 12: 1, 20: 2, 28: 3}
        cache.memory = dict.fromkeys(cache.group_id)
        cache.t, cache.a, cache.tracker = Mock(), Mock(), Mock()
        layer = Mock()
        layer.self_attn.scaling = 1.0
        cache.a.lm.layers = [layer] * 36
        cache.a.rotary_emb.return_value = (None, None)
        z = np.zeros((1, 1, 1, 2))
        cache.a.finish_decoder_layer.return_value = z
        cache.a.project_qkv.return_value = (None, z, None, z, z)
        cache.a.compute_logits.return_value = np.ones((1, 1, 1))
        class Buffer(np.ndarray):
            def copy_(self, values):
                self[...] = values
        cache.kv = {i: [np.zeros((1, 1, 50, 2)).view(Buffer) for _ in range(2)] for i in range(36)}
        cache.score, cache.select_changes, cache.enqueue = Mock(), Mock(), Mock()
        cache.src, cache.ready = [0], [Mock(), Mock()]
        wait = cache.t.cuda.current_stream.return_value.wait_event
        with patch.dict("sys.modules", {"vlm_shelf.engine.backbone_adapter": Mock()}), patch(
                "experiments.ch4.system_decode.observe") as observe:
            for t in (5, 10, 20, 30, 40):
                cache.forward(None, step=t)
                groups = [g for s, g in route_plan("Focus3", 40) if s == t]
                self.assertEqual([c.args[0] for c in cache.score.call_args_list], [4, 12, 20, 28])
                self.assertEqual([c.args[2:] for c in observe.call_args_list],
                                 [("EMA8", True, g in groups) for g in range(4)])
                self.assertEqual([c.args[0] for c in cache.select_changes.call_args_list],
                                 [4+8*g for g in groups])
                self.assertEqual([c.args[0] for c in cache.enqueue.call_args_list],
                                 [4+8*g+i for g in groups for i in range(8)])
                self.assertEqual(wait.call_count, 8*len(groups))
                for mock in (observe, cache.score, cache.select_changes, cache.enqueue, wait):
                    mock.reset_mock()

    def test_noncontiguous_page_slots_and_hits(self):
        # Three GPU slots followed by seven page-equivalents of resident KV.
        active = np.array([[5, 6, 0], [3, 0, 1], [2, 4, 1]])
        wanted = np.array([[0, 5, 6], [2, 0, 3], [3, 6, 1]])
        src, dst = page_delta(active, wanted, 7, 10)
        np.testing.assert_array_equal(src, [9, 17, 20])
        np.testing.assert_array_equal(dst, [12, 20, 21])
        np.testing.assert_array_equal(active, [[5, 6, 0], [3, 0, 2], [3, 6, 1]])
        self.assertEqual(len(page_delta(active, wanted, 7, 10)[0]), 0)

    def test_random_replay_does_not_touch_resident_text(self):
        rng = np.random.default_rng(42)
        for batch in (1, 4, 8, 16):
            heads = 8 * batch
            for capacity, k in ((59, 6), (236, 22)):
                stride = k + 13
                bank = np.arange(heads * capacity).reshape(heads, capacity)
                device = np.full((heads, stride), -1)
                active = np.tile(np.arange(k), (heads, 1))
                device[:, :k] = bank[:, :k]
                for _ in range(10):
                    wanted = rng.random((heads, capacity)).argsort()[:, :k]
                    src, dst = page_delta(active, wanted, capacity, stride)
                    self.assertEqual(len(dst), len(np.unique(dst)))
                    device.ravel()[dst] = bank.ravel()[src]
                    np.testing.assert_array_equal(device[:, :k], np.take_along_axis(bank, active, 1))
                    np.testing.assert_array_equal(np.sort(active), np.sort(wanted))
                    self.assertTrue((device[:, k:] == -1).all())

    def test_rejects_bad_dimensions(self):
        for pages, stride in [(1, 3), (3, 1)]:
            with self.assertRaises(ValueError):
                page_delta(np.array([[0, 1]]), np.array([[0, 1]]), pages, stride)
