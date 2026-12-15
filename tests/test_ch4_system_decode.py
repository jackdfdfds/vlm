"""CPU invariants for the fixed-token replay's actual host and device addresses."""
import unittest
from unittest.mock import Mock, patch
from types import SimpleNamespace

import numpy as np

from experiments.ch4.system_decode import due, eos_positions, greedy_tokens, page_delta, trace_hash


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
