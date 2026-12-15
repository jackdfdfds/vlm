"""CPU tests: python -B -m unittest discover -s tests -p test_ch4_transport.py"""
import io
import unittest

import numpy as np

from experiments.ch4.transport import (
    GROUPS, HEADS, LAYERS, PAGE_BYTES, Trajectory, intersection, load, schedule,
    stable_slots, summary,
)


def example():
    ids = np.asarray([[1, 2, 3], [3, 2, 4], [4, 3, 2], [7, 6, 5]], dtype=np.int32)
    return Trajectory(np.tile(ids[:, None, None, :], (1, GROUPS, HEADS, 1)), 8).check()


class TestTransport(unittest.TestCase):
    def test_slot_stability(self):
        old = np.array([6, 8, 4])
        np.testing.assert_array_equal(stable_slots(old, np.array([4, 5, 8])), [5, 8, 4])
        np.testing.assert_array_equal(stable_slots(old, old[::-1]), old)

    def test_byte_accounting(self):
        p = schedule([example()])
        self.assertEqual(PAGE_BYTES, 2048)
        one_per_head = GROUPS * LAYERS * HEADS * PAGE_BYTES
        self.assertEqual(p.payload("P"), 9 * one_per_head)
        self.assertEqual(p.payload("D"), 4 * one_per_head)
        self.assertEqual(p.payload("D"), p.payload("A"))
        self.assertEqual(p.payload("R"), p.payload("A"))
        # Swapping page ranks without changing the set triggers no DMA.
        for g, src, dst, _ in list(p.transfers("A"))[GROUPS:2*GROUPS]:
            self.assertEqual(len(src), 0)
            self.assertEqual(len(dst), 0)

    def test_replica_isolation_and_replay(self):
        t = example()
        p = schedule([t] * 8, 7, 25)
        self.assertEqual(len(p.states), 7)
        self.assertEqual(p.bank_rows, 8 * HEADS * t.capacity)
        for i, state in enumerate(p.states):
            # Each batch lane owns a disjoint address range. Two due lanes
            # advance one checkpoint at a time in round-robin order.
            for b, lane in enumerate(np.split(state, 8, axis=1)):
                by_head = lane.reshape(GROUPS, HEADS, -1)
                local = by_head - (np.arange(HEADS)[None, :, None] + b * HEADS) * t.capacity
                ck = i // 4 + int(b // 2 <= i % 4)
                np.testing.assert_array_equal(np.sort(local), np.sort(t.pages[ck]))
        for name in "PDAR":
            resident = p.initial.copy()
            for group, source, dest, expected in p.transfers(name):
                resident[group, dest] = source
                np.testing.assert_array_equal(resident[group], expected)
        non_due = 7 * 6 * 3 * HEADS * GROUPS * LAYERS * PAGE_BYTES
        self.assertEqual(p.payload("R") - p.payload("A"), non_due)

    def test_invalid(self):
        for args in [([example()], 2, 25), ([example()], -1, 100), ([], 0, 100)]:
            with self.assertRaises(ValueError):
                schedule(*args)
        for val in (1, -1, 8):
            bad = example()
            bad.pages[0, 0, 0, 1] = val
            with self.assertRaises(ValueError):
                bad.check()

    def test_overlap_and_totals(self):
        self.assertEqual(intersection([(0, 2), (4, 9)], [(1, 5), (6, 8)]), 4)
        self.assertEqual(intersection([], [(1, 3)]), 0)
        methods = {name: dict(median=dict(h2d_bytes=n, exposed_wait_ms=w, wall_ms=t))
                   for name, n, w, t in (("P", 10, 1, 4), ("D", 8, 0, 2), ("A", 8, 0, 1))}
        totals = summary([dict(batch=1, methods=methods), dict(batch=8, methods={})])
        self.assertAlmostEqual(totals["payload_reduction"], .2)
        self.assertIsNone(totals["wait_reduction"])
        self.assertEqual(totals["wall_reduction"], .5)

    def test_page_only_pack(self):
        # In-memory NPZ verifies that page IDs alone are sufficient.
        from pathlib import Path
        from unittest.mock import patch
        from experiments.ch4.transport import pack

        class Buffer(io.BytesIO):
            def __exit__(self, *exc):
                pass
        blob = Buffer()
        with patch.object(Path, "open", return_value=blob):
            pack([example()], Path("pages.npz"))
        blob.seek(0)
        with np.load(blob) as a:
            self.assertEqual(set(a.files), {"capacities", "pages0"})
        blob.seek(0)
        with patch.object(Path, "is_dir", return_value=False), patch(
            "experiments.ch4.transport.np.load", return_value=np.load(blob)
        ):
            loaded = load(Path("pages.npz"))
        np.testing.assert_array_equal(loaded[0].pages, example().pages)
