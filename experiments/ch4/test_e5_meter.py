"""Synthetic-only tests for E5 counters, stream spans and Kineto trace matching."""
import gc
import json
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from weakref import ref

from experiments.ch4.e5_meter import Meter, inspect_trace, workspace_bytes


class Tensor:
    def __init__(self, count, device="cuda", dtype_size=2):
        self.count, self.device, self.size = count, SimpleNamespace(type=device), dtype_size

    def numel(self):
        return self.count

    def element_size(self):
        return self.size


class Staging:
    def __init__(self):
        self.slot_busy = [False, True]
        self.num_slots = 2
        self.stage_k_slots = [Tensor(12, "cpu"), Tensor(12, "cpu")]
        self.stage_v_slots = [Tensor(12, "cpu"), Tensor(12, "cpu")]

    def gather_to_device(self, n, copy_stream=None):
        self.wait_slot(1)
        return Tensor(n), Tensor(n)

    def wait_slot(self, slot):
        self.slot_busy[slot] = False


class Shelf:
    def __init__(self):
        self.staging = Staging()
        self.shallow_layers = 1
        self.cpu_shelf_k, self.cpu_shelf_v = {1: None}, {1: None}
        self._active_buf_k, self._active_buf_v = {1: Tensor(16)}, {1: Tensor(16)}
        self.decode_ws = SimpleNamespace(_buf_k=[None, Tensor(33)], _buf_v=[None, Tensor(33)])

    def ingest_image_layer_kv(self, layer_idx):
        if layer_idx == 1:
            n = self.cpu_shelf_k[1].numel() if self.cpu_shelf_k[1] is not None else 0
            self.cpu_shelf_k[1] = Tensor(n+7, "cpu")
            self.cpu_shelf_v[1] = Tensor(n+7, "cpu")

    def _expand_page_indices_to_token_indices_cpu(self, page_indices):
        return None, None, Tensor(page_indices.numel(), "cpu", 8)


class FakeCuda:
    def __init__(self):
        self.synced = 0
        self.streams = []

    def Event(self, enable_timing):
        assert enable_timing
        return SimpleNamespace(record=self.streams.append, elapsed_time=lambda end: .25)

    def current_stream(self, dev):
        return 0

    def synchronize(self, dev):
        self.synced += 1

    def reset_peak_memory_stats(self, dev):
        pass

    def get_device_properties(self, dev):
        return SimpleNamespace(uuid="mock")

    def memory_allocated(self, dev):
        return 100

    def memory_reserved(self, dev):
        return 200

    def max_memory_allocated(self, dev):
        return 150

    def max_memory_reserved(self, dev):
        return 220


def evt(cat, name, t, dur, tid=1234, **args):
    return dict(ph="X", cat=cat, name=name, ts=t, dur=dur, tid=tid, args=args)


class TestMeter(unittest.TestCase):
    def test_request_local_payload_and_workspace_capacity(self):
        a, b = Shelf(), Shelf()
        m = Meter("cuda", detailed=False)
        m.attach(a)
        m.attach(b)
        with self.assertRaises(ValueError):
            m.attach(a)
        a.staging.gather_to_device(2)
        b.staging.gather_to_device(4)
        self.assertEqual((m.h2d(a), m.h2d(b)), (8, 16))
        first = m.h2d(a)
        m.mark_turn(a, 1)
        a.staging.gather_to_device(6)
        a._expand_page_indices_to_token_indices_cpu(Tensor(4, dtype_size=8))
        self.assertEqual(m.h2d(a)-first, 24)
        self.assertEqual(m._transfers["kv_h2d"], dict(bytes=24, calls=2))
        self.assertEqual(m._transfers["history_kv_h2d"], dict(bytes=24, calls=4))
        self.assertEqual(m._transfers["indices_d2h"], dict(bytes=32, calls=1))
        self.assertEqual(workspace_bytes(a), dict(active_capacity_bytes=64, decode_capacity_bytes=132,
                                                  pinned_staging_bytes=96))
        m.detach(a)
        self.assertNotIn("gather_to_device", vars(a.staging))
        with self.assertRaises(ValueError):
            m.h2d(a)
        b.ingest_image_layer_kv(0)
        b.ingest_image_layer_kv(1)
        b.ingest_image_layer_kv(layer_idx=1)
        self.assertEqual(m._transfers["archive_d2h"], dict(bytes=56, calls=4))
        m.detach(b)

    def test_cleanup_and_nonretention(self):
        m = Meter("cuda", detailed=False)
        mem = Shelf()
        mem.ingest_image_layer_kv = None
        with self.assertRaises(ValueError):
            m.attach(mem)
        self.assertNotIn("gather_to_device", vars(mem.staging))
        del mem.ingest_image_layer_kv
        m.attach(mem)
        ref_mem, ref_staging = ref(mem), ref(mem.staging)
        del mem
        gc.collect()
        self.assertIsNone(ref_mem())
        self.assertIsNone(ref_staging())
        with self.assertRaises(RuntimeError):
            m.report()

    def test_fake_cuda_events_deferred_and_memory(self):
        cuda = FakeCuda()
        torch = SimpleNamespace(cuda=cuda, device=lambda dev: SimpleNamespace(type=dev, index=0))
        nvml = SimpleNamespace(nvmlInit=lambda: None, nvmlShutdown=lambda: None,
                               nvmlDeviceGetHandleByUUID=lambda s: s,
                               nvmlDeviceGetMemoryInfo=lambda h: SimpleNamespace(used=12345),
                               nvmlDeviceGetUtilizationRates=lambda h: SimpleNamespace(gpu=80))
        mem = Shelf()
        with patch.dict(sys.modules, {"torch": torch, "pynvml": nvml}):
            with Meter("cuda") as m:
                m.attach(mem)
                mem.ingest_image_layer_kv(1)
                m.mark_turn(mem, 1)
                with m.span("T2"):
                    mem.staging.gather_to_device(16, copy_stream=99)
                with m.span("T5", gpu=False):
                    m.transfer("features_d2h", Tensor(3, dtype_size=4))
                self.assertEqual(cuda.synced, 1)
                self.assertEqual(cuda.streams, [0, 0, 0, 99, 99, 0])
        self.assertNotIn("wait_slot", vars(mem.staging))
        self.assertEqual(cuda.synced, 2)
        r = m.report()
        json.dumps(r, allow_nan=False)
        self.assertEqual(r["stages"]["T10"]["gpu_ms"], .25)
        self.assertIsNone(r["stages"]["slot_wait"]["gpu_ms"])
        self.assertEqual(r["stages"]["slot_wait"]["calls"], 1)
        self.assertEqual(r["transfers"]["features_d2h"]["bytes"], 12)
        self.assertEqual(r["memory"]["peak_reserved_bytes"], 220)
        self.assertEqual(r["memory"]["nvml_peak_bytes"], 12345)
        self.assertEqual(r["memory"]["nvml_util_pct"], 80)

    def test_trace_correlation_with_unrelated_copies_and_overlap(self):
        events = [
            evt("user_annotation", "e5.kv_h2d", 1, 6),
            evt("cuda_runtime", "cudaMemcpyAsync", 2, .1, correlation=9),
            evt("cuda_runtime", "cudaMemcpyAsync", 3, .1, correlation=10),
            evt("cuda_runtime", "cudaMemcpyAsync", 3, .1, tid=17, correlation=11),
            evt("gpu_memcpy", "Memcpy HtoD (Pinned -> Device)", 20, 4, correlation=9, bytes=500),
            evt("gpu_memcpy", "Memcpy HtoD (Pinned -> Device)", 23, 2, correlation=10, bytes=500),
            evt("gpu_memcpy", "Memcpy HtoD", 6, 1, correlation=11, bytes=200),
            evt("kernel", "gemm", 21, 4),
            evt("kernel", "gemm", 22, 5),
            evt("user_annotation", "e5.archive_d2h", 9, 4),
            evt("cuda_driver", "cuMemcpyDtoH", 10, .1, correlation=12),
            evt("gpu_memcpy", "Memcpy DtoH", 11, 1, correlation=12, bytes=300),
        ]
        report = inspect_trace(events[::-1], {"kv_h2d": {"bytes": 1000}, "archive_d2h": {"bytes": 300}})
        r = report["kv_h2d"]
        self.assertEqual(r["status"], "verified")
        self.assertEqual(r["events"], 2)
        self.assertEqual(r["dma_ms"], .005)
        self.assertEqual(r["overlap_kernel_ms"], .004)
        self.assertEqual(r["effective_gbps"], .2)
        self.assertEqual(report["all_h2d_bytes"], 1200)
        self.assertEqual(report["archive_d2h"]["status"], "verified")
        self.assertEqual(report["history_kv_h2d"]["status"], "not_exercised")
        self.assertEqual(inspect_trace(events, {"kv_h2d": {"bytes": 999}})["kv_h2d"]["status"], "mismatch")

    def test_no_unobserved_transfer_as_zero(self):
        r = inspect_trace([], {"kv_h2d": {"bytes": 1024}})["kv_h2d"]
        self.assertEqual(r["status"], "unavailable")
        self.assertIsNone(r["bytes"])
        self.assertIsNone(r["effective_gbps"])


if __name__ == "__main__":
    unittest.main()
