"""Synthetic parity probe and worker provenance tests. No actual model or CUDA."""
from hashlib import sha256
import importlib.util
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np

from experiments.ch4 import e5_worker


class Tensor(np.ndarray):
    def float(self):
        return self.astype(np.float32)

    def contiguous(self):
        return np.ascontiguousarray(self).view(Tensor)

    def cpu(self):
        return self

    def numpy(self):
        return np.asarray(self)


class BaseShelf:
    def __init__(self, config):
        self.config = config

    def on_turn_start(self, turn_idx, image_pils=None):
        self.current_turn_idx = turn_idx


def load_control():
    """Isolate imports from Chapter 3 and GPU libraries, including during discovery."""
    fake_torch = NS(cuda=NS(synchronize=Mock()), uint8=np.uint8)
    imports = {
        "torch": fake_torch,
        "experiments.ch3.common": NS(load_qwen_vl_backbone=Mock()),
        "vlm_shelf.baselines": NS(SpatialShelfCh3Policy=BaseShelf),
        "vlm_shelf.config": NS(load_frozen_ch3_config=Mock()),
        "vlm_shelf.engine.session_runner": NS(MultiTurnSessionRunner=Mock(),
                                             TurnInput=lambda text, **kw: NS(text=text, **kw)),
    }
    script = Path(__file__).with_name("e5_control.py")
    spec = importlib.util.spec_from_file_location("e5_control_synthetic", script)
    m = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, imports):
        spec.loader.exec_module(m)
    return m


class ControlTests(unittest.TestCase):
    def test_control_uses_raw_question_only_and_stock_scores(self):
        m = load_control()
        cfg = NS(rho_r=.083)
        item = dict(question="synthetic", suffix=" only.")
        image = object()
        handle = NS(remove=Mock())
        layer = NS(input_layernorm=NS(register_forward_hook=Mock(return_value=handle)))
        values = np.arange(40, dtype=np.float32).reshape(1, 10, 4).view(Tensor)
        scores = np.arange(24, dtype=np.float32).reshape(1, 4, 6).view(Tensor)
        runner = NS(_user_start_ids=NS(shape=(1, 2)), _encode_text=lambda q: NS(shape=(1, 3)),
                    adapter=NS(lm=NS(layers=[None, None, layer])))

        def session(policy, turns, max_new_tokens):
            self.assertEqual(turns[0].new_images, [image])
            self.assertEqual(turns[1].metadata, {"raw_question": item["question"]})
            self.assertEqual(turns[1].text, item["question"]+item["suffix"])
            self.assertEqual(max_new_tokens, 1)
            observe, = layer.input_layernorm.register_forward_hook.call_args.args
            policy.on_turn_start(0)
            self.assertEqual(policy.config.rho_r, .083)
            observe(None, (), values+1)
            policy.on_turn_start(1)
            self.assertEqual(policy.config.rho_r, .20)
            observe(None, (), values)
            observe(None, (), values[:, :1])
            policy.memory = NS(_group_decisions={0: NS(kv_group_scores=scores)})

        runner.run_session = session
        shallow, first = m.control(runner, cfg, item, image)
        self.assertEqual(shallow, sha256(values[0, 2:5].mean(0).tobytes()).hexdigest()[:16])
        self.assertEqual(first, sha256(scores[0].tobytes()).hexdigest()[:16])
        m.torch.cuda.synchronize.assert_called_once_with()
        handle.remove.assert_called_once_with()
        self.assertEqual(cfg.rho_r, .083)

    def test_control_exception_removes_observer(self):
        m = load_control()
        handle = NS(remove=Mock())
        layer = NS(input_layernorm=NS(register_forward_hook=Mock(return_value=handle)))
        runner = NS(_user_start_ids=NS(shape=(1, 2)), _encode_text=lambda q: NS(shape=(1, 3)),
                    adapter=NS(lm=NS(layers=[None, None, layer])),
                    run_session=Mock(side_effect=ValueError("broken")))
        with self.assertRaisesRegex(ValueError, "broken"):
            m.control(runner, NS(rho_r=.083), dict(question="q", suffix="."), None)
        handle.remove.assert_called_once_with()

    def test_worker_signature_retains_relative_path_identity(self):
        files = ["src/vlm_shelf/__init__.py", "src/vlm_shelf/engine/__init__.py",
                 "experiments/ch4/e5_worker.py", "experiments/ch4/e5_online.py",
                 "experiments/ch3/common.py", "configs/frozen_ch3.yaml", "experiments/ch4/test_ignore.py"]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i, filename in enumerate(files):
                path = root/filename
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(f"item {i}\r\n".encode())

            def under_tmp(path):
                if Path(path).is_absolute():
                    raise AssertionError("Expected only worker-relative inputs")
                return root/path

            with patch.object(e5_worker, "Path", side_effect=under_tmp):
                first = e5_worker.signature()
                self.assertEqual(first, {(root/name).as_posix(): sha256(f"item {i}\n".encode()).hexdigest()
                                         for i, name in enumerate(files[:-1])})
                (root/files[1]).write_bytes(b"changed\n")
                second = e5_worker.signature()
                self.assertEqual([name for name in first if first[name] != second[name]],
                                 [(root/files[1]).as_posix()])


if __name__ == "__main__":
    unittest.main()
