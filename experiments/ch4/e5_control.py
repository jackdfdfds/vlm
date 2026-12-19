"""Isolated E5 parity control. Never feeds data back into a budget decision."""
from copy import deepcopy
import hashlib
from io import BytesIO
from pathlib import Path

from PIL import Image, __version__
import torch

from experiments.ch3.common import load_qwen_vl_backbone
from experiments.ch4.e5_online import MODEL, PROMPT, blind
from vlm_shelf.baselines import SpatialShelfCh3Policy
from vlm_shelf.config import load_frozen_ch3_config
from vlm_shelf.engine.session_runner import MultiTurnSessionRunner, TurnInput


def sha(x):
    return hashlib.sha256(x.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()[:16]


class Shelf(SpatialShelfCh3Policy):
    def on_turn_start(self, turn_idx, image_pils=None):
        if turn_idx == 1:
            self.config.rho_r = .20
            torch.cuda.synchronize()
        super().on_turn_start(turn_idx, image_pils=image_pils)


def control(runner, cfg, item, image):
    """Stock runner, one decoded token, no yield or instrumentation of routing."""
    policy = Shelf(config=deepcopy(cfg))
    q = item["question"]
    turns = [TurnInput(PROMPT, new_images=[image]), TurnInput(q+item["suffix"], metadata={"raw_question": q})]
    shallow = []
    start = runner._user_start_ids.shape[1]
    count = runner._encode_text(q).shape[1]

    def observe(module, args, output):
        if policy.current_turn_idx == 1 and output.shape[1] > 3:
            shallow.append(output[0, start:start+count].float().mean(0).cpu())

    handle = runner.adapter.lm.layers[2].input_layernorm.register_forward_hook(observe)
    try:
        runner.run_session(policy, turns, max_new_tokens=1)
    finally:
        handle.remove()
    return sha(shallow[0]), sha(policy.memory._group_decisions[0].kv_group_scores[0].float())


def run():
    model, processor = load_qwen_vl_backbone(str(Path(MODEL).resolve()), "cuda", "bfloat16",
                                             128*28**2, 1024*28**2)
    model.eval().requires_grad_(False)
    cfg, _ = load_frozen_ch3_config(Path("configs/frozen_ch3.yaml"), tier="standard")
    runner = MultiTurnSessionRunner(model, processor)
    qs, layouts, images = blind(Path("dev.zip"))
    print("Pillow", __version__, "threads", torch.get_num_threads(), type(processor.image_processor))
    with torch.inference_mode():
        for threads in (torch.get_num_threads(), 1):
            torch.set_num_threads(threads)
            for i in layouts["5"][0][::2]:
                q = qs[i]
                image = Image.open(BytesIO(images[q["image_sha256"]])).convert("RGB")
                print(threads, i, *control(runner, cfg, q, image), flush=True)


if __name__ == "__main__":
    run()
