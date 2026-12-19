"""E5. Single-GPU, cooperative cross-request scheduling on the frozen two-turn path.

No answer, stored descriptor, or stored lane is accepted by this worker. Request
continuations run on one thread. A greenlet switch saves the Python stack with
the policy, position tracker, projected QKV and score tensor still live.
"""
from copy import copy, deepcopy
import hashlib
import inspect
import io
import json
from pathlib import Path
from time import perf_counter_ns
from types import FunctionType, MethodType
from zipfile import ZipFile

import numpy as np
from PIL import Image

from experiments.ch4 import e5_route as route
from experiments.ch4.e5_meter import Meter, tensor_bytes, workspace_bytes


MODEL = "Qwen2.5-VL-7B-Instruct"
REVISION = "cc594898137f460bfe9f0759e9844b3ce807cfb5"
PACK = "f8c33cdc2ccf6c63d8985f538fe0adc09da1318984ab15c55f4d0c430018bf5b"
CONFIG = "7672562cb3069411bb80a4eec46105592274488b0c70b5b8088cd2783d8f752b"
PROMPT = "Is there an image in this message? Answer Yes or No."


def ms():
    return perf_counter_ns()/1e6


def isolated(fn, **overrides):
    """Use the frozen function with request-local observers. No global patching."""
    if not set(overrides).issubset(fn.__code__.co_names) or not set(overrides) <= fn.__globals__.keys():
        raise ValueError("Unexpected engine version")
    local = FunctionType(fn.__code__, {**fn.__globals__, **overrides},
                         fn.__name__, fn.__defaults__, fn.__closure__)
    local.__kwdefaults__ = fn.__kwdefaults__
    return local


def blind(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != PACK:
        raise ValueError("Only the pinned development archive is supported")
    with ZipFile(path) as z:
        rows = json.loads(z.read("inputs.json"))
        jobs = json.loads(z.read("layouts.json"))
        if (len(rows) != 300 or any(set(q) != {"question", "suffix", "index", "image_sha256"}
                                   or i != q["index"] for i, q in enumerate(rows))):
            raise ValueError("Bad request schema")
        images = {q["image_sha256"]: z.read(q["image_sha256"]) for q in rows}
    return rows, jobs, images


def resolve(weights, method, j, inputs, offset):
    """Only live per-request inputs are visible here, never IDs or text."""
    k, kv = [np.stack([row[key] for row in inputs]) for key in ("costs", "kv")]
    fields = (("length", "colour", "directory") if method in route.RISK else
              ("early",) if method == "semantic" else ("colour",) if method == "WEIGHT" else ())
    data = {key: np.stack([row[key] for row in inputs]) for key in fields}
    return route.route(weights, method, j, k, kv, offset=offset, **data)


def worker_class():
    import torch
    from vlm_shelf.engine.session_runner import MultiTurnSessionRunner
    # The stock runner resets global peaks per session. Only the batch meter may
    # do that here. The outer scheduler keeps inference_mode on throughout.
    run = isolated(inspect.unwrap(MultiTurnSessionRunner.run_session),
                   reset_peak_memory=lambda device: None)

    class Runner(MultiTurnSessionRunner):
        run_frozen = run

        def _run_text_segment(self, policy, pos_tracker, token_ids, phase, query_mask=None):
            if phase == "query_prefill":
                self.prefills[policy.current_turn_idx] += 1
            return super()._run_text_segment(policy, pos_tracker, token_ids, phase, query_mask)

        def _ingest_image_prefix(self, *args, **kwargs):
            self.images += 1
            return super()._ingest_image_prefix(*args, **kwargs)

        def _greedy_decode(self, policy, pos_tracker, first_token_id, max_new_tokens):
            if not policy.current_turn_idx:
                return [first_token_id], 0.
            self.first = ms()
            if self.mode == "natural":
                out = super()._greedy_decode(policy, pos_tracker, first_token_id, max_new_tokens)
            else:
                # Same argmax, per-token item() and layers. Ignore EOS for fixed work.
                ids = [first_token_id]
                buf = torch.empty((1, 1), device=self.adapter.device, dtype=torch.long)
                for _ in range(int(self.mode)-1):
                    buf.fill_(ids[-1])
                    x = self._run_text_segment(policy, pos_tracker, buf, "decode")
                    logits = self.adapter.compute_logits(x[:, -1:])
                    ids.append(int(logits[0, -1].argmax().item()))
                out = ids, ms()-self.first
            self.last = ms()
            self.generated = len(out[0])
            return out
    return Runner


class Request:
    def __init__(self, engine, meter, method, j, q, image, mode, collect):
        self.engine, self.meter = engine, meter
        self.method, self.j, self.collect = method, j, collect
        self.q, self.image = q, image
        self.runner = copy(engine.runner)
        self.runner.mode, self.runner.prefills, self.runner.images = mode, [0, 0], 0
        self.feature, self.row = {}, dict(index=q["index"])
        self.lane = j if method in ("fixed", "F") else None
        self.pause = self.resume = None
        self.history = self.groups = 0
        self.stage = None
        self.sem_hook = None
        self.stock = False

    def phase(self, name):
        if self.stage is not None:
            self.stage.__exit__(None, None, None)
        self.stage = self.meter.span(name) if name else None
        if self.stage is not None:
            self.stage.__enter__()

    def switch(self):
        from greenlet import getcurrent
        if self.pause is not None or self.lane is not None:
            raise RuntimeError("Repeated decision")
        self.phase(None)
        self.pause = ms()
        self.lane = int(getcurrent().parent.switch(self.feature))
        self.resume = ms()
        self.phase("T11")
        self.policy.config.rho_r = route.RATES[self.lane]

    def semantic(self, module, inputs, output):
        self.sem_hook.remove()
        self.sem_hook = None
        with self.meter.span("semantic_pool"):
            start = self.runner._user_start_ids.shape[1]
            n = len(self.runner.tokenizer.encode(self.q["question"], add_special_tokens=False))
            early = output[0, start:start+n].float().mean(0)
        with self.meter.span("T5"):
            self.feature["early"] = early.cpu().numpy()
            self.meter.transfer("features_d2h", early)
        self.switch()

    def bind_group(self, memory):
        """Tap the existing bound scorer at the boundary just before Top-K."""
        from vlm_shelf.routing.gqa_router import route_gqa_pages, _compute_cross_kv_overlap
        base = type(memory).route_group_at_entry

        def gqa(scores_per_q_head, num_kv_heads, k_pages, gqa_mode):
            self.scoring.__exit__(None, None, None)
            self.scoring = None
            first = self.groups == 0
            if first and self.method in route.RISK:
                if self.policy.current_turn_idx != 1 or num_kv_heads != 4 or gqa_mode != "gqa_per_kv_head":
                    raise ValueError("Unexpected decision boundary")
                with self.meter.span("pool"):
                    # Match the frozen GQA router. Its own reduction still runs
                    # on resume. This additional reduction is included in time.
                    p = self.row["pages"]
                    heads = scores_per_q_head.view(1, 4, -1, p).mean(2)[0].float()
                with self.meter.span("T5"):
                    self.scores = heads.cpu().numpy()
                    self.meter.transfer("features_d2h", heads)
                with self.meter.span("T4", gpu=False):
                    self.feature["directory"] = route.directory_stats(self.scores, self.feature["costs"])
                self.switch()
                # The first group computed its provisional K before knowing the
                # lane. All later entries see config.rho_r set at resume.
                k_pages = int(self.feature["costs"][self.lane])
            if k_pages != self.feature["costs"][self.lane]:
                raise ValueError("Engine and allocator disagree on actual K")
            self.groups += 1
            with self.meter.span("T9"):
                return route_gqa_pages(scores_per_q_head, num_kv_heads, k_pages, gqa_mode)

        def overlap(ids, h, pages, k):
            # K at group 0 can change. The original diagnostic must use actual width.
            return _compute_cross_kv_overlap(ids, h, pages, int(ids.shape[-1]))

        original = isolated(base, route_gqa_pages=gqa, _compute_cross_kv_overlap=overlap)

        def entry(mem, layer_idx, q_tilde, q_pre):
            if mem.entry_to_group_idx[layer_idx] != self.groups:
                raise ValueError("Unexpected group order")
            self.scoring = self.meter.span("T3" if not self.groups else "later_score")
            self.scoring.__enter__()
            result = original(mem, layer_idx, q_tilde, q_pre)
            if self.scoring is not None:
                raise ValueError("Skipped group selection")
            return result

        memory.route_group_at_entry = MethodType(entry, memory)

    def begin_question(self):
        self.phase(None)
        self.question_start = ms()
        self.phase("T2")
        if self.method == "F":
            self.phase("T11")
            return
        mem = self.policy.memory
        self.history = self.meter.h2d(mem)
        self.meter.mark_turn(mem, 1)
        n, a, p = mem.total_visual_tokens, mem.total_anchor_tokens, mem.directories[0].num_pages
        if (mem.shallow_layers != 2 or mem.entry_to_group_idx[2] != 0 or mem.num_kv_heads != 4
                or mem.effective_page_size != 4 or self.policy.config.horiz_continuation_weight):
            raise ValueError("Unexpected frozen geometry")
        self.row.update(visual=n, anchors=a, pages=p)
        with self.meter.span("T4", gpu=False):
            k, kv = route.costs(n, a, p)
            self.feature.update(costs=k, kv=kv)
            if self.method in (*route.RISK, "WEIGHT"):
                self.feature.update(colour=route.colour(self.image), length=float(np.log(n)))
        if not self.stock:
            self.bind_group(mem)
        if self.method == "fixed":
            self.policy.config.rho_r = route.RATES[self.j]
            self.phase("T11")
        elif self.method in ("F0", "WEIGHT"):
            self.switch()
        elif self.method == "semantic":
            layer = self.runner.adapter.lm.layers[2].input_layernorm
            self.sem_hook = layer.register_forward_hook(self.semantic)

    def execute(self):
        from vlm_shelf.engine.session_runner import TurnInput
        from vlm_shelf.baselines import SpatialShelfCh3Policy, FullCachePolicy
        req = self

        class Observed:
            def reset(self, *args, **kwargs):
                super().reset(*args, **kwargs)
                if req.method != "F":
                    req.meter.attach(self.memory)

            def on_turn_start(self, turn_idx, image_pils=None):
                super().on_turn_start(turn_idx, image_pils=image_pils)
                if turn_idx == 1:
                    req.begin_question()

        class Shelf(Observed, SpatialShelfCh3Policy):
            pass

        class Full(Observed, FullCachePolicy):
            pass

        policy = self.policy = Full() if self.method == "F" else Shelf(config=deepcopy(self.engine.cfg))
        turns = [TurnInput(PROMPT, new_images=[self.image]),
                 TurnInput(self.q["question"]+self.q["suffix"], metadata={"raw_question": self.q["question"]})]
        self.start = ms()
        self.phase("history")
        try:
            result = self.runner.run_frozen(policy, turns, max_new_tokens=64)
            self.phase(None)
            self.capture(result)
        finally:
            if self.sem_hook is not None:
                self.sem_hook.remove()
            if self.method != "F" and policy.memory is not None:
                if "route_group_at_entry" in vars(policy.memory):
                    del policy.memory.route_group_at_entry
                self.meter.detach(policy.memory)
            self.policy = None
        return self.row

    def capture(self, result):
        runner, policy, row = self.runner, self.policy, self.row
        if runner.images != 1 or runner.prefills != [1, 1]:
            raise RuntimeError("Image or query replayed")
        first, second = result.turns
        row.update(lane=self.lane, prefill_count=sum(runner.prefills), image_count=runner.images,
                   history=first.generated_token_ids, tokens=second.generated_token_ids,
                   prediction=second.prediction, generated=runner.generated,
                   tpot_ms=(runner.last-runner.first)/(runner.generated-1) if runner.generated > 1 else None)
        stats = policy.get_memory_stats()
        for key, field in (("kv", "live_visual_kv"), ("shallow", "shallow_vis"),
                           ("anchor", "anchor_vis"), ("directory", "gpu_directory"),
                           ("active", "active_routed_vis"), ("archive", "cpu_shelf")):
            row[key+"_bytes"] = int(stats.get(field+"_mb", 0.)*2**20)
        if self.method == "F":
            from vlm_shelf.spatial_paging import select_spatial_anchors
            # Logical comparison geometry only. Full has no physical pages.
            n = policy.total_visual_tokens
            a, rest = select_spatial_anchors(*policy.image_grids[0], rho_a=.08, page_tokens=4)
            row.update(k=len(rest)//4, pages=len(rest)//4, visual=n, anchors=len(a),
                       pcie_bytes=0, history_h2d=0, workspace=dict(
                           active_capacity_bytes=0, pinned_staging_bytes=0,
                           decode_capacity_bytes=sum(tensor_bytes(x) for x in
                                                     policy.decode_ws._buf_k + policy.decode_ws._buf_v)))
            return
        mem = policy.memory
        used = self.meter.h2d(mem)-self.history
        ids = [mem.diagnostics.last_selected_page_tensors[g][0] for g in range(4)]
        k = int(ids[0].shape[-1])
        if self.stock:
            # Independent same-device reference. The stock policy has already
            # chosen all pages and completed the answer before this snapshot.
            self.groups = len(mem._group_decisions)
            row["scores"] = mem._group_decisions[0].kv_group_scores[0].float().cpu().tolist()
        if (self.groups != 4 or any(tuple(x.shape) != (4, k) for x in ids)
                or any(mem._group_decisions[g].nominal_k_pages != k for g in range(4))
                or k != self.feature["costs"][self.lane] or k != second.profile.active_visual_pages
                or used != policy.last_pcie_bytes or used != k*212992
                or row["active_bytes"] != used or row["kv_bytes"] != self.feature["kv"][self.lane]):
            raise ValueError("Physical pages, bytes, or residency disagree with admission")
        row.update(k=k, pcie_bytes=used, history_h2d=self.history, workspace=workspace_bytes(mem),
                   costs=self.feature["costs"].tolist())
        if self.collect:
            row["ids"] = [x.tolist() for x in ids]
            if self.method in route.RISK:
                row["scores"] = self.scores.tolist()
                row["directory"] = self.feature["directory"].tolist()
                row.update(length=self.feature["length"], colour=self.feature["colour"])

    def timings(self, origin, decision_time):
        r = self.runner
        service = self.start
        idle = (self.resume-self.pause-decision_time) if self.pause is not None else 0.
        self.row.update(ttft_ms=r.first-origin, e2e_ms=r.last-origin,
                        service_ttft_ms=r.first-service-idle, service_e2e_ms=r.last-service-idle,
                        wait_ms=service-origin+idle, history_ms=self.question_start-service,
                        query_ttft_ms=r.first-self.question_start,
                        query_e2e_ms=r.last-self.question_start)


def schedule(requests, weights, method, j, offset, meter):
    """Execute independently runnable fixed lanes immediately, or join once at a barrier."""
    from greenlet import greenlet
    started = ms()
    decision = dict(predict_ms=0., solve_ms=0., other_ms=0., fallback=False)
    before = meter.snapshot()["allocated_bytes"]
    waiting = 0
    if method in ("fixed", "F"):
        for req in requests:
            req.execute()
            req.timings(started, 0.)
    else:
        handles = [greenlet(req.execute) for req in requests]
        inputs = [g.switch() for g in handles]
        if any(g.dead for g in handles):
            raise RuntimeError("Expected one pre-selection barrier per request")
        waiting = meter.snapshot()["allocated_bytes"]-before
        begin = ms()
        result = resolve(weights, method, j, inputs, offset)
        with meter.span("T8", gpu=False):
            lanes = result["lanes"].tolist()
            decision.update({k: result[k] for k in decision})
        elapsed = ms()-begin
        for i, (req, g, lane) in enumerate(zip(requests, handles, lanes, strict=True)):
            g.switch(lane)
            if not g.dead:
                raise RuntimeError("A request attempted a second decision")
            req.timings(started, elapsed)
            if req.collect and method in route.RISK:
                for key in ("win", "loss", "value"):
                    req.row[key] = result[key][i].tolist()
    return ms()-started, waiting, decision


class Engine:
    def __init__(self, root):
        import torch
        import transformers
        from experiments.ch3.common import load_qwen_vl_backbone
        from vlm_shelf.config import load_frozen_ch3_config
        torch.set_num_threads(1)
        torch.manual_seed(42)
        config = root/"configs/frozen_ch3.yaml"
        if (hashlib.sha256(config.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != CONFIG
                or transformers.__version__ != "5.27.1" or str(torch.__version__) != "2.14.1+cu130"):
            raise ValueError("Unexpected engine environment")
        self.cfg, _ = load_frozen_ch3_config(config, tier="standard")
        self.weights = route.load(root/"weights.npz")
        self.inputs, self.layouts, self.images = blind(root/"dev.zip")
        self.warm = route.warmup()
        print("Numba", self.warm, flush=True)
        model, processor = load_qwen_vl_backbone(str(root/MODEL), "cuda", "bfloat16", 128*28**2, 1024*28**2)
        model.eval().requires_grad_(False)
        self.runner = worker_class()(model, processor)
        self.weight_bytes = sum(tensor_bytes(p) for p in model.parameters())
        self.device = self.runner.adapter.device
        a = self.runner.adapter
        if a.meta.num_layers != 28 or a.meta.num_kv_heads != 4 or a.dtype != torch.bfloat16:
            raise ValueError("Not the frozen 7B BF16 architecture")
        self.runtime = dict(model=MODEL, revision=REVISION, gpu=torch.cuda.get_device_name(),
                            torch=str(torch.__version__), transformers=transformers.__version__,
                            numpy=np.__version__, weights=route.RELEASE, blind=PACK)
        print(self.runtime, flush=True)

    def batch(self, method, j, size, block=0, mode="natural", repeat=0, series="check"):
        import torch
        if (method not in (*route.METHODS, "F") or mode not in ("natural", "32", "64")
                or j not in ((4,) if method == "F" else range(4) if method == "fixed" else (1, 2))):
            raise ValueError("Invalid trial")
        layout = self.layouts[str(size)]
        offset = sum(map(len, layout[:block]))
        qs = [self.inputs[i] for i in layout[block]]
        images = [Image.open(io.BytesIO(self.images[q["image_sha256"]])).convert("RGB") for q in qs]
        # Inputs are decoded PIL images present simultaneously at the batch boundary.
        # No synthetic arrival process. Host queueing is measured from that boundary.
        with torch.inference_mode(), Meter(self.device, profile=series == "profile",
                                           detailed=series != "perf") as meter:
            requests = [Request(self, meter, method, j, q, image, mode, series != "perf")
                        for q, image in zip(qs, images, strict=True)]
            for req in requests:
                req.stock = method == "fixed" and series in ("check", "smoke")
            wall, waiting, decision = schedule(requests, self.weights, method, j, offset, meter)
        rows = [req.row for req in requests]
        report = meter.report()
        if sum(row["pcie_bytes"] for row in rows) != report["transfers"]["kv_h2d"]["bytes"]:
            raise ValueError("Meter mismatch")
        if mode != "natural" and any(row["generated"] != int(mode) for row in rows):
            raise ValueError("Short fixed-length decode")
        return dict(series=series, method=method, j=j, size=size, mode=mode, repeat=repeat,
                    block=block, offset=offset, rows=rows, decision=decision, meter=report,
                    waiting_bytes=waiting, weight_bytes=self.weight_bytes, wall_ms=wall,
                    stock_routing=method == 'fixed' and series in ('check', 'smoke'),
                    gpu_batch=1, batch_wait_ms=0., runtime=self.runtime)
