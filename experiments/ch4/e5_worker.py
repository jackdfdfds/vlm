"""E5 single-worker experiment driver. A completed scheduling batch is one restart unit."""
import gc
import hashlib
import json
from pathlib import Path
from time import sleep, time

from experiments.ch4.e5_online import Engine


def publish(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False, separators=(",", ":")), encoding="utf8")
    tmp.replace(path)


def signature():
    paths = sorted(Path("experiments/ch4").glob("*.py"))+sorted(Path("src/vlm_shelf").rglob("*.py"))
    paths.extend([Path("experiments/ch3/common.py"), Path("configs/frozen_ch3.yaml"), Path('experiments/ch4/e5_worker.py')])
    return {p.as_posix(): hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for p in paths
            if not p.name.startswith("test_")}


def run(root):
    import torch
    engine = Engine(root)
    stamp = signature()
    out = root/"result"
    out.mkdir(exist_ok=True)
    queue = root/"queue"
    queue.mkdir(exist_ok=True)
    # One neutral and one real question through the actual split route before any measurement.
    engine.batch("Risk", 1, 1, series="warmup")
    print("READY", flush=True)
    while True:
        jobs = sorted(queue.glob("*.json"))
        if not jobs:
            sleep(1)
            continue
        path = jobs[0]
        trials = json.loads(path.read_bytes())
        if trials == "stop":
            path.rename(path.with_suffix(".done"))
            break
        for args in trials:
            group, method, j, size, block, mode, rep = args
            if group not in ("smoke", "check", "resources", "perf", "profile", "warm"):
                raise ValueError("Unknown stage")
            folder = out/group
            folder.mkdir(exist_ok=True)
            dst = folder/("-".join(map(str, args[1:]))+".json")
            if dst.exists():
                saved = json.loads(dst.read_bytes())
                if saved["code"] != stamp or saved["trial"] != args or saved["runtime"] != engine.runtime:
                    raise ValueError("Checkpoint belongs to a different experiment")
                continue
            if group != "perf" or rep == 0:
                gc.collect()
                torch.cuda.empty_cache()
            t = time()
            batch = engine.batch(method, j, size, block, mode, rep, group)
            publish(dst, dict(batch, trial=args, code=stamp, jit=engine.warm))
            print(dst.name, len(batch["rows"]), round(time()-t, 3), batch["decision"],
                  batch["meter"]["transfers"]["kv_h2d"], batch["meter"]["profiler"], flush=True)
        path.rename(path.with_suffix(".done"))
        print("DONE", path.stem, flush=True)


if __name__ == "__main__":
    run(Path.cwd())
