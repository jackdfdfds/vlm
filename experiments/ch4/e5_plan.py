"""Generate the E5 scheduling queue. Submit stages only after their upstream checks pass."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED


FIXED = (("F", 4), ("fixed", 1), ("fixed", 2))
CORE = ("F0", "WEIGHT", "Risk", "RiskPacked", "RiskGreedy")
SHAPES = (1, 5, 10, 20, 30)
MODES = ("natural", "32", "64")
STAGES = ("smoke", "first", "hundred", "complete", "resources", "controls", "perf")
BASE = "721b65111c2ec38c1ac975e0b3e91b41d057777b"
MODULES = ("e5_route", "budget_dp", "core_alloc", "floor_policy", "risk_solver", "solver_jit",
           "e5_meter", "e5_online", "e5_worker", "e5_control")


def bundle():
    """Reconstruct the worker off-line, with only the modules used in the GPU run."""
    from experiments.ch4.e5_report import WORKER_SHA
    target = Path("outputs/raw/budget/e5/worker.zip")
    raw = subprocess.check_output(["git", "archive", "--format=zip", BASE, "src/vlm_shelf",
                                   "experiments/ch3/common.py", "configs/frozen_ch3.yaml"])
    with ZipFile(io.BytesIO(raw)) as z:
        parts = {name: z.read(name) for name in z.namelist() if not name.endswith("/")}
    for module in MODULES:
        key = f"experiments/ch4/{module}.py"
        parts[key] = Path(key).read_bytes()
    stamp = {key: hashlib.sha256(blob.replace(b"\r\n", b"\n")).hexdigest()
             for key, blob in parts.items() if key.endswith((".py", ".yaml"))}
    if hashlib.sha256(json.dumps(stamp, sort_keys=True).encode()).hexdigest() != WORKER_SHA:
        raise ValueError("Worker differs from the recorded GPU version")
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".part")
    with ZipFile(tmp, "w") as z:
        for key in sorted(parts):
            z.writestr(ZipInfo(key), parts[key], compress_type=ZIP_DEFLATED)
    tmp.replace(target)
    print(target, WORKER_SHA)


def checks(first, stop):
    return [["check", method, j, 20, i, "natural", 0]
            for i in range(first, stop) for j in (1, 2) for method in ("Risk", "fixed")]


def trials(stage, sizes=SHAPES, modes=MODES, repeats=5):
    if stage == "smoke":
        return [["smoke", method, 1, 5, 0, "natural", 0] for method in ("Risk", "fixed")]
    if stage == "first":
        return checks(0, 1)+[["profile", "Risk", 1, 1, 0, "natural", 0]]
    if stage == "hundred":
        return checks(1, 5)
    if stage == "complete":
        return checks(5, 15)
    if stage == "controls":
        # Independent fixed lanes, never selected using the online results.
        # These complete the same-runtime ID and generation controls for every request.
        return [["check", "fixed", j, 20, i, "natural", 0] for i in range(15) for j in (0, 3)]
    if stage == "resources":
        methods = [*FIXED, ("fixed", 0), ("fixed", 3)]
        methods.extend((m, j) for j in (1, 2) for m in (*CORE, "semantic", "RiskDP"))
        return [[stage, m, j, 20, 0, "natural", 0] for m, j in methods]
    if (stage != "perf" or not set(sizes) <= set(SHAPES) or not set(modes) <= set(MODES)
            or repeats < 5 or not sizes or not modes
            or len(set(sizes)) != len(sizes) or len(set(modes)) != len(modes)):
        raise ValueError("Unexpected benchmark design")
    # Reference-independent runs are shared once. Rotate order and reverse on odd rounds.
    methods = list(FIXED)+[(m, j) for j in (1, 2) for m in CORE]
    extra = [("RiskDP", j) for j in (1, 2)]
    out = [["warm", m, j, 1, 0, "natural", 0] for m, j in methods + extra]
    for mode in modes:
        for size in sizes:
            for rep in range(repeats):
                # Original dictionary DP also runs on the principal layout.
                panel = methods + (extra if size == 20 and mode == "natural" else [])
                offset = (rep*3+size) % len(panel)
                order = panel[offset:] + panel[:offset]
                if rep % 2:
                    order.reverse()
                out.extend([stage, m, j, size, 0, mode, rep] for m, j in order)
    return out


def submit(path, jobs):
    if path.exists() or path.with_suffix(".done").exists():
        raise FileExistsError("Choose a new queue name. Completed batches will be checked and reused.")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(jobs, separators=(",", ":")), encoding="utf8")
    tmp.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=(*STAGES, "stop", "bundle"))
    parser.add_argument("--sizes", nargs="+", type=int, choices=SHAPES, default=SHAPES)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--name", default="", help="Queue order e.g. 01-smoke")
    args = parser.parse_args()
    if args.stage == "bundle":
        bundle()
        raise SystemExit
    if Path(args.name).name != args.name or not args.name:
        parser.error("Use a simple job name")
    task = "stop" if args.stage == "stop" else trials(args.stage, args.sizes, args.modes)
    submit(Path("queue")/(args.name+".json"), task)
