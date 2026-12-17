"""Add matched 7B online overhead to the existing holdout report. Run after score."""
import json
from pathlib import Path

import numpy as np

from experiments.ch4.budget_evaluate import bootstrap
from experiments.ch4.budget_pilot import ROOT, atomic_json, digest
from experiments.ch4.instruct_holdout import OUT
from experiments.ch4.instruct_lock import COUNT, DECISIONS, fingerprint, pilot
from experiments.ch4 import instruct_online as probe
from experiments.ch4.instruct_online_fit import DECISIONS_SHA, OUTPUT, locked

SEAL = "25d8d59d0804b26a251ffb6f9eadbced8d7a9039f162d0054512b275bc4a854b"
HEAD_SHA = "378a02bf279ce7e9c9cfa9904b66415ec636a13c8483ac68e003b5b760dfdb22"


def timings(pairs, source):
    draws = bootstrap(np.asarray(source))
    dynamic, preset = [pair["dynamic"] for pair in pairs], [pair["preset"] for pair in pairs]
    first = np.array([pair["dynamic_first"] for pair in pairs])
    setup = np.array([lane["setup_ms"] for lane in dynamic])
    cleanup = np.array([lane["cleanup_ms"] for lane in dynamic])

    def compare(a, b):
        d = a-b
        return dict(dynamic_mean=float(a.mean()), preset_mean=float(b.mean()), mean_delta=float(d.mean()),
                    median_delta=float(np.median(d)), delta_p95=float(np.percentile(d, 95)),
                    dynamic_first_delta=float(d[first].mean()), preset_first_delta=float(d[~first].mean()),
                    ci_ms=np.percentile(d[draws].mean(1), [2.5, 97.5]).tolist())

    result = dict(setup_mean_ms=float(setup.mean()), cleanup_mean_ms=float(cleanup.mean()))
    for key in ("ttft_ms", "e2e_ms"):
        a, b = (np.array([lane[key] for lane in lanes]) for lanes in (dynamic, preset))
        result[key] = compare(a, b)
        result["inclusive_"+key] = compare(a+setup+(cleanup if key == "e2e_ms" else 0.), b)
    for name, lanes in (("dynamic", dynamic), ("preset", preset)):
        steps = sum(lane["generated_tokens"]-1 for lane in lanes)
        result[name+"_tpot_ms"] = sum(lane["decode_ms"] for lane in lanes)/steps if steps else None
    return result


def report(folder, result):
    if result["evidence"]["decisions"] != SEAL:
        raise ValueError("Unrecognized holdout")
    env = pilot()["evidence"]
    meta = dict(model=probe.MODEL, revision=probe.REVISION, config=probe.CONFIG_SHA, pack=probe.PACK,
                head=digest((folder/OUTPUT).read_bytes()),
                script=digest(Path(probe.__file__).read_bytes().replace(b"\r\n", b"\n")),
                torch=env["pytorch"], transformers=env["transformers"], gpu=env["gpu"])
    with locked(folder/OUTPUT, HEAD_SHA) as data:
        lanes, price, cap = data["expected"], float(data["price"]), int(data["cap"])
    with locked(folder/DECISIONS, DECISIONS_SHA) as archive:
        np.testing.assert_array_equal(result["k"], archive["k"])
    rows = result["records"]
    k = np.array(result["k"])[np.arange(len(rows)), lanes]
    if k.max() > cap:
        raise ValueError("Single-request budget exceeded")
    pairs, hashes, source = [], [], []
    for i in probe.INDICES:
        raw = (folder/"online7b"/f"{i:03d}.json").read_bytes()
        pair = json.loads(raw)
        j = int(lanes[i-COUNT])
        probe.verify(pair, meta, i, j)
        for name in ("preset", "dynamic"):
            lane = pair[name]
            keys = ["ttft_ms", "e2e_ms", "decode_ms"]
            if name == "dynamic":
                keys.extend(("setup_ms", "cleanup_ms"))
            if (any(not np.isfinite(lane[key]) or lane[key] < 0 for key in keys)
                    or lane["e2e_ms"] < lane["ttft_ms"] + lane["decode_ms"]
                    or lane["k"] != k[i-COUNT]):
                raise ValueError(f"Invalid timings or K at {i}")
        orig = json.loads((folder/"instruct7b"/f"{i:03d}.json").read_bytes())["results"][probe.LANES[j]]
        if any(pair["dynamic"][key] != orig[key] for key in probe.MATCH):
            raise ValueError(f"Different token sequence or transfer at {i}")
        pairs.append(pair)
        hashes.append(digest(raw))
        source.append(rows[i-COUNT]["dataset"])
    ids = np.array(probe.INDICES)-COUNT
    y = np.array(result["y"])[np.arange(len(rows)), lanes]
    return dict(scope="Post-hoc single-request feasibility. The locked batch comparison is unchanged.",
                calibration="Development-only price and cap. No batch equality constraint.",
                meta=meta, raw_sha256=fingerprint(hashes), price=price, cap=cap,
                replay_270=dict(correct=int(y.sum()), pages=int(k.sum()), peak=int(k.max()),
                                per_batch=k.reshape(9, 30).sum(1).tolist(), lanes=lanes.tolist()),
                physical_54=dict(indices=probe.INDICES, dynamic_first=sum(x["dynamic_first"] for x in pairs),
                                 pages=int(k[ids].sum()), correct=int(y[ids].sum()),
                                 measurements=[dict(index=x["index"], dynamic_first=x["dynamic_first"],
                                                    **{arm: {key: lane[key] for key in (
                                                        "ttft_ms", "e2e_ms", "generated_tokens", "decode_ms",
                                                        "setup_ms", "cleanup_ms") if key in lane}
                                                       for arm, lane in (("dynamic", x["dynamic"]),
                                                                         ("preset", x["preset"]))})
                                               for x in pairs],
                                 timing=timings(pairs, source),
                                 definition="Second turn. Inclusive adds extra encoding and hook setup, "
                                            "plus teardown for E2E. Delta is online minus identical preselected lane. "
                                            "95% paired image bootstrap within source, 5000 draws. One trial per arm."))


if __name__ == "__main__":
    result = json.loads(OUT.read_bytes())
    result["online"] = report(ROOT/"expansion", result)
    atomic_json(OUT, result)
    print("Online matched timing", result["online"]["physical_54"]["timing"])
