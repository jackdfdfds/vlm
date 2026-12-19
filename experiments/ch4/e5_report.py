"""Local E5 audit and aggregate report. No new inference or policy fitting.

Run after collecting verified batch journals into outputs/raw/budget/e5/result.
References and prior outputs stay local. By default write a private preview,
including explicit denominators for incomplete campaigns. --publish exports only
aggregate measurements; neither raw request IDs nor decoded content are emitted.
"""
import argparse
from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path
import re

import numpy as np
from threadpoolctl import threadpool_limits

from experiments.ch4 import e5_evidence as ev, e5_online, e5_plan, e5_route, robust_report as rr
from experiments.ch4 import robust_replay as r
from experiments.ch4.budget_report import _unique
from experiments.ch4.budget_pilot import atomic_json


WORKER_SHA = "848c24370c897f8d6da95f51fd4dfb53cbcbd6bfe30a7b2080291231802d4a0e"
SERIES = ("smoke", "check", "resources", "perf", "profile")
MODE = ("natural", "32", "64")
ROW = ("k", "pcie_bytes", "history_h2d", "kv_bytes", "shallow_bytes", "anchor_bytes",
       "directory_bytes", "active_bytes", "archive_bytes", "ttft_ms", "e2e_ms", "service_ttft_ms",
       "service_e2e_ms", "query_ttft_ms", "query_e2e_ms", "tpot_ms", "history_ms", "generated",
       "wait_ms", "prefill_count", "image_count")
TEMP = ("active_capacity_bytes", "decode_capacity_bytes", "pinned_staging_bytes")
MEM = ("start_allocated_bytes", "start_reserved_bytes", "end_allocated_bytes", "end_reserved_bytes",
       "peak_allocated_bytes", "peak_reserved_bytes", "nvml_start_bytes", "nvml_peak_bytes",
       "nvml_samples", "nvml_util_pct", "nvml_period_ms")
DMA = ("kv_h2d", "history_kv_h2d", "archive_d2h", "features_d2h", "indices_d2h", "history_indices_d2h")
STAGES = ("history", "history_T10", "archive", "history_slot_wait", "history_indices",
          "T2", "T3", "pool", "T4", "T5", "T8", "T9", "T10", "T11", "semantic_pool",
          "indices", "slot_wait", "later_score")
PLAN = dict(
    engine="Chapter 3 archive 721b651. E5 worker code verified by the first formal journal signature. "
           "Plan and report are local only. Warm-up runs are excluded.",
    speed="Risk minus fixed per paired repeat. Times in ms, shorter is faster. TTFT and E2E are "
          "request means; TPOT weighted by decode steps. Throughput = 100*(sum fixed wall / sum Risk wall - 1) percent. "
          "One repeated input block, no inference about population variation.",
    input="Frozen original development set only. CPU grade after generation. S1 seed 42. "
          "Cohort counts are unique requests within each panel. Repeats are timings, not new questions.",
    evidence="audit = original saved records. Score, directory, probability and value errors are maximum "
             "absolute deviations. Generation is compared to the original at the executed lane. "
             "offline_correct uses the original assigned lane. ids_topk checks group 0 membership, "
             "not exact recorded IDs. Historical IDs were unavailable. same_input_match re-solves "
             "the captured live values using the reference solver, or original greedy for RiskGreedy.",
    control="same_machine = independent replay from these runs' stock fixed-reference first-group "
            "scores, verified image geometry and frozen model. Count all four groups of ordered page "
            "IDs only when the same request at the same K was measured. Missing panels give null.",
    comparison="Matched check runs only. Percentile 95% paired bootstrap (5000 draws) on images "
               "within source or complete scheduling batches. Reported at fixed routes, exploratory, "
               "no non-inferiority margin. Savings are ratios of summed costs. Positive means saved.",
    attribution="Only for natural GPU batches with all four stock controls. Cross original and "
                "current lanes with original and current fixed-tier answers after online inference. "
                "Counts sum over matched requests. online_equal checks actual online correctness "
                "against that of the stock lane. No labels or saved assignments supplied to the GPU.",
    timing="Milliseconds. GPU batch 1. All decoded inputs available together. Request times include "
           "the image turn, except query_*; service_* removes other requests' execution and waiting. "
           "Batch wall rates include both turns and capture, output tokens count the answer incl. EOS. "
           "TPOT excludes first/only tokens. Stage values are per-batch totals of inclusive spans. "
           "Concurrent CPU and GPU spans overlap, and stages nest; do not add. T1 artificial batching "
           "delay, T6/T7 predict/solve, T8 lane materialization. Performance only in perf panels.",
    memory="Bytes. KV includes shallow, anchors, recalled KV and directory for routed methods. "
           "active_capacity overlaps active_bytes. waiting_bytes includes suspended requests. "
           "PyTorch peaks are batch-local; NVML peaks are sampled and may miss brief excursions. "
           "Refill = query K/V H2D only. first-turn traffic separate. Profiler verification is sampled.")


def stats(values):
    vals = [v for v in values if v is not None]
    if not vals:
        return None
    v = np.asarray(vals)
    if v.ndim != 1 or v.dtype.kind not in "iuf" or not np.isfinite(v).all():
        raise ValueError("Measurement must be a finite number")
    return dict(n=len(v), mean=float(v.mean()), p50=float(np.median(v)),
                p95=float(np.percentile(v, 95)), max=float(v.max()))


def summary(rows):
    """Whitelist internal comparison fields. Preserve each indicator's denominator."""
    if not rows:
        return None
    keys = set().union(*(row.keys() for row in rows))
    out = {"n": len(rows)}
    for key in sorted(keys):
        items = [v[key] for v in rows if key in v]
        if key.endswith(("_match", "_topk")) or key in (
                "ties", "correct", "fixed_correct", "same_lane_correct", "offline_correct", "truncated"):
            out[key] = int(sum(items))
            out[key+"_n"] = len(items)
        elif key.endswith("_error"):
            out[key] = max(items)
            out[key+"_zero"] = sum(x == 0 for x in items)
            out[key+"_stats"] = stats(items)
    return out


@lru_cache(maxsize=1)
def model():
    from experiments.ch4 import risk_replay
    a, sig = r.artifact(risk_replay.WEIGHTS)
    if sig != e5_route.TRAINING:
        raise ValueError("Frozen coefficients changed")
    return a


def control(batch, stock, source):
    """Offline replay after observation, with no access to the decision code's pending state."""
    from experiments.ch4 import risk_policy
    from experiments.ch4.instruct_report import directory_stats
    j, method, rows = batch["j"], batch["method"], batch["rows"]
    reference = stock.get(j)
    if not reference or method not in ev.RISK:
        return []
    ids = np.array([x["index"] for x in rows])
    if any([x["index"] for x in baseline["rows"]] != ids.tolist()
           or not baseline.get("stock_routing") or baseline["method"] != "fixed"
           for baseline in stock.values()):
        raise ValueError("Invalid same-runtime reference")
    k, kv = (source["data"][key][ids] for key in ("k", "kv"))
    scores = [np.asarray(x["scores"], dtype=np.float32) for x in reference["rows"]]
    desc = np.stack([directory_stats(x, ks) for x, ks in zip(scores, k, strict=True)])
    length, colour = source["x"]["length"][ids], source["x"]["colour"][ids]
    a = model()
    z = np.column_stack((length @ a["length_w"]+a["length_b"], colour >= .5,
                         desc @ a["directory_w"]+a["directory_b"]))
    prob = risk_policy.eval_lr(a, "change"+str(j), z, 8)
    value = risk_policy.utility(prob, 1, j)[0]
    routes = ev.route(k, kv, method, value, j, None, batch["offset"])
    result = []
    for i, row in enumerate(rows):
        fixed = reference["rows"][i]
        diag = dict(lane_match=int(routes[i]) == row["lane"],
                    k_match=row["k"] == k[i, routes[i]],
                    history_match=row["history"] == fixed["history"],
                    costs_match=row["costs"] == fixed["costs"] == k[i].tolist(),
                    geometry_match=all(row[f] == fixed[f] for f in ("visual", "pages", "anchors")),
                    ids_topk=ev.topk(row["ids"], scores[i], row["k"])[0])
        for name, expected in (("scores", scores[i]), ("directory", desc[i]), ("length", length[i, 0]),
                               ("colour", colour[i]), ("win", prob[i, :4]), ("loss", prob[i, 4:]),
                               ("value", value[i])):
            diag[name+"_error"] = ev.error(row[name], expected)
        if len(stock) > 1:
            diag["fixed_scores_error"] = max(ev.error(b["rows"][i]["scores"], scores[i]) for b in stock.values())
        controls = [b["rows"][i] for b in stock.values() if b["rows"][i]["k"] == row["k"]]
        if controls:
            for key in ("ids", "tokens", "prediction", "pcie_bytes", "kv_bytes"):
                diag[key+"_match"] = all(row[key] == item[key] for item in controls)
        result.append(diag)
    return result


def _check_runtime(runtime):
    expected = dict(model=e5_online.MODEL, revision=e5_online.REVISION, weights=e5_route.RELEASE,
                    blind=e5_online.PACK, torch="2.14.1+cu130", transformers="5.27.1")
    if any(runtime.get(k) != v for k, v in expected.items()):
        raise ValueError("Unexpected runtime, image package or model")
    if (not re.fullmatch(r"[0-9.]+", runtime["numpy"]) or
            not re.fullmatch(r"(NVIDIA|Tesla) [\w -]+", runtime["gpu"])):
        raise ValueError("Invalid runtime identifiers")
    return dict(expected, gpu=runtime["gpu"], numpy=runtime["numpy"])


def verify(batch, jobs):
    group, method, j, size, block, mode, rep = batch["trial"]
    if (group not in SERIES or mode not in MODE or size not in ev.SIZES
            or method not in (*e5_route.METHODS, "F")
            or j not in ((4,) if method == "F" else range(4) if method == "fixed" else (1, 2))
            or any(type(v) is not int or v < 0 for v in (block, rep, size, j))
            or batch["gpu_batch"] != 1 or batch["wall_ms"] <= 0
            or [batch[k] for k in ("series", "method", "j", "size", "block", "mode", "repeat")] != batch["trial"]):
        raise ValueError("Wrong batch identity")
    turns = batch["rows"]
    batches = jobs[str(size)]
    if (block >= len(batches) or batches[block] != [q["index"] for q in turns]
            or batch["offset"] != sum(map(len, batches[:block]))):
        raise ValueError("Unregistered workload or wrong question order")
    for q in turns:
        if (q["prefill_count"] != 2 or q["image_count"] != 1 or q["generated"] < 1
                or (q["generated"] == 1) != (q["tpot_ms"] is None)
                or (q["tpot_ms"] is not None and q["tpot_ms"] <= 0)
                or mode != "natural" and q["generated"] != int(mode)
                or mode == "natural" and q["generated"] != min(len(q["tokens"])+1, 64)):
            raise ValueError("Extra prefill, repeated image or wrong output length")
        if method == "F":
            if q["pcie_bytes"] or q["history_h2d"] or q["kv_bytes"] != q["visual"]*28*2048:
                raise ValueError("Resident cache unexpectedly transferred or changed")
        elif (q["pcie_bytes"] != q["active_bytes"]
              or q["kv_bytes"] != sum(q[f+"_bytes"] for f in ("shallow", "anchor", "active", "directory"))):
            raise ValueError("Logical KV and physically used bytes disagree")
    for name, key in (("kv_h2d", "pcie_bytes"), ("history_kv_h2d", "history_h2d"),
                      ("archive_d2h", "archive_bytes")):
        if sum(q[key] for q in turns) != batch["meter"]["transfers"][name]["bytes"]:
            raise ValueError("Transfer ledger mismatch: "+name)


def admission(batch, data):
    """Check actual physical choices for all trials, including forced-length timings."""
    if batch["method"] == "F":
        return
    j, rows = batch["j"], batch["rows"]
    ix = np.array([q["index"] for q in rows])
    k = data["k"][ix]
    kv = data["kv"][ix]
    used = np.array([q["k"] for q in rows])
    mem = np.array([q["kv_bytes"] for q in rows])
    selected = np.array([q["lane"] for q in rows])
    if (selected.dtype.kind not in "iu" or not np.isin(selected, np.arange(4)).all()
            or batch["method"] == "fixed" and not (selected == j).all()
            or not np.array_equal(k, [q["costs"] for q in rows])
            or not np.array_equal(used, k[np.arange(len(k)), selected])
            or not np.array_equal(mem, kv[np.arange(len(k)), selected])
            or used.sum() != k[:, j].sum() or used.max() > k[:, j].max() or mem.max() > kv[:, j].max()):
        raise ValueError("Actual page costs or peak constraints disagree with frozen geometry")


def measurements(batches):
    rows = [q for b in batches for q in b["rows"]]
    metrics = {field: stats(q[field] for q in rows) for field in ROW}
    metrics.update({field: stats(q["workspace"][field] for q in rows) for field in TEMP})
    metrics.update({field: stats(b[field] for b in batches)
                    for field in ("weight_bytes", "waiting_bytes", "wall_ms", "batch_wait_ms")})
    metrics.update({field: stats(b["decision"][field] for b in batches)
                    for field in ("predict_ms", "solve_ms", "other_ms")})
    metrics.update({field: stats(b["meter"]["memory"][field] for b in batches) for field in MEM})
    metrics["both_turns_h2d"] = stats(q["pcie_bytes"]+q["history_h2d"] for q in rows)
    transfers = {}
    for key in DMA:
        transfers[key] = {field: stats(b["meter"]["transfers"][key][field] for b in batches)
                          for field in ("calls", "bytes")}
    stages = {}
    for name in STAGES:
        records = [b["meter"]["stages"][name] for b in batches if name in b["meter"]["stages"]]
        if records:
            stages[name] = {key: stats(rec[key] for rec in records) for key in ("calls", "cpu_ms", "gpu_ms")}
    for name, field in (("T1", "batch_wait_ms"), ("T6", "predict_ms"), ("T7", "solve_ms")):
        stages[name] = dict(cpu_ms=metrics[field], gpu_ms=None)
    seconds = sum(b["wall_ms"] for b in batches)/1000
    tokens = sum(q["generated"] for q in rows)
    steps = tokens-len(rows)
    tpot = sum((q["tpot_ms"] or 0)*(q["generated"]-1) for q in rows)/steps if steps else None
    return dict(metrics=metrics, transfers=transfers, stages=stages,
                requests_s=len(rows)/seconds, tokens_s=tokens/seconds, step_weighted_tpot_ms=tpot,
                fallback_batches=sum(int(b["decision"]["fallback"]) for b in batches))


def profiler(batches):
    out = []
    for b in batches:
        p = b["meter"]["profiler"]
        if p is None:
            continue
        data = {}
        for name in DMA[:3]:
            hit = p[name]
            if hit["status"] not in ("verified", "unavailable", "mismatch", "not_exercised"):
                raise ValueError("Unrecognized trace status")
            fields = ("expected_bytes", "bytes", "events", "dma_ms", "overlap_kernel_ms", "effective_gbps")
            stats(hit[k] for k in fields)
            data[name] = {k: hit[k] for k in (*fields, "status")}
        out.append(data)
    return out


def attribution(batch, measured, stock, audits):
    """Two-by-two quality check. Fixed controls are joined only after inference.

    Independent replay uses current fixed answers for both the historical and
    live assignments. This is a descriptive decomposition, not a new policy.
    """
    if batch["method"] not in ev.RISK or set(stock) != set(range(4)) or not measured:
        return []
    answers = [audits[tuple(stock[j]["trial"])] for j in range(4)]
    if any([x["index"] for x in block] != [x["index"] for x in measured] for block in answers):
        raise ValueError("Cannot compare differently ordered controls")
    rows = []
    for pos, rec in enumerate(measured):
        old = answers[rec["offline_lane"]][pos]
        live = answers[rec["lane"]][pos]
        if old["same_lane_correct"] != rec["offline_correct"] or live["same_lane_correct"] != rec["same_lane_correct"]:
            raise ValueError("Inconsistent original 4-lane outcomes")
        rows.append(dict(historical_policy_historical_answers=rec["offline_correct"],
                         historical_policy_current_answers=old["correct"],
                         current_policy_historical_answers=rec["same_lane_correct"],
                         current_policy_current_answers=live["correct"],
                         online_equal=int(rec["correct"] == live["correct"]),
                         changed_lane=int(rec["lane"] != rec["offline_lane"])))
    return rows


def panel(batches, audits, stock, source):
    group, method, j, size, _, mode, _ = batches[0]["trial"]
    observations = []
    same, cells = [], []
    for batch in batches:
        key = tuple(batch["trial"])
        observations.extend(audits[key])
        matches = stock[group, size, batch["block"], mode, batch["repeat"]]
        if matches:
            same.extend(control(batch, matches, source))
            cells.extend(attribution(batch, audits[key], matches, audits))
    checks, local = summary(observations), summary(same)
    cross = dict(n=len(cells), **{key: sum(x[key] for x in cells) for key in cells[0]}) if cells else None
    if local:
        local.setdefault("ids_match", 0)
        local["ids_n"] = local.get("ids_match_n", 0)
        if cross:
            local.update(correct_match=cross["online_equal"], correct_match_n=cross["n"])
    rows = [q for b in batches for q in b["rows"]]
    repeats = sorted(set(b["repeat"] for b in batches))
    targets = sorted(set(b["block"] for b in batches))
    return dict(series=group, method=method, j=j, size=size, mode=mode,
                gpu_batch=1, repeats=len(repeats), batches=len(batches), n=len(rows),
                unique=len({q["index"] for q in rows}), blocks=len(targets),
                balanced=len(batches) == len(repeats)*len(targets),
                workload=r.fingerprint([(b["repeat"], b["block"], [q["index"] for q in b["rows"]])
                                        for b in sorted(batches, key=lambda x: (x["repeat"], x["block"]))]),
                stock_routing=all(b.get("stock_routing", False) for b in batches),
                accuracy=checks["correct"]/len(rows) if checks else None,
                audit=checks, same_machine=local, attribution=cross, profiler=profiler(batches), **measurements(batches))


def contrast(first, second):
    """(index, image, source, correct, query-H2D, visual KV, both-turn-H2D) by batch."""
    ids = [q[:3] for group in first for q in group]
    if (not ids or ids != [q[:3] for group in second for q in group]
            or len(set(v[0] for v in ids)) != len(ids)
            or list(map(len, first)) != list(map(len, second))):
        raise ValueError("Repeated, missing or unpaired comparison")
    a, b = [np.array([q[3:] for group in item for q in group]) for item in (first, second)]
    values = np.column_stack((a, b, a[:, 0]-b[:, 0]))[None, :, :]
    images, sources = np.array(ids)[:, 1:].T
    caps = np.asarray(list(map(len, first)))[None, :, None]
    observed = values[0].mean(0)
    by_image = rr.repeated_image_draws(images[None], sources[None], values) if len(set(images)) > 1 else None
    by_batch = rr.batch_draws(caps, values) if len(first) > 1 else None

    def change(samples, i):
        return samples[..., 8]*100 if not i else (1-samples[..., i]/samples[..., i+4])*100

    def bounds(draws, i):
        return None if draws is None else np.percentile(change(draws, i), [2.5, 97.5]).tolist()

    out = {}
    keys = ("accuracy_pp", "refill_saving_pct", "visual_saving_pct", "both_turns_saving_pct")
    for i, name in enumerate(keys):
        out[name] = dict(estimate=float(change(observed, i)), image95=bounds(by_image, i),
                         batch95=bounds(by_batch, i))
    detail = {}
    for i, name in enumerate(r.SOURCES):
        take = sources == i
        if take.any():
            detail[name] = dict(n=int(take.sum()), risk=int(a[take, 0].sum()), fixed=int(b[take, 0].sum()),
                                rescued=int((a[take, 0] > b[take, 0]).sum()),
                                harmed=int((a[take, 0] < b[take, 0]).sum()))
    return dict(n=len(ids), images=len(set(images)), batches=len(first), correct=int(a[:, 0].sum()),
                fixed_correct=int(b[:, 0].sum()), sources=detail, **out)


def paired(checks, audits):
    rows = defaultdict(dict)
    for b in checks:
        method, j, block = b["method"], b["j"], b["block"]
        if (b["repeat"] or b["mode"] != "natural" or b["size"] != 20 or j not in (1, 2)
                or method not in ("fixed", "Risk") or (method == "fixed" and not b.get("stock_routing"))):
            continue
        values = audits[tuple(b["trial"])]
        rows[method, j][block] = [
            (a["index"], a["image"], a["source"], a["correct"], q["pcie_bytes"], q["kv_bytes"],
             q["pcie_bytes"]+q["history_h2d"]) for a, q in zip(values, b["rows"], strict=True)]
    out = []
    for j, ref in ((1, 1), (1, 2), (2, 2)):
        risk, fixed = rows["Risk", j], rows["fixed", ref]
        common = sorted(set(risk).intersection(fixed))
        if common:
            out.append(dict(j=j, fixed=ref, **contrast([risk[b] for b in common],
                                                       [fixed[b] for b in common])))
    return out


def speed_pairs(batches):
    """Compare matched trials only. Repeating identical prompts does not enlarge the QA sample."""
    by_run = defaultdict(dict)
    for b in batches:
        if b["series"] == "perf":
            key = b["size"], b["mode"], b["block"]
            by_run[key][b["method"], b["j"], b["repeat"]] = b
    result = []
    for (size, mode, block), pairs in sorted(by_run.items()):
        for j, ref in ((1, 1), (1, 2), (2, 2)):
            reps = sorted(rep for method, lane, rep in pairs
                          if method == "Risk" and lane == j and ("fixed", ref, rep) in pairs)
            if not reps:
                continue
            left = [pairs["Risk", j, rep] for rep in reps]
            right = [pairs["fixed", ref, rep] for rep in reps]
            if any([q["index"] for q in a["rows"]] != [q["index"] for q in b["rows"]]
                   for a, b in zip(left, right, strict=True)):
                raise ValueError("Unpaired trial")
            def trial_values(records):
                trials = {}
                for key in ("ttft_ms", "e2e_ms", "service_ttft_ms", "service_e2e_ms", "wait_ms"):
                    trials[key] = [float(np.mean([q[key] for q in b["rows"]])) for b in records]
                return dict(trials, wall_ms=[b["wall_ms"] for b in records],
                            tpot_ms=[measurements([b])["step_weighted_tpot_ms"] for b in records])
            baseline, current = trial_values(right), trial_values(left)
            summary_by_metric = {}
            for key, x in current.items():
                y = baseline[key]
                changes = [a-b for a, b in zip(x, y, strict=True) if a is not None and b is not None]
                summary_by_metric[key] = dict(difference=stats(changes), faster=sum(v < 0 for v in changes))
            result.append(dict(size=size, mode=mode, block=block, j=j, fixed=ref, repeats=len(reps),
                               requests=len(left[0]["rows"]), steps=summary_by_metric,
                               requests_s_change_pct=100*(sum(baseline["wall_ms"])/sum(current["wall_ms"])-1)))
    return result


def solver_checks(batches):
    """Compare solvers on matched inputs; detailed group IDs exist only for resources."""
    observed = {(b["method"], b["j"]): b["rows"] for b in batches if b["series"] == "resources"}
    result = []
    for j in (1, 2):
        risk = observed.get(("Risk", j))
        if not risk:
            continue
        for name in ("RiskDP", "RiskPacked", "RiskGreedy"):
            other = observed.get((name, j))
            if not other:
                continue
            if [x["index"] for x in risk] != [x["index"] for x in other]:
                raise ValueError("Unpaired solver comparison")
            keys = ("scores", "value", "lane", "k", "ids", "tokens", "pcie_bytes", "kv_bytes")
            matched = {k+"_match": sum(a[k] == b[k] for a, b in zip(risk, other, strict=True))
                       for k in keys}
            result.append(dict(method=name, j=j, n=len(risk), **matched))
    return result


def aggregate(batches, source):
    stock, groups = defaultdict(dict), defaultdict(list)
    seen, audits = set(), {}
    code, runtime, warm = set(), set(), {}
    for b in batches:
        trial = tuple(b["trial"])
        if trial in seen:
            raise ValueError("Duplicate measurement")
        seen.add(trial)
        verify(b, source["jobs"])
        admission(b, source["data"])
        engine = _check_runtime(b["runtime"])
        runtime.add(r.fingerprint(engine))
        code.add(r.fingerprint(b["code"]))
        group, method, j, size, block, mode, rep = trial
        if group in ("check", "smoke") and method == "fixed" and not b.get("stock_routing"):
            raise ValueError("Stock routing required as an independent system comparator")
        if b.get("stock_routing"):
            if method != "fixed" or any("scores" not in row for row in b["rows"]):
                raise ValueError("Missing stock directory")
            stock[group, size, block, mode, rep][j] = b
        groups[group, method, j, size, mode].append(b)
        jit = b["jit"]
        stats([jit["first_ms"], *jit["warm_ms"]])
        warm[r.fingerprint(jit)] = dict(compiled=bool(jit["compiled"]), first_ms=jit["first_ms"],
                                         warm_ms=jit["warm_ms"])
        audits[trial] = (ev.audit(b, complete=group != "perf" and method in ev.RISK)
                         if mode == "natural" else [])
    if len(runtime) != 1 or code != {WORKER_SHA}:
        raise ValueError("Empty results, or ambiguous code or runtime. Never pool incompatible journals.")
    panels = [panel(v, audits, stock, source) for v in groups.values()]
    targets = [tuple(v) for stage in e5_plan.STAGES for v in e5_plan.trials(stage) if v[0] in SERIES]
    coverage = {key: dict(expected=sum(t[0] == key for t in targets),
                          observed=sum(t[0] == key and t in seen for t in targets),
                          extra=sum(t[0] == key and t not in targets for t in seen)) for key in SERIES}
    protocol = dict(PLAN, coverage=coverage, runtime=engine, code_fingerprint=next(iter(code)),
                    analysis={p.name: r.sha(p.read_bytes().replace(b"\r\n", b"\n"))
                              for p in map(Path, (__file__, ev.__file__, rr.__file__, e5_plan.__file__))},
                    seed=ev.SEED, draws=rr.DRAWS, jit=list(warm.values()),
                    completed_batches=len(batches), journals=r.fingerprint(batches))
    return dict(protocol=protocol, panels=panels, speed=speed_pairs(batches),
                resource_solver_vs_compiled=solver_checks(batches),
                paired=paired([b for b in batches if b["series"] == "check"], audits))


def run(publish=False):
    docs = []
    for folder in SERIES:
        for name in sorted((ev.ROOT/"result"/folder).glob("*.json")):
            b = json.loads(name.read_bytes(), object_pairs_hook=_unique)
            if b["series"] != folder or name.stem != "-".join(map(str, b["trial"][1:])):
                raise ValueError("Incorrect checkpoint identity")
            docs.append(b)
    if not docs:
        raise ValueError("No completed E5 journals")
    report = aggregate(docs, ev.baseline())
    report["fingerprint"] = r.fingerprint(report)
    path = (r.OUT/"e5_report.json" if publish else ev.ROOT/"preview.json")
    atomic_json(path, report)
    for row in report["panels"]:
        if row["series"] == "check":
            x, y = row["audit"], row["same_machine"] or {}
            print("check", row["method"], row["j"], row["n"], "correct", x["correct"], "historical",
                  x["lane_match"], "current", y.get("lane_match"), "/", y.get("n"),
                  "same-K ids", y.get("ids_match"), "/", y.get("ids_n"))
    print(path, len(docs), "batches,", len(report["panels"]), "panels", report["fingerprint"])
    return report


if __name__ == "__main__":
    opts = argparse.ArgumentParser(description=__doc__)
    opts.add_argument("--publish", action="store_true", help="Export aggregate data to outputs/ch4_probe")
    with threadpool_limits(limits=1):
        run(opts.parse_args().publish)
