"""Validate and aggregate paired batch replays; never impute an OOM as zero speed."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
import re
from pathlib import Path
from statistics import fmean, median

import numpy as np
from experiments.ch4.phase_policy import SCHEDULES
from experiments.ch4.system_decode import PERIOD, route_plan


METRICS = ("ttft_ms", "tpot_ms", "step_ms_p50", "step_ms_p95", "decode_tok_s",
           "end_to_end_tok_s", "peak_allocated_bytes", "after_prefill_allocated_bytes",
           "process_rss_end_bytes", "refresh_kv_h2d_bytes", "prefill_archive_d2h_bytes",
           "indices_h2d_bytes", "indices_d2h_bytes", "accounted_bytes",
           "refresh_step_mean_ms", "nonrefresh_step_mean_ms")


def step_costs(times, method):
    """Split by actual refresh schedule, including due steps with zero misses."""
    interval = PERIOD[method]
    refresh, other = [], []
    for step, value in enumerate(times, 1):
        if not math.isfinite(value) or value < 0:
            raise ValueError("Nonfinite or negative step time")
        (refresh if interval and step % interval == 0 else other).append(value)
    return len(refresh), fmean(refresh) if refresh else None, fmean(other) if other else None


def validate_refreshes(row):
    """Separate refresh instants, individual group routes and actual KV replacements."""
    method = row["method"]
    plan = route_plan(method, row["steps"])
    events = 0 if method == "F" else 4 + len(plan)
    cap = row.get("cap_quarter", False)
    if cap and row["added_head_group_pages"] > len(plan) * row["batch"] * 8 * max(1, row["k"] // 4):
        raise ValueError("Too many swaps for quarter cap")
    if row.get("route_events", events) != events:
        raise ValueError("Missing or extra group decision")
    trace = row.get("refresh_trace")
    if method in SCHEDULES and (trace is None or "route_events" not in row):
        raise ValueError("Phased replay requires a group refresh trace")
    if trace is not None:
        if not isinstance(trace, list) or len(trace) != len(plan):
            raise ValueError("Incomplete group refresh trace")
        groups, additions = [0]*4, [0]*4
        width = max(1, row["k"] // 4) if cap else row["k"]
        for entry, (step, group) in zip(trace, plan):
            if (not isinstance(entry, list) or len(entry) != 3 or any(type(x) is not int for x in entry)
                    or entry[:2] != [step, group] or not 0 <= entry[2] <= row["batch"] * 8 * width):
                raise ValueError("Incorrect group refresh or exchange count")
            groups[group] += 1
            additions[group] += entry[2]
        if sum(additions) != row["added_head_group_pages"]:
            raise ValueError("Incorrect group refresh total")
        row.update(group_refresh_counts=groups, added_pages_by_group=additions)
    return events


def aggregate(rows, batches, images, methods, repeats):
    trials = defaultdict(dict)
    common = {}
    versions = set()
    stable = {}
    first_prediction = {}
    source_eos = {}
    slices = set()
    for original in rows:
        row = dict(original)
        start, fit_sha = row.get("dev_start", 0), row.get("fit_sha256")
        if (type(start) is not int or start < 0 or start + row["images"] * row["batch"] > 200
                or ("Window" in methods and not re.fullmatch("[0-9a-f]{64}", fit_sha or ""))):
            raise ValueError("Missing or invalid Window fit or Dev offset")
        cap = row.get("cap_quarter", False)
        if type(cap) is not bool:
            raise ValueError("Invalid budget")
        slices.add((start, fit_sha, cap))
        key = row["images"], row["batch"], row["rep"]
        greedy = row["mode"] == "full_greedy_fixed_replay"
        signature = (row["token_sha256"], tuple(row["dev_rows"]))
        if common.setdefault(key[:2], signature) != signature:
            raise ValueError("Input or replay mismatch")
        versions.add(tuple(row[k] for k in ("gpu", "model", "steps", "side", "torch",
                                             "transformers", "mode", "warmup"))
                     + (row.get("warmup_steps", min(2, row["steps"]) if row["warmup"] else 0),
                        row.get("warmup_schedule", "first_trial_only")))
        method = row["method"]
        if method in trials[key] or row["status"] not in ("ok", "oom", "source_oom"):
            raise ValueError("Duplicate or invalid trial")
        trials[key][method] = row
        if row["status"] == "source_oom":
            if not greedy or row["token_sha256"] is not None:
                raise ValueError("Invalid missing replay")
            continue
        if greedy:
            eos = tuple(row["first_eos_positions"])
            if (len(eos) != row["batch"] or any(v is not None and not 1 <= v <= row["steps"] for v in eos)
                    or source_eos.setdefault(key[:2], eos) != eos or not row["token_sha256"]):
                raise ValueError("Inconsistent greedy source or EOS metadata")
        if row["status"] == "oom":
            continue
        if method != "F" and not row["final_cache_verified"]:
            raise ValueError("Final page contents not verified")
        page_bytes = row["added_head_group_pages"] * 16384
        if row["refresh_kv_h2d_bytes"] != page_bytes:
            raise ValueError("Incorrect number of payload bytes")
        if len(row["step_ms"]) != row["steps"]:
            raise ValueError("Incomplete timing series")
        count, refresh, ordinary = step_costs(row["step_ms"], method)
        if row.get("refreshes_per_request", count) != count:
            raise ValueError("Incorrect refresh count")
        validate_refreshes(row)
        row.update(refresh_steps=count, refresh_step_mean_ms=refresh, nonrefresh_step_mean_ms=ordinary)
        if greedy and (not row.get("route_sha256") or "route_events" not in row):
            raise ValueError("Greedy replay requires per-step route verification")
        if greedy and method == "F" and row["predicted_prefix_sha256"] != row["token_sha256"]:
            raise ValueError("Measured Full output diverged from the greedy replay source")
        if "first_token_ids" in row:
            first = (tuple(row["first_token_ids"]), row["prompt_tokens"], row["visual_tokens"])
            if len(first[0]) != row["batch"] or first_prediction.setdefault(key[:2], first) != first:
                raise ValueError("Different prefill predictions or input geometry")
        family = "periodic" if method in ("A20", "D20") else method
        identity = (row["argmax_sha256"], row.get("route_sha256"), row["added_head_group_pages"],
                    row.get("refresh_trace"))
        if (stable.setdefault((*key[:2], family), identity) != identity
                or not row.get("argmax_matches_first", True) or not row.get("route_matches_first", True)):
            raise ValueError(f"Unstable output or page trajectory for {key}, {method}")
        row["accounted_bytes"] = sum(row[k] for k in ("refresh_kv_h2d_bytes",
                                       "prefill_archive_d2h_bytes", "indices_h2d_bytes",
                                       "indices_d2h_bytes"))
    expected = {(m, b, r) for m in images for b in batches for r in range(repeats)}
    if len(versions) != 1 or len(slices) != 1 or set(trials) != expected or any(set(v) != set(methods) for v in trials.values()):
        raise ValueError("Mixed configuration, missing or extra cell")
    summary, paired = [], []
    for m in images:
        for b in batches:
            cells = [trials[m,b,r] for r in range(repeats)]
            missing = sum(t[name]["status"] == "source_oom" for t in cells for name in methods)
            if missing not in (0, repeats * len(methods)):
                raise ValueError("Partial source failure for the same batch")
            for name in methods:
                ok = [t[name] for t in cells if t[name]["status"] == "ok"]
                result = dict(images=m, batch=b, method=name, successes=len(ok),
                              oom=sum(t[name]["status"] == "oom" for t in cells),
                              source_oom=sum(t[name]["status"] == "source_oom" for t in cells))
                result["visual"] = ok[0]["visual_tokens"] if ok else None
                result["refresh_steps_per_trial"] = ok[0]["refresh_steps"] if ok else None
                result["nonrefresh_steps_per_trial"] = ok[0]["steps"]-ok[0]["refresh_steps"] if ok else None
                if set(methods).intersection(SCHEDULES):
                    for key in ("group_refresh_counts", "added_pages_by_group"):
                        result[key] = ok[0].get(key) if ok else None
                result["source_lanes_reaching_eos"] = (sum(v is not None for v in source_eos[m,b])
                                                       if (m,b) in source_eos else None)
                result["route_sha256"] = ok[0].get("route_sha256") if ok else None
                result["argmax_sha256"] = ok[0]["argmax_sha256"] if ok else None
                for key in METRICS:
                    vals = [r[key] for r in ok if r[key] is not None]
                    result[key] = median(vals) if vals else None
                for key in ("ttft_ms", "tpot_ms"):
                    result[key + "_trial_p95"] = (float(np.percentile([r[key] for r in ok], 95))
                                                   if ok else None)
                result["refresh_MiB_per_1k_decode_tokens"] = (
                    result["refresh_kv_h2d_bytes"] * 1000 / (2**20 * b * ok[0]["steps"])
                    if ok else None)
                summary.append(result)
            for ours, ref in (("A20","E"), ("A20","D20"), ("A20","T"), ("A20","F"),
                              ("H5","A20"), ("H5","Mean5"), ("H5","EMA8"), ("H5","E"),
                              ("EMA8","A20"), ("Window","A20"), ("Window","H5"), ("Window","EMA8"),
                              ("Window","Bonus"), ("Even","EMA8"), ("Even","A20"),
                              ("Focus3","Even"), ("Focus3","EMA8"), ("Focus3","A20"),
                              ("Focus3","Focus4"), ("Focus4","Even"), ("Focus4","EMA8"),
                              ("Focus4","A20")):
                if {ours,ref} - set(methods):
                    continue
                matched = [(t[ours],t[ref]) for t in cells if
                           t[ours]["status"] == t[ref]["status"] == "ok"]
                if ref == "D20":
                    for a, d in matched:
                        if any(a[k] != d[k] for k in ("argmax_sha256","accounted_bytes",
                                                      "refresh_kv_h2d_bytes","added_head_group_pages")):
                            raise ValueError("Async and synchronous replay diverged")
                def ratio(key):
                    vals = [a[key]/d[key] for a,d in matched if d[key]]
                    return median(vals) if vals else None
                paired.append(dict(images=m, batch=b, left=ours, right=ref, n=len(matched),
                                   decode_ratio=ratio("decode_tok_s"),
                                   end_to_end_ratio=ratio("end_to_end_tok_s"),
                                   accounted_ratio=ratio("accounted_bytes"),
                                   refresh_ratio=ratio("refresh_kv_h2d_bytes")))
    config = dict(zip(("gpu","model","steps","side","torch","transformers",
                       "mode","warmup","warmup_steps","warmup_schedule"), next(iter(versions))))
    start, fit_sha, cap = next(iter(slices))
    if start or fit_sha:
        config.update(dev_start=start, fit_sha256=fit_sha)
    if cap:
        config["cap_quarter"] = True
    if set(methods).intersection(SCHEDULES):
        config["group_schedule_10_20_30_40"] = {
            name: [list(pair) for pair in SCHEDULES[name]] for name in methods if name in SCHEDULES}
        config["group_index_base"] = 0
        config["ema_observation_interval"] = 5
    return dict(configuration=config,
                notes="Medians over successful trials. Ratios are medians of paired ratios. "
                      "TTFT excludes CPU preprocessing. Step percentiles are within-trial batch steps. "
                      "TTFT/TPOT trial P95 is linearly interpolated over successful batch trials, "
                      "not a request-tail estimate. Traffic rate uses batch size times decode steps. "
                      "Refresh/nonrefresh means are split within each trial before taking medians. "
                      "Each replay has one prefill prediction and steps decode predictions. "
                      "Greedy sources run past EOS. Source OOM means methods were untested. "
                      "Accounted traffic is KV archive, refresh and routing index bytes only.",
                cells=summary, comparisons=paired)


def load_trials(paths, methods):
    """Check provenance before combining runs from separate GPU sessions.

    A complete (images, batch) block belongs to one source file. The benchmark
    uses a prefix of the same ordered Dev split at every batch size. Greedy
    token hashes are compared inside a block only, never across batch shapes.
    """
    rows, sources, seen = [], [], set()
    longest = ()
    layouts = {}
    methods = list(methods)
    if not methods or len(set(methods)) != len(methods):
        raise ValueError("Expected unique replay methods")
    for path in paths:
        raw = path.read_bytes()
        shard = [json.loads(line) for line in raw.decode("utf-8-sig").splitlines()]
        if not shard:
            raise ValueError(f"Empty trial file: {path}")
        blocks = set()
        rotation = defaultdict(list)
        for r in shard:
            images, batch, rep = r["images"], r["batch"], r["rep"]
            block = images, batch
            blocks.add(block)
            dev = tuple(r["dev_rows"])
            size = min(len(dev), len(longest))
            if len(dev) != images*batch or len(set(dev)) != len(dev) or dev[:size] != longest[:size]:
                raise ValueError(f"Different Dev row order or count at {block}")
            if len(dev) > len(longest):
                longest = dev
            if r["status"] != "source_oom":
                rotation[block, rep].append(r["method"])
            if r["status"] != "ok":
                continue
            steps, wall = r["steps"], r["wall_ms"]
            decode = r["tpot_ms"] * steps
            if (not all(math.isfinite(v) and v > 0 for v in (wall, decode, r["ttft_ms"]))
                    or not math.isclose(wall, r["ttft_ms"] + decode)
                    or not math.isclose(r["decode_tok_s"] * decode, 1000 * batch * steps)
                    or not math.isclose(r["end_to_end_tok_s"] * wall, 1000 * batch * (steps+1))):
                raise ValueError(f"Inconsistent measured time or throughput at {block}")
            # This replay uses equal-size squares. A chart has the same page
            # layout for every lane and method, apart from the Full control.
            archive = r["prefill_archive_d2h_bytes"]
            changes = r["added_head_group_pages"]
            k = r["k"]
            if any(type(v) is not int or v < 0 for v in (archive, changes, k)):
                raise ValueError(f"Invalid archive or page count at {block}")
            if r["method"] == "F":
                if archive or changes or k:
                    raise ValueError(f"Unexpected Full offload at {block}")
            else:
                layout = (r["visual_tokens"], k, archive // batch)
                if (not k or not archive or archive % batch or layouts.setdefault(images, layout) != layout
                        or (r["method"] == "T" and changes)):
                    raise ValueError(f"Inconsistent archive or page budget at {block}")
            # One int64 destination per newly admitted page, plus all selected
            # IDs returned to the host for each group and head at each route.
            events = validate_refreshes(dict(r))
            if (r["indices_h2d_bytes"] != 8 * changes
                    or r["indices_d2h_bytes"] != 8 * events * batch * 8 * k):
                raise ValueError(f"Inconsistent routing index bytes at {block}")
        if seen & blocks:
            raise ValueError("A batch block spans multiple files")
        seen.update(blocks)
        for (block, rep), actual in rotation.items():
            offset = rep % len(methods)
            if actual != methods[offset:] + methods[:offset]:
                raise ValueError(f"Unexpected method rotation at {block}, repeat {rep}")
        rows.extend(shard)
        sources.append(dict(sha256=hashlib.sha256(raw).hexdigest(), trials=len(shard),
                            blocks=[dict(images=i, batch=b) for i,b in sorted(blocks)]))
    return rows, sources


def main():
    p=argparse.ArgumentParser()
    p.add_argument("input",type=Path)
    p.add_argument("--additional", type=Path, nargs="+", default=[],
                   help="Disjoint batch shards with the same timing configuration")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--batches",nargs="+",type=int,default=[1,4,8,16])
    p.add_argument("--images",nargs="+",type=int,default=[1,4])
    p.add_argument("--repeats",type=int,default=5)
    p.add_argument("--methods", nargs="+", default=["F","T","E","D20","A20"],
                   help="Method order before rotating, exactly as passed to system_decode")
    a=p.parse_args()
    rows, sources = load_trials([a.input] + a.additional, a.methods)
    report = aggregate(rows, a.batches, a.images, a.methods, a.repeats)
    report["sources"] = sources
    a.out.write_text(json.dumps(report,indent=2, allow_nan=False)+"\n",encoding="utf-8")
    with a.out.with_suffix(".csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(report["cells"][0]))
        writer.writeheader()
        writer.writerows(report["cells"])


if __name__ == "__main__":
    main()
