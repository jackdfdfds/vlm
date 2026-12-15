"""Validate and aggregate paired batch replays; never impute an OOM as zero speed."""
import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import fmean, median

import numpy as np


METRICS = ("ttft_ms", "tpot_ms", "step_ms_p50", "step_ms_p95", "decode_tok_s",
           "end_to_end_tok_s", "peak_allocated_bytes", "after_prefill_allocated_bytes",
           "process_rss_end_bytes", "refresh_kv_h2d_bytes", "prefill_archive_d2h_bytes",
           "indices_h2d_bytes", "indices_d2h_bytes", "accounted_bytes",
           "refresh_step_mean_ms", "nonrefresh_step_mean_ms")


def step_costs(times, method):
    """Split by actual refresh schedule, including due steps with zero misses."""
    interval = {"F": 0, "T": 0, "E": 1, "A20": 20, "D20": 20}[method]
    refresh, other = [], []
    for step, value in enumerate(times, 1):
        if not math.isfinite(value) or value < 0:
            raise ValueError("Nonfinite or negative step time")
        (refresh if interval and step % interval == 0 else other).append(value)
    return len(refresh), fmean(refresh) if refresh else None, fmean(other) if other else None


def aggregate(rows, batches, images, methods, repeats):
    trials = defaultdict(dict)
    common = {}
    versions = set()
    stable = {}
    first_prediction = {}
    source_eos = {}
    for original in rows:
        row = dict(original)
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
        if "route_events" in row and row["route_events"] != (0 if method == "F" else 4 * (1+count)):
            raise ValueError("Missing or extra group decision")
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
        identity = row["argmax_sha256"], row.get("route_sha256"), row["added_head_group_pages"]
        if (stable.setdefault((*key[:2], family), identity) != identity
                or not row.get("argmax_matches_first", True) or not row.get("route_matches_first", True)):
            raise ValueError(f"Unstable output or page trajectory for {key}, {method}")
        row["accounted_bytes"] = sum(row[k] for k in ("refresh_kv_h2d_bytes",
                                       "prefill_archive_d2h_bytes", "indices_h2d_bytes",
                                       "indices_d2h_bytes"))
    expected = {(m, b, r) for m in images for b in batches for r in range(repeats)}
    if len(versions) != 1 or set(trials) != expected or any(set(v) != set(methods) for v in trials.values()):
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
            for ours, ref in (("A20","E"), ("A20","D20"), ("A20","T"), ("A20","F")):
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
    return dict(configuration=dict(zip(("gpu","model","steps","side","torch","transformers",
                                         "mode","warmup","warmup_steps","warmup_schedule"),next(iter(versions)))),
                notes="Medians over successful trials. Ratios are medians of paired ratios. "
                      "TTFT excludes CPU preprocessing. Step percentiles are within-trial batch steps. "
                      "TTFT/TPOT trial P95 is linearly interpolated over successful batch trials, "
                      "not a request-tail estimate. Traffic rate uses batch size times decode steps. "
                      "Refresh/nonrefresh means are split within each trial before taking medians. "
                      "Each replay has one prefill prediction and steps decode predictions. "
                      "Greedy sources run past EOS. Source OOM means methods were untested. "
                      "Accounted traffic is KV archive, refresh and routing index bytes only.",
                cells=summary, comparisons=paired)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("input",type=Path)
    p.add_argument("--additional", type=Path, nargs="+", default=[],
                   help="Disjoint batch shards with the same timing configuration")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--batches",nargs="+",type=int,default=[1,4,8,16])
    p.add_argument("--images",nargs="+",type=int,default=[1,4])
    p.add_argument("--repeats",type=int,default=5)
    p.add_argument("--methods",nargs="+",default=["F","T","E","D20","A20"])
    a=p.parse_args()
    rows = [json.loads(line) for file in [a.input] + a.additional
            for line in file.read_text(encoding="utf-8").splitlines()]
    report = aggregate(rows, a.batches, a.images, a.methods, a.repeats)
    a.out.write_text(json.dumps(report,indent=2, allow_nan=False)+"\n",encoding="utf-8")
    with a.out.with_suffix(".csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(report["cells"][0]))
        writer.writeheader()
        writer.writerows(report["cells"])


if __name__ == "__main__":
    main()
