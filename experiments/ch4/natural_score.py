"""Score verified natural_v1 shards locally. The CLI reports train only."""
import argparse
from collections import Counter, defaultdict
from decimal import Decimal
from itertools import combinations
import json
import math
from pathlib import Path

import numpy as np

from experiments.ch4.budget_pilot import ROOT, atomic_json, digest
from experiments.ch4.budget_report import (
    NUMBER, _drop_sentence_period, _integer, _unique, consensus, normalized_match,
)
from experiments.ch4.natural_pack import read_shard


BASE = ROOT / "natural_v1"
OUT = Path("outputs/ch4_probe")
MANIFEST_SHA = "c5fd4e58eaa365adf39e67c7be3bc7fd60cc51b93511be4321788d2548e62098"
LABELS = ("R083", "R20", "R30", "R50", "R75", "all_pages", "F")
SOURCES = ("VQAv2", "ChartQA", "TextVQA", "DocVQA", "TabMWP")
METRICS = ("k", "generated_tokens", "pcie_bytes", "live_visual_kv_mb", "gpu_directory_mb",
           "ttft_ms", "decode_ms", "e2e_ms")
PAIRS = (("R083", "R30"), ("R20", "R50"), ("R20", "all_pages"), ("R50", "all_pages"))


def clean(s):
    return _drop_sentence_period(" ".join(s.casefold().split()))


def similarity(x, y):
    """ANLS per acceptable reference. Normalized edit distance must be below 0.5."""
    if not x or not y:
        return 0.
    cost = list(range(len(y)+1))
    for i, a in enumerate(x, 1):
        row = [i]
        for j, b in enumerate(y, 1):
            row.append(min(row[-1]+1, cost[j]+1, cost[j-1]+int(a != b)))
        cost = row
    value = 1-cost[-1]/max(len(x), len(y))
    return value if value > .5 else 0.


def number(s):
    match = NUMBER.fullmatch(s.replace("−", "-").replace(r"\%", "%"))
    if match:
        return Decimal(match[1].replace(",", "")) / (100 if match[2] else 1)


def grade(prediction, truncated, ref):
    """Return strict whole-response correctness and a within-source sensitivity score."""
    ds = ref["dataset"]
    pred = "" if truncated else clean(prediction)
    gold = clean(ref["reference"])
    if not pred:
        return False, 0.
    if ds == "DocVQA":
        answers = {clean(x) for x in ref["answers"]}
        return pred in answers, max(similarity(pred, x) for x in answers)
    if ds == "TabMWP" and ref.get("unit") == "$":
        pred = pred.removeprefix("$").strip()
    form = "numeric_or_year" if ds == "TabMWP" else ref.get("answer_form", "short_text")
    strict = normalized_match(pred, gold, form)
    if ds in ("VQAv2", "TextVQA"):
        return strict, consensus(pred, ref["answers"])
    if ds == "ChartQA":
        a, b = number(pred), number(gold)
        if a is not None and b is not None:
            return strict, float(abs(a-b) <= abs(b)*Decimal(".05"))
    return strict, float(strict)


def lane_result(lane, ref, full):
    if (lane.get("error") or not isinstance(lane["prediction"], str)
            or type(lane["truncated"]) is not bool
            or any(type(lane[k]) not in (int, float) or not math.isfinite(lane[k])
                   or lane[k] < 0 for k in METRICS)
            or not _integer(lane["generated_tokens"], 1) or not _integer(lane["pcie_bytes"])
            or not _integer(lane["k"], 1)):
        raise ValueError("Malformed natural-question measurement")
    strict, alt = grade(lane["prediction"], lane["truncated"], ref)
    # Post-hoc diagnostic only. Do not turn explanatory text into positive training labels.
    top = strict
    if ref["dataset"] == "TabMWP" and lane["prediction"].strip():
        top, _ = grade(lane["prediction"].strip().splitlines()[0], lane["truncated"], ref)
    return dict(correct=int(strict), table_first_line=int(top), sensitivity=alt, truncated=lane["truncated"],
                empty=not lane["prediction"].strip(), differs_from_full=lane["tokens"] != full["tokens"],
                **{k: lane[k] for k in METRICS})


def verify_cost(raw):
    """BF16, 4 KV heads, width 128, K and V. Count the shared directory exactly once."""
    n, a = raw["visual"], raw["anchors"]
    if not _integer(n, 1) or not _integer(a) or n != a+4*raw["pages"]:
        raise ValueError("Unexpected visual token count")
    directory = raw["results"]["R20"]["gpu_directory_mb"]
    for label, lane in raw["results"].items():
        k = lane["k"]
        expected_dir = 0 if label == "F" else directory
        transfer = 0 if label == "F" else 26*4*k*2048
        expected_kv = (2*n+26*(a+4*k))*2048/2**20+expected_dir
        if (lane["live_visual_kv_mb"] != expected_kv or lane["gpu_directory_mb"] != expected_dir
                or lane["pcie_bytes"] != transfer):
            raise ValueError("Inconsistent visual KV, directory or PCIe accounting")


def manifest():
    summary = (OUT/"natural_v1.json").read_bytes().replace(b"\r\n", b"\n")
    if digest(summary) != MANIFEST_SHA:
        raise ValueError("Unrecognized natural_v1 manifest")
    return json.loads(summary, object_pairs_hook=_unique)


def references(split, base=BASE):
    if split not in ("train", "dev"):
        raise ValueError("Only train and dev are in scope")
    refs_blob = (base/f"local/{split}.jsonl").read_bytes()
    if digest(refs_blob) != manifest()["splits"][split]["references_sha256"]:
        raise ValueError(f"Changed {split} answers")
    return [json.loads(line, object_pairs_hook=_unique) for line in refs_blob.splitlines()]


def load(shards, base=BASE, *, split="train", annotate=None):
    """The optional annotator sees only the verified local response/reference pair."""
    from experiments.ch4 import natural_probe as probe
    from experiments.ch4.pair_probe import read_features
    limit = {"train": 6, "dev": 3}.get(split, 0)
    if tuple(probe.LABELS) != LABELS or not shards or list(shards) != sorted(set(shards)) or any(
            not _integer(s, 1) or s > limit for s in shards):
        raise ValueError("Expected increasing unique train or dev shard numbers in range")
    bundle = manifest()
    refs = references(split, base)
    records, evidence, images = [], {}, {}
    runtime = None
    for s in shards:
        key = f"{split}-{s:02d}"
        path = f"upload/{split}/{key}.zip"
        sha, = [item["sha256"] for item in bundle["shards"] if item["path"] == path]
        questions = read_shard(base/path, sha)
        folder = base/"run"/key
        for ext in ("json", "npz"):
            if {p.name for p in folder.glob(f"*.{ext}")} != {f"{i:03d}.{ext}" for i in range(100)}:
                raise ValueError(f"Missing or extra {ext} checkpoints for {key}")
        selected = [r for r in refs if r["shard"] == s]
        if Counter(r["dataset"] for r in selected) != {src: 20 for src in SOURCES}:
            raise ValueError(f"Unbalanced {split} shard")
        hashes = []
        for q, ref in zip(questions, selected, strict=True):
            i = q["index"]
            if (ref["split"] != split or ref["official_split"] != "train"
                    or ref["uid"] != f"{key}-{i:03d}" or any(ref[k] != v for k, v in q.items())):
                raise ValueError("Selected answer belongs to another question")
            source = folder/f"{i:03d}.json"
            blob = source.read_bytes()
            raw = json.loads(blob, object_pairs_hook=_unique)
            if runtime is None:
                runtime = {k: raw[k] for k in ("gpu", "pytorch", "transformers")}
            probe.check(raw, q, dict(probe.static_meta(sha), **runtime))
            feature = source.with_suffix(".npz")
            read_features(feature, blob, raw)
            hashes.append([digest(blob), digest(feature.read_bytes())])
            lanes = raw["results"]
            outcomes = {l: lane_result(lanes[l], ref, lanes["F"]) for l in LABELS}
            verify_cost(raw)
            image = images.setdefault(q["image_sha256"], len(images))
            records.append(dict(image=image, dataset=ref["dataset"], task=ref["type"],
                                first_no=clean(lanes["F"]["first_reply"]) == "no",
                                visual=raw["visual"], results=outcomes))
            if annotate is not None:
                annotate(records[-1], raw, ref)
        evidence[key] = dict(pack_sha256=sha, runs_sha256=digest(json.dumps(hashes).encode()))
    if len(images) != 60*len(shards):
        raise ValueError("Duplicate images across shards")
    return records, evidence


def fixed(rows, label):
    lanes = [r["results"][label] for r in rows]
    n = len(lanes)
    totals = {k: sum(u[k] for u in lanes)
              for k in (*METRICS, "correct", "truncated", "empty", "differs_from_full")}
    steps = totals["generated_tokens"]-n
    return dict(correct=totals["correct"], accuracy=totals["correct"]/n,
                post_hoc_table_first_line=sum(u["table_first_line"] for u in lanes),
                truncated=totals["truncated"], truncated_rate=totals["truncated"]/n,
                empty=totals["empty"], differs_from_full=totals["differs_from_full"],
                mean_k=totals["k"]/n, peak_k=max(u["k"] for u in lanes),
                pcie_mib=totals["pcie_bytes"]/n/2**20, kv_mib=totals["live_visual_kv_mb"]/n,
                peak_kv_mib=max(u["live_visual_kv_mb"] for u in lanes),
                directory_mib=totals["gpu_directory_mb"]/n,
                ttft_ms=totals["ttft_ms"]/n, e2e_ms=totals["e2e_ms"]/n,
                tpot_ms=totals["decode_ms"]/steps if steps else None)


def opportunity(y, k, indices, lo, hi):
    """Expected random versus oracle assignment. No labels available at routing time."""
    i, j = LABELS.index(lo), LABELS.index(hi)
    if not indices:
        return None
    a, b = np.asarray(indices).T
    if not np.array_equal(k[a], k[b]):
        raise ValueError("Different K on the same image")
    ways = np.stack((y[a, i]+y[b, j], y[a, j]+y[b, i]))
    random = ways.mean(axis=0).sum()
    oracle = ways.max(axis=0).sum()
    return dict(pairs=len(a), informative=int((ways[0] != ways[1]).sum()),
                random=float(random), oracle=int(oracle), headroom=float(oracle-random),
                headroom_pp=float((oracle-random)*50/len(a)), total_k=int((k[a, i]+k[a, j]).sum()),
                peak_k=int(k[a, j].max()))


def summarize(rows):
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[r["image"]].append(i)
    pairs, strata = [], defaultdict(list)
    for group in groups.values():
        a = rows[group[0]]
        if (len(group) != (1 if a["dataset"] == "TabMWP" else 2)
                or any(rows[i]["dataset"] != a["dataset"] or rows[i]["visual"] != a["visual"]
                       for i in group)):
            raise ValueError("Inconsistent image group")
        if len(group) == 2:
            pairs.append(group)
        strata[a["dataset"]].append(group)
    y, k = (np.asarray([[r["results"][l][key] for l in LABELS] for r in rows], dtype=int)
            for key in ("correct", "k"))
    if (np.diff(k, axis=1) < 0).any() or (k[:, -2] != k[:, -1]).any():
        raise ValueError("Inconsistent budget widths")
    rng = np.random.default_rng(42)
    # Preserve source weights and resample questions from each image together.
    draws = np.concatenate([np.asarray(v)[rng.integers(len(v), size=(5000, len(v)))].reshape(5000, -1)
                            for v in strata.values()], axis=1)
    changes = {}
    for i, j in combinations(range(len(LABELS)), 2):
        delta = y[:, j]-y[:, i]
        changes[LABELS[i]+"_to_"+LABELS[j]] = dict(
            gained=int((delta > 0).sum()), lost=int((delta < 0).sum()), delta_pp=float(delta.mean()*100),
            ci_pp=np.percentile(delta[draws].mean(axis=1)*100, [2.5, 97.5]).tolist())
    result = dict(questions=len(rows), images=len(groups), first_no=sum(r["first_no"] for r in rows),
                  nonmonotone=int((np.diff(y[:, :-1], axis=1) < 0).any(axis=1).sum()),
                  never_correct=int((y.sum(axis=1) == 0).sum()), changes=changes,
                  fixed={l: fixed(rows, l) for l in LABELS},
                  same_image={a+"_to_"+b: opportunity(y, k, pairs, a, b) for a, b in PAIRS})
    if len(strata) == 1:
        result["sensitivity"] = {l: sum(r["results"][l]["sensitivity"] for r in rows)/len(rows)
                                 for l in LABELS}
    return result


def main(shards):
    rows, evidence = load(shards)
    protocol = dict(
        scope="Natural training shards only. No held-out results or learned policy.",
        post_hoc_table_first_line="Diagnostic after primary scoring. Grade only the first nonblank line "
                                  "on TabMWP. All truncated replies still score zero. Other sources unchanged. "
                                  "A correct first line may be contradicted in later text. No routing use.",
        labels=LABELS, manifest_sha256=MANIFEST_SHA,
        strict="Whole response after case, whitespace and final period normalization. Empty/truncated score zero. "
               "Consensus-mode VQA/TextVQA targets, any DocVQA alias, exact numeric value for numeric forms "
               "and TabMWP (optional leading $ on currency questions only).",
        sensitivity="VQA/TextVQA local leave-one-out consensus, DocVQA local ANLS (similarity > 0.5), "
                    "ChartQA numeric 5% tolerance with % scaled, TabMWP strict. Not official leaderboard scores.",
        timing="Second-turn averages. TPOT sums decode time over all post-first-token steps. KV includes directory. "
               "F is resident with equivalent K and zero refill, excluded from monotonicity and allocation.",
        uncertainty="Descriptive paired 95% percentile interval by image within source, 5000 resamples, seed 42.",
        same_image="R20/R50 primary. One high and one low per paired image. Excludes singleton TabMWP. "
                   "Oracle uses realized scores and is not deployable.")
    report = dict(protocol=protocol, evidence=evidence, records=rows,
                  by_source={ds: summarize([r for r in rows if r["dataset"] == ds]) for ds in SOURCES},
                  overall=summarize(rows))
    dest = OUT/("natural_train_"+"-".join(f"{s:02d}" for s in shards)+".json")
    atomic_json(dest, report)
    for name, result in {**report["by_source"], "total": report["overall"]}.items():
        print(name, [r["correct"] for r in result["fixed"].values()], "nonmonotone", result["nonmonotone"])
    print(dest, report["overall"]["same_image"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards", nargs="+", type=int, choices=range(1, 7), default=[1])
    main(parser.parse_args().shards)
