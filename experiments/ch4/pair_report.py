"""Strict local scoring of sealed same-image allocations. No question or answer export."""
from collections import Counter
import json
from pathlib import Path

import numpy as np

from experiments.ch4 import pair_audit as audit, pair_probe as probe
from experiments.ch4.budget_pilot import atomic_json, digest
from experiments.ch4.budget_report import _unique
from experiments.ch4.instruct_lock import fingerprint
from experiments.ch4.instruct_report import score
from experiments.ch4.pair_fit import LOW, PAIRS, TRAIN
from experiments.ch4.pair_tables import GROUPS, PACK, REFERENCE_SHA


OUT = Path("outputs/ch4_probe/pair_transfer.json")
LABELS = probe.LABELS


def exact_p(delta):
    """Two-sided independent sign flips by table, enumerated via attainable half-scores."""
    scaled = np.asarray(delta)*2
    if not np.isfinite(scaled).all() or not np.array_equal(scaled, np.rint(scaled)):
        raise ValueError("Expected integer or half points")
    values = [int(v) for v in scaled if v]
    counts = Counter({0: 1})
    for v in values:
        ways = Counter()
        for u, m in counts.items():
            ways[u+v] += m
            ways[u-v] += m
        counts = ways
    return sum(n for total, n in counts.items() if abs(total) >= abs(sum(values)))/2**len(values)


def read_rows(folder, items, evidence):
    refs = (folder/"references.json").read_bytes()
    if digest(refs) != REFERENCE_SHA:
        raise ValueError("Unknown table references")
    references = json.loads(refs, object_pairs_hook=_unique)
    if references["pack_sha256"] != PACK or len(items) != probe.N:
        raise ValueError("Unrecognized table set")
    rows, hashes = [], []
    for q, ref in zip(items, references["rows"], strict=True):
        i = q["index"]
        path = folder/"run"/f"{i:03d}.json"
        blob = path.read_bytes()
        raw = json.loads(blob, object_pairs_hook=_unique)
        hashes.append((digest(blob), digest(path.with_suffix(".npz").read_bytes())))
        if any(raw[k] != v or ref[k] != v for k, v in q.items()):
            raise ValueError(f"Input mismatch at {i}")
        lanes = raw["results"]
        results = {l: dict(score(lanes[l], dict(ref, answers=[]), lanes["F"], lanes["R20"]),
                           empty=not lanes[l]["tokens"]) for l in LABELS}
        # The reused short-answer helper names its first reference R083.
        for lane in results.values():
            lane["first_changed_vs_r20"] = lane.pop("first_changed_vs_r083")
            lane.pop("vqa_consensus")
        rows.append(dict(task=ref["task"], table_format=ref["table_format"], results=results,
                         first_no=lanes["R20"]["first_reply"].strip().casefold() == "no"))
    if fingerprint(hashes) != evidence["raw"]:
        raise ValueError("Changed observations since seal")
    return rows, references["rows"]


def matrices(rows, k, labels=LABELS):
    tags = np.array([r["table_format"] for r in rows])
    tasks = np.array([r["task"] for r in rows])
    if (len(rows) != probe.N or not np.array_equal(tags[::2], tags[1::2])
            or Counter(tags[::2]) != {g: 8 for g in GROUPS}
            or any(set(t) != {"complex", "read"} for t in tasks.reshape(-1, 2))
            or k.shape != (probe.N, len(labels)) or k.dtype.kind not in "iu"
            or not np.array_equal(k[::2], k[1::2]) or (k < 1).any()
            or (np.diff(k, axis=1) < 0).any() or (k[:, -1] != k[:, -2]).any()):
        raise ValueError("Need 40 verified, balanced, equal-geometry pairs")
    data = {key: np.array([[r["results"][l][key] for l in labels] for r in rows])
            for key in ("correct", "truncated", "empty", "ttft_ms", "e2e_ms", "decode_ms",
                        "generated_tokens", "pcie_bytes", "live_visual_kv_mb")}
    if ((data["pcie_bytes"][:, -1] != 0).any()
            or not np.array_equal(data["pcie_bytes"][:, :-1], k[:, :-1]*probe.BYTES)):
        raise ValueError("Wrong on-demand bytes or resident control")
    data["k"] = k
    data["correct"] = data["correct"].astype(int)
    return tags, tasks, data


def summary(w, data, tasks, tags):
    if (w.shape != data["k"].shape or not np.isin(w, [0., .5, 1.]).all()
            or not np.all(w.sum(1) == 1)):
        raise ValueError("Allocation contains an invalid tier or weight")
    m = {key: (w*values).sum(1) for key, values in data.items()}
    scores = m["correct"]
    steps = float((m["generated_tokens"]-1).sum())
    return dict(correct=float(scores.sum()), accuracy=float(scores.mean()),
                by_task={t: float(scores[tasks == t].sum()) for t in np.unique(tasks)},
                by_format={t: float(scores[tags == t].sum()) for t in np.unique(tags)},
                truncated=float(m["truncated"].sum()), truncated_rate=float(m["truncated"].mean()),
                empty=float(m["empty"].sum()),
                total_k=int(m["k"].sum()), peak_k=int(data["k"][w > 0].max()),
                mean_k=float(m["k"].mean()), pcie_mib=float(m["pcie_bytes"].mean()/2**20),
                kv_mib=float(m["live_visual_kv_mb"].mean()),
                peak_kv_mib=float(data["live_visual_kv_mb"][w > 0].max()),
                ttft_ms=float(m["ttft_ms"].mean()), e2e_ms=float(m["e2e_ms"].mean()),
                tpot_ms=float(m["decode_ms"].sum()/steps) if steps else None)


def compare(lo, hi, directions, tags, tasks, data):
    y = data["correct"]
    gain = y[:, hi]-y[:, lo]
    gap = gain[::2]-gain[1::2]
    draws = audit._draws(tags[::2])
    active = gap != 0
    results, scores = {}, {}
    for name, d in dict(directions, oracle=np.sign(gap)).items():
        if d.shape != gap.shape or not np.isin(d, [-1, 0, 1]).all():
            raise ValueError("Expected a direction per image")
        w = np.zeros_like(y, dtype=float)
        w[::2, hi], w[1::2, hi] = (1+d)/2, (1-d)/2
        w[:, lo] = 1-w[:, hi]
        spent = (data["k"]*w).sum(1).reshape(-1, 2).sum(1)
        if not np.array_equal(spent, data["k"][::2, lo]+data["k"][::2, hi]):
            raise ValueError("Different per-image total")
        s = summary(w, data, tasks, tags)
        s.update(ties=int((d == 0).sum()), high_to_complex=float(w[tasks == "complex", hi].sum()),
                 pair_accuracy=float(((1+d[active]*np.sign(gap[active]))/2).mean()) if active.any() else None,
                 direction=d.tolist())
        results[name] = s
        scores[name] = (w*y).sum(1).reshape(-1, 2).sum(1)
    for name, a in scores.items():
        for ref in ("random", "multi_copy", "chars", "lr_early"):
            if name != ref:
                diff = a-scores[ref]
                results[name]["vs_"+ref] = dict(audit._compare(a, scores[ref], draws),
                                                wins=int((diff > 0).sum()), losses=int((diff < 0).sum()),
                                                ties=int((diff == 0).sum()), p_exact=exact_p(diff))
    return dict(informative_pairs=int(active.sum()), methods=results)


def gate(main):
    refs = ("vs_random", "vs_multi_copy")
    p = {key: main[key]["p_exact"] for key in refs}
    first, second = sorted(refs, key=p.get)
    adjusted = {first: min(1., 2*p[first]), second: min(1., max(2*p[first], p[second]))}
    return dict(holm_p=adjusted, passed=all(adjusted[key] < .05 and main[key]["delta_correct"] > 0
                                          for key in refs))


def analyze(rows, k, choices):
    tags, tasks, data = matrices(rows, k)
    fixed = {l: summary(np.tile(np.eye(len(LABELS))[j], (len(rows), 1)), data, tasks, tags)
             for j, l in enumerate(LABELS)}
    points = {}
    for a, b in PAIRS:
        key = TRAIN[a]+"_to_"+TRAIN[b]
        points[key] = compare(LABELS.index(TRAIN[a]), LABELS.index(TRAIN[b]), choices[key], tags, tasks, data)
    y = data["correct"]
    gains = {}
    draws = audit._draws(tags[::2])
    for a, b in ((0, 1), (1, 2), (2, 3), (1, 3), (3, 4)):
        d = y[:, b]-y[:, a]
        gains[LABELS[a]+"_to_"+LABELS[b]] = dict(
            gained=int((d > 0).sum()), lost=int((d < 0).sum()),
            by_task={t: dict(gained=int((d[tasks == t] > 0).sum()), lost=int((d[tasks == t] < 0).sum()))
                     for t in np.unique(tasks)},
            delta_pp=float(d.mean()*100),
            ci_pp=np.percentile(d.reshape(-1, 2).mean(1)[draws].mean(1)*100, [2.5, 97.5]).tolist())
    return dict(fixed=fixed, points=points, gate=gate(points["R20_to_R50"]["methods"]["lr_early"]),
                y=y.tolist(), k=k.tolist(), changes=gains,
                first_no=sum(r["first_no"] for r in rows),
                nonmonotone=int((np.diff(y[:, :4], axis=1) < 0).any(1).sum()))


def supplement(folder, rows, k, choices, refs):
    """Only two additional measured lanes. Use the same locked features and pair order."""
    from experiments.ch4 import pair_low
    hashes, extra, labels = [], [], (*LOW, "all_pages", "F")
    for i, row in enumerate(rows):
        path = f"{i:03d}.json"
        blob = (folder/"run"/path).read_bytes()
        payload = (folder/"low"/path).read_bytes()
        hashes.append(digest(payload))
        low = json.loads(payload, object_pairs_hook=_unique)
        pair_low.check(low, blob)
        base = json.loads(blob)
        lanes = low["results"]
        extra.append([lanes[n]["k"] for n in LOW])
        for name in LOW:
            # Supplementary flags use the same R20 and resident controls as the five main lanes.
            lane = lanes[name]
            main = base["results"]
            metrics = score(lane, dict(refs[i], answers=[]), main["F"], main["R20"])
            metrics["first_changed_vs_r20"] = metrics.pop("first_changed_vs_r083")
            metrics.pop("vqa_consensus")
            row["results"][name] = dict(metrics, empty=not lane["tokens"])
    widths = np.column_stack((np.array(extra), k[:, -2:]))
    tags, tasks, data = matrices(rows, widths, labels)
    point = compare(0, 1, choices["R083_to_R30"], tags, tasks, data)
    fixed = {name: summary(np.tile(np.eye(len(labels))[j], (len(rows), 1)), data, tasks, tags)
             for j, name in enumerate(LOW)}
    return dict(raw_sha256=fingerprint(hashes), labels=LOW, fixed=fixed, point=point,
                y=data["correct"][:, :2].tolist(), k=extra)


def evaluate(folder, items, k, choices, evidence):
    rows, refs = read_rows(folder, items, evidence)
    result = analyze(rows, k, choices)
    low = supplement(folder, rows, k, choices, refs)
    protocol = dict(
        scope="40 new TabMWP training tables, two derived prompts each. Previous 300 used for fitting.",
        labels=LABELS, targets=TRAIN, primary="R20_to_R50 lr_early vs random and vs multi_copy (Holm).",
        inference="5000 paired image draws stratified by table format. Two-sided exact independent sign flips per table.",
        decision="One high and one low assignment per image. +1 high to first, -1 high to second, 0 split uniformly.",
        timing="Measured fixed tiers only. Method times replay lanes, exclude prediction and allocation.",
        cost="Physical bytes, visual KV plus directory. F is resident, K is equivalent pages only.",
        scoring="Normalized whole answer. Truncation scores zero. by_task and by_format report counts.",
        low="Supplementary R083 to R30. Added after analyzing historical images, before new scoring.",
        limits="Only table transfer. New templates, repeated within format. No official benchmark scores.")
    report = dict(protocol=protocol, evidence=dict(evidence, references=REFERENCE_SHA),
                  exploratory=audit.run(), records=rows, low=low, **result)
    atomic_json(OUT, report)
    print("Fixed", {n: v["correct"] for n, v in result["fixed"].items()})
    for point, summary_ in result["points"].items():
        print(point, {n: v["correct"] for n, v in summary_["methods"].items()})
    print(result["gate"])
    from experiments.ch4.pair_plot import plot
    plot(report, OUT.with_suffix(".png"))
