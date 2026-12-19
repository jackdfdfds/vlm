"""E5 local-only blind packaging and post-run checks against original dev evidence.

The zip is the ONLY product of this module suitable for the GPU. Blind inputs
are generated from the three released dev shards without opening answer files.
Original page IDs were not archived. For group 0 the saved score matrix permits
an independent, tie-aware top-k membership test, but no historical ID comparison
is possible for the three later groups.
"""
from functools import lru_cache
import json
from zipfile import ZipFile, ZipInfo

import numpy as np

from experiments.ch4 import directory_limits as limits, natural_score as ns
from experiments.ch4 import robust_replay as r
from experiments.ch4.budget_report import _unique


ROOT = ns.BASE.parent/"e5"
PACK = ROOT/"dev.zip"
RISK = ("Risk", "RiskDP", "RiskPacked", "RiskGreedy")
SEED = 42
SIZES = (1, 5, 10, 20, 30)
LABELS = (*ns.LABELS[:4], "F")


def layouts(images):
    """Same mixed S1 ordering as robust_replay. No source/label information.

    Only size 1 deliberately schedules the two questions separately, as
    independent serial timing calls in an otherwise identical order.
    """
    groups = {}
    for i, key in enumerate(images):
        groups.setdefault(key, []).append(i)
    blocks = list(groups.values())
    if not blocks or any(len(g) > 2 for g in blocks):
        raise ValueError("Expected single or double questions")
    order = [q for i in np.random.default_rng(SEED).permutation(len(blocks)) for q in blocks[i]]
    result = {}
    for size in SIZES:
        ends = [0]
        for i in range(size, len(order), size):
            ends.append(i + int(size > 1 and images[order[i-1]] == images[order[i]]))
        ends.append(len(order))
        result[str(size)] = [order[a:b] for a, b in zip(ends[:-1], ends[1:]) if b > a]
    return result


def blind():
    items, images = [], {}
    hashes = {s["path"]: s["sha256"] for s in ns.manifest()["shards"]}
    for key in limits.KEYS["dev"]:
        filename = f"upload/dev/{key}.zip"
        path = ns.BASE/filename
        questions = ns.read_shard(path, hashes[filename])
        numbers = limits.singleton_ids(questions)
        with ZipFile(path) as z:
            for q in questions:
                image = q["image_sha256"]
                if image not in images:
                    images[image] = z.read(image)
                suffix = limits.NUMBER_SUFFIX if q["index"] in numbers else limits.LEGACY_SUFFIX
                items.append(dict(index=len(items), image_sha256=image, question=q["question"], suffix=suffix))
    return items, images


def verify(path=PACK):
    """Verify every entry, no answers, no image metadata files or cached choices."""
    inputs, images = blind()
    with ZipFile(path) as z:
        expected = {*images, "inputs.json", "layouts.json"}
        if (len(inputs) != 300 or len(images) != 180 or set(z.namelist()) != expected
                or len(z.namelist()) != len(expected) or z.comment
                or any(info.comment or info.extra for info in z.infolist())
                or z.read("inputs.json") != limits.encode(inputs)
                or z.read("layouts.json") != limits.encode(layouts([q["image_sha256"] for q in inputs]))
                or any(z.read(key) != data for key, data in images.items())):
            raise ValueError("Blind E5 pack differs from the released dev inputs")
    return r.sha(path.read_bytes())


def prepare():
    items, images = blind()
    batches = layouts([q["image_sha256"] for q in items])
    if not PACK.exists():
        PACK.parent.mkdir(exist_ok=True, parents=True)
        tmp = PACK.with_suffix(".part")
        with ZipFile(tmp, "w") as z:
            for key, blob in [("inputs.json", limits.encode(items)), ("layouts.json", limits.encode(batches)),
                              *sorted(images.items())]:
                entry = ZipInfo(key)
                entry.create_system = 0
                z.writestr(entry, blob)
        verify(tmp)
        tmp.replace(PACK)
    print(PACK, verify(), PACK.stat().st_size, "bytes")
    print("S1 seed 42 sizes", {k: list(map(len, v[:5])) for k, v in batches.items()})
    print("First 5 batches", sum(map(len, batches["20"][:5])))



def _archived(replay, j):
    """Load only the sealed dev replay, never an independent-question result."""
    from experiments.ch4 import risk_replay as rr
    key = rr.panel_id("S1", j)
    folder = rr.LOCAL/("risk-"+replay["stamp"][:16])
    traces, stamps = zip(*(r.artifact(folder/f"{key}-{seed}.npz") for seed in r.SEEDS))
    if r.fingerprint(stamps) != replay["allocations"][key]:
        raise ValueError("Changed development allocation history")
    return traces[r.SEEDS.index(SEED)]


@lru_cache(maxsize=1)
def baseline():
    """Local evidence only. Validate raw files against the frozen seals before use."""
    from experiments.ch4 import natural_format as fmt, risk_sensitivity as rs
    from experiments.ch4.instruct_report import directory_stats

    old, state, x, d = rs.development()
    refs = ns.references("dev")
    tables = {t["uid"]: t["results"]["number"][64] for t in limits.load("dev")[0]}
    jobs = layouts(d["image"])
    for size in SIZES[1:]:
        if jobs[str(size)] != [v.tolist() for v in r.layout(d, "S1", size, SEED)]:
            raise ValueError("Old image order changed")
    expected = {}
    for j in (1, 2):
        block = _archived(old["replay"], j)
        if (block["order"].tolist() != sum(jobs["20"], [])
                or block["caps"][:, 0].tolist() != list(map(len, jobs["20"]))):
            raise ValueError("Wrong original layout")
        scores, win, loss, _ = rs.probabilities(state, x, j, False)
        expected[j] = dict(scores=scores, win=win, loss=loss, block=block)
    archive = []
    for i, ref in enumerate(refs):
        key, num = ref["uid"].rsplit("-", 1)
        if key not in limits.KEYS["dev"] or ref["uid"] != f"dev-{i//100+1:02d}-{i%100:03d}":
            raise ValueError("Wrong question identity")
        raw = json.loads((ns.BASE/"run"/key/(num+".json")).read_bytes(), object_pairs_hook=_unique)
        table = ref["uid"] in tables
        lanes = tables[ref["uid"]] if table else raw["results"]
        folder = "unified" if table else "run"
        with np.load(ns.BASE/folder/key/(num+".npz"), allow_pickle=False) as f:
            scores = f["scores"]
        hits = [fmt.grade(lanes[tag]["prediction"], lanes[tag]["truncated"], ref) for tag in LABELS]
        if (table != (ref["dataset"] == "TabMWP") or raw["visual"] != d["visual"][i]
                or raw["pages"] != x["pages"][i] or raw["image_sha256"] != ref["image_sha256"]
                or not np.array_equal(directory_stats(scores, d["k"][i]), x["directory"][i])
                or hits[:4] != d["y"][i].tolist()):
            raise ValueError("Changed feature, score, input or protocol")
        archive.append(dict(ref=ref, lanes=lanes, hits=hits, history=raw["results"]["F"]["history"],
                            scores=scores, visual=raw["visual"], pages=raw["pages"], anchors=raw["anchors"]))
    return dict(archive=archive, jobs=jobs, x=x, data=d, predictions=expected)


def route(k, kv, method, values, j, flags, offset):
    """Independent CPU replay, including all constraints and original tie permutation."""
    from experiments.ch4 import core_alloc, floor_policy
    perm = np.random.default_rng(SEED+offset).permutation(len(k))
    if method == "WEIGHT":
        return floor_policy.route(k, kv, flags, j, perm, "WEIGHT")
    peak, limit = int(k[:, j].max()), int(kv[:, j].max())
    cost = np.where(kv <= limit, k, peak+1)
    args = cost[perm], values[perm], int(k[:, j].sum()), peak
    out = core_alloc.solve("A4", *args) if method == "RiskGreedy" else r.dp.optimize(*args)
    return out[np.argsort(perm)]


def expected_lanes(source, method, j, ids, offset):
    if method in ("fixed", "F"):
        if j not in (range(4) if method == "fixed" else (4,)):
            raise ValueError("Invalid fixed reference")
        return np.full(len(ids), j)
    if j not in (1, 2) or method not in (*RISK, "WEIGHT", "semantic", "F0"):
        raise ValueError("Unrecognized comparison")
    ref = source["predictions"][j]
    key = "Risk" if method in RISK else method
    v = ref["scores"][key][ids] if key != "WEIGHT" else None
    d = source["data"]
    result = route(d["k"][ids], d["kv"][ids], method, v, j, source["x"]["colour"][ids] >= .5, offset)
    if method != "RiskGreedy" and ids.tolist() in source["jobs"]["20"]:
        frozen = ref["block"][key][offset:offset+len(ids)]
        if not np.array_equal(result, frozen):
            raise ValueError("Failed exact recovery of frozen offline lanes")
    return result


def _matrix(values, shape):
    a = np.asarray(values)
    if a.shape != shape or a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ValueError(f"Expected finite values of shape {shape}")
    return a.astype(np.float64)


def error(value, ref):
    target = np.asarray(ref, dtype=np.float64)
    return float(np.max(np.abs(_matrix(value, target.shape)-target)))


def topk(ids, scores, k):
    """Verify membership independent of enumeration order. Report non-unique heads."""
    a = np.asarray(scores)
    if (a.ndim != 2 or len(a) != 4 or not np.isfinite(a).all() or not 1 <= k <= a.shape[1]):
        raise ValueError("Malformed directory geometry")
    pages = a.shape[1]
    x = np.asarray(ids)
    if (x.shape != (4, 4, k) or x.dtype.kind not in "iu" or x.min() < 0
            or x.max() >= pages or np.any(x[..., 1:] <= x[..., :-1])):
        raise ValueError("Expected sorted unique in-range pages from four groups by four heads")
    threshold = np.sort(a)[:, -k]
    ties = int(np.count_nonzero((a >= threshold[:, None]).sum(1) > k))
    selected = np.take_along_axis(a, x[0], axis=1)
    # Every slot strictly above the threshold must be kept, including when
    # some but not all boundary elements fit.
    valid = (np.all(selected >= threshold[:, None]) and
             np.array_equal((selected > threshold[:, None]).sum(1), (a > threshold[:, None]).sum(1)))
    return bool(valid), ties


def _membership(batch, jobs):
    offset = batch["offset"]
    indices = [row["index"] for row in batch["rows"]]
    if (type(offset) is not int or offset < 0 or type(batch["j"]) is not int
            or not indices or any(type(v) is not int for v in indices)):
        raise ValueError("Invalid request or reference index")
    found = []
    for size, blocks in jobs.items():
        start = 0
        for g in blocks:
            if start == offset and g == indices:
                found.append(int(size))
            start += len(g)
    if not found:
        raise ValueError("Unknown or reordered request batch")
    return np.array(indices, dtype=int)


def _row(record, source, reference, j, method, complete):
    from experiments.ch4 import natural_format as fmt
    i, lane = record["index"], record["lane"]
    if (type(lane) is not int or lane not in (range(4) if method != "F" else (4,))
            or any(type(record[name]) is not int or record[name] < 0
                   for name in ("k", "pcie_bytes", "kv_bytes"))):
        raise ValueError("Unexpected observed lane or resource field")
    item = source["archive"][i]
    x, d = source["x"], source["data"]
    saved = item["lanes"][LABELS[lane]]
    fields = ("visual", "anchors", "pages")
    result = dict(index=i, image=int(d["image"][i]), source=int(d["source"][i]),
                  lane=lane, offline_lane=int(reference), lane_match=bool(lane == reference),
                  geometry_match=all(record.get(f) == item[f] for f in fields),
                  k_match=record["k"] == saved["k"], pcie_match=record["pcie_bytes"] == saved["pcie_bytes"],
                  kv_match=record["kv_bytes"] == saved["live_visual_kv_mb"]*2**20)
    if record.get("costs") is not None:
        a = np.asarray(record["costs"])
        result["costs_match"] = a.dtype.kind in "iu" and np.array_equal(a, d["k"][i])
    elif complete:
        raise ValueError("Missing observed candidate widths")
    if record.get("ids") is not None and method != "F":
        result["ids_topk"], result["ties"] = topk(record["ids"], item["scores"], record["k"])
    elif complete:
        raise ValueError("Missing first-group page selections")
    expected = dict(scores=item["scores"], directory=x["directory"][i], colour=x["colour"][i],
                    length=x["length"][i, 0])
    if method in RISK:
        pred = source["predictions"][j]
        expected.update(win=pred["win"][i], loss=pred["loss"][i], value=pred["scores"]["Risk"][i])
    for key, actual in expected.items():
        if record.get(key) is not None:
            result[key+"_error"] = error(record[key], actual)
        elif complete:
            raise ValueError(f"Missing {key} in complete audit")
    if method in RISK and "value_error" in result:
        rate = _matrix(record["win"], (4,))-2*_matrix(record["loss"], (4,))
        result["utility_error"] = error(record["value"], rate)
    if method != "F" and record.get("scores") is not None and record.get("ids") is not None:
        result["online_topk"] = topk(record["ids"], record["scores"], record["k"])[0]
    if not isinstance(record["prediction"], str) or not isinstance(record["tokens"], list):
        raise ValueError("Natural answers and token IDs required")
    n = len(record["tokens"])
    if n > 64 or any(type(v) is not int or v < 0 for v in record["tokens"]):
        raise ValueError("Malformed natural generation")
    correct = fmt.grade(record["prediction"], n == 64, item["ref"])
    # Compare generation at the lane actually executed. The separate offline
    # correctness column uses the independently replayed assignment.
    result.update(correct=correct, truncated=n == 64, offline_correct=item["hits"][reference],
                  fixed_correct=item["hits"][j], same_lane_correct=item["hits"][lane],
                  history_match=record["history"] == item["history"],
                  tokens_match=record["tokens"] == saved["tokens"],
                  prediction_match=record["prediction"] == saved["prediction"],
                  correct_match=correct == item["hits"][lane])
    return result


def audit(batch, *, complete=None):
    """Return private per-request comparisons. Only aggregate before publication.

    Set complete=False for short telemetry without online feature dumps.
    Do not use the result of this function to change online routing.
    """
    if batch["mode"] != "natural":
        raise ValueError("Scoring fixed-length token timing trials is not supported")
    method, j, rows = batch["method"], batch["j"], batch["rows"]
    source = baseline()
    ids = _membership(batch, source["jobs"])
    assigned = expected_lanes(source, method, j, ids, batch["offset"])
    if complete is None:
        complete = method == "Risk"
    out = [_row(row, source, lane, j, method, complete)
           for row, lane in zip(rows, assigned, strict=True)]
    if method != "F":
        k, kv = source["data"]["k"][ids], source["data"]["kv"][ids]
        used = [row["k"] for row in rows]
        limits_ok = bool(sum(used) == k[:, j].sum() and max(used) <= k[:, j].max()
                         and max(row["kv_bytes"] for row in rows) <= kv[:, j].max())
        for record in out:
            record["budget_match"] = limits_ok
        if method in RISK and all(row.get("value") is not None for row in rows):
            # Distinguish a solver error from an upstream change to model scores.
            values = _matrix([row["value"] for row in rows], (len(rows), 4))
            direct = route(k, kv, method, values, j, None, batch["offset"])
            for record, lane in zip(out, direct, strict=True):
                record["same_input_match"] = record["lane"] == int(lane)
    return out


if __name__ == "__main__":
    prepare()
