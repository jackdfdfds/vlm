"""Bind prefill scores to the frozen Chapter 4 blind pack and two pilot runs.

No reference answers are read. Only the two lists of prefill arrays may enter
the feature computation. Generation fingerprints are for local auditing only.
"""
import io
import json
import math
from pathlib import Path
import re

import numpy as np

from experiments.ch4 import budget_pilot as pilot
from experiments.ch4 import directory_probe as probe
from experiments.ch4.budget_report import RATES, _tokens, _unique


CONFIG = Path(__file__).resolve().parents[2] / "configs/frozen_ch3.yaml"
CONFIG_SHA = "7672562cb3069411bb80a4eec46105592274488b0c70b5b8088cd2783d8f752b"
BUDGET_SHA = "14d1fa15968f280d5795d96daacaa1c2e28d63497d0d196ce4525ab54c762207"
REPLICA = [base+i for base in (0, 16, 32, 48) for i in range(4)]
# Fingerprint of the ordered list of LF-normalized raw shard hashes.
RAW_SHA = {
    "grouped": "e4ae66e1d80c52ec21629bae5088ed9c2657389c63cb753f453310b047cb1986",
    "l4_grouped": "e907957be7f7f49a2712377f6b281d97f719ec5e3eedf0eefedfe2532cf9cbed",
}
META_KEYS = ("model", "gpu", "torch", "transformers", "config", "pack", "prefix", "limit")
GEOMETRY = ("visual", "anchors", "pages", "k_by_label")


def _lf(path):
    return path.read_bytes().replace(b"\r\n", b"\n")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _metadata(data, pack):
    _require(data.shape == () and data.dtype.kind == "U", "Invalid capture metadata")
    meta = json.loads(data.item(), object_pairs_hook=_unique)
    expected = dict(model=pilot.MODEL, config=CONFIG_SHA, pack=pack, prefix=probe.PREFIX,
                    limit=probe.LIMIT, control=probe.CONTROL)
    _require(set(meta) == {*META_KEYS, "records", "control"}
             and all(meta[k] == v and type(meta[k]) is type(v) for k, v in expected.items())
             and len(meta["records"]) == 64, "Unexpected capture protocol or count")
    _require(re.fullmatch(r"NVIDIA [A-Za-z0-9 ._-]{1,64}", meta["gpu"])
             and all(re.fullmatch(r"[0-9][A-Za-z0-9.+_-]{1,40}", meta[k])
                     for k in ("torch", "transformers")), "Invalid capture environment")
    return meta


def _distribution(data, pages):
    _require(data.dtype == np.float32 and data.shape == (4, 8, pages)
             and np.isfinite(data).all() and (data >= 0).all() and (data > 0).any()
             and (data.sum(axis=-1, dtype=np.float64) <= 1.0001).all(),
             "Invalid prefill score shape, dtype or mass")
    # The shared resident denominator leaves some mass outside the directory.
    return data


def _raw(folder, indices, items, pack, environment):
    _require({p.name for p in folder.glob("*.json")} == {f"{i:03d}.json" for i in indices},
             f"Unexpected pilot shard set in {folder.name}")
    records, hashes = {}, []
    for i in indices:
        data = _lf(folder/f"{i:03d}.json")
        hashes.append(pilot.digest(data))
        r = json.loads(data, object_pairs_hook=_unique)
        pilot.check(r, items[i], pack, False, probe.LIMIT, grouped=True)
        _require([r["gpu"], r["pytorch"]] == environment and r["transformers"] == "5.27.1"
                 and _tokens(r["history"]), f"Environment or history mismatch at {i}")
        n, a, p = (r[k] for k in GEOMETRY[:3])
        widths = {k: min(p, math.ceil(rate*n/4)) for k, rate in RATES.items()}
        widths["F"] = p
        _require(all(type(x) is int and x > 0 for x in (n, a, p)) and n == a + 4*p
                 and r["k"] == widths["R083"] and r["k_by_label"] == widths,
                 f"Invalid page geometry at {i}")
        ids = [r["results"][k]["tokens"] for k in pilot.LANES]
        _require(all(_tokens(t) and len(t) >= probe.PREFIX for t in ids)
                 and len({t[0] for t in ids}) == 1, f"Invalid common prefill token at {i}")
        if i % 2:
            _require(all(r[k] == records[i-1][k] for k in (*GEOMETRY, "layout")),
                     f"Pair mismatch at {i}")
        records[i] = r
    _require(probe.fingerprint(hashes) == RAW_SHA[folder.name],
             f"Original pilot data changed in {folder.name}")
    return records


def _references(root, items, pack):
    public = _lf(root.parents[1]/"ch4_probe/budget.json")
    _require(pilot.digest(public) == BUDGET_SHA, "Published budget report changed")
    report = json.loads(public, object_pairs_hook=_unique)
    protocol, replica = report["protocol"], report["replica"]
    _require(replica["indices"] == REPLICA and protocol["questions"] == 64
             and len(report["records"]) == 64 and protocol["grouped_sdpa"] is True
             and protocol["short_answer"] is False and protocol["limit"] == probe.LIMIT
             and tuple(protocol["labels"]) == pilot.LANES, "Pilot report protocol mismatch")
    main = _raw(root/"grouped", range(64), items, pack, replica["primary_gpu_torch"])
    repeat = _raw(root/"l4_grouped", REPLICA, items, pack, replica["replica_gpu_torch"])
    for i, r in main.items():
        published = report["records"][i]
        _require(published["index"] == i and published["image_index"] == i//2
                 and all(published[k] == r[k] for k in GEOMETRY), f"Report geometry mismatch at {i}")
        for label, lane in r["results"].items():
            stats = published["results"][label]
            _require(stats["tokens"] == len(lane["tokens"]) and stats["added"] == lane["added"]
                     and stats["truncated"] is (not lane["eos"]), f"Report lane mismatch at {i}")
        if i in repeat:
            _require(all(repeat[i][k] == r[k] for k in (*GEOMETRY, "layout", "history")),
                     f"L4 input mismatch at {i}")
    return main, repeat


def _check_capture(item, raw):
    i = raw["index"]
    expected = {k: raw[k] for k in ("index", "seed", "image_sha256", *GEOMETRY)}
    expected["history"] = probe.fingerprint(raw["history"])
    _require(set(item) == {*expected, "first", "prefixes"}
             and json.dumps({k: item[k] for k in expected}, sort_keys=True)
             == json.dumps(expected, sort_keys=True), f"Capture input or geometry mismatch at {i}")
    _require(set(item["prefixes"]) == set(pilot.LANES)
             and all(re.fullmatch("[0-9a-f]{64}", x)
                     for x in (item["first"], *item["prefixes"].values())),
             f"Invalid replay fingerprints at {i}")


def _agreement(records, reference, folder):
    first, all_lanes = 0, 0
    mismatches = []
    by_lane = dict.fromkeys(pilot.LANES, 0)
    for i, r in reference.items():
        capture, lanes = records[i], r["results"]
        common = capture["first"] == probe.fingerprint(lanes["F"]["tokens"][:1])
        matches = [k for k in pilot.LANES if capture["prefixes"][k]
                   == probe.fingerprint(lanes[k]["tokens"][:probe.PREFIX])]
        _require(common or not matches, f"Inconsistent replay first token at {i}")
        first += common
        all_lanes += len(matches) == len(pilot.LANES)
        if len(matches) != len(pilot.LANES):
            mismatches.append(i)
        for k in matches:
            by_lane[k] += 1
    return dict(questions=len(reference), first_matches=first, all_prefix_matches=all_lanes,
                prefix_matches=by_lane, mismatch_indices=mismatches, raw_sha256=RAW_SHA[folder])


def load_evidence(root):
    """Read the 64 real queries, 32 image controls and public replay diagnostics."""
    root = Path(root)
    _require(pilot.digest(_lf(CONFIG)) == CONFIG_SHA, "Frozen configuration changed")
    items, pack = pilot.read_pack(root/"inputs.zip")
    main, replica = _references(root, items, pack)
    blob = (root/"signals.npz").read_bytes()
    with np.load(io.BytesIO(blob), allow_pickle=False) as arrays:
        expected = {"meta", *(f"q{i}" for i in range(64)), *(f"control{i}" for i in range(32))}
        _require(set(arrays.files) == expected and len(arrays.files) == len(expected),
                 "Missing, extra or duplicate signal arrays")
        meta = _metadata(arrays["meta"], pack)
        for i, item in enumerate(meta["records"]):
            _check_capture(item, main[i])
        scores = [_distribution(arrays[f"q{i}"], main[i]["pages"]) for i in range(64)]
        controls = [_distribution(arrays[f"control{i}"], main[2*i]["pages"]) for i in range(32)]
    audit = dict(meta={k: meta[k] for k in META_KEYS}, signals_sha256=pilot.digest(blob),
                 budget_sha256=BUDGET_SHA,
                 primary_4090=_agreement(meta["records"], main, "grouped"),
                 replica_l4=_agreement(meta["records"], replica, "l4_grouped"))
    return scores, controls, audit
