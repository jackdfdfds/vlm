"""Read-only natural_v1 split audit after protocol freeze, before generation.

Run locally. Only manifest hashes, group sizes and aggregate checks are returned.
No generated files, labels from previous model runs or CharXiv inputs are read.
"""
from collections import Counter
from itertools import combinations, groupby
import json
import re
from zipfile import ZipFile

import numpy as np

from experiments.ch4 import natural_dataset as nd, natural_score as ns, sample_table as tables
from experiments.ch4.budget_report import _unique


SPLITS = {"train": 6, "dev": 3, "holdout": 3}
LIMIT = 1024  # 64 x 64 grayscale mean absolute difference <= 0.25
KEYS = ("files", "rgb", "source_images", "source_groups", "documents", "tables",
        "question_ids", "prompts")


def references(split):
    """Read a pinned local reference file. Never include these rows in the GPU upload."""
    if split not in SPLITS:
        raise ValueError("Unexpected partition")
    spec = ns.manifest()["splits"][split]
    raw = (ns.BASE/"local"/f"{split}.jsonl").read_bytes()
    if nd.digest(raw) != spec["references_sha256"]:
        raise ValueError(f"Changed {split} reference bytes")
    rows = [json.loads(line, object_pairs_hook=_unique) for line in raw.splitlines()]
    if len(rows) != spec["questions"] or len(rows) != 100*SPLITS[split]:
        raise ValueError(f"Wrong {split} question count")
    return rows


def _table_source():
    # Creation used the order-independent digest in natural_table.select().
    # It is already pinned by the SHA of each reference file. If the source
    # cache exists, also reconstruct all selected digests directly, offline.
    path = nd.ROOT/"additional/source/tab.json"
    if not path.exists():
        return None
    raw = path.read_bytes()
    if nd.digest(raw) != tables.ANNOTATION_SHA:
        raise ValueError("TabMWP training source changed")
    return json.loads(raw)


def _table_id(row, db):
    key = row["group_id"]
    if (not re.fullmatch("[0-9a-f]{64}", key) or row["annotation_sha256"] != tables.ANNOTATION_SHA
            or row["image_id"] != f"TabMWP_train_{row['tabmwp_id']}.png"):
        raise ValueError("Unverified canonical table fingerprint")
    if db is not None:
        record = db[str(row["tabmwp_id"])]
        encoded = json.dumps(tables.canonical(record), separators=(",", ":")).encode()
        if (nd.digest(encoded) != key or record["split"] != "train"
                or record["question"] != row["question"] or record["answer"] != row["reference"]):
            raise ValueError("Table fingerprint or source binding mismatch")
    return key


def _bind(rows, public, split, number):
    """Zip order, question contents, split and local labels all bind to a single UID."""
    for i, (r, q) in enumerate(zip(rows, public, strict=True)):
        if (r["split"] != split or r["official_split"] != "train" or r["shard"] != number
                or r["index"] != i or r["uid"] != f"{split}-{number:02d}-{i:03d}"
                or not r["reference"].strip() or r["reference"] not in r["answers"]
                or q != {k: r[k] for k in nd.PUBLIC_KEYS}):
            raise ValueError(f"Blind/public binding failed in {split}-{number:02d}")
    if Counter(r["dataset"] for r in rows) != {source: 20 for source in ns.SOURCES}:
        raise ValueError("Unbalanced question sources")


def _register(ledger, rows, blob, db):
    first = rows[0]
    source = first["dataset"]
    if len(rows) != (1 if source == "TabMWP" else 2):
        raise ValueError("Singletons must be exactly the TabMWP images")
    same = ("dataset", "image_id", "group_id", "image_sha256", "pixel_sha256", "width", "height")
    if (not first["group_id"] or not first["image_id"]
            or any(r[k] != first[k] for k in same for r in rows)):
        raise ValueError("Inconsistent source image or group")
    pix, thumb = nd.describe(blob)
    if (nd.digest(blob) != first["image_sha256"]
            or pix != (first["width"], first["height"], first["pixel_sha256"])):
        raise ValueError("Source file or RGB pixels changed")

    def add(kind, key):
        if key in ledger[kind]:
            raise ValueError(f"Within-split duplication: {kind}")
        ledger[kind].add(key)

    add("files", first["image_sha256"])
    add("rgb", pix)
    add("source_images", (source, first["image_id"]))
    add("source_groups", (source, first["group_id"]))
    if source == "DocVQA":
        add("documents", first["group_id"])
    if source == "TabMWP":
        add("tables", _table_id(first, db))
    for row in rows:
        prompt = nd.norm(row["question"])
        if not prompt or row["question_id"] in ("", None):
            raise ValueError("Empty question or question ID")
        add("question_ids", (source, str(row["question_id"])))
        add("prompts", prompt)
    return thumb


def _compare(lhs, rhs=None):
    """Check all unique image pairs within a partition, or the Cartesian product."""
    within = rhs is None
    keys_a, a = lhs
    keys_b, b = lhs if within else rhs
    overlaps = {} if within else {k: len(keys_a[k] & keys_b[k]) for k in KEYS}
    if any(overlaps.values()):
        raise ValueError(f"Cross-partition leakage: {overlaps}")
    minimum, pairs = None, 0
    for i, thumb in enumerate(a):
        candidates = b[:i] if within else b
        if len(candidates):
            distances = np.abs(candidates-thumb).sum(axis=(1, 2))
            nearest = int(distances.min())
            if nearest <= LIMIT:
                raise ValueError("Near-duplicate thumbnails in pinned population")
            minimum = nearest if minimum is None else min(minimum, nearest)
            pairs += len(candidates)
    return dict(**overlaps, near_duplicates=0, thumbnail_pairs=pairs,
                minimum_thumbnail_mae=None if minimum is None else minimum/4096)


def run():
    """Audit every released example without selection. Fail closed on any mismatch."""
    manifest = ns.manifest()
    db = _table_source()
    inventory = {}
    result = dict(manifest_sha256=ns.MANIFEST_SHA, splits={}, cross_split={},
                  table_digest="recomputed" if db is not None else "pinned canonical group_id",
                  threshold_gray_mae=LIMIT/4096, action="Stop on any conflict. No changes or replacement.")
    specs = {s["path"]: s for s in manifest["shards"]}
    if len(specs) != len(manifest["shards"]) or len(specs) != sum(SPLITS.values()):
        raise ValueError("Unexpected shard inventory")
    for split, count in SPLITS.items():
        ledger = {k: set() for k in KEYS}
        thumbs, shards = [], {}
        refs = references(split)
        for number in range(1, count+1):
            key = f"{split}-{number:02d}"
            member = f"upload/{split}/{key}.zip"
            spec = specs[member]
            path = ns.BASE/member
            if path.stat().st_size != spec["bytes"]:
                raise ValueError("Shard size changed")
            public = nd.read_shard(path, spec["sha256"])
            rows = refs[100*(number-1):100*number]
            _bind(rows, public, split, number)
            sizes = Counter()
            with ZipFile(path) as archive:
                for sha, paired in groupby(rows, key=lambda r: r["image_sha256"]):
                    group = list(paired)
                    thumbs.append(_register(ledger, group, archive.read(sha), db))
                    sizes[len(group)] += 1
            if sizes != {1: 20, 2: 40} or spec["questions"] != 100 or spec["images"] != 60:
                raise ValueError("Broken same-image pairing or table singleton counts")
            shards[key] = dict(sha256=spec["sha256"], bytes=spec["bytes"], matched_questions=100,
                               tabmwp_singletons=sizes[1], paired_images=sizes[2])
        by_source = {}
        for source in ns.SOURCES:
            entries = [q for q in refs if q["dataset"] == source]
            by_source[source] = dict(questions=len(entries), images=len({q["image_sha256"] for q in entries}),
                                     types=dict(Counter(q["type"] for q in entries)))
        spec = manifest["splits"][split]
        if by_source != spec["by_dataset"] or len(thumbs) != spec["images"]:
            raise ValueError("Changed released source or task proportions")
        inventory[split] = (ledger, np.stack(thumbs))
        result["splits"][split] = dict(shards=shards, questions=len(refs), images=len(thumbs),
                                       references_sha256=spec["references_sha256"], by_source=by_source,
                                       unique={k: len(ledger[k]) for k in KEYS},
                                       within=_compare(inventory[split]))
    for a, b in combinations(SPLITS, 2):
        result["cross_split"][a+"_"+b] = _compare(inventory[a], inventory[b])
    return result
