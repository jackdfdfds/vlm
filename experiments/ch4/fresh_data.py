"""New development-independent natural question release, official training inputs only.

All selection, de-duplication and packaging happen locally, without model outputs.
Only the three verified 'upload/fresh/*.zip' input files are suitable for the GPU.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
import re
from zipfile import ZipFile
from zlib import crc32

import numpy as np
from PIL import Image

from experiments.ch4 import natural_dataset as nd, natural_table as tab, natural_text as ocr

DEST = nd.ROOT/"fresh_v1"
PARENT = "c5fd4e58eaa365adf39e67c7be3bc7fd60cc51b93511be4321788d2548e62098"
ACQUISITION = "858139a0fe68cf5e260f644bf53d0b5e5cefa085863b1a348339d371a43c01ef"
MANIFEST_SHA = "eccd5a9b69b32ebce59c1cd3edfb40c40618f2f0e5072d1283cc29fb2dd5cadc"
QUOTAS = [dict(chart=10, doc=10, text=10, read=5, count=5, cell=5, frequency=5,
               difference=5, mean=2+i % 2, range=3-i % 2) for i in range(3)]


def rank(*args):
    return nd.rank("fresh-v1", *args)


def bucket(key, row):
    if key == "vqa":
        return row["questions"][1]["type"]
    if key == "table":
        return row["questions"][0]["operation"]
    return key


def caption(q):
    """Numerical wording overlap is diagnostic, not evidence of unseen templates."""
    return re.sub(r"\d+", "#", nd.norm(q))


def table_group(row):
    return nd.digest(json.dumps(tab.canonical(row), separators=(",", ":")).encode())


def catalog():
    records = {}
    for key, source in nd.SOURCES.items():
        blob = (nd.DEST/key/"manifest.jsonl").read_bytes()
        if nd.digest(blob) != nd.MANIFESTS[key]:
            raise ValueError("Unpinned source manifest")
        for line in blob.splitlines():
            row = json.loads(line)
            if row["dataset"] != source or row["image_sha256"] in records:
                raise ValueError("Duplicate or misbound source image")
            records[row["image_sha256"]] = (key, row)
    return records


def exclude(records, db):
    """Use prior blind uploads and source metadata, never outcome or score files."""
    seen = nd.Dedup()
    seen.register_prior(nd.ROOT)
    old_tables = {name[13:-4] for source, name in seen.ids if source == "TabMWP"}
    if len(old_tables) != 98:
        raise ValueError("Incomplete pilot table ledger")
    seen.groups.update(("TabMWP", table_group(db[i])) for i in old_tables)
    parent = nd.SUMMARY.read_bytes().replace(b"\r\n", b"\n")
    if nd.digest(parent) != PARENT:
        raise ValueError("Parent population changed")
    natural = []
    for shard in json.loads(parent)["shards"]:
        path = nd.DEST/shard["path"]
        items = nd.read_shard(path, shard["sha256"])
        images = defaultdict(list)
        for item in items:
            images[item["image_sha256"]].append(item["question"])
        with ZipFile(path) as z:
            for sha, public in images.items():
                _, row = records[sha]
                if sorted(public) != sorted(q["question"] for q in row["questions"]):
                    raise ValueError("Mismatched parent template")
                if row["dataset"] == "TabMWP" and table_group(db[row["tabmwp_id"]]) != row["group_id"]:
                    raise ValueError("Mismatched parent table")
                status = seen.accept(row, *nd.describe(z.read(sha)))
                if status != "eligible":
                    raise ValueError("Overlapping parent imagery or annotations")
                natural.append(sha)
    if len(natural) != 720 or len(seen.hashes) != 942 or len(seen.qids) != 1200:
        raise ValueError("Incomplete exclusion ledger")
    return seen


def extra_tables(db, excluded):
    """Continue the same publicly verifiable TabMWP operation definitions."""
    for i in sorted(db, key=lambda v: rank("table", v)):
        row = db[i]
        operation = tab.operation(row)
        if not operation:
            continue
        group = table_group(row)
        if (("TabMWP", group) in excluded.groups or nd.norm(row["question"]) in excluded.questions):
            continue
        name = f"TabMWP_train_{i}.png"
        typ = "lookup" if operation in ("cell", "frequency") else "calculation"
        yield dict(dataset="TabMWP", split="train", image_id=name, image_path=name,
                   group_id=group, tabmwp_id=i, source=tab.ANNOTATION, annotation_sha256=tab.ANNOTATION_SHA,
                   image_url=f"{tab.BASE}/tables/{i}.png",
                   questions=[dict(question_id=i, question=row["question"], reference=row["answer"],
                                   answers=[row["answer"]], type=typ, operation=operation, unit=row["unit"])])


def ocr_sources():
    labels = (ocr.ROOT/"cache"/"TextVQA_0.5.1_train.json").read_bytes()
    index = (ocr.ROOT/"cache"/"central-directory.bin").read_bytes()
    if nd.digest(labels) != ocr.LABEL_SHA or nd.digest(index) != ocr.INDEX_SHA:
        raise ValueError("TextVQA annotations or sparse ZIP index changed")
    return json.loads(labels), index


def extra_ocr():
    labels, _ = ocr_sources()
    dims = {r["image_id"]: (r["image_width"], r["image_height"]) for r in labels["data"]}
    for key, pair in list(ocr.choose(labels, 175).items())[150:]:
        name = f"{key}.jpg"
        yield dict(dataset="TextVQA", split="train", image_id=key, image_path=name, group_id=key,
                   source=ocr.LABELS, archive=ocr.ARCHIVE, member="train_images/"+name,
                   width=dims[key][0], height=dims[key][1], questions=pair)


def acquire(key, row, index, online):
    target = DEST/"source"/key/row["image_path"]
    if not target.exists() and not online:
        raise FileNotFoundError(f"Use --download for {target.name}")
    if key == "table":
        i = row["tabmwp_id"]
        if not re.fullmatch(r"\d+", i):
            raise ValueError("Expected a numeric public table ID")
        data = target.read_bytes() if target.exists() else tab.fetch(f"{tab.BASE}/tables/{i}.png")
        tab.check_image(data, set(), set(), require_png=True)
    elif key == "text":
        view = ocr.SparseZip(index)
        with ZipFile(view) as z:
            info = z.getinfo(row["member"])
            if target.exists():
                data = target.read_bytes()
            else:
                pos = info.header_offset
                end = min((i.header_offset for i in z.infolist() if i.header_offset > pos),
                          default=ocr.INDEX_START)
                view.start, view.member = pos, ocr.fetch(ocr.ARCHIVE, (pos, end))
                data = z.read(info)
            with Image.open(BytesIO(data)) as im:
                if (im.format != "JPEG" or im.size != (row["width"], row["height"])
                        or crc32(data) != info.CRC or len(data) != info.file_size):
                    raise ValueError("Image does not match pinned TextVQA training annotation")
                im.load()
    else:
        raise ValueError("Unexpected source")
    nd.frozen(target, data, not online)
    return data


def plan(records, db, seen):
    """Build a deterministic, fully specified acquisition list before network I/O."""
    need = sum((Counter(q) for q in QUOTAS), Counter())
    chosen, rejects = [], Counter()
    for sha, (key, row) in sorted(records.items(), key=lambda kv: rank("cached", kv[0])):
        if sha in seen.hashes:
            continue
        name = bucket(key, row)
        if not need[name]:
            continue
        nd.validate(row, nd.SOURCES[key])
        if key == "table" and table_group(db[row["tabmwp_id"]]) != row["group_id"]:
            raise ValueError("Wrong table identity")
        blob = (nd.DEST/key/row["image_path"]).read_bytes()
        if nd.digest(blob) != sha:
            raise ValueError("Changed cached candidate")
        status = seen.accept(row, *nd.describe(blob))
        if status != "eligible":
            rejects[status] += 1
            continue
        chosen.append((key, row))
        need[name] -= 1
    pending = []
    prompts = set(seen.questions)
    groups = set(seen.groups)
    for key, candidates in (("text", extra_ocr()), ("table", extra_tables(db, seen))):
        for row in candidates:
            name = bucket(key, row)
            if not need[name]:
                continue
            nd.validate(row, nd.SOURCES[key])
            group = (row["dataset"], row["group_id"])
            texts = {nd.norm(q["question"]) for q in row["questions"]}
            if group in groups or texts & prompts:
                continue
            pending.append((key, row))
            prompts.update(texts)
            groups.add(group)
            need[name] -= 1
            if not any(need.values()):
                break
    if any(need.values()):
        raise ValueError(f"Insufficient candidates: {need}")
    return chosen, pending, dict(rejects)


def allocate(pool):
    buckets = defaultdict(list)
    for k, row in pool:
        buckets[bucket(k, row)].append(row)
    for records in buckets.values():
        records.sort(key=lambda r: rank("shard", r["image_sha256"]))
    packs = []
    for spec in QUOTAS:
        group = []
        for kind, count in spec.items():
            rows = buckets[kind]
            if len(rows) < count:
                raise ValueError(f"Missing candidates in {kind}")
            group.extend(rows[:count])
            del rows[:count]
        group.sort(key=lambda r: rank("shuffle", r["image_sha256"]))
        packs.append(group)
    if any(buckets.values()):
        raise ValueError("Unexpected unassigned candidates")
    return packs


def audit(thumbs, old):
    refs, fresh = np.stack(thumbs[:old]), np.stack(thumbs[old:])
    cross = min(int(np.abs(refs-a).sum(axis=(1, 2)).min()) for a in fresh)
    within = min(int(np.abs(fresh[:i]-a).sum(axis=(1, 2)).min()) for i, a in enumerate(fresh) if i)
    if min(cross, within) <= 1024:
        raise ValueError("Unexpected near-duplicate")
    return dict(threshold_gray_mae=.25, old_images=old, new_images=len(fresh),
                cross_pairs=old*len(fresh), within_pairs=len(fresh)*(len(fresh)-1)//2,
                minimum_cross_mae=cross/4096, minimum_within_mae=within/4096)


def build(download=False, verify=False, prepare=False):
    if verify and download:
        raise ValueError("Verification is offline")
    source = nd.ROOT/"additional/source/tab.json"
    if not source.exists():
        raise FileNotFoundError("Pinned TabMWP training cache required")
    db = tab.read_source(nd.ROOT)
    records = catalog()
    seen = exclude(records, db)
    old = len(seen.thumbs)
    templates = {caption(q) for q in seen.questions}
    kept, pending, rejected = plan(records, db, seen)
    ids = [(k, r["image_id"]) for k, r in pending]
    selection = nd.digest(nd.encode(ids))
    if selection != ACQUISITION:
        raise ValueError("Changed preselected public images")
    print("Existing", len(kept), "new files", dict(Counter(k for k, _ in ids)), selection, flush=True)
    if prepare:
        return
    _, index = ocr_sources()
    with ThreadPoolExecutor(max_workers=4) as pool:
        blocks = pool.map(lambda p: acquire(*p, index, download), pending)
        for (key, row), blob in zip(pending, blocks, strict=True):
            row["image_sha256"] = nd.digest(blob)
            if seen.accept(row, *nd.describe(blob)) != "eligible":
                raise ValueError("Preselected supplementary image conflicts with prior data")
    if len(seen.hashes) != old+180 or len(seen.pixels) != old+180:
        raise ValueError("Incomplete independent population")
    result = dict(version="fresh_v1", parent=PARENT, pilots=list(nd.PRIOR.values()),
                  exclusions=audit(seen.thumbs, old), excluded_from_cache=rejected,
                  acquisition=selection, source_sha256=nd.MANIFESTS, shards=[],
                  supplemental_images=dict(Counter(k for k, _ in pending)))
    for key, row in kept+pending:
        src = nd.DEST if row["image_sha256"] in records else DEST/"source"
        name = row["image_path"]
        blob = (src/key/name).read_bytes()
        pix, _ = nd.describe(blob)
        row.update(width=pix[0], height=pix[1], pixel_sha256=pix[2], image_path=f"{key}/{name}")
        nd.frozen(DEST/key/name, blob, verify)
    private = []
    for n, group in enumerate(allocate(kept+pending), 1):
        data, rows = nd.pack(DEST, group, "fresh", n)
        path = DEST/"upload"/"fresh"/f"fresh-{n:02d}.zip"
        stamp = nd.digest(data)
        nd.frozen(path, data, verify)
        if nd.read_shard(path, stamp) != [{k: r[k] for k in nd.PUBLIC_KEYS} for r in rows]:
            raise ValueError("Blind pack verification failed")
        result["shards"].append(dict(path=path.relative_to(DEST).as_posix(),
                                     sha256=stamp, bytes=len(data), images=len(group), questions=len(rows)))
        private.extend(rows)
    if (len(private) != 300 or len({r["uid"] for r in private}) != 300
            or len({nd.norm(r["question"]) for r in private}) != 300):
        raise ValueError("Unexpected number of unique questions")
    refs = b"".join(nd.encode(r) for r in private)
    nd.frozen(DEST/"local/fresh.jsonl", refs, verify)
    by_dataset = {}
    for ds in nd.SOURCES.values():
        batch = [r for r in private if r["dataset"] == ds]
        by_dataset[ds] = dict(questions=len(batch), images=len({r["image_sha256"] for r in batch}),
                              types=dict(Counter(r["type"] for r in batch)),
                              digit_masked_matches=sum(caption(r["question"]) in templates for r in batch))
    result["splits"] = dict(fresh=dict(questions=300, images=180, references_sha256=nd.digest(refs),
                                       by_dataset=by_dataset))
    blob = nd.encode(result)
    if nd.digest(blob) != MANIFEST_SHA:
        raise ValueError("Unexpected release hash. Do not use these inputs.")
    nd.frozen(DEST/"manifest.json", blob, verify)
    print("Manifest", nd.digest(blob))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    cli = parser.add_mutually_exclusive_group()
    cli.add_argument("--prepare", action="store_true", help="Check original metadata and select files offline")
    cli.add_argument("--download", action="store_true", help="Fetch missing public training images only")
    cli.add_argument("--verify", action="store_true", help="Offline, read-only byte rebuild")
    build(**vars(parser.parse_args()))
