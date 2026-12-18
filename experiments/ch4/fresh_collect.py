"""Validate only fresh_v1. Separate pre-decision features from local answer scoring."""
from collections import Counter
from io import BytesIO
import json
import re
from zipfile import ZipFile

import numpy as np

from experiments.ch4 import fresh_data as fd, fresh_probe as fr, natural_format as fmt
from experiments.ch4 import natural_score as ns, robust_replay as r
from experiments.ch4.budget_pilot import digest
from experiments.ch4.budget_report import _unique


FILES = tuple(f"fresh-{i:02d}.zip" for i in range(1, 4))
TAGS = ("split", "official_split", "uid", "shard", "index", "dataset", "question",
        "group_id", "image_sha256", "pixel_sha256")
FP = fr.fp


def release():
    data = (fd.DEST/"manifest.json").read_bytes()
    if digest(data) != fd.MANIFEST_SHA:
        raise ValueError("Changed fresh release")
    manifest = json.loads(data, object_pairs_hook=_unique)
    exports = json.loads((fd.DEST/"local/exports.json").read_bytes(), object_pairs_hook=_unique)
    if (manifest["version"] != "fresh_v1" or tuple(FP.LABELS) != ns.LABELS or ns.SOURCES != r.SOURCES
            or [s["path"] for s in manifest["shards"]] != ["upload/fresh/"+name for name in FILES]
            or not isinstance(exports, dict) or set(exports) != set(FILES)
            or any(not isinstance(v, str) or not re.fullmatch("[a-f0-9]{64}", v) for v in exports.values())):
        raise ValueError("Unexpected fresh inputs, exports or lane protocol")
    return manifest, exports


def metadata(manifest, *, answers):
    """The pinned local JSONL co-locates cohort metadata and references. Whitelist before routing."""
    blob = (fd.DEST/"local/fresh.jsonl").read_bytes()
    if digest(blob) != manifest["splits"]["fresh"]["references_sha256"]:
        raise ValueError("Changed fresh reference manifest")
    rows = []
    for line in blob.splitlines():
        row = json.loads(line, object_pairs_hook=_unique)
        rows.append(row if answers else {k: row[k] for k in TAGS})
    if len(rows) != 300:
        raise ValueError("Incomplete fresh population")
    return rows


def pair(z, q, sha, numeric):
    name = f"{q['index']:03d}."
    blob = z.read(name+"json")
    raw = json.loads(blob, object_pairs_hook=_unique)
    FP.check(raw, q, sha, numeric)
    ns.verify_cost(raw)
    if any(raw[k] != v for k, v in FP.limits.RUNTIME.items()):
        raise ValueError("Unexpected generation runtime")
    if any(lane.get("error") for lane in raw["results"].values()):
        raise ValueError("Failed lane in published archive")
    _, directory = FP.read_features(BytesIO(z.read(name+"npz")), blob, raw)
    early = fr.read_early(BytesIO(z.read(name+"early.npy")), raw)
    return raw, directory, early


def records(manifest, exports, *, answers):
    """All rows in original pack order. No selection based on predicted text or correctness."""
    tags = metadata(manifest, answers=answers)
    expected = [f"{i:03d}.{ext}" for i in range(100) for ext in fr.EXTENSIONS]
    seen, pixels, groups = {}, {}, {}
    for s, (name, shard) in enumerate(zip(FILES, manifest["shards"], strict=True), 1):
        pack = fd.DEST/shard["path"]
        items = FP.read_shard(pack, shard["sha256"])
        numeric = FP.limits.singleton_ids(items)
        part = tags[(s-1)*100:s*100]
        if Counter(v["dataset"] for v in part) != {src: 20 for src in ns.SOURCES}:
            raise ValueError("Unbalanced source counts")
        blob = (fd.DEST/"run"/name).read_bytes()
        if digest(blob) != exports[name]:
            raise ValueError("Changed fresh export "+name)
        with ZipFile(BytesIO(blob)) as z:
            if z.namelist() != expected or any(m.file_size > 2**20 for m in z.infolist()):
                raise ValueError("Incomplete, reordered or oversized fresh archive")
            for q, tag in zip(items, part, strict=True):
                i, image, ds = q["index"], q["image_sha256"], tag["dataset"]
                if (tag["split"] != "fresh" or tag["official_split"] != "train" or tag["shard"] != s
                        or tag["uid"] != f"fresh-{s:02d}-{i:03d}" or any(tag[k] != v for k, v in q.items())
                        or (ds == "TabMWP") != (i in numeric)):
                    raise ValueError("Question order, pack or prompt mismatch")
                raw, directory, early = pair(z, q, shard["sha256"], i in numeric)
                geom = raw["visual"], raw["anchors"], raw["pages"]
                group = ds, str(tag["group_id"])
                pixel = tag["pixel_sha256"]
                binding = (s, group, pixel, geom)
                if (not tag["group_id"] or not pixel or seen.setdefault(image, binding) != binding
                        or pixels.setdefault(pixel, image) != image or groups.setdefault(group, image) != image):
                    raise ValueError("Crossed image, document, pixel or geometry identity")
                if answers:
                    yield tag, raw["results"]
                else:
                    yield tag, geom, directory, early
    if len(seen) != 180:
        raise ValueError("Incomplete image population")


def blind():
    """Return the same feature layout and group identities as risk_policy.population, without y."""
    from experiments.ch4.risk_policy import colours

    manifest, exports = release()
    tags, geometry, directory, early = zip(*records(manifest, exports, answers=False), strict=True)
    colours_by_pack = []
    for s, shard in enumerate(manifest["shards"]):
        colours_by_pack.append(colours(fd.DEST/shard["path"], tags[100*s:100*(s+1)]))
    widths = [FP.probe.widths(*geom) for geom in geometry]
    k = np.array([[w[t] for t in ns.LABELS[:4]] for w in widths], dtype=int)
    n, a, p = np.asarray(geometry, dtype=np.int64).T
    base = (2*n+26*a)*2048+p*6208
    kv = base[:, None]+k*r.BYTES
    images = {}
    image = [images.setdefault(t["image_sha256"], len(images)) for t in tags]
    source = [ns.SOURCES.index(t["dataset"]) for t in tags]
    x = dict(length=np.log(n)[:, None], directory=np.asarray(directory, dtype=float),
             early=np.asarray(early, dtype=float), colour=np.concatenate(colours_by_pack), pages=p.astype(int))
    d = dict(k=k, kv=kv, image=np.asarray(image), source=np.asarray(source))
    groups = dict(images=sorted(images), pixels=sorted({t["pixel_sha256"] for t in tags}),
                  documents=sorted({r.fingerprint([t["dataset"], str(t["group_id"])]) for t in tags}))
    if any(not np.isfinite(v).all() or len(v) != 300 for v in x.values()):
        raise ValueError("Incomplete or invalid fresh features")
    return x, d, groups


def summarize(lanes, y, sources):
    n = len(lanes)
    amounts = [v["pcie_bytes"] for v in lanes]
    costs = [v["live_visual_kv_mb"] for v in lanes]
    widths = [v["k"] for v in lanes]
    return dict(correct=int(y.sum()), accuracy=float(y.mean()), n=n,
                truncated=sum(v["truncated"] for v in lanes),
                empty=sum(not v["prediction"].strip() for v in lanes),
                errors=sum(bool(v.get("error")) for v in lanes),
                mean_generated_tokens=sum(v["generated_tokens"] for v in lanes)/n,
                mean_answer_tokens=sum(len(v["tokens"]) for v in lanes)/n,
                mean_k=sum(widths)/n, peak_k=max(widths),
                mean_refill_mib=sum(amounts)/n/2**20, peak_refill_mib=max(amounts)/2**20,
                mean_kv_mib=sum(costs)/n, peak_kv_mib=max(costs),
                sources={ds: dict(correct=int(y[sources == ds].sum()), accuracy=float(y[sources == ds].mean()))
                         for ds in ns.SOURCES})


def grade():
    """Call only after sealing non-oracle assignments. Return four routing labels plus aggregates."""
    manifest, exports = release()
    rows = list(records(manifest, exports, answers=True))
    y = np.asarray([[fmt.grade(l["prediction"], l["truncated"], ref) for l in lanes.values()]
                    for ref, lanes in rows], dtype=int)
    if (y.shape != (300, 7) or not np.isin(y, (0, 1)).all()
            or any(hit and (lane["truncated"] or not lane["prediction"].strip())
                   for scores, (_, lanes) in zip(y, rows, strict=True)
                   for hit, lane in zip(scores, lanes.values(), strict=True))):
        raise ValueError("Invalid fresh answer vectors")
    sources = np.asarray([ref["dataset"] for ref, _ in rows])
    fixed = {label: summarize([lanes[label] for _, lanes in rows], y[:, j], sources)
             for j, label in enumerate(ns.LABELS)}
    summary = dict(manifest_sha256=fd.MANIFEST_SHA, exports=exports, fresh_script=fr.SCRIPT,
                   runtime=FP.limits.RUNTIME, questions=len(rows), generations=y.size, labels=ns.LABELS,
                   fixed=fixed, truncated=sum(v["truncated"] for v in fixed.values()),
                   empty=sum(v["empty"] for v in fixed.values()), errors=sum(v["errors"] for v in fixed.values()),
                   scope="Completed exported lanes only. No generation retry counts or online timings.",
                   outcomes=r.signature(dict(all_seven=y)))
    return y[:, :4].copy(), summary
