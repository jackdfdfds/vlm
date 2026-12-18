"""Import authenticated blind exports locally, keeping answers out of allocation."""
import argparse
import io
import json
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np

from experiments.ch4 import final_audit as audit, final_lock as lock, final_probe as probe
from experiments.ch4 import final_stats as stats, natural_score as ns, robust_replay as r
from experiments.ch4.budget_report import _unique

ROOT = lock.ROOT
REGISTRATION = "95578899b6825a45ef0803e0ae59ef6ad907248753d718d0e23c6493fe697dbd"
AUDIT = "e96a99a6ee7285833ec326bea51c107023124c271a687d7b4e895d4738645d46"
WEIGHTS = "e13cccd127544c2053badc529a8b6dc58ddc9815aa831b8735392b50237c76dd"
PINS = {"final_probe": "42d2bae6ffd8125d0944d1d2b27fd5dd01820b6f562a60858f5585811de49780",
        "final_audit": "fa99421ab31a565c8afdbe1653ea322c84cd2799c6864e1df8354137199bce50",
        "final_stats": "c7038b5ad6eda9e238751b2b81e7f2487b2f45b4dfd3e7c628176ebf18e47c2a"}


def code(module):
    return r.sha(Path(module.__file__).read_bytes().replace(b"\r\n", b"\n"))


def pinned(path, sha):
    blob = path.read_bytes()
    if r.sha(blob) != sha:
        raise ValueError("Changed evidence: "+path.name)
    return json.loads(blob, object_pairs_hook=_unique)


def provenance():
    arrays, thresholds, stamp = lock.load()
    if stamp != REGISTRATION or tuple(probe.LABELS) != ns.LABELS or any(
            code(m) != PINS[Path(m.__file__).stem] for m in (audit, probe, stats)):
        raise ValueError("Changed registered protocol or scripts")
    model = pinned(ROOT/"weights.json", WEIGHTS)
    checks = pinned(ROOT/"audit.json", AUDIT)
    if (model["repo"] != "Qwen/"+probe.p.MODEL or model["revision"] != probe.p.REVISION
            or len(model["shards"]) != 5 or checks["manifest_sha256"] != ns.MANIFEST_SHA):
        raise ValueError("Model or population differs from registration")
    return arrays, thresholds, dict(registration=stamp, model=model, audit=checks, audit_sha256=AUDIT)


def exported(blob, name, log):
    stamp = r.sha(blob)
    for line in log.splitlines():
        if line.split() == ["Export", "run/"+name, stamp, str(len(blob))]:
            return stamp
    raise ValueError("Result archive not found in export log or digest differs")


def pair(archive, q, sha, numeric):
    stem = f"{q['index']:03d}"
    blob, features = (archive.read(stem+ext) for ext in (".json", ".npz"))
    raw = json.loads(blob, object_pairs_hook=_unique)
    probe.check(raw, q, sha, numeric)
    ns.verify_cost(raw)
    _, x = probe.read_features(io.BytesIO(features), blob, raw)
    runtime = {k: raw[k] for k in ("gpu", "pytorch", "transformers")}
    stamp = [r.sha(blob), r.sha(features)]
    return raw, x, runtime, stamp


def members(archive, start, stop):
    expected = [f"{i:03d}.{ext}" for i in range(start, stop) for ext in ("json", "npz")]
    if (archive.namelist() != expected or any(m.file_size > 2**20 for m in archive.infolist())):
        raise ValueError("Unexpected exported files or sizes")


def archive_rows(name, blob, log):
    """Check without parsing any references. Accept a full shard or a recovery interval."""
    match = re.fullmatch(r"(holdout-0[123])(?:_(\d+)_(\d+))?\.zip", name)
    if not match:
        raise ValueError("Unexpected filename")
    stem, begin, end = match.groups()
    start, stop = int(begin or 0), int(end or 100)
    if not 0 <= start < stop <= 100:
        raise ValueError("Bad checkpoint range")
    checksum = exported(blob, name, log)
    path = "upload/holdout/"+stem+".zip"
    sha, = [v["sha256"] for v in ns.manifest()["shards"] if v["path"] == path]
    qs = probe.read_shard(ns.BASE/path, sha)
    numeric = probe.limits.singleton_ids(qs)
    rows, hashes = [], []
    with ZipFile(io.BytesIO(blob)) as z:
        members(z, start, stop)
        for q in qs[start:stop]:
            i = q["index"]
            raw, x, runtime, stamp = pair(z, q, sha, i in numeric)
            if rows and runtime != environment:
                raise ValueError("Mixed generation environments")
            environment = runtime
            rows.append((q, raw, x))
            hashes.append(stamp)
    return rows, dict(runtime=environment, pack=sha, archive=checksum, outputs=r.fingerprint(hashes))


def verify(name, log_path):
    if Path(name).name != name:
        raise ValueError("Pass only a filename")
    target = ROOT/name
    temp = target.with_suffix(".zip.part")
    blob = (temp if temp.exists() else target).read_bytes()
    rows, info = archive_rows(name, blob, log_path.read_text(encoding="utf8"))
    if temp.exists():
        if target.exists() and target.read_bytes() != blob:
            raise ValueError("Refusing to replace a different export")
        if not target.exists():
            temp.replace(target)
    return rows, info


def blind_data(rows, tags):
    """Keep only pre-decision inputs. No generated text, lengths or correctness."""
    images, source, tasks, questions, visual, k, kv, x = {}, [], [], [], [], [], [], []
    image = []
    for (q, raw, descriptor), tag in zip(rows, tags, strict=True):
        if (any(tag[key] != v for key, v in q.items())
                or (tag["dataset"] == "TabMWP") != (raw["protocol"] == "number_64")):
            raise ValueError("Unbound metadata or prompt mismatch")
        image.append(images.setdefault(q["image_sha256"], len(images)))
        source.append(r.SOURCES.index(tag["dataset"]))
        tasks.append(tag["type"])
        questions.append(q["question"])
        n, a, p = raw["visual"], raw["anchors"], raw["pages"]
        visual.append(n)
        widths = probe.probe.widths(n, a, p)
        k.append([widths[label] for label in ns.LABELS])
        kv.append([(2*n+26*(a+4*widths[label]))*2048+(0 if label == "F" else p*6208)
                   for label in ns.LABELS])
        x.append(descriptor)
    d = dict(k=np.asarray(k), kv=np.asarray(kv), visual=np.asarray(visual), source=np.asarray(source),
             image=np.asarray(image), task=np.asarray(tasks), question=np.asarray(questions))
    features = dict(length=np.log(d["visual"])[:, None], directory=np.stack(x),
                    source=np.eye(len(r.SOURCES))[d["source"]])
    return d, features


def collect():
    arrays, thresholds, evidence = provenance()
    rows, exports = [], {}
    for i in range(1, 4):
        name = f"holdout-{i:02d}.zip"
        chunk, exports[name] = verify(name, ROOT/"generation-3.log")
        rows.extend(chunk)
    if len(rows) != 300 or len({r.fingerprint(v["runtime"]) for v in exports.values()}) != 1:
        raise ValueError("Incomplete or mixed-runtime population")
    # The local manifest binds source/type to each public question. Project immediately.
    keys = ("dataset", "type", "question", "image_sha256", "index")
    tags = [{k: row[k] for k in keys} for row in audit.references("holdout")]
    d, features = blind_data(rows, tags)
    pred = lock.predict(arrays, features, thresholds)
    evidence.update(exports=exports, blind_inputs=r.signature(d), features=r.signature(features),
                    predictions=r.signature(pred), log_sha256=r.sha((ROOT/"generation-3.log").read_bytes()))
    return d, pred, evidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    parser.add_argument("--log", default="generation.log")
    args = parser.parse_args()
    provenance()
    records, evidence = verify(args.archive, ROOT/args.log)
    print("Verified", len(records), "questions", len(records)*7, "lanes", evidence)
