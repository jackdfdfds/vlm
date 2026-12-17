"""Prepare 300 held-out questions, independently of all learned probabilities.

Run each sample_* module first. Only the images, question text and opaque
indices/hashes enter inputs.zip. Keep references and all manifests local.
"""
from collections import Counter
import io
import json
from pathlib import Path
import random
from zipfile import ZipFile, ZipInfo

import numpy as np
from PIL import Image

from experiments.ch4.budget_pilot import PUBLIC_KEYS, ROOT, digest, read_sources


SOURCES = {"chart": "ChartQA", "vqa": "VQAv2", "table": "TabMWP"}


def identity(blob):
    with Image.open(io.BytesIO(blob)) as image:
        rgb = image.convert("RGB")
        small = np.asarray(rgb.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
        return (rgb.size, digest(rgb.tobytes())), small[:, 1:] > small[:, :-1]


def collect(base):
    old, old_images = read_sources(base)
    ids = {(r["dataset"], r["image_id"]) for r in old}
    hashes = set(old_images)
    fingerprints = [identity(blob) for blob in old_images.values()]
    unique = {p for p, _ in fingerprints}
    if len(unique) != 32:
        raise ValueError("Duplicate pilot")
    sources, images, tasks, manifests = {}, {}, Counter(), {}
    nearest, nearest_old = 64, 64
    pairs = set()
    rng = random.Random(20261217)
    for folder, name in SOURCES.items():
        directory = base/"expansion"/folder
        data = (directory/"manifest.jsonl").read_bytes()
        manifests[name] = digest(data)
        source = []
        for line in data.decode("utf8").splitlines():
            record = json.loads(line)
            filename = record["image_path"]
            if Path(filename).name != filename or record["split"] != "train" or record["dataset"] != name:
                raise ValueError("Invalid train image")
            blob = (directory/filename).read_bytes()
            sha = digest(blob)
            identifier = (name, record["image_id"])
            pixels, dh = identity(blob)
            if (sha != record["image_sha256"] or sha in hashes or pixels in unique or identifier in ids):
                raise ValueError("Mismatched or repeated image")
            nearest = min(nearest, min(int((dh != other).sum()) for _, other in fingerprints))
            nearest_old = min(nearest_old, min(int((dh != other).sum()) for _, other in fingerprints[:32]))
            fingerprints.append((pixels, dh))
            unique.add(pixels)
            ids.add(identifier)
            hashes.add(sha)
            images[sha] = blob
            batch = []
            for q in record["questions"]:
                question = q["question"].strip()
                key = (sha, " ".join(question.casefold().split()))
                form = {"text": "short_text", "numeric": "numeric_or_year"}.get(
                    q["answer_form"], q["answer_form"])
                if (not question or not str(q["reference"]).strip() or key in pairs
                        or form not in ("short_text", "yes_no", "numeric_or_year", "ordered_values")
                        or q["type"] not in ("trend", "read", "scene", "complex")
                        or len(q.get("answers", [])) != (10 if name == "VQAv2" else 0)):
                    raise ValueError(f"Bad question or reference for {filename}")
                pairs.add(key)
                tasks[q["type"]] += 1
                batch.append(dict(image_sha256=sha, question=question, dataset=name,
                                  image_id=record["image_id"], source=record["source"], task=q["type"],
                                  answer_form=form, answer=str(q["reference"]), answers=q.get("answers", [])))
            if len(batch) != 2:
                raise ValueError("Expected two questions per image")
            source.append(batch)
        if len(source) != 50:
            raise ValueError("Expected 50 images per source")
        rng.shuffle(source)
        sources[name] = source
    rows = []
    # Every six consecutive questions draw one image pair from each source.
    for i in range(50):
        blocks = [items[i] for items in sources.values()]
        rng.shuffle(blocks)
        for pair in blocks:
            for row in pair:
                rows.append(dict(index=len(rows), **row))
    return rows, images, dict(questions=len(rows), images=len(images), by_task=dict(tasks),
                              manifest_sha256=manifests, min_dhash_all_new_pairs=nearest,
                              min_dhash_vs_pilot=nearest_old)


def prepare(base=ROOT):
    rows, images, audit = collect(base)
    folder = base/"expansion"
    public = [{k: r[k] for k in PUBLIC_KEYS} for r in rows]
    content = io.BytesIO()
    with ZipFile(content, "w") as archive:
        archive.writestr(ZipInfo("inputs.json"), json.dumps(public).encode())
        for sha, blob in images.items():
            archive.writestr(ZipInfo(sha), blob)
    with ZipFile(content) as archive:
        if (len(archive.namelist()) != 151 or json.loads(archive.read("inputs.json")) != public
                or any(digest(archive.read(sha)) != sha for sha in images)):
            raise ValueError("Failed blind export verification")
    packed = content.getvalue()
    audit["pack_sha256"] = digest(packed)
    private = dict(rows=rows, **audit)
    payloads = {"inputs.zip": packed, "references.json": (json.dumps(private)+"\n").encode()}
    for name, data in payloads.items():
        target = folder/name
        if target.exists() and target.read_bytes() != data:
            raise ValueError(f"Would replace frozen {name}")
    for name, data in payloads.items():
        target = folder/name
        if not target.exists():
            temp = target.with_suffix(".tmp")
            temp.write_bytes(data)
            temp.replace(target)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    prepare()
