"""Build paired natural DocVQA examples from two pinned public training shards.

Run python -m experiments.ch4.natural_doc with requests, pyarrow and Pillow.
These 180 candidates are sampled within two shards, not the full training set.
The cached source parquet files are only needed to rebuild the local sample.
"""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import combinations
from io import BytesIO
import json
from pathlib import Path
import re
from time import sleep

from PIL import Image


DEST = Path("outputs/raw/budget/natural_v1/doc")
REPO = "pixparse/docvqa-single-page-questions"
REVISION = "13619c00b32b50729b6e50b4bb0aa4b355698f3f"
SOURCE = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/data/"
SHARDS = {
    "train-00000-of-00036.parquet": (
        232740446, "832ea672f4e6b9d893ebae033a05d85f8c9b029ad28fe16ad93da4ca7614bd6d"),
    "train-00018-of-00036.parquet": (
        293579714, "7d6839043dcd1a6a523f8a0ad57db36ac163a2e362f5b25e5578b4e8105cf254"),
}
BLOCK = 8 << 20
MANIFEST_SHA = "5b46f21e4ff56229ba059280f80e7bdf10a9ca211f767fbf0950275ee8514939"


def digest(data):
    return sha256(data).hexdigest()


def check(path, expected):
    with path.open("rb") as f:
        h = sha256()
        for part in iter(lambda: f.read(BLOCK), b""):
            h.update(part)
    if h.hexdigest() != expected:
        raise ValueError(f"Unexpected DocVQA shard checksum at {path}")


def download(root, shard):
    """Cache one training shard with resumable byte ranges, then verify the pinned LFS hash."""
    cache = root / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    size, expected = SHARDS[shard]
    target = cache / shard
    if target.exists():
        check(target, expected)
        return target
    import requests

    def get(start):
        end = min(start + BLOCK, size) - 1
        path = cache / f"{shard}.{start:09d}.part"
        if path.exists() and path.stat().st_size == end - start + 1:
            return path
        for attempt in range(4):
            try:
                with requests.get(SOURCE + shard, headers={"Range": f"bytes={start}-{end}"},
                                  timeout=(15, 70), stream=True) as response:
                    response.raise_for_status()
                    if (response.status_code != 206 or
                            response.headers.get("Content-Range") != f"bytes {start}-{end}/{size}"):
                        raise ValueError("Unexpected DocVQA content range")
                    data = response.content
                    if len(data) != end - start + 1:
                        raise IOError("Incomplete DocVQA range")
                path.write_bytes(data)
                return path
            except (requests.RequestException, OSError, ValueError):
                if attempt == 3:
                    raise RuntimeError(f"Failed downloading training bytes {start}-{end}") from None
                sleep(2**attempt)

    with ThreadPoolExecutor(max_workers=4) as pool:
        paths = list(pool.map(get, range(0, size, BLOCK)))
    tmp = target.with_suffix(".tmp")
    with tmp.open("wb") as f:
        for chunk in paths:
            f.write(chunk.read_bytes())
    try:
        check(tmp, expected)
    except ValueError:
        # A corrupt, full-length cached range would otherwise be reused forever.
        for chunk in paths:
            chunk.unlink()
        raise
    tmp.replace(target)
    for chunk in paths:
        chunk.unlink()
    return target


def ordered(value):
    return digest(f"docvqa-20261218-{value}".encode())


def normalized(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def pair_documents(rows):
    """Keep one same-page pair per UCSF document. Several doc_id values can share a document."""
    documents = defaultdict(lambda: defaultdict(list))
    seen = set()
    for row in rows:
        meta = row["other_metadata"]
        doc, page = meta["ucsf_document_id"], meta["image"]
        qid = row["question_id"]
        if (row["data_split"] != "train" or qid in seen or
                not re.fullmatch(r"[a-zA-Z0-9]+_\d+\.png", page) or
                page != f"{doc}_{meta['ucsf_document_page_no']}.png"):
            raise ValueError(f"Unexpected DocVQA record at question {qid}")
        seen.add(qid)
        if (normalized(row["question"]) and row["answers"] and
                all(a.strip() for a in row["answers"])):
            documents[doc][page].append(row)

    used_text = set()
    for doc in sorted(documents, key=ordered):
        options = []
        for page, items in documents[doc].items():
            for a, b in combinations(sorted(items, key=lambda q: ordered(q["question_id"])), 2):
                texts = {normalized(q["question"]) for q in (a, b)}
                if len(texts) != 2 or texts & used_text:
                    continue
                if set(map(normalized, a["answers"])) & set(map(normalized, b["answers"])):
                    continue
                options.append((page, a, b))
        if options:
            page, a, b = min(options, key=lambda t: ordered((t[1]["question_id"], t[2]["question_id"])))
            used_text.update(normalized(q["question"]) for q in (a, b))
            yield doc, page, (a, b)


def selected_images(paths, selected):
    """Read only image and ID columns. Ignore the large OCR features in the release."""
    import pyarrow.parquet as pq
    expected = {q["question_id"]: page for _, page, pair in selected for q in pair}
    images = {}
    for path in paths:
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(batch_size=24, columns=["question_id", "image"]):
            for row in batch.to_pylist():
                page = expected.pop(row["question_id"], None)
                if page is None:
                    continue
                image = row["image"]
                if image["path"] != page or image["bytes"] != images.setdefault(page, image["bytes"]):
                    raise ValueError(f"Image mismatch within DocVQA pair {page}")
    if expected:
        raise ValueError("Missing DocVQA image")
    return images


def freeze(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Conflicting DocVQA candidate at {path}")
    else:
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(data)
        tmp.replace(path)


def build(root=DEST):
    import pyarrow.parquet as pq
    columns = ["question_id", "question", "answers", "data_split", "other_metadata"]
    rows, paths = [], []
    for shard in SHARDS:
        path = download(root, shard)
        paths.append(path)
        rows.extend(dict(row, shard=shard, row_id=i) for i, row in
                    enumerate(pq.ParquetFile(path).read(columns=columns).to_pylist()))
    selected = list(pair_documents(rows))[:180]
    if len(selected) != 180:
        raise ValueError(f"Only {len(selected)} document pairs")
    images = selected_images(paths, selected)
    records, pixel_ids = [], set()
    for doc, page, pair in selected:
        blob = images[page]
        with Image.open(BytesIO(blob)) as im:
            key = (im.size, digest(im.convert("RGB").tobytes()))
            if im.format != "PNG" or key in pixel_ids:
                raise ValueError(f"Unexpected or repeated document scan {page}")
            width, height = im.size
        pixel_ids.add(key)
        questions = [dict(question_id=r["question_id"], question=r["question"].strip(),
                          reference=r["answers"][0].strip(), answers=r["answers"],
                          type="document", row_0based=r["row_id"], shard=r["shard"]) for r in pair]
        records.append(dict(dataset="DocVQA", split="train", image_id=page, group_id=doc,
                            image_path=page, image_sha256=digest(blob), width=width, height=height,
                            source=SOURCE + pair[0]["shard"], questions=questions))
    payload = "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in records).encode()
    if digest(payload) != MANIFEST_SHA:
        raise ValueError("DocVQA train candidate set differs from frozen selection")
    for page, blob in images.items():
        freeze(root / page, blob)
    freeze(root / "manifest.jsonl", payload)
    print(f"DocVQA train: {len(records)} documents, {2*len(records)} questions, SHA256 {digest(payload)}")


if __name__ == "__main__":
    build()
