"""Rebuild the 150 paired TextVQA candidates with python -m experiments.ch4.natural_text.

Only official training questions are used. Read the central directory and the
selected image entries by HTTP range so the 7 GB ZIP need not be downloaded.
"""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from http.client import IncompleteRead
import io
import json
from pathlib import Path
import time
from urllib.request import Request, urlopen
from zipfile import ZipFile
from zlib import crc32

from PIL import Image


ROOT = Path("outputs/raw/budget/natural_v1/text")
LABELS = "https://dl.fbaipublicfiles.com/textvqa/data/TextVQA_0.5.1_train.json"
ARCHIVE = "https://dl.fbaipublicfiles.com/textvqa/images/train_val_images.zip"
LABEL_SHA = "95f5c407db56cba56a177799dcd685a7cc0ec7c0d851b59910acf7786d31b68a"
INDEX_SHA = "7a6e427ace57cf62ae7bda6dc32c1cfac4a01df86e733b8e45d54f593d87ba8a"
INDEX_START, END = 7069594576, 7072297970


def fetch(url, span=None):
    req = Request(url)
    if span:
        start, stop = span
        req.add_header("Range", f"bytes={start}-{stop-1}")
    for attempt in range(4):
        try:
            with urlopen(req, timeout=40) as response:
                if span and (response.status != 206 or
                             response.headers.get("Content-Range") != f"bytes {start}-{stop-1}/{END}"):
                    raise ValueError("Server did not honor the requested byte range")
                data = response.read()
                if span and len(data) != stop-start:
                    raise OSError("Short response")
                return data
        except (OSError, IncompleteRead):
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def pinned(path, expected, url, span=None):
    data = path.read_bytes() if path.exists() else fetch(url, span)
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"Unexpected source revision or corrupt file: {path}")
    if not path.exists():
        save(path, data)
    return data


def choose(labels, count=150):
    if (labels["dataset_name"], labels["dataset_type"], labels["dataset_version"]) != (
            "textvqa", "train", "0.5.1"):
        raise ValueError("Expected TextVQA training v0.5.1")
    pairs = defaultdict(list)
    for item in labels["data"]:
        if item["set_name"] != "train" or len(item["answers"]) != 10:
            raise ValueError("Invalid training annotation")
        gold, votes = Counter(item["answers"]).most_common(1)[0]
        if votes >= 8 and gold.strip().lower() not in {
                "", "yes", "no", "n/a", "unanswerable", "unknown", "unreadable", "none", "nothing"}:
            pairs[item["image_id"]].append(dict(question_id=item["question_id"],
                question=item["question"], answers=item["answers"], reference=gold, type="ocr"))
    def rank(key):
        return sha256(("ch4-text-20261218:"+key).encode()).digest()

    used = set()
    selected = {}
    for image_id in sorted(pairs, key=rank):
        pair = pairs[image_id]
        wording = {" ".join(q["question"].casefold().split()) for q in pair}
        if len(pair) != 2 or len(wording) != 2 or not all(wording) or wording & used:
            continue
        if len({q["reference"].casefold().strip() for q in pair}) != 2:
            continue
        used.update(wording)
        selected[image_id] = pair
        if len(selected) == count:
            return selected
    raise ValueError("Too few training pairs")


class SparseZip(io.RawIOBase):
    """Expose the original offsets to zipfile, loading one JPEG member at a time."""
    def __init__(self, index):
        self.index = index
        self.start = self.pos = 0
        self.member = b""

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = (0, self.pos, END)[whence] + offset
        return self.pos

    def read(self, size=-1):
        base, data = (INDEX_START, self.index) if self.pos >= INDEX_START else (self.start, self.member)
        stop = END if size < 0 else min(self.pos+size, END)
        if self.pos < base or stop > base+len(data):
            raise ValueError("Read outside the requested ZIP entry")
        begin, self.pos = self.pos, stop
        return data[begin-base:stop-base]


def build(root=ROOT):
    cache = root/"cache"
    cache.mkdir(parents=True, exist_ok=True)
    labels = json.loads(pinned(cache/"TextVQA_0.5.1_train.json", LABEL_SHA, LABELS))
    selected = choose(labels)
    dims = {r["image_id"]: (r["image_width"], r["image_height"]) for r in labels["data"]}
    view = SparseZip(pinned(cache/"central-directory.bin", INDEX_SHA, ARCHIVE, (INDEX_START, END)))
    rows = []
    with ZipFile(view) as archive, ThreadPoolExecutor(max_workers=6) as pool:
        positions = sorted(i.header_offset for i in archive.infolist()) + [INDEX_START]
        stops = dict(zip(positions, positions[1:]))
        pending = {}
        for key in selected:
            info = archive.getinfo(f"train_images/{key}.jpg")
            if not (root/f"{key}.jpg").exists():
                span = info.header_offset, stops[info.header_offset]
                pending[key] = pool.submit(fetch, ARCHIVE, span)
        for key, pair in selected.items():
            path = root/f"{key}.jpg"
            info = archive.getinfo(f"train_images/{path.name}")
            if key in pending:
                view.start = info.header_offset
                view.member = pending.pop(key).result()
                data = archive.read(info)
            else:
                data = path.read_bytes()
            with Image.open(io.BytesIO(data)) as im:
                if (im.format != "JPEG" or im.size != dims[key] or crc32(data) != info.CRC
                        or len(data) != info.file_size):
                    raise ValueError(f"Image does not match training annotation or ZIP index: {key}")
                im.load()
            if not path.exists():
                save(path, data)
            rows.append(dict(dataset="TextVQA", split="train", image_id=key, group_id=key,
                image_path=path.name, image_sha256=sha256(data).hexdigest(), source=LABELS,
                archive=ARCHIVE, member=info.filename, width=dims[key][0], height=dims[key][1],
                questions=pair))
            if len(rows) % 25 == 0:
                print(f"Verified {len(rows)} training images", flush=True)
    manifest = root/"manifest.jsonl"
    payload = "".join(json.dumps(row, ensure_ascii=False)+"\n" for row in rows).encode()
    if manifest.exists() and manifest.read_bytes() != payload:
        raise ValueError("Selection differs from existing manifest")
    if not manifest.exists():
        save(manifest, payload)
    print(len(rows), "TextVQA pairs, manifest SHA256", sha256(payload).hexdigest())


if __name__ == "__main__":
    build()
