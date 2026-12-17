"""Reproduce the 50-image held-out ChartQA train_human expansion.

Run python -m experiments.ch4.sample_chart from the repository root. The pairs
were chosen manually from question wording before running any pilot predictor
on these images. IDs below are zero-based rows in the pinned official file.
"""
from concurrent.futures import ThreadPoolExecutor
import io
import json
import re
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import urlopen
import zipfile

from PIL import Image

from experiments.ch4.budget_pilot import MANIFESTS, ROOT, digest, read_pack


BASE = "https://raw.githubusercontent.com/vis-nlp/ChartQA/main/ChartQA%20Dataset/train/"
URL = BASE + "train_human.json"
ANNOTATION_SHA = "4eaaa03e406dbbbe43caff925dbec9930b87fadba960f1c2ab30a5def287c384"
MANIFEST_SHA = "e0b6240d0ae4d7e04badeca92c24382c73c5615788b77ba1f779e94be1784465"

# Excluded on visual review of the source charts before any model evaluation.
# 1766/1767: only one plotted urban point exceeds 20%, not the reported three.
# 3816/3817: 2010 (55%) is below 2012 (57%), contradicting the comparison.
# 4428/4429: 2005 (32,725) is below 2006 (41,408), contradicting the comparison.
# 5470/5471: platform categories are not a time axis.
# 5922/5923: the GDP threshold question leaves the stacked components unspecified.
# 6120/6121: the plotted quantities are revenues, while the question counts people.
# 6240/6241: the 2013/14 gray bar is 5.5, contradicting "all below 4".

# Each pair starts with a comparison, ordering, or trend question. The second
# asks for a displayed field or a multi-item count, difference, average, etc.
READ = (
    (303, 302), (777, 776), (975, 974), (1799, 1798), (2227, 2226),
    (2301, 2300), (2513, 2512), (2597, 2596), (2993, 2992), (3481, 3480),
    (3813, 3812), (1013, 1012), (3819, 3818), (4037, 4036), (4039, 4038),
    (4219, 4218), (4371, 4370), (4395, 4394), (1231, 1230), (7323, 7322),
    (1379, 1378), (1935, 1934), (3103, 3102), (3997, 3996), (5071, 5070),
)
COMPLEX = (
    (372, 373), (452, 453), (3263, 3262), (5086, 5087), (3950, 3951),
    (5238, 5239), (6116, 6117), (5730, 5731), (6484, 6485), (6486, 6487),
    (1646, 1647), (7246, 7247), (1774, 1775), (1822, 1823), (1904, 1905),
    (3254, 3255), (3314, 3315), (3856, 3857), (4090, 4091), (4460, 4461),
    (4654, 4655), (4662, 4663), (5436, 5437), (7312, 7313), (7064, 7065),
)


def fetch(url):
    for attempt in range(4):
        try:
            with urlopen(url, timeout=35) as response:
                return response.read()
        except (URLError, TimeoutError, ConnectionError) as exc:
            if attempt == 3 or (isinstance(exc, HTTPError) and exc.code == 404):
                raise RuntimeError(f"Failed to read {url}") from exc
            time.sleep(2**attempt)


def pixels(blob):
    with Image.open(io.BytesIO(blob)) as image:
        image.load()
        return (*image.size, digest(image.convert("RGB").tobytes()))


def question(rows, i, task):
    r = rows[i]
    value = r["label"]
    if not isinstance(value, str) or not value.strip() or not r["query"].strip():
        raise ValueError(f"Invalid reference or question at row {i}")
    form = "short_text"
    if value.lower() in ("yes", "no"):
        form = "yes_no"
    elif re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", value):
        form = "numeric_or_year"
    return dict(row_0based=i, question_id=f"chartqa-train-human-{i}", question=r["query"],
                reference=value, answer_form=form, type=task)


def sample(root=ROOT):
    # Compare both the official names and the encoded and decoded image bytes.
    first, expected = MANIFESTS[0]
    original = (root/first).read_bytes()
    if digest(original) != expected:
        raise ValueError("Unexpected original ChartQA manifest")
    old = {json.loads(line)["image_id"] for line in original.splitlines()}
    items, _ = read_pack(root/"inputs.zip")
    hashes = {item["image_sha256"] for item in items}
    with zipfile.ZipFile(root/"inputs.zip") as pack:
        decoded = {pixels(pack.read(h)) for h in hashes}
    out = root/"expansion/chart"
    manifest = out/"manifest.jsonl"
    previous = manifest.read_bytes() if manifest.is_file() else b""
    if digest(previous) == MANIFEST_SHA:
        rows = [json.loads(line) for line in previous.splitlines()]
        for r in rows:
            path = out/r["image_path"]
            if not path.is_file() or digest(path.read_bytes()) != r["image_sha256"]:
                data = fetch(r["image_url"])
                if digest(data) != r["image_sha256"]:
                    raise ValueError("Unexpected ChartQA image revision")
                path.write_bytes(data)
        print("Verified 50 ChartQA images and 100 questions. Manifest SHA256", MANIFEST_SHA)
        return
    data = fetch(URL)
    if digest(data) != ANNOTATION_SHA:
        raise ValueError("Unexpected ChartQA human annotation revision")
    rows = json.loads(data)
    pairs = [(i, j, kind) for kind, group in (("read", READ), ("complex", COMPLEX)) for i, j in group]
    pairs.sort(key=lambda t: digest(f"chartqa-2-{t[0]}".encode()))
    if len(pairs) != 50 or len({u for i, j, _ in pairs for u in (i, j)}) != 100:
        raise ValueError("Expected 100 distinct questions")
    records = []
    for order, (i, j, kind) in enumerate(pairs):
        name = rows[i]["imgname"]
        a, b = question(rows, i, "trend"), question(rows, j, kind)
        if (not re.fullmatch(r"[a-zA-Z0-9_-]+\.png", name) or name != rows[j]["imgname"]
                or name in old or a["question"].casefold() == b["question"].casefold()):
            raise ValueError(f"Bad or overlapping image at row {i}")
        old.add(name)
        records.append(dict(dataset="ChartQA", split="train", source="human", image_id=name,
                            image_path=name, annotation_url=URL, annotation_sha256=ANNOTATION_SHA,
                            image_url=BASE+"png/"+quote(name), pair_design=f"trend_vs_{kind}",
                            pair_design_source="manual_preselection",
                            questions=[b, a] if order % 2 else [a, b]))
    cached = {r["image_path"]: r["image_sha256"] for r in map(json.loads, previous.splitlines())}

    def read_image(r):
        path = out/r["image_path"]
        if path.is_file():
            data = path.read_bytes()
            if digest(data) == cached.get(path.name):
                return data
        return fetch(r["image_url"])

    with ThreadPoolExecutor(max_workers=6) as pool:
        images = list(pool.map(read_image, records))
    for r, blob in zip(records, images):
        signature = pixels(blob)
        sha = digest(blob)
        if not blob.startswith(b"\x89PNG\r\n\x1a\n") or signature in decoded or sha in hashes:
            raise ValueError(f"Duplicate or invalid PNG {r['image_id']}")
        decoded.add(signature)
        hashes.add(sha)
        r.update(image_sha256=sha, width=signature[0], height=signature[1])
    payload = "".join(json.dumps(r, ensure_ascii=False, separators=(",", ":"))+"\n"
                      for r in records).encode("utf8")
    if digest(payload) != MANIFEST_SHA:
        raise ValueError("Recreated manifest differs from the frozen selection")
    out.mkdir(parents=True, exist_ok=True)
    for r, blob in zip(records, images):
        path = out/r["image_path"]
        if not path.is_file() or digest(path.read_bytes()) != r["image_sha256"]:
            path.write_bytes(blob)
    manifest.write_bytes(payload)
    print("ChartQA train_human: 50 images, 100 questions. Manifest SHA256", digest(payload))


if __name__ == "__main__":
    sample()
