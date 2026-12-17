"""Rebuild the Chapter 4 paired VQA-v2 training sample. No model outputs are used.

From the repository root run python -m experiments.ch4.sample_vqa.
The two official source zips can be reused from the pilot's source cache.
"""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import io
import json
from pathlib import Path
import re
import time
from zipfile import ZipFile

from PIL import Image
import requests


BASE = Path("outputs/raw/budget")
DEST = BASE / "expansion/vqa"
ORIGIN = "https://s3.amazonaws.com/cvmlp/vqa/mscoco/vqa/"
IMAGES = "https://s3.amazonaws.com/images.cocodataset.org/train2014/"
SOURCES = {
    "questions": (ORIGIN + "v2_Questions_Train_mscoco.zip",
                  "05a64b6e2582d06d7585f5429674a9a33851878be1bff9f8668cdcf792df611e"),
    "annotations": (ORIGIN + "v2_Annotations_Train_mscoco.zip",
                    "fb101bcefe91422c543c2bb6d70af11eb3119d0ff745ae283d09acdf66250853"),
}
# All pilot VQA images, including the three unused download candidates.
EXCLUDED = {9, 30, 43697, 131197, 137045, 137918, 262146, 262204, 393317, 393403, 524386}
SEED = 42


def digest(data):
    return sha256(data).hexdigest()


def fetch(url):
    for attempt in range(4):
        try:
            response = requests.get(url, timeout=(10, 40))
            response.raise_for_status()
            return response.content
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def stream(kind):
    """Decode one JSON record at a time from the verified array in the official zip."""
    url, expected = SOURCES[kind]
    cached = BASE / "additional/source" / (kind + ".zip")
    blob = cached.read_bytes() if cached.exists() else fetch(url)
    if digest(blob) != expected:
        raise ValueError(f"Unexpected {kind} archive")
    decoder = json.JSONDecoder()
    with ZipFile(io.BytesIO(blob)) as z:
        name, = z.namelist()
        with io.TextIOWrapper(z.open(name), encoding="utf8") as f:
            buf = f.read(1 << 20).split(f'"{kind}": [', 1)[1]
            pos = 0
            while True:
                if len(buf) - pos < 8192:
                    buf = buf[pos:] + f.read(1 << 20)
                    pos = 0
                if buf[pos] == "]":
                    break
                record, pos = decoder.raw_decode(buf, pos)
                yield record
                if buf[pos:pos+2] == ", ":
                    pos += 2


def rank(*values):
    return digest(":".join(map(str, (SEED, *values))).encode("ascii"))


READ = re.compile(
    r"\b(?:what|which)\b.*\b(?:say|says|read|reads|written|printed|spelled)\b"
    r"|\b(?:what|which)\b.*\b(?:number|letter|word|letters|words|text|digits?)\b.*\b(?:on|in|shown|visible|displayed|does|is)\b"
)
SCENE = re.compile(r"^(?:what (?:colou?r|animal|sport|kind of animal|room|food)|is (?:it|the|this|there)|are (?:the|there))\b")
DETAIL = re.compile(r"\b(?:sign|read|says?|letters?|words?|text|number|brand|logo|writ\w*|clock|time|label|screen|name|many|much|count|price|printed|jersey|digits?)\b|\d")


def categorize(q, answer):
    s = q.casefold()
    if (re.match(r"^how many\b", s) and answer.isdigit() and 2 <= int(answer) <= 20
            and not re.search(r"\b(?:hours?|minutes?|years?|months?|dollars?|seconds?|days?|legs|wheels)\b", s)):
        return "count"
    if READ.search(s) and not s.startswith("what has ") and not re.search(
            r"\b(?:number of|how many|colou?rs?|language|shape|make|form|font|spell out)\b", s):
        if answer not in {"yes", "no", "nothing", "none", "unknown", "unreadable", "n/a", "can't tell"}:
            return "read"
    if SCENE.match(s) and not DETAIL.search(s) and not answer.isdigit():
        return "scene"
    return None


def candidates():
    # Both official arrays use the same image/question order. Check the join explicitly.
    grouped = defaultdict(lambda: defaultdict(list))
    for pos, (q, a) in enumerate(zip(stream("questions"), stream("annotations"), strict=True)):
        image, qid = q["image_id"], q["question_id"]
        if (image, qid) != (a["image_id"], a["question_id"]):
            raise ValueError(f"Unexpected question/annotation join at {pos}")
        if image in EXCLUDED:
            continue
        answers = [x["answer"] for x in a["answers"]]
        gold, votes = Counter(answers).most_common(1)[0]
        if (len(answers) != 10 or votes < 8 or not gold.strip() or gold != a["multiple_choice_answer"]
                or not q["question"].strip() or len(gold.split()) > 4):
            continue
        kind = categorize(q["question"], gold)
        if kind is None:
            continue
        form = "yes_no" if gold in {"yes", "no"} else "numeric" if gold.isdigit() else "text"
        grouped[image][kind].append(dict(
            row_0based=pos, question_id=qid, question=q["question"], reference=gold,
            answers=answers, answer_form=form, type="read" if kind == "read" else "scene"))
    return grouped


def pick():
    """Stratify count answers to avoid a dominant '2' baseline. No model filtering."""
    data = candidates()
    selected = []
    used = set(EXCLUDED)
    for kind in ("read", "count"):
        left = {2: 8, 3: 8, 4: 9}
        binary_left = 12 if kind == "read" else 13
        other_left = 25 - binary_left
        images = sorted((i for i, d in data.items() if i not in used and "scene" in d and kind in d),
                        key=lambda i: rank(kind, i))
        for image in images:
            ordinary = [q for q in data[image]["scene"]
                        if (binary_left if q["answer_form"] == "yes_no" else other_left)]
            if not ordinary:
                continue
            scene = min(ordinary, key=lambda q: rank("scene", q["question_id"]))
            detail = min(data[image][kind], key=lambda q: rank(kind, q["question_id"]))
            pair = [scene, detail]
            if pair[0]["reference"] == pair[1]["reference"]:
                continue
            if kind == "count":
                bucket = min(int(detail["reference"]), 4)
                if not left[bucket]:
                    continue
                left[bucket] -= 1
            if scene["answer_form"] == "yes_no":
                binary_left -= 1
            else:
                other_left -= 1
            selected.append((image, kind, pair))
            used.add(image)
            if sum(k == kind for _, k, _ in selected) == 25:
                break
    if len(selected) != 50:
        raise ValueError("Too few qualifying image pairs")
    selected.sort(key=lambda t: rank("order", t[0]))
    for j, (_, _, pair) in enumerate(selected):
        if j % 2:
            pair.reverse()
    return selected

def image_file(image):
    return f"COCO_train2014_{image:012d}.jpg"


def materialize(item):
    image, kind, pair = item
    name = image_file(image)
    path = DEST / name
    url = IMAGES + name
    data = path.read_bytes() if path.is_file() else fetch(url)
    with Image.open(io.BytesIO(data)) as im:
        if im.format != "JPEG":
            raise ValueError(name)
        im.load()
        width, height = im.size
    row = dict(dataset="VQAv2", source="human", coco_image_id=image,
               annotation_url=SOURCES["annotations"][0], annotation_sha256=SOURCES["annotations"][1],
               question_url=SOURCES["questions"][0], question_sha256=SOURCES["questions"][1],
               pair_design="scene_and_" + kind, pair_design_source="seeded_consensus_train",
               questions=pair, split="train", image_id=name, image_url=url,
               image_path=name, image_sha256=digest(data), width=width, height=height)
    return row, data


def main():
    items = pick()
    print("Selected", len(items), "pairs from the verified VQA v2 training archives", flush=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        result = list(pool.map(materialize, items))
    hashes = {row["image_sha256"] for row, _ in result}
    qids = {q["question_id"] for row, _ in result for q in row["questions"]}
    if len(hashes) != 50 or len(qids) != 100:
        raise ValueError("Duplicate image or question")
    pilot = BASE / "inputs.zip"
    if pilot.is_file():
        with ZipFile(pilot) as z:
            if hashes.intersection(z.namelist()):
                raise ValueError("Pilot image overlap")
    blob = "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
                   for row, _ in result).encode("utf8")
    manifest = DEST / "manifest.jsonl"
    if manifest.exists() and manifest.read_bytes() != blob:
        raise ValueError("Existing expansion manifest differs")
    DEST.mkdir(exist_ok=True, parents=True)
    for row, data in result:
        path = DEST / row["image_path"]
        if not path.exists():
            with path.open("xb") as f:
                f.write(data)
        if digest(path.read_bytes()) != row["image_sha256"]:
            raise ValueError(f"JPEG checksum failed for {path.name}")
    if not manifest.exists():
        with manifest.open("xb") as f:
            f.write(blob)
    print("Manifest SHA256:", digest(manifest.read_bytes()))


if __name__ == "__main__":
    main()
