"""Select original human questions from the official ChartQA and VQA-v2 train sets."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
import re
import threading
import time
from urllib.parse import quote

from PIL import Image
import requests

from experiments.ch4 import sample_chart as chart, sample_vqa as vqa
from experiments.ch4.budget_pilot import ROOT, digest


OUT = ROOT / "natural_v1"
LOCAL = threading.local()


def rank(*values):
    return digest(":".join(map(str, ("natural-20261218", *values))).encode())


def norm(text):
    return " ".join(text.casefold().split())


def get(url):
    if not hasattr(LOCAL, "client"):
        LOCAL.client = requests.Session()
    for i in range(5):
        try:
            r = LOCAL.client.get(url, timeout=(10, 35))
            r.raise_for_status()
            return r.content
        except requests.RequestException:
            if i == 4:
                raise
            time.sleep(2 ** i)


def previous():
    rows = [q for folder in ("", "expansion", "pairs")
            for q in json.loads((ROOT/folder/"references.json").read_bytes())["rows"]]
    return {q.get("image_id") for q in rows}, {norm(q["question"]) for q in rows}


def usable(questions, used):
    prompts = {norm(q["question"]) for q in questions}
    values = {norm(q["reference"]) for q in questions}
    return (len(prompts) == len(values) == 2 and not prompts & used
            and not values & {"", "n/a", "unknown", "none", "unanswerable"}
            and all(5 < len(p) <= 500 for p in prompts)
            and all(len(a.split()) <= 10 for a in values))


def activity(text):
    if re.search(r"\b(sum|total|average|mean|ratio|combined|difference|subtract|add|minus|"
                 r"how many|more than|less than|multiply|divided|deduct|times)\b", text, re.I):
        return "aggregate_or_count"
    if re.search(r"\b(increas\w*|decreas\w*|larg\w*|small\w*|higher|highest|lowest|lower|"
                 r"bigger|between|most|least|trend|maximum|minimum|greater)\b", text, re.I):
        return "compare_or_trend"
    return "other_chart"


def charts():
    path = OUT/"chart"/"train_human.json"
    blob = path.read_bytes() if path.exists() else get(chart.URL)
    if digest(blob) != chart.ANNOTATION_SHA:
        raise ValueError("Changed ChartQA human train revision")
    if not path.exists():
        path.write_bytes(blob)
    data = json.loads(blob)
    groups = defaultdict(list)
    for i, r in enumerate(data):
        groups[r["imgname"]].append(i)
    # Known inconsistent or ambiguous annotations identified during the previous review.
    bad = {1766, 3816, 4428, 5470, 5922, 6120, 6240}
    old, used = previous()
    kept = 0
    for name in sorted(groups, key=lambda x: rank("chart", x)):
        if name in old or bad.intersection(groups[name]) or not re.fullmatch(r"[\w-]+\.png", name):
            continue
        qs = [chart.question(data, i, activity(data[i]["query"])) for i in groups[name]]
        if not usable(qs, used):
            continue
        for q in qs:
            q["answers"] = [q["reference"]]
        used.update(norm(q["question"]) for q in qs)
        yield dict(dataset="ChartQA", split="train", image_id=name, group_id=name,
                   source=chart.URL, annotation_sha256=chart.ANNOTATION_SHA,
                   image_path=name, image_url=chart.BASE+"png/"+quote(name), questions=qs)
        kept += 1
        if kept == 150:
            return


def scenes():
    old, used = previous()
    data = vqa.candidates()
    for kind in ("read", "count"):
        kept = 0
        for i in sorted((i for i, d in data.items() if "scene" in d and kind in d),
                        key=lambda x: rank(kind, x)):
            name = vqa.image_file(i)
            if name in old:
                continue
            choices = [(q, d) for q in data[i]["scene"] for d in data[i][kind] if usable([q, d], used)]
            if not choices:
                continue
            a, b = min(choices, key=lambda t: rank(*(q["question_id"] for q in t)))
            qs = [a, dict(b, type=kind)]
            used.update(norm(q["question"]) for q in qs)
            old.add(name)
            yield dict(dataset="VQAv2", split="train", image_id=name, group_id=str(i),
                       image_path=name, source=vqa.SOURCES["questions"][0],
                       annotation_url=vqa.SOURCES["annotations"][0],
                       annotation_sha256=vqa.SOURCES["annotations"][1],
                       question_sha256=vqa.SOURCES["questions"][1],
                       image_url=vqa.IMAGES+name, questions=qs)
            kept += 1
            if kept == 75:
                break
        if kept != 75:
            raise ValueError(f"Insufficient VQA image pairs for {kind}")


def materialize(folder, generate):
    folder.mkdir(exist_ok=True, parents=True)
    manifest = folder/"manifest.jsonl"
    rows = list(generate())
    if len(rows) != 150:
        raise ValueError("Expected 150 candidates")
    print(folder.name, "selected", len(rows), flush=True)

    def acquire(row):
        target = folder/row["image_path"]
        blob = target.read_bytes() if target.exists() else get(row["image_url"])
        with Image.open(BytesIO(blob)) as im:
            if im.format != ("PNG" if row["dataset"] == "ChartQA" else "JPEG"):
                raise ValueError(target.name)
            im.load()
        row["image_sha256"] = digest(blob)
        if not target.exists():
            temp = target.with_suffix(".part")
            temp.write_bytes(blob)
            temp.replace(target)

    with ThreadPoolExecutor(max_workers=5) as pool:
        for n, _ in enumerate(pool.map(acquire, rows), 1):
            if n % 50 == 0:
                print(folder.name, "images", n, flush=True)
    data = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True)+"\n" for row in rows).encode()
    if manifest.exists() and manifest.read_bytes() != data:
        raise ValueError(f"Would replace frozen {manifest}")
    if not manifest.exists():
        manifest.write_bytes(data)
    print(folder.name, digest(data), flush=True)


if __name__ == "__main__":
    materialize(OUT/"chart", charts)
    materialize(OUT/"vqa", scenes)
