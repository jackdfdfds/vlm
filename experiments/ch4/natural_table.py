"""Select original, free-response TabMWP train questions for Chapter 4.

Run python -m experiments.ch4.natural_table from the project root. Requires the
previous 32, 150 and 40 image packs for exclusions. Use the original
PromptPG train questions and answers. Only 18 distinct tables among 17,315
free-response rows have multiple questions, so take one question per table.
"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import re
from zipfile import ZipFile

from experiments.ch4.pair_tables import PACK, REFERENCE_SHA, check_image, previous
from experiments.ch4.sample_table import (
    ANNOTATION, ANNOTATION_SHA, BASE, ROOT, canonical, digest, fetch, grid, read_source,
)


QUOTAS = {"cell": 70, "frequency": 70, "difference": 70, "mean": 35, "range": 35}
MANIFEST_SHA = "0dd0501106d8e1b40a736ac63edb075ad261966d193986de8500221885c2f169"


def normalize(s):
    return " ".join(s.casefold().split())


def operation(row):
    """Recompute the numeric target from the grid, never send solution steps."""
    if (row["split"] != "train" or row["choices"] or row["ques_type"] != "free_text"
            or not row["answer"].isdigit() or not row["question"].endswith("?")):
        return None
    cells = grid(row)
    header, *body = cells
    labels = [normalize(r[0]) for r in body]
    cols = list(map(normalize, header))
    if (len(cols) not in (2, 3) or len(cols) != row["column_num"]
            or not body or len(cells) != row["row_num"] or len(set(cols)) != len(cols)
            or len(set(labels)) != len(labels) or any(len(r) != len(cols) for r in body)
            or any(not re.fullmatch(r"\$?\d+", v) for r in body for v in r[1:])):
        return None
    values = {label: {name: int(v.lstrip("$")) for name, v in zip(cols[1:], r[1:], strict=True)}
              for label, r in zip(labels, body, strict=True)}
    q, s, target = row["question"], row["solution"], int(row["answer"])
    if len(cols) == 2:
        match = re.search(r"\bexactly (\d+)\b", q)
        if (match and cols[1] == "frequency"
                and values.get(match[1], {}).get("frequency") == target):
            return "frequency"
        numbers = [r[cols[1]] for r in values.values()]
        if q.endswith("What is the mean of the numbers?") and sum(numbers) == target*len(numbers):
            return "mean"
        if q.endswith("What is the range of the numbers?") and max(numbers)-min(numbers) == target:
            return "range"
    else:
        match = re.match(r"First, find the row for (.+?)\. Then find the number in the (.+?) column\.", s)
        if match:
            name, col = map(normalize, match.groups())
            if name in normalize(q) and values.get(name, {}).get(col) == target:
                return "cell"
        match = re.match(r"Find the (.+?) column\. Find the numbers in this column for (.+?) and (.+?)\.\n", s)
        if match:
            col, first, second = map(normalize, match.groups())
            if (first != second and first in normalize(q) and second in normalize(q)
                    and first in values and second in values and col in cols[1:]
                    and values[first][col]-values[second][col] == target):
                return "difference"
    return None


def exclusions(root):
    ids, hashes, pixels, prompts = previous(root)
    pack, refs = root/"pairs/inputs.zip", (root/"pairs/references.json").read_bytes()
    if digest(pack.read_bytes()) != PACK or digest(refs) != REFERENCE_SHA:
        raise ValueError("Changed prior pairs")
    with ZipFile(pack) as z:
        for r in json.loads(refs)["rows"]:
            prompts.add(r["question"])
            if r["tabmwp_id"] not in ids:
                ids.add(r["tabmwp_id"])
                check_image(z.read(r["image_sha256"]), hashes, pixels)
    if len(ids) != 98 or len(hashes) != 222:
        raise ValueError("Missing prior tables or images")
    return ids, hashes, pixels, set(map(normalize, prompts))


def select(db, ids, old_questions):
    seen = {canonical(db[k]) for k in ids}
    prompts = set(old_questions)
    counts = Counter()
    rows = []
    for k in sorted(db, key=lambda i: digest(f"ch4-natural-table-v1-{i}".encode())):
        row = db[k]
        kind = operation(row)
        if not kind or counts[kind] >= QUOTAS[kind]:
            continue
        group, question = canonical(row), normalize(row["question"])
        if group in seen or not question or question in prompts:
            continue
        seen.add(group)
        prompts.add(question)
        counts[kind] += 1
        filename = f"TabMWP_train_{k}.png"
        task = "lookup" if kind in ("cell", "frequency") else "calculation"
        rows.append(dict(
            dataset="TabMWP", split="train", image_id=filename, image_path=filename,
            group_id=digest(json.dumps(group, separators=(",", ":")).encode()),
            tabmwp_id=k, source=ANNOTATION, annotation_sha256=ANNOTATION_SHA,
            image_url=f"{BASE}/tables/{k}.png",
            questions=[dict(question_id=k, question=row["question"], reference=row["answer"],
                            answers=[row["answer"]], type=task, operation=kind, unit=row["unit"])],
        ))
        if counts == QUOTAS:
            break
    if counts != QUOTAS:
        raise ValueError(f"Insufficient eligible train tables: {counts}")
    return rows


def build(root=ROOT):
    ids, hashes, pixels, prompts = exclusions(root)
    rows = select(read_source(root), ids, prompts)
    dest = root/"natural_v1/table"
    dest.mkdir(exist_ok=True, parents=True)

    def acquire(row):
        path = dest/row["image_path"]
        if not path.exists():
            data = fetch(row["image_url"])
            check_image(data, set(), set(), require_png=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(data)
            tmp.replace(path)
        return path.read_bytes()

    with ThreadPoolExecutor(max_workers=6) as pool:
        for i, (r, data) in enumerate(zip(rows, pool.map(acquire, rows), strict=True), 1):
            r["image_sha256"] = check_image(data, hashes, pixels, require_png=True)
            if i % 40 == 0:
                print(i, "TabMWP images verified", flush=True)
    payload = "".join(json.dumps(r, separators=(",", ":"))+"\n" for r in rows).encode()
    manifest = dest/"manifest.jsonl"
    if digest(payload) != MANIFEST_SHA:
        raise ValueError("Image bytes or TabMWP train selection changed")
    if manifest.exists() and manifest.read_bytes() != payload:
        raise ValueError("Would overwrite a different TabMWP selection")
    if not manifest.exists():
        tmp = manifest.with_suffix(".tmp")
        tmp.write_bytes(payload)
        tmp.replace(manifest)
    print(len(rows), "questions and tables. SHA256", digest(payload))


if __name__ == "__main__":
    build()
