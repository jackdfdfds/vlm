"""Build 50 new paired TabMWP training tables for the Chapter 4 expansion.

python -m experiments.ch4.sample_table

An existing input cache works offline. Without it the script fetches the
upstream train JSON in memory and checks its digest. Selection precedes all
image downloads. A failed download never changes which tables are used.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import time
from urllib.request import urlopen

from PIL import Image


ROOT = Path("outputs/raw/budget")
BASE = "https://raw.githubusercontent.com/lupantech/PromptPG/main/data/tabmwp"
ANNOTATION = BASE + "/problems_train.json"
ANNOTATION_SHA = "63e57d9a212740f080d4e08657d7aeda3d9f95b26c74a1bdfd9c576846d9b828"
MANIFEST_SHA = "56ac5bc4eee9072aa9ae3418626e56f1757f51e1cbbdbe792496af3f29d3d48d"
PILOT = {"20273", "14063", "14540", "21092", "3375", "25529", "10101", "32446"}
GROUPS = ("schedule", "event", "money", "integer", "price_list")
TIME = r"(?:[1-9]|1[0-2]):[0-5]\d [AP]\.M\."
FORMAT = {
    "schedule": "Keep A.M. and P.M. exactly as printed.",
    "event": "Keep A.M. and P.M. exactly as printed.",
    "money": "Keep the dollar signs.",
    "integer": "Give only the numbers.",
    "price_list": "Keep all dollar signs, commas and decimal places.",
}


def digest(data):
    return sha256(data).hexdigest()


def fetch(url):
    for attempt in range(4):
        try:
            with urlopen(url, timeout=35) as response:
                return response.read()
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def read_source(root):
    path = root / "additional/source/tab.json"
    raw = path.read_bytes() if path.exists() else fetch(ANNOTATION)
    if digest(raw) != ANNOTATION_SHA:
        raise ValueError("TabMWP training annotations changed")
    db = json.loads(raw)
    if len(db) != 23059 or any(r["split"] != "train" for r in db.values()):
        raise ValueError("Unexpected TabMWP split")
    return db


def grid(row):
    return [[cell.strip() for cell in line.split("|")] for line in row["table"].splitlines()]


def canonical(row):
    # Several training IDs share all values with shuffled rows or columns.
    # Be conservative and ignore ordering even within an individual row.
    return tuple(sorted(tuple(sorted(" ".join(v.casefold().split()) for v in cells))
                        for cells in grid(row)))


def classify(row, cells):
    """Require unambiguous labels, complete records and two agreeing encodings."""
    nr, nc = row["row_num"], row["column_num"]
    if ((nr, nc) not in {(9, 6), (6, 2), (6, 3)} or len(cells) != nr
            or any(len(r) != nc for r in cells)
            or any(not v or not v.isascii() or '"' in v for r in cells for v in r)):
        return None
    labels = [r[0].casefold() for r in cells]
    if len(set(labels)) != nr or any(not re.search("[a-z]", s) for s in labels):
        return None
    # Some tables have a printed header, while others start with a data row.
    cols = row["table_for_pd"]
    if len(cols) != nc:
        return None
    check = [list(r) for r in zip(*cols.values(), strict=True)]
    if check != cells and [list(cols), *check] != cells:
        return None
    if nc == 6 and all(re.fullmatch(TIME, v) for r in cells for v in r[1:]):
        return "schedule"
    if nc == 2 and all(re.fullmatch(r"\$\d,\d{3}\.00", r[1]) for r in cells):
        return "price_list"
    if nc == 3 and len({v.casefold() for v in cells[0]}) == nc:
        for group, pattern in (("event", TIME), ("money", r"\$\d+"), ("integer", r"\d+")):
            if all(re.fullmatch(pattern, v) for r in cells[1:] for v in r[1:]):
                return group
    return None


def questions(table_id, source_index, cells, group, ordinal):
    """All coordinates refer to the annotation table, excluding its optional title."""
    def make(task, text, coords):
        answer = " ".join(cells[r][c] for r, c in coords)
        multi = task == "complex"
        form = "ordered_values" if multi else ("numeric" if answer.isdigit() else "text")
        return dict(question_id=f"tabmwp-{table_id}-{int(multi)}", row_0based=source_index,
                    question=text, type=task, reference=answer, answer_form=form,
                    source_cells_0based=coords, normalization="verbatim")

    if group == "schedule":
        # A stop name from one part of the table and all times from another.
        i = 1 + ordinal % 7
        step = 1 if ordinal % 2 else -1
        side = "below" if step == 1 else "above"
        single = f'Which stop is immediately {side} "{cells[i][0]}"? Copy only its name.'
        a = [[i + step, 0]]
        r = (i + 4) % len(cells)
        sequence = f'Copy the five times in the "{cells[r][0]}" row from left to right.'
        b = [[r, c] for c in range(1, 6)]
    elif group == "price_list":
        i = ordinal % 6
        single = f'What is the price of "{cells[i][0]}"? Copy the full amount exactly as printed.'
        a = [[i, 1]]
        sequence = (f'Copy the six prices from top to bottom, from "{cells[0][0]}" '
                    f'through "{cells[-1][0]}".')
        b = [[r, 1] for r in range(6)]
    else:
        i, j = 1 + ordinal % 5, 1 + ordinal % 2
        single = (f'What value appears in the "{cells[i][0]}" row under "{cells[0][j]}"? '
                  'Copy only that entry exactly as printed.')
        a = [[i, j]]
        sequence = (f'Copy the five entries in the "{cells[0][3-j]}" column from top to bottom, '
                    f'from "{cells[1][0]}" through "{cells[-1][0]}".')
        b = [[r, 3-j] for r in range(1, 6)]
    sequence += f" {FORMAT[group]} Separate the entries with spaces. Give only the entries."
    return [make("read", single, a), make("complex", sequence, b)]


def select(db):
    """Ten images per format, SHA-256 order within each format, rotating pair order."""
    groups = {k: [] for k in GROUPS}
    seen_tables = {canonical(db[i]) for i in PILOT}
    prompts = set()
    index = {k: i for i, k in enumerate(db)}
    order = sorted(db, key=lambda k: digest(f"ch4-table-42-{k}".encode()))
    for k in order:
        row = db[k]
        if k in PILOT or canonical(row) in seen_tables:
            continue
        cells = grid(row)
        group = classify(row, cells)
        if not group or len(groups[group]) == 10:
            continue
        n = len(groups[group])
        pair = questions(k, index[k], cells, group, n)
        if any(q["question"] in prompts for q in pair):
            continue
        prompts.update(q["question"] for q in pair)
        seen_tables.add(canonical(row))
        name = f"TabMWP_train_{k}.png"
        if (n + GROUPS.index(group)) % 2:
            pair.reverse()
        groups[group].append(dict(
            dataset="TabMWP", source="derived_from_train_table", split="train", tabmwp_id=k,
            annotation_url=ANNOTATION, annotation_sha256=ANNOTATION_SHA,
            pair_design="single_field_vs_multi_field", pair_design_source="sample_table_v1",
            table_format=group, image_id=name, image_path=name,
            image_url=f"{BASE}/tables/{k}.png", questions=pair))
        if all(len(rows) == 10 for rows in groups.values()):
            break
    if not all(len(rows) == 10 for rows in groups.values()):
        raise ValueError("Insufficient eligible tables")
    return [groups[g][n] for n in range(10) for g in GROUPS]


def pixels(raw):
    with Image.open(BytesIO(raw)) as img:
        if img.format != "PNG":
            raise ValueError("Expected a PNG table")
        return img.width, img.height, digest(img.convert("RGBA").tobytes())


def build(root):
    db = read_source(root)
    rows = select(db)
    folder = root / "expansion/table"
    folder.mkdir(parents=True, exist_ok=True)
    pilot = root / "additional/manifest.jsonl"
    seen, rendered = set(), set()
    if pilot.is_file():
        old = [json.loads(s) for s in pilot.read_text("utf8").splitlines()]
        if {r["tabmwp_id"] for r in old if r["dataset"] == "TabMWP"} != PILOT:
            raise ValueError("Different TabMWP pilot")
        for r in old:
            seen.add(r["image_sha256"])
            if r["dataset"] == "TabMWP":
                rendered.add(pixels((pilot.parent/r["image_path"]).read_bytes()))

    def acquire(row):
        path = folder / row["image_path"]
        raw = path.read_bytes() if path.exists() else fetch(row["image_url"])
        size = pixels(raw)
        if not path.exists():
            with path.open("xb") as out:
                out.write(raw)
        return digest(raw), size

    with ThreadPoolExecutor(max_workers=5) as pool:
        for r, (sha, size) in zip(rows, pool.map(acquire, rows), strict=True):
            if sha in seen or size in rendered:
                raise ValueError(f"Repeated image for {r['image_id']}")
            seen.add(sha)
            rendered.add(size)
            r.update(image_sha256=sha, width=size[0], height=size[1])
            print(r["image_id"], r["table_format"], flush=True)
    content = "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows).encode()
    if digest(content) != MANIFEST_SHA:
        raise ValueError("Image bytes, questions or sample order changed")
    manifest = folder / "manifest.jsonl"
    if manifest.exists() and manifest.read_bytes() != content:
        raise ValueError("Existing manifest differs from regenerated output")
    if not manifest.exists():
        with manifest.open("xb") as out:
            out.write(content)
    print("50 tables, 100 questions. Manifest SHA256", digest(content))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    build(parser.parse_args().root)
