"""Build the frozen paired reading and transcription probe on 40 new TabMWP tables."""
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
import random
from zipfile import ZipFile, ZipInfo

from PIL import Image

from experiments.ch4.budget_pilot import MANIFESTS, PUBLIC_KEYS, ROOT, read_pack
from experiments.ch4.expansion_probe import read_inputs
from experiments.ch4.sample_table import (
    BASE, GROUPS, MANIFEST_SHA, PILOT, canonical, classify, digest, fetch, grid, read_source,
)


PACK = "fc71989bc39b784927499feb898b7f9cdce192ad702453d665be0bb76941b6fd"
REFERENCE_SHA = "c8f861f213f97e7fc39eb76615354b5f12ff6e0b86d01b4e6d2c3be80a9575fc"
ORDINAL = ("first", "second", "third", "fourth", "fifth")


def previous(root):
    """Bind ID exclusions to the old manifests, RGB and byte identities to both blind packs."""
    ids = set()
    for name, sha, count in ((*MANIFESTS[1], 8), ("expansion/table/manifest.jsonl", MANIFEST_SHA, 50)):
        blob = (root/name).read_bytes()
        if digest(blob) != sha:
            raise ValueError("Changed prior table manifest")
        rows = [json.loads(v) for v in blob.splitlines()]
        batch = {r["tabmwp_id"] for r in rows if r["dataset"] == "TabMWP"}
        if len(batch) != count or ids & batch or (count == 8 and batch != PILOT):
            raise ValueError("Unexpected previous table IDs")
        ids.update(batch)
    hashes, pixels, prompts = set(), set(), set()
    for name, read in (("inputs.zip", lambda p: read_pack(p)[0]), ("expansion/inputs.zip", read_inputs)):
        path = root/name
        items = read(path)
        prompts.update(r["question"].casefold() for r in items)
        with ZipFile(path) as z:
            for r in items[::2]:
                check_image(z.read(r["image_sha256"]), hashes, pixels)
    if len(hashes) != 182:
        raise ValueError("Need the original 32 and 150 images")
    return ids, hashes, pixels, prompts


def check_image(blob, hashes, pixels, *, require_png=False):
    sha = digest(blob)
    with Image.open(BytesIO(blob)) as image:
        if require_png and image.format != "PNG":
            raise ValueError("Expected an official PNG")
        rgb = image.size, digest(image.convert("RGB").tobytes())
    if sha in hashes or rgb in pixels:
        raise ValueError("Duplicate image bytes or decoded pixels")
    hashes.add(sha)
    pixels.add(rgb)
    return sha


def select(db, exclude):
    """Choose every ID before downloading. Every format has two of each 2x2 design cell."""
    seen = {canonical(db[k]) for k in exclude}
    groups = {g: [] for g in GROUPS}
    for k in sorted(db, key=lambda v: digest(f"paired7b-table-v2-{v}".encode())):
        if k in exclude:
            continue
        row = db[k]
        group = classify(row, grid(row))
        if not group or len(groups[group]) == 8 or canonical(row) in seen:
            continue
        groups[group].append(k)
        seen.add(canonical(row))
        if all(len(v) == 8 for v in groups.values()):
            break
    if any(len(v) != 8 for v in groups.values()):
        raise ValueError("Need eight new distinct tables per format")
    rng = random.Random(20261218)
    selected = []
    for group, ids in groups.items():
        cells = [(long, first) for long in (False, True) for first in (False, True)]*2
        rng.shuffle(cells)
        selected.extend((k, group, n, *cells[n]) for n, k in enumerate(ids))
    rng.shuffle(selected)
    return selected


def questions(cells, group, n, read_long, read_first):
    if group == "schedule":
        r, c = (2*n+1) % 9, 1+n % 5
        single = f'At "{cells[r][0]}", give the {ORDINAL[c-1]} time from the left.'
        multi = f'For "{cells[r][0]}", list all five times from left to right.'
        answer, values = cells[r][c], cells[r][1:]
    elif group == "price_list":
        r = (5*n+2) % 6
        single = f'What is the exact price of "{cells[r][0]}" as shown on this price list?'
        multi = f'On the list with "{cells[r][0]}", give all six prices from top to bottom.'
        answer, values = cells[r][1], [row[1] for row in cells]
    else:
        r, c = 1+(3*n+1) % 5, 1+n % 2
        single = f'Which value is printed for "{cells[r][0]}" in the column headed "{cells[0][c]}"?'
        multi = f'Read down the "{cells[0][3-c]}" column from "{cells[1][0]}" and list its five entries.'
        answer, values = cells[r][c], [row[3-c] for row in cells[1:]]
    if read_long:
        single += (" Give only the requested entry. Preserve every symbol and punctuation mark "
                   "exactly as it appears in the table.")
        multi += " Keep all symbols as printed. Use spaces between values."
    else:
        single += " Give only this entry, with all symbols exactly as printed."
        multi += (" Write the values exactly as printed, keeping all symbols and punctuation. "
                  "Put one space between values.")
    if ((len(single) > len(multi)) != read_long or (len(single.split()) > len(multi.split())) != read_long
            or len(single) == len(multi) or len(single.split()) == len(multi.split())):
        raise ValueError("Unbalanced prompt lengths")
    pair = [dict(question=single, task="read", answer=answer,
                 answer_form="numeric_or_year" if answer.isdigit() else "short_text"),
            dict(question=multi, task="complex", answer=" ".join(values), answer_form="ordered_values")]
    return pair if read_first else pair[::-1]


def build(root=ROOT):
    db = read_source(root)
    old, hashes, pixels, prompts = previous(root)
    selected = select(db, old)
    folder = root/"pairs"
    cache = folder/"source"
    cache.mkdir(parents=True, exist_ok=True)

    def acquire(item):
        k = item[0]
        path = cache/f"{k}.png"
        if not path.exists():
            blob = fetch(f"{BASE}/tables/{k}.png")
            check_image(blob, set(), set(), require_png=True)
            with path.open("xb") as f:
                f.write(blob)
        return path.read_bytes()

    rows, images = [], {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        for item, blob in zip(selected, pool.map(acquire, selected), strict=True):
            k, group, n, long, first = item
            sha = check_image(blob, hashes, pixels, require_png=True)
            images[sha] = blob
            for q in questions(grid(db[k]), group, n, long, first):
                key = q["question"].casefold()
                if key in prompts:
                    raise ValueError(f"Repeated question for {k}")
                prompts.add(key)
                rows.append(dict(index=len(rows), image_sha256=sha, **q, table_format=group, tabmwp_id=k))
    public = [{key: row[key] for key in PUBLIC_KEYS} for row in rows]
    buf = BytesIO()
    with ZipFile(buf, "w") as z:
        z.writestr(ZipInfo("inputs.json"), json.dumps(public).encode())
        for sha, blob in images.items():
            z.writestr(ZipInfo(sha), blob)
    packed = buf.getvalue()
    private = (json.dumps(dict(rows=rows, pack_sha256=digest(packed)))+"\n").encode()
    return packed, private


def prepare(root=ROOT):
    packed, private = build(root)
    files = (("inputs.zip", packed, PACK), ("references.json", private, REFERENCE_SHA))
    for name, data, sha in files:
        path = root/"pairs"/name
        if digest(data) != sha or (path.exists() and path.read_bytes() != data):
            raise ValueError(f"Changed frozen {name}")
    for name, data, sha in files:
        path = root/"pairs"/name
        if not path.exists():
            with path.open("xb") as f:
                f.write(data)
        print(name, sha)


if __name__ == "__main__":
    prepare()
