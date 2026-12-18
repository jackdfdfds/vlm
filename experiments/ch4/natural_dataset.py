"""Assemble the Chapter 4 five-source natural-question pool, without model outputs."""
import argparse
from collections import Counter, defaultdict
from io import BytesIO
import json
from pathlib import Path
import re
import unicodedata
from zipfile import ZipFile, ZipInfo

import numpy as np
from PIL import Image

from experiments.ch4.budget_pilot import PUBLIC_KEYS, ROOT, digest
from experiments.ch4.natural_pack import read_shard


DEST = ROOT/"natural_v1"
SUMMARY = Path("outputs/ch4_probe/natural_v1.json")
SOURCES = {"chart": "ChartQA", "vqa": "VQAv2", "table": "TabMWP",
           "text": "TextVQA", "doc": "DocVQA"}
SPLITS = {"train": 6, "dev": 3, "holdout": 3}
MANIFESTS = {
    "chart": "1a6e58bad3c6bf4e758cc94447c79b73e028f463af3d1a9be3e0e37186cb82c2",
    "vqa": "f198aadeb28766cda04b08a93db6f00d2300568a8a8735fd7ca17f8cf203f301",
    "table": "0dd0501106d8e1b40a736ac63edb075ad261966d193986de8500221885c2f169",
    "text": "207bcbe0c359539aeea8e86cea80c9419c2c85531202d06b9fd3dcb1ab2d71b0",
    "doc": "5b46f21e4ff56229ba059280f80e7bdf10a9ca211f767fbf0950275ee8514939",
}
PRIOR = {
    "": "e37736034639d3b9df002a682ee104908563fee898bd553587ff2e47346129a5",
    "expansion": "e2b850a15f702e1c5168c6fbf4f5520dd6196746e58fd9cdaeac501d25eb0213",
    "pairs": "fc71989bc39b784927499feb898b7f9cdce192ad702453d665be0bb76941b6fd",
}


def encode(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)+"\n").encode()


def rank(*items):
    return digest(encode(["ch4-natural-v1", *items]))


def norm(q):
    return " ".join(unicodedata.normalize("NFKC", q).casefold().split()).rstrip(" .?!")


def describe(blob):
    with Image.open(BytesIO(blob)) as im:
        rgb = im.convert("RGB")
        pix = (*rgb.size, digest(rgb.tobytes()))
        # Conservative near-duplicate filter, not a semantic instance detector.
        small = rgb.convert("L").resize((64, 64), Image.Resampling.LANCZOS)
        arr = np.asarray(small, dtype=np.int16)
        return pix, arr


class Dedup:
    def __init__(self):
        self.hashes, self.pixels, self.questions = set(), set(), set()
        self.ids, self.groups, self.qids = set(), set(), set()
        self.thumbs = []

    def add_image(self, sha, pix, thumb):
        self.hashes.add(sha)
        self.pixels.add(pix)
        self.thumbs.append(thumb)

    def register_prior(self, root):
        for folder, expected in PRIOR.items():
            path = root/folder/"inputs.zip"
            label = json.loads((root/folder/"references.json").read_bytes())
            if digest(path.read_bytes()) != expected or label["pack_sha256"] != expected:
                raise ValueError("Prior pack changed")
            with ZipFile(path) as z:
                for public, r in zip(json.loads(z.read("inputs.json")), label["rows"], strict=True):
                    if public != {key: r[key] for key in PUBLIC_KEYS}:
                        raise ValueError("Prior reference mismatch")
                    if folder == "pairs":
                        self.ids.add(("TabMWP", f"TabMWP_train_{r['tabmwp_id']}.png"))
                    else:
                        self.ids.add((r["dataset"], r["image_id"]))
                    self.questions.add(norm(r["question"]))
                    sha = r["image_sha256"]
                    if sha not in self.hashes:
                        self.add_image(sha, *describe(z.read(sha)))
        if len(self.hashes) != 222 or len(self.pixels) != 222:
            raise ValueError("Incomplete prior exclusion set")

    def accept(self, row, pix, thumb):
        ds, sha = row["dataset"], row["image_sha256"]
        name, group = (ds, row["image_id"]), (ds, row["group_id"])
        prompts = {norm(q["question"]) for q in row["questions"]}
        keys = {(ds, str(q["question_id"])) for q in row["questions"]}
        if name in self.ids or group in self.groups:
            return "image_or_group"
        if sha in self.hashes or pix in self.pixels:
            return "bytes_or_rgb"
        if keys & self.qids or len(keys) != len(row["questions"]):
            return "question_id"
        if "" in prompts or prompts & self.questions or len(prompts) != len(row["questions"]):
            return "prompt"
        if any(np.abs(thumb-old).sum() <= 1024 for old in self.thumbs):
            return "similar_thumbnail"
        self.add_image(sha, pix, thumb)
        self.ids.add(name)
        self.groups.add(group)
        self.questions.update(prompts)
        self.qids.update(keys)
        return "eligible"


def validate(r, dataset):
    size = 1 if dataset == "TabMWP" else 2
    if (r["dataset"] != dataset or r["split"] != "train" or not r["source"]
            or not r["image_id"] or not r["group_id"] or len(r["questions"]) != size
            or not re.fullmatch(r"[\w.-]+\.(?:jpg|jpeg|png)", r["image_path"], flags=re.I)):
        raise ValueError(f"Invalid training row in {dataset}")
    for q in r["questions"]:
        answers = q["answers"]
        if (not q["type"] or not norm(q["question"]) or q["question_id"] in ("", None)
                or not isinstance(answers, list) or not isinstance(q["reference"], str)
                or not q["reference"].strip() or q["reference"] not in answers
                or any(not isinstance(a, str) for a in answers)):
            raise ValueError(f"Invalid training question in {dataset}")
        if dataset in ("VQAv2", "TextVQA") and (len(answers) != 10 or answers.count(q["reference"]) < 8):
            raise ValueError("Consensus mismatch")


def pool(root):
    seen = Dedup()
    seen.register_prior(root)
    buckets, audit = defaultdict(list), {}
    for folder, ds in SOURCES.items():
        src = root/"natural_v1"/folder
        manifest = (src/"manifest.jsonl").read_bytes()
        if digest(manifest) != MANIFESTS[folder]:
            raise ValueError(f"Unexpected candidate revision in {folder}")
        records = [json.loads(line) for line in manifest.splitlines()]
        counts = Counter()
        for r in sorted(records, key=lambda v: rank("candidate", ds, v["image_id"])):
            validate(r, ds)
            blob = (src/r["image_path"]).read_bytes()
            if digest(blob) != r["image_sha256"]:
                raise ValueError(f"Changed source image in {folder}")
            pix, thumb = describe(blob)
            status = seen.accept(r, pix, thumb)
            counts[status] += 1
            if status != "eligible":
                continue
            r.update(width=pix[0], height=pix[1], pixel_sha256=pix[2])
            r["image_path"] = folder+"/"+r["image_path"]
            key = folder
            if folder == "vqa":
                key = r["questions"][1]["type"]
            elif folder == "table":
                key = r["questions"][0]["operation"]
            buckets[key].append(r)
        audit[ds] = dict(manifest_sha256=digest(manifest), candidates=len(records), checks=dict(counts))
    return buckets, audit


def allocate(buckets):
    """Keep each document and both questions in one shard. Do not order the data by task."""
    for s, count in SPLITS.items():
        for j in range(count):
            quotas = dict(chart=10, doc=10, text=10, read=5, count=5,
                          cell=5, frequency=5, difference=5, mean=2+j % 2, range=3-j % 2)
            if s == "holdout":
                quotas["mean"], quotas["range"] = quotas["range"], quotas["mean"]
            records = []
            for bucket, need in quotas.items():
                choices = buckets[bucket]
                if len(choices) < need:
                    raise ValueError(f"Insufficient data in {bucket} for {s} {j+1}")
                records.extend(choices[:need])
                del choices[:need]
            records.sort(key=lambda r: rank("image", r["image_sha256"]))
            yield s, j+1, records


def pack(root, records, split, num):
    rows = []
    payload = BytesIO()
    with ZipFile(payload, "w") as z:
        for r in records:
            meta = {k: v for k, v in r.items() if k != "questions"}
            meta["official_split"] = meta.pop("split")
            sha = r["image_sha256"]
            blob = (root/r["image_path"]).read_bytes()
            if digest(blob) != sha:
                raise ValueError("Source changed during packaging")
            z.writestr(ZipInfo(sha), blob)
            for q in sorted(r["questions"], key=lambda x: rank("prompt", sha, x["question_id"])):
                q = dict(q)
                if "shard" in q:
                    q["source_shard"] = q.pop("shard")
                index = len(rows)
                rows.append(dict(meta, **q, split=split, shard=num, index=index,
                                 uid=f"{split}-{num:02d}-{index:03d}"))
        public = [{k: q[k] for k in PUBLIC_KEYS} for q in rows]
        z.writestr(ZipInfo("inputs.json"), encode(public))
    if Counter(q["dataset"] for q in rows) != {k: 20 for k in SOURCES.values()}:
        raise ValueError("Unbalanced release")
    return payload.getvalue(), rows


def frozen(path, data, verify):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Existing file changed: {path}")
        return
    if verify:
        raise FileNotFoundError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+".part")
    tmp.write_bytes(data)
    tmp.replace(path)


def build(verify=False):
    buckets, audit = pool(ROOT)
    release = {"version": "natural_v1", "prior_images_excluded": 222, "candidate_sources": audit,
               "scope": "Public training questions only. No model outputs or budget labels.",
               "splits": {}, "shards": []}
    grouped = defaultdict(list)
    for split, n, records in allocate(buckets):
        payload, rows = pack(DEST, records, split, n)
        path = DEST/"upload"/split/f"{split}-{n:02d}.zip"
        signature = digest(payload)
        frozen(path, payload, verify)
        if read_shard(path, signature) != [{k: q[k] for k in PUBLIC_KEYS} for q in rows]:
            raise ValueError("Blind/public mismatch")
        grouped[split].extend(rows)
        release["shards"].append(dict(path=path.relative_to(DEST).as_posix(), sha256=signature,
                                      bytes=len(payload), questions=len(rows), images=len(records)))
    for split, rows in grouped.items():
        refs = b"".join(encode(q) for q in rows)
        frozen(DEST/"local"/f"{split}.jsonl", refs, verify)
        report = {}
        for ds in SOURCES.values():
            sub = [q for q in rows if q["dataset"] == ds]
            report[ds] = dict(questions=len(sub), images=len({q["image_sha256"] for q in sub}),
                              types=dict(Counter(q["type"] for q in sub)))
        release["splits"][split] = dict(questions=len(rows), references_sha256=digest(refs),
                                        images=sum(v["images"] for v in report.values()), by_dataset=report)
    release["upload_bytes"] = sum(item["bytes"] for item in release["shards"])
    out = (json.dumps(release, sort_keys=True, indent=2)+"\n").encode()
    # Git may check out the tracked summary with CRLF. Ignore that transformation
    # only here. Raw archives and local reference files must match byte-for-byte.
    if SUMMARY.exists():
        if SUMMARY.read_bytes().replace(b"\r\n", b"\n") != out:
            raise ValueError("Release differs from tracked summary")
    else:
        frozen(SUMMARY, out, verify)
    print("Verified" if verify else "Built", digest(out), release["upload_bytes"], "upload bytes")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Read-only rebuild and byte comparison")
    build(parser.parse_args().verify)
