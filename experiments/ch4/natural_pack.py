"""Offline, stdlib-only verifier/loader for one blind natural-question shard on Colab."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
from zipfile import ZipFile


def read_shard(path, expected_sha256):
    """One shard = 40 double-question images and 20 single-question tables."""
    if sha256(path.read_bytes()).hexdigest() != expected_sha256:
        raise ValueError(f"Unexpected shard digest for {path.name}")
    with ZipFile(path) as archive:
        names = archive.namelist()
        if len(names) != 61 or len(set(names)) != 61 or "inputs.json" not in names:
            raise ValueError("Expected exactly 60 image files and inputs.json")
        rows = json.loads(archive.read("inputs.json"))
        if not isinstance(rows, list) or len(rows) != 100:
            raise ValueError("Expected 100 questions")
        by_image, texts = Counter(), set()
        for i, q in enumerate(rows):
            if (set(q) != {"index", "question", "image_sha256"}
                    or type(q["index"]) is not int or q["index"] != i
                    or not isinstance(q["question"], str)
                    or not re.fullmatch("[0-9a-f]{64}", q["image_sha256"])):
                raise ValueError(f"Invalid keys, image or index at {i}")
            key = " ".join(q["question"].casefold().split())
            sha = q["image_sha256"]
            if not key or key in texts:
                raise ValueError("Empty or repeated prompt")
            if not by_image[sha]:
                if sha not in names or sha256(archive.read(sha)).hexdigest() != sha:
                    raise ValueError("Missing or changed image")
            elif rows[i-1]["image_sha256"] != sha:
                raise ValueError("Questions on one image must be adjacent")
            texts.add(key)
            by_image[sha] += 1
        if Counter(by_image.values()) != {1: 20, 2: 40}:
            raise ValueError("Unexpected singleton or pair counts")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shard", type=Path)
    parser.add_argument("--sha", required=True, help="Expected SHA-256 from the local release index")
    args = parser.parse_args()
    print(args.shard.name, len(read_shard(args.shard, args.sha)), "questions verified")
