"""Verify a partial blind GPU export before merging it into local checkpoints."""
import argparse
import base64
import io
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

from experiments.ch4 import natural_probe as probe, natural_score as score
from experiments.ch4.budget_pilot import digest
from experiments.ch4.budget_report import _unique
from experiments.ch4.natural_pack import read_shard
from experiments.ch4.pair_probe import read_features


RUNTIME = dict(gpu="NVIDIA L4", pytorch="2.14.1+cu130", transformers="5.27.1")


def collect(path, sha256, base=score.BASE):
    """Expect train-02_0_25.zip[.b64], range [0,25). Never overwrite another run."""
    match = re.fullmatch(r"(train-0[1-6]|dev-0[1-3])_(\d+)_(\d+)\.zip(?:\.b64)?", path.name)
    if not match:
        raise ValueError("Unexpected shard or filename")
    key, start, stop = match.groups()
    start, stop = int(start), int(stop)
    if not 0 <= start < stop <= 100:
        raise ValueError("Expected a non-empty subset of a 100-question pack")
    buf = path.read_bytes()
    if path.suffix == ".b64":
        buf = base64.b64decode(buf.strip(), validate=True)
    if digest(buf) != sha256:
        raise ValueError("Export SHA mismatch")
    pack = f"upload/{key.split('-')[0]}/{key}.zip"
    sha, = (p["sha256"] for p in score.manifest()["shards"] if p["path"] == pack)
    questions = read_shard(base/pack, sha)
    meta = dict(probe.static_meta(sha), **RUNTIME)
    folder = base/"run"/key
    pending = {}
    expected = {f"{i:03d}.{ext}" for i in range(start, stop) for ext in ("json", "npz")}
    with ZipFile(io.BytesIO(buf)) as z:
        if sorted(z.namelist()) != sorted(expected) or any(p.file_size > 2**20 for p in z.infolist()):
            raise ValueError("Unexpected members in GPU export")
        for q in questions[start:stop]:
            stem = f"{q['index']:03d}"
            blob, features = (z.read(stem+ext) for ext in (".json", ".npz"))
            raw = json.loads(blob, object_pairs_hook=_unique)
            probe.check(raw, q, meta)
            score.verify_cost(raw)
            read_features(io.BytesIO(features), blob, raw)
            for ext, data in ((".json", blob), (".npz", features)):
                dest = folder/(stem+ext)
                if dest.exists():
                    if dest.read_bytes() != data:
                        raise ValueError(f"Existing result differs for {dest.name}")
                else:
                    pending[dest] = data
    folder.mkdir(exist_ok=True, parents=True)
    for dest, data in pending.items():
        # Publish a complete file without overwriting another collector's result.
        with NamedTemporaryFile(dir=folder, suffix=".part", delete=False) as tmp:
            tmp.write(data)
        try:
            if os.name == "nt":
                os.rename(tmp.name, dest)  # Windows rename fails if dest already exists.
            else:
                os.link(tmp.name, dest)
        finally:
            Path(tmp.name).unlink(missing_ok=True)
    print(key, start, stop, "verified, new files", len(pending), "total features", len(list(folder.glob("*.npz"))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--sha", required=True)
    args = parser.parse_args()
    collect(args.path, args.sha)
