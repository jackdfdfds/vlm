"""Training-free page floors and a dominant-colour safeguard. Development data only."""
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, __version__ as pillow_version

from experiments.ch4 import budget_dp


VARIANTS = ("FLOOR", "GUARD", "WEIGHT")
PLAN = dict(
    scope="Exploratory 300 dev and rebatched 240 without tables, ten frozen layouts. "
          "Training labels only enter the original F0 and M1 comparators.",
    design="For each request allow at least min(reference K, ceil(batch mean K at 8.3%)). "
           "Use the original four real tiers. Maximize sum of weighted log K under exact "
           "batch K, max individual K and visual KV caps, same seeded ties as the controls.",
    FLOOR="Unit weights. No image data required.",
    GUARD="Additionally forbid downgrading images with a majority colour bin.",
    WEIGHT="Keep GUARD and count the log K of majority-bin requests twice.",
    flag="One image-only statistic at prefill. BOX resize RGB to 32x32, 2 bits per channel. "
         "Flag when one of the 64 bins has at least 512 samples. A layout proxy, "
         "not OCR, source membership, text density or a risk guarantee.",
    inference="5000 paired image-cluster and 5000 within-layout batch bootstrap draws in pp "
              "for accuracy and fraction of all requests lost on downgrade. Negative lost "
              "difference means fewer such errors. Unadjusted descriptive intervals.",
    variants=VARIANTS, pillow=pillow_version)


def paper_like(image):
    """Cache once per image. Assumes the same decoded RGB input seen by the backbone."""
    stamp = image.convert("RGB").resize((32, 32), Image.Resampling.BOX)
    codes = (np.asarray(stamp) >> 6).reshape(-1, 3) @ np.array([16, 4, 1])
    return bool(np.bincount(codes, minlength=64).max() >= 512)


def page_floor(k, paper, j, variant):
    absolute = (int(k[:, 0].sum())+len(k)-1)//len(k)
    floor = np.minimum(k[:, j], absolute)
    return np.where(paper, k[:, j], floor) if variant != "FLOOR" else floor


def route(k, kv, paper, j, perm, variant):
    """Return four-tier indices in input order. k and kv are integer (requests, 4) arrays."""
    k, kv, paper, perm = map(np.asarray, (k, kv, paper, perm))
    if (variant not in VARIANTS or type(j) not in (int, np.int32, np.int64) or j not in (1, 2)
            or k.ndim != 2 or k.shape[1] != 4 or len(k) == 0 or kv.shape != k.shape
            or k.dtype.kind not in "iu" or kv.dtype.kind not in "iu"
            or (k < 1).any() or (kv < 1).any() or (k[:, 1:] < k[:, :-1]).any()
            or paper.shape != (len(k),) or paper.dtype.kind != "b"
            or perm.dtype.kind not in "iu" or not np.array_equal(np.sort(perm), np.arange(len(k)))):
        raise ValueError("Unrecognized floor policy or invalid inputs")
    peak, mem, total = int(k[:, j].max()), int(kv[:, j].max()), int(k[:, j].sum())
    floor = page_floor(k, paper, j, variant)
    allowed = (k >= floor[:, None]) & (kv <= mem)
    cost = np.where(allowed, k.astype(np.int64), peak+1)
    weight = 1+paper.astype(int) if variant == "WEIGHT" else np.ones(len(k))
    value = np.log(k.astype(float))*weight[:, None]
    selected = budget_dp.optimize(cost[perm], value[perm], total, peak)
    return selected[np.argsort(perm)]


def dev_flags(d):
    from experiments.ch4 import natural_score as ns

    packs = {p["path"]: p["sha256"] for p in ns.manifest()["shards"]}
    flags, ids, images = [], [], {}
    for i in range(1, 4):
        key = f"upload/dev/dev-{i:02d}.zip"
        path = ns.BASE/key
        questions = ns.read_shard(path, packs[key])
        with ZipFile(path) as archive:
            for q in questions:
                name = q["image_sha256"]
                if name not in images:
                    with Image.open(BytesIO(archive.read(name))) as image:
                        images[name] = len(images), paper_like(image)
                idx, flag = images[name]
                ids.append(idx)
                flags.append(flag)
    if len(images) != 180 or not np.array_equal(d["image"], ids):
        raise ValueError("Mismatch between verified development images and costs")
    return np.asarray(flags)


def allocate(k, kv, flags, limits, j, seed):
    values = {key: [] for key in VARIANTS}
    start = 0
    for n, want, total, peak, mem in limits.tolist():
        g = slice(start, start+n)
        ref = k[g, j]
        if (want, total, peak, mem) != (ref.sum(), ref.sum(), ref.max(), kv[g, j].max()):
            raise ValueError("Changed reference caps")
        perm = np.random.default_rng(seed+start).permutation(n)
        for name in VARIANTS:
            values[name].append(route(k[g], kv[g], flags[g], j, perm, name))
        start += n
    if start != len(k):
        raise ValueError("Incomplete layout")
    return {name: np.concatenate(rows) for name, rows in values.items()}


def contrasts(d, ids, caps, values):
    from experiments.ch4 import robust_report as rr

    pairs = [(a, b) for a in VARIANTS for b in ("fixed", "F0", "M1")]
    pairs += [("GUARD", "FLOOR"), ("WEIGHT", "GUARD")]
    delta = np.stack([values[a]-values[b] for a, b in pairs], axis=-1)
    image = rr.repeated_image_draws(d["image"][ids], d["source"][ids], delta)
    batch = rr.batch_draws(caps, delta)
    return {a+"-"+b: dict(mean_pp=float(delta[:, :, i].mean()*100),
                          image_ci=np.percentile(image[:, i]*100, [2.5, 97.5]).tolist(),
                          batch_ci=np.percentile(batch[:, i]*100, [2.5, 97.5]).tolist())
            for i, (a, b) in enumerate(pairs)}


def panel(d, flags, old, inputs, scene, rate, root, config):
    from experiments.ch4 import diagnose_cost as dc

    r = dc.r
    job = scene, 20, rate, "local"
    blocks, upstream = dc.rr.read_blocks(job, r.folder(), inputs)
    if old["evidence"][r.key(job)] != upstream:
        raise ValueError("Unverified comparator layouts")
    j = r.REAL.index(rate)
    ids, caps = (np.stack([b[key] for b in blocks]) for key in ("order", "caps"))
    trials = []
    for seed, ix, limits in zip(r.SEEDS, ids, caps, strict=True):
        target = root/f"{scene}-{rate}-{seed}.npz"
        key = r.fingerprint([config, upstream, scene, rate, seed])
        k, kv, paper = d["k"][ix], d["kv"][ix], flags[ix]
        if not target.exists():
            data = allocate(k, kv, paper, limits, j, seed)
            r.artifact(target, dict(**data, stamp=np.array(key)))
        rows, _ = r.artifact(target)
        if rows.pop("stamp").item() != key or set(rows) != set(VARIANTS):
            raise ValueError("Incompatible checkpoint")
        for name, arr in rows.items():
            if arr.shape != ix.shape or arr.dtype.kind not in "iu" or arr.min() < 0 or arr.max() > 3:
                raise ValueError("Invalid assignments")
            start = 0
            for n, _, total, peak, mem in limits.tolist():
                g = slice(start, start+n)
                index = np.arange(start, start+n), arr[g]
                spent = k[index]
                if (spent.sum() != total or spent.max() > peak or kv[index].max() > mem
                        or (spent < page_floor(k[g], paper[g], j, name)).any()):
                    raise ValueError("Infeasible cached assignments")
                start += n
            if start != len(ix):
                raise ValueError("Incomplete layout")
        trials.append(rows)
    methods = {name: np.stack([v[name] for v in trials]) for name in VARIANTS}
    methods["fixed"] = np.full_like(ids, j)
    for name, original in (("F0", "B8"), ("M1", "M1"), ("oracle", "oracle")):
        methods[name] = np.stack([b["routes"][r.METHODS.index(original)] for b in blocks])
    stats, hits, losses = {}, {}, {}
    y = d["y"][ids, j]
    for name, lanes in methods.items():
        stats[name], hits[name] = dc.describe(d, ids, j, np.eye(4)[lanes])
        down = d["k"][ids, lanes] < d["k"][ids, j]
        losses[name] = (down & (hits[name] < y)).astype(int)
        stats[name].update(down_loss_rate=float(losses[name].mean()),
                           conditional_down_loss=float(losses[name].sum()/down.sum()) if down.any() else None,
                           upgraded_lost=float(((lanes > j) & (hits[name] < y)).sum()/len(ids)),
                           downgraded_won=float((down & (hits[name] > y)).sum()/len(ids)))
        for code, source in enumerate(r.SOURCES):
            if source in stats[name]["sources"]:
                sub = d["source"][ids] == code
                stats[name]["sources"][source]["down_loss"] = float(losses[name][sub].sum()/len(ids))
    return dict(n=ids.shape[1], methods=stats, assignments=r.signature(methods),
                quality=contrasts(d, ids, caps, hits), downgrade=contrasts(d, ids, caps, losses))


def main():
    from experiments.ch4 import diagnose_cost as dc, natural_score as ns
    from experiments.ch4.budget_pilot import atomic_json

    r = dc.r
    old, d, inputs = dc.run.original()
    flags = dev_flags(d)
    config = dict(**PLAN, seeds=r.SEEDS, inputs=inputs, manifest=ns.MANIFEST_SHA,
                  flags=r.signature(dict(paper=flags)), base=dc.run.models.RELEASE,
                  code={Path(p).name: dc.run.models.code(p) for p in
                        (__file__, dc.__file__, r.__file__, dc.rr.__file__, budget_dp.__file__)})
    root = r.folder()/"floor_policy"/r.fingerprint(config)[:16]
    root.mkdir(exist_ok=True, parents=True)
    by_source = {src: int(flags[d["source"] == i].sum()) for i, src in enumerate(r.SOURCES)}
    result = dict(protocol=config, flagged_requests=by_source, panels={})
    print("Flag counts by source", by_source, flush=True)
    for scene in ("S1", "S6"):
        for rate in ("20", "30"):
            t = panel(d, flags, old, inputs, scene, rate, root, config)
            result["panels"].setdefault(scene, {})[rate] = t
            print(scene, rate, {a: (m["correct"], m["down_loss"]) for a, m in t["methods"].items()},
                  flush=True)
    result["fingerprint"] = r.fingerprint(result)
    atomic_json(r.OUT/"floor_policy.json", result)
    print(result["fingerprint"])


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1):
        main()
