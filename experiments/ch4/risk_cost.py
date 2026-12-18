"""Descriptive fresh quality differences and physical savings against fixed tiers only."""
import numpy as np
from threadpoolctl import threadpool_limits

from experiments.ch4 import risk_replay as run, robust_report as rr, robust_replay as r
from experiments.ch4 import fresh_collect as fc


def paired(image, source, caps, left, right):
    """Columns: correctness, transfer pages and measured visual resident bytes."""
    if (image.ndim != 2 or not image.size or image.shape != source.shape
            or caps.ndim != 3 or caps.shape[0] != len(image) or caps.shape[2] < 1
            or caps.dtype.kind not in "iu" or (caps[:, :, 0] <= 0).any()
            or (caps[:, :, 0].sum(axis=1) != image.shape[1]).any()
            or left.shape != right.shape or left.shape != image.shape+(3,)):
        raise ValueError("Misaligned layout or batch sizes")
    data = np.concatenate((left, right), axis=-1)
    if (not np.isfinite(data).all() or not np.isin(data[..., [0, 3]], [0, 1]).all()
            or (data[..., [1, 2, 4, 5]] <= 0).any()):
        raise ValueError("Require aligned routed requests with positive transfer and visual costs")
    def effect(means):
        return 100*np.stack((means[..., 0]-means[..., 3],
                             1-means[..., 1]/means[..., 4], 1-means[..., 2]/means[..., 5]), axis=-1)
    image_delta = effect(rr.repeated_image_draws(image, source, data))
    batch_delta = effect(rr.batch_draws(caps, data))
    center = effect(data.mean((0, 1)))
    def ci(x):
        return np.percentile(x, [2.5, 97.5]).tolist()
    return {key: dict(estimate=float(center[i]), image95=ci(image_delta[:, i]),
                      batch95=ci(batch_delta[:, i]))
            for i, key in enumerate(("accuracy_pp", "saved_refill_pct", "saved_resident_pct"))}


def main():
    # No choice, fitting or alternative scoring allowed here.
    result, stamp = run.read(run.FRESH)
    protocol, lock = run.read(run.LOCK)
    record, evidence = run.read(run.LOCAL/"blind.json")
    if (result["selected"] != "Risk" or protocol["selected"] != "Risk"
            or record["protocol"] != lock or evidence != result["blind"]["fingerprint"]):
        raise ValueError("Only the sealed fresh Risk analysis is supported")
    _, d, _ = fc.blind()
    y, summary = fc.grade()
    if r.fingerprint(summary) != r.fingerprint(result["generation"]):
        raise ValueError("Unexpected fresh generations")
    root = run.LOCAL/("risk-"+record["stamp"][:16])
    findings = {}
    for j, refs in [(1, (1, 2, 3)), (2, (2, 3))]:
        panel = run.panel_id("S1", j)
        files = [r.artifact(root/f"{panel}-{s}.npz") for s in r.SEEDS]
        if r.fingerprint([stamp for _, stamp in files]) != record["allocations"][panel]:
            raise ValueError("Sealed allocations changed")
        ids, caps, route = (np.stack([block[k] for block, _ in files]) for k in ("order", "caps", "Risk"))
        def matrix(lanes):
            return np.stack([a[ids, lanes] for a in (y, d["k"], d["kv"])], axis=-1)
        chosen = matrix(route)
        measured = result["panels"][panel]["methods"]["Risk"]
        if (not np.isclose(chosen[..., 0].mean(), measured["accuracy"])
                or not np.isclose(chosen[..., 2].mean()/2**20, measured["mean_kv_mib"])
                or not np.isclose(chosen[..., 1].mean(), measured["mean_k"])):
            raise ValueError("Reporting does not match the official result")
        for ref in refs:
            name = f"risk_{r.REAL[j]}_vs_fixed_{r.REAL[ref]}"
            findings[name] = paired(d["image"][ids], d["source"][ids], caps, chosen, matrix(ref))
    out = run.publish(r.OUT/"risk_cost.json", dict(
        fresh=stamp, comparisons=findings,
        note="Exploratory. Conditional 95% cluster percentile intervals on 10 layouts. "
        "Savings use ratios of means. Every transferred page is 212992 bytes. No noninferiority "
        "claim. Full resident has zero refill and is not used as a denominator."))
    print(out["fingerprint"])


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
