"""Train/dev selection, explicit lock, answer-blind replay and one frozen fresh evaluation."""
import argparse
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

from experiments.ch4 import fresh_collect as fc, risk_replay as run
from experiments.ch4 import risk_policy as p, robust_replay as r, robust_report as rr


PENALTIES = (0, .5, 1, 2)
PRIMARY = ("fixed", "F0")


def select(metrics):
    """One choice made entirely on the original development data."""
    m = metrics["S1-20"]["methods"]
    eligible = [name for name in p.CANDIDATES if all(
        metrics[key]["methods"][name]["correct"] >= metrics[key]["methods"]["fixed"]["correct"]-slack
        for key, slack in (("S1-20", 0), ("S6-20", 0), ("S1-30", 3)))]
    def pick(weight):
        def rank(name):
            row = m[name]
            return round(row["correct"]-weight*row["harmed"], 8), row["correct"]
        return max(eligible, key=rank, default="fixed")
    return dict(eligible=eligible, selected=pick(1), sensitivity={str(w): pick(w) for w in PENALTIES})


def calibration(weights, x, y):
    """Exploratory evaluation on independent requests, not on repeated assignments."""
    z = p.project(weights, x)
    report = {}
    for j in (1, 2):
        target = p.events(y, j)
        rate = p.eval_lr(weights, "change"+str(j), z["pair"], 8)
        base = p.events(weights["y"], j).mean(0)
        for col, truth in enumerate(target.T):
            if col % 4 == j:
                continue
            key = f"{r.REAL[j]}_to_{r.REAL[col % 4]}_"+("win" if col < 4 else "loss")
            v = rate[:, col]
            varies = truth.min() < truth.max()
            report[key] = dict(events=int(truth.sum()), expected=float(v.sum()),
                               prior=float(base[col]), brier=float(((v-truth)**2).mean()),
                               prior_brier=float(((base[col]-truth)**2).mean()),
                               auc=float(roc_auc_score(truth, v)) if varies else None,
                               ap=float(average_precision_score(truth, v)) if varies else None)
    return report


def counts(v):
    return float(v.sum()/len(v))


def measure(d, ids, choice, hit, fixed, j):
    used = d["k"][ids, choice]
    kv = d["kv"][ids, choice]/2**20
    base = d["k"][ids, j]
    down, up = used < base, used > base
    lost = (hit < fixed)
    win = (hit > fixed)
    penalized = hit-lost
    correct = hit.sum(1)
    sources = {}
    for s, name in enumerate(r.SOURCES):
        mask = d["source"][ids] == s
        if mask.any():
            sources[name] = dict(n=counts(mask), accuracy=float(hit[mask].mean()),
                                 correct=counts(hit*mask), net=counts((hit-fixed)*mask),
                                 harmed=counts(lost & mask), rescued=counts(win & mask),
                                 down_lost=counts(down & lost & mask),
                                 pages_delta=counts((used-base)*mask))
    if (counts(used-base) != 0 or counts(hit-fixed) != counts(win.astype(int)-lost)
            or np.any((up & down) | ((win | lost) & ~(up | down)))):
        raise ValueError("Cost or paired change does not reconcile")
    pairs = []
    for order in ids:
        pair = np.flatnonzero(np.diff(d["image"][order]) == 0)
        pairs.append(pair)
    rows = np.arange(len(ids))[:, None]
    left = np.stack(pairs)
    split = used[rows, left] != used[rows, left+1]
    # Same image, same costs. How much did the chosen within-pair ordering help vs swapping?
    swapped = (d["y"][ids[rows, left], choice[rows, left+1]]
               + d["y"][ids[rows, left+1], choice[rows, left]])
    swap_gain = hit[rows, left]+hit[rows, left+1]-swapped
    return dict(correct=counts(hit), accuracy=float(hit.mean()), rescued=counts(win), harmed=counts(lost),
                utility=counts(penalized), down_lost=counts(lost & down), up_lost=counts(lost & up),
                down_rescued=counts(win & down), up_rescued=counts(win & up),
                down=counts(down), up=counts(up), loss_rate=float(lost.mean()),
                false_downgrade=float((down & lost).mean()),
                conditional_downgrade_error=float(lost[down].mean()) if down.any() else None,
                mean_k=float(used.mean()), peak_k=int(used.max()),
                mean_refill_mib=float(used.mean()*r.BYTES/2**20),
                mean_kv_mib=float(kv.mean()), peak_kv_mib=float(kv.max()),
                tier_counts={t: counts(choice == i) for i, t in enumerate(r.REAL)},
                sources=sources, same_image=dict(pairs=left.shape[1], different_k=counts(split),
                                                 net_vs_swap=counts(swap_gain)),
                per_seed=dict(correct=correct.tolist(), harmed=lost.sum(1).tolist(),
                              utility=penalized.sum(1).tolist()),
                correct_sd=float(correct.std(ddof=1)), utility_sd=float(penalized.sum(1).std(ddof=1)),
                utility_sensitivity={str(w): counts(hit-w*lost) for w in PENALTIES})


def intervals(d, block, hits, selected, primary):
    ids = block["order"]
    values = []
    for h in hits.values():
        lost = (h < hits["fixed"]).astype(int)
        values.extend([h, lost, h-lost])
    data = np.stack(values, axis=-1)
    image = rr.repeated_image_draws(d["image"][ids], d["source"][ids], data)
    batch = rr.batch_draws(block["caps"], data)
    draws = np.stack([image, batch])
    center = data.mean((0, 1))
    start = list(hits).index(selected)*3
    out = {}
    for i, name in enumerate(hits):
        stats = {}
        for col, tag in enumerate(("accuracy", "harm", "utility")):
            a, b = start+col, 3*i+col
            delta = (draws[:, :, a]-draws[:, :, b])*100
            def bounds(alpha):
                return np.percentile(delta, [alpha/2, 100-alpha/2], axis=1).T.tolist()
            im, ba = bounds(5)
            entry = dict(estimate=float((center[a]-center[b])*100), image95=im, batch95=ba)
            if primary and name in PRIMARY and tag == "utility":
                entry["image975"], entry["batch975"] = bounds(2.5)
                entry["supported"] = (entry["image975"][0] > 0 and entry["batch975"][0] > 0
                                      and stats["accuracy"]["estimate"] >= 0)
            stats[tag] = entry
        out[name] = stats
    return out


def analyze(d, panels, *, frozen=None):
    data, responses = {}, {}
    if d["y"].shape != (300, 4) or not np.isin(d["y"], [0, 1]).all():
        raise ValueError("Expected 300 complete binary outcomes")
    y = d["y"].astype(int)
    for scene, j in run.JOBS:
        key = run.panel_id(scene, j)
        b = panels[key]
        ids, caps = b["order"], b["caps"]
        routes = {name: b[name] for name in p.NAMES}
        routes["oracle"] = run.oracle(d, y, b, j)
        hit = {name: y[ids, lane] for name, lane in routes.items()}
        metrics = {name: measure(d, ids, lane, hit[name], hit["fixed"], j)
                   for name, lane in routes.items()}
        if any((h.sum(1) > hit["oracle"].sum(1)).any() for h in hit.values()):
            raise ValueError("Exceeded the hindsight accuracy ceiling")
        payoff = y-(y < y[:, [j]])
        best = run.oracle(d, payoff, b, j)
        ceiling = payoff[ids, best].sum(1)
        if any((payoff[ids, lane].sum(1) > ceiling).any() for lane in routes.values()):
            raise ValueError("Exceeded the hindsight utility ceiling")
        data[key] = dict(n=ids.shape[1], min_batch=int(caps[:, :, 0].min()),
                         max_batch=int(caps[:, :, 0].max()), total_k=int(caps[0, :, 2].sum()),
                         utility_ceiling=float(ceiling.mean()), methods=metrics)
        responses[key] = hit
    decision = select(data) if frozen is None else dict(selected=frozen)
    selected = decision["selected"]
    for key, out in data.items():
        out["contrasts"] = intervals(d, panels[key], responses[key], selected,
                                    frozen is not None and key == "S1-20")
    return dict(**decision, panels=data, seeds=r.SEEDS,
                interpretation="Counts are means across layouts. Utility=correct-harmed vs fixed. "
                "Contrasts in percentage points are selected minus comparator. Source page changes "
                "are totals vs fixed, averaged across seeds. Oracle optimizes accuracy only. "
                "Draws resample images within source, or batches within a randomly chosen layout. "
                "No rerouting in bootstrap. Only the two fresh S1-20 utility tests are confirmatory.")


def dev():
    if run.LOCK.exists():
        raise ValueError("Selection is frozen. Use verify to audit an existing lock.")
    cfg = run.config()
    weights, x, d, training, old = run.training()
    blind = {k: v for k, v in d.items() if k != "y"}
    plans, record = run.replay(weights, x, blind, cfg, "dev", old)
    result = analyze(d, plans)
    doc = dict(**result, config=r.fingerprint(cfg), training=training, replay=record,
               calibration=calibration(weights, x, d["y"]))
    run.atomic_json(run.DEV, dict(doc, fingerprint=r.fingerprint(doc)))
    print("Development", result["selected"], result["sensitivity"])
    for name, v in result["panels"]["S1-20"]["methods"].items():
        print(name, v["correct"], v["harmed"], v["utility"])


def lock(*, verify_only=False):
    cfg = run.config()
    dev_result, seal = run.read(run.DEV)
    chosen = select(dev_result["panels"])
    if (dev_result["config"] != r.fingerprint(cfg) or any(dev_result[k] != v for k, v in chosen.items())
            or r.artifact(run.WEIGHTS)[1] != dev_result["training"]["weights"]):
        raise ValueError("Unsealed code, selection or training")
    if verify_only and not run.LOCK.exists():
        raise ValueError("Freeze the protocol before any fresh evaluation")
    frozen = run.publish(run.LOCK, dict(config=cfg, **chosen, development=seal,
                                        training=dev_result["training"]))
    print("Frozen", frozen["selected"], frozen["fingerprint"])
    return frozen


def blind():
    frozen = lock(verify_only=True)
    _, exports = fc.release()
    weights, _ = r.artifact(run.WEIGHTS)
    x, d, groups = fc.blind()
    cohorts = [p.ub.ex.ab.cohorts(p.ub.dx.references(s), s)[1] for s in ("train", "dev")]
    if r.fingerprint(cohorts) != frozen["training"]["cohorts"]:
        raise ValueError("Original cohorts changed")
    run.separate(*cohorts, groups)
    plans, evidence = run.replay(weights, x, d, frozen, "fresh")
    log = dict(**evidence, protocol=frozen["fingerprint"], exports=exports,
               export_file=r.sha((run.LOCAL/"exports.json").read_bytes()))
    return frozen, d, plans, log, weights, x


def fresh(score):
    mark = run.LOCAL/"blind.json"
    if score and not mark.exists():
        raise ValueError("Seal blind routes first")
    frozen, d, plans, log, weights, x = blind()
    record = run.publish(mark, log)
    print("Blind allocation", record["fingerprint"])
    if not score:
        return
    y, summary = fc.grade()
    if (summary["exports"] != log["exports"]
            or r.sha((run.LOCAL/"exports.json").read_bytes()) != log["export_file"]):
        raise ValueError("Fresh generation changed after routing")
    result = analyze(dict(**d, y=y), plans, frozen=frozen["selected"])
    doc = run.publish(run.FRESH, dict(**result, generation=summary, blind=record,
                                     calibration=calibration(weights, x, y)))
    print("Fresh evaluation", doc["selected"], doc["fingerprint"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("dev", "freeze", "verify", "blind", "score"))
    step = parser.parse_args().step
    with threadpool_limits(limits=1):
        if step == "dev":
            dev()
        elif step in ("freeze", "verify"):
            lock(verify_only=step == "verify")
        else:
            fresh(step == "score")


if __name__ == "__main__":
    main()
