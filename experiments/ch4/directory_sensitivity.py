"""Same-prompt cap sensitivity for the two D2 objectives. CPU, natural train/dev only."""
import json

import numpy as np
from threadpoolctl import threadpool_limits

from experiments.ch4 import directory_experiment as dx, directory_heads as heads
from experiments.ch4 import directory_limits_report as report
from experiments.ch4 import natural_experiment as ex


D2, RESCUE = "lr_D2", "lr_D2_rescue"


def assemble(rows, cells, cap):
    """EOS before 64 attests to a complete greedy trajectory at any longer cap.

    join() has already matched the new table rows to the original UID order.
    Never substitute changed-prompt scores underneath the old directory features.
    """
    if cap not in report.LIMITS:
        raise ValueError("Unknown token cap")
    mask = np.array([r["dataset"] == "TabMWP" for r in rows])
    y = np.asarray([r["formatted"] for r in rows], dtype=int)
    cut = np.asarray([r["truncated"] for r in rows], dtype=bool)
    if (cut[~mask].any() or y.shape != (len(rows), len(report.LABELS))
            or cut.shape != y.shape or not np.isin(y, (0, 1)).all()):
        raise ValueError("Missing complete non-table trajectories or bad labels")
    cell = cells[f"legacy_{cap}"]
    if (not np.array_equal(y[mask], cells["legacy_64"]["formatted"])
            or not np.array_equal(cut[mask], cells["legacy_64"]["truncated"])):
        raise ValueError("Wrong table order or legacy grades")
    was_complete = ~cut[mask]
    if (not np.array_equal(y[mask][was_complete], cell["formatted"][was_complete])
            or cell["truncated"][was_complete].any()):
        raise ValueError("Changed completed response when extending token limit")
    y[mask], cut[mask] = cell["formatted"], cell["truncated"]
    if y[cut].any():
        raise ValueError("Truncations must not receive credit")
    return y, cut


def predict(train, dev, y):
    model = heads.learn.fit_model("lr", train, y, dx.SEEDS[0])
    values = {D2: heads._repeat(heads.learn.predict(model, dev))}
    s = np.zeros((len(dev), 4))
    for low, high in heads.PAIRS:
        p = heads._expectation(train, (y[:, high] > y[:, low]).astype(int), dev)
        s[:, 0 if low == 0 else high] = -p if low == 0 else p
    values[RESCUE] = heads._repeat(s)
    return values


def endpoint_view(rows, cells):
    """One post-hoc stress test, with a common automated rule on train and dev."""
    y, cut = assemble(rows, cells, 128)
    mask = np.asarray([r["dataset"] == "TabMWP" for r in rows])
    agrees = cells["legacy_128"]["ending"] == report.ENDINGS.index("agree_correct")
    if agrees.shape != y[mask].shape or (agrees & cut[mask]).any():
        raise ValueError("Wrong endpoint pairing or censored response")
    y[mask] |= agrees
    return y, cut


def table_space(rows, k, kv):
    """How many dev tables can change tiers within homogeneous batches? Uses geometry only."""
    ids = np.asarray([i for i, row in enumerate(rows) if row["dataset"] == "TabMWP"])
    tables = [rows[i] for i in ids]
    groups = dx.make_groups(tables, "mixed")
    result = {}
    for j, target in enumerate(dx.pol.TARGETS, 1):
        _, p = dx.allocate(k[ids], kv[ids], {}, tables, j, "mixed")
        result[target] = dict(groups=len(groups), questions=len(ids),
                              flexible_questions=int(((p > 0).sum(1) > 1).sum()),
                              batches=[dict(peak_k=int(k[ids[g], j].max()),
                                            total_k=int(k[ids[g], j].sum())) for g in groups])
    return result


def matched(rows, k, kv, y, scores, draws, frozen=None):
    results = {}
    for j, target in enumerate(dx.pol.TARGETS, 1):
        choices, _ = dx.allocate(k, kv, dict(scores, oracle=y), rows, j, "mixed")
        hits = {}
        for name, route in choices.items():
            if frozen is not None and not np.array_equal(frozen[f"mixed.{target}.{name}"], route):
                raise ValueError("Failed original 64-token allocation check")
            hits[name] = y[np.arange(len(y)), route]
        results[target] = {name: dict(
            correct=float(h.sum(1).mean()), per_seed=h.sum(1).tolist(),
            vs_fixed=dx.contrasts((h-hits["fixed"]).mean(0), *draws),
            vs_correctness=dx.contrasts((h-hits[D2]).mean(0), *draws)
        ) for name, h in hits.items()}
    return results


def refit(cells):
    """Fixed analyses, no model or regularization sweep. Grades never cross cap settings."""
    old = json.loads((dx.OUT/"directory_heads.json").read_bytes(), object_pairs_hook=dx._unique)
    previous, _, (x, original, _, z, k), kv = dx.data()
    rows, tr = previous["records"], dx.release("train")["records"]
    groups = dx.make_groups(rows, "mixed")
    draws = (dx.pol.boot_draws(rows), groups,
             np.random.default_rng(43).integers(len(groups), size=(5000, len(groups))))
    path = ex.LOCAL/"head_routes_stage2.npz"
    result = dict(protocol="Post hoc, original suffix only. Refit D2 correctness and rescue LR at "
                  "each cap using its own 600 training labels. Same-cap formatted grading on 300 "
                  "dev questions. Reuse non-table EOS trajectories. Same mixed constraints and CIs "
                  "as directory_heads. No new-prompt labels or features included. "
                  "endpoint_128 is a separate post-hoc stress test. Add credit on TabMWP for "
                  "automatically recognized matching first and final values under the same legacy "
                  "128-token protocol, on all seven lanes in both partitions. No manual additions. "
                  "This ignores intermediate reasoning and may miss or falsely accept answers.",
                  homogeneous_table_space=table_space(rows, k, kv),
                  original_route_seal=old["evidence"]["routes"])
    with threadpool_limits(limits=1), np.load(path, allow_pickle=False) as archive:
        if dx.freeze(path, dict(archive), verify_only=True) != result["original_route_seal"]:
            raise ValueError("Changed stage 2 route archive")
        a, b = heads._project(x, z, np.arange(len(original)), len(k), 2)
        for cap in (*report.LIMITS, "endpoint_128"):
            if cap == "endpoint_128":
                train, tr_cut = endpoint_view(tr, cells["train"])
                dev, dev_cut = endpoint_view(rows, cells["dev"])
            else:
                train, tr_cut = assemble(tr, cells["train"], cap)
                dev, dev_cut = assemble(rows, cells["dev"], cap)
            if cap == 64 and not np.array_equal(train[:, :4], original):
                raise ValueError("Wrong training labels")
            scores = predict(a["D2"], b["D2"], train[:, :4])
            y = dev[:, :4]
            result[str(cap)] = dict(
                train_correct=train.sum(0).tolist(), dev_correct=dev.sum(0).tolist(),
                train_cut=tr_cut.sum(0).tolist(), dev_cut=dev_cut.sum(0).tolist(),
                gain=dx.gains(scores, y, k, rows),
                mixed=matched(rows, k, kv, y, scores, draws, archive if cap == 64 else None))
    return result
