"""E4. Whole-image, controlled composition panels on the original development set."""
import numpy as np
from threadpoolctl import threadpool_limits

from experiments.ch4 import risk_sensitivity as e3, robust_replay as r


RATIOS = dict(zip(("H0", "H1", "H2", "H3", "H4", "H5", "H6"), (0, 10, 20, 30, 50, 75, 100)))
FULL = ("homogeneous", "length", "task", "both", "natural")
PLAN = dict(
    experiment="E4", ratios_pct=RATIOS, full=FULL,
    sampling="Ratios use 3 batches of 20 per seed without replacement. Reuse nested shuffled "
             "pools, with round-robin non-table image pairs. H5 cannot contain 45 table "
             "singles and 15 paired questions. Alternate 44 and 46 table requests over ten "
             "seeds; batches have 14 or 16, averaging 75%. H6 reuses all 60 tables each seed. "
             "Only three batches per draw and limited unique images; no threshold inference.",
    design="Other panels reuse all 300. Homogeneous: single source and sorted by length. "
           "Length: single source and equal counts from lower and upper halves. "
           "Task: sort by length globally, then swap pairs to enforce >=2 sources per batch "
           "with minimal increase in within-batch log-length variance. Both: every batch has "
           "four requests per source, split over source length halves. Natural: original S1 "
           "dev mix (not a measured traffic trace), 19-21 per batch. All other batches have 20.",
    limits="Source is a coarse task proxy, never a decision input. Task entropy uses "
           "source/subtask labels. Some source length ranges are disjoint. The achieved "
           "levels of length variation and source diversity are not orthogonal; panels "
           "are descriptive, not a causal factorial experiment.",
    summaries="Mean across batches of population SD/mean for visual tokens and reference K, "
              "Shannon entropy divided by log(number of categories on all dev). Flexible "
              "means another physical K is feasible under the exact sum and both peaks.")


def pools(images, source, seed):
    """Shuffle whole images once. All ratio panels draw prefixes of the same pools."""
    rng = np.random.default_rng([seed, 400])
    groups = []
    for s in range(5):
        ids = np.flatnonzero(source == s)
        if len(ids) != 60:
            raise ValueError("Each development source must contain 60 requests")
        rows = ids.reshape(-1, 1 if s == 4 else 2)
        if (not np.all(images[rows] == images[rows[:, :1]])
                or len(np.unique(images[rows])) != len(rows)):
            raise ValueError("Expected intact image groups in original order")
        groups.append(rng.permutation(rows))
    if len(np.unique(images)) != 180:
        raise ValueError("Image shared across sources")
    return groups


def ratio(groups, name, seed):
    rng = np.random.default_rng([seed, 401])
    order = rng.permutation(4)
    pairs = np.stack([groups[i] for i in order], axis=1).reshape(-1, 2)
    if name == "H5":
        counts = rng.permutation([14, 16, 14+2*(r.SEEDS.index(seed) % 2)])
    else:
        counts = [RATIOS[name]//5]*3
    batches, a, b = [], 0, 0
    for t in counts:
        n = (20-t)//2
        rows = list(pairs[a:a+n])+list(groups[4][b:b+t])
        batches.append(np.concatenate([rows[i] for i in rng.permutation(len(rows))]))
        a += n
        b += t
    return batches


def mixed_near(rows, source, visual):
    """Group length-neighbours, exchanging two-request blocks until each batch is mixed."""
    x = rows[np.argsort(visual[rows].mean(1), kind="stable")].reshape(15, 10, 2)
    z = np.log(visual)
    for i, g in enumerate(x):
        a = source[g[0, 0]]
        if not np.all(source[g] == a):
            continue
        # A swap changes only the batch means in the sum-of-variances objective.
        # Equal group sizes permit comparing the resulting squared sums exactly.
        size = z[x].sum(2)
        sums = size.sum(1)
        diff = size[:, None, :]-size[i, :, None]
        increase = 2*diff*(sums[:, None, None]-sums[i]-diff)
        tags = source[x[:, :, 0]]
        eligible = (tags != a) & ((tags != a).sum(1, keepdims=True) > 1)
        if not eligible.any():
            raise ValueError("No source-diverse swap")
        best = np.where(eligible[:, None, :], increase, np.inf)
        other, left, right = np.unravel_index(np.argmin(best), best.shape)
        x[i, left], x[other, right] = x[other, right].copy(), x[i, left].copy()
    return x


def scenarios(d, name, seed):
    """Layout inputs contain no correctness or prediction fields."""
    if name == "natural":
        return r.layout(d, "S1", 20, seed)
    groups = pools(d["image"], d["source"], seed)
    if name in RATIOS:
        return ratio(groups, name, seed)
    if name not in FULL:
        raise ValueError("Unknown heterogeneity panel")
    rng, v = np.random.default_rng([seed, 402]), d["visual"]
    # Pair adjacent length-sorted table singles only as a packing unit. They
    # remain independent images for all counts and for the image bootstrap.
    rows = [g[np.argsort(v[g[:, 0]], kind="stable")].reshape(30, 2) for g in groups]
    if name == "task":
        batches = mixed_near(np.concatenate(rows), d["source"], v)
    elif name == "homogeneous":
        batches = np.concatenate(rows).reshape(15, 10, 2)
    else:
        spread = np.array([[rng.permutation(g[:15]), rng.permutation(g[15:])] for g in rows])
        if name == "both":
            batches = spread.transpose(2, 0, 1, 3).reshape(15, 10, 2)
        else:
            batches = spread.reshape(5, 2, 3, 5, 2).transpose(0, 2, 1, 3, 4).reshape(15, 10, 2)
    return [rng.permutation(group).ravel() for group in rng.permutation(batches)]


def main():
    old, state, x, d = e3.development()
    config = e3.protocol(dict(**PLAN, weights=old["training"]["weights"]), [__file__])
    groups = {key: d[key] for key in ("image", "source", "visual")}
    layouts = {name: [scenarios(groups, name, seed) for seed in r.SEEDS] for name in (*RATIOS, *FULL)}
    panels = {}
    for j in (1, 2):
        inputs = e3.probabilities(state, x, j, False)
        for name, batches in layouts.items():
            key = name+"-"+r.REAL[j]
            n = 60 if name in RATIOS else 300
            row = e3.resume(config, key, lambda: e3.panel(d, j, inputs, batches, n, sweep=False))
            if not np.isclose(row["table_fraction"]*100, RATIOS.get(name, 20)):
                raise ValueError("Unmatched table proportion")
            if name == "natural":
                e3.reproduce(row, old["panels"]["S1-"+r.REAL[j]])
            panels[key] = row
            diff = row["contrasts"]["Risk-fixed"]["accuracy"]
            print(key, round(row["visual_cv"], 3), round(row["source_entropy"], 3),
                  round(diff["estimate"], 3), flush=True)
    e3.save("risk_heterogeneity", protocol=config, panels=panels)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
