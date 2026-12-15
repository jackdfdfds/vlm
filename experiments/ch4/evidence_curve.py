"""P2. Equal-image summaries of fresh vs stale pages on a fixed Full trajectory."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from experiments.ch4.budget_replay import topk


def metrics(trace, k, period=20):
    """Columns: mass over all keys, and coverage / top-K recall for T, P20, E."""
    if trace.ndim != 5 or trace.shape[1:4] != (4,2,8) or period <= 0:
        raise ValueError("Unexpected Full trace")
    directory, mass = trace[:, :, 0], trace[:, :, 1].astype(np.float64)
    chosen = topk(directory, k)
    ideal = topk(mass, k)
    total = mass.sum(axis=(-2,-1))
    valid = total > 1e-9
    result = {"mass": mass.sum(-1).mean((1,2))}
    t = np.arange(len(mass))
    for name, selected in (("T", chosen[:1]), ("P20", chosen[t - t % period]), ("E", chosen)):
        covered = (selected * mass).sum(axis=(-2,-1))
        result[name+"_coverage"] = np.nanmean(
            np.divide(covered, total, where=valid, out=np.full_like(total,np.nan)), axis=1)
        result[name+"_recall"] = (ideal & selected).sum(-1).mean(axis=(1,2)) / k
    return result


def bins(folder, count, width):
    pooled = {}
    for i in range(count):
        meta = json.loads((folder / f"{i}.json").read_text(encoding="utf-8"))
        if meta["sample_every"] != 1 or not meta["teacher_forced"]:
            raise ValueError("Dense teacher-forced traces only")
        with np.load(folder / f"{i}.npz") as data:
            x = metrics(data["trace"], meta["k"])
        if len(x["mass"]) != meta["sampled_decode_steps"] + 1:
            raise ValueError("Missing steps")
        # Only complete blocks. Exclude step zero (initial prompt).
        for end in range(width,len(x["mass"]),width):
            pooled.setdefault(end,[]).append({name: float(np.nanmean(series[end-width+1:end]))
                                              for name, series in x.items()})
    if not pooled:
        raise ValueError("No complete block")
    return [dict(start=end-width+1, end=end, charts=len(items),
                 **{name: 100*float(np.nanmean([v[name] for v in items])) for name in items[0]})
            for end,items in sorted(pooled.items())]


def draw(rows, path):
    from experiments.ch4.plot_diagnostics import style, plt, BLUE, TEAL, ORANGE, GRID, INK
    style()
    fig, axes = plt.subplots(2,1,figsize=(8.2,5.4),sharex=True,
                             gridspec_kw={"height_ratios":[2.6,1]})
    x=[(r["start"]+r["end"])/2 for r in rows]
    for key,label,color in (("E","每步重选",TEAL),("P20","每 20 步重选",BLUE),("T","仅轮首选页",ORANGE)):
        axes[0].plot(x,[r[key+"_coverage"] for r in rows], marker="o", markersize=4,
                     color=color,lw=2,label=label)
    axes[0].set_ylabel("非锚点视觉注意力覆盖率（%）")
    axes[0].legend(frameon=False,ncol=3,loc="lower left",bbox_to_anchor=(0,1))
    axes[1].bar(x,[r["mass"] for r in rows],width=.7*rows[0]["end"],color=BLUE)
    axes[1].set_ylabel("视觉占比（%）")
    axes[1].set_xlabel("解码区间末步 / 有效图数")
    axes[1].set_xticks(x,[str(r["end"])+"\n"+str(r["charts"]) for r in rows],fontsize=8)
    for ax in axes:
        ax.set_ylim(bottom=0)
        ax.grid(axis="y",color=GRID)
        ax.set_axisbelow(True)
        ax.spines[["right","top"]].set_visible(False)
        ax.tick_params(colors=INK)
    fig.subplots_adjust(left=.12,right=.975,bottom=.23,top=.87,hspace=.12)
    fig.text(.12,.025,"Full 轨迹回放。下图为非锚点视觉页占全上下文的注意力比例。每个区间只纳入完整覆盖该区间的图。",fontsize=9,color=INK)
    fig.savefig(path.with_suffix(".png"),dpi=300)
    fig.savefig(path.with_suffix(".svg"))
    plt.close(fig)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("--count",type=int,default=8)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    rows=bins(args.folder,args.count,32)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.with_suffix(".csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    draw(rows,args.out)
