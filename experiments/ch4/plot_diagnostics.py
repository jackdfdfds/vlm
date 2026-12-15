"""Render chapter 4 diagnostics as 300 dpi PNG and portable outlined SVG.

python -m experiments.ch4.plot_diagnostics --dense dense.json --groups groups.json \
    --transport transport.json --out outputs/ch4_probe/figures

Pass any subset of the three JSON inputs for partial updates. Uses matplotlib
and NumPy only. All annotations are computed from the input data.
"""
import argparse
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
import numpy as np


INK, MUTED, GRID = "#152F43", "#465F70", "#DAE4E8"
BLUE, TEAL, ORANGE, WAIT = "#285791", "#007B70", "#BB571D", "#FFDCA8"


def style():
    available = {f.name for f in font_manager.fontManager.ttflist}
    choices = ["Microsoft YaHei", "Noto Sans SC", "SimHei", "PingFang SC", "Noto Sans CJK SC"]
    font = next((x for x in choices if x in available), None)
    if not font:
        raise RuntimeError("Install a Chinese font, e.g. Microsoft YaHei or Noto Sans CJK SC")
    mpl.rcParams.update({
        "font.family": [font, "DejaVu Sans"], "font.size": 11, "axes.unicode_minus": False,
        "axes.labelcolor": MUTED, "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.edgecolor": "#96AEB8", "axes.spines.right": False, "axes.spines.top": False,
        "axes.spines.left": False, "axes.axisbelow": True, "xtick.major.size": 0,
        "ytick.major.size": 0, "xtick.major.pad": 7, "ytick.major.pad": 6,
        "legend.frameon": False, "legend.fontsize": 10, "lines.linewidth": 2,
        "svg.fonttype": "path", "svg.hashsalt": "ch4", "figure.facecolor": "white",
    })


def document(title, subtitle, height=5.4):
    fig = plt.figure(figsize=(11.4, height))
    fig.text(.043, 1 - .23 / height, title, fontsize=17, weight="bold", va="top")
    fig.text(.044, 1 - .63 / height, subtitle, fontsize=10.5, color=MUTED, va="top")
    return fig


def panel(fig, rect, title):
    ax = fig.add_axes(rect)
    ax.set_title(title, loc="left", weight="bold", fontsize=12, pad=12)
    ax.grid(axis="y", color=GRID, lw=.8)
    ax.yaxis.set_major_locator(MaxNLocator(6))
    return ax


def export(fig, folder, stem):
    for suffix in ("png", "svg"):
        path = folder / f"{stem}.{suffix}"
        fig.savefig(path, dpi=300, metadata={"Date": None} if suffix == "svg" else {})
        print(path)
    plt.close(fig)


def slots(ax, labels):
    x = np.arange(len(labels))
    ax.set_xticks(x, labels)
    ax.set_xlim(-.40, len(x) - .60)
    return x


def line(ax, x, y, label, color, marker, dashed=False):
    ax.plot(x, y, marker=marker, label=label, color=color, markersize=6.5,
            linestyle="--" if dashed else "-", markeredgecolor="white", markeredgewidth=.9)
    ax.margins(y=.14)


def legend(fig, ax, y, columns):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, ncols=columns, loc="center", bbox_to_anchor=(.5, y),
               handlelength=2.3, columnspacing=2)


def budget_figure(data):
    keys = sorted(data["intervals"], key=int)
    rows = [data["intervals"][k] for k in keys]
    for row in rows:
        for image in row["records"]:
            pair = image["methods"]
            if pair["fixed_matched"]["added"] != pair["shared_matched"]["added"]:
                raise ValueError("Unmatched exchange counts")
    info = data["protocol"]
    n = len(rows[0]["records"])
    fig = document("相同交换页数下的预算分配与刷新间隔",
                   f"Full 轨迹回放   /   {n} 张图   /   每 {info['sample_every']} 步取样"
                   "   /   固定与共享策略在每个刷新点、每个层组内匹配实际交换页数")
    a = panel(fig, [.077, .235, .398, .447], "（a）非锚点视觉注意力覆盖率（%）")
    b = panel(fig, [.565, .235, .40, .447], "（b）共享预算相对固定配额的差值（百分点）")
    x = slots(a, keys)
    slots(b, keys)
    for method, name, color, marker, dash in (
        ("topk", "不限换页数的 Top-K", ORANGE, "^", True),
        ("fixed_matched", "每头固定配额", BLUE, "s", False),
        ("shared_matched", "按收益共享预算", TEAL, "o", False),
    ):
        line(a, x, [r["totals"][method]["coverage_pct"] for r in rows], name, color, marker, dash)
    legend(fig, a, .789, 3)
    b.axhline(0, color="#6F8491", lw=1.1)
    estimates = [row["matched_shared_minus_fixed"]["coverage_pct"] for row in rows]
    means = np.array([item["mean_diff_pp"] for item in estimates])
    bounds = np.array([r["bootstrap_95_pp"] or [m, m] for r, m in zip(estimates, means)])
    lo, hi = min(0, bounds.min(), means.min()), max(0, bounds.max(), means.max())
    span = max(.01, hi - lo)
    b.set_ylim(lo - span*.1, hi + span*.25)
    b.vlines(x, bounds[:, 0], bounds[:, 1], color=TEAL, lw=1.8)
    b.hlines(bounds.ravel(), np.repeat(x - .07, 2), np.repeat(x + .07, 2), color=TEAL, lw=1.5)
    b.scatter(x, means, s=46, color=TEAL, edgecolor="white", zorder=3)
    for i, m in enumerate(means):
        b.annotate(f"{m:+.2f}", (i, max(bounds[i, 1], m)), xytext=(0, 6),
                   textcoords="offset points", ha="center", fontsize=10, weight="bold")
    for ax in (a, b):
        ax.set_xlabel("刷新间隔（解码步）", labelpad=7)
    note = ("误差线为按论文 ID 聚类重采样的 95% 区间。" if info["papers_included"] > 1
            else "仅一个论文 ID，不估计置信区间。")
    fig.text(.044, .04, "各图等权平均。" + note + "覆盖率只衡量视觉注意力，不代表回答准确率。",
             fontsize=10, color=MUTED)
    return fig


def group_figure(data):
    keys = sorted(data["summary"], key=int)
    rows = [data["summary"][k] for k in keys]
    n = len(data["records"])
    fig = document("层组粒度对视觉缓存占用与注意力覆盖率的影响",
                   f"Full 固定输出重放   /   {n} 张图   /   每图最多 {data['max_tokens']} 个解码步"
                   f"   /   深层共 32 层，按层组入口选页")
    a = panel(fig, [.08, .256, .388, .43], "（a）视觉缓存及中转区（MiB）")
    b = panel(fig, [.568, .256, .388, .43], "（b）非锚点视觉注意力覆盖率（%）")
    x = slots(a, keys)
    slots(b, keys)
    for kind, label, color, marker, dash in (
        ("fixed", "固定每头页数 K", BLUE, "s", False),
        ("adjusted", "按四组方案的字节上限调整 K", ORANGE, "o", True),
    ):
        cost = [r[kind+"_bytes"] / 2**20 if r[kind+"_bytes"] is not None else np.nan for r in rows]
        coverage = [r[kind]["coverage_pct"] if r[kind]["coverage_pct"] is not None else np.nan for r in rows]
        line(a, x, cost, label, color, marker, dash)
        line(b, x, coverage, label, color, marker, dash)
    legend(fig, a, .79, 2)
    for ax in (a, b):
        ax.set_xlabel("层组数 G", labelpad=7)
    feasible = [r["adjusted"]["feasible"] for r in rows]
    detail = "     ".join(f"G={k}   {v}/{n}" for k, v in zip(keys, feasible))
    fig.text(.044, .095, "同预算下可行图数     " + detail, fontsize=10, color=MUTED)
    fig.text(.044, .035, "按可行图取均值。字节核算含浅层、锚点、活跃页、去重后的目录和两层中转区，未计模型权重及文本缓存。",
             fontsize=10, color=MUTED)
    return fig


def bars(ax, data, keys, labels):
    x = np.arange(len(labels))
    ax.set_xticks(x, labels)
    ax.set_xlim(-.53, len(labels) - .47)
    high = max(data[p][key] for p in "PDA" for key in keys)
    ax.set_ylim(0, (high or 1)*1.25)
    for i, (p, color, name) in enumerate((
        ("P", MUTED, "P  整集同步"), ("D", BLUE, "D  差集同步"), ("A", TEAL, "A  差集异步")
    )):
        ax.bar(x + (i-1)*.235, [data[p][key] for key in keys], width=.204,
               label=name, color=color)


def transport_figure(data):
    if data["first_group_columns"] != ["copy_start", "copy_end", "scatter_end", "work_start", "work_end"]:
        raise ValueError("Unsupported GPU event order")
    singles = [r for r in data["records"] if r["batch"] == 1]
    if not singles or not all(r["verified"] for r in singles):
        raise ValueError("Need verified single-request replays")
    n = sum(row["updates"] for row in singles) * data["groups"]
    fig = document("视觉页传输与计算的重叠及暴露等待",
                   f"{data['gpu']}   /   单请求轨迹 {len(singles)} 条   /   {n:,} 次层组更新"
                   f"   /   每条重复 {data['repeats']} 次   /   合成 KV 与矩阵计算", height=8.25)
    ax = fig.add_axes([.145, .565, .812, .22])
    ax.set_title("（a）首条轨迹首次回放的首个层组", loc="left", fontsize=12, pad=12, weight="bold")
    ax.grid(axis="x", color=GRID, lw=.8)
    ax.set_xlabel("相对层组起点的 GPU 时间（ms）", labelpad=5)
    ax.set_ylim(-.55, 4.55)
    ax.set_yticks([4, 3, 1, 0], ["D   传输流", "D   计算流", "A   传输流", "A   计算流"])
    ax.axhline(2, color=GRID, lw=.8)
    samples = {p: np.array(singles[0]["methods"][p]["first_group_ms"]) for p in ("D", "A")}
    xmax = max(v.max() for v in samples.values())
    ax.set_xlim(0, xmax*1.02)
    for policy, y in [("D", 3), ("A", 0)]:
        prior = 0.
        for i, (begin, copied, ready, start, stop) in enumerate(samples[policy], 1):
            for l, r, v, color in ((begin, copied, y+1, BLUE), (copied, ready, y+1, ORANGE),
                                   (prior, ready, y, WAIT), (start, stop, y, TEAL)):
                if r > l:
                    ax.barh(v, r-l, left=l, color=color, height=.66, linewidth=0)
            if stop-start > .025*xmax:
                ax.text(.5*(stop+start), y, str(i), ha="center", va="center", color="white", fontsize=9)
            prior = stop
    patches = [Patch(color=c, label=l) for c, l in (
        (BLUE, "主机到设备传输"), (ORANGE, "GPU 散回"),
        (TEAL, "层计算（数字为层序号）"), (WAIT, "暴露等待")
    )]
    fig.legend(handles=patches, loc="center", bbox_to_anchor=(.5, .866), ncols=4, columnspacing=1.9)
    # Retain the benchmark's aggregation: sum case-level medians and normalize
    # by all observed group updates. CPU gathering has no per-layer timestamps.
    values = {p: {k: v/n for k, v in data["single_summary"][p].items()} for p in "PDA"}
    a = panel(fig, [.083, .15, .385, .214], "（b）主机拼装与设备搬运（ms / 组）")
    b = panel(fig, [.571, .15, .385, .214], "（c）数据就绪前的等待（ms / 组）")
    bars(a, values, ["gather_cpu_ms", "h2d_ms", "scatter_ms"], ["CPU 拼装", "H2D 传输", "GPU 散回"])
    bars(b, values, ["entry_wait_ms", "later_wait_ms", "exposed_wait_ms"],
         ["入口层", "后续层合计", "总等待"])
    legend(fig, a, .444, 3)
    fig.text(.044, .053, "各分项取每条轨迹的中位数，求和后除以层组更新次数。CPU 仅有累计耗时，未进入上方 GPU 时间线。",
             color=MUTED, fontsize=10)
    fig.text(.044, .023, "时间区间可能重叠，分项不可直接相加。测量不含路由、索引回传和模型生成。",
             color=MUTED, fontsize=10)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dense", type=Path)
    parser.add_argument("--groups", type=Path)
    parser.add_argument("--transport", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not (args.dense or args.groups or args.transport):
        parser.error("Supply at least one input JSON")
    style()
    args.out.mkdir(parents=True, exist_ok=True)
    for source, render, name in (
        (args.dense, budget_figure, "table_4_3_budget"),
        (args.groups, group_figure, "fig_4_5_groups"),
        (args.transport, transport_figure, "fig_4_4_transport"),
    ):
        if source:
            export(render(json.loads(source.read_text(encoding="utf-8-sig"))), args.out, name)


if __name__ == "__main__":
    main()
