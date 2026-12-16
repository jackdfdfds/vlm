"""Render chapter 4 diagnostics as 300 dpi PNG and portable outlined SVG.

python -m experiments.ch4.plot_diagnostics --dense dense.json --groups groups.json \
    --transport transport.json --out outputs/ch4_probe/figures
python -m experiments.ch4.plot_diagnostics --long-one long1.json --long-four long4.json \
    --out outputs/ch4_probe/figures

The two long system reports must be supplied together. Uses matplotlib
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


BATCHES = (1, 4, 8, 16)
CURVES = {
    "F": ("完整缓存", MUTED, "o", "-"),
    "T": ("仅轮首", BLUE, "s", "--"),
    "E": ("每步刷新", ORANGE, "^", "-"),
    "D20": ("同步差集", "#7851A1", "D", "--"),
    "A20": ("异步差集", TEAL, "v", "-"),
}


def system_data(report, images, steps):
    """Validate each scenario. Missing cells and failed trials remain missing."""
    cfg = report["configuration"]
    if not cfg.get("gpu") or cfg["steps"] != steps or cfg["mode"] != "full_greedy_fixed_replay":
        raise ValueError(f"Expected a GPU Full greedy replay for {images} image(s), {steps} steps")
    cells, pairs = {}, {}
    for row in report["cells"]:
        method, batch = row["method"], row["batch"]
        if row["images"] != images or batch not in BATCHES or method not in CURVES:
            raise ValueError("Unexpected image count, method, or batch size in long replay")
        if (batch, method) in cells:
            raise ValueError("Duplicate long replay cell")
        n, speed = row["successes"], row["decode_tok_s"]
        if n < 0 or (n == 0 and speed is not None):
            raise ValueError("Inconsistent successful trial count")
        if n:
            if speed is None or not np.isfinite(speed) or speed <= 0:
                raise ValueError("Invalid successful trial throughput")
            if row["refresh_steps_per_trial"] + row["nonrefresh_steps_per_trial"] != steps:
                raise ValueError("Inconsistent recorded decode length")
        cells[batch, method] = row
    if not cells:
        raise ValueError("Empty long replay")
    for row in report["comparisons"]:
        batch = row["batch"]
        if row["images"] != images or batch not in BATCHES:
            raise ValueError("Paired row outside requested scenario")
        if (row["left"], row["right"]) != ("A20", "E"):
            continue
        n = row["n"]
        available = min(cells.get((batch, m), {}).get("successes", 0) for m in ("A20", "E"))
        if batch in pairs or not 0 <= n <= available:
            raise ValueError("Duplicate or unpaired A20/E result")
        for key in ("end_to_end_ratio", "accounted_ratio"):
            value = row[key]
            if value is not None and (not n or not np.isfinite(value) or value < 0):
                raise ValueError("Invalid paired ratio")
        pairs[batch] = row
    return cells, pairs


def speed_panel(fig, left, cells, title, high):
    ax = panel(fig, [left, .637, .392, .181], title)
    x = slots(ax, [f"BS {b}" for b in BATCHES])
    ax.set_ylim(0, high * 1.12 if high else 1)
    # Slight horizontal dodge within each batch keeps nearly identical speeds
    # legible. The aligned table below also reports the unshifted medians.
    for col in x:
        ax.axvspan(col-.205, col+.205, color="#F2F6F7", zorder=-1)
    for i, (method, (label, color, marker, linestyle)) in enumerate(CURVES.items()):
        values = []
        y = -.25 - .133*i
        ax.text(-.33, y, method, ha="right", va="center", transform=ax.get_xaxis_transform(),
                color=color, weight="bold", fontsize=9.5)
        for j, batch in enumerate(BATCHES):
            value = cells.get((batch, method), {}).get("decode_tok_s")
            values.append(np.nan if value is None else value)
            ax.text(j, y, "—" if value is None else f"{value:.2f}", ha="center", va="center",
                    transform=ax.get_xaxis_transform(), color=color, fontsize=9.5)
        ax.plot(x + (i-2)*.086, values, color=color, linestyle=linestyle, lw=1.5,
                marker=marker, markersize=6.5, markeredgecolor="white", markeredgewidth=.75,
                label=f"{method}  {label}")
    return ax


def ratio_panel(fig, left, title, pairs, metric, reference):
    ax = panel(fig, [left, .147, .392, .193], title)
    x = slots(ax, [f"BS {b}" for b in BATCHES])
    multiplier = 100 if metric == "accounted_ratio" else 1
    limit = reference
    ax.axhline(reference, color=MUTED, linestyle=(0, (4, 3)), lw=1.2, zorder=1)
    for series, offset, name, color in zip(pairs, [-.167, .167], ["单图", "四图"], [BLUE, TEAL]):
        values = [series.get(batch, {}).get(metric) for batch in BATCHES]
        heights = [v*multiplier if v is not None else np.nan for v in values]
        marks = ax.bar(x+offset, heights, width=.30, label=name, color=color, zorder=2)
        for mark, h in zip(marks, heights):
            if np.isfinite(h):
                limit = max(limit, h)
                text = f"{h:.1f}%" if multiplier == 100 else f"{h:.2f}"
                pos = h
            else:
                text, pos = "—", 0
            ax.annotate(text, (mark.get_x()+mark.get_width()/2, pos), xytext=(0, 4),
                        textcoords="offset points", ha="center", color=color, fontsize=9.3,
                        weight="bold", bbox=dict(facecolor="white", edgecolor="none", pad=.2))
    ax.set_ylim(0, limit*1.20)
    return ax


def system_figure(one, four):
    first, one_pairs = system_data(one, 1, 1024)
    second, four_pairs = system_data(four, 4, 256)
    cfg, other = one["configuration"], four["configuration"]
    for key in ("gpu", "model", "torch", "transformers", "side"):
        if cfg[key] != other[key]:
            raise ValueError(f"Long replay configurations differ in {key}")
    speeds = [r["decode_tok_s"] for cells in (first, second) for r in cells.values() if r["successes"]]
    high = max(speeds, default=0)
    fig = document("不同批量下的解码吞吐与传输开销",
                   f"{cfg['gpu']}   /   {cfg['model']}   /   每图 {cfg['side']} × {cfg['side']} 像素"
                   "   /   回放完整缓存的贪心轨迹，遇到 EOS 仍运行至固定长度", height=10)
    a = speed_panel(fig, .08, first, "（a）单图 1024 步 · 解码吞吐（token/s）", high)
    speed_panel(fig, .567, second, "（b）四图 256 步 · 解码吞吐（token/s）", high)
    legend(fig, a, .886, 5)
    pair = (one_pairs, four_pairs)
    c = ratio_panel(fig, .08, "（c）含预填充的吞吐比  A20 / E", pair, "end_to_end_ratio", 1.)
    ratio_panel(fig, .567, "（d）核算传输字节比  A20 / E（%）", pair, "accounted_ratio", 100/3)
    legend(fig, c, .411, 2)
    sizes = [" / ".join(str(s[b]["n"]) if b in s and s[b]["n"] else "—" for b in BATCHES)
             for s in pair]
    fig.text(.044, .085, "上排为成功试验的中位数，同一批量的标记横向错开。下排为逐次配对比值的中位数，虚线分别表示 1 倍和 1/3。",
             color=MUTED, fontsize=9.8)
    fig.text(.044, .055, f"按批量从小到大，配对次数为单图 {sizes[0]}，四图 {sizes[1]}。横线表示缺测或无有效比值。",
             color=MUTED, fontsize=9.8)
    fig.text(.044, .025, "核算字节包括视觉 KV 归档、刷新及路由索引。含预填充的吞吐不计 CPU 图像预处理。",
             color=MUTED, fontsize=9.8)
    return fig


def temporal_figure(folder):
    """Show paired differences and independent generation outcomes on the same charts."""
    replay, window, controls, quality = [
        json.loads((folder / f"{name}.json").read_text(encoding="utf-8-sig"))
        for name in ("replay", "window", "controls", "quality")
    ]
    cfg = replay["protocol"]
    n = cfg["images"]
    traces = {r["row"]: r["trace_sha256"] for r in replay["records"]}
    if (len(traces) != n or quality["charts"] != n
            or set(traces) != {r["row"] for r in quality["records"]}
            or any({r["row"]: r["trace_sha256"] for r in d["records"]} != traces
                   for d in (window, controls))
            or not quality["fit_sha256"] == window["protocol"]["fit_sha256"]
            == controls["protocol"]["window_fit_sha256"]):
        raise ValueError("Different chart sets, traces or window predictors")
    fig = document("相同换页量下的视觉注意力覆盖与独立问答结果",
                   f"CharXiv 开发集   /   {n} 张图   /   Full 回放 {cfg['steps']:,} 步"
                   f"   /   双轮问答每题 1 个种子，第二轮上限 {quality['limit']:,} 个词元", 5.6)
    a = fig.add_axes([.195, .225, .303, .50])
    b = fig.add_axes([.648, .225, .304, .50])
    fig.text(.044, .785, "等交换页数的覆盖率差值（百分点）", fontsize=12, weight="bold")
    fig.text(.572, .785, "掩码自由生成（题数）", fontsize=12, weight="bold")
    pairs = [(replay, "H5", "P20"), (replay, "H5", "EMA8"),
             (window, "Window", "P20"), (controls, "Window", "Current"),
             (window, "Window", "EMA8"), (controls, "Window", "NoPeers")]
    a.set_yticks(range(len(pairs)), [f"{l} − {r}" for _, l, r in pairs], fontsize=10)
    a.axvline(0, lw=1.1, ls="--", color=MUTED)
    for y, (data, left, right) in enumerate(pairs):
        pair = data["comparisons"][f"{left}_minus_{right}_matched"]
        if any(r["methods"][pair["left"]]["added"] != r["methods"][pair["right"]]["added"]
               for r in data["records"]):
            raise ValueError("Unmatched temporal exchange counts")
        stats = pair["coverage_pct"]
        diff = stats["mean_diff_pp"]
        low, high = stats["bootstrap_95_pp"]
        color = TEAL if low > 0 else ORANGE if high < 0 else MUTED
        a.hlines(y, low, high, color=color, lw=2.3)
        a.scatter(diff, y, s=58, color=color, edgecolor="white", zorder=3)
        a.annotate(f"{diff:+.3f}", (high, y), xytext=(7, 0),
                   textcoords="offset points", va="center", color=color, fontsize=10)
    a.margins(x=.06)
    a.set_xlim(right=a.get_xlim()[1] + .34 * np.ptp(a.get_xlim()))
    a.xaxis.set_major_locator(MaxNLocator(6))
    labels = ["F", "P20", "H5", "Mean5", "EMA8", "Window"]
    b.set_yticks(range(len(labels)), ["Full"] + labels[1:])
    for key, label, color, shift in (("strict", "严格答对", BLUE, -.17),
                                     ("truncated", "截断", ORANGE, .17)):
        counts = [quality["totals"][m][key] for m in labels]
        bars = b.barh(np.arange(len(labels)) + shift, counts, .29, color=color, label=label)
        b.bar_label(bars, padding=4, fontsize=9, color=color)
    b.legend(loc="lower right", bbox_to_anchor=(1.04, 1.07), ncols=2,
             columnspacing=1.1, handlelength=1.3, handletextpad=.4)
    b.set_xlim(0, b.get_xlim()[1] * 1.08)
    b.xaxis.set_major_locator(MaxNLocator(6, integer=True))
    for ax in (a, b):
        ax.set_ylim(len(labels) - .46, -.54)
        ax.grid(axis="x", color=GRID, lw=.8)
    fig.text(.044, .095, "左图每对方法在每次刷新时逐层组、逐头配平换页量。横线为按论文配对重采样的 95% 区间，灰色表示区间含零。",
             color=MUTED, fontsize=9.7)
    fig.text(.044, .044, "右图按各方法独立生成的答案计分，截断计错，未配平换页量。问答和回放使用相同图表，覆盖率不能替代正确率。",
             color=MUTED, fontsize=9.7)
    return fig


def phase_figure(folder):
    """All-layer coverage effects and free-generation outcomes on the same charts."""
    replay, quality = [json.loads((folder / f"{name}.json").read_text(encoding="utf-8-sig"))
                       for name in ("replay", "quality")]
    cfg = replay["protocol"]
    rows = {r["row"]: r["paper"] for r in replay["records"]}
    if (len(rows) != cfg["images"] or len(rows) != quality["pairs"]
            or rows != {r["row"]: r["paper"] for r in quality["records"]}
            or cfg["layers"] != 32 or cfg["entries"] != [4, 12, 20, 28]):
        raise ValueError("Expected matching chart identities and four eight-layer groups")
    fig = document("分配刷新机会后，组内后续层能否受益？",
                   f"CharXiv 开发集   /   {len(rows)} 张图   /   完整缓存轨迹 {cfg['steps']:,} 步"
                   f"   /   双轮问答每题 1 个种子，第二轮上限 {quality['limit']:,} 个词元", 6.0)
    a = fig.add_axes([.144, .234, .352, .50])
    b = fig.add_axes([.647, .234, .304, .50])
    fig.text(.044, .788, "相对均匀错峰的覆盖率差值（百分点）", fontsize=12, weight="bold")
    fig.text(.555, .788, "掩码问答（题数）", fontsize=12, weight="bold")
    a.axvline(0, lw=1.1, ls="--", color=MUTED)
    levels = [("全部 32 层", "coverage_pct"), ("4 个入口层", "entry_coverage_pct"),
              ("28 个后续层", "follow_coverage_pct")]
    a.set_yticks(range(3), [t for t, _ in levels], fontsize=10)
    a.set_ylim(2.42, -.42)
    lo, hi = 0, 0
    for name, group, color, offset in (("Focus3", 3, TEAL, -.18), ("Focus4", 4, BLUE, .18)):
        pair = replay["comparisons"][f"{name}_minus_Even_matched"]
        if any(r["methods"][pair["left"]]["added"] != r["methods"][pair["right"]]["added"]
               for r in replay["records"]):
            raise ValueError("Unmatched exchanges")
        for index, (_, metric) in enumerate(levels):
            y = index + offset
            value = pair[metric]["mean_diff_pp"]
            left, right = pair[metric]["bootstrap_95_pp"]
            lo, hi = min(lo, left, value), max(hi, right, value)
            a.hlines(y, left, right, color=color, lw=2.2)
            a.scatter(value, y, s=62, color=color, edgecolor="white", zorder=3,
                      label=f"第 {group} 组优先" if index == 0 else None)
            a.annotate(f"{value:+.3f}", (right, y), xytext=(6, 0), va="center",
                       textcoords="offset points", color=color, fontsize=9.5)
    margin = max(hi - lo, .01)
    a.set_xlim(lo - .08 * margin, hi + .30 * margin)
    a.xaxis.set_major_locator(MaxNLocator(6))
    a.legend(loc="lower left", bbox_to_anchor=(-.31, -.34), ncols=2)
    labels = ["F", "P20", "EMA8", "Even", "Focus3", "Focus4"]
    b.set_yticks(range(len(labels)), ["完整缓存", "P20", "同步 EMA", "均匀错峰", "第 3 组优先", "第 4 组优先"],
                 fontsize=10)
    for key, label, color, offset in (("strict", "严格答对", BLUE, -.17),
                                      ("truncated", "截断", ORANGE, .17)):
        heights = [quality["totals"][m][key] for m in labels]
        bars = b.barh(np.arange(len(labels)) + offset, heights, .29, color=color, label=label)
        b.bar_label(bars, padding=4, fontsize=9, color=color)
    b.set_ylim(len(labels) - .5, -.5)
    b.set_xlim(0, b.get_xlim()[1] * 1.10)
    b.xaxis.set_major_locator(MaxNLocator(6, integer=True))
    b.legend(loc="lower left", bbox_to_anchor=(-.34, -.34), ncols=2)
    for ax in (a, b):
        ax.grid(axis="x", color=GRID, lw=.8)
    fig.text(.044, .044, "左图在每次刷新时配平新增页数，横线为按论文配对重采样的 95% 区间。右图独立生成，截断计错，未配平换页量。",
             color=MUTED, fontsize=9.5)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dense", type=Path)
    parser.add_argument("--groups", type=Path)
    parser.add_argument("--transport", type=Path)
    parser.add_argument("--long-one", type=Path, help="system_report JSON, single image, 1024 steps")
    parser.add_argument("--long-four", type=Path, help="system_report JSON, four images, 256 steps")
    parser.add_argument("--temporal", type=Path, help="Directory of replay, window, controls and quality reports")
    parser.add_argument("--phase", type=Path, help="Directory of all-layer staggered replay and quality reports")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if bool(args.long_one) != bool(args.long_four):
        parser.error("Supply both --long-one and --long-four")
    if not (args.dense or args.groups or args.transport or args.long_one or args.temporal or args.phase):
        parser.error("Supply at least one input JSON")
    style()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.phase:
        export(phase_figure(args.phase), args.out, "phase_validation")
    if args.temporal:
        export(temporal_figure(args.temporal), args.out, "validation")
    if args.long_one:
        one, four = [json.loads(src.read_text(encoding="utf-8-sig"))
                     for src in (args.long_one, args.long_four)]
        export(system_figure(one, four), args.out, "table_4_2_system")
    for source, render, name in (
        (args.dense, budget_figure, "table_4_3_budget"),
        (args.groups, group_figure, "fig_4_5_groups"),
        (args.transport, transport_figure, "fig_4_4_transport"),
    ):
        if source:
            export(render(json.loads(source.read_text(encoding="utf-8-sig"))), args.out, name)


if __name__ == "__main__":
    main()
