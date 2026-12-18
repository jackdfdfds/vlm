"""Offline Chapter 4 directory and resource figures. Use --limits for prompt sensitivity."""
import argparse
import json
from pathlib import Path

from matplotlib import font_manager, rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np

from experiments.ch4.natural_ablation_plot import frontier


INK, SUB, PALE = "#122E42", "#486478", "#D6E2E8"
TEAL, RUST, BLUE = "#006D62", "#A74714", "#345A9F"
TARGETS = ("R20", "R30")
FIXED = ("R083", "R20", "R30", "R50", "R75", "all_pages")


def validate(report):
    p, measured = report["protocol"], report["unmatched"]
    if (p["stage"] != 2 or len(p["seeds"]) != 5 or p["candidates"] != list(FIXED[:4])
            or p["widths"] != dict(D1=6, D2=11, D3=22, D4=44, D5=50)):
        raise ValueError("Expected the completed D1–D5 and direct-gain report")
    for layout in ("mixed", "within_source"):
        for t in TARGETS:
            methods = report[layout][t]
            ref = measured[t]
            for m in methods.values():
                if (not np.isclose(300*m["accuracy"], m["correct"])
                        or not all(np.isclose(m[k], ref[k]) for k in ("total_k", "refill_mib", "kv_mib"))
                        or m["peak_k"] > ref["peak_k"] or m["peak_kv_mib"] > ref["peak_kv_mib"]
                        or m["correct"] > methods["oracle"]["correct"]+1e-6):
                    raise ValueError("Unmatched cost or population in the directory report")


def canvas(title, subtitle, height, stats=()):
    fig = Figure(figsize=(16, height), dpi=140, facecolor="white")
    FigureCanvasAgg(fig)
    fig.text(.04, .935, title, va="center", size=21, weight="bold")
    fig.text(.04, .886, subtitle, va="center", color=SUB, size=11)
    for x, (name, value, color) in zip((.671, .8, .924), stats):
        fig.text(x, .95, name, color=SUB, va="center", ha="center", size=10)
        fig.text(x, .899, value, va="center", ha="center", size=19, color=color, weight="bold")
    line(fig, .04, .96, .85)
    return fig


def line(fig, left, right, y):
    fig.add_artist(Line2D([left, right], [y, y], transform=fig.transFigure, color=PALE, lw=.9))


def shade(fig, x, y, w, h, color):
    fig.add_artist(Rectangle((x, y), w, h, transform=fig.transFigure, fc=color, ec="none", zorder=0))


def table(fig, x, top, width, height, headings, rows, left, targets, auc=False):
    """Rows hold score counts. Tint by difference from the matching fixed budget."""
    w = (width-left)/len(headings)
    for j, name in enumerate(headings):
        fig.text(x+left+(j+.5)*w, top, name, ha="center", va="center", color=SUB, size=10)
    line(fig, x, x+width, top-height*.55)
    for i, (label, values) in enumerate(rows, 1):
        y = top-height*(i+.1)
        fig.text(x, y, label, va="center", size=10.5)
        for j, v in enumerate(values):
            col = x+left+w*j
            if auc and j >= len(headings)-2:
                text, fill, color = f"{v:.3f}", "#EFF3F8", BLUE
            else:
                diff = v-targets[j]
                tint = TEAL if diff > 0 else RUST
                alpha = min(.42, abs(diff)*.035) if label != "事后上界" else 0
                fill = 1-alpha*(1-np.array(to_rgb(tint))) if alpha else "#F1F5F7"
                text, color = f"{v:g}", tint if alpha else INK
            shade(fig, col+.001, y-height*.454, w-.002, height*.908, fill)
            fig.text(col+.5*w, y, text, ha="center", va="center", color=color, size=11,
                     weight="bold" if label in ("D2  错转对概率", "错转对概率") else "normal")


def directory_plot(report, folder):
    mixed = report["mixed"]
    main = mixed["R20"]
    fixed = [mixed[t]["fixed"]["correct"] for t in TARGETS for _ in range(2)]
    headers = [("固定 20%", "fixed", INK), ("D2 错转对概率", "lr_D2_rescue", TEAL),
               ("事后上界", "oracle", SUB)]
    fig = canvas("共享视觉目录与召回预算分配",
                 "Qwen2.5-VL-7B-Instruct    /    600 题训练    /    300 题开发验证    /    20% 为主资源点",
                 10.8, [(name, f'{main[m]["accuracy"]:.2%}', c) for name, m, c in headers])

    def section(x, y, title, sub):
        fig.text(x, y, title, weight="bold", size=14, va="center")
        fig.text(x, y-.036, sub, color=SUB, size=10, va="center")

    section(.04, .806, "目录特征与浅层语义", "各档答对概率由逻辑回归预测。融合时加入 6 维浅层语义。")
    section(.516, .806, "预测目标与加档收益", "最后两列的 AUC 衡量能否识别 20% 答错、50% 答对的问题。")
    names = ("头均值压缩 · 6 维", "头均值 · 11 维", "均值与标准差 · 22 维",
             "逐头保留 · 44 维", "逐头加重叠率 · 50 维")
    rows = [(f"D{i}  {text}", [mixed[t][f"{prefix}D{i}"]["correct"] for t in TARGETS
                               for prefix in ("lr_", "lr_early_")]) for i, text in enumerate(names, 1)]
    table(fig, .04, .722, .437, .039, ["20% 目录", "20% 融合", "30% 目录", "30% 融合"],
          rows, .175, fixed)
    rows = []
    for name, suffix in (("各档答对概率", ""), ("错转对概率", "_rescue"), ("净收益", "_net"),
                         ("每 MiB 净收益", "_cost")):
        keys = ["lr_D2"+suffix, "lr_D5"+suffix]
        counts = [mixed[t][k]["correct"] for t in TARGETS for k in keys]
        rows.append((name, counts+[report["gain"]["methods"][k]["auc"] for k in keys]))
    table(fig, .516, .722, .444, .039, ["20% D2", "20% D5", "30% D2", "30% D5", "AUC D2", "AUC D5"],
          rows, .106, fixed, auc=True)
    fig.text(.516, .523, "所有计数均为答对题数。青色高于同成本固定档，橙色低于固定档。", color=SUB, size=10)
    line(fig, .04, .96, .486)
    section(.04, .448, "对跨来源调剂的依赖", "禁止调剂时，每批每个数据集均保留本来源固定档总页数。")
    section(.516, .448, "20% 预算下的配对差值", "正确率差，单位为百分点。两类 95% 区间分别按图和整批重采样。")
    rows = [(name, [report[group][t][k]["correct"] for t in TARGETS for group in ("mixed", "within_source")])
            for name, k in (("固定档", "fixed"), ("D2  各档答对概率", "lr_D2"),
                            ("D5  各档答对概率", "lr_D5"), ("D2  错转对概率", "lr_D2_rescue"),
                            ("D5  错转对概率", "lr_D5_rescue"), ("事后上界", "oracle"))]
    table(fig, .04, .364, .437, .0355, ["20% 允许", "20% 禁止", "30% 允许", "30% 禁止"], rows, .175, fixed)
    contrasts = [
        ("D5 − D2", "lr_D5", "lr_D2"), ("D5 − D4", "lr_D5", "lr_D4"),
        ("融合 D5 − D5", "lr_early_D5", "lr_D5"),
        ("D5 净收益 − D5", "lr_D5_net", "lr_D5"),
        ("D2 错转对 − D2", "lr_D2_rescue", "lr_D2"),
        ("D2 错转对 − 固定", "lr_D2_rescue", "fixed")]
    ax = fig.add_axes([.66, .13, .244, .223])
    ax.set(ylim=(5.5, -.5), xlim=(-6, 8.5), yticks=[], xticks=np.arange(-6, 9, 2))
    ax.tick_params(length=0, pad=4, labelsize=9)
    ax.grid(axis="x", color="#E2E9ED")
    ax.axvline(0, color="#8CA3B1", lw=1)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i, (label, key, ref) in enumerate(contrasts):
        item = main[key]["comparisons"][ref]
        delta = item["delta_pp"]
        for field, shift, color, marker in (("image_ci", -.117, TEAL, "o"), ("batch_ci", .117, BLUE, "s")):
            ax.plot(item[field], [i+shift]*2, color=color, lw=1.9, solid_capstyle="round")
            ax.plot(delta, i+shift, marker, color=color, ms=5.5, mec="white", mew=.5)
        ax.text(-.59, i, label, transform=ax.get_yaxis_transform(), va="center", size=10.5)
        ax.text(1.21, i, f"{delta:+.2f}" if delta else "0.00", transform=ax.get_yaxis_transform(),
                ha="right", va="center", color=INK)
    for x, color, marker, text in ((.73, TEAL, "o", "按图"), (.817, BLUE, "s", "按批")):
        fig.add_artist(Line2D([x], [.365], color=color, marker=marker, ms=5.5, transform=fig.transFigure))
        fig.text(x+.009, .365, text, va="center", size=9.5, color=color)
    line(fig, .04, .96, .088)
    fig.text(.04, .054, "可选档为 8.3%、20%、30%、50%。逐批匹配固定档总页数并限制峰值页数和视觉驻留。除“禁止”列外均允许批内跨来源调剂。", size=10, color=SUB)
    fig.text(.04, .022, "旧短答协议，最多 64 词元，沿用主评分。5 个种子共用开发集。区间基于锁定的分配，各重采样 5,000 次，未校正多重比较。事后上界使用真实得分。", size=10, color=SUB)
    fig.savefig(folder/"directory_heads.png")


def pareto(report, folder):
    measured, mixed = report["unmatched"], report["mixed"]
    # With this fixed set of images, resident anchor + shallow + directory
    # bytes have a constant mean. Check before putting KV on a second scale.
    offset = measured["R20"]["kv_mib"]-measured["R20"]["refill_mib"]
    candidates = [measured[k] for k in FIXED]+[m for t in TARGETS for m in mixed[t].values()]
    if any(not np.isclose(row["kv_mib"]-row["refill_mib"], offset) for row in candidates):
        raise ValueError("Inconsistent visual KV offset")
    fig = canvas("视觉回填成本与问答准确率",
                 "300 题开发验证    /    旧短答协议与主评分    /    自适应方法在 20% 和 30% 两个资源点离线回放",
                 8.25)
    ax = fig.add_axes([.079, .263, .475, .471])
    ax.set(ylim=(67, 91), xlim=(1, 29), yticks=np.arange(68, 91, 4))
    ax.set_ylabel("问答正确率（%）", labelpad=10)
    ax.set_xlabel("平均视觉回填量（MiB / 题）", labelpad=8)
    ax.grid(color="#E1E8EC", lw=.8)
    ax.set_axisbelow(True)
    alt = ax.secondary_xaxis("top", functions=(lambda x: x+offset, lambda x: x-offset))
    alt.set_xlabel("平均视觉驻留，含目录（MiB / 题）", labelpad=8)
    ticks = [measured[k]["refill_mib"] for k in FIXED]
    for axis, values in ((ax, ticks), (alt, np.array(ticks)+offset)):
        axis.set_xticks(values, [f"{x:.2f}" for x in values])
        axis.tick_params(length=0, labelsize=9, pad=5)
        for spine in axis.spines.values():
            spine.set_visible(False)

    def xy(row):
        return row["refill_mib"], row["accuracy"]*100

    pts = [xy(measured[l]) for l in FIXED]
    ax.scatter(*zip(*pts), label="固定档", s=33, color=INK, zorder=5)
    ax.axhline(100*measured["F"]["accuracy"], color=SUB, ls=":", lw=1.1, label="Full 正确率")
    for name, (x, y) in zip(("8.3%", "20%", "30%", "50%", "75%", "全页"), pts):
        offsets = {"20%": (20, -4), "30%": (20, -4), "75%": (0, 8)}
        ax.annotate(name, (x, y), xytext=offsets.get(name, (0, -15)),
                    ha="center", textcoords="offset points", color=INK, size=9.5,
                    bbox=dict(facecolor="white", edgecolor="none", pad=.5))
    options = [xy(m) for t in TARGETS for k, m in mixed[t].items() if k not in ("oracle", "fixed")]
    front = frontier(pts+options)
    ax.scatter(*zip(*options), color="#B5C7D3", s=18, zorder=3)
    ax.plot(*zip(*front), color=TEAL, lw=1.65, label="探索性前沿", zorder=2)
    for group, key, marker, color, label in (("mixed", "lr_D2_rescue", "o", TEAL, "D2 错转对"),
                                            ("within_source", "lr_D2_rescue", "s", RUST, "D2 错转对 · 禁止调剂"),
                                            ("mixed", "oracle", "^", BLUE, "事后上界")):
        points = [xy(report[group][t][key]) for t in TARGETS]
        ax.scatter(*zip(*points), marker=marker, color=color, edgecolors="white", linewidths=.7,
                   label=label, s=71, zorder=6)
    fig.legend(*ax.get_legend_handles_labels(), loc="center", bbox_to_anchor=(.317, .143), ncol=6,
               frameon=False, fontsize=9.5, handlelength=1.1, handletextpad=.4, columnspacing=1.3)

    fig.text(.598, .781, "两个等额资源点", size=14, weight="bold")
    fig.text(.598, .731, "每批均限制单题峰值页数与视觉驻留。下表为正确率。", size=10, color=SUB)
    for x, title in ((.598, "选档方式"), (.8, "20% 等额"), (.91, "30% 等额")):
        fig.text(x, .663, title, ha="left" if x == .598 else "center", size=10, color=SUB)
    line(fig, .598, .96, .64)
    methods = (("固定档", "mixed", "fixed", INK), ("D2 各档答对概率", "mixed", "lr_D2", INK),
               ("D5 各档答对概率", "mixed", "lr_D5", INK), ("D2 错转对概率", "mixed", "lr_D2_rescue", TEAL),
               ("D2 错转对 · 禁止调剂", "within_source", "lr_D2_rescue", RUST),
               ("事后上界", "mixed", "oracle", BLUE))
    for i, (name, group, key, color) in enumerate(methods):
        y = .606-i*.061
        if i in (3, 4):
            shade(fig, .59, y-.028, .37, .056, "#E6F3F0" if i == 3 else "#FEF0E7")
        fig.text(.598, y, name, va="center", color=color, size=11)
        for t, x in zip(TARGETS, (.8, .91)):
            fig.text(x, y, f'{report[group][t][key]["accuracy"]:.2%}', ha="center", va="center",
                     color=color, weight="bold", size=12)
    line(fig, .598, .96, .259)
    fig.text(.598, .206, "禁止调剂时，同一批内各来源只能使用自己的预算。", color=SUB, size=10)
    fig.text(.598, .159, "四档候选预算为 8.3%、20%、30% 和 50%。", color=SUB, size=10)
    line(fig, .04, .96, .105)
    fig.text(.04, .065, "灰点为允许调剂时的候选策略。前沿只连接实测固定档和等额回放的非支配点，排除使用真实得分的事后上界。Full 常驻仅给出正确率参考。", color=SUB, size=10)
    fig.text(.04, .026, "两条横轴对应同一批题的两种资源统计。视觉驻留还包括固定浅层、锚点和目录开销。开发集结果未经独立留出验证，实际推理加速仍待测量。", color=SUB, size=10)
    fig.savefig(folder/"directory_heads_pareto.png")


def limits_plot(report, folder):
    """Keep table-only prompt diagnostics separate from mixed, old-prompt refits."""
    dev, refit = report["dev"], report["legacy_refit"]
    labels = (*FIXED, "F")
    if dev["questions"] != 60 or tuple(report["protocol"]["labels"]) != labels:
        raise ValueError("Expected seven lanes on 60 dev tables")
    cols = (("legacy_64", "formatted"), ("legacy_128", "formatted"), ("number_64", "formatted"),
            ("legacy_64", "truncated"), ("legacy_128", "truncated"))
    rows = np.array([[dev["cells"][p]["fixed"][lane][m] for p, m in cols] for lane in labels])
    if np.any((rows < 0) | (rows > 60)) or np.any(rows[:, :2]+rows[:, 3:] > 60):
        raise ValueError("Impossible table counts")
    fig = canvas("生成长度、回答格式与预算预测目标",
                 "Qwen2.5-VL-7B-Instruct    /    开发集诊断    /    左侧仅含表格题，右侧包含全部五个数据集", 8.2)
    fig.text(.04, .78, "TabMWP 表格题   /   每列 60 题", weight="bold", size=14)
    fig.text(.04, .732, "原提示要求简短回答，数字提示要求只输出一个数。64 和 128 为词元上限。", color=SUB, size=10)
    fig.text(.52, .78, "混合批次预算分配   /   每列 300 题", weight="bold", size=14)
    fig.text(.52, .732, "仅用原提示，最多 128 词元。每种评分均用对应的 600 题训练标签重新拟合。", color=SUB, size=10)
    for x, text, color in ((.227, "主评分答对题数", TEAL), (.405, "原提示截断题数", RUST),
                           (.722, "主评分答对题数", INK), (.878, "首尾一致性诊断答对题数", BLUE)):
        fig.text(x, .66, text, color=color, weight="bold", ha="center")
    line(fig, .04, .476, .588)
    line(fig, .52, .96, .588)
    fig.text(.04, .609, "固定档", size=10, color=SUB)
    for j, title in enumerate(("原 64", "原 128", "数字 64", "原 64", "原 128")):
        x = .156+.071*j
        fig.text(x, .609, title, ha="center", color=SUB, size=10)
        for i, value in enumerate(rows[:, j]):
            y = .554-.057*i
            if j == 0:
                label = ("8.3%", "20%", "30%", "50%", "75%", "全页", "Full 常驻")[i]
                fig.text(.04, y, label, va="center", size=10.5)
            color = TEAL if j < 3 else RUST
            ratio = value/(60 if j < 3 else max(1, rows[:, 3:].max()))
            shade(fig, x-.0345, y-.026, .069, .052, 1-(.045+.26*ratio)*(1-np.array(to_rgb(color))))
            fig.text(x, y, str(value), ha="center", va="center", color=color if value else SUB)
    fig.text(.04, .132, f"Full 常驻延长至 128 词元后，截断从 {rows[-1, 3]} 题降至 {rows[-1, 4]} 题，"
             f"主评分答对数从 {rows[-1, 0]} 题增至 {rows[-1, 1]} 题。", color=SUB, size=10)

    methods = (("固定档", "fixed"), ("D2 各档答对概率", "lr_D2"),
               ("D2 错转对概率", "lr_D2_rescue"), ("事后上界", "oracle"))
    for j, (key, target) in enumerate((k, t) for k in ("128", "endpoint_128") for t in TARGETS):
        scores = refit[key]["mixed"][target]
        x = .683+.078*j
        fig.text(x, .609, target[1:]+"% 等额", color=SUB, ha="center", size=10)
        counts = [scores[name]["correct"] for _, name in methods]
        if (counts[0] != refit[key]["dev_correct"][labels.index(target)]
                or min(counts) < 0 or max(counts) != counts[3] or counts[3] > 300):
            raise ValueError("Invalid mixed-budget comparison")
        for i, (label, _) in enumerate(methods):
            y = .554-.057*i
            if j == 0:
                fig.text(.52, y, label, va="center", size=10.5)
            best = i in (1, 2) and counts[i] == max(counts[1:3])
            shade(fig, x-.038, y-.026, .076, .052, "#D2EBE5" if best else "#F2F6F9")
            fig.text(x, y, f"{counts[i]:g}", ha="center", va="center", color=TEAL if best else INK,
                     weight="bold" if best else "normal")
        delta = counts[2]-counts[1]
        fig.text(x, .32, f"{delta:+g}", color=TEAL if delta >= 0 else RUST, weight="bold", ha="center")
        contrast = scores["lr_D2_rescue"]["vs_correctness"]
        if not np.isclose(delta/3, contrast["delta_pp"]):
            raise ValueError("Paired contrast is not for 300 dev questions")
        for i, field in enumerate(("image_ci", "batch_ci")):
            lo, hi = contrast[field]
            fig.text(x, .206-.048*i, f"[{lo:.2f}, {hi:.2f}]", color=SUB, size=9, ha="center")
    fig.text(.52, .32, "错转对 − 各档（题）", size=10)
    line(fig, .52, .96, .293)
    fig.text(.52, .252, "错转对相对各档答对概率的正确率差，配对 95% 区间（百分点）", size=10, color=SUB)
    fig.text(.52, .206, "按图片重采样", size=10)
    fig.text(.52, .158, "按批次重采样", size=10)
    line(fig, .04, .96, .107)
    fig.text(.04, .065, "两种提示独立生成。数字提示可能改变选页和推理，未用于右侧训练或评价。右侧逐批匹配总页数并限制峰值页数与视觉驻留，允许跨数据集调剂。", color=SUB, size=10)
    fig.text(.04, .026, "右侧青色标出两种 D2 目标中答对更多者。首尾一致性仅用于事后诊断，给表格题中首尾数值相同且符合参考答案的回复补分，未核验中间推理。", color=SUB, size=10)
    fig.savefig(folder/"directory_limits.png")


def plot(folder, *, limits=False):
    report = json.loads((folder/("directory_limits.json" if limits else "directory_heads.json")).read_bytes())
    available = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in ("Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC",
                             "Source Han Sans SC", "SimHei") if f in available), None)
    if not font:
        raise RuntimeError("A Chinese font is required")
    with rc_context({"font.family": font, "font.size": 11, "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": SUB, "ytick.color": SUB,
                     "axes.unicode_minus": False}):
        if limits:
            return limits_plot(report, folder)
        validate(report)
        directory_plot(report, folder)
        pareto(report, folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limits", action="store_true", help="Only draw the TabMWP and refit diagnostic")
    plot(Path("outputs/ch4_probe"), limits=parser.parse_args().limits)
