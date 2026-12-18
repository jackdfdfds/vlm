"""Batch and resource sensitivity figures from the aggregate Chapter 4 report only."""
import json
from pathlib import Path

import numpy as np
from matplotlib import font_manager, rc_context
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from experiments.ch4.directory_plot import (
    BLUE, INK, PALE, RUST, SUB, TEAL, canvas, frontier, line, shade,
)


SIZES = ("5", "10", "20", "30", "50")
RATES = ("8.3", "10", "15", "20", "25", "30", "40", "50")
FIXED = ("8.3", "20", "30", "50")
SCENES = {
    "S1": "S1  五类均衡", "S1_60": "S1  五类均衡 · 子集",
    **{s+"_"+str(p): f"{s}  {label}占 {p}%" for s, label in
       (("S2", "场景题"), ("S3", "图表与表格"), ("S4", "文字与文档")) for p in (40, 60, 80)},
    "S5": "S5  每批 1 道表格题", "S6": "S6  不含表格",
    "S7": "S7  批内按来源限额", "S7_split": "S7  各来源独立成批",
    "S8": "S8  按图长排序", "S8_wide": "S8  图长排序 · 50% 峰值",
}
AMBER = "#AD5A09"
CURVES = (
    ("local", "M1", "M1  目标峰值", TEAL, "o", "-"),
    ("local", "M3", "M3  目标峰值", BLUE, "s", "-"),
    ("wide", "M1", "M1  50% 峰值", AMBER, "^", "--"),
    ("wide", "M3", "M3  50% 峰值", "#89528B", "D", "--"),
)


def axes(fig, rect):
    ax = fig.add_axes(rect)
    ax.set_axisbelow(True)
    ax.grid(color=PALE, lw=.7)
    ax.tick_params(length=0, pad=5, labelsize=9.5)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return ax


def legend(fig, entries, x, y):
    fig.legend(handles=entries, loc="center", bbox_to_anchor=(x, y), frameon=False,
               handlelength=1.65, ncol=len(entries), handletextpad=.5, columnspacing=1.35, fontsize=9.5)


def acc(row, model, rate="20"):
    value = (row["fixed"][rate] if model == "fixed" else row["methods"][model])["accuracy"]
    if not 0 <= value <= 1:
        raise ValueError("Expected a probability")
    return value*100


def difference(row, model, rate="20"):
    return acc(row, model)-acc(row, "fixed", rate)


def signed(x):
    return f"{x:+.2f}" if abs(x) >= .005 else "0.00"


def batches(fig, data):
    fig.text(.04, .819, "混合批次的四项指标", size=14, weight="bold")
    fig.text(.235, .819, "横轴均为目标批大小（题）。前两图比较模型，后两图比较 20% 和 30% 目标预算。", size=10, color=SUB)
    handles = []
    x = list(map(int, SIZES))
    for j, label in enumerate(("正确率（%）", "相对固定档提升（百分点）", "可调题占比（%）", "M1 求解时间（毫秒 / 批）")):
        fig.text(.04+.234*j, .78, label, size=11.5, weight="bold")
        ax = axes(fig, [.063+.234*j, .617, .183, .147])
        for name, rate, title, color, marker in (
                ("M1", "20", "20%  M1", TEAL, "o"), ("M1", "30", "30%  M1", BLUE, "s"),
                ("M3", "20", "20%  M3", RUST, "^"), ("B7", "20", "20%  图长", "#89528B", "D"),
                ("B8", "20", "20%  先验", SUB, "v")):
            if j >= 2 and name != "M1":
                continue
            rows = [data["sizes"][s][rate] for s in SIZES]
            if j == 0:
                values = [acc(r, name) for r in rows]
            elif j == 1:
                values = [difference(r, name, rate) for r in rows]
            elif j == 2:
                values = [100*r["flexible_rate"] for r in rows]
            else:
                values = [r["methods"][name]["solver_ms"] for r in rows]
                if values != [data["timings"]["ms"][s+"_"+rate+"_M1"]["p50"] for s in SIZES]:
                    raise ValueError("Inconsistent median solver times")
            handle, = ax.plot(x, values, marker=marker, color=color, label=title, lw=1.6,
                              ls="-" if rate == "20" else "--", ms=5.8, mec="white", mew=.55,
                              zorder=4 if name == "M1" else 3)
            if j == 0:
                handles.append(handle)
        ax.set_xticks(x)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.margins(y=.1)
    legend(fig, handles, .258, .569)
    fig.text(.515, .565, "可调题有至少两种可行档位。时间为串行动态规划的批次中位数，未测推理延迟。", color=SUB, size=9.6)
    default = data["sizes"]["20"]["20"]
    fig.text(.04, .535, f'主配置每批目标 20 题。M1 正确率 {acc(default, "M1"):.2f}%，相对固定 20% 提升 '
             f'{difference(default, "M1"):.2f} 个百分点，可调题占比 {default["flexible_rate"]:.1%}，'
             f'每批求解时间中位数 {default["methods"]["M1"]["solver_ms"]:.3f} 毫秒。', size=10, color=TEAL)


def scenarios(fig, data):
    line(fig, .04, .96, .516)
    fig.text(.04, .486, "改变批次构成后的表现", size=14, weight="bold")
    fig.text(.249, .486, "20% 等额预算。固定列为正确率，右侧为相对同行固定档的百分点差。青色表示提升，橙色表示下降。", size=10, color=SUB)
    fig.text(.04, .458, "B7 图长     B8 无特征先验     B9 浅层语义     B10 题干规则     B11 格式与成本先验     M1 目录各档答对     M2 目录错转对     M3 目录净收益     M4 目录与浅层语义错转对", size=10, color=SUB)
    models = ("B7", "B8", "B9", "B10", "B11", "M1", "M2", "M3", "M4", "oracle")
    fig.text(.04, .428, "场景", color=SUB, va="center", size=10)
    for x, key in zip((.239, .291, .349), ("题数", "可调占比", "固定 20%")):
        fig.text(x, .428, key, color=SUB, ha="center", va="center", size=9.5)
    xs = np.linspace(.412, .933, len(models))
    for x, key in zip(xs, models):
        fig.text(x, .428, key if key != "oracle" else "事后上界", ha="center", va="center",
                 color=INK if key.startswith("M") else SUB, size=9.5)
    line(fig, .04, .96, .417)
    for i, (name, title) in enumerate(SCENES.items()):
        row = data["scenes"][name]["20"]
        y = .406-.0201*i
        fig.text(.04, y, title, size=10, va="center")
        for x, value in zip((.239, .291, .349), (str(row["n"]), f'{row["flexible_rate"]:.1%}',
                                               f'{acc(row, "fixed"):.2f}%')):
            fig.text(x, y, value, ha="center", va="center", color=SUB, size=9.5)
        for x, model in zip(xs, models):
            delta = difference(row, model)
            color = TEAL if delta > 0 else RUST
            alpha = min(abs(delta)*.032, .39) if model != "oracle" else 0
            fill = 1-alpha*(1-np.array(to_rgb(color))) if alpha >= .00016 else "#F2F6F9"
            shade(fig, x-.027, y-.00925, .054, .0185, fill)
            fig.text(x, y, signed(delta), ha="center", va="center", size=10,
                     color=color if alpha >= .00016 else INK)
    line(fig, .04, .96, .068)
    fig.text(.04, .041, "S2 至 S4 将各来源配额均分到 3 批。S2 调整 VQA v2 占比，S3 平分 ChartQA 和 TabMWP 配额，S4 平分 TextVQA 和 DocVQA 配额。S3、S4 的 40% 与均衡子集相同。", size=10, color=SUB)
    fig.text(.04, .017, "每批匹配目标总页数并限制峰值页数与视觉 KV 驻留。事后上界使用真实得分。结果取 10 次重排均值，重复使用同一开发集，未作独立评估。", size=10, color=SUB)


def resource_panel(fig, data, j, field, label):
    budgets = data["budgets"]
    x, y = (.079, .561)[j % 2], (.565, .296)[j//2]
    ax = axes(fig, [x, y, .38, .162])
    fig.text(x-.038, y+.188, label, size=13, weight="bold")
    ax.set_ylabel("正确率（%）", labelpad=6)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=7))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    saving = field == "save_vs_50"

    def point(row):
        return (float(row[field])*(100 if saving else 1), row["accuracy"]*100)

    fixed = budgets["local"]["20"]["fixed"]
    reference = [point(fixed[r]) for r in FIXED]
    full = 100*fixed["F"]["accuracy"]
    ax.axhline(full, color=SUB, lw=1.15, ls=":")
    ax.scatter(*zip(*reference), s=51, color=INK, edgecolor="white", linewidth=.6, zorder=6)
    for setting, model, _, color, marker, style in CURVES:
        pts = [point(budgets[setting][r]["methods"][model]) for r in RATES]
        # Maximizing savings reverses the direction of the cost objective.
        sign = -1 if saving else 1
        best = frontier([(sign*a, b) for a, b in pts])
        ax.plot([a*sign for a, _ in best], [b for _, b in best], lw=1.55, ls=style, color=color)
        ax.scatter(*zip(*pts), s=47, marker=marker, edgecolors=color, facecolors="none",
                   linewidths=1.15, zorder=4)
    ax.margins(x=.06, y=.12)


def resources(fig, data):
    handles = [Line2D([], [], label=title, marker=marker, color=color, ls=style, mfc="white",
                      ms=5.5, lw=1.65) for _, _, title, color, marker, style in CURVES]
    handles.extend((Line2D([], [], label="固定档", color=INK, marker="o", ls="none"),
                    Line2D([], [], label="Full 常驻", color=SUB, ls=":")))
    legend(fig, handles, .5, .815)
    for j, (field, label) in enumerate((("mean_k", "平均召回页数（页 / 题）"),
                                       ("kv_mib", "平均视觉 KV 驻留（MiB / 题）"),
                                       ("refill_mib", "平均视觉回填量（MiB / 题）"),
                                       ("save_vs_50", "相对固定 50% 的回填节省比例（%）"))):
        resource_panel(fig, data, j, field, label)
    line(fig, .04, .96, .257)
    fig.text(.04, .227, "各目标预算下的正确率", weight="bold", size=13)
    xs = np.linspace(.285, .925, len(RATES))
    for x, rate in zip(xs, RATES):
        fig.text(x, .227, rate+"%", color=SUB, ha="center", size=10)
    budget = data["budgets"]
    fixed = budget["local"]["20"]["fixed"]
    entries = [("固定档", INK, [fixed[r]["accuracy"] if r in FIXED else None for r in RATES])]
    entries.extend((title, color, [budget[setting][r]["methods"][m]["accuracy"] for r in RATES])
                   for setting, m, title, color, _, _ in CURVES)
    for i, (title, color, values) in enumerate(entries):
        y = .202-.026*i
        shade(fig, .04, y-.0115, .92, .023, 1-.06*(1-np.array(to_rgb(color))))
        fig.text(.051, y, title, color=color, va="center", size=10.5)
        for x, v in zip(xs, values):
            fig.text(x, y, "—" if v is None else f"{v:.2%}", color=color if v is not None else SUB,
                     va="center", ha="center", size=10.5)
    line(fig, .04, .96, .073)
    fig.text(.04, .045, "实线按目标比例设置每批峰值页数和视觉驻留上限，虚线统一使用 50% 上限。各线仅连接该策略的非支配点，标记保留全部实测组合。Full 常驻仅作正确率参考。", color=SUB, size=10)
    fig.text(.04, .02, "仅用四档真实问答。中间目标逐批选择最接近的可行总页数，未插值。同一目标的实际资源可能不同，上图横轴均为实际用量或节省比例。回填减少不代表推理加速。", color=SUB, size=10)


def figures(data):
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in ("Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC",
                             "Source Han Sans SC", "SimHei") if f in fonts), None)
    if not font:
        raise RuntimeError("A Chinese font is required")
    with rc_context({"font.family": font, "font.size": 11, "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": SUB, "ytick.color": SUB,
                     "axes.unicode_minus": False}):
        first = canvas("批大小与任务构成对预算分配的影响",
                       "Qwen2.5-VL-7B-Instruct    /    开发集离线回放    /    20% 为主预算点    /    TabMWP 使用纯数字提示", 14.4)
        batches(first, data)
        scenarios(first, data)
        second = canvas("准确率与视觉资源开销的 Pareto 前沿",
                        "混合批次    /    目标每批 20 题    /    M1 预测各档答对概率    /    M3 预测净收益    /    两者仅使用 11 维目录特征", 13)
        resources(second, data)
    return first, second


def plot(folder):
    first, second = figures(json.loads((folder/"robust_budget.json").read_bytes()))
    first.savefig(folder/"robust_batches.png")
    second.savefig(folder/"robust_resources.png")


if __name__ == "__main__":
    plot(Path("outputs/ch4_probe"))
