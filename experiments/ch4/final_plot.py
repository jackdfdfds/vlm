"""Independent-evaluation figures, generated only from aggregate reports."""
import json
from pathlib import Path

from matplotlib import font_manager, rc_context
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

from experiments.ch4.core_plot import (
    BLUE, INK, PALE, PURPLE, RATES, RUST, SUB, TASKS, TEAL,
    axes, canvas, legend, line, notes, shade, signed, text,
)


METHODS = {
    "fixed": "固定比例", "F0": "B2   无特征先验", "F1": "B3   仅图长",
    "random": "B7   等额随机", "C3": "B8   题干规则", "C4": "B9   目录熵",
    "C5": "B10   累计质量", "C6": "B11   最低正确档", "F3": "B12   图长与来源",
    "M1": "M1   四档正确率", "M3": "M3   净收益", "A4": "单位成本收益贪心",
    "A5": "拉格朗日松弛", "oracle": "事后上界",
}
SOLVERS = {"M1": ("动态规划", TEAL), "A4": ("单位成本收益贪心", BLUE), "A5": ("拉格朗日松弛", PURPLE)}
POLICIES = {"exact": "等额", "slack": "上限"}
LANES = {"8.3": "B4   8.3%", "20": "B1   20%", "30": "B5   30%", "50": "B6   50%",
         "75": "75%", "all_pages": "全页回填", "F": "Full 常驻"}
SOURCES = ("VQAv2", "ChartQA", "TextVQA", "DocVQA", "TabMWP")
SHARED = "独立测试 300 题    /    五类混合，每批约 20 题    /    10 次整图重排    /    同批总页数、单请求页数和视觉驻留上限一致"
DEV_KEYS = {"fixed": "C1", "random": "C2", "M1": "C7", "M3": "C8", "oracle": "C9"}


def panel(d, rate, mode="exact", scene="S1"):
    return d["panels"][scene][rate][mode]


def record(p, name):
    return p["fixed"][p["rate"]] if name == "fixed" else p["methods"][name]


def display(name, rate=None):
    if name == "fixed" and rate:
        return "固定 "+rate+"%"
    return METHODS[name]


def tone(v):
    return TEAL if v > .005 else RUST if v < -.005 else SUB


def rows(n, bottom=.199, height=.533):
    return [bottom+height*(1-(i+.5)/n) for i in range(n)]


def axis(fig, x, width, n, bottom=.199, height=.533):
    ax = axes(fig, [x, bottom, width, height])
    ax.set_ylim(n-.5, -.5)
    ax.set_yticks([])
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    for i in range(n-1):
        ax.axhline(i+.5, color=PALE, lw=.55, ls=":")
    return ax


def header(fig, x, y, label, align="center"):
    text(fig, x, y, label, 10.4, SUB, align)


def accuracy(d):
    fig = canvas("独立测试集上的等额预算准确率", SHARED, 10.2)
    ys = rows(len(METHODS), .299, .461)
    for name, y in zip(METHODS, ys, strict=True):
        text(fig, .04, y, display(name), 10.8, TEAL if name == "M1" else INK, bold=name == "M1")
    limits = [v*100 for rate in RATES for name in METHODS
              for v in record(panel(d, rate), name)["seed_accuracy"]]
    for x, rate, color in ((.218, "20", TEAL), (.602, "30", BLUE)):
        p = panel(d, rate)
        text(fig, x, .803, rate+"% 预算", 13, bold=True)
        header(fig, x+.25, .803, "答对 / 300")
        header(fig, x+.33, .803, "正确率")
        ax = axis(fig, x, .205, len(ys), .299, .461)
        ax.set_xlim(min(limits)-.75, max(limits)+.75)
        ax.axvline(100*record(p, "fixed")["accuracy"], color=SUB, lw=1.2, ls="--")
        for i, (name, y) in enumerate(zip(METHODS, ys, strict=True)):
            row = record(p, name)
            values = 100*np.asarray(row["seed_accuracy"])
            ax.plot([values.min(), values.max()], [i]*2, lw=2, color=color, alpha=.62)
            ax.plot(row["accuracy"]*100, i, "D" if name == "M1" else "o",
                    color=color, mec="white", mew=.6, ms=7)
            for xx, value in ((x+.25, f'{row["correct"]:.1f}'), (x+.33, f'{row["accuracy"]:.2%}')):
                text(fig, xx, y, value, 10.4, color if name == "M1" else INK, "center", name == "M1")
    line(fig, .04, .96, .24)
    text(fig, .04, .196, "各自资源下的固定参考", 11, bold=True)
    for x, (key, label) in zip(np.linspace(.28, .92, len(LANES)), LANES.items(), strict=True):
        header(fig, x, .209, label)
        text(fig, x, .164, f'{p["fixed"][key]["accuracy"]:.2%}', align="center")
    notes(fig, "点为正确率均值，横线表示十次重排的最小至最大值，虚线标记对应固定档。两图横轴均为正确率（%）。",
          "B12 仅作来源诊断。事后上界在分配时使用真实得分。底部固定参考各用自身预算，只有同一目标档参与等额比较。")
    return fig


def group_rows(p):
    result = []
    for src in SOURCES:
        result.append(("source", src, src, p["source_counts"][src]))
        for t in sorted(p["task_counts"]):
            if t.startswith(src+"/"):
                label = TASKS[t].split("   ")[-1] if t in TASKS else t.split("/")[-1]
                result.append(("task", t, label, p["task_counts"][t]))
    return result


def tasks(d):
    fig = canvas("混合分配下的分来源与分任务准确率", SHARED, 11)
    groups = group_rows(panel(d, "20"))
    names = ("fixed", "F0", "F1", "C6", "M1", "M3", "oracle")
    labels = ("固定", "先验", "图长", "最低正确档", "M1", "M3", "全批最优")
    ys = rows(len(groups), .149, .564)
    header(fig, .04, .746, "来源与任务", "left")
    header(fig, .181, .746, "题数")
    for (scope, _, label, n), y in zip(groups, ys, strict=True):
        src = scope == "source"
        if src:
            shade(fig, .036, y-.017, .158, .034, "#E6EFF4")
        text(fig, .042 if src else .059, y, label, 10.4, INK if src else SUB, bold=src)
        text(fig, .181, y, str(n), 10, SUB, "center")
    for left, rate in ((.227, "20"), (.615, "30")):
        p = panel(d, rate)
        text(fig, left+.162, .809, rate+"% 预算", 12.6, align="center", bold=True)
        line(fig, left-.026, left+.35, .779)
        for j, (name, label) in enumerate(zip(names, labels, strict=True)):
            x = left+.054*j
            header(fig, x, .746, label)
            for (scope, key, _, _), y in zip(groups, ys, strict=True):
                val = record(p, name)["by_"+scope][key]
                gain = 100*(val-record(p, "fixed")["by_"+scope][key])
                if scope == "source":
                    shade(fig, x-.026, y-.017, .052, .034, "#E6EFF4")
                text(fig, x, y, f"{val:.1%}", 10, tone(gain), "center", scope == "source")
    notes(fig, "蓝灰底为来源小计，缩进列出各任务。与同行固定档相比，青色表示提升，橙色表示下降，灰色表示持平。先验、图长和最低正确档对应 B2、B3 和 B11。",
          "全批最优列展示事后最大化整批答对数时，各来源和任务子集实际取得的正确率。该列不能作为单个来源或任务的独立上界。")
    return fig


def gains(d):
    fig = canvas("各任务对 M1 总体答对数变化的贡献", SHARED, 11)
    g = group_rows(panel(d, "20"))
    ys = rows(len(g), .239, .512)
    header(fig, .04, .8, "来源与任务", "left")
    header(fig, .18, .8, "题数")
    for (scope, key, label, n), y in zip(g, ys, strict=True):
        src = scope == "source"
        text(fig, .04 if src else .057, y, label, 10.4, INK if src else SUB, bold=src)
        text(fig, .18, y, str(n), 10, SUB, "center")
    values = {}
    for rate in RATES:
        m1 = record(panel(d, rate), "M1")
        values[rate] = [m1["delta_by_"+scope][key] for scope, key, _, _ in g]
    lo, hi = np.min(list(values.values())), np.max(list(values.values()))
    for x, rate in ((.219, "20"), (.61, "30")):
        p = panel(d, rate)
        ax = axis(fig, x, .285, len(g), .239, .512)
        ax.set_xlim(min(-1., lo-.35), max(1., hi+.35))
        ax.axvline(0, color=SUB, lw=1.)
        text(fig, x, .8, rate+"% 预算下相对固定档净增答对数（题）", 11.6, bold=True)
        for i, (row, v, y) in enumerate(zip(g, values[rate], ys, strict=True)):
            src = row[0] == "source"
            col = tone(v)
            ax.barh(i, v, height=.65 if src else .42, color=col, alpha=1. if src else .58)
            text(fig, x+.336, y, signed(v), 10.4, col, "right", src)
        change = p["comparisons"]["M1-"+rate]["delta_correct"]
        s6 = panel(d, rate, scene="S6")["comparisons"]["M1-"+rate]["delta_correct"]
        text(fig, x, .151, f"全体 300 题    {signed(change)}          排除表格后重新组批 240 题    {signed(s6)}", 10.6)
    notes(fig, "粗条为来源小计，细条为来源内各子任务。向右表示多答对，向左表示少答对。各来源的小计之和等于总体净增题数。",
          "每个任务的贡献等于其题数乘以正确率差。排除表格后的结果另用剩余请求组批，不能直接从混合批总收益中扣除表格贡献。")
    return fig


def resources(d, field):
    refill = field == "refill_mib"
    metric = "视觉 KV 回填量" if refill else "视觉 KV 驻留量"
    fig = canvas("准确率与"+metric+"的 Pareto 前沿",
                 "独立测试 300 题    /    横轴采用实际平均成本    /    等额要求用完整批预算，上限允许留余量", 9.7)
    ax = axes(fig, [.079, .268, .404, .444])
    ax.set_xlabel(f"平均{metric}（MiB / 题）", labelpad=7)
    ax.set_ylabel("正确率（%）")
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
    fixed = panel(d, "20")["fixed"]
    ax.axhline(100*fixed["F"]["accuracy"], color=INK, ls=":", lw=1.2)
    # Resident Full is not an offloading policy. It uses no refill and only
    # supplies a reference line, outside both offloading frontiers.
    points = {}
    for key, row in fixed.items():
        if key != "F":
            points[key] = (row[field], 100*row["accuracy"])
    ax.scatter(*zip(*points.values()), marker="o", s=60, color=INK, edgecolor="white", lw=.7, zorder=5)
    table = []
    for rate in RATES:
        for mode in POLICIES:
            p = panel(d, rate, mode)
            for name, row in p["methods"].items():
                if name in ("F3", "oracle"):
                    continue
                a, b = row[field], 100*row["accuracy"]
                points[rate, mode, name] = (a, b)
                if name not in SOLVERS:
                    ax.plot(a, b, marker=".", color="#89A1B1", ms=6, zorder=2)
            for name, (label, color) in SOLVERS.items():
                a, b = points[rate, mode, name]
                ax.scatter(a, b, s={"M1": 105, "A4": 54, "A5": 24}[name],
                           marker="s" if mode == "exact" else "D", facecolor="none", edgecolor=color,
                           lw=1.2, zorder=4)
                table.append((rate, POLICIES[mode], label, color, a, b))
    ordered = {}
    for x, y in points.values():
        x = round(x, 8)
        ordered[x] = max(ordered.get(x, -np.inf), y)
    keep = []
    for x, y in sorted(ordered.items()):
        if not keep or y > keep[-1][1]+1e-10:
            keep.append((x, y))
    ax.plot(*zip(*keep), color=TEAL, lw=1.6)
    ax.margins(x=.06, y=.11)
    # The six allocations at a given rate form a tight group. Keep their
    # original coordinates and magnify them on a separate scale in each inset.
    for left, rate in zip((.243, .373), RATES, strict=True):
        zoom = axes(fig, [left, .336, .091, .125])
        zoom.set_facecolor("#F5F9FC")
        zoom.tick_params(labelsize=8, pad=3)
        zoom.set_title(rate+"%  求解器局部图", fontsize=9, color=SUB)
        for mode in POLICIES:
            for name, (_, color) in SOLVERS.items():
                a, b = points[rate, mode, name]
                zoom.plot(a, b, marker="s" if mode == "exact" else "D", mfc="white",
                          color=color, mew=1.35, ms=5.7)
        zoom.xaxis.set_major_locator(MaxNLocator(nbins=3))
        zoom.yaxis.set_major_locator(MaxNLocator(nbins=3))
        zoom.margins(x=.15, y=.13)
    legend(fig, [Line2D([], [], color=INK, ls="", marker="o", label="固定比例与全页"),
                 Line2D([], [], color=INK, ls=":", label="Full 常驻"),
                 Line2D([], [], color=SUB, marker="s", mfc="none", ls="", label="等额"),
                 Line2D([], [], color=SUB, marker="D", mfc="none", ls="", label="上限"),
                 Line2D([], [], color="#89A1B1", ls="", marker=".", label="其他对照")], .271, .786)
    for x, label in zip((.545, .61, .721, .847, .927), ("预算", "约束", "M1 分配算法", "MiB / 题", "正确率")):
        header(fig, x, .787, label)
    for i, ((rate, mode, label, color, a, b), y) in enumerate(zip(table, rows(12, .246, .511), strict=True)):
        if i%3 == 0:
            line(fig, .517, .96, y+.022)
        text(fig, .545, y, rate+"%", 10.5, SUB, "center")
        text(fig, .61, y, mode, 10.5, SUB, "center")
        text(fig, .721, y, label, 10.3, color, "center")
        text(fig, .847, y, f"{a:.2f}", 10.7, color, "center")
        text(fig, .927, y, f"{b:.2f}%", 10.7, color, "center")
    line(fig, .04, .96, .205)
    text(fig, .04, .163, "固定参考（MiB / 题）", 10.3, SUB)
    for x, (key, label) in zip(np.linspace(.26, .917, len(LANES)), LANES.items(), strict=True):
        text(fig, x, .163, f'{label.split("   ")[-1]}  {fixed[key][field]:.2f}', 10, INK, "center")
    notes(fig, "折线仅连接卸载方法的实测非支配点，不表示中间成本上的答题结果。来源诊断 B12 与事后上界均未纳入。Full 常驻只作正确率参考。",
          "局部图放大右表中的三种算法，横轴为 MiB / 题，纵轴为正确率（%）。方框和菱形的颜色对应右表。离线成本不反映在线推理速度。")
    return fig


def ci(d):
    fig = canvas("M1 相对各方法的准确率差与配对区间", SHARED+"    /    单位为百分点", 11)
    names = [k for k in METHODS if k != "M1"]
    ys = rows(len(names), .316, .425)
    for name, y in zip(names, ys, strict=True):
        text(fig, .04, y, display(name), 10.6)
    for x, rate in ((.206, "20"), (.605, "30")):
        p = panel(d, rate)
        ax = axis(fig, x, .288, len(names), .316, .425)
        ax.axvline(0, color=SUB, ls=":", lw=1.2)
        text(fig, x, .795, rate+"% 预算", 13, bold=True)
        header(fig, x+.349, .795, "点差", "right")
        for i, (name, y) in enumerate(zip(names, ys, strict=True)):
            cmp = p["comparisons"]["M1-"+(rate if name == "fixed" else name)]
            point = cmp["estimate"]
            text(fig, x+.349, y, signed(point), 10.6, tone(point), "right")
            for unit, offset, color, marker in (("image", -.155, BLUE, "o"), ("batch", .155, PURPLE, "s")):
                if "bonferroni_"+unit in cmp:
                    ax.plot(cmp["bonferroni_"+unit], [i+offset]*2, lw=.9, color=color, marker="|", ms=5)
                ax.plot(cmp[unit+"_ci"], [i+offset]*2, lw=1.8, color=color)
                ax.plot(point, i+offset, marker=marker, ms=5.3, color=color, mec="white", mew=.5)
    legend(fig, [Line2D([], [], marker="o", color=BLUE, label="按图 95%"),
                 Line2D([], [], marker="s", color=PURPLE, label="按批 95%")], .399, .795)
    p = panel(d, "20")
    text(fig, .04, .234, "主比较校正区间（98.33%）", 11.5, bold=True)
    text(fig, .04, .194, "按图", 10.3, BLUE)
    text(fig, .04, .153, "按批", 10.3, PURPLE)
    for x, ref, label in zip((.355, .592, .83), ("20", "F0", "F1"), ("B1 固定 20%", "B2 先验", "B3 图长")):
        cmp = p["comparisons"]["M1-"+ref]
        status = "通过" if p["decision"]["passed"][ref] else "未通过"
        text(fig, x, .234, label+"    "+status, 10.7, INK, "center", True)
        for unit, y, color in (("image", .194, BLUE), ("batch", .153, PURPLE)):
            low, high = cmp["bonferroni_"+unit]
            text(fig, x, y, f"[{low:.3f}, {high:.3f}]", 10.6, color, "center")
    notes(fig, "正值表示 M1 的准确率更高。按来源分层重采样整图，按批区间混合各次重排内的整批重采样。两者均为 5,000 次配对自举。",
          "三项主比较另用细线与端点表示 Bonferroni 校正区间。点差及校正后两种区间下界都大于零才通过。其余比较仅供探索。")
    return fig


def solver(d):
    fig = canvas("不同求解器的答题质量与 CPU 耗时",
                 "共享 M1 四档正确概率    /    独立测试 300 题    /    每批约 20 题    /    每组 10 次重排", 10)
    table = [(r, m, k, record(panel(d, r, m), k), d["timings"][r][m][k])
             for r in RATES for m in POLICIES for k in SOLVERS]
    quality = axis(fig, .331, .151, 12, .205, .53)
    timing = axis(fig, .64, .132, 12, .205, .53)
    timing.set_xscale("log")
    quality.xaxis.set_major_locator(MaxNLocator(nbins=4))
    for x, label in ((.066, "预算"), (.113, "约束"), (.217, "求解器"), (.405, "实际正确率（%）"),
                     (.523, "正确率"), (.596, "使用率"), (.708, "毫秒 / 批"),
                     (.816, "均值"), (.876, "P50"), (.932, "P95")):
        header(fig, x, .79, label)
    for i, ((rate, mode, key, row, t), y) in enumerate(zip(table, rows(12, .205, .53), strict=True)):
        if i%3 == 0:
            line(fig, .04, .96, y+.023)
        label, color = SOLVERS[key]
        text(fig, .066, y, rate+"%", 10.4, SUB, "center")
        text(fig, .113, y, POLICIES[mode], 10.4, SUB, "center")
        text(fig, .217, y, label, 10.5, color, "center")
        vals = np.asarray(row["seed_accuracy"])*100
        quality.plot([vals.min(), vals.max()], [i, i], color=color, lw=1.55)
        quality.plot(row["accuracy"]*100, i, "o", color=color, ms=6)
        text(fig, .523, y, f'{row["accuracy"]:.2%}', 10.4, color, "center")
        text(fig, .596, y, f'{row["utilization"]:.2%}', 10.4, color, "center")
        timing.plot([t["p50"], t["p95"]], [i, i], color=color, lw=1.9)
        timing.plot(t["p50"], i, "o", color=color, ms=6)
        timing.plot(t["p95"], i, "|", color=color, ms=9, mew=1.6)
        for x, field in zip((.816, .876, .932), ("mean", "p50", "p95")):
            text(fig, x, y, f"{t[field]:.3g}", 10.4, color, "center")
    notes(fig, "左图圆点为十次重排的平均准确率，横线为最小至最大值。右图用对数刻度，圆点和竖线分别标记单批耗时 P50 和 P95。",
          "等额要求精确匹配同批固定档的总页数，上限允许留余量。使用率为已用页数占目标的比例。求解耗时不含组批、预测、传输或生成。")
    return fig


def development(dev, rate, name, scene="S1"):
    if name in ("A4", "A5") and scene == "S1":
        return dev["sizes"]["20"][rate]["methods"][name]
    return dev["panels"][scene][rate]["methods"][DEV_KEYS.get(name, name)]


def generalization(d, dev):
    fig = canvas("从开发集到独立测试集的答题表现",
                 "开发与独立测试各 300 题    /    相同冻结方法    /    各自按整图重排 10 次    /    预算在每个分区内严格匹配", 10.7)
    ys = rows(len(METHODS), .274, .46)
    for key, y in zip(METHODS, ys, strict=True):
        text(fig, .04, y, display(key), 10.7, TEAL if key == "M1" else INK, bold=key == "M1")
    for x, rate in ((.209, "20"), (.609, "30")):
        p = panel(d, rate)
        ax = axis(fig, x, .167, len(METHODS), .274, .46)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        text(fig, x, .79, rate+"% 预算", 12, bold=True)
        for xx, label in ((.215, "开发"), (.28, "独立"), (.34, "差值")):
            header(fig, x+xx, .79, label)
        for i, (key, y) in enumerate(zip(METHODS, ys, strict=True)):
            a = development(dev, rate, key)["accuracy"]*100
            b = record(p, key)["accuracy"]*100
            ax.plot([a, b], [i, i], lw=1.5, color=SUB)
            ax.plot(a, i, "s", ms=6, mfc="white", mec=BLUE, mew=1.3)
            ax.plot(b, i, "o", ms=5.2, color=TEAL, mec="white", mew=.35)
            text(fig, x+.215, y, f"{a:.2f}%", 10.5, BLUE, "center")
            text(fig, x+.28, y, f"{b:.2f}%", 10.5, TEAL, "center")
            text(fig, x+.34, y, signed(b-a), 10.5, tone(b-a), "center")
        for number, scene in enumerate(("S1", "S6")):
            gain = 100*(development(dev, rate, "M1", scene)["accuracy"]
                        -development(dev, rate, "fixed", scene)["accuracy"])
            delta = panel(d, rate, scene=scene)["comparisons"]["M1-"+rate]["estimate"]
            text(fig, x, .187-.039*number, f"开发   {signed(gain)}        独立   {signed(delta)}", 10.8)
    legend(fig, [Line2D([], [], marker="s", color=BLUE, mfc="none", ls="", label="开发"),
                 Line2D([], [], marker="o", color=TEAL, ls="", label="独立")], .339, .79)
    text(fig, .04, .187, "M1 对固定档，五类混合", 10.5, SUB)
    text(fig, .04, .148, "M1 对固定档，排除表格", 10.5, SUB)
    notes(fig, "横轴为正确率（%）。差值为独立测试减开发集，底部两行为各自对固定档的增益，均以百分点计。排除表格后分别重组 240 题。",
          "两个分区的题目不同，分区间差值只作描述。开发集曾用于选择方法，独立评估的结论以预先指定的三项配对比较为准。")
    return fig


def validate(d):
    for scene, n in (("S1", 300), ("S6", 240)):
        for rate in RATES:
            for mode in POLICIES:
                p = panel(d, rate, mode, scene)
                if (p["n"] != n or p["rate"] != rate or p["scene"] != scene
                        or p["exact"] != (mode == "exact") or len(set(p["seeds"])) != 10
                        or sum(p["task_counts"].values()) != n or sum(p["source_counts"].values()) != n):
                    raise ValueError("Unexpected population or allocation protocol")
                fixed = record(p, "fixed")
                for name in METHODS:
                    row = record(p, name)
                    if (not 0 <= row["accuracy"] <= 1 or not np.isclose(row["accuracy"]*n, row["correct"])
                            or not np.isclose(np.mean(row["seed_accuracy"]), row["accuracy"])
                            or row["mean_k"] > fixed["mean_k"]+1e-6
                            or mode == "exact" and not np.isclose(row["mean_k"], fixed["mean_k"])
                            or row["peak_k"] > fixed["peak_k"] or row["peak_kv_mib"] > fixed["peak_kv_mib"]):
                        raise ValueError("Inconsistent accuracy or resource constraint")
                    for unit in ("source", "task"):
                        counts = p[unit+"_counts"]
                        if (not np.isclose(sum(row["by_"+unit][s]*counts[s] for s in counts), row["correct"])
                                or not np.isclose(sum(row["delta_by_"+unit].values()),
                                                  row["correct"]-fixed["correct"])):
                            raise ValueError("Task or source values do not match total")
                    if name != "M1":
                        c = p["comparisons"]["M1-"+(rate if name == "fixed" else name)]
                        if not np.isclose(c["estimate"], 100*(record(p, "M1")["accuracy"]-row["accuracy"])):
                            raise ValueError("Inconsistent paired contrast")
    p = panel(d, "20")
    for key, passed in p["decision"]["passed"].items():
        c = p["comparisons"]["M1-"+key]
        if passed != (min(c["estimate"], c["bonferroni_image"][0], c["bonferroni_batch"][0]) > 0):
            raise ValueError("Primary decision mismatch")


def figures(data, dev):
    validate(data)
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in ("Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC",
                             "Source Han Sans SC", "SimHei") if f in fonts), None)
    if not font:
        raise RuntimeError("A CJK font is required")
    with rc_context({"font.family": font, "font.size": 11, "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": SUB, "ytick.color": SUB,
                     "axes.unicode_minus": False}):
        yield "accuracy", accuracy(data)
        yield "tasks", tasks(data)
        yield "refill", resources(data, "refill_mib")
        yield "kv", resources(data, "kv_mib")
        yield "gains", gains(data)
        yield "ci", ci(data)
        yield "solver", solver(data)
        yield "generalization", generalization(data, dev)


def plot(folder):
    data = json.loads((folder/"final_budget.json").read_bytes())
    dev = json.loads((folder/"core_budget.json").read_bytes())
    for key, fig in figures(data, dev):
        fig.savefig(folder/f"final_{key}.png")


if __name__ == "__main__":
    plot(Path("outputs/ch4_probe"))
