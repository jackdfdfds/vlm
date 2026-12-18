"""Six Chapter 4 figures. Reads only the two public, aggregate development reports."""
import json
from pathlib import Path

from matplotlib import font_manager, rc_context
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

from experiments.ch4.robust_plot import (
    BLUE, INK, PALE, RUST, SUB, TEAL, axes, canvas, legend, line, shade, signed,
)


RATES = ("20", "30")
SCENES = (("S1", "五类混合"), ("S6", "排除表格"))
SIZES = (5, 10, 20, 30, 50)
PURPLE = "#80548E"
SOLVERS = {
    "A1": ("固定比例", SUB, "x"),
    "A2": ("随机期望", "#637746", "+"),
    "A3": ("最大收益贪心", RUST, "^"),
    "A4": ("单位成本收益贪心", BLUE, "s"),
    "A5": ("拉格朗日松弛", PURPLE, "D"),
    "A6": ("背包动态规划", TEAL, "o"),
    "A7": ("事后上界", INK, "*"),
}
FEATURES = {
    "F0": "无特征先验", "F1": "图长", "F2": "来源", "F3": "图长 + 来源",
    "F4": "目录", "F5": "图长 + 目录", "F6": "来源 + 目录", "F7": "图长 + 来源 + 目录",
    "F8_global": "目录全局置换", "F8_cond": "目录分层置换",
}
TASKS = {
    "VQAv2/scene": "VQA v2   场景", "VQAv2/count": "VQA v2   计数", "VQAv2/read": "VQA v2   读字",
    "ChartQA/aggregate_or_count": "ChartQA   汇总或计数",
    "ChartQA/compare_or_trend": "ChartQA   比较或趋势",
    "ChartQA/other_chart": "ChartQA   其他", "TextVQA/ocr": "TextVQA   文字识别",
    "DocVQA/document": "DocVQA   文档", "TabMWP/calculation": "TabMWP   计算",
    "TabMWP/lookup": "TabMWP   查表",
}


def text(fig, x, y, s, size=11, color=INK, align="left", bold=False):
    fig.text(x, y, s, color=color, size=size, ha=align, va="center",
             weight="bold" if bold else "normal")


def title(fig, x, s):
    text(fig, x, .795, s, 14, bold=True)


def notes(fig, first, second):
    line(fig, .04, .96, .125)
    text(fig, .04, .082, first, 10.5, SUB)
    text(fig, .04, .036, second, 10.5, SUB)


def cell(fig, x, y, label, delta, width=.068):
    color = TEAL if delta > 0 else RUST if delta < 0 else SUB
    shade(fig, x-width/2, y-.021, width, .042,
          1-(1-np.asarray(to_rgb(color)))*min(.32, .04+.032*abs(delta)))
    text(fig, x, y, label, 10.7, color, "center")


def paired_panel(fig, panels, pairs):
    """The two resampling units give different intervals for a common paired point estimate."""
    ax = axes(fig, [.675, .252, .236, .46])
    ax.grid(False, axis="y")
    ax.axvline(0, color=SUB, ls=":", lw=1.2)
    ax.set_yticks([])
    ax.set_ylim(7.5, -.5)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    row = 0
    for scene, label in SCENES:
        for rate in RATES:
            panel = panels[scene][rate]
            for name, pair in pairs:
                c = panel["comparisons"][name]
                a, b = name.split("-")
                delta = 100*(panel["methods"][a]["accuracy"]-panel["methods"][b]["accuracy"])
                if not np.isclose(delta, c["estimate"]):
                    raise ValueError(f"Incorrect paired difference for {name}")
                y = .712-(row+.5)*.46/8
                text(fig, .529, y, label+" "+rate+"%", 10.2, SUB)
                text(fig, .615, y, pair, 10.2)
                text(fig, .955, y, signed(delta), 10.8, TEAL if delta > 0 else RUST, "right")
                for off, key, col, marker in ((-.115, "image_ci", BLUE, "o"),
                                              (.115, "batch_ci", PURPLE, "s")):
                    low, high = c[key]
                    corrected = "bonferroni_"+key.split("_")[0]
                    if corrected in c:
                        ax.plot(c[corrected], [row+off]*2, color=col, lw=1., marker="|", ms=5)
                    ax.plot([low, high], [row+off]*2, color=col, lw=1.65)
                    ax.plot(delta, row+off, marker=marker, ms=5.4, mec="white", mew=.55, color=col)
                row += 1
            if row < 8:
                ax.axhline(row-.5, color=PALE, lw=.7)
    legend(fig, [Line2D([], [], label="按图 95% 区间", marker="o", color=BLUE),
                 Line2D([], [], label="按批 95% 区间", marker="s", color=PURPLE)], .788, .165)


def features(d):
    panels = d["panels"]
    fig = canvas("控制图长和来源后，共享目录能带来多少增益？",
                 "训练 600 题    /    五类混合 300 题，排除 TabMWP 后 240 题    /    每批约 20 题    /    10 次整图重排", 9)
    title(fig, .04, "不同输入特征下的正确率")
    title(fig, .529, "加入目录后的正确率变化（百分点）")
    pairs = [("F5-F1", "F5 − F1"), ("F7-F3", "F7 − F3")]
    paired_panel(fig, panels, pairs)
    columns = [(.255, "S1", "20"), (.327, "S1", "30"), (.41, "S6", "20"), (.482, "S6", "30")]
    for x, label in ((.291, "五类混合"), (.446, "排除表格")):
        text(fig, x, .738, label, align="center", bold=True)
    for x, _, rate in columns:
        text(fig, x, .693, rate+"%", 10.5, SUB, "center")
    line(fig, .04, .515, .665)
    for i, (name, label) in enumerate(FEATURES.items()):
        y = .635-.0495*i
        text(fig, .04, y, name[:2], 10.5, SUB)
        text(fig, .074, y, label)
        for x, scene, rate in columns:
            m = panels[scene][rate]["methods"]
            p = m[name]["accuracy"]
            cell(fig, x, y, f"{p:.2%}", 100*(p-m["C1"]["accuracy"]))
    notes(fig, "左图的青色和橙色分别表示高于和低于对应固定档。来源仅作诊断。F5 − F1 控制图长，F7 − F3 同时控制图长和来源。",
          "右图粗线为配对 95% 区间。五类混合 20% 的两项主要比较另用细线和端点标出五项校正后的 99% 区间。十次重排复用相同开发样本。")
    return fig


def shuffle(d):
    panels = d["panels"]
    fig = canvas("目录特征置换对答题正确率的影响",
                 "冻结 M1 参数    /    开发题的 11 维目录整行置换    /    每次重排独立置换一次    /    同批精确匹配页数和峰值上限", 9)
    title(fig, .04, "置换前后正确率（%）")
    title(fig, .529, "置换前减去置换后的正确率（百分点）")
    paired_panel(fig, panels, (("F4-F8_global", "全局"), ("F4-F8_cond", "分层")))
    limits = [100*p["methods"][k]["accuracy"] for group in panels.values()
              for p in group.values() for k in ("F4", "F8_cond", "F8_global")]
    lo, hi = int(np.floor(min(limits))), int(np.ceil(max(limits)))
    for i, (scene, label) in enumerate(SCENES):
        ax = axes(fig, [.079+i*.239, .25, .18, .43])
        text(fig, .169+i*.239, .726, label, bold=True, align="center")
        ax.grid(False, axis="x")
        for rate, color, marker in (("20", TEAL, "o"), ("30", BLUE, "s")):
            methods = panels[scene][rate]["methods"]
            ys = [100*methods[k]["accuracy"] for k in ("F4", "F8_cond", "F8_global")]
            ax.plot(range(3), ys, marker=marker, ms=6.7, color=color, lw=1.7)
            for j, y in enumerate(ys):
                dx = -13 if j == 1 and rate == "20" else 0
                ax.annotate(f"{y:.2f}", (j, y), xytext=(dx, 8 if rate == "30" else -16),
                            textcoords="offset points", ha="center", color=color, fontsize=10)
        ax.set_xticks(range(3), ("原始", "分层置换", "全局置换"))
        ax.margins(x=.18)
        ax.set_ylim(lo-.5, hi+.5)
        ax.set_yticks(range(lo, hi+1))
    legend(fig, [Line2D([], [], marker="o", color=TEAL, label="20% 等额预算"),
                 Line2D([], [], marker="s", color=BLUE, label="30% 等额预算")], .267, .165)
    notes(fig, "全局置换在各自的开发题集合内进行。分层置换在同一来源内先按视觉词元长度排序，每 10 题一组，再在组内交换目录向量。",
          "右图为配对差异与 95% 区间，正值代表置换后正确率下降。分层可减弱来源与图长差异的影响，不能据此作因果推断。")
    return fig


def pareto(d, baseline):
    fig = canvas("视觉 KV 回填成本与答题正确率",
                 "300 道混合开发题    /    每批约 20 题    /    10 次整图重排    /    每个目标预算共用总页数和单请求峰值上限", 9)
    title(fig, .04, "离线分配的 Pareto 前沿")
    title(fig, .518, "同一回填成本下的正确率")
    ax = axes(fig, [.081, .262, .39, .441])
    ax.set_ylabel("正确率（%）")
    ax.set_xlabel("平均视觉 KV 回填量（MiB / 题）", labelpad=6)
    m = [d["panels"]["S1"][r]["methods"] for r in RATES]
    refs = baseline["scenes"]["S1"]["20"]["fixed"]
    labels = ("固定比例", "等额随机", "题干规则", "归一化目录熵", "Top-P 累计质量",
              "最低正确档分类", "四档正确率", "净收益", "事后上界")
    for i, rate in enumerate(RATES):
        text(fig, .808+i*.104, .739, f"{rate}% 预算", 11, SUB, "center")
        text(fig, .808+i*.104, .698, f'{m[i]["C1"]["refill_mib"]:.2f} MiB', 10, SUB, "center")
    line(fig, .518, .96, .67)
    pts, frontier = [], []
    for i, (label, color, marker) in enumerate(zip(
            labels, (INK, SUB, "#737334", "#A03D4E", "#995898", RUST, TEAL, BLUE, INK),
            ("o", "v", "P", "p", "h", "^", "s", "D", "*"), strict=True), 1):
        key = "C"+str(i)
        current = [v[key] for v in m]
        if i == 1:
            current = [refs["8.3"], *current, refs["50"]]
        x, y = zip(*[(r["refill_mib"], r["accuracy"]*100) for r in current])
        if i < 9:
            pts.extend(zip(x, y))
        # The three learned controls overlap at both budgets. Nest their glyphs
        # rather than shifting observations away from their true accuracy or cost.
        if i in (6, 7):
            ax.scatter(x, y, marker=marker, facecolor="none", edgecolor=color,
                       s=410 if i == 6 else 142, zorder=4, linewidth=1.25)
        else:
            ax.scatter(x, y, marker=marker, color=color, s=85 if i == 9 else 52, zorder=4,
                       edgecolor="white", linewidth=.75)
        row_y = .635-.055*(i-1)
        fig.add_artist(Line2D([.527], [row_y], transform=fig.transFigure, marker=marker, ms=8, color=color))
        text(fig, .548, row_y, key+"   "+label, color=color)
        for j, v in enumerate(m):
            p = v[key]["accuracy"]
            cell(fig, .808+.104*j, row_y, f"{p:.2%}", 100*(p-v["C1"]["accuracy"]), .091)
    # All methods at a given rate have the same actual cost, up to float roundoff.
    for x in sorted({round(a, 8) for a, _ in pts}):
        best = max(y for a, y in pts if round(a, 8) == x)
        if not frontier or best > frontier[-1][1]:
            frontier.append((x, best))
    ax.plot(*zip(*frontier), color=TEAL, lw=1.6)
    ax.margins(x=.08, y=.11)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.set_xticks([refs[r]["refill_mib"] for r in ("8.3", "20", "30", "50")],
                  [f'{refs[r]["refill_mib"]:.2f}' for r in ("8.3", "20", "30", "50")])
    notes(fig, "C1 保留 8.3%、20%、30%、50% 四个固定档。C2 至 C9 仅在 20% 和 30% 两个等额点比较，重叠点的数值见右表。",
          "折线连接 C1 至 C8 实测组合中的非支配点，不代表中间预算下的表现。星形上界在分配时使用真实答案得分。回填量来自离线记录。")
    return fig


def solvers(d):
    fig = canvas("同一资源约束下的答题质量与求解开销",
                 "20% 混合预算    /    每批约 20 题    /    10 次整图重排    /    A3 至 A6 共享 M1 四档概率与页数成本", 9)
    title(fig, .04, "预测与实际答对数（共 300 题）")
    title(fig, .51, "CPU 求解耗时（毫秒 / 批）")
    ax = axes(fig, [.215, .254, .258, .48])
    tm = axes(fig, [.524, .254, .21, .48])
    tm.set_xscale("log")
    for panel in (ax, tm):
        panel.set_ylim(6.5, -.5)
        panel.set_yticks([])
        for i in range(6):
            panel.axhline(i+.5, color=PALE, lw=.7, ls=":")
    for x, label in ((.197, "正确率"), (.792, "均值"), (.847, "P50"), (.903, "P95"), (.956, "内存峰值")):
        text(fig, x, .746, label, 10, SUB, "right")
    for i, (key, (name, color, _)) in enumerate(SOLVERS.items()):
        row = d["sizes"]["20"]["20"]["methods"][key]
        bench = d["benchmark"]["ms"]["20_20_"+key]
        y = .734-(i+.5)*.48/7
        text(fig, .04, y, key+"   "+name, color=color)
        text(fig, .197, y, f'{row["accuracy"]:.2%}', 10.3, INK, "right")
        for off, field, col, mk in ((-.15, "predicted", BLUE, "s"), (.15, "correct", TEAL, "o")):
            value = row[field]
            ax.plot(value, i+off, color=col, marker=mk, ms=5.6)
            ax.annotate(f"{value:.1f}", (value, i+off), xytext=(7, 0), textcoords="offset points",
                        va="center", color=col, fontsize=9.6)
        tm.plot([bench["p50"], bench["p95"]], [i]*2, color=color, lw=2.1)
        tm.plot(bench["p50"], i, "o", color=color, ms=6)
        tm.plot(bench["p95"], i, "|", color=color, ms=10, mew=1.6)
        for x, field in zip((.792, .847, .903, .956), ("mean", "p50", "p95", "peak_kib")):
            text(fig, x, y, f"{bench[field]:.3g}", 10, color, "right")
    lo, hi = ax.get_xlim()
    ax.set_xlim(lo, hi+.15*(hi-lo))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    legend(fig, [Line2D([], [], ls="", color=BLUE, marker="s", label="M1 预测"),
                 Line2D([], [], ls="", color=TEAL, marker="o", label="实际答对")], .335, .17)
    text(fig, .51, .169, "圆点为 P50，竖线为 P95。时间轴为对数刻度，峰值内存单位为 KiB。", 10, SUB)
    notes(fig, "预测数为所选档位的 M1 正确概率之和。A2 测量等额随机策略精确期望的计算时间。A7 根据真实得分求解，仅作质量上界。",
          "求解时间不含组批、特征提取、预测、KV 传输和大模型推理。峰值为三批抽测的最大新增追踪内存。")
    return fig


def sizes(d):
    fig = canvas("批大小变化下的预算分配算法表现",
                 "300 道混合开发题    /    横轴为目标批大小（题）    /    同图问题不拆分    /    每点 10 次整图重排", 9.5)
    ids = ("A1", "A3", "A4", "A5", "A6")
    legend(fig, [Line2D([], [], marker=SOLVERS[k][2], color=SOLVERS[k][1],
                        label=k+"  "+SOLVERS[k][0], ls=":" if k == "A1" else "-")
                 for k in ids], .5, .79)
    for j, rate in enumerate(RATES):
        for i, desc in enumerate(("实际正确率（%）", "求解耗时 P50（毫秒 / 批，对数刻度）")):
            left = .084+.465*i
            text(fig, left-.043, .713-.33*j, rate+"% 预算     "+desc, 12, bold=True)
            ax = axes(fig, [left, .454-.33*j, .391, .222])
            if i:
                ax.set_yscale("log")
            else:
                ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            for k in ids:
                if i and k == "A1":
                    continue
                _, color, mk = SOLVERS[k]
                series = [d["benchmark"]["ms"][f"{n}_{rate}_{k}"]["p50"] if i
                          else d["sizes"][str(n)][rate]["methods"][k]["accuracy"]*100 for n in SIZES]
                ax.plot(SIZES, series, color=color, marker=mk, ms=6, mec=color, mew=1.2,
                        mfc="white", lw=1.6, ls=":" if k == "A1" else "-")
            ax.set_xticks(SIZES)
            ax.margins(y=.13)
    text(fig, .04, .036, "按实际总页数、单题页数和视觉驻留上限匹配。固定比例仅作质量参考。求解时间包含等额约束处理，不包含等待组批和在线推理。", 10.5, SUB)
    return fig


def tasks(d, baseline):
    fig = canvas("各任务对总体答对题数变化的贡献",
                 "300 道混合开发题    /    参照同一资源点的固定分配    /    条长为每轮净增答对题数    /    右列为 C7 的题数差", 10)
    series = (("C6", "最低正确档分类", RUST), ("C7", "四档正确率", TEAL), ("C8", "净收益", BLUE))
    legend(fig, [Line2D([], [], color=c, lw=4, label=k+"  "+label) for k, label, c in series], .5, .793)
    counts = np.array([baseline["mechanism"]["20"]["M1"]["by_task"][task]["n"] for task in TASKS])
    deltas = {}
    for rate in RATES:
        m = d["panels"]["S1"][rate]["methods"]
        for k, _, _ in series:
            values = counts*np.array([m[k]["by_task"][task]-m["C1"]["by_task"][task] for task in TASKS])
            if counts.sum() != 300 or not np.isclose(values.sum(), m[k]["correct"]-m["C1"]["correct"]):
                raise ValueError("Task contributions do not sum to the total gain")
            deltas[rate, k] = values
    text(fig, .04, .729, "来源与任务", 11, SUB)
    text(fig, .21, .729, "题数", 11, SUB, "right")
    for i, (label, n) in enumerate(zip(TASKS.values(), counts, strict=True)):
        y = .697-.494*(i+.5)/len(TASKS)
        text(fig, .04, y, label, 10.7)
        text(fig, .21, y, str(n), 10, SUB, "right")
    lo, hi = np.min(list(deltas.values())), np.max(list(deltas.values()))
    for col, rate in enumerate(RATES):
        x = .243+col*.367
        ax = axes(fig, [x, .203, .292, .494])
        ax.set_xlim(min(-2, lo-.25), max(hi+.25, 10))
        ax.set_ylim(len(TASKS)-.5, -.5)
        ax.set_yticks([])
        ax.axvline(0, color=SUB, lw=1)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
        text(fig, x, .729, rate+"% 预算", 11, bold=True)
        text(fig, x+.343, .729, "C7", 11, TEAL, "right", bold=True)
        for i, (k, _, color) in enumerate(series):
            ax.barh(np.arange(len(TASKS))+(i-1)*.21, deltas[rate, k], height=.18, color=color)
        for i, v in enumerate(deltas[rate, "C7"]):
            text(fig, x+.343, .697-.494*(i+.5)/len(TASKS), signed(v), 10.5,
                 RUST if v < 0 else TEAL, "right")
        total = "       ".join(k+"   "+signed(deltas[rate, k].sum()) for k, _, _ in series)
        text(fig, x, .138, total, 10.5, INK)
    text(fig, .04, .138, "合计（题）", 10.5, bold=True)
    line(fig, .04, .96, .111)
    text(fig, .04, .055, "各任务样本数乘以该任务的正确率差，即对总体的净贡献。负数代表少答对。题数取 10 次重排均值，合计按未舍入值计算。", 10.5, SUB)
    return fig


def validate(d, baseline):
    for scene, _ in SCENES:
        for rate in RATES:
            m = d["panels"][scene][rate]["methods"]
            ref = baseline["scenes"][scene][rate]
            for key, record in (("C1", ref["fixed"][rate]), ("C7", ref["methods"]["M1"]),
                                ("C8", ref["methods"]["M3"]), ("C9", ref["methods"]["oracle"])):
                if not np.isclose(m[key]["accuracy"], record["accuracy"]):
                    raise ValueError("Different reference accuracy or dataset")
            for key in (*FEATURES, *(f"C{i}" for i in range(1, 10))):
                if (not 0 <= m[key]["accuracy"] <= m["C9"]["accuracy"]+1e-8
                        or not np.isclose(m[key]["refill_mib"], m["C1"]["refill_mib"])):
                    raise ValueError("Invalid accuracy or unmatched cost")
    for n in SIZES:
        for rate in RATES:
            m = d["sizes"][str(n)][rate]["methods"]
            for k in SOLVERS:
                bench = d["benchmark"]["ms"][f"{n}_{rate}_{k}"]
                if (not 0 < bench["p50"] <= bench["p95"]
                        or not np.isclose(m[k]["mean_k"], m["A1"]["mean_k"])
                        or m[k]["predicted"] > m["A6"]["predicted"]+1e-6):
                    raise ValueError("Inconsistent timing, budget or utility")


def plot(folder):
    d = json.loads((folder/"core_budget.json").read_bytes())
    base = json.loads((folder/"robust_budget.json").read_bytes())
    validate(d, base)
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in ("Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC",
                             "Source Han Sans SC", "SimHei") if f in fonts), None)
    if not font:
        raise RuntimeError("A CJK font is required")
    with rc_context({"font.family": font, "font.size": 11, "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": SUB, "ytick.color": SUB,
                     "axes.unicode_minus": False}):
        for fn in (features, pareto, solvers, sizes, tasks, shuffle):
            fig = fn(d, base) if fn in (pareto, tasks) else fn(d)
            fig.savefig(folder/f"core_{fn.__name__}.png")


if __name__ == "__main__":
    plot(Path("outputs/ch4_probe"))
