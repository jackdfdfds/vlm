"""Figures 4-6 through 4-8 from the E3/E4 and fixed-tier dev aggregates only.

Run python -m experiments.ch4.risk_sweep_plot from the repository root.
"""
import json
from math import isclose
from pathlib import Path

from matplotlib import font_manager, rc_context
from matplotlib.ticker import NullLocator

from experiments.ch4.directory_plot import BLUE, INK, PALE, RUST, SUB, TEAL, frontier
from experiments.ch4.solver_diagrams import GREY, MINT, PEACH, label, line, page, rect


BUDGETS = ("20", "30")
FIXED = {"R083": "8.3%", "R20": "20%", "R30": "30%", "R50": "50%"}
SWEEP = {"L0": ("0", "X"), "Pair": ("1", "D"), "L1.5": ("1.5", "^"),
         "Risk": ("2", "o"), "L3": ("3", "s"), "L5": ("5", "v")}
RATIOS = {f"H{i}": p for i, p in enumerate((0, 10, 20, 30, 50, 75, 100))}
MIX = {"homogeneous": "同来源、图长相近", "length": "同来源、图长混合",
       "task": "跨来源、图长相近", "both": "五来源等量、图长混合", "natural": "原开发集混排"}


def load(folder):
    s, h = (json.loads((folder/f"risk_{key}.json").read_bytes())
            for key in ("sensitivity", "heterogeneity"))
    raw = json.loads((folder/"unified_budget.json").read_bytes())["unmatched"]
    fixed = {k: raw[k] for k in FIXED}
    p, q = s["protocol"], h["protocol"]
    if (p["experiment"] != "E3" or q["experiment"] != "E4" or len(p["seeds"]) != 10
            or p["lambdas"] != {k: float(v[0]) for k, v in SWEEP.items()}
            or q["ratios_pct"] != RATIOS or q["full"] != list(MIX)
            or any(p[k] != q[k] for k in ("weights", "development", "seeds", "rates", "bytes_per_page"))):
        raise ValueError("Inconsistent dev protocols")
    for m in fixed.values():
        if not (isclose(m["accuracy"]*300, m["correct"])
                and isclose(m["refill_mib"]*300*2**20, m["total_bytes"])):
            raise ValueError("Expected fixed tiers measured on 300 questions")
    sweep = {b: s["panels"][f"S1-{b}"]["methods"] for b in BUDGETS}
    panels = h["panels"]
    for b, methods in sweep.items():
        ref = fixed["R"+b]
        if not (s["panels"][f"S1-{b}"]["n"] == 300
                and isclose(methods["fixed"]["accuracy"], ref["accuracy"])
                and isclose(panels["natural-"+b]["methods"]["Risk"]["accuracy"], methods["Risk"]["accuracy"])):
            raise ValueError("Inconsistent mixed dev results")
        for key in (*SWEEP, "F0", "WEIGHT", "semantic", "M1"):
            m = methods[key]
            if not (isclose(m["mean_refill_mib"], ref["refill_mib"])
                    and isclose(m["harmed"]/300, m["loss_rate"])):
                raise ValueError("Inconsistent paired cost or harm denominator")
        for key in (*RATIOS, *MIX):
            row = panels[f"{key}-{b}"]
            if (row["n"] != (60 if key in RATIOS else 300) or not 0 <= row["flexible_rate"] <= 1
                    or key in RATIOS and not isclose(100*row["table_fraction"], RATIOS[key])):
                raise ValueError("Invalid E4 panel")
    return sweep, panels, fixed


def axes(fig, x, top, width, height, grid="y"):
    w, h = fig.get_size_inches()*100
    ax = fig.add_axes((x/w, 1-(top+height)/h, width/w, height/h))
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis=grid, lw=.7, color=PALE)
    ax.tick_params(length=0, labelsize=10, pad=6)
    return ax


def pareto(sweep):
    fig, bg = page(6, "受损率与答题准确率的权衡", 784)
    label(bg, 45, 120, "E3    /    开发集 300 题    /    10 次整图重排的均值    /    仅在六个损失权重之间比较", 11.6, SUB)
    label(bg, 1155, 120, "实心为非支配点，空心为受支配点", 11.6, TEAL, True, "right")
    for i, b in enumerate(BUDGETS):
        x = 45+568*i
        label(bg, x, 169, f"{b}% 等额预算", 14, INK, True)
        xy = {k: (100*sweep[b][k]["loss_rate"], 100*sweep[b][k]["accuracy"]) for k in SWEEP}
        front = frontier(xy.values())
        label(bg, x+540, 169, f"非支配点 {len(front)} 个", 11.5, SUB, align="right")
        ax = axes(fig, x+76, 205, 441, 235, "both")
        ax.set_xscale("log")
        ticks = (.2, .4, .6, 1, 2, 3.6) if not i else (.6, .8, 1, 1.2, 1.6, 2.3)
        ax.set_xticks(ticks, [f"{v:g}" for v in ticks])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set(xlim=(.17, 4.3) if not i else (.55, 2.5), ylim=(85.5, 88.55) if not i else (88.15, 90.45))
        ax.set_xlabel("受损率（%，对数刻度）", labelpad=7)
        ax.set_ylabel("准确率（%）", labelpad=8)
        ax.plot(*zip(*front), color=TEAL, lw=1.35, zorder=2)
        for key, (_, marker) in SWEEP.items():
            point = xy[key]
            color = RUST if key == "Risk" else TEAL if point in front else SUB
            ax.scatter(*point, marker=marker, fc=color if point in front else "white",
                       ec=color, s=66, lw=1.4, zorder=4)
        cols = (x+95, x+276, x+448)
        for col, title in zip(cols, ("损失权重 λ", "受损率", "准确率"), strict=True):
            label(bg, col, 531, title, 10.8, SUB, align="center")
        line(bg, (x, 548), (x+540, 548))
        for j, (key, (value, marker)) in enumerate(SWEEP.items()):
            y = 564+26*j
            if key == "Risk":
                rect(bg, x, y-13, 540, 26, PEACH)
            point = xy[key]
            tone = RUST if key == "Risk" else TEAL if point in front else SUB
            bg.scatter(x+33, y, marker=marker, fc=tone if point in front else "white", ec=tone, s=43, lw=1.2)
            name = {"Pair": "1   Pair", "Risk": "2   Risk"}.get(key, value)
            for col, text in zip(cols, (name, *(f"{v:.2f}%" for v in point)), strict=True):
                label(bg, col, y, text, 11.2, tone, key == "Risk", "center")
    line(bg, (45, 725), (1155, 725))
    label(bg, 45, 753, "受损率为固定档答对、换档后答错的题数占全部题目的比例。左上方更优。连线仅标示观测前沿，橙色为冻结方案。", 11, SUB)
    return fig


def interval(ax, row, pos, tone, marker, vertical):
    c = row["contrasts"]["Risk-fixed"]["accuracy"]
    est, (lo, hi) = c["estimate"], c["batch95"]
    if vertical:
        ax.vlines(pos, lo, hi, color=tone, lw=1.35)
        ax.hlines((lo, hi), pos-1.25, pos+1.25, color=tone, lw=1.35)
    else:
        ax.hlines(pos, lo, hi, color=tone, lw=1.35)
        ax.vlines((lo, hi), pos-.055, pos+.055, color=tone, lw=1.35)
    ax.scatter(*((pos, est) if vertical else (est, pos)), marker=marker, fc=tone,
               ec="white", lw=.75, s=52, zorder=4)


def mixture(panels):
    fig, bg = page(7, "混合请求构成与预算调剂收益", 903)
    label(bg, 45, 120, "E4    /    Risk 相对同批固定档的准确率差    /    点为 10 次组批均值，线段为按批次配对的 95% 区间", 11.6, SUB)
    label(bg, 45, 168, "表格题占比变化", 14, bold=True)
    label(bg, 253, 169, "每次抽 60 题，分为 3 批。75% 组交替抽取 44 或 46 道表格题。", 11.2, SUB)
    for i, (b, tone, marker) in enumerate(zip(BUDGETS, (TEAL, BLUE), ("o", "s"), strict=True)):
        x = 45+i*568
        label(bg, x+528, 205, f"{b}% 等额预算", 12.2, tone, True, "right")
        ax = axes(fig, x+62, 221, 473, 199)
        ax.set(xlim=(-5, 105), ylim=(-6.8, 23.5), yticks=(-5, 0, 5, 10, 15, 20))
        ax.set_ylabel("准确率差（百分点）", labelpad=7)
        ax.axhline(0, lw=1.1, color=SUB)
        rows = [panels[f"{key}-{b}"] for key in RATIOS]
        ticks = [100*r["table_fraction"] for r in rows]
        ax.set_xticks(ticks, [f"{v:g}%" for v in ticks])
        ax.set_xlabel("TabMWP 占比", labelpad=7)
        for row, v in zip(rows, ticks, strict=True):
            interval(ax, row, v, tone, marker, True)
        if any(row["flexible_rate"] != 1 for row in rows[:-1]) or rows[-1]["flexible_rate"] != 0:
            raise ValueError("Check E4 ratio flexibility before labeling")
    label(bg, 45, 501, "前六组全部请求均有换页空间。纯表格批次的可换档率为 0%，两档预算均无提升。", 11.3, SUB)
    line(bg, (45, 528), (1155, 528))
    label(bg, 45, 562, "相同 300 题重新组批", 14, bold=True)
    label(bg, 500, 562, "准确率差（百分点）", 11.3, SUB, align="center")
    label(bg, 1032, 562, "可换档率", 11.3, SUB, align="center")
    for i, (b, tone, marker) in enumerate(zip(BUDGETS, (TEAL, BLUE), ("o", "s"), strict=True)):
        x = 725+78*i
        bg.scatter(x-14, 563, s=45, marker=marker, color=tone)
        label(bg, x, 562, b+"%", 11.2, tone, True)
        label(bg, 978+108*i, 586, b+"% 预算", 9.5, tone, align="center")
    ax = axes(fig, 265, 588, 604, 195, "x")
    ax.set(xlim=(-2.1, 10.2), ylim=(-.5, 4.5), yticks=(), xticks=(-2, 0, 2, 4, 6, 8, 10))
    ax.axvline(0, color=SUB, lw=1.1)
    for j, (key, name) in enumerate(MIX.items()):
        y = 588+(j+.5)*39
        label(bg, 45, y, name, 11.4)
        for i, (b, tone, marker) in enumerate(zip(BUDGETS, (TEAL, BLUE), ("o", "s"), strict=True)):
            row = panels[f"{key}-{b}"]
            interval(ax, row, 4-j+.13-i*.26, tone, marker, False)
            label(bg, 978+108*i, y, f'{row["flexible_rate"]:.1%}', 11.4, tone, True, "center")
    line(bg, (45, 821), (1155, 821))
    label(bg, 45, 850, "可换档率按能改用其他实际召回页数的请求计，须同时满足批内严格等额、单题页数峰值和视觉驻留峰值约束。", 11, SUB)
    label(bg, 45, 878, "来源仅作任务代理。各组重复使用开发集，未校正多重比较。图长和来源未完全解耦，结果用于描述，不推断因果或最优表格比例。", 11, SUB)
    return fig


def transfer(sweep, fixed):
    fig, bg = page(8, "视觉 KV 回填量与答题准确率", 716)
    label(bg, 45, 120, "开发集 300 题    /    统一短答协议    /    四个固定档实测与 E3 等额离线回放    /    自适应策略取 10 次重排均值", 11.6, SUB)
    methods = {"F0": "F0 无特征先验", "WEIGHT": "WEIGHT 加权对数页数", "semantic": "浅层多模态语义",
               "M1": "M1 目录预测", "L0": "λ = 0", "Pair": "λ = 1    Pair",
               "L1.5": "λ = 1.5", "Risk": "λ = 2    Risk", "L3": "λ = 3", "L5": "λ = 5"}
    base = {k: (m["refill_mib"], m["accuracy"]*100) for k, m in fixed.items()}
    pts = {(k, b): (sweep[b][k]["mean_refill_mib"], sweep[b][k]["accuracy"]*100)
           for k in methods for b in BUDGETS}
    front = frontier([*base.values(), *pts.values()])
    label(bg, 45, 173, "离散资源点的非支配前沿", 14, bold=True)
    label(bg, 710, 173, "同等回填量下的准确率", 14, bold=True)
    ax = axes(fig, 116, 221, 536, 303, "both")
    ax.set(xlim=(1.5, 15.9), ylim=(69, 93.7), yticks=(70, 75, 80, 85, 90))
    ax.set_xticks([v[0] for v in base.values()], [f"{v[0]:.2f}" for v in base.values()])
    ax.set_xlabel("平均实际回填量（MiB / 题）", labelpad=7)
    ax.set_ylabel("准确率（%）", labelpad=8)
    ax.plot(*zip(*front), color=TEAL, lw=1.35, ls=(0, (4, 2)), zorder=1)
    ax.scatter(*zip(*base.values()), marker="s", s=57, color=INK, zorder=3)
    ax.scatter(*zip(*pts.values()), marker="o", s=37, fc="#B6C7D5", ec="white", lw=.5, zorder=2)
    ax.scatter(*zip(*front), facecolors="none", edgecolors=TEAL, lw=1.7, s=150, zorder=4)
    for k, (x, y) in base.items():
        dx, dy = {"R083": (11, 0), "R20": (9, -7), "R30": (10, -10), "R50": (-4, -17)}[k]
        ax.annotate(f"固定 {FIXED[k]}   {y:.2f}%", (x, y), xytext=(dx, dy), textcoords="offset points",
                    ha="right" if dx < 0 else "left", va="center", size=10, color=INK)
    for (k, b), point in pts.items():
        if point in front:
            name = k if k == "M1" else methods[k]
            ax.annotate(f"{name} · {b}%", point,
                        xytext=(-6 if b == "20" else 6, 11), textcoords="offset points", color=TEAL,
                        ha="right" if b == "20" else "left", size=10.7, weight="bold")
    for x, t, marker, color in ((117, "固定档", "s", INK), (283, "自适应策略", "o", "#A7BCCB"),
                                (482, "非支配点", "o", TEAL)):
        bg.scatter(x, 599, marker=marker, s=56, fc="none" if color == TEAL else color, ec=color, lw=1.5)
        label(bg, x+17, 599, t, 10.8, SUB)
    cols = (710, 987, 1100)
    for x, t in zip(cols, ("分配策略", "20% 等额", "30% 等额"), strict=True):
        label(bg, x, 221, t, 11.2, SUB, align="left" if x == 710 else "center")
    line(bg, (710, 241), (1155, 241))
    for j, (k, text) in enumerate(methods.items()):
        y = 261+35*j
        if k == "Risk":
            rect(bg, 702, y-17, 453, 34, PEACH)
        elif j % 2:
            rect(bg, 702, y-17, 453, 34, GREY)
        label(bg, 710, y, text, 11.2, RUST if k == "Risk" else INK, k == "Risk")
        for x, b in zip(cols[1:], BUDGETS, strict=True):
            point = pts[k, b]
            if point in front:
                rect(bg, x-54, y-17, 108, 34, MINT)
            tone = TEAL if point in front else RUST if k == "Risk" else INK
            label(bg, x, y, f"{point[1]:.2f}%", 11.5, tone, tone != INK, "center")
    label(bg, 710, 611, "青色标出前沿点，橙色为冻结方案。左图部分点位重叠。", 10.7, SUB)
    line(bg, (45, 634), (1155, 634))
    label(bg, 45, 661, "仅比较图中四个固定档与十种自适应策略，排除事后最优上界。虚线仅作引导，未估算中间资源点的正确率。", 11, SUB)
    label(bg, 45, 689, "回填量来自每题实际选档记录，未测在线调度和解码延迟。前沿按准确率与回填量计算，未计入受损率。", 11, SUB)
    return fig


def plot(folder):
    sweep, panels, fixed = load(folder)
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in ("Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC",
                             "Source Han Sans SC", "SimHei") if f in fonts), None)
    if not font:
        raise RuntimeError("A Chinese font is required")
    with rc_context({"font.family": font, "font.size": 11, "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": SUB, "ytick.color": SUB,
                     "axes.unicode_minus": False}):
        for draw, args in ((pareto, (sweep,)), (mixture, (panels,)), (transfer, (sweep, fixed))):
            fig = draw(*args)
            fig.savefig(folder/f"risk_{draw.__name__}.png", dpi=200)


if __name__ == "__main__":
    plot(Path("outputs/ch4_probe"))
