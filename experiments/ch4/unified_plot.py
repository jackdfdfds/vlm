"""Plot only the new TabMWP-number protocol from the aggregate dev report."""
import json
from pathlib import Path

from matplotlib import font_manager, rc_context
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

from experiments.ch4.directory_plot import (
    BLUE, INK, PALE, RUST, SUB, TEAL, canvas, frontier, line, shade,
)


FIXED = ("R083", "R20", "R30", "R50")
POINTS = (("mixed", "R20"), ("within_source", "R20"),
          ("mixed", "R30"), ("within_source", "R30"))
HEADINGS = ("20% 允许", "20% 禁止", "30% 允许", "30% 禁止")
METHODS = {
    "fixed": "B2 / B3  固定档", "random": "B6  等额随机",
    "B7": "B7  图像长度", "B8": "B8  无特征先验", "B9": "B9  浅层语义",
    "M1": "M1  目录 · 各档答对", "M2": "M2  目录 · 错转对",
    "M3": "M3  目录 · 净收益", "M4": "M4  目录与语义 · 错转对",
    "oracle": "Oracle  事后上界",
}
MODELS = ("M1", "M2", "M3", "M4")


def validate(d):
    protocol = d["protocol"]
    if (tuple(protocol["candidates"]) != FIXED or len(protocol["seeds"]) != 5
            or [protocol["methods"][f"B{i}"] for i in range(1, 6)] != [*FIXED, "F"]):
        raise ValueError("Expected the unified 5-seed, four-budget protocol")
    for layout, target in POINTS:
        methods, ref = d[layout][target], d["unmatched"][target]
        if methods["fixed"]["correct"] != ref["correct"]:
            raise ValueError("Fixed point differs from the matched baseline")
        for key in METHODS:
            row = methods[key]
            if (not np.isclose(300*row["accuracy"], row["correct"])
                    or not all(np.isclose(row[k], ref[k]) for k in ("total_k", "refill_mib", "kv_mib"))
                    or row["peak_k"] > ref["peak_k"] or row["peak_kv_mib"] > ref["peak_kv_mib"]
                    or row["correct"] > methods["oracle"]["correct"]+1e-6):
                raise ValueError("Unmatched cost or population")
            if key in MODELS:
                contrast = row["comparisons"]["fixed"]
                if not np.isclose(contrast["delta_pp"], (row["correct"]-ref["correct"])/3):
                    raise ValueError("Paired difference inconsistent with counts")
                for field in ("image_ci", "batch_ci"):
                    lo, hi = contrast[field]
                    if not np.isfinite([lo, hi]).all() or lo > hi:
                        raise ValueError("Invalid confidence interval")


def outcomes(fig, d):
    fig.text(.495, .804, "答对题数与加档收益预测", size=14, weight="bold")
    fig.text(.495, .768, "允许或禁止批内跨数据集调剂。青色高于同列固定档，橙色低于固定档。", size=10, color=SUB)
    columns = [d[l][t] for l, t in POINTS]
    x0, width = .69, .06
    for j, title in enumerate((*HEADINGS, "AUC")):
        fig.text(x0+width*j, .724, title, ha="center", va="center", size=10, color=SUB)
    line(fig, .495, .96, .705)
    for i, (name, label) in enumerate(METHODS.items()):
        y = .688-i*.031
        fig.text(.495, y, label, size=10.3, va="center")
        for j, methods in enumerate(columns):
            x = x0+width*j
            value = methods[name]["correct"]
            diff = value-methods["fixed"]["correct"]
            color = TEAL if diff > 0 else RUST
            alpha = min(abs(diff)*.033, .38) if name != "oracle" else 0
            fill = 1-alpha*(1-np.array(to_rgb(color))) if alpha else "#F1F5F7"
            shade(fig, x-width/2+.001, y-.014, width-.002, .028, fill)
            text = f"{value:.1f}" if name == "random" or not np.isclose(value, round(value)) else str(round(value))
            fig.text(x, y, text, color=color if alpha else INK, va="center", ha="center", size=10.5)
        if name[0] in ("B", "M"):
            auc = d["gain"]["methods"][name]["auc"]
            shade(fig, x0+3.5*width+.001, y-.014, width-.002, .028, "#EFF3F8")
            fig.text(x0+4*width, y, f"{auc:.3f}", color=BLUE, va="center", ha="center", size=10.5)
    fig.text(.495, .373, "AUC 衡量能否识别 20% 答错、50% 答对的题。题数取 5 个种子的均值，随机项取期望。", color=SUB, size=9.7)


def tradeoff(fig, d):
    fig.text(.04, .804, "回填量与准确率的 Pareto 前沿", size=14, weight="bold")
    fig.text(.04, .768, "允许跨数据集调剂。前沿排除事后上界，Full 常驻仅作正确率参考。", size=10, color=SUB)
    fixed = d["unmatched"]
    pts = [(fixed[k]["refill_mib"], 100*fixed[k]["accuracy"]) for k in FIXED]
    # Anchor all same-cost strategies to the exact fixed point to avoid FP pseudo-ties.
    models = [(fixed[t]["refill_mib"], 100*d["mixed"][t][k]["accuracy"])
              for t in FIXED[1:3] for k in METHODS if k not in ("fixed", "oracle")]
    oracle = [(fixed[t]["refill_mib"], 100*d["mixed"][t]["oracle"]["accuracy"]) for t in FIXED[1:3]]
    front = frontier(pts+models)
    ax = fig.add_axes([.081, .478, .365, .255])
    ax.set_axisbelow(True)
    ax.grid(color=PALE, lw=.7)
    ax.set_ylabel("正确率（%）", labelpad=7)
    ax.set_xlabel("平均视觉回填量（MiB / 题）", labelpad=6)
    ax.tick_params(length=0, pad=4, labelsize=9.5)
    ax.set_xticks([x for x, _ in pts], [f"{x:.2f}" for x, _ in pts])
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.margins(x=.09, y=.13)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.axhline(100*fixed["F"]["accuracy"], ls=":", lw=1, color=SUB, label="Full 常驻")
    ax.scatter(*zip(*pts), color=INK, s=34, zorder=5, label="固定档")
    ax.scatter(*zip(*models), color="#A3BCCD", s=24, zorder=3, label="等额分配")
    ax.plot(*zip(*front), color=TEAL, lw=1.7, marker="o", ms=9, mfc="none", zorder=4, label="前沿")
    ax.scatter(*zip(*oracle), color=BLUE, marker="^", s=49, zorder=6, label="事后上界")
    for point, label in zip(pts, ("8.3%", "20%", "30%", "50%")):
        ax.annotate(label, point, xytext=(12, -4), textcoords="offset points", color=INK, size=9.5,
                    bbox=dict(facecolor="white", edgecolor="none", pad=.5))
    fig.legend(*ax.get_legend_handles_labels(), loc="center", bbox_to_anchor=(.253, .384),
               ncol=5, frameon=False, fontsize=9.5, handlelength=1.25, handletextpad=.45, columnspacing=1.25)


def intervals(fig, d):
    line(fig, .04, .96, .35)
    fig.text(.04, .31, "相对固定档的正确率差", size=14, weight="bold")
    fig.text(.247, .31, "配对 95% 区间，单位为百分点。各面板使用相同刻度。", size=10, color=SUB)
    for x, text, color, marker in ((.8, "按图片", TEAL, "o"), (.89, "按批次", BLUE, "s")):
        fig.add_artist(Line2D([x], [.314], marker=marker, color=color, ms=5.5, transform=fig.transFigure))
        fig.text(x+.009, .31, text, size=10, color=color)
    data = [[d[l][t][m]["comparisons"]["fixed"] for m in MODELS] for l, t in POINTS]
    limits = [0]+[x for column in data for cell in column for field in ("image_ci", "batch_ci")
                  for x in cell[field]]
    ticks = MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]).tick_values(min(limits), max(limits))
    for j, (column, label) in enumerate(zip(data, HEADINGS)):
        x = .07+j*.232
        fig.text(x+.078, .271, label, color=INK, weight="bold", ha="center")
        ax = fig.add_axes([x, .132, .153, .124])
        ax.set(xticks=ticks, xlim=(ticks[0], ticks[-1]), ylim=(3.5, -.5), yticks=range(4), yticklabels=MODELS)
        ax.tick_params(length=0, pad=5, labelsize=9)
        ax.tick_params(axis="y", colors=INK, labelsize=10)
        ax.grid(axis="x", color=PALE, lw=.7)
        ax.axvline(0, color="#8DA1AF", lw=1)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for i, cell in enumerate(column):
            delta = cell["delta_pp"]
            for field, dy, color, style in (("image_ci", -.12, TEAL, "o"), ("batch_ci", .12, BLUE, "s")):
                ax.plot(cell[field], [i+dy]*2, color=color, lw=1.7, solid_capstyle="round")
                ax.plot(delta, i+dy, style, color=color, ms=5.5, mec="white", mew=.5)
            ax.text(1.245, i, f"{delta:+.2f}" if abs(delta) >= .005 else "0.00",
                    transform=ax.get_yaxis_transform(), va="center", ha="right", size=9.5)


def figure(d):
    validate(d)
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in ("Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC",
                             "Source Han Sans SC", "SimHei") if f in fonts), None)
    if not font:
        raise RuntimeError("A Chinese font is required")
    stats = [(label, f'{d["unmatched"][key]["accuracy"]:.2%}', color) for key, label, color in (
        ("R083", "B1  固定 8.3%", SUB), ("R50", "B4  固定 50%", SUB), ("F", "B5  Full 常驻", INK))]
    with rc_context({"font.family": font, "font.size": 11, "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": SUB, "ytick.color": SUB,
                     "axes.unicode_minus": False}):
        fig = canvas("表格题改用纯数字提示后的召回预算分配",
                     "Qwen2.5-VL-7B-Instruct    /    600 题训练    /    300 题开发验证    /    最多 64 词元", 11.3, stats)
        outcomes(fig, d)
        tradeoff(fig, d)
        intervals(fig, d)
        line(fig, .04, .96, .092)
        fig.text(.04, .056, "TabMWP 使用纯数字提示并重新提取特征，其余四个数据集沿用短答提示。目录为 11 维头均值，浅层语义为 6 维。事后上界使用真实得分。", color=SUB, size=10)
        fig.text(.04, .024, "每批匹配固定档总页数并限制单题峰值页数与视觉驻留。禁止调剂时，批内各数据集还需分别匹配总页数。区间基于已选分配，离线回放未测推理加速。", color=SUB, size=10)
    return fig


def plot(folder):
    report = json.loads((folder/"unified_budget.json").read_bytes())
    figure(report).savefig(folder/"unified_budget.png")


if __name__ == "__main__":
    plot(Path("outputs/ch4_probe"))
