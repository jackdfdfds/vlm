"""Plot the locked R20 natural_v1 ablations using only the aggregate JSON report."""
import json
from pathlib import Path

import numpy as np


def plot(folder):
    from matplotlib import font_manager, rc_context
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    report = json.loads((folder/"natural_ablation.json").read_bytes())
    protocol, point = report["protocol"], report["R20"]
    methods, outcome = point["methods"], report["overall"]["formatted"]
    if (outcome["questions"] != 300 or outcome["images"] != 180 or len(protocol["seeds"]) != 5
            or not np.isclose(methods["fixed"]["correct"], outcome["fixed"]["R20"]["correct"])):
        raise ValueError("Expected the locked, format-corrected 300-question dev report")

    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next((s for s in ("Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC",
                             "Source Han Sans SC", "SimHei") if s in fonts), None)

    def tr(zh, en):
        return zh if font else en

    def gap(name, ref="fixed"):
        comp = methods[name]["comparisons"][ref]
        delta, (lo, hi) = comp["delta_pp"], comp["ci_pp"]
        expected = 100*(methods[name]["accuracy"]-methods[ref]["accuracy"])
        if not np.isclose(delta, expected) or not (np.isfinite([lo, hi]).all() and lo <= hi):
            raise ValueError(f"Invalid paired contrast for {name} vs {ref}")
        return delta, lo, hi

    def label(value):
        return f"{value:+.2f}" if abs(value) >= .005 else "0.00"

    ink, sub, rule = "#112E40", "#496577", "#DFE8EC"
    teal, orange, blue = "#006E65", "#AE4D17", "#395FA4"
    fusion = tr("浅层 + 目录", "Fusion")
    early = tr("浅层语义", "Early state")
    directory = tr("仅目录", "Directory")
    panels = [
        (tr("训练题数 · 每类特征 6 维", "Training questions · 6 PCs per block"),
         "sizes", "lr_early", "_n", 600, early, orange),
        (tr("语义维数 · 融合时目录 6 维", "Semantic PCs · 6 directory PCs in fusion"),
         "semantic", "lr_early", "_d", 6, early, orange),
        (tr("目录维数 · 融合时语义 6 维", "Directory PCs · 6 semantic PCs in fusion"),
         "directory", "lr_directory", "_dir", 6, directory, blue),
    ]
    rows = [
        (tr("等额随机", "Random"), "random", "fixed", sub),
        (tr("题干规则", "Rule"), "adapted_rule", "fixed", sub),
        (tr("仅图长", "Image length"), "lr_length", "fixed", sub),
        (tr("纯题干语义", "Text only"), "lr_text", "fixed", sub),
        (directory, "lr_directory", "fixed", blue),
        (early, "lr_early", "fixed", orange),
        (fusion, "lr_early_dir", "fixed", teal),
        (tr("融合 · MLP", "Fusion · MLP"), "mlp_early_dir", "fixed", sub),
        (tr("融合 · GBT", "Fusion · GBT"), "gbt_early_dir", "fixed", sub),
        None,
        (tr("融合 − 浅层 6 维", "Fusion − early 6"), "lr_early_dir", "lr_early", teal),
        (tr("融合 − 浅层 12 维", "Fusion − early 12"), "lr_early_dir", "lr_early_d12", teal),
        (tr("融合 600 题 − 融合 100 题", "Fusion 600 − 100"), "lr_early_dir", "lr_early_dir_n100", teal),
    ]
    sweeps = []
    for _, key, single, suffix, base, _, _ in panels:
        suffixes = ["" if n == base else f"{suffix}{n}" for n in protocol[key]]
        sweeps.append([[gap(model+s) for s in suffixes] for model in (single, "lr_early_dir")])
    extremes = [x for panel in sweeps for series in panel for cell in series for x in cell]
    extremes.extend(x for row in rows if row for x in gap(row[1], row[2]))
    lo, hi = min(-.3, min(extremes)), max(.3, max(extremes))
    pad = .075*(hi-lo)
    ticks = MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]).tick_values(lo, hi)
    ticks = ticks[(ticks >= lo-pad) & (ticks <= hi+pad)]

    with rc_context({"font.family": font or "DejaVu Sans", "font.size": 10.5, "text.color": ink,
                     "xtick.color": sub, "ytick.color": sub, "axes.unicode_minus": False}):
        fig = Figure(figsize=(16.5, 10.2), dpi=140, facecolor="white")
        FigureCanvasAgg(fig)

        def line(x0, x1, y):
            fig.add_artist(Line2D([x0, x1], [y, y], color=rule, transform=fig.transFigure, lw=1))

        def axes(rect):
            ax = fig.add_axes(rect)
            ax.tick_params(length=0, pad=5, labelsize=9.5)
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.set_axisbelow(True)
            return ax

        fig.text(.04, .925, tr("自然问答的视觉召回预算消融", "Visual recall budget ablations"),
                 fontsize=21, weight="bold")
        fig.text(.04, .878, "Qwen2.5-VL-7B-Instruct    /    " + tr(
            "五来源验证集 · 180 张图 · 300 道题 · 格式复核后评分",
            "Five sources · 180 images · 300 dev questions · format-corrected grading"), color=sub)
        for x, title, name, color in (
                (.665, tr("固定 20%", "Fixed 20%"), "fixed", ink),
                (.79, tr("融合 · 600 题", "Fusion · 600"), "lr_early_dir", teal),
                (.91, tr("事后最优上界", "Oracle"), "oracle", sub)):
            fig.text(x, .947, title, ha="center", color=sub)
            fig.text(x, .884, f'{methods[name]["accuracy"]:.2%}', ha="center", weight="bold",
                     color=color, fontsize=20)
        line(.04, .96, .848)
        for x, title, subtitle in (
                (.04, tr("训练规模与特征维度", "Training size and feature dimensions"),
                 tr("逻辑回归相对固定 20% 的正确率差（百分点）",
                    "Logistic regression accuracy vs fixed 20% (pp)")),
                (.506, tr("同预算下的方法比较", "Resource-matched comparisons"),
                 tr("默认用 600 题训练逻辑回归。融合使用浅层语义和目录各 6 维。",
                    "Default LR fit on 600 questions. Fusion combines 6 early and 6 directory PCs."))):
            fig.text(x, .798, title, fontsize=14, weight="bold")
            fig.text(x, .763, subtitle, color=sub, size=10)

        for i, (title, key, _, _, _, legend, color) in enumerate(panels):
            y0 = .576-i*.206
            fig.text(.04, y0+.137, title, weight="bold")
            for x, text, c, marker in ((.293, legend, color, "s"), (.38, fusion, teal, "o")):
                fig.add_artist(Line2D([x], [y0+.142], color=c, marker=marker, ms=6, transform=fig.transFigure))
                fig.text(x+.009, y0+.137, text, color=c, size=9.5)
            labels = protocol[key]
            ax = axes([.068, y0, .392, .119])
            ax.set(xlim=(-.5, len(labels)-.5), ylim=(lo-pad, hi+pad))
            ax.set_xticks(range(len(labels)), labels)
            ax.set_yticks(ticks)
            ax.grid(axis="y", color=rule, lw=.8)
            ax.axhline(0, color="#93A9B3", lw=1.1)
            for j, series in enumerate(sweeps[i]):
                c = (color, teal)[j]
                for n, (value, lower, upper) in enumerate(series):
                    pos = n+(-.12, .12)[j]
                    ax.plot((pos, pos), (lower, upper), color=c, lw=2, solid_capstyle="round")
                    ax.plot(pos, value, ("s", "o")[j], color=c, ms=6.5, mec="white", mew=.65)

        right = axes([.64, .164, .186, .53])
        right.set(xlim=(lo-pad, hi+pad), ylim=(len(rows)-.5, -.5))
        right.set_xticks(ticks)
        right.set_yticks([])
        right.grid(axis="x", color=rule, lw=.8)
        right.axvline(0, color="#93A9B3", lw=1.1)
        fig.text(.506, .713, tr("相对固定 20%", "Against fixed 20%"), weight="bold")
        fig.text(.84, .713, tr("差值（百分点）及 95% 区间", "Gap (pp) and 95% CI"), weight="bold")
        for i, row in enumerate(rows):
            y = right.get_position().y1-(i+.5)*right.get_position().height/len(rows)
            if row is None:
                line(.506, .96, y+.019)
                fig.text(.506, y-.004, tr("直接配对比较", "Direct contrasts"), va="center", weight="bold")
                continue
            name, key, ref, color = row
            value, lower, upper = gap(key, ref)
            fig.text(.506, y, name, va="center", color=ink)
            right.plot((lower, upper), (i, i), color=color, lw=2.5, solid_capstyle="round")
            right.plot(value, i, "o", color=color, ms=7.5, mec="white", mew=.7)
            fig.text(.84, y, f"{label(value)}   [{label(lower)}, {label(upper)}]", va="center",
                     color=color, size=9.5)

        line(.04, .96, .113)
        fig.text(.04, .076, tr(
            "各批次总召回页数等于固定 20%，峰值页数及视觉 KV 驻留均受限。维数指 PCA 主成分数。事后最优使用已知答案得分。",
            "Each batch matches fixed 20% pages with peak page and KV caps. Dimensions are PCA components. The oracle uses observed scores."),
            color=sub, size=10)
        fig.text(.04, .041, tr(
            "5 个种子共用同一验证集，取平均差值。等额随机取精确期望。线为锁定分配后按来源分层、按图配对重采样 5,000 次的 95% 区间，未做多重校正。",
            "Five seeds share one dev set. Random is exact. Lines give paired 95% intervals from 5,000 within-source image bootstraps given fixed routes, unadjusted."),
            color=sub, size=10)
        fig.savefig(folder/"natural_ablation.png")
        tradeoff(report, folder, tr)


def frontier(points):
    """Non-dominated (cost, accuracy) pairs. Keep only the best value at tied cost."""
    result = []
    for cost, value in sorted(points, key=lambda p: (p[0], -p[1])):
        if not result or value > result[-1][1]:
            result.append((cost, value))
    return result


def tradeoff(report, folder, tr):
    """Only compare measured fixed tiers and the two matched allocation points."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    fixed = report["overall"]["formatted"]["fixed"]
    labels = ("R083", "R20", "R30", "R50", "R75", "all_pages")
    methods = [("lr_early_dir", tr("主融合方案", "Primary fusion LR"), "#AB4D1D", "s"),
               ("oracle", tr("事后上界", "Oracle"), "#795093", "^")]
    fig = Figure(figsize=(15, 7.1), dpi=125, facecolor="white")
    FigureCanvasAgg(fig)
    fig.text(.057, .897, tr("视觉缓存开销与问答质量", "Visual cache cost and QA accuracy"),
             weight="bold", fontsize=20)
    fig.text(.057, .831, tr("开发验证 300 题    /    主评分    /    自适应方法只在 20% 和 30% 两档成本下回放",
                            "300 dev questions    /    Primary grading    /    Adaptive replay only at 20% and 30% costs"))
    axes = []
    for i, (field, title) in enumerate((
            ("pcie_mib", tr("平均视觉回填量（MiB / 题）", "Mean visual refill (MiB / request)")),
            ("kv_mib", tr("平均视觉驻留，含目录（MiB / 题）", "Mean live visual KV incl. directory (MiB / request)")))):
        ax = fig.add_axes([.075+i*.474, .232, .393, .498])
        axes.append(ax)
        ax.set_axisbelow(True)
        ax.grid(color="#E3E9ED")
        ax.tick_params(length=0, pad=7)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.set_xlabel(title, labelpad=11)
        for spine in ax.spines.values():
            spine.set_visible(False)
        if i == 0:
            ax.set_ylabel(tr("答题正确率（%）", "Accuracy (%)"), labelpad=10)
        pts = [(fixed[l][field], fixed[l]["accuracy"]*100) for l in labels]
        ax.scatter(*zip(*pts), label=tr("固定档", "Fixed"), color="#142F45", s=35, zorder=4)
        ax.axhline(fixed["F"]["accuracy"]*100, ls=":", color="#697F90", label=tr("Full 正确率", "Full accuracy"))
        options = [(report[t][field], report[t]["methods"][m]["accuracy"]*100)
                   for t in ("R20", "R30") for m in report["models"]]
        ax.scatter(*zip(*options), label=tr("61 种配置", "61 fits"), c="#C3D0DF", s=17, zorder=2)
        pts.extend(options)
        for name, title, color, mark in methods:
            xy = [(report[t][field], report[t]["methods"][name]["accuracy"]*100) for t in ("R20", "R30")]
            ax.scatter(*zip(*xy), marker=mark, facecolors="none", edgecolors=color, linewidth=1.8,
                       label=title, s=74, zorder=5)
        ax.plot(*zip(*frontier(pts)), lw=1.6, color="#006E65", label=tr("探索性前沿", "Exploratory frontier"))
        for j, t in enumerate(("R20", "R30")):
            top = max(report[t]["methods"][m]["accuracy"] for m in report["models"])*100
            x = report[t][field]
            ax.plot(x, top, "o", color="#006E65", ms=6, zorder=6)
            ax.annotate(f"{top:.2f}%", (x, top), xytext=((10, 12) if j else (-8, 22)),
                        ha="left" if j else "right", textcoords="offset points",
                        bbox=dict(facecolor="white", edgecolor="none", pad=1),
                        color="#006E65", weight="bold", fontsize=10)
        ax.margins(x=.06, y=.13)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="center", bbox_to_anchor=(.5, .782),
               frameon=False, ncol=7, fontsize=10, handletextpad=.4)
    fig.text(.057, .077, tr("固定档从左至右为 8.3%、20%、30%、50%、75%、全页回填。绿点为验证集同成本下的最高分，允许两个资源点取不同配置，未经留出集确认。",
                            "Fixed tiers from left to right are 8.3%, 20%, 30%, 50%, 75%, all pages. Green points use separate dev maxima, without holdout confirmation."),
             color="#496577", fontsize=10)
    fig.text(.057, .031, tr("Full 常驻仅示正确率，事后上界需已知得分，两者均不计入前沿。回填量按实际页数和张量大小核算，未测预测器上线后的推理速度。",
                            "Resident Full is a reference. The oracle uses realized outcomes. Both are excluded from the frontier. No online speedup is inferred."),
             color="#496577", fontsize=10)
    fig.savefig(folder/"natural_pareto.png")


if __name__ == "__main__":
    plot(Path("outputs/ch4_probe"))
