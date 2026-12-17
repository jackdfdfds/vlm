"""Two-panel held-out 7B budget frontier and paired batch intervals."""
from pathlib import Path

import numpy as np


def _frontier(x, y):
    """Indices of strictly improving accuracies, retaining the best point at each cost."""
    order = np.lexsort((-y, x))
    best = np.maximum.accumulate(y[order])
    return order[np.r_[True, np.diff(best) > 1e-10]]


def plot(report, out):
    """Save the common-cap frontier and fixed-cap comparisons to a PNG file."""
    from matplotlib import font_manager, rc_context
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in ("Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC",
                             "Source Han Sans SC", "SimHei") if f in fonts), None)

    def lang(zh, en):
        return zh if font else en

    ink, sub, grid = "#172E43", "#455F73", "#DFE6EC"
    style = {"font.family": font or "DejaVu Sans", "font.size": 10.5, "text.color": ink,
             "axes.labelcolor": ink, "xtick.color": sub, "ytick.color": sub,
             "axes.unicode_minus": False, "axes.axisbelow": True, "axes.spines.top": False,
             "axes.spines.left": False, "axes.spines.right": False, "axes.edgecolor": "#BECBD6"}
    with rc_context(style):
        fig = Figure(figsize=(15, 7.8), dpi=170, facecolor="white")
        FigureCanvasAgg(fig)
        left = fig.add_axes([.067, .265, .399, .452])
        right = fig.add_axes([.647, .265, .278, .452])
        for ax in (left, right):
            ax.tick_params(length=0, pad=7)
        fig.text(.048, .915, lang("视觉回填量与短答正确率", "Visual KV transfer and short-answer accuracy"),
                 weight="bold", size=20)
        fig.text(.048, .859, "Qwen2.5-VL-7B-Instruct     /     " + lang(
            "独立留出 135 张图、270 道题     /     9 批等额离线重放     /     左右两图的单题页数上限不同",
            "135 held-out images, 270 questions     /     9 matched-budget offline batches     /     "
            "Different per-question caps in each panel"), color=sub, size=11)
        headings = [
            (.048, lang("共同峰值下的非支配前沿", "Frontiers under a common peak cap"),
             lang("每批沿用固定 50% 档的单题最大页数，比较 7 个总预算",
                  "Seven total budgets per batch, capped at the peak of the fixed 50% tier")),
            (.515, lang("各固定档峰值下的配对差异", "Paired comparisons under tier-specific caps"),
             lang("每批匹配对应固定档的总页数和峰值，横线为整批重采样的 95% 区间",
                  "Matched batch totals and peaks, with 95% paired batch bootstrap intervals"))]
        for x, title, caption in headings:
            fig.text(x, .79, title, size=13.5, weight="bold")
            fig.text(x, .747, caption, size=10, color=sub)

        # Draw all seven observations, then connect only nondominated points
        # within each policy. The fixed tiers are measured references.
        styles = [
            ("lr_early", lang("浅层语义", "Early state"), "#007D72", "o", "-"),
            ("lr_early_dir", lang("浅层加目录", "Early + directory"), "#BE4F25", "^", "-"),
            ("adapted_rule", lang("题干规则", "Question rule"), "#7457A7", "s", "--"),
            ("random", lang("等额随机", "Uniform random"), "#8398AC", "v", ":"),
            ("oracle", lang("事后最优", "Hindsight"), "#405466", "x", "--")]
        handles = []
        for i, (name, label, color, marker, line) in enumerate(styles):
            metrics = [p["methods"][name] for p in report["curve"]]
            x = np.array([m["mean_pcie_mib"] for m in metrics])
            y = np.array([m["accuracy"]*100 for m in metrics])
            keep = _frontier(x, y)
            width = 2.1 if i < 2 else 1.45
            left.plot(x[keep], y[keep], color=color, ls=line, lw=width, zorder=6-i)
            left.plot(x, y, marker=marker, color=color, ls="", ms=6.2, zorder=12-i,
                      markeredgecolor=color if marker == "x" else "white", markeredgewidth=.8)
            handles.append(Line2D([], [], color=color, ls=line, lw=width, marker=marker, label=label))
        fixed = [report["fixed"][k] for k in ("R083", "R20", "R30", "R50")]
        baseline, = left.plot([m["mean"]["pcie_bytes"]/2**20 for m in fixed],
                              [m["accuracy"]*100 for m in fixed], "D", color=ink, ms=6.5,
                              markeredgecolor="white", markeredgewidth=1., zorder=14,
                              label=lang("固定四档", "Fixed tiers"))
        handles.append(baseline)
        left.grid(axis="y", color=grid)
        left.margins(x=.055, y=.10)
        left.xaxis.set_major_locator(MaxNLocator(6))
        left.yaxis.set_major_locator(MaxNLocator(6))
        left.set_xlabel(lang("平均每题回填量（MiB）", "Mean transfer per question (MiB)"), labelpad=9)
        left.set_ylabel(lang("严格整答正确率（%）", "Strict accuracy (%)"), labelpad=9)
        left.legend(handles=handles, ncol=3, loc="upper center", bbox_to_anchor=(.5, -.21),
                    fontsize=10, frameon=False, handlelength=2.2, columnspacing=1.6)

        rows = [
            ("", "lr_early", "vs_fixed", lang("浅层 − 固定档", "Early − fixed")),
            ("", "lr_early", "vs_rule", lang("浅层 − 题干规则", "Early − rule")),
            ("", "lr_early_dir", "vs_semantic", lang("浅层加目录 − 浅层", "Fusion − early")),
            ("source_", "lr_early", "vs_fixed", lang("浅层 − 固定档\n仅来源内调配",
                                                     "Early − fixed\nwithin source"))]
        positions = np.arange(len(rows))[::-1]
        for y0 in positions[:-1]:
            right.axhline(y0-.5, color=grid, lw=.7)
        right.axvline(0, color="#728599", lw=1.3, zorder=2)
        for tier, dy, color, marker, label in (
            ("R20", .16, "#1763A5", "o", lang("固定 20% 档峰值", "20% tier cap")),
            ("R30", -.16, "#AC6414", "s", lang("固定 30% 档峰值", "30% tier cap")),
        ):
            for i, (prefix, method, key, _) in enumerate(rows):
                contrast = report["points"][prefix+tier]["methods"][method][key]
                lo, hi = contrast["ci_pp"]
                delta = contrast["delta_pp"]
                level = positions[i]+dy
                right.plot([lo, hi], [level]*2, color=color, lw=1.8, marker="|", ms=7)
                right.plot(delta, level, color=color, marker=marker, ms=7.7, markeredgecolor="white",
                           markeredgewidth=.9, ls="", label=label if not i else None)
                right.text(1.035, level, f"{delta:+.1f}" if abs(delta) >= .05 else "0.0",
                           transform=right.get_yaxis_transform(), va="center", color=color, weight="bold")
        right.set_yticks(positions, [r[-1] for r in rows])
        right.set_ylim(-.5, len(rows)-.5)
        right.xaxis.set_major_locator(MaxNLocator(6))
        right.grid(axis="x", color=grid)
        right.margins(x=.07)
        right.set_xlabel(lang("正确率差值（百分点）", "Accuracy difference (percentage points)"), labelpad=9)
        right.legend(loc="upper center", bbox_to_anchor=(.44, -.21), ncol=2, frameon=False,
                     handletextpad=.25, columnspacing=1., fontsize=10)
        fig.text(.048, .039, lang(
            "左图仅连接各方法自身的非支配点，固定档从左至右为 8.3%、20%、30%、50%。回填量按 KV 张量字节计算。"
            "右图差值为前者减后者，先逐题平均 5 个种子，再按整批配对重采样 5,000 次。",
            "Lines join nondominated points per policy. Fixed tiers are 8.3%, 20%, 30%, 50%. Transfers count KV bytes. "
            "Differences average five seeds per question before 5,000 paired batch draws."), size=9.4, color=sub)
        path = Path(out)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, format="png")
