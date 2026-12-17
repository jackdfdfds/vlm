"""Render all seven paths and the same-table 20% / 50% comparison."""
from pathlib import Path

import numpy as np


def plot(report, out):
    """Write a PNG from pair_report.analyze without reading raw questions or images."""
    from matplotlib import font_manager, rc_context
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next((s for s in ("Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC",
                             "Source Han Sans SC", "SimHei") if s in fonts), None)

    def lang(zh, en):
        return zh if font else en

    ink, sub, line = "#152E45", "#455F73", "#DFE7EC"
    teal, rust = "#007C73", "#BC5228"
    style = {"font.family": font or "DejaVu Sans", "font.size": 10.5, "text.color": ink,
             "axes.labelcolor": ink, "xtick.color": sub, "ytick.color": sub,
             "axes.unicode_minus": False, "axes.axisbelow": True, "axes.spines.top": False,
             "axes.spines.left": False, "axes.spines.right": False, "axes.edgecolor": "#C4D0D9"}
    with rc_context(style):
        fig = Figure(figsize=(15.2, 7.4), dpi=170, facecolor="white")
        FigureCanvasAgg(fig)
        left = fig.add_axes([.074, .224, .386, .438])
        right = fig.add_axes([.676, .224, .25, .438])
        for ax in (left, right):
            ax.tick_params(length=0, pad=8)
        fig.text(.045, .911, lang("同一张表上的单项读取与多项抄写",
                                "Reading one entry and transcribing a sequence from the same table"),
                 weight="bold", size=19)
        fig.text(.045, .858, "Qwen2.5-VL-7B-Instruct     /     " + lang(
            "40 张新 TabMWP 训练表，80 道派生题     /     5 种格式各 8 张     /     严格整答匹配",
            "40 new TabMWP training tables, 80 derived questions     /     8 tables per format     /     Strict match"),
            size=11, color=sub)
        for x, title, caption in (
            (.045, lang("固定档位下的答对题数", "Correct answers at fixed recall tiers"),
             lang("两类题各 40 道。档位下方为每题平均视觉 KV 回填量。",
                  "40 questions per task. Mean visual KV transfer appears below each tier.")),
            (.505, lang("同图等额分配的表现", "Matched budgets on the same table"),
             lang("每张表一题用 20%，另一题用 50%。横线为相对随机分配的 95% 配对区间。",
                  "One question at 20%, the other at 50%. Paired 95% intervals versus random.")),
        ):
            fig.text(x, .785, title, weight="bold", size=13.5)
            fig.text(x, .741, caption, size=10, color=sub)

        tiers = ("R083", "R20", "R30", "R50", "R75", "all_pages", "F")
        labels = ("8.3%", "20%", "30%", "50%", "75%", lang("全页回填", "All pages"), lang("全量常驻", "Resident"))
        measures = {**report["fixed"], **report["low"]["fixed"]}
        fixed = [measures[t] for t in tiers]
        if fixed[-1]["pcie_mib"] != 0:
            raise ValueError("Expected zero visual KV transfer for the resident control")
        positions = np.arange(len(tiers))
        left.axvspan(5.54, 6.48, color="#F0F4F7", zorder=0)
        for key, offset, color, label in (
            ("read", -.18, teal, lang("单项读取", "Single entry")),
            ("complex", .18, rust, lang("多项抄写", "Multiple entries")),
        ):
            scores = [row["by_task"][key] for row in fixed]
            bars = left.bar(positions+offset, scores, width=.315, color=color, label=label)
            left.bar_label(bars, fmt="%.0f", padding=4, color=ink, size=10.2, weight="bold")
        left.set_xlim(-.48, 6.48)
        left.set_ylim(0, 44)
        left.set_yticks(np.arange(0, 41, 10))
        left.set_ylabel(lang("答对题数（每类 40 题）", "Correct answers out of 40"), labelpad=9)
        left.grid(axis="y", color=line)
        transfer = [f"{row['pcie_mib']:.2f} MiB" for row in fixed[:-1]]+["0 MiB"]
        left.set_xticks(positions, [f"{label}\n{cost}" for label, cost in zip(labels, transfer)])
        left.tick_params(axis="x", labelsize=9)
        left.legend(loc="lower left", bbox_to_anchor=(0, 1.012), frameon=False, ncol=2,
                    handlelength=1.25, columnspacing=2, borderaxespad=0)

        methods = report["points"]["R20_to_R50"]["methods"]
        keys = [
            ("random", lang("等额随机", "Random")),
            ("chars", lang("题干字符数", "Prompt length")),
            ("question_budget", lang("原题干规则", "Original rule")),
            ("multi_copy", lang("多项关键词", "List keywords")),
            ("lr_early", lang("浅层语义", "Early state")),
            ("lr_text", lang("纯题干语义", "Text only")),
            ("lr_early_dir", lang("浅层加目录", "Early + directory")),
            ("oracle", lang("事后最优", "Hindsight"))]
        for x, label, align in ((-.684, lang("分配依据", "Policy"), "left"),
                                (-.135, lang("答对 / 80", "Out of 80"), "center"),
                                (.5, lang("正确率差值（百分点）", "Accuracy gap (percentage points)"), "center")):
            right.text(x, 1.048, label, transform=right.transAxes, color=sub, ha=align, size=10)
        right.set_ylim(-.5, len(keys)-.5)
        right.set_yticks([])
        right.grid(axis="x", color=line)
        right.axvline(0, color="#788B9A", lw=1.3)
        right.margins(x=.075)
        right.xaxis.set_major_locator(MaxNLocator(6))
        coords = right.get_yaxis_transform()
        for i, (key, name) in enumerate(keys):
            level = len(keys)-1-i
            primary = key == "lr_early"
            color = teal if primary else (rust if key == "multi_copy" else sub)
            weight = "bold" if primary else "normal"
            m = methods[key]
            right.text(-.684, level, name, transform=coords, va="center", weight=weight, color=color)
            right.text(-.135, level, f"{m['correct']:g}", transform=coords, va="center",
                       ha="center", weight=weight, color=ink)
            if key == "random":
                right.plot(0, level, marker="o", color=sub, markerfacecolor="white", ms=7)
                value = lang("基准", "Ref.")
            else:
                contrast = m["vs_random"]
                lo, hi = contrast["ci_pp"]
                delta = contrast["delta_pp"]
                right.plot([lo, hi], [level]*2, lw=1.8, marker="|", ms=7, color=color)
                right.plot(delta, level, marker="D" if key == "oracle" else "o", color=color,
                           markeredgecolor="white", markeredgewidth=1., ms=8.7 if primary else 7.5)
                value = f"{delta:+.1f}" if abs(delta) >= .05 else "0.0"
            right.text(1.04, level, value, transform=coords, va="center", color=color, weight=weight)
        right.set_xlabel(lang("相对等额随机分配", "Difference from random assignment"), labelpad=10)
        fig.text(.045, .059, lang(
            "全页回填从主机调入全部非锚点页，Full 全量常驻显存。右图离线重放同一批回答，平局按两种分配的均值计分。"
            "区间按表格格式分层，以整张表为单位配对重采样 5,000 次。",
            "All pages reloads non-anchor pages. Full stays resident. Offline replay averages tied allocations. "
            "Intervals use 5,000 paired draws of whole tables within format."), color=sub, size=9.6)
        path = Path(out)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, format="png")
