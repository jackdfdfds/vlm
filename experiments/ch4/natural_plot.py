"""Plot fixed-tier response and offline resource-matched results, without raw answers."""
import json
from pathlib import Path

import numpy as np


def plot(folder):
    from matplotlib import font_manager, rc_context
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.figure import Figure

    report = json.loads((folder/"natural_train_01.json").read_bytes())
    policy = json.loads((folder/"natural_policy_01.json").read_bytes())
    if report["evidence"]["train-01"]["runs_sha256"] != policy["evidence"]["runs"]:
        raise ValueError("Mismatched runs")
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next((s for s in ("Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC",
                             "Source Han Sans SC", "SimHei") if s in fonts), None)

    def tr(zh, en):
        return zh if font else en

    ink, sub, teal, red = "#122E42", "#425E70", "#006E65", "#B34B20"
    with rc_context({"font.family": font or "DejaVu Sans", "font.size": 11, "text.color": ink,
                     "xtick.color": sub, "ytick.color": ink, "axes.unicode_minus": False}):
        fig = Figure(figsize=(15.6, 7.5), dpi=120, facecolor="white")
        FigureCanvasAgg(fig)
        fig.text(.045, .91, tr("自然问答中的视觉召回预算", "Visual recall budgets on natural questions"),
                 fontsize=21, weight="bold")
        fig.text(.045, .855, "Qwen2.5-VL-7B-Instruct    /    NVIDIA L4    /    " + tr(
            "首批训练样本 · 60 张图 · 100 道题 · 700 次问答", "First training shard · 60 images · 100 questions · 700 answers"),
            color=sub)
        for x, title, line in (
            (.045, tr("固定档位的严格正确率", "Strict accuracy by tier"),
             tr("每个来源 20 题，单元格为百分比。", "20 questions per source. Values in percent.")),
            (.55, tr("相同资源下能否多答对几题？", "Can reallocation improve accuracy?"),
             tr("相对固定 20% 的正确率差值及配对 95% 区间（百分点）",
                "Gap vs fixed 20% with paired 95% interval (pp)"))):
            fig.text(x, .769, title, weight="bold", fontsize=14)
            fig.text(x, .72, line, color=sub, fontsize=10.5)
        left = fig.add_axes([.118, .235, .392, .429])
        right = fig.add_axes([.70, .235, .247, .429])
        for ax in (left, right):
            ax.tick_params(length=0, pad=7)
            for spine in ax.spines.values():
                spine.set_visible(False)
        datasets = ["VQAv2", "ChartQA", "TextVQA", "DocVQA", "TabMWP"]
        rows = [report["by_source"][ds] for ds in datasets]+[report["overall"]]
        z = [[100*r["fixed"][label]["accuracy"] for label in report["protocol"]["labels"]] for r in rows]
        cmap = LinearSegmentedColormap.from_list("correct", ["#F2F3F6", "#A9DAD6", "#007568", "#004841"])
        left.imshow(z, vmin=0, vmax=100, aspect="auto", cmap=cmap)
        left.set_xticks(range(7), ["8.3%", "20%", "30%", "50%", "75%", tr("全页", "All"), tr("常驻", "Full")])
        left.set_yticks(range(6), datasets+[tr("合计", "All")])
        left.axhline(4.5, color="white", lw=3)
        for i, row in enumerate(z):
            for j, value in enumerate(row):
                left.text(j, i, f"{value:.0f}", va="center", ha="center", color="white" if value >= 56 else ink,
                          weight="bold" if i == 5 else "normal")
        methods = policy["R20"]["methods"]
        keys = ["random", "adapted_rule", "lr_length", "lr_text", "lr_early", "lr_directory", "lr_early_dir", "oracle"]
        names = (["等额随机", "题干规则", "仅图长", "纯题干语义", "浅层语义", "仅目录", "浅层加目录", "事后最优"]
                 if font else ["Random", "Rule", "Image length", "Text", "Early state", "Directory", "Fusion", "Oracle"])
        right.axvline(0, color="#93A8AE", linestyle="--")
        right.set_ylim(7.6, -.6)
        right.set_yticks(range(len(names)), names)
        right.set_axisbelow(True)
        right.grid(axis="x", color="#E3E9ED")
        for i, k in enumerate(keys):
            comp = methods[k]["comparisons"]["fixed"]
            color = red if comp["delta_pp"] < 0 else teal
            right.plot(comp["ci_pp"], (i, i), color=color, lw=2.8, solid_capstyle="round")
            right.plot(comp["delta_pp"], i, "o", color=color, ms=7)
            right.text(1.03, i, f'{comp["delta_pp"]:+.1f}', va="center", color=color,
                       transform=right.get_yaxis_transform())
        fig.text(.045, .109, tr(
            "全页为卸载后全部回填，常驻为 Full KV。右图只用 8.3% 至 50% 四档，逐批固定总页数，限制最大页数及视觉驻留。",
            "All = reload all pages. Full = resident. Right panel uses tiers up to 50% and matches batch pages with caps on peak pages and visual memory."), color=sub, size=10)
        fig.text(.045, .065, tr(
            "旧 300 题训练的预测器在此离线回放。按来源分层、以图为单位重采样，区间以已锁定的分配为条件。事后最优使用已知得分。",
            "Offline transfer from 300 earlier training questions. Image bootstrap within source, conditional on allocation. The oracle uses observed scores."), color=sub, size=10)
        fig.savefig(folder/"natural_train_01.png")


if __name__ == "__main__":
    plot(Path("outputs/ch4_probe"))
