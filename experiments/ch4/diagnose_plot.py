"""Render one development-only cost and directory diagnostic from aggregate data."""
import json
from math import isclose
from pathlib import Path

from matplotlib import font_manager, rc_context
from matplotlib.patches import Patch

from experiments.ch4.core_plot import BLUE, INK, SUB, TEAL, axes, canvas, legend, line, text


RULES = {
    "P2": "P2   目标等页",
    "P3": "P3   按图长平方根",
    "P4": "P4   按图长对数",
    "P5": "P5   每升一档等收益",
    "P6": "P6   无特征先验",
    "P7": "P7   仅图长",
    "P8": "P8   11 维目录",
    "D4": "         目录全局置换",
    "conditional": "         目录分层置换",
    "P9": "P9   事后最优上界",
}
SCENES = (("S1", "五类混合", 300), ("S6", "去除 TabMWP 后重新组批", 240))
SOURCES = ("VQAv2", "ChartQA", "TextVQA", "DocVQA", "TabMWP")
COLORS = {"P6": BLUE, "P8": TEAL}


def validate(panels):
    for scene, _, n in SCENES:
        panel = panels[scene]["20"]
        methods = panel["methods"]
        fixed = methods["P1"]
        for key in ("P1", *RULES):
            m = methods[key]
            sources = m["sources"]
            if (m["n"] != n or set(sources) != set(SOURCES[:n//60])
                    or any(t["n"] != 60 for t in sources.values())
                    or not isclose(m["mean_k"], fixed["mean_k"])
                    or not isclose(m["mean_refill_mib"], fixed["mean_refill_mib"])
                    or m["peak_k"] > fixed["peak_k"] or m["peak_kv_mib"] > fixed["peak_kv_mib"]
                    or abs(sum(t["transfer_k"] for t in sources.values())) > 1e-7
                    or not isclose(m["correct"]-fixed["correct"], m["delta_correct"], abs_tol=1e-7)
                    or not isclose(sum(t["delta_correct"] for t in sources.values()),
                                   m["delta_correct"], abs_tol=1e-7)):
                raise ValueError(f"Unmatched costs, population or gains for {scene}/{key}")
        diff = panel["comparisons"]["P8-P6"]
        if not isclose(diff["delta_pp"], 100*(methods["P8"]["correct"]-methods["P6"]["correct"])/n):
            raise ValueError("Paired difference disagrees with totals")


def number(x):
    return f"{x:+.1f}" if abs(x) >= .05 else "0.0"


def bars(fig, x, y, w, h, limits, ticks):
    ax = axes(fig, [x, y, w, h])
    ax.set_yticks([])
    ax.set_xticks(ticks)
    ax.set_xlim(limits)
    ax.axvline(0, color=SUB, lw=.85)
    return ax


def gains(fig, panel, x, title):
    methods = panel["methods"]
    ref = methods["P1"]
    text(fig, x, .812, title, 14, bold=True)
    text(fig, x+.436, .812, f"固定 20% 答对 {ref['correct']:.0f} / {ref['n']} 题", 11, SUB, "right")
    text(fig, x, .772, "分配规则", color=SUB)
    text(fig, x+.156, .772, "相对固定档的正确率变化（百分点）", color=SUB)
    text(fig, x+.436, .772, "净增题数", color=SUB, align="right")
    ax = bars(fig, x+.136, .463, .246, .29, (-1.2, 10.7), range(0, 11, 2))
    ax.set_ylim(len(RULES)-.5, -.5)
    for j, (key, label) in enumerate(RULES.items()):
        m = methods[key]
        gain = 100*m["delta_correct"]/m["n"]
        color = COLORS.get(key, SUB)
        y = .753-(j+.5)*.29/len(RULES)
        text(fig, x, y, label, 10.8, color, bold=key in COLORS)
        ax.barh(j, gain, height=.52, color=COLORS.get(key, "#A5B8C5"))
        ax.text(max(gain, 0)+.12, j, f"{gain:+.2f}", color=color, va="center", size=10)
        text(fig, x+.436, y, number(m["delta_correct"]), 11, color, "right", key in COLORS)
    comp = panel["comparisons"]["P8-P6"]
    lo, hi = comp["batch_ci"]
    text(fig, x, .403, f"P8 比 P6 多答对 {comp['correct']:.1f} 题"
         f"     {comp['delta_pp']:+.2f} 个百分点，按批 95% 区间 [{lo:.2f}, {hi:.2f}]", 10.7)


def sources(fig, methods, x):
    for i, (label, field, limits, ticks) in enumerate((
        ("净收放页数（负数为释放）", "transfer_k", (-1530, 1100), [-1000, -500, 0, 500]),
        ("净答对题数", "delta_correct", (-8, 19.5), [-5, 0, 5, 10, 15]),
    )):
        left = x+.068+.196*i
        text(fig, left+.086, .303, label, 10.8, SUB, "center")
        ax = bars(fig, left, .119, .172, .164, limits, ticks)
        ax.set_ylim(4.5, -.5)
        for j, name in enumerate(SOURCES):
            if name not in methods["P6"]["sources"]:
                continue
            if not i:
                text(fig, x, .283-(j+.5)*.164/5, name, 10.5)
            for key, off in (("P6", -.183), ("P8", .183)):
                v = methods[key]["sources"][name][field]
                ax.barh(j+off, v, height=.29, color=COLORS[key])
                ax.annotate(number(v), (v, j+off), xytext=(3 if v >= 0 else -3, 0),
                            textcoords="offset points", color=COLORS[key], size=9.3,
                            ha="left" if v >= 0 else "right", va="center")


def plot(folder):
    data = json.loads((folder/"diagnose_cost.json").read_bytes())
    validate(data["panels"])
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in ("Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC",
                             "Source Han Sans SC", "SimHei") if f in fonts), None)
    if not font:
        raise RuntimeError("A CJK font is required")
    with rc_context({"font.family": font, "text.color": INK, "xtick.color": SUB,
                     "axes.unicode_minus": False}):
        fig = canvas("相同页数下，目录预测比统一先验多答对多少题？",
                     f"开发集探索    /    每批约 20 题，{len(data['protocol']['seeds'])} 次整图重排取均值"
                     "    /    与固定 20% 逐批等页，单题页数与视觉 KV 驻留上限一致", 12)
        for (scene, title, _), x in zip(SCENES, (.04, .524)):
            panel = data["panels"][scene]["20"]
            gains(fig, panel, x, title)
            sources(fig, panel["methods"], x)
        line(fig, .04, .96, .375)
        text(fig, .04, .343, "各来源相对固定档的变化", 14, bold=True)
        text(fig, .252, .343, "左右两列对应上方场景，每个来源 60 题", 10.5, SUB)
        legend(fig, [Patch(fc=BLUE, label="P6  共享训练集各档正确率先验"),
                     Patch(fc=TEAL, label="P8  每题用目录预测各档正确率")], .744, .343)
        line(fig, .04, .96, .08)
        text(fig, .04, .055, "P6 和 P8 均按真实页成本分配。P6 不使用个体特征，仍可利用请求之间的成本差异。"
             "分层置换只在来源相同、图长相近的请求间打乱目录。", 10.7, SUB)
        text(fig, .04, .026, "各场景内使用同一组请求，只有四个实测档位可选。两组按批配对区间均覆盖零，"
             "现有结果不足以确认目录的独立增益。", 10.7, SUB)
        fig.savefig(folder/"diagnose_mechanism.png")


if __name__ == "__main__":
    plot(Path("outputs/ch4_probe"))
