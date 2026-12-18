"""Paired Chapter 4 figures. Read only the two public, aggregate risk reports."""
import json
from pathlib import Path

from matplotlib import font_manager, rc_context
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

from experiments.ch4.core_plot import (
    BLUE, INK, PALE, PURPLE, RUST, SUB, TEAL, axes, canvas, legend, line, shade, signed, text,
)


COHORTS = ("开发集", "新验证集")
SCENES = {"S1-20": "混合   20%", "S1-30": "混合   30%", "S6-20": "去表   20%", "S6-30": "去表   30%"}
SOURCES = ("VQAv2", "ChartQA", "TextVQA", "DocVQA", "TabMWP")
METHODS = {
    "fixed": "固定 20%", "F0": "无特征先验", "length": "仅图长", "M1": "共享目录",
    "semantic": "浅层语义", "TQRA": "离散适配", "logK": "对数页数", "WEIGHT": "加权保底",
    "GUARD": "主色保底", "PriorGuard": "先验保底", "Pair": "成对净收益", "Risk": "加权损失",
    "Local": "局部估计", "Cap": "降档门控", "Query": "加入语义",
    "RiskPrior": "风险先验", "RiskGeo": "图长与版式", "RiskDir": "仅目录风险",
    "AccJoint": "联合正确率", "oracle": "事后上界",
}
REFS = {"fixed": "固定档", "F0": "无特征先验"}
METRICS = {"accuracy": "正确率差", "utility": "效用差"}


def paired(reports, index, scene, ref, metric):
    raw = reports[index]["panels"][scene]["contrasts"][ref][metric]
    primary = index == 1 and scene == "S1-20" and metric == "utility"
    suffix = "975" if primary else "95"
    return dict(estimate=raw["estimate"], image=raw["image"+suffix],
                batch=raw["batch"+suffix], primary=primary)


def validate(reports):
    if len(reports) != 2 or len({r["selected"] for r in reports}) != 1:
        raise ValueError("Both reports must use one frozen policy")
    selected = reports[0]["selected"]
    if selected not in METHODS or selected == "oracle":
        raise ValueError("Unexpected selected policy")
    for index, report in enumerate(reports):
        for scene in SCENES:
            panel = report["panels"][scene]
            methods = panel["methods"]
            count = 300 if scene.startswith("S1") else 240
            base = methods["fixed"]["correct"]
            for name in METHODS:
                m = methods[name]
                if (not 0 <= m["accuracy"] <= 1 or not 0 <= m["harmed"] <= base
                        or not 0 <= m["rescued"] <= count-base
                        or not np.isclose(m["accuracy"]*count, m["correct"])
                        or not np.isclose(m["correct"]-m["harmed"], m["utility"])
                        or not np.isclose(base+m["rescued"]-m["harmed"], m["correct"])):
                    raise ValueError(f"Inconsistent outcome totals for {scene}/{name}")
            m = methods[selected]
            rows = m["sources"]
            if (set(rows) != set(SOURCES[:count//60])
                    or not np.isclose(sum(u["pages_delta"] for u in rows.values()), 0, atol=1e-6)
                    or any(not np.isclose(u["net"], u["rescued"]-u["harmed"]) for u in rows.values())
                    or any(not np.isclose(sum(u[k] for u in rows.values()), m[k])
                           for k in ("correct", "rescued", "harmed"))):
                raise ValueError(f"Inconsistent source totals for {scene}")
            for ref in REFS:
                for metric in METRICS:
                    c = paired(reports, index, scene, ref, metric)
                    diff = (m[metric]-methods[ref][metric])*100/(count if metric == "utility" else 1)
                    if not np.isclose(c["estimate"], diff):
                        raise ValueError("Wrong paired contrast or unit")
                    for interval in ("image", "batch"):
                        lo, hi = c[interval]
                        if not np.isfinite([lo, hi]).all() or lo > hi:
                            raise ValueError("Invalid percentile interval")
    return selected


def scale(values, padding=.1):
    lo, hi = min(0., min(values)), max(0., max(values))
    pad = max(.5, padding*(hi-lo))
    return lo-pad, hi+pad


def axis(fig, x, width, top, height, n, limits):
    ax = axes(fig, [x, top-height, width, height])
    ax.patch.set_alpha(0)
    ax.set_yticks([])
    ax.set_ylim(n-.5, -.5)
    ax.set_xlim(limits)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.axvline(0, color=SUB, lw=1)
    return ax


def key(label, color, marker):
    return Line2D([], [], color=color, marker=marker, label=label, lw=1.5, markersize=6)


def count_delta(value):
    return f"{value:+.1f}" if abs(value) >= .05 else "0.0"


def tradeoff(reports, selected):
    fig = canvas("相同召回页数下的正确率与答对转错风险",
                 "五类混合，固定 20% 为参照    /    每组 300 题，按整图重排 10 次取均值"
                 "    /    同批总页数相等，单题页数和视觉 KV 驻留上限一致", 10.5)
    top, height = .704, .515
    step = height/len(METHODS)
    rows = [r["panels"]["S1-20"]["methods"] for r in reports]
    limits = scale([(m[field]-group["fixed"]["correct"])/3 for group in rows
                    for m in group.values() for field in ("correct", "utility")])
    text(fig, .04, .806, f"开发集入选策略    {selected}", 13, TEAL, bold=True)
    legend(fig, [key("正确率变化", BLUE, "o"), key("效用变化", RUST, "D")], .802, .806)
    text(fig, .04, .735, "方法", 10.8, SUB)
    for i, (name, label) in enumerate(METHODS.items()):
        y = top-(i+.5)*step
        if name == selected:
            shade(fig, .032, y-step/2, .936, step, "#E2F4EF")
        elif name in ("GUARD", "RiskPrior", "oracle"):
            line(fig, .04, .96, y+step/2)
        text(fig, .04, y, name, 10.4, TEAL if name == selected else INK, bold=name == selected)
        text(fig, .113, y, label, 10.4, SUB)
    for x, title, group in zip((.21, .608), COHORTS, rows, strict=True):
        text(fig, x, .775, title, 13, bold=True)
        text(fig, x+.097, .735, "相对固定档的变化（百分点）", 10.5, SUB, "center")
        for dx, label in ((.231, "正确率"), (.286, "受损题数"), (.346, "效用差")):
            text(fig, x+dx, .735, label, 10.4, SUB, "center")
        ax = axis(fig, x, .194, top, height, len(METHODS), limits)
        for i, name in enumerate(METHODS):
            m = group[name]
            acc = (m["correct"]-group["fixed"]["correct"])/3
            value = (m["utility"]-group["fixed"]["correct"])/3
            ax.plot([value, acc], [i, i], lw=2, color="#869CAC")
            ax.plot(acc, i, "o", ms=7.3, color=BLUE)
            ax.plot(value, i, "D", ms=4.8, color=RUST, mec="white", mew=.5)
            y = top-(i+.5)*step
            for dx, val in ((.231, f'{m["accuracy"]:.2%}'), (.286, f'{m["harmed"]:.1f}'),
                            (.346, signed(value))):
                text(fig, x+dx, y, val, 10.3, TEAL if name == selected else INK, "center", name == selected)
    line(fig, .04, .96, .129)
    text(fig, .04, .088, "受损题指固定档答对、重新分配后答错的请求，包含加档和降档。"
         "效用等于正确率减去受损题占比，两点间距即受损题占比。", 10.7, SUB)
    text(fig, .04, .044, "效用扣分权重为 1，反映预设研究偏好。事后上界使用真实答案，仅用于衡量正确率空间。"
         "开发集用于选择策略，新验证集沿用同一策略。", 10.7, SUB)
    return fig


def sources(reports, selected):
    fig = canvas(f"{selected} 的跨任务页数调剂与答题变化",
                 "上图比较五类混合 20% 下各来源相对固定档的变化，每类 60 题"
                 "    /    下图对比原混合批次与去除 TabMWP 后重新组批的结果", 11.5)
    rows = [r["panels"]["S1-20"]["methods"][selected]["sources"] for r in reports]
    units = [m for group in rows for m in group.values()]
    pages = scale([m["pages_delta"] for m in units])
    counts = scale([v for m in units for v in (-m["harmed"], m["rescued"])])
    top, height = .73, .178
    for j, name in enumerate(SOURCES):
        text(fig, .04, top-(j+.5)*height/5, name, 11)
    for x, title, group in zip((.135, .57), COHORTS, rows, strict=True):
        text(fig, x, .81, title, 13, bold=True)
        for dx, label in ((.07, "页数调剂"), (.164, "净调入页数"), (.273, "答对转错   /   答错转对"), (.38, "净增题数")):
            text(fig, x+dx, .76, label, 10.4, SUB, "center")
        pg = axis(fig, x, .136, top, height, 5, pages)
        hit = axis(fig, x+.207, .132, top, height, 5, counts)
        for i, name in enumerate(SOURCES):
            m = group[name]
            y = top-(i+.5)*height/5
            pg.barh(i, m["pages_delta"], height=.46, color=BLUE)
            hit.barh(i, -m["harmed"], height=.46, color=RUST)
            hit.barh(i, m["rescued"], height=.46, color=TEAL)
            text(fig, x+.164, y, count_delta(m["pages_delta"]), 10.3, BLUE, "center")
            text(fig, x+.38, y, count_delta(m["net"]), 11, INK, "center", True)
    text(fig, .04, .49, "蓝色负值表示释放页数。棕色向左表示受损题数，绿色向右表示挽回题数，净增题数为两者之差。", 10.5, SUB)
    line(fig, .04, .96, .462)
    text(fig, .04, .428, "相对两种基准的配对差异（百分点）", 13, bold=True)
    legend(fig, [key("按图重采样", BLUE, "o"), key("按批重采样", PURPLE, "s")], .795, .428)
    top, height = .36, .22
    pairs = [(scene, ref) for ref in REFS for scene in SCENES]
    comparisons = {(index, metric): [paired(reports, index, scene, ref, metric) for scene, ref in pairs]
                   for index in range(2) for metric in METRICS}
    limits = scale([v for group in comparisons.values() for c in group
                    for v in [c["estimate"], *c["image"], *c["batch"]]])
    for i, (scene, ref) in enumerate(pairs):
        y = top-(i+.5)*height/len(pairs)
        if i == 4:
            line(fig, .04, .96, y+height/16)
        if i%4 == 0:
            text(fig, .04, y, REFS[ref], 10.5, bold=True)
        text(fig, .11, y, SCENES[scene], 10.2, SUB)
    text(fig, .04, .392, "基准", 10.5, SUB)
    text(fig, .11, .392, "请求与预算", 10.5, SUB)
    for index, (left, title) in enumerate(zip((.2, .592), COHORTS, strict=True)):
        for a, (metric, label) in enumerate(METRICS.items()):
            x = left+.196*a
            text(fig, x+.078, .392, title+"   "+label, 10.7, INK, "center", True)
            ax = axis(fig, x, .135, top, height, len(pairs), limits)
            for i, c in enumerate(comparisons[index, metric]):
                y = top-(i+.5)*height/8
                if c["primary"]:
                    shade(fig, x-.005, y-height/16, .182, height/8, "#E2F4EF")
                for dy, interval, color, marker in ((-.14, "image", BLUE, "o"), (.14, "batch", PURPLE, "s")):
                    ax.plot(c[interval], [i+dy]*2, color=color, lw=1.5)
                    ax.plot(c["estimate"], i+dy, marker, ms=4, color=color)
                text(fig, x+.157, y, signed(c["estimate"]), 10, INK, "center", c["primary"])
    line(fig, .04, .96, .093)
    text(fig, .04, .064, "混合组 300 题，去表组 240 题。下图为入选策略减去相应基准，效用为正确率减去相对同预算固定档的受损题占比。", 10.5, SUB)
    text(fig, .04, .031, "配对 Bootstrap 区间按图分层或在每次重排内按批重采样。浅绿底两项主比较使用 Bonferroni 校正后的 97.5% 区间，其余为描述性 95% 区间。", 10.5, SUB)
    return fig


def plot(folder):
    paths = [folder/f"risk_{name}.json" for name in ("dev", "fresh")]
    if not all(p.is_file() for p in paths):
        raise FileNotFoundError("Both risk_dev.json and risk_fresh.json are required")
    reports = [json.loads(p.read_bytes()) for p in paths]
    selected = validate(reports)
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in ("Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC",
                             "Source Han Sans SC", "SimHei") if f in fonts), None)
    if not font:
        raise RuntimeError("A CJK font is required")
    with rc_context({"font.family": font, "text.color": INK, "xtick.color": SUB, "axes.unicode_minus": False}):
        for render in (tradeoff, sources):
            fig = render(reports, selected)
            fig.savefig(folder/f"risk_{render.__name__}.png", dpi=200)


if __name__ == "__main__":
    plot(Path("outputs/ch4_probe"))
