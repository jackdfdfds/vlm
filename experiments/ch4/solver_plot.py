"""Figures 4-4 and 4-5. Only read the two public, aggregate solver reports."""
import hashlib
import json
from pathlib import Path

from matplotlib import font_manager, rc_context
from matplotlib.ticker import NullLocator

from experiments.ch4.solver_diagrams import (
    BLUE, GREY, INK, MINT, PALE, RUST, SUB, TEAL, label, line, page, rect,
)

SIZES = (5, 10, 20, 30, 50, 64, 100)
METHODS = {
    "B1": ("字典", SUB, "s"), "B2": ("NumPy", BLUE, "^"),
    "B3": ("滚动数组", "#825890", "v"), "B4": ("Numba", TEAL, "o"),
    "A4": ("位槽", RUST, "D"), "B5": ("收益贪心", INK, ""),
    "B6": ("收益/页", INK, ""), "B7": ("拉格朗日", INK, ""),
}


def read(path):
    d = json.loads(path.read_bytes())
    stamp = d.pop("fingerprint")
    encoded = json.dumps(d, sort_keys=True, allow_nan=False).encode()
    if hashlib.sha256(encoded).hexdigest() != stamp:
        raise ValueError(f"Changed report {path.name}")
    return d, stamp


def panel(fig, left, top, width, height, scale):
    ax = fig.add_axes((left/1200, 1-(top+height)/scale, width/1200, height/scale))
    ax.spines[:].set_visible(False)
    ax.tick_params(axis="both", length=0, colors=SUB, labelsize=10, pad=6)
    ax.set_axisbelow(True)
    return ax


def log_axis(ax, ticks):
    ax.set_yscale("log")
    ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
    ax.yaxis.set_minor_locator(NullLocator())
    ax.grid(axis="y", color=PALE, lw=.85)


def comparison(p):
    fig, base = page(4, "精确求解器的批次耗时与近似方法的最优性差距", 850)
    label(base, 45, 121, "单批耗时中位数（毫秒，对数轴）", 12, SUB)
    for i, (key, (name, col, marker)) in enumerate(list(METHODS.items())[:5]):
        x = 431+i*148
        base.plot([x, x+26], [121, 121], lw=1.9, color=col)
        base.plot(x+13, 121, marker, ms=6, color=col)
        label(base, x+34, 121, f"{key} {name}", 10.7, col, True)
    for left, budget in ((45, 20), (620, 30)):
        label(base, left, 169, f"{budget}% 严格等额", 13, INK, True)
        ax = panel(fig, left+53, 196, 462, 204, 850)
        log_axis(ax, [.01, .1, 1, 10, 100])
        for key, (_, col, marker) in list(METHODS.items())[:5]:
            ys = [p[f"dev-{size}-{budget}"]["methods"][key]["p50_ms"] for size in SIZES]
            ax.plot(range(len(SIZES)), ys, marker=marker, color=col, lw=1.85, ms=5)
        ax.set_ylim(.008, 115)
        ax.set_xticks(range(len(SIZES)), SIZES)
        ax.set_xlabel("目标批大小（请求数）", fontsize=10.5, labelpad=7, color=SUB)
    label(base, 45, 479, "约 20 个请求 · 20% 等额", 13, INK, True)
    label(base, 1155, 479, "精确方法与近似方法均含路径恢复，近似方法含页数修复", 11, SUB, align="right")
    rows = [("方法", None), ("P50（毫秒）", "p50_ms"), ("P95（毫秒）", "p95_ms"),
            ("目标最优批率", "batch_optimal"), ("逐题选档一致率", "lane_agreement"),
            ("实际答对率", "accuracy")]
    for j, (name, field) in enumerate(rows):
        y = 527+36*j
        if not j:
            rect(base, 45, y-19, 1110, 38, GREY)
        label(base, 58, y, name, 11, INK, not j)
        for i, (key, (method, col, _)) in enumerate(METHODS.items()):
            x = 252+119*i
            if not j:
                s = f"{key} {method}"
            else:
                value = p["dev-20-20"]["methods"][key][field]
                s = f"{value:.3f}" if j < 3 else f"{100*value:.2f}%"
            label(base, x, y, s, 10.5, col if not j or key in ("B4", "A4") else INK,
                  not j, "center")
    line(base, (45, 739), (1155, 739))
    label(base, 45, 772, "原开发集 300 题按整图重排 10 次。批大小可偏移一个请求，64 组包含短尾批。目标批大小 5 时位槽回退至字典。", 11, SUB)
    label(base, 45, 809, "单线程预热后交替实测。目标最优批率按预测效用计算，逐题选档与字典解比较。耗时不含预测、首次编译及 GPU 执行。", 11, SUB)
    return fig


def ablation(p, probes):
    fig, base = page(5, "压缩费用坐标与延迟恢复并列解的作用", 730)
    label(base, 45, 130, "开发集 · 约 20 个请求", 14, INK, True)
    label(base, 625, 130, "合成压力 · 100 个请求", 14, INK, True)
    label(base, 45, 166, "中位耗时（毫秒）", 11, SUB)
    for i, (b, colour) in enumerate(((20, BLUE), (30, TEAL))):
        x = 370+i*95
        rect(base, x, 159, 15, 15, colour)
        label(base, x+23, 166, f"{b}%", 11, colour, True)
    ax = panel(fig, 198, 198, 380, 260, 730)
    keys = ["B1", "A1", "A2", "A3", "A4"]
    for budget, shift, colour in ((20, -.18, BLUE), (30, .18, TEAL)):
        ys = [p[f"dev-20-{budget}"]["methods"][k]["p50_ms"] for k in keys]
        bars = ax.barh([i+shift for i in range(5)], ys, .31, color=colour)
        ax.bar_label(bars, fmt="%.3f", padding=5, fontsize=9.5, color=INK)
    ax.set_yticks(range(5), ("A0/B1  字典", "A1  压缩字典", "A2  绝对费用位槽", "A3  压缩位槽", "A4  再延迟恢复"))
    ax.invert_yaxis()
    ax.grid(axis="x", color=PALE)
    ax.set_xlim(0, 4.35)
    label(base, 625, 166, "中位耗时（毫秒，对数轴） · 20% 等额", 11, SUB)
    ax = panel(fig, 681, 205, 445, 218, 730)
    log_axis(ax, [.5, 1, 5, 10, 50, 100])
    tokens = (512, 768, 1024, 1536)
    for i, (k, col, name, marker) in enumerate((("A4", RUST, "默认位槽", "D"),
                                                 ("forced", BLUE, "强制位槽", "^"),
                                                 ("B4", TEAL, "Numba", "o"))):
        ys = [probes[f"100-{x}"]["p50_ms"][k] for x in tokens]
        ax.plot(range(4), ys, lw=1.9, marker=marker, color=col)
        x = 677+155*i
        base.plot(x, 495, marker, ms=6, color=col)
        label(base, x+14, 495, name, 11, col, True)
    ax.axvline(1.5, color=SUB, lw=1, ls="--")
    ax.text(2.05, 27, "触发字典回退", color=RUST, fontsize=10.5)
    ax.set_xticks(range(4), tokens)
    ax.set_ylim(.45, 210)
    ax.set_xlabel("视觉词元数中心值", fontsize=10.5, color=SUB, labelpad=6)
    rect(base, 45, 535, 1110, 80, MINT)
    ms = {k: v["p50_ms"] for k, v in p["dev-20-20"]["methods"].items()}
    label(base, 64, 575, "20% 等额", 13, TEAL, True)
    for i, (name, a, b) in enumerate((("压缩费用轴", "A2", "A3"), ("延迟恢复", "A3", "A4"),
                                      ("相对字典", "B1", "A4"))):
        x = 223+310*i
        label(base, x, 575, f"{name}   {a} / {b}", 11, INK)
        label(base, x+181, 575, f"{ms[a]/ms[b]:.2f} 倍", 14, TEAL, True)
    label(base, 45, 650, "A2 与 A3 在前向转移时维护并列次序，A4 在回溯时按需恢复。三者逐请求选档均与 A0 一致。", 11, SUB)
    label(base, 45, 688, "右图每点 5 个合成批，强制位槽仅作事后边界诊断。默认位槽在历史估计超过 8,388,608 位时回退，未重新调整阈值。", 11, SUB)
    return fig


def plot(folder):
    main, seal = read(folder/"solver_study.json")
    extra, _ = read(folder/"solver_boundary.json")
    if (extra["protocol"]["study"] != seal or main["protocol"]["mode"] != "full"
            or tuple(main["protocol"]["sizes"]) != SIZES):
        raise ValueError("Different benchmark protocol")
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in ("Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC",
                             "Source Han Sans SC", "SimHei") if f in fonts), None)
    if not font:
        raise RuntimeError("A CJK font is required")
    with rc_context({"font.family": font, "text.color": INK}):
        comparison(main["panels"]).savefig(folder/"solver_comparison.png", dpi=200)
        ablation(main["panels"], extra["panels"]).savefig(folder/"solver_ablation.png", dpi=200)


if __name__ == "__main__":
    plot(Path("outputs/ch4_probe"))
