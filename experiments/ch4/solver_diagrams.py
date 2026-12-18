"""Draw Chapter 4 diagrams 4-1 to 4-3. No datasets or reports are opened.

Run from the project root with python -m experiments.ch4.solver_diagrams.
"""
from pathlib import Path

from matplotlib import font_manager, rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch, Rectangle

from experiments.ch4.directory_plot import BLUE, INK, PALE, RUST, SUB, TEAL


MINT, SKY, PEACH, GREY = "#E4F4F0", "#EEF3FC", "#FFF0E6", "#F2F6F8"
EDGE = "#A4B8C4"


def label(ax, x, y, s, size=12, colour=INK, bold=False, align="left"):
    ax.text(x, y, s, ha=align, va="center", fontsize=size, color=colour,
            weight="bold" if bold else "normal", linespacing=1.5)


def rect(ax, x, y, width, height, fill, stroke="none"):
    ax.add_patch(Rectangle((x, y), width, height, fc=fill, ec=stroke, lw=.9))


def line(ax, start, end, colour=PALE, width=1, dashed=False):
    ax.plot(*zip(start, end), lw=width, color=colour, ls=(0, (4, 3)) if dashed else "-",
            solid_capstyle="butt", dash_capstyle="butt")


def arrow(ax, start, end, colour=SUB, dashed=False):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", color=colour, lw=1.25,
                                 mutation_scale=13, shrinkA=0, shrinkB=0,
                                 linestyle=(0, (4, 3)) if dashed else "-"))


def page(number, title, height):
    fig = Figure(figsize=(12, height/100), facecolor="white")
    FigureCanvasAgg(fig)
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 1200), ylim=(height, 0))
    ax.set_axis_off()
    label(ax, 45, 47, title, 21, bold=True)
    label(ax, 1155, 49, f"图 4-{number}", 13, SUB, align="right")
    line(ax, (45, 87), (1155, 87))
    return fig, ax


def stage(ax, x, title, lines, tone, tint):
    rect(ax, x, 171, 243, 149, tint)
    line(ax, (x, 171), (x+243, 171), tone, 2)
    label(ax, x+121.5, 205, title, 14, tone, True, "center")
    label(ax, x+121.5, 263, lines, 11.8, INK, align="center")


def framework():
    fig, ax = page(1, "异构视觉请求的预算分配与执行流程", 652)
    label(ax, 45, 127, "调度批", 15.5, TEAL, True)
    label(ax, 148, 128, r"$n$ 个请求共同分配视觉 KV 召回页数", 12, SUB)
    label(ax, 1155, 128, "E1–E4   离线已验证", 12, TEAL, True, "right")
    blocks = [
        ("收集请求", "图像与问题\n获取首个路由层组评分", BLUE, SKY),
        ("提取决策前特征", "共享目录的 11 维统计量\n图长对数与主色标记", BLUE, SKY),
        ("预测换档效用", "估计每档挽回与受损概率\n为每个请求生成四个分数", TEAL, MINT),
        ("联合选择召回档位", "精确求解多选择背包\n每个请求选一档", TEAL, MINT),
    ]
    for i, block in enumerate(blocks):
        x = 45+289*i
        stage(ax, x, *block)
        if i:
            arrow(ax, (x-39, 244), (x-7, 244))
    line(ax, (455, 320), (455, 363), BLUE, 1.2)
    line(ax, (455, 363), (543, 363), BLUE, 1.2)
    line(ax, (882, 363), (970, 363), BLUE, 1.2)
    arrow(ax, (970, 363), (970, 323), BLUE)
    label(ax, 713, 362, "各档页数成本、批总额与两项峰值约束", 11.6, BLUE, align="center")
    label(ax, 45, 355, "候选档位", 11.4, SUB, True)
    label(ax, 147, 355, "8.3%     20%     30%     50%", 11.8)
    line(ax, (45, 406), (1010, 406), EDGE, dashed=True)
    arrow(ax, (1105, 321), (1105, 481), SUB, dashed=True)
    label(ax, 1086, 406, "下发档位", 11, SUB, align="right")
    label(ax, 45, 448, "执行批", 15.5, RUST, True)
    label(ax, 148, 449, r"按设备容量拆分，允许逐题执行", 12, SUB)
    label(ax, 977, 449, "E5–E7   在线待测", 12, RUST, True, "right")
    execution = ("输出答案", "模型解码", "从主机回填视觉 KV", "共享目录 Top-K 选页", "按分配结果拆批")
    for i, title in enumerate(execution):
        x = 45+230*i
        rect(ax, x, 484, 190, 63, GREY, PALE)
        label(ax, x+95, 515, title, 11.8, INK, True, "center")
        if i:
            arrow(ax, (x-4, 515), (x-35, 515), SUB)
    line(ax, (45, 576), (1155, 576))
    label(ax, 45, 609, "资源约束", 11.3, SUB, True)
    label(ax, 147, 609, "批内总页数与固定参考档相等，单题召回页数和视觉 KV 驻留量均不超过参考批次的各自峰值。", 11.3, SUB)
    return fig


def risk():
    fig, ax = page(2, "相对固定档的双向换档效用", 645)
    label(ax, 45, 124, r"参考档 $j$ 取 20% 或 30%，候选档 $b$ 取 8.3%、20%、30% 或 50%。升档和降档都可能使答案由错转对或由对转错。", 12.2, SUB)
    label(ax, 45, 184, "训练时形成成对标签", 15, INK, True)
    label(ax, 648, 184, "分配前估计两类事件概率", 15, INK, True)
    line(ax, (597, 169), (597, 474))
    label(ax, 92, 242, "参考档", 11.5, SUB, align="center")
    for col, title in enumerate(("候选档答错", "候选档答对")):
        label(ax, 246+201*col, 242, title, 11.5, SUB, align="center")
    for row, title in enumerate(("答错", "答对")):
        label(ax, 92, 313+103*row, title, 12.5, INK, True, "center")
    cells = [("仍然答错", "0 → 0", SUB, GREY), ("挽回", "0 → 1", TEAL, MINT),
             ("受损", "1 → 0", RUST, PEACH), ("保持答对", "1 → 1", SUB, GREY)]
    for i, (title, transition, color, fill) in enumerate(cells):
        x, y = 148+201*(i % 2), 264+103*(i//2)
        rect(ax, x, y, 195, 97, fill)
        label(ax, x+98, y+32, title, 13, color, True, "center")
        label(ax, x+98, y+66, transition, 13, color, align="center")
    label(ax, 648, 236, "输入图长对数、主色标记与首组目录的 11 维统计量。", 11.8, SUB)
    for y, title, color, eq in (
            (306, "挽回概率", TEAL, r"$W_i(b)=P(Y_{ij}=0,\;Y_{ib}=1\mid x_i)$"),
            (384, "受损概率", RUST, r"$L_i(b)=P(Y_{ij}=1,\;Y_{ib}=0\mid x_i)$")):
        line(ax, (650, y-21), (650, y+21), color, 3)
        label(ax, 670, y, title, 12.3, color, True)
        label(ax, 779, y, eq, 16.2, color)
    label(ax, 648, 449, r"两组逻辑回归分别估计概率。参考档自身的两项均为 0。", 11.5, SUB)
    rect(ax, 45, 497, 1110, 80, SKY)
    label(ax, 69, 536, r"$U_i(b)=W_i(b)-\lambda\,L_i(b)$", 20, BLUE)
    line(ax, (465, 513), (465, 561), EDGE)
    label(ax, 505, 537, r"$\lambda=1$    净收益  Pair", 13, INK)
    label(ax, 817, 537, r"$\lambda=2$    冻结方案  Risk", 13, BLUE, True)
    label(ax, 45, 609, "分配时无需先在参考档解码。损失权重反映调度偏好，不提供受损率上界保证。", 11.4, SUB)
    return fig


def example():
    """Small, executable instance of one packed update, most expensive slot first."""
    from experiments.ch4.risk_solver import _pack

    # First row gains 1,2,0,4 at costs 0,1,2,3. Second row chooses (0,0) or (1,2).
    prev = [(i, i, u) for i, u in enumerate((1, 2, 0, 4))]
    history, score = _pack([prev, [(0, 0, 0), (1, 1, 2)]], 3, 5)
    left = [(history[1] >> (5*t)) & 31 for t in (3, 2, 1, 0)]
    right = [v+2 for v in left[1:]+[0]]
    keep = [((a | 16)-b) >> 4 for a, b in zip(left, right, strict=True)]
    result = [a if k else b for a, b, k in zip(left, right, keep, strict=True)]
    if result != [12, 12, 11, 9] or result[0] != score:
        raise ValueError("Inconsistent diagram example")
    return left, right, result, keep


def slot(ax, x, y, value, picked=False):
    for i, bit in enumerate(f"{value:05b}"):
        tint, ink = ((PEACH, RUST) if i == 0 else (MINT, TEAL) if i == 1
                     else (SKY, BLUE) if picked else (GREY, INK))
        rect(ax, x+23*i, y, 22, 34, tint)
        label(ax, x+23*i+11, y+17, bit, 12, ink, True, "center")
    if picked:
        line(ax, (x, y+35), (x+114, y+35), BLUE, 1.5)


def slots():
    fig, ax = page(3, "位槽并行的精确背包求解", 760)
    label(ax, 45, 129, "压缩费用坐标", 14.5, BLUE, True)
    label(ax, 247, 129, r"$T=\min(B-B_{\min},\,B_{\max}-B)$", 17)
    label(ax, 646, 128, r"从距总页数 $B$ 较近的端点计数，保留费用 $0$ 至 $T$。", 11.5, SUB)
    label(ax, 45, 176, "精确整数化", 14.5, BLUE, True)
    label(ax, 247, 176, r"统一二进制分母，每行减去该行最小分。令 $S$ 为各行极差之和，槽宽", 11.7)
    label(ax, 784, 176, r"$w=\mathrm{bit\_length}(S)+2$。", 14)
    line(ax, (45, 212), (1155, 212))
    label(ax, 45, 250, "移位、加分与逐槽取最大值", 14.5, TEAL, True)
    label(ax, 345, 251, r"单步更新  $S=6$，每槽 5 位，最低费用在右", 11.6, SUB)
    left, right, result, keep = example()
    for i, column in enumerate(zip(left, right, result, strict=True)):
        x = 225+139*i
        label(ax, x+57, 302, f"费用 {3-i}", 11.1, SUB, align="center")
        for j, v in enumerate(column):
            slot(ax, x, (320, 370, 457)[j], v, j == 2)
        label(ax, x+57, 431, str(keep[i]), 12, RUST, True, "center")
    label(ax, 45, 337, "原值", 12.5, bold=True)
    label(ax, 45, 387, "左移一槽后加 2", 12, bold=True)
    label(ax, 45, 431, "相减后的保护位", 11.5, RUST, True)
    label(ax, 45, 474, "逐槽最大值", 12, BLUE, True)
    for i, value in enumerate(result):
        s = f"保留 {value}" if keep[i] else f"改取 {value}"
        label(ax, 282+139*i, 519, s, 11.2, BLUE, align="center")
    line(ax, (790, 284), (790, 536))
    for i, (name, tip, colour) in enumerate((
            ("保护位", "将原值的最高位置为 1，防止跨槽借位。", RUST),
            ("可达标记", "可达初值为 8，空槽累加不超过 6。", TEAL),
            ("槽内得分", "低 3 位容纳增量，不向标记位进位。", BLUE))):
        y = 302+91*i
        label(ax, 827, y, name, 12.5, colour, True)
        label(ax, 827, y+32, tip, 11.3)
    line(ax, (45, 557), (1155, 557))
    label(ax, 45, 600, "无串扰条件", 14, BLUE, True)
    label(ax, 247, 600, r"$A=2^{w-2}>S$", 16)
    label(ax, 455, 600, r"不可达槽小于 $A$，可达槽落在 $[A,A+S]$，均低于保护位权值 $2A$。", 11.8)
    label(ax, 45, 654, "按需恢复并列解", 14, BLUE, True)
    label(ax, 247, 654, "从目标槽反向查找前驱。仅在多个前驱费用同分时，恢复参考动态规划的首次到达顺序。", 11.8)
    line(ax, (45, 697), (1155, 697))
    label(ax, 45, 727, r"当请求少于 8 个或分数历史的估算位数 $n(T+1)w>8\times 2^{20}$ 时，回退至字典动态规划。", 11.2, SUB)
    return fig


def plot(folder):
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in ("Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC",
                             "Source Han Sans SC", "SimHei") if f in fonts), None)
    if not font:
        raise RuntimeError("A CJK font is required")
    folder.mkdir(parents=True, exist_ok=True)
    with rc_context({"font.family": font, "mathtext.fontset": "stix", "text.color": INK}):
        for draw in (framework, risk, slots):
            fig = draw()
            fig.savefig(folder/f"solver_{draw.__name__}.png", dpi=200)


if __name__ == "__main__":
    plot(Path("outputs/ch4_probe"))
