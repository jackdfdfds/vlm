"""E5 figures 4-9 through 4-17, built solely from e5_report.json.

Run python -m experiments.ch4.e5_plot after publishing the aggregate.
A missing or mismatched workload fails validation rather than mixing protocols.
"""
import hashlib
import json
from math import isclose, isfinite
from pathlib import Path

from matplotlib import font_manager, rc_context
from matplotlib.ticker import MaxNLocator

from experiments.ch4.solver_diagrams import (
    BLUE, GREY, INK, MINT, PALE, PEACH, RUST, SKY, SUB, TEAL, arrow, label, line, page, rect,
)


MIB, GIB = 2**20, 2**30
PURPLE, LIGHT, AMBER = "#675785", "#80AED3", "#DC9B42"
RATES = ("8.3%", "20%", "30%", "50%")
NAMES = {"F": "Full KV", "fixed": "固定", "F0": "F0 先验", "WEIGHT": "WEIGHT", "semantic": "浅层语义",
         "RiskDP": "Risk 字典", "RiskPacked": "Risk 位槽", "Risk": "Risk 编译", "RiskGreedy": "Risk 贪心"}
SOLVERS = ("RiskDP", "RiskPacked", "Risk", "RiskGreedy")
CHECK = tuple((m, j) for j in (1, 2) for m in ("fixed", "Risk"))
CONTROL = (("F", 4), ("fixed", 1), ("fixed", 2))
RESOURCES = (("F", 4), *(("fixed", i) for i in range(4)),
             *((m, j) for j in (1, 2) for m in ("F0", "WEIGHT", "semantic", *SOLVERS)))
PERF = (*CONTROL, *((m, j) for j in (1, 2) for m in ("F0", "WEIGHT", "Risk", "RiskPacked", "RiskGreedy")))
SERIES = ("flow", "agreement", "refill", "memory", "stages", "solvers",
          "pareto_refill", "pareto_memory", "latency")


def name(key):
    m, j = key
    return NAMES[m] if m == "F" else f"{NAMES[m]}  {RATES[j]}"


def tone(key):
    return {"F": PURPLE, "fixed": BLUE, "Risk": TEAL}.get(key[0], SUB)


def fmt(x, digits=2):
    return "—" if x is None else f"{x:,.{digits}f}"


def metric(row, field, stat="mean", unit=1):
    data = row["metrics"].get(field)
    return None if not data else data[stat]/unit


def frame(number, title, h, subtitle):
    fig, ax = page(number, title, h)
    label(ax, 45, 122, subtitle, 11.3, SUB)
    return fig, ax


def cell(ax, x, y, msg, col=INK, bold=False, size=11):
    label(ax, x, y, msg, size, col, bold, "right")


def table_head(ax, top, first, fields):
    rect(ax, 45, top-18, 1110, 36, GREY)
    label(ax, 57, top, first, 11.1, SUB, True)
    for x, text in fields:
        cell(ax, x, top, text, SUB, True, 10.7)


def column(ax, key, y):
    if key[0] == "Risk":
        rect(ax, 45, y-16, 1110, 32, MINT)
    label(ax, 57, y, name(key), 10.7, tone(key), key[0] == "Risk")


def note(ax, y, *lines):
    line(ax, (45, y), (1155, y))
    for i, msg in enumerate(lines):
        label(ax, 45, y+30+i*30, msg, 10.7, SUB)


def axes(fig, x, y, w, h):
    width, height = fig.get_size_inches()*100
    graph = fig.add_axes((x/width, 1-(y+h)/height, w/width, h/height))
    graph.spines[:].set_visible(False)
    graph.set_axisbelow(True)
    graph.grid(lw=.8, color=PALE)
    graph.tick_params(length=0, labelsize=9.5, pad=5, labelcolor=SUB)
    return graph


def flow():
    fig, ax = frame(9, "跨请求在线选档与视觉 KV 回填", 790,
                    "Qwen2.5-VL-7B-Instruct   /   BF16   /   每页 4 个视觉词元   /   目标调度批 20 题   /   GPU 逐题执行")
    x0, dx, w = 202, 324, 304
    rows = [("前置计算", "GPU → CPU", BLUE, SKY, [
        ("图像轮", "图像编码一次，建立共享目录\n保留浅层与锚点，归档其余 KV"),
        ("问题轮", "运行至首个路由层组\n计算每个 KV 头的目录评分"),
        ("首次选页前暂停", "传回首组评分，提取 11 维统计\n保留该请求的张量和执行栈")]),
        ("批内决策", "CPU", TEAL, MINT, [
        ("汇集全部请求", "合并图长、主色标记和目录统计\n汇总四档页数与驻留量"),
        ("估计换档效用", "冻结模型分别预测挽回和受损\n效用为挽回概率减两倍受损概率"),
        ("联合求解", "预热后的 Numba 精确 DP\n每个请求返回一个召回档位")]),
        ("逐题恢复", "CPU → GPU", RUST, PEACH, [
        ("恢复原执行栈", "沿用首次评分，更新本题页数\n后续层组沿用所选召回比例"),
        ("按头选择并回填", "共享目录 Top-K 选页\n从主机暂存区回填视觉 KV"),
        ("继续问答", "完成剩余层计算与解码\n记录实际复制字节及资源峰值")])]
    for i, (step, dev, colour, bg, steps) in enumerate(rows):
        y = 166+161*i
        label(ax, 45, y+37, step, 14.5, colour, True)
        label(ax, 45, y+79, dev, 11.5, SUB)
        for b, (title, contents) in enumerate(steps):
            x = x0+b*dx
            rect(ax, x, y, w, 122, bg)
            line(ax, (x, y), (x+w, y), colour, 2)
            label(ax, x+w/2, y+28, title, 12.8, colour, True, "center")
            label(ax, x+w/2, y+79, contents, 10.7, INK, False, "center")
            if b:
                arrow(ax, (x-20, y+62), (x-1, y+62))
        if i < 2:
            right, left = x0+2*dx+w/2, x0+w/2
            line(ax, (right, y+122), (right, y+141), colour, 1.2)
            line(ax, (right, y+141), (left, y+141), colour, 1.2)
            arrow(ax, (left, y+141), (left, y+161), colour)
    line(ax, (45, 646), (1155, 646))
    label(ax, 45, 682, "资源约束", 12, TEAL, True)
    label(ax, 202, 682, "总页数与参考批相等。每题页数和视觉 KV 驻留量分别受参考批的两项峰值约束。", 11.6)
    label(ax, 45, 728, "执行代价", 12, RUST, True)
    label(ax, 202, 728, "暂停期间保留中间状态。恢复后路由器再做一次按头聚合，未重新运行预填充。", 11.6)
    return fig


def load(path):
    report = json.loads(path.read_bytes())
    sig = report.pop("fingerprint")
    data = json.dumps(report, sort_keys=True, allow_nan=False).encode()
    if hashlib.sha256(data).hexdigest() != sig:
        raise ValueError("E5 aggregate fingerprint mismatch")
    if report["protocol"]["seed"] != 42:
        raise ValueError("Unknown development layout")
    return report


def matched(rows, methods):
    """Demand identical request order, batch composition, mode and repetitions."""
    found, workloads = {}, set()
    for row in rows:
        key = row["method"], row["j"]
        if key in found or key not in methods or row["gpu_batch"] != 1 or not row["balanced"]:
            raise ValueError("Unbalanced or duplicate panel")
        batch = row["workload"]
        if not batch or row["unique"] < 1 or row["unique"]*row["repeats"] != row["n"]:
            raise ValueError("Missing workload or repeated requests")
        workloads.add((batch, row["series"], row["size"], row["mode"], row["n"],
                       row["batches"], row["unique"], row["repeats"]))
        found[key] = row
    if set(found) != set(methods) or len(workloads) != 1:
        raise ValueError("Require all methods on the same requests")
    return {k: found[k] for k in methods}


def natural(report, series):
    rows = [p for p in report["panels"] if p["series"] == series]
    extra = (("fixed", 0), ("fixed", 3))
    methods = CHECK if len(rows) == len(CHECK) else (extra[0], *CHECK, extra[1])
    block = matched(rows, methods if series == "check" else RESOURCES)
    for key, row in block.items():
        if (row["mode"] != "natural" or row["size"] != 20 or row["repeats"] != 1
                or not 0 <= row["accuracy"] <= 1 or row["audit"]["n"] != row["n"]):
            raise ValueError("Expected natural answers for one development pass")
        if series == "resources" and row["batches"] != 1:
            raise ValueError("Resource plots require a single common batch")
        if not isclose(metric(row, "pcie_bytes") + metric(row, "history_h2d"), metric(row, "both_turns_h2d")):
            raise ValueError("Transfer ledger mismatch")
        if key[0] != "F":
            parts = ("shallow_bytes", "anchor_bytes", "directory_bytes", "active_bytes")
            if not isclose(metric(row, "kv_bytes"), sum(metric(row, k) for k in parts)):
                raise ValueError("Visual memory accounting mismatch")
        if series == "check" and key[0] == "Risk" and (row["same_machine"] or {}).get("n") != row["n"]:
            raise ValueError("No paired stock record for comparison")
    return block


def fraction(summary, field):
    if field.endswith("_error"):
        yes, n = summary.get(field+"_zero"), (summary.get(field+"_stats") or {}).get("n")
    else:
        yes, n = summary.get(field), summary.get(field+"_n")
    if not n:
        return "—"
    if not 0 <= yes <= n:
        raise ValueError("Invalid agreement denominator")
    return f"{yes} / {n}"


def agreement(check):
    cols = [check["Risk", j] for j in (1, 2)]
    n = cols[0]["n"]
    fig, ax = frame(10, "在线分配与两类离线参照的一致性", 1060,
                    f"Risk 编译版   /   每档 {n} 题   /   同图分组   /   自然生成   /   斜线两侧分别为一致题数和可比题数")
    xs = (471, 677, 927, 1139)
    for x, msg, colour in ((575, "20% 参考预算", BLUE), (1031, "30% 参考预算", TEAL)):
        label(ax, x, 166, msg, 13, colour, True, "center")
    table_head(ax, 207, "逐题核对项", zip(xs, ["历史记录", "同机复算"]*2))
    rows = [("图像几何与锚点", "geometry_match"), ("四档候选页数", "costs_match"),
            ("图长特征相等", "length_error"), ("主色特征相等", "colour_error"),
            ("首组目录评分逐值相等", "scores_error"), ("11 维描述逐值相等", "directory_error"),
            ("挽回概率最大绝对差", "win_error"), ("受损概率最大绝对差", "loss_error"),
            ("风险效用最大绝对差", "value_error"), ("所选档位", "lane_match"),
            ("实际召回页数", "k_match"), ("首组选页符合 Top-K", "ids_topk"),
            ("全部层组选页 ID 相同", "ids_match"), ("问题轮回填字节相同", ("pcie_match", "pcie_bytes_match")),
            ("答案词元序列相同", "tokens_match"), ("答题正误相同", "correct_match")]
    for i, (title, key) in enumerate(rows):
        y = 250+35*i
        if key == "lane_match":
            rect(ax, 45, y-17, 1110, 34, MINT)
        if i in (6, 11, 14):
            line(ax, (45, y-17.5), (1155, y-17.5))
        label(ax, 57, y, title, 11.1, INK, key == "lane_match")
        for j, row in enumerate(cols):
            for h, field in enumerate(("audit", "same_machine")):
                record = row[field]
                f = key[h] if isinstance(key, tuple) else key
                value = f"{record[f]:.2e}" if f in ("win_error", "loss_error", "value_error") else fraction(record, f)
                cell(ax, xs[2*j+h], y, value, TEAL if h else INK, key == "lane_match")
    rect(ax, 45, 812, 1110, 46, SKY)
    label(ax, 57, 835, "参考求解器按在线效用矩阵重算后的选档一致题数", 11.1, BLUE, True)
    for j, row in enumerate(cols):
        cell(ax, (799, 1139)[j], 835, f"{RATES[j+1]}    {fraction(row['audit'], 'same_input_match')}", BLUE, True)
    note(ax, 882,
         "历史记录使用原开发集的归档评分和离线分配。同机复算使用本轮第三章固定档的首组评分，独立重建决策。",
         "实际召回页数、回填、答案词元和正误的历史参照取在线执行档。同机页数与复算所选档比较。",
         "历史选页 ID 缺失，首组按归档评分独立核验，允许边界同分。同机完整 ID、回填和词元只比较同图同题且页数相同的请求。",
         "破折号表示缺少记录或该项不适用。概率和效用的绝对差取全部可比请求、全部档位中的最大值。")
    return fig


def legend(ax, x, y, labels):
    for name_, colour, step in labels:
        rect(ax, x, y-7, 14, 14, colour)
        label(ax, x+21, y, name_, 10.6, SUB)
        x += step


def bars(ax, key, i, values, colours, scale, left=244, width=393):
    y = 247+i*33
    if i in (1, 5, 12):
        line(ax, (45, y-16.5), (1155, y-16.5))
    column(ax, key, y)
    for value, colour in zip(values, colours, strict=True):
        w = value/scale*width
        rect(ax, left, y-8, w, 16, colour)
        left += w
    return y


def resource_title(res):
    return f"资源对照   /   首个调度批 {res['Risk', 1]['n']} 题   /   全部方法同批、自然生成、各执行一次   /   GPU 执行批为 1"


def refill(res):
    fig, ax = frame(11, "各策略的真实主机到 GPU 视觉 KV 回填量", 1010, resource_title(res))
    legend(ax, 57, 162, [("问题轮", TEAL, 105), ("图像轮", LIGHT, 110)])
    cell(ax, 1142, 162, "单题均值  ·  MiB", SUB, True)
    table_head(ax, 205, "策略与参考预算", [(619, "两轮回填组成"), (768, "问题轮"), (886, "图像轮"),
                                       (1011, "合计"), (1140, "答对率")])
    scale = max(metric(v, "both_turns_h2d") for v in res.values())
    for i, (key, row) in enumerate(res.items()):
        vals = [metric(row, v) for v in ("pcie_bytes", "history_h2d")]
        y = bars(ax, key, i, vals, [TEAL, LIGHT], scale)
        for x, v in zip((768, 886, 1011), (*vals, sum(vals)), strict=True):
            cell(ax, x, y, fmt(v/MIB))
        cell(ax, 1140, y, f"{row['accuracy']:.2%}")
    note(ax, 884, "在主机暂存区向 GPU 复制 K、V 的路径分别计数。问题轮单列，图像轮计入合计。目录与选页索引传输另计。",
         "Full KV 全程常驻，视觉回填为零。固定档与同预算自适应分配均受整批等额约束，单题平均回填量按同批请求计算。",
         "仅用于控制请求构成下的资源比较。单批的答对率不能代表开发集总体结果。")
    return fig


def memory(res):
    fig, ax = frame(12, "视觉 KV 驻留组成与整批显存峰值", 1038, resource_title(res))
    colours = [BLUE, AMBER, PURPLE, TEAL]
    legend(ax, 57, 162, list(zip(("浅层", "锚点", "目录", "召回", "Full KV 常驻"), (*colours, SUB),
                                (86, 85, 90, 86, 196), strict=True)))
    cell(ax, 1142, 162, f"模型权重   {metric(res['Risk', 1], 'weight_bytes', unit=GIB):.2f} GiB", SUB, True)
    table_head(ax, 205, "策略与参考预算", [(580, "每题视觉驻留"), (706, "合计 MiB"), (854, "暂停增量 MiB"),
                                       (996, "分配峰值 GiB"), (1140, "整卡峰值 GiB")])
    scale = max(metric(v, "kv_bytes") for v in res.values())
    for i, (key, row) in enumerate(res.items()):
        vals = ([metric(row, "kv_bytes")] if key[0] == "F" else
                [metric(row, c+"_bytes") for c in ("shallow", "anchor", "directory", "active")])
        y = bars(ax, key, i, vals, [SUB] if key[0] == "F" else colours, scale, width=340)
        cell(ax, 706, y, fmt(sum(vals)/MIB))
        cell(ax, 854, y, fmt(metric(row, "waiting_bytes", unit=MIB), 1) if key[0] not in ("F", "fixed") else "—")
        cell(ax, 996, y, fmt(metric(row, "peak_allocated_bytes", "max", GIB), 3))
        cell(ax, 1140, y, fmt(metric(row, "nvml_peak_bytes", "max", GIB), 3))
    note(ax, 884, "堆叠条为每题平均有效视觉 KV 与目录。Full KV 不拆分。临时缓冲区与已用载荷重叠，未重复加入。",
         "暂停增量为批内请求在选页前暂停后，PyTorch 已分配量相对批初的变化。固定档和 Full KV 没有联合决策的暂停点。",
         "分配峰值来自 PyTorch。整卡峰值为 NVML 采样最大值，包含缓存池和其他进程，可能漏掉短暂峰值。",
         "暂停增量、分配峰值和整卡峰值均为批级指标，不能与单题视觉载荷相加。")
    return fig


def stages(check):
    row = check["Risk", 1]
    fig, ax = frame(13, "联合调度各阶段的 CPU 与 GPU 耗时", 897,
                    f"Risk 编译版   /   20% 等额   /   {row['n']} 题、{row['batches']} 批   /   自然生成   /   每批耗时，单位为毫秒")
    names = (("T1", "额外组批等待"), ("history", "图像轮"), ("T2", "问题轮前置计算"),
             ("T3", "首组目录评分"), ("pool", "按头聚合"), ("T4", "几何与特征提取"),
             ("T5", "特征回传及同步"), ("T6", "风险预测"), ("T7", "编译版求解"),
             ("T8", "取回所选档位"), ("T9", "目录 Top-K 选页"), ("T10", "主机回填视觉 KV"),
             ("T11", "恢复后计算与解码"))
    table_head(ax, 177, "计时区间", [(622, "CPU 与 GPU 均值，横轴取对数"), (778, "CPU 均值"),
                                      (888, "P50"), (1000, "P95"), (1140, "GPU 均值")])
    label(ax, 299, 697, "圆点为 CPU 墙钟均值，方块为 CUDA 事件均值", 10.6, SUB)
    graph = axes(fig, 318, 203, 316, 33*len(names))
    graph.set_xscale("log")
    graph.grid(axis="y", visible=False)
    graph.set_yticks([])
    graph.set_ylim(len(names)-.5, -.5)
    lo, hi = .001, 1e5
    for i, (tag, text) in enumerate(names):
        y = 219.5+33*i
        colour = TEAL if tag in ("T5", "T6", "T7", "T8") else INK
        label(ax, 55, y, tag if tag.startswith("T") else "附", 10.4, SUB, True)
        label(ax, 108, y, text, 10.9, colour, colour == TEAL)
        cpu = row["stages"][tag]["cpu_ms"]
        gpu = row["stages"][tag]["gpu_ms"]
        for x, stat in zip((778, 888, 1000), ("mean", "p50", "p95"), strict=True):
            cell(ax, x, y, fmt(cpu[stat], 3), colour)
        cell(ax, 1140, y, fmt(gpu["mean"] if gpu else None, 3), RUST)
        for rec, marker, shift, col in ((cpu, "o", -.165, TEAL), (gpu, "s", .165, RUST)):
            if rec and rec["mean"] > 0:
                lo, hi = min(lo, .7*rec["mean"]), max(hi, 1.4*rec["mean"])
                graph.plot(rec["mean"], i+shift, marker, color=col, ms=5.5)
    graph.set_xticks((.001, .01, .1, 1, 10, 100, 1000, 10000), (".001", ".01", ".1", "1", "10", "100", "1k", "10k"))
    graph.set_xlim(lo*.6, hi)
    note(ax, 744,
         "T1 为主动等待新请求的时间，本轮全部同时到达。已经到达的请求仍会等待其他请求计算和统一选档。",
         "T2 和 T11 包含子阶段。T4 包含图像主色、几何与目录统计。按头聚合为在线特征提取的额外一次归并。",
         "T5 含特征复制及同步，T10 包含暂存、复制与等待。CUDA 事件反映流上区间，不能视为纯 DMA 耗时。",
         "P50、P95 均取 CPU 分布。零值在表中保留，缺失项以破折号表示。嵌套和重叠区间不可直接相加。")
    return fig


def solvers(report, res, check, runs):
    perf = runs.get((20, "natural"))
    if perf and ("RiskDP", 1) in perf:
        panel = perf
        sample = perf["Risk", 1]
        subtitle = (f"预热后同批 {sample['unique']} 题   /   自然生成   /   每方法 {sample['repeats']} 次   /   "
                    "交替顺序   /   条形为单批求解时间中位数")
        comment = "上图为自然生成时的重复测量。下表为一致性验证中不同调度批次的分布。两组统计分别计算。"
    else:
        panel = res
        subtitle = resource_title(res)
        comment = "上图使用资源对照首批直接测量，每个求解器仅调用一次，不将其解释为稳定排名。下表为不同调度批次的分布。"
    compiled = [entry["first_ms"] for entry in report["protocol"]["jit"] if entry["compiled"]]
    cold = (f"{fmt(compiled[0], 1)} ms" if len(compiled) == 1 else
            f"{fmt(min(compiled), 1)} 至 {fmt(max(compiled), 1)} ms" if compiled else "未记录")
    fig, ax = frame(14, "同批在线求解与编译版逐批耗时", 844, subtitle)
    label(ax, 45, 168, "同一批次的四种求解器", 13.8, INK, True)
    cell(ax, 1155, 168, f"Numba 首次调用（含编译）  {cold}", SUB)
    table_head(ax, 213, "参考档与求解器", [(712, "求解时间，毫秒"), (846, "均值"), (978, "P50"),
                                      (1140, "P95")])
    max_ms = max(metric(panel[m, j], "solve_ms", "p50") for m in SOLVERS for j in (1, 2))
    for i, key in enumerate((m, j) for j in (1, 2) for m in SOLVERS):
        row = panel[key]
        y = 254+34*i
        if i == 4:
            line(ax, (45, y-17), (1155, y-17))
        column(ax, key, y)
        col = RUST if key[0] == "RiskGreedy" else TEAL if key[0] == "Risk" else BLUE
        rect(ax, 254, y-8, 454*metric(row, "solve_ms", "p50")/max_ms, 16, col)
        cell(ax, 846, y, fmt(metric(row, "solve_ms"), 3))
        cell(ax, 978, y, fmt(metric(row, "solve_ms", "p50"), 3) if row["repeats"] > 1 else "—", col, True)
        cell(ax, 1140, y, fmt(metric(row, "solve_ms", "p95"), 3) if row["repeats"] > 1 else "—")
    label(ax, 45, 546, "编译版求解时间分布", 13.8, INK, True)
    cell(ax, 1155, 546, "一致性验证中的调度批次  ·  单位为毫秒", SUB)
    table_head(ax, 585, "方法", [(410, "验证题数"), (558, "批数"), (709, "均值"), (842, "P50"),
                                    (978, "P95"), (1140, "回退批数")])
    for i, j in enumerate((1, 2)):
        row = check["Risk", j]
        y = 626+i*36
        label(ax, 57, y, name(("Risk", j)), 11.2, TEAL, True)
        cell(ax, 410, y, row["unique"])
        cell(ax, 558, y, row["batches"])
        for x, stat in zip((709, 842, 978), ("mean", "p50", "p95"), strict=True):
            cell(ax, x, y, fmt(metric(row, "solve_ms", stat), 3))
        cell(ax, 1140, y, row["fallback_batches"])
    note(ax, 705, comment,
         "字典、位槽、Numba 为精确求解，贪心采用单位页收益排序并修复等额约束。首次编译单列，在线求解已预热。",
         "求解只覆盖 CPU 预算分配，未包含特征传回、档位下发或 GPU 推理时间。")
    return fig


def frontier(points):
    """Unique, nondominated (cost, accuracy) coordinates. Keep exact ties together."""
    result = []
    for x, y in sorted(set(points), key=lambda q: (q[0], -q[1])):
        if not isfinite(x) or x < 0 or not 0 <= y <= 100:
            raise ValueError("Invalid Pareto sample")
        if not result or y > result[-1][1]:
            result.append((x, y))
    return result


def pareto(check, res, memory_axis):
    field, unit, scale, mode = (("nvml_peak_bytes", "GiB", GIB, "max") if memory_axis else
                                ("pcie_bytes", "MiB", MIB, "mean"))
    desc = "整卡显存采样峰值" if memory_axis else "问题轮平均回填量"
    offset = 35*(len(check)-4)
    fig, ax = frame(16 if memory_axis else 15, f"答题准确率与{desc}的帕累托前沿", 876+offset,
                    "相同请求集合内比较，两个面板分别取前沿   /   自然生成   /   纵轴为答对率（%）")
    legend(ax, 57, 165, [("非支配点", TEAL, 135), ("受支配点", LIGHT, 135)])
    cell(ax, 1150, 165, "重叠点只画一次，虚线仅连接已测非支配点", SUB)
    main = None
    for left, rows, caption in ((45, check, "一致性验证"), (611, res, "资源对照首批")):
        first = next(iter(rows.values()))
        label(ax, left, 211, f"{caption}   ·   {first['unique']} 题", 13.3, INK, True)
        coords = {key: (metric(row, field, mode, scale), row["accuracy"]*100) for key, row in rows.items()}
        if any(x is None for x, _ in coords.values()):
            raise ValueError("Missing measured costs for Pareto comparison")
        points = set(coords.values())
        front = frontier(points)
        if rows is check:
            main = coords, front
        cell(ax, left+534, 211, f"{len(rows)} 个方案  /  {len(points)} 个坐标", SUB, False, 10.7)
        graph = axes(fig, left+54, 244, 459, 206)
        graph.yaxis.set_major_locator(MaxNLocator(nbins=5))
        graph.xaxis.set_major_locator(MaxNLocator(nbins=5))
        graph.ticklabel_format(axis="x", useOffset=False)
        graph.margins(x=.13, y=.18)
        graph.plot(*zip(*front), color=TEAL, lw=1.3, ls="--", zorder=2)
        for x, y in points:
            top = (x, y) in front
            graph.plot(x, y, "o", color=TEAL if top else LIGHT, markersize=8 if top else 6,
                       markeredgecolor="white", markeredgewidth=.9, zorder=4 if top else 3)
        label(ax, left+275, 503, f"{desc}（{unit}）", 10.8, SUB, False, "center")
    coords, front = main
    table_head(ax, 550, "一致性验证", [(433, "答对率"), (690, f"{desc}（{unit}）"), (920, "视觉驻留（MiB）"),
                                  (1138, "非支配点")])
    for i, (key, row) in enumerate(check.items()):
        x, y = coords[key]
        top = (x, y) in front
        cy = 591+i*35
        column(ax, key, cy)
        cell(ax, 433, cy, f"{y:.2f}%")
        cell(ax, 690, cy, fmt(x, 3))
        cell(ax, 920, cy, fmt(metric(row, "kv_bytes", unit=MIB), 3))
        cell(ax, 1138, cy, "是" if top else "否", TEAL if top else SUB, True)
    note(ax, 740+offset,
         ("横轴为对应批次中 NVML 观测的最高整卡显存，包含分配器缓存。采样和运行先后会影响峰值。"
          if memory_axis else "横轴使用问题轮实际复制的 KV 字节数，按请求平均。首批 Full KV 常驻的回填量为零，其显存成本另计。"),
         "左图比较同批固定档与 Risk 编译版。右图包含 Full KV、四个固定档和两个预算下的七个自适应方案。",
         "每张图只考虑答对率和横轴成本。连线不代表中间资源点的测量，也不能据此断言质量无损。")
    return fig


def timings(report):
    """Only complete within-mode, within-width panels with at least five matched repetitions."""
    groups = {}
    for row in report["panels"]:
        if row["series"] == "perf":
            groups.setdefault((row["size"], row["mode"]), []).append(row)
    valid = {}
    for key, rows in groups.items():
        if key[0] not in (1, 5, 10, 20, 30) or key[1] not in ("natural", "32", "64"):
            raise ValueError("Unexpected performance setting")
        methods = (*PERF, ("RiskDP", 1), ("RiskDP", 2)) if key == (20, "natural") else PERF
        if len(rows) < len(methods) or min(p["repeats"] for p in rows) < 5:
            continue
        valid[key] = matched(rows, methods)
    return valid


def latency(runs):
    """A fixed display preference for natural answers. No selection by measured speed."""
    selected = next(((n, mode) for mode in ("natural", "32", "64") for n in (20, 10, 5, 1, 30)
                     if (n, mode) in runs), None)
    if selected is None:
        raise ValueError("Five complete performance repetitions are required")
    shown = runs[selected]
    desc = {"natural": "自然回答", "32": "定长 32", "64": "定长 64"}
    ref = shown["Risk", 1]
    order = (*CONTROL, *(key for j in (1, 2) for key in shown if key[1] == j and key[0] != "fixed"))
    split = 247+34*len(order)
    bottom = split+154+32*len(runs)
    fig, ax = frame(17, "串行 GPU 执行的首词元、解码与端到端时延", bottom+156,
                    f"{desc[selected[1]]}   /   目标批 {selected[0]}、同批 {ref['unique']} 题   /   "
                    f"预热后交替运行 {ref['repeats']} 次   /   每次 GPU 执行 1 题")
    legend(ax, 57, 163, [("到首词元", BLUE, 124), ("后续解码", AMBER, 130)])
    cell(ax, 1140, 163, "TTFT、E2E 取均值，TPOT 按解码步数加权", SUB)
    table_head(ax, 205, "方法", [(452, "含等待 E2E"), (585, "TTFT 秒"), (705, "TPOT 毫秒"),
                               (813, "E2E 秒"), (925, "净 E2E 秒"), (1035, "请求/秒"), (1140, "词元/秒")])
    scale = max(metric(p, "e2e_ms") for p in shown.values())
    for i, key in enumerate(order):
        row = shown[key]
        t, e = metric(row, "ttft_ms"), metric(row, "e2e_ms")
        if not 0 <= t <= e:
            raise ValueError("Time to first token cannot exceed response time")
        y = 247+34*i
        column(ax, key, y)
        rect(ax, 241, y-7, 215*t/scale, 14, BLUE)
        rect(ax, 241+215*t/scale, y-7, 215*(e-t)/scale, 14, AMBER)
        for x, val in zip((585, 705, 813, 925, 1035, 1140),
                          (t/1e3, row["step_weighted_tpot_ms"], e/1e3, metric(row, "service_e2e_ms")/1e3,
                           row["requests_s"], row["tokens_s"]), strict=True):
            cell(ax, x, y, fmt(val))
    line(ax, (45, split+1), (1155, split+1))
    label(ax, 45, split+40, "Risk 编译版 20% 与固定档的配对吞吐比较", 13.3, INK, True)
    cell(ax, 1150, split+40, "只列同批同长度协议下完成至少五轮的整组比较", SUB)
    table_head(ax, split+83, "输出协议", [(289, "目标批"), (394, "实际题数"), (499, "轮数"),
                                       (679, "Risk 请求/秒"), (898, "相对固定 20%"), (1140, "相对固定 30%")])
    for i, ((size, mode), panel) in enumerate(sorted(runs.items(), key=lambda x: (list(desc).index(x[0][1]), x[0][0]))):
        y = split+124+32*i
        row = panel["Risk", 1]
        label(ax, 57, y, desc[mode], 10.8)
        for x, v in zip((289, 394, 499, 679), (size, row["unique"], row["repeats"], fmt(row["requests_s"], 3)),
                        strict=True):
            cell(ax, x, y, v)
        for j, x in ((1, 898), (2, 1140)):
            change = row["requests_s"]/panel["fixed", j]["requests_s"]-1
            cell(ax, x, y, f"{change:+.2%}", TEAL if change >= 0 else RUST, True)
    note(ax, bottom, "TTFT 和 E2E 从同批图像全部就绪起算，含图像轮和串行等待。净 E2E 扣除等待其他请求的时间，保留决策时间。",
         "TPOT 只计首词元后的解码。吞吐按总请求或总生成词元除以批总墙钟时间计算。有效批长可能因保持整图分组而调整。",
         "定长实验固定生成步数，自然回答的实际长度可因答案不同而变化。各批大小取相应布局首批，避免将变化单独归因于批宽。",
         "多次计时重复使用相同问题。此处没有模拟到达队列或 GPU 并发，不能外推至多用户服务吞吐。")
    return fig


def style():
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in ("Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC",
                             "Source Han Sans SC", "SimHei") if f in fonts), None)
    if not font:
        raise RuntimeError("A CJK font is required")
    return rc_context({"font.family": font, "mathtext.fontset": "stix", "text.color": INK})


def plots(report):
    check, res = natural(report, "check"), natural(report, "resources")
    runs = timings(report)
    return dict(flow=flow(), agreement=agreement(check), refill=refill(res), memory=memory(res),
                stages=stages(check), solvers=solvers(report, res, check, runs),
                pareto_refill=pareto(check, res, False), pareto_memory=pareto(check, res, True),
                latency=latency(runs))


def plot(folder):
    report = load(folder/"e5_report.json")
    with style():
        for tag, fig in plots(report).items():
            fig.savefig(folder/f"e5_{tag}.png", dpi=200)


if __name__ == "__main__":
    plot(Path("outputs/ch4_probe"))
