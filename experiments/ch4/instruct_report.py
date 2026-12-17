"""Local strict scoring and exploratory grouped validation for the 30-question 7B pilot."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import sklearn
from threadpoolctl import threadpool_limits

from experiments.ch4.budget_evaluate import (
    baselines, bootstrap, fixed_choices, paired, route, summary,
)
from experiments.ch4.budget_learn import (
    MODELS, SEEDS, check_probs, fit_model, predict, project_fit, transform,
)
from experiments.ch4.budget_pilot import ENV_KEYS, LANES, ROOT, atomic_json, digest
from experiments.ch4.budget_report import (
    RATES, RULE, _integer, _unique, consensus, extract_answer, normalized_match, question_budget,
)
from experiments.ch4.directory_audit import CONFIG_SHA
from experiments.ch4.expansion_probe import PACK, read_inputs
from experiments.ch4.expansion_report import REFERENCE_SHA, TARGETS
from experiments.ch4.instruct_probe import (
    COUNT, LABELS, LIMIT, MODEL, PROMPT, REVISION, SUFFIX, validate,
)
from experiments.ch4.instruct_features import read as read_early


CONTROL = "all_pages"
MEASURED = ("ttft_ms", "decode_ms", "routing_ms", "e2e_ms", "generated_tokens", "pcie_bytes",
            "live_visual_kv_mb", "gpu_directory_mb")


def native_k(raw):
    """Independent check of the frozen P=4, 8% anchor route_group_at_entry rule."""
    n, a, p = (raw[key] for key in ("visual", "anchors", "pages"))
    if not all(_integer(v, 1) for v in (n, a, p)) or a + 4*p != n:
        raise ValueError("Unexpected aligned geometry")
    result = {}
    for lane, rate in RATES.items():
        target = max(round(n*rate), round(n*(.08+rate))-a)
        result[lane] = min(p, max(1, round(target/4)))
    result["F"] = p
    if raw["k_by_label"] != result or not all(_integer(v, 1) for v in raw["k_by_label"].values()):
        raise ValueError("Unexpected 7B page counts")
    return [result[l] for l in LANES]


def score(item, ref, full, lowest):
    ids, history = item["tokens"], item["history"]
    cut, count = item["truncated"], item["generated_tokens"]
    if (item.get("error") or not isinstance(item["prediction"], str) or type(cut) is not bool
            or not isinstance(ids, list) or not all(_integer(v) for v in ids)
            or not _integer(count, 1) or not isinstance(history, list) or not _integer(history[0])):
        raise ValueError("Inconsistent generation or first-turn history")
    stats = {key: item[key] for key in MEASURED}
    if (not _integer(stats["pcie_bytes"]) or any(type(x) not in (int, float)
            or not math.isfinite(x) or x < 0 for x in stats.values())):
        raise ValueError("Unexpected measurement")
    pred = "" if cut else extract_answer(item["prediction"], True)
    return dict(correct=normalized_match(pred, ref["answer"], ref["answer_form"]),
                vqa_consensus=consensus(pred, ref["answers"]) if ref["answers"] else None,
                first_changed_vs_r083=ids[:1] != lowest["tokens"][:1],
                first_changed_vs_full=ids[:1] != full["tokens"][:1],
                truncated=cut, differs_from_full=ids != full["tokens"] or cut != full["truncated"],
                **stats)


def read_run(root):
    folder = root/"expansion"
    items = read_inputs(folder/"inputs.zip")[:COUNT]
    frozen = (folder/"references.json").read_bytes()
    if digest(frozen) != REFERENCE_SHA:
        raise ValueError("Unrecognized reference data")
    refs = json.loads(frozen, object_pairs_hook=_unique)["rows"]
    env = None
    rows, text, hashes = [], [], []
    for i, q in enumerate(items):
        data = (folder/"instruct7b"/f"{i:03d}.json").read_bytes()
        raw = json.loads(data, object_pairs_hook=_unique)
        ref = refs[i]
        if env is None:
            env = {k: raw[k] for k in ENV_KEYS}
            env.update(model=MODEL, revision=REVISION, config=CONFIG_SHA, pack_sha256=PACK)
        validate(raw, q, dict(**env, prompt=PROMPT, suffix=SUFFIX, limit=LIMIT))
        if (not _integer(raw["index"]) or any(ref[k] != v for k, v in q.items())
                or any(not isinstance(v, str) or not v for v in env.values())):
            raise ValueError(f"Unexpected record at index {i}")
        lanes = raw["results"]
        results = {l: score(lanes[l], ref, lanes["F"], lanes["R083"]) for l in LABELS}
        rows.append(dict(dataset=ref["dataset"], task=ref["task"], rule_label=RULE[ref["task"]],
                         question_label=question_budget(q["question"]), visual=raw["visual"],
                         k=native_k(raw), results=results))
        text.append(raw["text"])
        hashes.append(digest(data))
    x = dict(text=np.asarray(text, dtype=float), length=np.log([[r["visual"]] for r in rows]))
    if (x["text"].shape != (COUNT, 3584) or not np.isfinite(x["text"]).all()
            or (np.linalg.norm(x["text"], axis=1) == 0).any()):
        raise ValueError("Unexpected question vectors")
    if any((a["visual"], a["k"]) != (b["visual"], b["k"])
           for a, b in zip(rows[::2], rows[1::2])):
        raise ValueError("Inconsistent page geometry within an image")
    return rows, x, dict(**env, references_sha256=REFERENCE_SHA,
                         raw_sha256=digest(json.dumps(hashes).encode()))


def directory_stats(scores, k):
    """Eleven statistics for just the first routed group. Later groups depend on K."""
    pages = scores.shape[1]
    s = np.asarray(scores, dtype=float)
    mass = s.sum(-1)
    p = s / np.maximum(mass[:, None], 1e-30)
    top = np.sort(p, axis=-1)[:, ::-1]
    entropy = -(p*np.log(np.maximum(p, 1e-30))).sum(-1) / np.log(pages)
    stats = [mass, entropy, top[:, 0]*pages, top[:, :3].sum(1)]
    stats.extend(top[:, :j].sum(1) for j in k[:4])
    stats.extend(np.quantile(p*pages, [.5, .9, .99], axis=-1))
    return np.stack(stats, axis=1).mean(0)


def add_early(root, rows, x, evidence):
    folder = root/"expansion"/"instruct7b"
    vectors, descriptors, hashes = [], [], []
    for i, r in enumerate(rows):
        path = folder/f"{i:03d}.npz"
        h, s = read_early(path, path.with_suffix(".json").read_bytes(), r["k"][-1])
        vectors.append(h)
        descriptors.append(directory_stats(s, r["k"]))
        hashes.append(digest(path.read_bytes()))
    x.update(early=np.array(vectors, dtype=float), directory=np.stack(descriptors))
    evidence["features_sha256"] = digest(json.dumps(hashes).encode())


def partitions(source, seed):
    tags, counts = np.unique(source[::2], return_counts=True)
    if not np.array_equal(source[::2], source[1::2]) or counts.tolist() != [5, 5, 5]:
        raise ValueError("Need five paired images per source")
    rng = np.random.default_rng(seed)
    groups = [rng.permutation(np.flatnonzero(source[::2] == tag)) for tag in tags]
    for images in np.array(groups).T:
        test = rng.permutation(np.r_[2*images, 2*images+1])
        yield np.setdiff1d(np.arange(len(source)), test), test


def fit(x, train_y, tr, te, seed):
    """Fit projections and four correctness heads on training images only."""
    pred = {}
    parts = {key: project_fit("prefill" if key == "early" else key, data[tr]) for key, data in x.items()}
    blocks = {key: (key,) for key in parts}
    if "directory" in x:
        blocks.update(early_dir=("early", "directory"), text_dir=("text", "directory"))
    for name, names in blocks.items():
        part = {key: parts[key] for key in names}
        a, b = transform(part, x, tr), transform(part, x, te)
        for family in MODELS:
            pred[family+"_"+name] = predict(fit_model(family, a, train_y, seed), b)
    check_probs(pred, len(te))
    return pred


def evaluate(x, y, k, source, tiers):
    weights = {label: {} for label in TARGETS}
    splits = []
    for s, seed in enumerate(SEEDS):
        splits.append([])
        for tr, te in partitions(source, seed):
            splits[-1].append(te.tolist())
            pred = fit(x, y[tr, :4], tr, te, seed)
            pred["adapted_rule"] = -np.abs(tiers[te, None]-np.arange(4))
            cost = k[te, :4]
            for label in TARGETS:
                j = LANES.index(label)
                total, peak = int(cost[:, j].sum()), int(k[:, j].max())
                decisions = route(cost, pred, total, peak)
                decisions.update(baselines(cost, y[te, :4], total, peak))
                for name, w in decisions.items():
                    spent = (cost*w).sum()
                    if (not np.allclose(w.sum(1), 1) or (cost[w > 0] > peak).any()
                            or spent > total+1e-7 or (name != "oracle_cap" and abs(spent-total) > 1e-7)):
                        raise ValueError("Unmatched page budget")
                    if name not in weights[label]:
                        weights[label][name] = np.full((len(SEEDS), len(source), 4), np.nan)
                    weights[label][name][s, te] = w
    return weights, splits


def analyze(rows, x):
    source = np.array([r["dataset"] for r in rows])
    tasks = np.array([r["task"] for r in rows])
    # Both full controls have K=pages for reporting only. Neither is routable.
    events = ("truncated", "differs_from_full", "first_changed_vs_r083", "first_changed_vs_full")
    tables = {key: np.array([[r["results"][l][key] for l in LABELS] for r in rows])
              for key in ("correct", *events, *MEASURED)}
    tables["kv_MiB"] = tables.pop("live_visual_kv_mb")
    tables["k"] = np.array([r["k"]+[r["k"][-1]] for r in rows])
    y, k = tables["correct"][:, :5].astype(int), tables["k"][:, :5]
    tables["missed"] = np.zeros_like(tables["correct"])
    for j in range(3):
        tables["missed"][:, j] = (y[:, j] == 0) & y[:, j+1:4].any(1)
    choices = fixed_choices(rows)
    choices[CONTROL] = np.full(len(rows), LABELS.index(CONTROL))
    weights, splits = evaluate(x, y, k, source, choices["question_label"])
    resamples = bootstrap(source)
    fixed, points = {}, {}
    for name, choice in choices.items():
        metrics = summary(np.eye(len(LABELS))[choice][None], tables, tasks, source)[0]
        selected = (np.arange(len(rows)), choice)
        metrics["counts"] = {key: int(tables[key][selected].sum()) for key in (*events, "missed")}
        steps = int((tables["generated_tokens"][selected]-1).sum())
        metrics["decode_steps"] = steps
        metrics["tpot_ms"] = float(tables["decode_ms"][selected].sum()/steps) if steps else None
        fixed[name] = metrics
    for point, methods in weights.items():
        j = LANES.index(point)
        metrics, scores = {}, {}
        for name, w in methods.items():
            metrics[name], scores[name] = summary(w, tables, tasks, source)
        for name, score in scores.items():
            m = metrics[name]
            m["vs_fixed"] = paired(score, y[None, :, j], resamples)
            m["vs_random"] = paired(score, scores["random"], resamples)
            m["vs_rule"] = paired(score, scores["adapted_rule"], resamples)
            if name.split("_")[0] in MODELS:
                swap = (methods[name][:, np.arange(len(rows)) ^ 1] * y[None, :, :4]).sum(2)
                m["vs_pair_swap"] = paired(score, swap, resamples)
                m["vs_length"] = paired(score, scores[name.split("_")[0]+"_length"], resamples)
                if name.endswith("_dir"):
                    m["vs_semantic"] = paired(score, scores[name[:-4]], resamples)
        points[point] = dict(total=int(k[:, j].sum()), peak=int(k[:, j].max()), methods=metrics)
    a = tables["correct"][:, -1].astype(int)
    control = dict(different_generations=int(tables["differs_from_full"][:, -1].sum()),
                   only_all_pages=int((a > y[:, -1]).sum()), only_full=int((a < y[:, -1]).sum()),
                   vs_full=paired(a[None], y[None, :, -1], resamples))
    return dict(fixed=fixed, points=points, all_pages_audit=control, test_indices=splits,
                y=y.tolist(), k=k.tolist(), records=rows,
                first_changed_four=int(tables["first_changed_vs_r083"][:, :4].any(1).sum()),
                nonmonotone_four=int((np.diff(y[:, :4]) < 0).any(1).sum()))


def plot(report, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import fontManager

    fonts = {f.name for f in fontManager.ttflist}
    font = next((f for f in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "PingFang SC")
                 if f in fonts), None)
    lang = lambda zh, en: zh if font else en
    if font:
        plt.rcParams["font.family"] = font
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5.1), dpi=170)
    fig.subplots_adjust(left=.07, right=.975, top=.76, bottom=.22, wspace=.25)
    fig.text(.066, .91, lang("视觉召回预算与短答表现", "Visual recall budget and short answers"),
             weight="bold", size=17, color="#102f48")
    fig.text(.066, .84, "Qwen2.5-VL-7B-Instruct    /    " +
             lang("15 张图，30 道题，5 次按图分组交叉验证", "15 images, 30 questions, five grouped repeats"),
             size=10, color="#46647d")
    fixed = report["fixed"]
    navy, teal, red = "#21486c", "#008873", "#b74821"
    for ax in (left, right):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e0e6eb")
        ax.spines[["left", "right", "top"]].set_visible(False)
        ax.spines["bottom"].set_color("#ccd7df")
        ax.tick_params(length=0, pad=6, colors="#243f56")
    x = [fixed[l]["mean"]["kv_MiB"] for l in LANES]
    y = [100*fixed[l]["accuracy"] for l in LANES]
    left.plot(x, y, "o-", color=navy, label=lang("固定档及全量", "Fixed and Full"), lw=1.8)
    for xi, yi, label in zip(x, y, ("8.3%", "20%", "30%", "50%", "Full")):
        left.annotate(label, (xi, yi), xytext=(0, -17), textcoords="offset points", ha="center",
                      fontsize=8, color=navy)
    for name, label, color, marker in (
        ("lr_early", lang("浅层语义", "Early state"), teal, "D"),
        ("lr_early_dir", lang("浅层语义＋目录", "Early + scores"), red, "^"),
    ):
        pts = [report["points"][p]["methods"][name] for p in TARGETS]
        left.scatter([m["mean"]["kv_MiB"] for m in pts], [m["accuracy"]*100 for m in pts],
                     color=color, marker=marker, s=55, label=label, zorder=3)
    left.set_ylim(41, 93)
    left.set_ylabel(lang("答题正确率（%）", "Accuracy (%)"))
    left.set_xlabel(lang("平均视觉 KV 及目录占用（MiB）", "Mean visual KV and directory (MiB)"), labelpad=8)
    left.legend(frameon=False, fontsize=9, loc="lower right")
    for name, label, color, marker in (("ChartQA", "ChartQA", navy, "o"),
                                       ("TabMWP", "TabMWP", red, "s"), ("VQAv2", "VQA v2", teal, "^")):
        right.plot(range(5), [fixed[l]["by_source"][name]*10 for l in LANES],
                   marker=marker, color=color, label=label, lw=1.8)
    right.set_xticks(range(5), ["8.3%", "20%", "30%", "50%", "Full"])
    right.set_ylim(0, 10.5)
    right.set_ylabel(lang("各来源答对题数（每组 10 题）", "Correct answers per source (out of 10)"))
    right.set_xlabel(lang("固定视觉召回比例", "Fixed visual recall tier"), labelpad=8)
    right.legend(loc="lower right", frameon=False, ncol=3, fontsize=9)
    fig.text(.067, .038, lang("学习方法为逻辑回归，分别与固定 20%、30% 对齐总页数和峰值上限。"
                              "全量常驻使用原始完整缓存。占用不含模型权重和临时工作区。",
                              "Logistic policies match the total and peak cap at 20% and 30%. "
                              "Visual bytes exclude model weights and temporary buffers."), color="#46647d", size=9)
    fig.savefig(out, facecolor="white")
    plt.close(fig)


def run(root, out):
    rows, x, evidence = read_run(root)
    add_early(root, rows, x, evidence)
    with threadpool_limits(limits=1):
        report = analyze(rows, x)
    protocol = dict(
        scope="Exploratory only: 15 images / 30 questions, five grouped folds per repeat, one image per source per fold.",
        labels=LANES, control=CONTROL, targets=LANES[:4], seeds=SEEDS,
        scoring="Short-answer extraction then strict normalized whole-answer match. Truncation scores zero.",
        missed="Selected tier incorrect and at least one higher tier correct among the four recall tiers.",
        first_changed="Compare first generated IDs after EOS removal. Empty output is a distinct state.",
        inputs=("Question-only embeddings, normalized layer-3 input, 11 first-directory statistics, "
                "two semantic-directory fusions, log visual length. Early states and first group scores "
                "were checked for identical values at R083 and R50 before use."),
        budget="Exact fold K at pilot-wide fixed peak. Random uses uniform feasible marginals. Only oracle_cap may underspend.",
        timing=("Second turn only. TTFT includes visual routing. E2E includes turn closure. TPOT is total decode_ms "
                "divided by sum(generated_tokens including EOS minus one per question). Offline adaptive replay "
                "excludes budget prediction, allocation and turn one. No deployed adaptive speedup measured."),
        memory="kv_MiB is live_visual_kv_mb, already including directory. F uses full residency and no PCIe recall.",
        bootstrap="95% paired intervals in percentage points, 5000 within-source image draws on mean held-out outcomes. No refits.",
        sklearn=sklearn.__version__, numpy=np.__version__)
    out.parent.mkdir(exist_ok=True, parents=True)
    atomic_json(out, dict(protocol=protocol, evidence=evidence, **report))
    plot(report, out.with_suffix(".png"))
    print("Fixed", {key: r["correct"] for key, r in report["fixed"].items()})
    for point in TARGETS:
        print(point, {key: r["correct"] for key, r in report["points"][point]["methods"].items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=Path("outputs/ch4_probe/instruct7b.json"))
    args = parser.parse_args()
    run(args.root, args.out)
