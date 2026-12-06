#!/usr/bin/env python3
"""Render publication-quality Chapter 3 figures (Fig P1 & Fig 3.5) from experiment CSV outputs."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def plot_fig_p1(out_dir: Path) -> None:
    csv_a = out_dir / "fig_p1_part_a_multiturn_cliff.csv"
    csv_b = out_dir / "fig_p1_part_b_mrope_drift.csv"
    if not csv_a.exists() or not csv_b.exists():
        print(f"[Plot] Skipping Fig P1 (missing CSVs under {out_dir})")
        return

    df_a = pd.read_csv(csv_a)
    df_b = pd.read_csv(csv_b)
    turn_cols = [c for c in df_a.columns if c.startswith("Turn ") and c.endswith("(%)")]

    sns.set_theme(style="whitegrid", font_scale=1.05)
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8), dpi=180)

    # Panel (a): Multi-turn accuracy cliff across turns
    ax0 = axes[0]
    turns_x = list(range(1, len(turn_cols) + 1))
    markers = ["o", "s", "^", "D", "*"]
    for idx, row in df_a.iterrows():
        ys = [float(row[c]) for c in turn_cols]
        is_ours = "Ours" in str(row["Method"])
        ax0.plot(
            turns_x,
            ys,
            marker=markers[idx % len(markers)],
            linewidth=2.8 if is_ours else 1.8,
            markersize=8 if is_ours else 6,
            label=str(row["Method"]),
        )
    ax0.set_title("(a) Multi-Turn Cross-Region Accuracy Cliff", fontweight="bold")
    ax0.set_xlabel("Conversation Turn")
    ax0.set_ylabel("Accuracy / ANLS (%)")
    ax0.set_xticks(turns_x)
    ax0.set_ylim(-5, 108)
    ax0.legend(loc="lower left", fontsize=8.5, frameon=True)

    # Panel (b): Strict Iso-16% Budget M-RoPE 2D grounding drift (3 or 4 bars)
    ax1 = axes[1]
    palette = ["#2b6cb0", "#e53e3e", "#dd6b20", "#2f855a"]
    colors = palette[: len(df_b)] if len(df_b) >= 4 else ["#2b6cb0", "#e53e3e", "#2f855a"][: len(df_b)]
    bars = ax1.bar(
        range(len(df_b)),
        df_b["Avg Acc (%)"].astype(float),
        color=colors,
        width=0.55,
        edgecolor="#222222",
    )
    ax1.set_title("(b) Iso-Budget M-RoPE 2D Grounding Probe", fontweight="bold")
    ax1.set_xticks(range(len(df_b)))
    ax1.set_xticklabels(df_b["Method"], rotation=14, ha="right", fontsize=8.2)
    ax1.set_ylabel("2D Grounding Point-in-Box Acc (%)")
    ax1.set_ylim(0, 118)
    has_eta = "eta_GPU (%)" in df_b.columns
    for idx, bar in enumerate(bars):
        h = bar.get_height()
        lbl = f"{h:.1f}%"
        if has_eta:
            eta_v = float(df_b.iloc[idx]["eta_GPU (%)"])
            lbl = f"{h:.1f}%\n(eta={eta_v:.1f}%)"
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 2.0, lbl, ha="center", fontsize=8.2)

    fig.tight_layout()
    fig.savefig(out_dir / "fig_p1_motivation.png", bbox_inches="tight")
    fig.savefig(out_dir / "fig_p1_motivation.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[Plot] Saved {out_dir / 'fig_p1_motivation.png'}")


def plot_fig_3_5(out_dir: Path) -> None:
    csv_path = out_dir / "fig_3_5_sensitivity_grid.csv"
    if not csv_path.exists():
        print(f"[Plot] Skipping Fig 3.5 (missing {csv_path})")
        return

    df = pd.read_csv(csv_path)
    piv_acc = df.pivot(index="rho_a (%)", columns="rho_r (%)", values="Avg Acc (%)")
    piv_eta = df.pivot(index="rho_a (%)", columns="rho_r (%)", values="eta_GPU (%)")

    sns.set_theme(style="white", font_scale=1.05)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=180)

    sns.heatmap(
        piv_acc,
        annot=True,
        fmt=".1f",
        cmap="YlGnBu",
        ax=axes[0],
        cbar_kws={"label": "Avg Acc (%)"},
    )
    axes[0].set_title(r"(a) Accuracy vs. Anchor ($\rho_a$) & Route ($\rho_r$)", fontweight="bold")
    axes[0].set_xlabel(r"Routing Ratio $\rho_r$ (%)")
    axes[0].set_ylabel(r"Spatial Anchor Ratio $\rho_a$ (%)")

    sns.heatmap(
        piv_eta,
        annot=True,
        fmt=".1f",
        cmap="OrRd",
        ax=axes[1],
        cbar_kws={"label": r"GPU Active Visual KV $\eta_{\mathrm{GPU}}$ (%)"},
    )
    axes[1].set_title(r"(b) Live GPU Visual KV Footprint $\eta_{\mathrm{GPU}}$ (%)", fontweight="bold")
    axes[1].set_xlabel(r"Routing Ratio $\rho_r$ (%)")
    axes[1].set_ylabel(r"Spatial Anchor Ratio $\rho_a$ (%)")

    fig.tight_layout()
    fig.savefig(out_dir / "fig_3_5_sensitivity_heatmap.png", bbox_inches="tight")
    fig.savefig(out_dir / "fig_3_5_sensitivity_heatmap.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[Plot] Saved {out_dir / 'fig_3_5_sensitivity_heatmap.png'}")


def plot_all_ch3_figures(out_dir: Path) -> None:
    plot_fig_p1(out_dir)
    plot_fig_3_5(out_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Chapter 3 figures from CSV outputs.")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/ch3_cpu_verify"))
    args = parser.parse_args()
    plot_all_ch3_figures(args.out_dir)


if __name__ == "__main__":
    main()
