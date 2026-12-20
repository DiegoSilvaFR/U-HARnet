#!/usr/bin/env python3
"""Information--alignment map (Theorem 1): kappa (x) versus rho (y).

Reads figures/kappa_rho_summary.csv produced by kappa_rho_analysis.py and
draws one panel per ranking strategy (rows) and fine-tuning regime (columns).
Each point is one dataset (color) and HR head (marker), with 95% subject
bootstrap intervals. Gray curves are constant relative improvement
100 * Delta / R_all = 100 * rho * kappa, labelled once (in %) in the top-right panel.
At 0%, HAR entropy and motion intensity do not depend on the HR head; they are
drawn once per dataset with a hexagon.

The figure is drawn at its printed width (default 7.16 in, an IEEE two-column
figure*), so that its text keeps the sizes set below in print. Intervals are
thin and translucent and drawn behind all markers; an interval that leaves the
kappa axis ends in a small arrowhead at the panel edge. Settings in which no
information was detected (rho undefined) are drawn hollow on rho = 0, and only
then does the legend show them.

By Corollary 1, logistic alignment cannot change kappa: comparing the
"Raw HR" and "Aligned HR" rows, points should move vertically only.

Usage (repository root):
    python plot_information_alignment_map.py
    python plot_information_alignment_map.py --rows raw_hr /logistic_hr \
        --summary figures/kappa_rho_summary.csv --output-dir figures

Outputs: information_alignment_map.pdf / .png
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

# Categorical slots 1-5 of the validated reference palette (fixed order).
DATASET_COLORS = OrderedDict([
    ("CAPTURE-24", "#2a78d6"),
    ("HARTH", "#eb6834"),
    ("PAMAP2", "#1baf7a"),
    ("REALWORLD", "#eda100"),
    ("USC-HAD", "#e87ba4"),
])
HEAD_MARKERS = OrderedDict([
    ("gaussian", ("o", "Gaussian NLL")),
    ("student_t", ("s", "Student-t NLL")),
    ("mc_dropout", ("^", "MC Dropout")),
    ("CE", ("D", "CE (0% only)")),
])
SHARED_MARKER, SHARED_LABEL = "h", "Same for all heads (0%)"
ROW_LABELS = OrderedDict([
    ("raw_hr", "Raw HR\nuncertainty"),
    ("/logistic_hr", "Aligned HR\nuncertainty"),
    ("/har_entropy", "HAR\nentropy"),
    ("/fusion", "Fusion"),
    ("motion", "Motion\nintensity"),
])
SHARED_AT_ZERO = {"/har_entropy", "/logistic_har_entropy", "motion"}
DEPTHS = (0, 25, 100)
TITLES = {0: "Frozen encoder (0%)", 25: "Partial fine-tuning (25%)", 100: "Full fine-tuning (100%)"}
INK, MUTED, CURVE = "#222222", "#6b6b6b", "#d0d0cc"
BASE, SMALL = 8, 7          # font sizes in print (pt): titles/labels, ticks/legend/notes
MARKER_SIZE = {"o": 4.4, "s": 4.0, "^": 4.6, "D": 3.6, "h": 4.8}
ISO_LEVELS = (-0.6, -0.4, -0.2, 0.2, 0.4, 0.6)


def _detected(value) -> bool:
    """Read the information_detected column whether pandas parsed it or not."""
    return str(value).strip().lower() in {"true", "1", "1.0"}


def load_points(summary: Path, rows, no_ce=False) -> pd.DataFrame:
    df = pd.read_csv(summary)
    if no_ce:
        df = df[df["head"] != "CE"]
    df = df[df["strategy"].isin(rows)].copy()
    # At 0%, entropy and motion are identical for every head: plot them once.
    zero_shared = (df["fine_tuning_pct"] == 0) & df["strategy"].isin(SHARED_AT_ZERO)
    df = pd.concat([df[~zero_shared],
                    df[zero_shared].drop_duplicates(["dataset", "fine_tuning_pct", "strategy"])])
    if df.empty:
        raise SystemExit("No rows to plot: check --summary and --rows.")
    df["detected"] = df["information_detected"].map(_detected)
    return df


def draw_iso_curves(ax, x_max, y_lim, label):
    x = np.linspace(1e-3, x_max, 400)
    for d in ISO_LEVELS:
        y = d / x
        ok = np.abs(y) <= y_lim
        ax.plot(x[ok], y[ok], color=CURVE, lw=0.6, zorder=0)
        if label:
            # Label each curve where it meets the top or bottom of the panel
            # (the sign is given by the half of the panel).
            y_edge = np.sign(d) * (y_lim - 0.04)
            text = f"{100 * d:.0f}".replace("-", "\u2212")   # in %, as the caption says
            ax.text(d / y_edge, y_edge, text, fontsize=SMALL, color=MUTED, ha="center",
                    va="top" if d > 0 else "bottom", zorder=0)


def make_figure(df, rows, fig_width=7.16, x_max=1.3, y_lim=None):
    if y_lim is None:
        reach = np.nanmax(np.abs(df.loc[df["detected"], ["rho_lo", "rho_hi"]].to_numpy()))
        y_lim = max(1.0, float(reach)) + 0.06
    plt.rcParams.update({"font.family": "serif",
                         "font.serif": ["DejaVu Serif", "Times New Roman", "serif"],
                         "font.size": BASE, "pdf.fonttype": 42, "ps.fonttype": 42})
    n_rows = len(rows)
    fig, axes = plt.subplots(n_rows, 3, figsize=(fig_width, 1.2 * n_rows + 0.95),
                             sharex=True, sharey=True, squeeze=False)
    for r, strategy in enumerate(rows):
        for c, depth in enumerate(DEPTHS):
            ax = axes[r, c]
            draw_iso_curves(ax, x_max, y_lim, label=(r == 0 and c == len(DEPTHS) - 1))
            ax.axhline(0, color=MUTED, lw=0.5, zorder=1)
            sub = df[(df["strategy"] == strategy) & (df["fine_tuning_pct"] == depth)]
            shared = depth == 0 and strategy in SHARED_AT_ZERO
            for _, row in sub.iterrows():          # intervals first, all behind the markers
                color = DATASET_COLORS.get(row["dataset"], "#888888")
                y = row["rho"] if row["detected"] else 0.0
                ax.plot([max(row["rel_kappa_lo"], 0), min(row["rel_kappa_hi"], x_max)], [y, y],
                        color=color, lw=0.7, alpha=0.5, solid_capstyle="butt", zorder=2)
                if row["rel_kappa_hi"] > x_max:
                    ax.plot(x_max, y, marker=">", ms=3, color=color, alpha=0.8,
                            clip_on=False, zorder=2)
                if row["detected"] and np.isfinite(row["rho_lo"]):
                    ax.plot([row["rel_kappa"]] * 2, [row["rho_lo"], row["rho_hi"]],
                            color=color, lw=0.7, alpha=0.5, solid_capstyle="butt", zorder=2)
            for _, row in sub.iterrows():
                color = DATASET_COLORS.get(row["dataset"], "#888888")
                marker = SHARED_MARKER if shared else HEAD_MARKERS.get(row["head"], ("o", ""))[0]
                detected = row["detected"]
                ax.plot(row["rel_kappa"], row["rho"] if detected else 0.0, marker=marker,
                        ms=MARKER_SIZE.get(marker, 4.4), ls="none",
                        mfc=color if detected else "white", mec=INK if detected else color,
                        mew=0.4 if detected else 1.0, zorder=3)
            ax.set_xlim(0, x_max)
            ax.set_ylim(-y_lim, y_lim)
            ax.set_xticks([0, 0.4, 0.8, 1.2])
            ax.set_yticks([-1, -0.5, 0, 0.5, 1])
            ax.grid(False)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color(MUTED)
                ax.spines[side].set_linewidth(0.6)
            ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=SMALL, length=2.5, width=0.6)
            if r == 0:
                ax.set_title(TITLES[depth], fontsize=BASE, fontweight="bold", pad=5)
            if c == 0:
                ax.set_ylabel(ROW_LABELS[strategy], fontsize=BASE)

    present = set(df["dataset"])
    handles = [Line2D([], [], marker="o", ls="none", mfc=col, mec=INK, mew=0.4, ms=5, label=name)
               for name, col in DATASET_COLORS.items() if name in present]
    heads_present = set(df["head"])
    marker_handles = [Line2D([], [], marker=m, ls="none", mfc="#bdbdbd", mec=INK, mew=0.4,
                             ms=MARKER_SIZE[m] + 0.6, label=lab)
                      for h, (m, lab) in HEAD_MARKERS.items() if h in heads_present]
    if (df["fine_tuning_pct"].eq(0) & df["strategy"].isin(SHARED_AT_ZERO)).any():
        marker_handles.append(Line2D([], [], marker=SHARED_MARKER, ls="none", mfc="#bdbdbd",
                                     mec=INK, mew=0.4, ms=MARKER_SIZE[SHARED_MARKER] + 0.6,
                                     label=SHARED_LABEL))
    if not df["detected"].all():
        marker_handles.append(Line2D([], [], marker="o", ls="none", mfc="white", mec=MUTED,
                                     mew=1.0, ms=5, label=r"No information detected ($\hat\rho$ undefined)"))
    fig.subplots_adjust(left=0.125, right=0.99, top=0.955, bottom=0.15, hspace=0.14, wspace=0.07)
    # Shared axes: one label per axis for the whole grid.
    fig.supylabel(r"alignment $\hat\rho$", x=0.005, fontsize=BASE)
    fig.supxlabel(r"information $\hat\kappa$ (relative to $R_{\mathrm{all}}$)", x=0.557, y=0.083,
                  fontsize=BASE)
    for hs, y in ((handles, 0.033), (marker_handles, 0.003)):
        fig.legend(handles=hs, loc="lower center", ncol=len(hs), bbox_to_anchor=(0.55, y),
                   frameon=False, fontsize=SMALL, columnspacing=1.3, handletextpad=0.3,
                   borderaxespad=0)
    return fig


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--summary", type=Path, default=Path("figures/kappa_rho_summary.csv"))
    ap.add_argument("--output-dir", type=Path, default=Path("figures"))
    ap.add_argument("--rows", nargs="*", default=["raw_hr", "/logistic_hr", "/har_entropy", "motion"],
                    choices=list(ROW_LABELS), help="Strategies to show, one row each.")
    ap.add_argument("--no-ce", action="store_true", help="Omit the 0%% CE baseline.")
    ap.add_argument("--fig-width", type=float, default=7.16,
                    help="Printed width in inches (default 7.16, IEEE figure*).")
    ap.add_argument("--xlim", type=float, default=1.3,
                    help="Upper kappa limit (default 1.3); longer intervals end in an arrowhead.")
    ap.add_argument("--ylim", type=float, default=None,
                    help="Symmetric rho axis limit (default: just past the widest interval, at least 1).")
    args = ap.parse_args(argv)

    df = load_points(args.summary, args.rows, args.no_ce)
    fig = make_figure(df, args.rows, args.fig_width, args.xlim, args.ylim)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = args.output_dir / "information_alignment_map"
    for ext in ("pdf", "png"):
        fig.savefig(stem.with_suffix("." + ext), dpi=400, facecolor="white", bbox_inches="tight",
                    pad_inches=0.02)
    plt.close(fig)
    print("Created:", stem.with_suffix(".pdf"), stem.with_suffix(".png"), sep="\n  ")


if __name__ == "__main__":
    main()
