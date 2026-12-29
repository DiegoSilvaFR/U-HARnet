#!/usr/bin/env python3
"""Information--alignment figures (Theorem 1).

Reads figures/kappa_rho_summary.csv produced by kappa_rho_analysis.py and writes
three figures to --output-dir:

  alignment_heatmap.{pdf,png}
      Fig. 5 of the paper. Alignment rho of every setting, in the same rows and
      columns as the AURC heatmap of Fig. 4 (plot_aurc_improvement_heatmap.py):
      head blocks (Gaussian, Student-t, MC Dropout, CE), score rows (raw HR,
      motion, aligned HR, HAR entropy), regime blocks and datasets. The colour
      shows only what can be compared across cells: the sign of rho (blue:
      favorable, red: inverse) and whether its 95% subject-bootstrap interval
      excludes 0 (dark) or not (light). The magnitude of rho also depends on the
      distribution of the error probability (Supplement, "Range of the Alignment
      Term"), so it is printed in each cell in percent but not encoded by colour.
      --heatmap-style continuous restores the diverging colour scale, with dots
      for intervals that exclude 0. Settings without detected information
      (rho undefined) are gray and marked "n.d.". Canvas width, cell size, gaps
      and fonts are those of plot_aurc_improvement_heatmap.py, so that both
      figures print alike when they are included at the same width; keep the two
      in step.

  information_by_score.{pdf,png}
      Supplementary figure. Information kappa of every setting, one strip per
      score, coloured by dataset; the black bar is the median over the HR-head
      settings (the CE reference, drawn as diamonds, is left out of the median).

  information_alignment_map.{pdf,png}   (skipped with --no-map)
      kappa versus rho map with 95% intervals, described below. Not used in the
      paper; kept for inspection.

The map draws one panel per ranking strategy (rows) and fine-tuning regime (columns).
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

The strip and the map are drawn at their printed width (--fig-width, default
7.16 in). The heatmap is drawn on the 13.5 in canvas of the AURC heatmap
(--heatmap-width) and scaled down by LaTeX, like that figure.

Usage (repository root):
    python plot_information_alignment_map.py
    python plot_information_alignment_map.py --summary figures/kappa_rho_summary.csv \
        --output-dir figures --no-map
    python plot_information_alignment_map.py --rows raw_hr /logistic_hr   # map rows only

Outputs: alignment_heatmap, information_by_score, information_alignment_map (.pdf/.png)
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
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
TITLES = {0: "Heads-only fine-tuning (0%)", 25: "Partial fine-tuning (25%)", 100: "Full fine-tuning (100%)"}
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


def make_map_figure(df, rows, fig_width=7.16, x_max=1.3, y_lim=None):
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


# ----------------------------------------------------------------------------
# Fig. 5: alignment heatmap in the layout of Fig. 4
# ----------------------------------------------------------------------------
HEAT_ROWS = [("raw_hr", "Raw HR"), ("motion", "Motion Baseline"),
             ("/logistic_hr", "Aligned HR"), ("/har_entropy", "HAR entropy")]
CE_ROWS = [("raw_hr", "Raw CE"), ("/logistic_hr", "Aligned CE")]
HEAD_BLOCKS = [("gaussian", "Gaussian NLL"), ("student_t", "Student-t NLL"),
               ("mc_dropout", "MC Dropout"), ("CE", "CE (0% only)")]
MISSING = "#E9E9E9"
# Orientation colours: (sign of rho, interval excludes 0) -> (cell, text, legend entry).
ORIENTATION = OrderedDict([
    ((-1, True), ("#B2182B", "white", r"Inverse ($\hat{\rho}<0$), 95% CI excludes 0")),
    ((-1, False), ("#F9CDB8", "#222222", "Inverse, 95% CI includes 0")),
    ((1, False), ("#C5DFEE", "#222222", "Favorable, 95% CI includes 0")),
    ((1, True), ("#2166AC", "white", r"Favorable ($\hat{\rho}>0$), 95% CI excludes 0")),
])
# Vertical layout of the AURC heatmap in inches (its 19-row, 8.85 in tall figure).
# Fixed lengths, not figure fractions: this heatmap has fewer rows, and its cells,
# margins and colour bar must still come out at the same size.
ROW_IN, GROUP_GAP = 0.3228, 0.22                 # row height; gap between heads (in rows)
TOP_IN, BOTTOM_IN = 0.646, 1.859                 # margins above and below the cells
CBAR_Y_IN, CBAR_H_IN, NOTE_Y_IN = 0.699, 0.195, -0.106
BOTTOM_KEY_IN, KEY_Y_IN = 0.93, 0.02             # same, with the colour key of the orientation style


def _style():
    plt.rcParams.update({"font.family": "serif",
                         "font.serif": ["DejaVu Serif", "Times New Roman", "serif"],
                         "mathtext.fontset": "dejavuserif",
                         "font.size": BASE, "pdf.fonttype": 42, "ps.fonttype": 42})


def load_summary(summary: Path) -> pd.DataFrame:
    df = pd.read_csv(summary)
    df["detected"] = df["information_detected"].map(_detected)
    return df


def cell_value(df, head, strategy, depth, dataset):
    """One summary row, or None. At 0%, entropy and motion are shared by all heads."""
    hit = df[(df["head"] == head) & (df["strategy"] == strategy)
             & (df["fine_tuning_pct"] == depth) & (df["dataset"] == dataset)]
    if hit.empty and depth == 0 and strategy in SHARED_AT_ZERO:
        hit = df[(df["strategy"] == strategy) & (df["fine_tuning_pct"] == 0)
                 & (df["dataset"] == dataset)]
    return None if hit.empty else hit.iloc[0]


def make_heatmap_figure(df, fig_width=13.5, vmax=80.0, style="orientation"):
    """Alignment heatmap (100 * rho, in %) in the layout of
    plot_aurc_improvement_heatmap.make_heatmap. style "orientation" colours the
    sign of rho and whether its interval excludes 0; "continuous" colours the
    value itself (vmax in %), which invites comparisons of magnitude."""
    if style not in ("orientation", "continuous"):
        raise ValueError(f"unknown heatmap style: {style}")
    by_sign = style == "orientation"
    bottom_in = BOTTOM_KEY_IN if by_sign else BOTTOM_IN
    plt.rcParams.update({"font.family": "serif",
                         "font.serif": ["DejaVu Serif", "Times New Roman", "serif"],
                         "mathtext.fontset": "dejavusans",
                         "font.size": 9, "pdf.fonttype": 42, "ps.fonttype": 42})
    datasets = [d for d in DATASET_COLORS if d in set(df["dataset"])]
    heads = set(df["head"])
    n = len(datasets)

    # Rows, with a true blank space between the HR-head blocks.
    rows, blocks, y = [], [], 0.0
    for head, head_label in HEAD_BLOCKS:
        if head not in heads:
            continue
        if rows:
            y += GROUP_GAP
        centers = []
        for strategy, row_label in (CE_ROWS if head == "CE" else HEAT_ROWS):
            rows.append((head, strategy, row_label, y))
            centers.append(y)
            y += 1
        blocks.append((head_label, float(np.mean(centers))))

    cells_in = y * ROW_IN
    fig_h = TOP_IN + cells_in + bottom_in
    fig, axes = plt.subplots(1, len(DEPTHS), figsize=(fig_width, fig_h), sharey=True)
    cmap = plt.get_cmap("RdBu")                  # negative red, positive blue
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    undetected = False
    for b, (ax, depth) in enumerate(zip(axes, DEPTHS)):
        ax.set_title(TITLES[depth], fontsize=11.5, fontweight="bold", pad=9)
        for head, strategy, _, yc in rows:
            for j, dataset in enumerate(datasets):
                q = cell_value(df, head, strategy, depth, dataset)
                known = q is not None and q["detected"] and np.isfinite(q["rho"])
                if known:
                    rho_pct = 100 * float(q["rho"])
                    excludes_0 = bool(q["rho_lo"] > 0 or q["rho_hi"] < 0)
                    label = f"{rho_pct:+.0f}".replace("-", "\u2212")
                    if by_sign:
                        face, color, _ = ORIENTATION[(1 if rho_pct > 0 else -1, excludes_0)]
                    else:
                        face = cmap(norm(rho_pct))
                        color = "white" if abs(rho_pct) >= vmax * 0.56 else "#222222"
                else:
                    undetected |= q is not None
                    face, label, color = MISSING, "\u2013" if q is None else "n.d.", "#888888"
                ax.add_patch(Rectangle((j - 0.5, yc - 0.5), 1, 1, facecolor=face,
                                       edgecolor="white", linewidth=0.85))
                ax.text(j, yc, label, ha="center", va="center", fontsize=7.7, color=color)
                if known and excludes_0 and not by_sign:
                    # One style on every background: plain dark dot.
                    ax.plot(j + 0.34, yc - 0.30, marker="o", markersize=3.2,
                            markerfacecolor="#111111", markeredgewidth=0,
                            linestyle="none", zorder=5)
        ax.set_xlim(-0.5, n - 0.5)
        ax.set_ylim(y - 0.5, -0.5)
        ax.set_xticks(np.arange(n))
        ax.set_xticklabels(datasets, fontsize=8.4, rotation=28, ha="right",
                           rotation_mode="anchor")
        ax.set_yticks([yc for *_, yc in rows])
        if b == 0:
            ax.set_yticklabels([row_label for _, _, row_label, _ in rows], fontsize=8.8)
            for head_label, yc in blocks:
                ax.text(-0.425, yc, head_label, transform=ax.get_yaxis_transform(),
                        ha="right", va="center", fontsize=9.6)
        ax.tick_params(axis="x", length=0, pad=3)
        ax.tick_params(axis="y", length=0, pad=2, labelleft=(b == 0))
        for spine in ax.spines.values():
            spine.set_visible(False)

    fig.subplots_adjust(left=0.285, right=0.987, top=1 - TOP_IN / fig_h,
                        bottom=bottom_in / fig_h, wspace=0.24)
    if by_sign:
        handles = [Rectangle((0, 0), 1, 1, facecolor=face, edgecolor="none", label=text)
                   for face, _, text in ORIENTATION.values()]
        if undetected:
            handles.append(Rectangle((0, 0), 1, 1, facecolor=MISSING, edgecolor="none",
                                     label="n.d.: no information detected"))
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.555, KEY_Y_IN / fig_h),
                   ncol=len(handles), frameon=False, fontsize=10.5, handlelength=1.4,
                   handleheight=1.0, columnspacing=1.3, handletextpad=0.5, borderaxespad=0)
        return fig
    cax = fig.add_axes((0.32, CBAR_Y_IN / fig_h, 0.56, CBAR_H_IN / fig_h))
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
    cb.set_label(r"Alignment $\hat{\rho}$ (%): negative = inverse orientation, "
                 "positive = favorable orientation", fontsize=9, labelpad=4)
    cb.ax.tick_params(labelsize=8, length=3)
    cb.outline.set_linewidth(0.5)
    note = "\u25CF  95% subject-level bootstrap interval of $\\hat{\\rho}$ excludes 0"
    if undetected:
        note += "  \u00b7  n.d.: no information detected"
    fig.text(0.5, NOTE_Y_IN / fig_h, note, fontsize=7.5, ha="center", color="#333333")
    return fig


# ----------------------------------------------------------------------------
# Supplementary: information of every setting, one strip per score
# ----------------------------------------------------------------------------
STRIP_ORDER = [("raw_hr", "Raw HR"), ("motion", "Motion Baseline"),
               ("/logistic_hr", "Aligned HR"), ("/har_entropy", "HAR entropy")]


def make_information_strip(df, fig_width=7.16):
    _style()
    pts = load_points_frame(df, [s for s, _ in STRIP_ORDER])
    fig, ax = plt.subplots(figsize=(fig_width, 2.3))
    rng = np.random.default_rng(0)
    for i, (strategy, _) in enumerate(STRIP_ORDER):
        sub = pts[pts["strategy"] == strategy]
        for _, q in sub.iterrows():
            marker = "D" if q["head"] == "CE" else "o"
            ax.plot(i + rng.uniform(-0.2, 0.2), q["rel_kappa"], marker, ms=3.3 if marker == "o" else 3.0,
                    color=DATASET_COLORS.get(q["dataset"], "#888888"), mec="white", mew=0.3, zorder=3)
        med = sub.loc[sub["head"] != "CE", "rel_kappa"].median()
        ax.plot([i - 0.3, i + 0.3], [med, med], color="black", lw=1.4, zorder=4)
        ax.text(i + 0.33, med, f"{med:.2f}", va="center", ha="left", fontsize=SMALL, color=INK)
    ax.axhline(0, color=MUTED, lw=0.6, zorder=1)
    ax.set_xticks(range(len(STRIP_ORDER)))
    ax.set_xticklabels([label for _, label in STRIP_ORDER], fontsize=BASE)
    ax.set_xlim(-0.5, len(STRIP_ORDER) - 0.5)
    ax.set_ylim(0, 1.25)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_ylabel("information $\\hat\\kappa$\n(relative to $R_{\\mathrm{all}}$)", fontsize=BASE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(labelsize=SMALL, length=2.5, width=0.6)
    handles = [Line2D([], [], marker="o", ls="none", color=col, mec="white", mew=0.3, ms=5, label=name)
               for name, col in DATASET_COLORS.items() if name in set(pts["dataset"])]
    if (pts["head"] == "CE").any():
        handles.append(Line2D([], [], marker="D", ls="none", color="#9a9a9a", ms=4,
                              label="CE reference (0%)"))
    handles.append(Line2D([], [], color="black", lw=1.4, label="median over HR heads"))
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False,
               fontsize=SMALL, bbox_to_anchor=(0.55, 1.0), columnspacing=1.1, handletextpad=0.3)
    fig.subplots_adjust(left=0.11, right=0.99, top=0.86, bottom=0.13)
    return fig


def load_points_frame(df, rows):
    """Like load_points, from an already loaded summary (one point per shared 0% setting)."""
    df = df[df["strategy"].isin(rows)].copy()
    zero_shared = (df["fine_tuning_pct"] == 0) & df["strategy"].isin(SHARED_AT_ZERO)
    return pd.concat([df[~zero_shared],
                      df[zero_shared].drop_duplicates(["dataset", "fine_tuning_pct", "strategy"])])


def save(fig, stem: Path, dpi=400, pad_inches=0.02):
    for ext in ("pdf", "png"):
        fig.savefig(stem.with_suffix("." + ext), dpi=dpi, facecolor="white", bbox_inches="tight",
                    pad_inches=pad_inches)
    plt.close(fig)
    print("Created:", stem.with_suffix(".pdf"), stem.with_suffix(".png"), sep="\n  ")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--summary", type=Path, default=Path("figures/kappa_rho_summary.csv"))
    ap.add_argument("--output-dir", type=Path, default=Path("figures"))
    ap.add_argument("--rows", nargs="*", default=["raw_hr", "/logistic_hr", "/har_entropy", "motion"],
                    choices=list(ROW_LABELS), help="Map only: strategies to show, one row each.")
    ap.add_argument("--no-ce", action="store_true", help="Map only: omit the 0%% CE baseline.")
    ap.add_argument("--no-map", action="store_true", help="Skip the kappa-rho map (not used in the paper).")
    ap.add_argument("--fig-width", type=float, default=7.16,
                    help="Strip and map: printed width in inches (default 7.16, IEEE figure*).")
    ap.add_argument("--heatmap-width", type=float, default=13.5,
                    help="Heatmap: canvas width in inches (default 13.5, as in the AURC heatmap).")
    ap.add_argument("--vmax", type=float, default=80.0,
                    help="Heatmap colour limit for |rho| in %% (default 80; continuous style only).")
    ap.add_argument("--heatmap-style", choices=("orientation", "continuous"), default="orientation",
                    help="Heatmap colours: sign of rho and whether its interval excludes 0 "
                         "(default), or the value of rho.")
    ap.add_argument("--xlim", type=float, default=1.3,
                    help="Map only: upper kappa limit (default 1.3); longer intervals end in an arrowhead.")
    ap.add_argument("--ylim", type=float, default=None,
                    help="Map only: symmetric rho limit (default: just past the widest interval, at least 1).")
    args = ap.parse_args(argv)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = load_summary(args.summary)
    save(make_heatmap_figure(summary, args.heatmap_width, args.vmax, args.heatmap_style),
         args.output_dir / "alignment_heatmap", dpi=360, pad_inches=0.06)
    save(make_information_strip(summary, args.fig_width), args.output_dir / "information_by_score")
    if not args.no_map:
        df = load_points(args.summary, args.rows, args.no_ce)
        save(make_map_figure(df, args.rows, args.fig_width, args.xlim, args.ylim),
             args.output_dir / "information_alignment_map")


if __name__ == "__main__":
    main()
