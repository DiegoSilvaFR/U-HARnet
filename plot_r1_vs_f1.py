#!/usr/bin/env python3
"""Plot mean Macro-R@1 versus mean classification macro-F1 from HAR results JSONs.

Examples
--------
python plot_r1_vs_f1.py results_capture24.json results_harth.json \
    results_pamap.json results_realworld.json results_usc.json \
    --output-dir figures

Input layout (no conversion needed)
-----------------------------------
zero_shot.finetuned_{depth}_results.{method}.by_subject.{user}.Macro-R@1
classification.finetuned_0_results.{evaluation_id}.{method}.macro_f1
classification.finetuned_{25,100}_results.{method}.{evaluation_id}.macro_f1

Each data point corresponds to one configuration, not one participant or fold.
Coordinates are arithmetic means and errors are unweighted *sample SDs*
(ddof=1), not standard errors/confidence intervals.
Original frozen-encoder baseline (0%) appears once.
Main figure (paper Fig. 3): one panel per dataset in a single row. Color and
shape encode the HR head, open markers are partial (25%) and filled markers full
(100%) fine-tuning, and the star with gray lines is the original encoder (0%).
Every marker sits at its exact mean, and axis ranges differ between panels.
Optional all-in-one figure (--single-panel): marker fill+shape encode method,
dataset-colored marker outlines identify each dataset, and size encodes depth.
No per-point labels or error bars on either plot.
Retrieval uses per-subject Macro-R@1. Classification macro-F1 uses its own
LOSO evaluation units. Means and sample SDs are computed independently.

Outputs
-------
Publication PNG/PDF figures and a CSV containing the subject-level mean,
sample SD, n and aggregation unit for Macro-R@1 and macro-F1.
Output filenames retain the legacy r1_vs_macro_f1 prefix for compatibility.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, MaxNLocator

METHODS = {
    "gaussian":   {"label": "Gaussian NLL",  "color": "#D95F02", "marker": "p"},
    "student_t":  {"label": "Student-t NLL", "color": "#7B52AB", "marker": "h"},
    "mc_dropout": {"label": "MC Dropout",    "color": "#009E91", "marker": "D"},
}
ORIGINAL = {"label": "Original encoder", "color": "#757575", "marker": "*"}
AREA = {0: 160, 25: 78, 100: 145}
# Styles of the five-panel figure: (label, color, marker, marker area).
PANEL_HEADS = {
    "gaussian":   ("Gaussian",              "#D95F02", "o", 30),
    "student_t":  ("Student-$t$",           "#7B52AB", "s", 30),
    "mc_dropout": ("MC Dropout (MSE loss)", "#00857A", "D", 25),
}
PANEL_ORIGINAL = {"label": "Heads-only (original encoder)", "color": "#555555"}
PANEL_RC = {
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 8,
    "axes.titlesize": 8, "axes.labelsize": 8, "axes.linewidth": 0.6,
    "legend.fontsize": 7.5, "patch.linewidth": 0.6,
    "xtick.labelsize": 7, "xtick.major.size": 3, "xtick.major.width": 0.6,
    "ytick.labelsize": 7, "ytick.major.size": 3, "ytick.major.width": 0.6,
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.bbox": "tight", "savefig.dpi": 400,
}
DATASET_NAMES = {"CAPTURE24": "CAPTURE-24", "HARTH": "HARTH", "PAMAP": "PAMAP2",
                 "REALWORLD": "REALWORLD", "USC": "USC-HAD"}

# Dataset-outline colors in the combined plot. The palette is chosen
# to remain reasonably distinguishable for color-vision deficiencies.
DATASET_COLORS = {
    "CAPTURE-24": "#0072B2",
    "HARTH": "#D55E00",
    "PAMAP2": "#009E73",
    "REALWORLD": "#CC79A7",
    "USC-HAD": "#7A60A9",
}


def _stats(metrics_by_id: dict, metric: str, context: str):
    vals = []
    for unit, metrics in metrics_by_id.items():
        if not isinstance(metrics, dict):
            raise ValueError("Invalid metric record at %s[%s]" % (context, unit))
        v = metrics.get(metric)
        if v is not None and math.isfinite(float(v)):
            vals.append(float(v))
    if not vals:
        raise ValueError("Missing %s values at %s" % (metric, context))
    arr = np.asarray(vals, dtype=np.float64)
    return float(np.mean(arr)), float(np.std(arr, ddof=1)) if len(arr) > 1 else 0., len(arr)


def extract_summary(data: dict, dataset: str, source_file: str = ""):
    zs = data["zero_shot"]
    cls = data["classification"]
    rows = []
    for depth in (0, 25, 100):
        key = "finetuned_%s_results" % depth
        if key not in zs or key not in cls:
            continue
        if depth == 0:
            original_method = "CE" if "CE" in zs[key] else next(iter(zs[key]), None)
            if original_method is None:
                continue
            # Exact same embedding and linear probe for all frozen-head methods.
            probe_method = next((m for m in ("CE", "gaussian", "student_t", "mc_dropout")
                                 if all(isinstance(f, dict) and m in f for f in cls[key].values())), None)
            if probe_method is None:
                raise ValueError("%s: missing 0%% classification scores" % dataset)
            configurations = [("original", zs[key][original_method],
                               {unit: scores[probe_method] for unit, scores in cls[key].items()})]
        else:
            configurations = [(m, zs[key][m], cls[key][m])
                              for m in METHODS if m in zs[key] and m in cls[key]]

        for method, retrieval, f1_by_id in configurations:
            r1_by_id = retrieval.get("by_subject")
            if not isinstance(r1_by_id, dict):
                raise ValueError("%s %s%% %s missing by_subject Macro-R@1" % (dataset, depth, method))
            xm, xs, nx = _stats(r1_by_id, "Macro-R@1", "%s/%s/%s/retrieval" % (dataset, depth, method))
            ym, ys, ny = _stats(f1_by_id, "macro_f1", "%s/%s/%s/classification" % (dataset, depth, method))
            y_unit = "subject" if set(f1_by_id) == set(r1_by_id) else "evaluation fold / split"
            rows.append({
                "dataset": DATASET_NAMES.get(dataset, dataset),
                "method": method,
                "method_label": ORIGINAL["label"] if depth == 0 else METHODS[method]["label"],
                "finetune_pct": depth,
                "macro_r1_mean": xm, "macro_r1_sd": xs, "n_macro_r1": nx, "macro_r1_unit": "subject",
                "macro_f1_mean": ym, "macro_f1_sd": ys, "n_macro_f1": ny, "macro_f1_unit": y_unit,
                "source_file": source_file,
            })
    if not rows:
        raise ValueError("No plot-compatible entries in %s" % dataset)
    return rows


def configure_style():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["DejaVu Serif", "Times New Roman"],
        "font.size": 10, "axes.labelsize": 11, "axes.titlesize": 12,
        "axes.linewidth": 0.95, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "savefig.dpi": 350,
    })


def _axis_limits(rows, mean_only=False):
    if mean_only:
        xx = [r["macro_r1_mean"] for r in rows]
        yy = [r["macro_f1_mean"] for r in rows]
    else:
        xx = [q for r in rows for q in (r["macro_r1_mean"] - r["macro_r1_sd"], r["macro_r1_mean"] + r["macro_r1_sd"])]
        yy = [q for r in rows for q in (r["macro_f1_mean"] - r["macro_f1_sd"], r["macro_f1_mean"] + r["macro_f1_sd"])]
    dx = max(max(xx) - min(xx), 0.02)
    dy = max(max(yy) - min(yy), 0.03)
    xlims = (max(0, min(xx) - .07 * dx), min(1, max(xx) + .07 * dx))
    ylims = (max(0, min(yy) - .07 * dy), min(1, max(yy) + .07 * dy))
    return xlims, ylims


def _convex_hull_vertices(points):
    """Andrew's monotone chain convex hull (no scipy dependency)."""
    pts = sorted(set((float(x), float(y)) for x, y in points))
    if len(pts) <= 2:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def plot_combined(by_dataset, outstem, *, group_envelopes=False):
    """One scatter plot. Method is fill+shape; dataset is thin marker halo.

    Optional unfilled convex-hull envelopes visually group each dataset.
    Overlap does not obscure any points because hulls have no fill and are
    drawn behind points. No error bars and no per-point text labels.
    """
    from matplotlib.patches import Polygon

    fig, ax = plt.subplots(figsize=(8.9, 4.9))
    ax.set_axisbelow(True)
    ax.grid(True, color="#D5D5D5", alpha=0.73, linewidth=0.62)

    rows = [r for group in by_dataset.values() for r in group]
    (xmin, xmax), (ymin, ymax) = _axis_limits(rows, mean_only=True)
    # A little extra room if envelopes are drawn around point extremes.
    if group_envelopes:
        xpad, ypad = (xmax - xmin) * .032, (ymax - ymin) * .034
        xmin, xmax = max(0., xmin-xpad), min(1., xmax+xpad)
        ymin, ymax = max(0., ymin-ypad), min(1., ymax+ypad)
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)

    if group_envelopes:
        # Convex hull in axis-normalized coordinates. Offset by 1.8% of the
        # plotting size to keep the outline away from each marker.
        for dataset, group in by_dataset.items():
            points = [((r['macro_r1_mean']-xmin)/(xmax-xmin),
                       (r['macro_f1_mean']-ymin)/(ymax-ymin)) for r in group]
            hull = _convex_hull_vertices(points)
            if len(hull) < 3:
                continue
            ctr = np.mean(hull, axis=0)
            padded = []
            for v in hull:
                v = np.array(v, dtype=float)
                radial = v-ctr
                radial_norm = np.linalg.norm(radial)
                if radial_norm > 0:
                    v = v + .022 * radial / radial_norm
                padded.append(v)
            ax.add_patch(Polygon(
                padded, transform=ax.transAxes, closed=True,
                fill=False, edgecolor=DATASET_COLORS[dataset],
                linewidth=1.25, linestyle=(0, (4, 3)), alpha=.52,
                joinstyle='round', zorder=2,
            ))

    # Three layers: dataset-color outer wrapper, slim white separator,
    # method-color filled marker. Every point keeps its genuine coordinates.
    for r in rows:
        d = r['finetune_pct']
        st = ORIGINAL if d == 0 else METHODS[r['method']]
        x, y, marker = r['macro_r1_mean'], r['macro_f1_mean'], st['marker']
        dataset_color = DATASET_COLORS[r['dataset']]
        size = AREA[d]
        # Long points on the star need a stronger outer colored silhouette.
        if d == 0:
            ax.scatter(x, y, s=size+142, marker=marker, facecolor=dataset_color,
                       edgecolor='white', linewidth=.30, zorder=5)
            ax.scatter(x, y, s=size+47, marker=marker, facecolor='white',
                       edgecolor='none', zorder=6)
            ax.scatter(x, y, s=size, marker=marker, facecolor=st['color'],
                       edgecolor='none', zorder=7)
        else:
            ax.scatter(x, y, s=size+90, marker=marker, facecolor=dataset_color,
                       edgecolor='white', linewidth=.65, zorder=5)
            ax.scatter(x, y, s=size+27, marker=marker, facecolor='white',
                       edgecolor='white', linewidth=0, zorder=6)
            ax.scatter(x, y, s=size, marker=marker, facecolor=st['color'],
                       edgecolor='none', zorder=7)

    ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    ax.set_xlabel('Embedding quality, Macro-R@1')
    ax.set_ylabel('Classification, macro-F1')

    # Two compact, non-overlapping legends, no labels on dots.
    method_handles = [
        Line2D([], [], marker=st['marker'], linestyle='None', color='none',
               markerfacecolor=st['color'], markeredgecolor='#EAEAEA',
               markeredgewidth=1.0, markersize=8.5, label=st['label'])
        for st in METHODS.values()
    ]
    method_handles.append(Line2D([], [], marker='*', linestyle='None', color='none',
                                 markerfacecolor=ORIGINAL['color'],
                                 markeredgecolor='#EAEAEA', markeredgewidth=1.0,
                                 markersize=10, label='Original encoder'))
    ds_handles = [
        Line2D([], [], marker='o', linestyle='None', color='none',
               markerfacecolor='white', markeredgecolor=color,
               markeredgewidth=2.2, markersize=8, label=dataset)
        for dataset, color in DATASET_COLORS.items() if dataset in by_dataset
    ]

    legend_models = ax.legend(handles=method_handles, title='Method (marker fill)',
                              loc='upper left', bbox_to_anchor=(1.015, 1.),
                              fontsize=8.3, title_fontsize=8.6,
                              frameon=True, fancybox=False, borderpad=.6,
                              edgecolor='#C5C5C5')
    ax.add_artist(legend_models)
    ax.legend(handles=ds_handles, title='Dataset (outline)',
              loc='upper left', bbox_to_anchor=(1.015, .49),
              fontsize=8.3, title_fontsize=8.6,
              frameon=True, fancybox=False, borderpad=.6,
              edgecolor='#C5C5C5')
    fig.text(.775, .117,
             'Small: 25% fine-tuning\nLarge: 100% fine-tuning\nStar: 0% original',
             ha='left', va='bottom', fontsize=8.2)
    fig.subplots_adjust(left=.10, right=.73, bottom=.15, top=.965)
    for ext in ('png', 'pdf'):
        fig.savefig(str(outstem) + '.' + ext, dpi=350, facecolor='white', transparent=True)
    plt.close(fig)


def plot_dataset_panels(by_dataset, outstem):
    """Paper Fig. 3: one panel per dataset in a single row, with a shared legend.

    Panels follow the order of DATASET_NAMES, whatever the order of the inputs.
    Needs matplotlib >= 3.7 for the legend outside the panels.
    """
    order = list(DATASET_NAMES.values())
    datasets = sorted(by_dataset, key=lambda d: order.index(d) if d in order else len(order))

    with plt.rc_context(PANEL_RC):
        fig, axes = plt.subplots(1, len(datasets), figsize=(1.4 * len(datasets), 1.95),
                                 layout="constrained", squeeze=False)
        axes = axes[0]
        for ax, dataset in zip(axes, datasets):
            group = by_dataset[dataset]
            for r in group:
                x, y, depth = r["macro_r1_mean"], r["macro_f1_mean"], r["finetune_pct"]
                if depth == 0:
                    ax.axhline(y, color="#BBBBBB", linewidth=.7, zorder=1)
                    ax.axvline(x, color="#BBBBBB", linewidth=.7, zorder=1)
                    ax.scatter(x, y, s=62, marker="*", color=PANEL_ORIGINAL["color"],
                               edgecolor="white", linewidth=.4, zorder=6)
                    continue
                _, color, marker, area = PANEL_HEADS[r["method"]]
                ax.scatter(x, y, s=area, marker=marker, edgecolor=color, linewidth=1.1,
                           facecolor=color if depth == 100 else "white",
                           zorder=4 if depth == 100 else 5)
            ax.margins(.13)
            ax.set_title("%s ($N_S$=%d)" % (dataset, group[0]["n_macro_r1"]))
            ax.set_xlabel("Macro-R@1")
            ax.xaxis.set_major_locator(MaxNLocator(3))
            ax.yaxis.set_major_locator(MaxNLocator(5))
            # CAPTURE-24 spans about 0.01 in Macro-R@1 and needs a third decimal.
            narrow = np.ptp([r["macro_r1_mean"] for r in group]) < .02
            ax.xaxis.set_major_formatter(FormatStrFormatter("%.3f" if narrow else "%.2f"))
            ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        axes[0].set_ylabel("Macro-F1")

        handles = [Line2D([], [], marker="*", linestyle="", color=PANEL_ORIGINAL["color"],
                          markersize=8, label=PANEL_ORIGINAL["label"])]
        handles += [Line2D([], [], marker=marker, linestyle="", color=color,
                           markersize=5, label=label)
                    for label, color, marker, _ in PANEL_HEADS.values()]
        handles += [Line2D([], [], marker="o", linestyle="", markeredgecolor="#333333",
                           markerfacecolor=fill, markersize=5, label=label)
                    for fill, label in (("white", "Partial FT"), ("#333333", "Full FT"))]
        fig.legend(handles=handles, loc="outside lower center", ncols=len(handles),
                   frameon=False, handletextpad=.2, columnspacing=1.2)
        for ext in ("png", "pdf"):
            fig.savefig(str(outstem) + "." + ext, facecolor="white")
        plt.close(fig)


def main():
    default_json_paths = [
        Path("downstream_results/capture24/results_capture24.json"),
        Path("downstream_results/harth/results_harth.json"),
        Path("downstream_results/pamap2/results_pamap.json"),
        Path("downstream_results/realworld/results_realworld.json"),
        Path("downstream_results/usc/results_usc.json"),
    ]

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("json_paths", nargs="*", type=Path, default=default_json_paths)
    parser.add_argument("--output-dir", type=Path, default=Path("figures"))
    parser.add_argument("--single-panel", action="store_true", help="Also generate the original all-in-one axes version")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    configure_style()
    all_rows = []
    datasets = {}
    for inp in args.json_paths:
        with inp.open(encoding="utf-8") as f:
            data = json.load(f)
        name = re.sub(r"\s*\(\d+\)$", "", inp.stem)
        name = re.sub(r"^results_", "", name, flags=re.I).upper()
        pretty = DATASET_NAMES.get(name, name)
        rows = extract_summary(data, name, inp.name)
        all_rows.extend(rows)
        datasets[pretty] = rows
        print("%s: %s configurations read" % (pretty, len(rows)))

    with (args.output_dir / "r1_vs_macro_f1_summary.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)

    if len(datasets) > 1:
        outstem = args.output_dir / 'r1_vs_macro_f1_dataset_panels'
        plot_dataset_panels(datasets, outstem)
        print('Dataset panels (paper Fig. 3):', str(outstem) + '.png/.pdf')
        if args.single_panel:
            outstem = args.output_dir / 'r1_vs_macro_f1_all_datasets'
            plot_combined(datasets, outstem, group_envelopes=False)
            print('Legacy all-in-one:', str(outstem) + '.png/.pdf')
    print("Summary CSV:", args.output_dir / "r1_vs_macro_f1_summary.csv")


if __name__ == "__main__":
    main()
