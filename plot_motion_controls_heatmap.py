#!/usr/bin/env python3
"""Motion-intensity controls (Table I of the paper): paired contrasts as a heatmap.

The evaluator fits three motion controls with the same training-only,
inner out-of-fold protocol as the HR alignment and fusion strategies:
  Aligned motion     logistic(motion)
  Motion+Entropy     logistic(motion, HAR entropy)
  HR+Motion+Entropy  logistic(HR uncertainty, motion, HAR entropy)

Each cell shows a paired contrast between two strategies X and Y in
percentage points of relative improvement over random rejection,

    mean over subjects of  I_s(X) - I_s(Y) = 100 * (AURC_s(Y) - AURC_s(X)) / R_all,s,

averaged over subjects with R_all > 0 (X and Y rank the same predictions, so
R_all is shared). Positive (blue) values favour X. Rows per HR head:
  Motion+Entropy vs. Aligned entropy     motion beyond calibrated HAR entropy
  HR+Entropy vs. Motion+Entropy          HR vs. motion as the complement of entropy
  HR+Motion+Entropy vs. Motion+Entropy   HR uncertainty beyond motion and entropy
  Aligned HR vs. Aligned motion          HR uncertainty vs. motion after alignment
In the CE block, CE uncertainty takes the place of HR uncertainty and the row
labels say CE; the summary CSV keeps the same contrast names for every head.

A dot marks a significant difference after Holm correction (two-sided paired
Wilcoxon on subject-level AURC, family 'motion_control' in
alignment_pairwise_holm_<dataset>.csv: the four contrasts of one head and
regime). Datasets or regimes without motion controls in the JSON are shown in
grey and the output is labelled as a preview.

Run from the repository root after downstream_experiments.py:
    python plot_motion_controls_heatmap.py --output-dir figures

Outputs: motion_controls_heatmap.{pdf,png}, motion_controls_summary.csv
(contrasts) and motion_controls_vs_random.csv (relative improvement of the
motion controls over random rejection, with the one-sided tests of the evaluator).
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import json
import warnings
from collections import OrderedDict
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.patches import Rectangle
import numpy as np

from plot_aurc_improvement_heatmap import (
    DATASET_NAMES, DEFAULT_JSON_PATHS, DEPTHS, HEADS, TwoSlopeNorm, _get_cmap,
    _lookup_units, dataset_id_from_path, nice_vlim, random_rejection_tests_path,
)

CONTRASTS = OrderedDict([
    # "X vs. Y": (strategy X, strategy Y)
    ("Motion+Entropy vs. Aligned entropy", ("/motion_fusion", "/logistic_har_entropy")),
    ("HR+Entropy vs. Motion+Entropy", ("/fusion", "/motion_fusion")),
    ("HR+Motion+Entropy vs. Motion+Entropy", ("/full_fusion", "/motion_fusion")),
    ("Aligned HR vs. Aligned motion", ("/logistic_hr", "/logistic_motion")),
])
CONTROLS = OrderedDict([("/logistic_motion", "Aligned motion"),
                        ("/motion_fusion", "Motion+Entropy"),
                        ("/full_fusion", "HR+Motion+Entropy")])


def row_label(head: str, contrast: str) -> str:
    """Two-line tick label; the CE block ranks by CE instead of HR uncertainty."""
    if head == "CE":
        contrast = contrast.replace("HR", "CE")
    return contrast.replace(" vs. ", "\nvs. ")


def pairwise_tests_path(json_path: Path) -> Path:
    return random_rejection_tests_path(json_path).with_name(
        random_rejection_tests_path(json_path).name.replace(
            "aurc_vs_random_", "alignment_pairwise_holm_"))


def load_pairwise(json_path: Path) -> dict:
    """{(depth, method X, method Y): row} for the motion-control family."""
    path = pairwise_tests_path(json_path)
    if not path.is_file():
        warnings.warn(f"No contrast tests in {path}; markers omitted for this dataset.")
        return {}
    table = {}
    with path.open(encoding="utf-8") as fp:
        for row in csv.DictReader(fp):
            if row.get("family") != "motion_control" or row.get("metric") != "AURC":
                continue
            m = re.match(r"finetuned_(\d+)_results", row["finetuning"])
            if m:
                table[(int(m.group(1)), row["method_a"], row["method_b"])] = row
    return table


def load_random(json_path: Path) -> dict:
    """{(depth, method): row} of the one-sided tests of the motion controls."""
    path = random_rejection_tests_path(json_path)
    if not path.is_file():
        return {}
    table = {}
    with path.open(encoding="utf-8") as fp:
        for row in csv.DictReader(fp):
            m = re.match(r"finetuned_(\d+)_results", row.get("finetuning", ""))
            if row.get("study") == "classification" and row.get("family") == "motion_control" and m:
                table[(int(m.group(1)), row["method"])] = row
    return table


def _float(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def paired_difference(units_x: dict, units_y: dict) -> np.ndarray:
    diffs = []
    for unit in sorted(set(units_x) & set(units_y)):
        r_all = _float(units_x[unit]["R_all"])
        if not abs(r_all - _float(units_y[unit]["R_all"])) <= 1e-12:
            raise ValueError(f"Unit {unit}: strategies rank different predictions")
        if r_all > 0:
            diffs.append(100 * (_float(units_y[unit]["AURC"]) - _float(units_x[unit]["AURC"])) / r_all)
    return np.asarray(diffs, dtype=float)


def relative_improvement(units: dict) -> np.ndarray:
    return np.asarray([100 * (_float(r["R_all"]) - _float(r["AURC"])) / _float(r["R_all"])
                       for r in units.values() if _float(r["R_all"]) > 0], dtype=float)


def load(paths, include_ce, alpha):
    heads = OrderedDict(HEADS)
    if include_ce:
        heads["CE"] = "CE (0% only)"
    contrasts, controls = [], []
    for path in paths:
        dataset = DATASET_NAMES[dataset_id_from_path(path)]
        with path.open(encoding="utf-8") as fp:
            cls = json.load(fp)["classification"]
        tests = load_pairwise(path) if alpha is not None else {}
        random_tests = load_random(path) if alpha is not None else {}
        for depth in DEPTHS:
            for head in heads:
                if head == "CE" and depth != 0:
                    continue
                for label, (x, y) in CONTRASTS.items():
                    d = paired_difference(_lookup_units(cls, depth, head + x),
                                          _lookup_units(cls, depth, head + y))
                    test = tests.get((depth, head + x, head + y), {})
                    p_holm = _float(test.get("p_holm"))
                    contrasts.append(dict(
                        dataset=dataset, fine_tuning_pct=depth, head=head, contrast=label,
                        strategy_x=head + x, strategy_y=head + y, n_units=len(d),
                        mean_difference_pp=float(d.mean()) if len(d) else math.nan,
                        sd_difference_pp=float(d.std(ddof=1)) if len(d) > 1 else math.nan,
                        fraction_units_favouring_x=float(np.mean(d > 0)) if len(d) else math.nan,
                        mean_aurc_difference_x_minus_y=_float(test.get("mean_difference_a_minus_b")),
                        p=_float(test.get("p")), p_holm=p_holm,
                        significant=bool(alpha is not None and math.isfinite(p_holm) and p_holm < alpha),
                        source_file=str(path)))
                for suffix, strategy in CONTROLS.items():
                    gains = relative_improvement(_lookup_units(cls, depth, head + suffix))
                    test = random_tests.get((depth, head + suffix), {})
                    p_holm = _float(test.get("p_holm"))
                    controls.append(dict(
                        dataset=dataset, fine_tuning_pct=depth, head=head, strategy=strategy,
                        method=head + suffix, n_units=len(gains),
                        mean_improvement_pct=float(gains.mean()) if len(gains) else math.nan,
                        sd_improvement_pct=float(gains.std(ddof=1)) if len(gains) > 1 else math.nan,
                        p_vs_random=_float(test.get("p")), p_holm_vs_random=p_holm,
                        significant_vs_random=bool(alpha is not None and math.isfinite(p_holm)
                                                   and p_holm < alpha)))
    return heads, contrasts, controls


def plot(heads, records, stem: Path, alpha, show_significance, preview, vlim=None):
    rows = [(head, label) for head in heads for label in CONTRASTS]
    index = {(r["dataset"], r["fine_tuning_pct"], r["head"], r["contrast"]): r for r in records}
    datasets = list(DATASET_NAMES.values())
    values = np.array([r["mean_difference_pp"] for r in records], dtype=float)
    limit = vlim or nice_vlim(values[np.isfinite(values)] if np.isfinite(values).any() else np.array([10.]))
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
    cmap = _get_cmap("RdBu")
    plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif", "Times New Roman", "serif"],
                         "font.size": 9, "pdf.fonttype": 42, "ps.fonttype": 42})
    gap = 0.22
    centers, blocks, group = [], [], -1
    for i, (head, _) in enumerate(rows):
        if i == 0 or head != rows[i - 1][0]:
            group += 1
        centers.append(i + gap * group)
    for head in heads:
        ys = [c for (h, _), c in zip(rows, centers) if h == head]
        blocks.append((heads[head], float(np.mean(ys))))

    height = 2.25 + 0.36 * len(rows) + 0.11 * (len(heads) - 1) + (0.2 if preview else 0)
    height += 0.5  # colorbar and marker legend below the panels
    fig, axes = plt.subplots(1, 3, figsize=(12.6, height), sharey=True)
    titles = ["Heads-only fine-tuning (0%)", "Partial fine-tuning (25%)", "Full fine-tuning (100%)"]
    for k, (ax, depth) in enumerate(zip(axes, DEPTHS)):
        ax.set_title(titles[k], fontsize=11.5, fontweight="bold", pad=9)
        for (head, label), y in zip(rows, centers):
            for x, dataset in enumerate(datasets):
                r = index.get((dataset, depth, head, label))
                value = r["mean_difference_pp"] if r else math.nan
                ok = math.isfinite(value)
                ax.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, linewidth=0.85, edgecolor="white",
                                       facecolor=cmap(norm(value)) if ok else "#E9E9E9"))
                if ok:
                    text = f"{value:+.0f}" if abs(value) >= 0.5 else ("0" if abs(value) < 0.05 else f"{value:+.1f}")
                    color = "white" if abs(value) >= 0.56 * limit else "#222222"
                else:
                    text, color = "\u2013", "#888888"
                ax.text(x, y, text, ha="center", va="center", fontsize=7.7, color=color)
                if show_significance and ok and r["significant"]:
                    ax.plot(x + 0.34, y - 0.30, "o", color="#111111", ms=3.2, mew=0, zorder=5)
        ax.set_xlim(-0.5, len(datasets) - 0.5)
        ax.set_ylim(centers[-1] + 0.5, -0.5)
        ax.set_xticks(range(len(datasets)))
        ax.set_xticklabels(datasets, fontsize=8.4, rotation=28, ha="right", rotation_mode="anchor")
        ax.set_yticks(centers)
        if k == 0:
            ax.set_yticklabels([row_label(*row) for row in rows], fontsize=8.6,
                               linespacing=1.15)
            for name, y in blocks:
                ax.text(-0.53, y, name, transform=ax.get_yaxis_transform(),
                        ha="right", va="center", fontsize=9.6)
        ax.tick_params(axis="x", length=0, pad=3)
        ax.tick_params(axis="y", length=0, pad=4, labelleft=k == 0)
        for spine in ax.spines.values():
            spine.set_visible(False)

    extra = 0.2 if preview else 0.0           # room for the preview note (inches)
    base = 1.85 + extra                        # axes bottom, above the rotated labels
    fig.subplots_adjust(left=0.25, right=0.99, top=1 - 0.36 / height,
                        bottom=base / height, wspace=0.10)
    cax = fig.add_axes((0.25, (base - 1.0) / height, 0.62, 0.16 / height))
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
    cb.set_label("Mean paired difference in relative AURC improvement (percentage points)  \u00b7  "
                 "positive favours the first strategy", fontsize=9, labelpad=4)
    cb.ax.tick_params(labelsize=8, length=3)
    cb.outline.set_linewidth(0.5)
    if show_significance:
        fig.text(0.5, (0.20 + extra) / height,
                 "\u25CF  significant difference after Holm correction (two-sided paired Wilcoxon "
                 f"on subject-level AURC, $p_{{\\mathrm{{Holm}}}}<{alpha:g}$)",
                 ha="center", va="bottom", fontsize=7.5, color="#333333")
    if preview:
        fig.text(0.5, 0.02 / height, "Preview  \u00b7  grey cells: no motion controls in this results file",
                 ha="center", va="bottom", fontsize=7.5, color="#555555")
    for ext in ("pdf", "png"):
        fig.savefig(stem.with_suffix("." + ext), dpi=360, facecolor="white",
                    bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def write_csv(path: Path, rows: list[dict]):
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("json_paths", nargs="*", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("figures"))
    parser.add_argument("--no-ce", dest="include_ce", action="store_false")
    parser.add_argument("--no-significance", action="store_true")
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--vlim", type=float, default=None)
    args = parser.parse_args(argv)
    paths = args.json_paths or DEFAULT_JSON_PATHS
    for path in paths:
        if not path.is_file():
            parser.error(f"Missing input JSON: {path}")
    alpha = None if args.no_significance else args.alpha
    heads, contrasts, controls = load(paths, args.include_ce, alpha)
    present = {r["dataset"] for r in contrasts if r["n_units"]}
    missing = [d for d in DATASET_NAMES.values() if d not in present]
    preview = bool(missing) or any(not r["n_units"] for r in contrasts)
    if missing:
        print("No motion controls for:", ", ".join(missing), "(preview)")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    name = "motion_controls" + ("_preview" if preview else "")
    plot(heads, contrasts, args.output_dir / f"{name}_heatmap", args.alpha,
         alpha is not None, preview, args.vlim)
    write_csv(args.output_dir / f"{name}_summary.csv", contrasts)
    write_csv(args.output_dir / f"{name}_vs_random.csv", controls)
    for label in CONTRASTS:
        rows = [r for r in contrasts if r["contrast"] == label and r["n_units"]
                and (r["fine_tuning_pct"] or r["head"] != "CE")]
        pos = sum(r["mean_difference_pp"] > 0 for r in rows)
        sig_pos = sum(r["significant"] and r["mean_difference_pp"] > 0 for r in rows)
        sig_neg = sum(r["significant"] and r["mean_difference_pp"] < 0 for r in rows)
        print(f"{label}: first strategy better on average in {pos}/{len(rows)} HR settings; "
              f"significant {sig_pos} in its favour, {sig_neg} against")
    print(f"Saved {name}_heatmap (PDF, PNG), {name}_summary.csv and {name}_vs_random.csv "
          f"in {args.output_dir}")


if __name__ == "__main__":
    main()
