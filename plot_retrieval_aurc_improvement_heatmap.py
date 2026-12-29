#!/usr/bin/env python3
"""Retrieval AURC heatmap for U-HARnet, including the motion baseline (Eq. 29).

Run at the repository root:
    python plot_retrieval_aurc_improvement_heatmap.py --verify
    python plot_retrieval_aurc_improvement_heatmap.py --windows downstream_results
    python plot_retrieval_aurc_improvement_heatmap.py --motion-summary PATH_TO_CSV

The evaluator saves subject, motion and retrieval_loss in windows_*.csv.gz
or .parquet. Motion is the within-window population SD of the Euclidean
acceleration magnitude. Rank in ascending order, exactly as for raw HR.
The script looks for these exports recursively under --results-dir, then
for figures/kappa_rho_retrieval/kappa_rho_summary.csv produced by
    python kappa_rho_analysis.py --loss retrieval_loss --output-dir figures/kappa_rho_retrieval

Only rows with loss=retrieval_loss and strategy=motion are accepted. A
complete summary CSV from this script can also be passed to --motion-summary.
If data are missing, a labelled preview is written under a separate name.
Use --require-motion for a strict run or --no-motion for the original plot.

Values are means of 100 * (R_all - AURC) / R_all over subjects with R_all > 0.
For significance, use the unscaled subject-level differences R_all - AURC.
The saved head tests are unchanged. Motion has a separate Holm family of
seven tests per dataset (one frozen, three partial and three full).
Dependencies: numpy, matplotlib, scipy and pandas. Parquet needs a pandas
Parquet engine such as pyarrow. No raw accelerometry or model files are read.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Rectangle
import numpy as np


ROOT = Path(__file__).resolve().parent
# Dataset label, directory under downstream_results, filename suffix.
DATASETS = (
    ("CAPTURE-24", "capture24", "capture24"),
    ("HARTH", "harth", "harth"),
    ("PAMAP2", "pamap2", "pamap"),
    ("REALWORLD", "realworld", "realworld"),
    ("USC-HAD", "usc", "usc"),
)
PANELS = {0: "Heads-only fine-tuning (0%)", 25: "Partial fine-tuning (25%)",
          100: "Full fine-tuning (100%)"}
HEADS = {"gaussian": "Gaussian NLL", "student_t": "Student-t NLL",
         "mc_dropout": "MC Dropout", "CE": "CE (0% only)"}
HR_HEADS = tuple(h for h in HEADS if h != "CE")
PREFIX = "retrieval_aurc_relative_improvement"


def read_tests(path: Path) -> dict:
    """Read retrieval tests only. Classification rows can share method names."""
    if not path.is_file():
        raise FileNotFoundError(f"{path} missing. Use --no-significance to plot without dots.")
    tests = {}
    with path.open(encoding="utf-8-sig", newline="") as fp:
        for row in csv.DictReader(fp):
            if row["study"] != "zero_shot" or row["upstream_head"] != "retrieval":
                continue
            key = row["finetuning"], row["method"]
            if key in tests or row["test"] != "one-sided paired Wilcoxon":
                raise ValueError(f"{path}: duplicate or unexpected test for {key}")
            tests[key] = row
    return tests


def subject_pairs(block: dict, label: str) -> np.ndarray:
    """Extract the per-subject risks, ignoring the pooled metrics in the JSON."""
    try:
        pairs = np.array([(r["R_all"], r["AURC"]) for r in block["by_subject"].values()],
                         dtype=float)
    except (AttributeError, TypeError, KeyError, ValueError) as exc:
        raise ValueError(f"{label}: expected by_subject entries with R_all and AURC") from exc
    if not pairs.size or not np.isfinite(pairs).all() or ((pairs < 0) | (pairs > 1)).any():
        raise ValueError(f"{label}: missing or invalid subject-level retrieval risks")
    return pairs.T


def holm(p_values):
    """Holm step-down adjustment, excluding undefined tests."""
    p = np.asarray(p_values, dtype=float)
    valid = np.flatnonzero(np.isfinite(p))
    order = valid[np.argsort(p[valid])]
    out = np.full_like(p, np.nan)
    out[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(order), 0, -1)))
    return out


def one_sided(delta):
    """Same paired test as downstream_experiments.compare_aurc_to_random."""
    from scipy.stats import wilcoxon

    if len(delta) < 3:
        return np.nan
    if np.allclose(delta, 0.0, atol=1e-14, rtol=0):
        return 1.0
    return float(wilcoxon(delta, alternative="greater", zero_method="wilcox").pvalue)


def verify_family(pairs, saved, label):
    p = [one_sided(baseline - aurc) for baseline, aurc in pairs.values()]
    for head, calculated in zip(pairs, zip(p, holm(p))):
        if not np.allclose(calculated, saved[head], rtol=1e-7, atol=0, equal_nan=True):
            raise ValueError(f"{label} / {head}: calculated {calculated}, CSV {saved[head]}")


def summarize(baseline, aurc):
    """Average percentages across subjects, preserving the paired raw risks."""
    keep = baseline > 0
    if not keep.any():
        raise ValueError("Relative improvement is undefined for all-zero R_all")
    delta = baseline - aurc
    gain = 100 * delta[keep] / baseline[keep]
    return dict(n_subjects=len(baseline), n_units=len(gain),
                n_excluded_zero_R_all=int((~keep).sum()),
                mean_improvement_pct=gain.mean(),
                sd_improvement_pct=gain.std(ddof=1) if len(gain) > 1 else np.nan,
                mean_R_all=baseline.mean(), mean_AURC=aurc.mean(),
                mean_absolute_risk_reduction=delta.mean())


def record(dataset, depth, head, strategy, stats, p, adjusted, args):
    if args.no_significance:
        p = adjusted = np.nan
    return dict(dataset=dataset, fine_tuning_pct=depth, head=head, study="zero_shot",
                strategy=strategy, loss="retrieval_loss", **stats,
                p_vs_random=p if np.isfinite(p) else None,
                p_holm_vs_random=adjusted if np.isfinite(adjusted) else None,
                alpha=None if args.no_significance else args.alpha,
                significant_vs_random=bool(adjusted < args.alpha) if np.isfinite(adjusted) else None)


def motion_aurc(loss, motion):
    """Mean prefix risk with uniform random tie breaking, as in linear_probe.py."""
    order = np.argsort(motion, kind="stable")
    scores, errors = motion[order], loss[order]
    starts = np.flatnonzero(np.r_[True, scores[1:] != scores[:-1]])
    counts = np.diff(np.r_[starts, len(scores)])
    totals = np.add.reduceat(errors, starts)
    before = np.repeat(np.r_[0., np.cumsum(totals)[:-1]], counts)
    within = np.arange(len(scores)) - np.repeat(starts, counts) + 1
    expected = before + within * np.repeat(totals / counts, counts)
    return float(np.mean(expected / np.arange(1, len(scores) + 1)))


def from_windows(path, subjects, args):
    """Read one encoder at a time. Never substitute the classification loss."""
    import pandas as pd

    columns = ["subject", "motion", "retrieval_loss"]
    if path.suffix == ".parquet":
        df = pd.read_parquet(path, columns=columns)
    else:
        df = pd.read_csv(path, usecols=columns, dtype={"subject": str}, float_precision="round_trip")
    if df.empty or df.isna().any().any():
        raise ValueError(f"{path}: empty table or missing motion, retrieval_loss or subject")
    df["subject"] = df["subject"].astype(str)
    if set(df["subject"]) != set(subjects):
        raise ValueError(f"{path}: subjects differ from the retrieval JSON")
    paired, test_deltas = [], []
    for subject, group in df.groupby("subject", sort=False):
        loss = group["retrieval_loss"].to_numpy(dtype=float)
        motion = group["motion"].to_numpy(dtype=float)
        if not np.isin(loss, [0, 1]).all() or not np.isfinite(motion).all() or (motion < 0).any():
            raise ValueError(f"{path}, subject {subject}: invalid retrieval loss or motion")
        risk = float(loss.mean())
        if not np.isclose(risk, float(subjects[subject]["R_all"]), rtol=1e-8, atol=1e-12):
            raise ValueError(f"{path}, subject {subject}: retrieval error rate differs from JSON")
        aurc = motion_aurc(loss, motion)
        paired.append((risk, aurc))
        # Match subject_statistics in kappa_rho_analysis.py for the motion test.
        if len(loss) >= 8 and 0 < risk < 1:
            test_deltas.append(risk - aurc)
    baseline, aurc = np.asarray(paired).T
    stats = summarize(baseline, aurc)
    p = np.nan if args.no_significance else one_sided(np.asarray(test_deltas))
    return stats, p, np.nan


def motion_key(dataset, depth, head):
    """All four scores share the same nearest neighbors at 0%."""
    return dataset, depth, "shared" if depth == 0 else head


def find_windows(root):
    files = {}
    for dataset, _, suffix in DATASETS:
        for depth in PANELS:
            for head in (["shared"] if depth == 0 else HR_HEADS):
                stem = f"windows_{suffix}_ft{depth}" + (f"_{head}" if depth else "")
                paths = [f for f in root.rglob(stem + ".*")
                         if f.name in {stem + ext for ext in (".parquet", ".csv.gz", ".csv")}]
                if len(paths) > 1:
                    raise ValueError(f"Several files for {stem}. Select one run with --windows.")
                if paths:
                    files[dataset, depth, head] = paths[0]
    return files


def read_motion_summary(path, args, *, optional=False):
    """Accept retrieval-specific kappa_rho_analysis or heatmap summaries."""
    table = {}
    with path.open(encoding="utf-8-sig", newline="") as fp:
        for r in csv.DictReader(fp):
            if r.get("loss") != "retrieval_loss" or r.get("strategy") != "motion":
                continue
            key = motion_key(r["dataset"], int(r["fine_tuning_pct"]), r["head"])
            n = int(r["n_subjects"])
            risk = float(r["mean_R_all"])
            delta = float(r["mean_absolute_risk_reduction"])
            stats = dict(n_subjects=n, n_units=int(r.get("n_units", n)),
                         n_excluded_zero_R_all=int(r.get("n_excluded_zero_R_all", 0)),
                         mean_improvement_pct=float(r["mean_improvement_pct"]),
                         sd_improvement_pct=float(r["sd_improvement_pct"] or "nan"),
                         mean_R_all=risk, mean_AURC=risk - delta,
                         mean_absolute_risk_reduction=delta)
            p = float(r.get("p_vs_random") or "nan")
            adjusted = float(r.get("p_holm_vs_random") or "nan")
            if not args.no_significance and n >= 3 and not 0 <= p <= 1:
                raise ValueError(f"{path}: missing or invalid motion p-value for {key}")
            if not np.isfinite(stats["mean_improvement_pct"]) or not 0 <= risk - delta <= 1:
                raise ValueError(f"{path}: invalid motion metrics for {key}")
            if key in table:
                old, p0, q0 = table[key]
                if not np.allclose([*old.values(), p0, q0], [*stats.values(), p, adjusted],
                                   rtol=1e-8, atol=0, equal_nan=True):
                    raise ValueError(f"{path}: conflicting motion rows for {key}")
            table[key] = stats, p, adjusted
    if not table and not optional:
        raise ValueError(f"{path}: no retrieval motion rows. Generate the summary with "
                         "kappa_rho_analysis.py --loss retrieval_loss.")
    return table


def motion_inputs(args):
    if args.no_motion:
        return {}, {}
    if args.motion_summary:
        return {}, read_motion_summary(args.motion_summary, args)
    files = find_windows(args.windows or args.results_dir)
    if args.windows and not files:
        raise ValueError(f"No matching windows_*.csv.gz or .parquet files under {args.windows}")
    if not files:
        for directory in [ROOT / "figures" / "kappa_rho_retrieval", ROOT / "figures"]:
            summary = directory / "kappa_rho_summary.csv"
            if summary.is_file():
                rows = read_motion_summary(summary, args, optional=True)
                if rows:
                    return {}, rows
    return files, {}


def motion_records(dataset, retrieval, files, summary, args):
    """Count a shared frozen baseline once and display it under each HR head."""
    rows = {}
    for depth in PANELS:
        methods = retrieval[f"finetuned_{depth}_results"]
        for head in HR_HEADS:
            key = motion_key(dataset, depth, head)
            subjects = methods[head]["by_subject"]
            if key in files and key not in rows:
                rows[key] = from_windows(files[key], subjects, args)
            elif key in summary:
                rows[key] = summary[key]
            if key in rows:
                stats = rows[key][0]
                expected = np.mean([float(r["R_all"]) for r in subjects.values()])
                if stats["n_subjects"] != len(subjects) or not np.isclose(
                        stats["mean_R_all"], expected, rtol=1e-8, atol=1e-12):
                    raise ValueError(f"{key}: motion and retrieval data use different subjects or risks")

    # Partial data must never shrink the planned correction family.
    corrected = {}
    if len(rows) == 7 and all(np.isfinite(p) for _, p, _ in rows.values()) and not args.no_significance:
        corrected = dict(zip(rows, holm([p for _, p, _ in rows.values()])))
        for key, (_, _, stored) in rows.items():
            if np.isfinite(stored) and not np.isclose(corrected[key], stored, rtol=1e-7, atol=0):
                raise ValueError(f"{key}: saved motion p_holm differs from the seven-test correction")
    for depth in PANELS:
        for head in HR_HEADS:
            key = motion_key(dataset, depth, head)
            if key in rows:
                stats, p, _ = rows[key]
                yield record(dataset, depth, head, "motion", stats, p, corrected.get(key, np.nan), args)


def load_results(args) -> list[dict]:
    records = []
    files, summary = motion_inputs(args)
    if files:
        print(f"Reading {len(files)} motion and retrieval-loss tables.")
    if summary:
        print(f"Using {len(summary)} distinct motion results from a retrieval summary.")
    for dataset, folder, suffix in DATASETS:
        base = args.results_dir / folder
        if not base.is_dir():  # Also accept flat downstream_results exports.
            base = args.results_dir
        source = base / f"results_{suffix}.json"
        with source.open(encoding="utf-8") as fp:
            retrieval = json.load(fp)["zero_shot"]
        test_path = base / f"aurc_vs_random_{suffix}.csv"
        tests = {} if args.no_significance else read_tests(test_path)

        for depth in PANELS:
            regime = f"finetuned_{depth}_results"
            methods = retrieval[regime]
            family, saved = {}, {}
            for head in HEADS:
                if head == "CE" and depth != 0:
                    continue
                label = f"{dataset} / {depth}% / {head}"
                baseline, aurc = subject_pairs(methods[head], label)
                family[head] = baseline, aurc
                p = p_holm = np.nan
                if not args.no_significance:
                    test = tests.get((regime, head))
                    if test is None:
                        raise ValueError(f"{test_path}: missing retrieval test for {label}")
                    # Prevent a stale CSV from silently putting dots on a different run.
                    if (int(test["n_subjects"]) != len(baseline) or
                            not np.allclose([baseline.mean(), aurc.mean()],
                                            [float(test["mean_R_all"]), float(test["mean_AURC"])],
                                            rtol=1e-8, atol=1e-12)):
                        raise ValueError(f"{label}: {source.name} and {test_path.name} disagree")
                    p, p_holm = (float(test[k] or "nan") for k in ("p", "p_holm"))
                    if len(baseline) >= 3 and not (0 <= p <= p_holm <= 1):
                        raise ValueError(f"{label}: invalid p-values in {test_path}")
                    saved[head] = p, p_holm

                if head != "CE" or not args.no_ce:
                    strategy = "raw_ce" if head == "CE" else "raw_hr"
                    records.append(record(dataset, depth, head, strategy,
                                          summarize(baseline, aurc), p, p_holm, args))
            if args.verify:
                verify_family(family, saved, f"{dataset} / {depth}%")
        if not args.no_motion:
            records.extend(motion_records(dataset, retrieval, files, summary, args))
    return records


def missing_motion(records, args):
    if args.no_motion:
        return set()
    actual = {motion_key(r["dataset"], r["fine_tuning_pct"], r["head"])
              for r in records if r["strategy"] == "motion"}
    expected = {motion_key(d, depth, h) for d, _, _ in DATASETS for depth in PANELS for h in HR_HEADS}
    return expected - actual


def plot(records: list[dict], args) -> None:
    """Use the classification heatmap's colors, labels, spacing, and corner dots."""
    cells = {(r["dataset"], r["fine_tuning_pct"], r["head"], r["strategy"]): r
             for r in records}
    heads = [h for h in HEADS if h != "CE" or not args.no_ce]
    peak = max(abs(r["mean_improvement_pct"]) for r in records)
    limit = args.vlim if args.vlim is not None else max(10, 10 * np.ceil((peak + 0.001) / 10))
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
    cmap = plt.get_cmap("RdBu")
    plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif", "Times New Roman"],
                         "font.size": 9, "pdf.fonttype": 42, "ps.fonttype": 42})
    rows, y_positions, blocks = [], [], []
    for head in heads:
        first = len(rows)
        rows.append((head, "raw_ce" if head == "CE" else "raw_hr"))
        if head != "CE" and not args.no_motion:
            rows.append((head, "motion"))
        centers = np.arange(first, len(rows)) + 0.22 * len(blocks)
        y_positions.extend(centers)
        blocks.append((HEADS[head], centers.mean()))

    grid_height = (y_positions[-1] + 1) * 0.34
    note = 0.21 if args.preview else 0
    bottom = (1.32 if args.no_significance else 1.58) + note
    height = bottom + grid_height + 0.34
    fig, axes = plt.subplots(1, 3, figsize=(11.5 if args.no_motion else 12.35, height), sharey=True)
    fig.subplots_adjust(left=0.112 if args.no_motion else 0.175, right=0.994, top=1 - 0.34 / height,
                        bottom=bottom / height, wspace=0.24)
    for panel, (ax, (depth, title)) in enumerate(zip(axes, PANELS.items())):
        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=9)
        for (head, strategy), y in zip(rows, y_positions):
            for x, (dataset, _, _) in enumerate(DATASETS):
                cell = cells.get((dataset, depth, head, strategy))
                value = cell["mean_improvement_pct"] if cell else None
                face = cmap(norm(value)) if cell else "#E9E9E9"
                ax.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, facecolor=face,
                                       edgecolor="white", linewidth=0.85))
                if cell:
                    # Keep the sign visible for small nonzero gains without printing -0.
                    if abs(value) >= 0.5:
                        text = f"{value:+.0f}"
                    elif abs(value) >= 0.05:
                        text = f"{value:+.1f}"
                    else:
                        text = "0"
                    color = "white" if abs(value) >= 0.56 * limit else "#222222"
                else:
                    text, color = ("N/A", "#666666") if strategy == "motion" else ("–", "#888888")
                ax.text(x, y, text, ha="center", va="center", fontsize=8.2, color=color)
                if cell and cell["significant_vs_random"]:
                    ax.plot(x + 0.34, y - 0.30, "o", color="#111111", ms=3.2, mew=0, zorder=5)
        ax.set_xlim(-0.5, len(DATASETS) - 0.5)
        ax.set_ylim(y_positions[-1] + 0.5, -0.5)
        ax.set_xticks(range(len(DATASETS)))
        ax.set_xticklabels([d[0] for d in DATASETS], fontsize=8.4, rotation=28,
                           ha="right", rotation_mode="anchor")
        ax.set_yticks(y_positions)
        if panel == 0:
            if args.no_motion:
                ax.set_yticklabels([HEADS[h] for h in heads], fontsize=9.6)
            else:
                labels = {"raw_ce": "Raw CE", "raw_hr": "Raw HR", "motion": "Motion Baseline"}
                ax.set_yticklabels([labels[s] for _, s in rows], fontsize=8.8)
                for name, center in blocks:
                    ax.text(-0.42, center, name, ha="right", va="center", fontsize=9.6,
                            transform=ax.get_yaxis_transform())
        ax.tick_params(axis="x", length=0, pad=3)
        ax.tick_params(axis="y", length=0, pad=6, labelleft=panel == 0)
        for spine in ax.spines.values():
            spine.set_visible(False)

    cax = fig.add_axes([0.19, (bottom - 0.92) / height, 0.66, 0.16 / height])
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax,
                      orientation="horizontal", extend="both" if limit < peak else "neither")
    cb.solids.set_rasterized(False)
    # Overlap adjacent color strips to avoid hairline seams in PDF viewers.
    cb.solids.set_edgecolor("face")
    cb.solids.set_linewidth(0.25)
    cb.outline.set_linewidth(0.5)
    cb.ax.tick_params(labelsize=8, length=3)
    cb.set_label(r"Mean relative retrieval AURC improvement vs. $R_{\mathrm{all}}$ (%)  ·  higher is better",
                 fontsize=9, labelpad=4)
    if not args.no_significance:
        fig.text(0.5, (0.055 + note) / height, "●  Significant improvement over random rejection "
                 rf"(one-sided paired Wilcoxon test, $p_{{\mathrm{{Holm}}}} < {args.alpha:g}$)",
                 ha="center", va="bottom", fontsize=7.8, color="#333333")
    if args.preview:
        caption = "Preview   ·   N/A indicates missing retrieval motion data."
        if not args.no_significance:
            caption += " Motion dots require all seven tests for a dataset."
        fig.text(0.5, 0.045 / height, caption, ha="center", va="bottom",
                 fontsize=7.8, color="#555555")
    for ext in ("pdf", "png"):
        fig.savefig(args.output_dir / f"{args.prefix}_heatmap.{ext}", dpi=360, facecolor="white",
                    bbox_inches="tight", pad_inches=0.07)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "downstream_results")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "figures")
    parser.add_argument("--alpha", type=float, default=0.05, help="Threshold for Holm-adjusted p-values")
    parser.add_argument("--vlim", type=float, help="Symmetric color range in percentage points")
    parser.add_argument("--no-ce", action="store_true", help="Hide CE without changing Holm families")
    motion = parser.add_mutually_exclusive_group()
    motion.add_argument("--windows", type=Path, help="Folder containing saved per-window exports")
    motion.add_argument("--motion-summary", "--kappa-summary", type=Path,
                        help="Retrieval-only kappa_rho_summary.csv or previous retrieval summary")
    motion.add_argument("--no-motion", action="store_true", help="Reproduce the original heatmap")
    parser.add_argument("--require-motion", action="store_true",
                        help="Stop if any of the 35 distinct motion results are unavailable")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--no-significance", action="store_true", help="Skip test CSVs and markers")
    group.add_argument("--verify", action="store_true", help="Recompute tests and compare to saved CSVs")
    args = parser.parse_args()
    if args.require_motion and args.no_motion:
        parser.error("--require-motion and --no-motion are mutually exclusive")
    if not 0 < args.alpha < 1:
        parser.error("--alpha must be between 0 and 1")
    if args.vlim is not None and not (np.isfinite(args.vlim) and args.vlim > 0):
        parser.error("--vlim must be finite and positive")
    try:
        records = load_results(args)
    except (OSError, ValueError, KeyError, ImportError) as exc:
        parser.error(str(exc))
    missing = missing_motion(records, args)
    args.preview = bool(missing)
    args.prefix = PREFIX + ("_preview" if missing else "")
    if missing:
        message = (f"Missing {len(missing)}/35 distinct motion results. Supply the per-window "
                   "exports via --windows or a retrieval_loss CSV via --motion-summary.")
        if args.require_motion:
            parser.error(message)
        print(message, "Only a labelled preview will be written.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot(records, args)
    with (args.output_dir / f"{args.prefix}_summary.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    if args.verify:
        print("Verified saved retrieval head tests against subject-level AURC and R_all.")
    if not args.no_significance:
        tests = [r for r in records if r["significant_vs_random"] is not None and
                 (r["strategy"] != "motion" or r["fine_tuning_pct"] or r["head"] == HR_HEADS[0])]
        n_sig = sum(r["significant_vs_random"] for r in tests)
        print(f"{n_sig}/{len(tests)} distinct tests significant at Holm-adjusted p < {args.alpha:g}.")
    print(f"Saved {args.prefix} heatmap (PDF, PNG) and summary (CSV) in {args.output_dir}")


if __name__ == "__main__":
    main()
