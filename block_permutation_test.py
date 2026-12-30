#!/usr/bin/env python3
"""Is HR uncertainty informative, or could its kappa be luck?

kappa_rho_analysis.py treats the windows of a subject as independent. They are
not: during one activity block (for example, 5 minutes of sitting), consecutive
windows have similar scores and similar errors. A useless score can then give
kappa > 0 by chance. This script measures how large kappa gets by chance.

Method, for each subject:
  1. Split the recording into activity blocks (runs of the same true label).
  2. Shuffle the blocks of SCORES, so that they no longer match the ERRORS.
     Windows of a block stay together. When a short block takes the place of a
     much longer one, only its average moves, and the longer block keeps its own
     spread around the average (two scores cannot fill 100 windows).
  3. Recompute the information. Repeat --n-perm times.
The p-value is the share of shuffles whose mean over subjects is at least as
large as the real one. Errors, predictions and models are not changed.

Tests ("quantity" column):
  hr_information         HR uncertainty is informative      (kappa,  Theorem 1)
  motion_information     same, for the motion baseline
  entropy_information    same, for HAR entropy
  hr_beyond_motion       HR adds to the motion baseline     (Corollary 2)
  hr_beyond_entropy      HR adds to HAR entropy             (Corollary 2)
  motion_beyond_entropy  motion adds to HAR entropy         (Corollary 2)
For the three "beyond" tests, only the part of the score that the second score
does not predict is shuffled, so their relationship is kept. That prediction is
a curve learned from the other subjects, with a level and a slope per subject.

It needs only the per-window files windows_*.parquet / windows_*.csv.gz that
downstream_experiments.py saved. No GPU, no checkpoints, no training. Put it in
the repository root, next to kappa_rho_analysis.py, and run it from there:

    python block_permutation_test.py --n-perm 50           # quick trial
    python block_permutation_test.py --jobs 8              # full run

Outputs (in --output-dir, default figures/block_permutation):
    block_permutation_results.csv   one row per setting and test
    block_permutation_summary.txt   the counts to report in the paper

Reading the results:
  - p_holm < 0.05: the information is larger than chance.
  - p_holm >= 0.05: NOT proof that the score is useless. With few blocks per
    subject the test has little power.
  - gain_ci_excludes_zero: the 95% interval of the AURC gain excludes zero. By
    Theorem 1 this also implies information, whatever the sign of the gain.
  - chance_mean, chance_95: average and 95th percentile of the shuffled values,
    in the units of paper_value (kappa, or relative conditional variance).

Calibration: in simulations with the real activity blocks of the datasets and
scores unrelated to the errors, 2-9% of the tests gave p < 0.05 (target: 5%),
and 10-13% for hr_beyond_motion on REALWORLD, which has only 8 blocks per
subject. Read a p-value just below 0.05 there with care.
"""

from __future__ import annotations

import argparse
import os
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from kappa_rho_analysis import (DATASET_NAMES, META_COLUMNS, find_window_files, holm,
                                parse_window_filename, resolve_bins,
                                summarize_conditional, summarize_score)

INFORMATION = ("hr_information", "motion_information", "entropy_information")
QUANTITIES = INFORMATION + ("hr_beyond_motion", "hr_beyond_entropy", "motion_beyond_entropy")
HEADS = ("gaussian", "student_t", "mc_dropout")


# ----------------------------------------------------------------------------
# Blocks and shuffles
# ----------------------------------------------------------------------------
def make_blocks(labels, unit):
    """Return (flat, starts, lengths): window positions listed block by block."""
    codes = np.unique(np.asarray(labels), return_inverse=True)[1].reshape(-1)
    n = len(codes)
    flat = np.argsort(codes, kind="stable") if unit == "activity" else np.arange(n)
    ordered = codes[flat]
    starts = np.flatnonzero(np.r_[True, ordered[1:] != ordered[:-1]])
    return flat, starts, np.diff(np.r_[starts, n])


def shuffle_scores(moving, blocks, n_perm, rng):
    """Shuffled copies of a score (n_perm, n). Each block receives the average of
    a random block, and the deviations of that block if it has at least half the
    length, else its own; deviations are circularly shifted by a random offset."""
    flat, starts, lengths = blocks
    n, k = len(flat), len(starts)
    block = np.repeat(np.arange(k), lengths)
    within = np.arange(n) - starts[block]
    values = moving[flat]
    averages = np.add.reduceat(values, starts) / lengths
    deviations = values - averages[block]
    source = np.argsort(rng.random((n_perm, k)), axis=1)
    donor = np.where(2 * lengths[source] >= lengths, source, np.arange(k))
    offset = (rng.random((n_perm, k)) * lengths[donor]).astype(np.int64)
    donor_w = donor[:, block]
    moved = starts[donor_w] + (within + offset[:, block]) % lengths[donor_w]
    out = np.empty((n_perm, n))
    out[:, flat] = averages[source][:, block] + deviations[moved]
    return out


def random_tie_ranks(values, rng):
    values = np.asarray(values, dtype=float)
    ranks = np.empty(len(values), dtype=np.int64)
    ranks[np.lexsort((rng.random(len(values)), values))] = np.arange(len(values))
    return ranks


def to_uint16(x):
    """Quantise to 65,536 levels: NumPy then uses a fast radix sort."""
    low, high = x.min(axis=1, keepdims=True), x.max(axis=1, keepdims=True)
    return ((x - low) / np.maximum(high - low, 1e-12) * 65535).astype(np.uint16)


# ----------------------------------------------------------------------------
# Same estimators as kappa_rho_analysis.py, for many shuffles at once
# ----------------------------------------------------------------------------
def bin_starts(n, n_bins):
    return -(-np.arange(n_bins) * n // n_bins)


def cell_terms(scores, loss, n_bins, n_total, r_all):
    """Sum over equal-count score bins of the terms of V_s - C_s (one per row)."""
    n = scores.shape[1]
    starts = bin_starts(n, n_bins)
    sizes = np.diff(np.r_[starts, n]).astype(float)
    errors = np.add.reduceat(loss[np.argsort(scores, axis=1, kind="stable")], starts, axis=1)
    rate, weight = errors / sizes, sizes / n_total
    noise = np.where(sizes > 1, weight * (1 - weight) / np.maximum(sizes - 1, 1), 0.0)
    return (weight * (rate - r_all) ** 2 - noise * rate * (1 - rate)).sum(axis=1)


def common_scale(columns):
    """Put a score on one bell-shaped scale shared by all subjects of a dataset.
    It is increasing, so the ranking inside each subject does not change."""
    pooled = np.sort(np.concatenate(columns))
    out = []
    for x in columns:
        p = (np.searchsorted(pooled, x, "left") + np.searchsorted(pooled, x, "right") + 1)
        p = p / (2.0 * len(pooled) + 2.0)
        out.append(np.log(p / (1 - p)) / 1.7)
    return out


def curves_from_others(scores, conds, n_levels=20):
    """For each subject, the average score as a function of the second score in
    all OTHER subjects: a list of (levels of the second score, average score)."""
    edges = np.quantile(np.concatenate(conds), np.arange(1, n_levels) / n_levels)
    level = [np.searchsorted(edges, c, "right") for c in conds]

    def totals(values):
        return np.array([np.bincount(l, weights=v, minlength=n_levels) for l, v in zip(level, values)])
    count = totals([np.ones(len(c)) for c in conds])
    sum_c, sum_s = totals(conds), totals(scores)
    curves = []
    for i in range(len(conds)):
        n = count.sum(axis=0) - count[i]
        ok = n > 0
        curves.append(((sum_c.sum(axis=0) - sum_c[i])[ok] / n[ok],
                       (sum_s.sum(axis=0) - sum_s[i])[ok] / n[ok]))
    return curves


def predicted_part(score, cond, curve):
    """Score predicted from the second score: curve of the other subjects,
    with this subject's own level and slope."""
    x = np.interp(cond, *curve)
    x = x - x.mean()
    spread = float(x @ x)
    slope = float(x @ (score - score.mean())) / spread if spread > 1e-12 else 0.0
    return score.mean() + slope * x


def leverage_correction(blocks):
    """Fitting a level and a slope removes 2 degrees of freedom, and the unit of
    information is the block. Without this factor, the shuffled scores would vary
    too little in subjects with few blocks."""
    effective = blocks[2].sum() ** 2 / float((blocks[2] ** 2).sum())
    return np.sqrt(effective / max(effective - 2, 1.0))


def subject_test(task):
    """Real value and chance values of one subject for one test, over R_all^2."""
    loss, score, cond, curve, labels, unit, n_perm, seed = task
    n, r_all = len(loss), float(loss.mean())
    rng = np.random.default_rng(seed)
    ranks = random_tie_ranks(score, rng)
    blocks = make_blocks(labels, unit)

    if cond is None:
        n_bins = resolve_bins("auto", n)

        def statistic(scores):
            return cell_terms(scores, loss, n_bins, n, r_all)
        fitted, inflate = np.zeros(n), 1.0
    else:
        k = 3 if n < 1500 else 5
        cond_ranks = random_tie_ranks(cond, rng)
        cond_bin = cond_ranks * k // n
        members = [np.flatnonzero(cond_bin == b) for b in range(k)]
        base = float(cell_terms(cond_ranks[None, :], loss, k, n, r_all)[0])

        def statistic(scores):
            return sum(cell_terms(scores[:, m], loss[m], k, n, r_all) for m in members) - base
        fitted, inflate = predicted_part(score, cond, curve), leverage_correction(blocks)

    real = float(statistic(ranks[None, :])[0])
    chance, chunk = np.empty(n_perm), max(1, 1_500_000 // n)
    for first in range(0, n_perm, chunk):
        size = min(chunk, n_perm - first)
        shuffled = fitted + shuffle_scores(inflate * (score - fitted), blocks, size, rng)
        chance[first:first + size] = statistic(to_uint16(shuffled))
    return real / r_all ** 2, chance / r_all ** 2, len(blocks[1])


# ----------------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------------
def read_needed(path):
    """Read only the raw scores (the full CAPTURE-24 files are large)."""
    parquet = path.suffix == ".parquet"
    if parquet:
        import pyarrow.parquet as pq
        columns = pq.ParquetFile(path).schema_arrow.names
    else:
        columns = pd.read_csv(path, nrows=0).columns.tolist()
    sources = [c for c in columns if c not in META_COLUMNS and "/" not in c]
    keep = [c for c in ("subject", "window", "y_true", "loss", "motion", "har_entropy") if c in columns]
    missing = {"subject", "window", "y_true", "loss"} - set(keep)
    if missing:
        raise SystemExit(f"{path}: missing column(s) {sorted(missing)}")
    df = (pd.read_parquet(path, columns=keep + sources) if parquet
          else pd.read_csv(path, usecols=keep + sources))
    df["subject"] = df["subject"].astype(str)
    return df.sort_values(["subject", "window"], kind="stable"), sources


def plan(source, has_motion, has_entropy):
    """(quantity, score column, second-score column) for one HR head."""
    rows = [("hr_information", source, None)]
    if has_motion:
        rows += [("motion_information", "motion", None), ("hr_beyond_motion", source, "motion")]
    if has_entropy:
        rows += [("entropy_information", "har_entropy", None),
                 ("hr_beyond_entropy", source, "har_entropy")]
    if has_motion and has_entropy:
        rows.append(("motion_beyond_entropy", "motion", "har_entropy"))
    return rows


def seed_for(seed, *parts):
    return [seed, zlib.crc32("|".join(map(str, parts)).encode())]


def subject_tasks(subjects, unit, n_perm):
    """Build the tasks of one test. subjects: list of (loss, score, cond, labels, seed)."""
    scores = common_scale([x[1] for x in subjects])
    if subjects[0][2] is None:
        conds = curves = [None] * len(subjects)
    else:
        conds = common_scale([x[2] for x in subjects])
        curves = curves_from_others(scores, conds)
    return [(x[0], score, cond, curve, x[3], unit, n_perm, x[4])
            for x, score, cond, curve in zip(subjects, scores, conds, curves)]


def combine(results, n_perm):
    """Average over subjects; p = share of shuffles at least as large as the real value."""
    real = float(np.mean([r[0] for r in results]))
    chance = np.mean([r[1] for r in results], axis=0)
    return real, chance, (1 + int(np.sum(chance >= real - 1e-12))) / (n_perm + 1)


def run_test(pool, groups, score_col, cond_col, args, dataset):
    subjects = []
    for subject, g in groups:
        loss = g["loss"].to_numpy(dtype=float)
        if not 0 < loss.mean() < 1 or len(loss) < (8 if cond_col is None else 18):
            continue  # same exclusions as kappa_rho_analysis.py
        subjects.append((loss, g[score_col].to_numpy(dtype=float),
                         None if cond_col is None else g[cond_col].to_numpy(dtype=float),
                         g["y_true"].to_numpy(), seed_for(args.seed, dataset, subject)))
    tasks = subject_tasks(subjects, args.unit, args.n_perm)
    results = list(pool.map(subject_test, tasks) if pool else map(subject_test, tasks))
    real, chance, p = combine(results, args.n_perm)
    return dict(n_subjects=len(results), median_blocks=float(np.median([r[2] for r in results])),
                real=real, chance_mean=float(chance.mean()),
                chance_95=float(np.quantile(chance, .95)), p_perm=p)


def paper_values(df, quantity, score_col, cond_col, args):
    """The numbers already in the paper, from the same functions and seed."""
    if cond_col is not None:
        s = summarize_conditional(df, "loss", score_col, cond_col, args.n_boot, 0)
        return dict(paper_value=s["tau_cond"], paper_ci_low=s["tau_cond_lo"],
                    paper_ci_high=s["tau_cond_hi"])
    s = summarize_score(df, "loss", score_col, "auto", args.n_boot, 0)[0]
    return dict(paper_value=s["rel_kappa"], paper_ci_low=s["rel_kappa_lo"],
                paper_ci_high=s["rel_kappa_hi"],
                gain_pct=100 * s["rel_delta"], gain_lo_pct=100 * s["rel_delta_lo"],
                gain_hi_pct=100 * s["rel_delta_hi"],
                gain_ci_excludes_zero=bool(s["rel_delta_lo"] > 0 or s["rel_delta_hi"] < 0))


def analyse(files, args, pool):
    rows = []
    for path in files:
        key, depth, _ = parse_window_filename(path)
        dataset = DATASET_NAMES.get(key, key)
        if args.datasets and key not in args.datasets and dataset not in args.datasets:
            continue
        started = time.time()
        df, sources = read_needed(path)
        groups = list(df.groupby("subject", sort=False))
        done = {}
        for source in sources:
            for quantity, score_col, cond_col in plan(source, "motion" in df, "har_entropy" in df):
                if args.quantities and quantity not in args.quantities:
                    continue
                if (score_col, cond_col) not in done:
                    t = run_test(pool, groups, score_col, cond_col, args, dataset)
                    # kappa is the square root of tau; the "beyond" values are variances
                    scale = np.sqrt if cond_col is None else (lambda v: v)
                    done[score_col, cond_col] = dict(
                        paper_values(df, quantity, score_col, cond_col, args),
                        chance_mean=float(scale(max(t["chance_mean"], 0))),
                        chance_95=float(scale(max(t["chance_95"], 0))),
                        above_chance=float(scale(max(t["real"] - t["chance_mean"], 0))),
                        p_perm=t["p_perm"], n_subjects=t["n_subjects"],
                        median_blocks_per_subject=t["median_blocks"])
                rows.append(dict(dataset=dataset, fine_tuning_pct=depth, head=source,
                                 quantity=quantity, window_file=path.name,
                                 test_id=f"{path.name}|{score_col}|{cond_col}",
                                 **done[score_col, cond_col]))
        print(f"{path.name}: {len(groups)} subjects, {len(df)} windows, "
              f"{time.time() - started:.0f} s", flush=True)
    return pd.DataFrame(rows)


def add_holm(table):
    """Holm within dataset x test, over the distinct tests of the three HR heads."""
    table["p_holm"] = np.nan
    for _, block in table[table["head"].isin(HEADS)].groupby(["dataset", "quantity"]):
        unique = block.drop_duplicates("test_id")
        adjusted = dict(zip(unique["test_id"], holm(unique["p_perm"].to_numpy())))
        table.loc[block.index, "p_holm"] = block["test_id"].map(adjusted)
    table["above_chance_significant"] = table["p_holm"] < 0.05
    return table


def summary_text(table, args):
    t = table[table["head"].isin(HEADS)].drop_duplicates(["quantity", "test_id"])
    lines = [f"Block permutation test: {args.n_perm} shuffles, unit = {args.unit}, seed = {args.seed}",
             "Holm-corrected within each dataset and test (alpha = 0.05).", ""]

    def count(rows, column):
        return f"{int(rows[column].eq(True).sum())}/{len(rows)}"

    for quantity in QUANTITIES:
        q = t[t["quantity"] == quantity].copy()
        if q.empty:
            continue
        lines.append(quantity)
        info = quantity in INFORMATION
        if info:
            q["either"] = q["above_chance_significant"] | q["gain_ci_excludes_zero"].eq(True)
            lines.append(f"  {'dataset':<12}{'shuffle test':>14}{'gain interval':>15}{'either':>9}")
        else:
            lines.append(f"  {'dataset':<12}{'shuffle test':>14}")
        for name, d in [*((x, q[q["dataset"] == x]) for x in q["dataset"].unique()), ("ALL", q)]:
            line = f"  {name:<12}{count(d, 'above_chance_significant'):>14}"
            if info:
                line += f"{count(d, 'gain_ci_excludes_zero'):>15}{count(d, 'either'):>9}"
            lines.append(line)
        lines.append("")
    lines += ["shuffle test  = information larger than chance (p_holm < 0.05)",
              "gain interval = 95% interval of the AURC gain excludes zero (Theorem 1)",
              "Not significant does not mean uninformative: it means not shown."]
    return "\n".join(lines)


def check_against_paper(table, folder):
    """The recomputed values should equal the ones stored for the paper."""
    checks = [("kappa_rho_summary.csv", "hr_information", "rel_kappa", "strategy", "raw_hr"),
              ("conditional_information.csv", "hr_beyond_motion", "tau_cond", "quantity", "hr_beyond_motion")]
    keys = ["dataset", "fine_tuning_pct", "head"]
    for name, quantity, column, field, value in checks:
        path = Path(folder) / name
        if not path.is_file():
            continue
        ref = pd.read_csv(path)
        merged = table[table["quantity"] == quantity].merge(
            ref.loc[ref[field] == value, keys + [column]], on=keys)
        if len(merged):
            gap = (merged["paper_value"] - merged[column]).abs().max()
            # tied scores are ordered at random, which can move kappa by about 1e-5
            verdict = "OK" if gap < 1e-4 else "WARNING: these window files are not the ones used in the paper"
            print(f"check against {path}: {len(merged)} settings, largest difference {gap:.1e}  {verdict}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--windows", nargs="*", default=["downstream_results"],
                    help="Folders (searched recursively) or per-window files.")
    ap.add_argument("--output-dir", type=Path, default=Path("figures/block_permutation"))
    ap.add_argument("--n-perm", type=int, default=2000, help="Number of shuffles (default 2000).")
    ap.add_argument("--unit", choices=["block", "activity"], default="block",
                    help="What is shuffled: each activity block (default), or all blocks of an "
                         "activity together (stricter; a sensitivity check).")
    ap.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1), help="Parallel processes.")
    ap.add_argument("--datasets", nargs="*", help="Subset, e.g. usc pamap (default: all).")
    ap.add_argument("--quantities", nargs="*", choices=QUANTITIES, help="Subset of tests (default: all).")
    ap.add_argument("--n-boot", type=int, default=2000, help="Bootstrap samples, as in the paper.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reference", default="figures", help="Folder with the CSVs used in the paper.")
    args = ap.parse_args(argv)

    files = find_window_files(args.windows)
    if not files:
        raise SystemExit("No windows_*.parquet / windows_*.csv.gz files found under "
                         f"{args.windows}. Use --windows to give their folder.")
    pool = ProcessPoolExecutor(args.jobs) if args.jobs > 1 else None
    try:
        table = analyse(files, args, pool)
    finally:
        if pool:
            pool.shutdown()
    if table.empty:
        raise SystemExit("No setting matched --datasets / --quantities.")
    table = add_holm(table)
    text = summary_text(table, args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    table.drop(columns="test_id").to_csv(args.output_dir / "block_permutation_results.csv", index=False)
    (args.output_dir / "block_permutation_summary.txt").write_text(text + "\n", encoding="utf-8")
    print("\n" + text + "\n")
    check_against_paper(table, args.reference)
    print("Created:", args.output_dir / "block_permutation_results.csv",
          args.output_dir / "block_permutation_summary.txt", sep="\n  ")


if __name__ == "__main__":
    main()
