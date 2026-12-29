#!/usr/bin/env python3
"""Upstream HR risk--coverage figures, drawn from the CSVs of upstream_hr.py.

Input: risk_coverage_per_user.csv (one MSE per subject, head, regime, ranking
score and coverage). No model, GPU or raw data is needed.

Outputs in --output-dir:
  risk_coverage.{png,pdf}         Main text. Windows ranked by each head's HR
                                  uncertainty (mean over subjects, +/-1 SD), with
                                  the head's random-rejection reference (dotted).
  risk_coverage_motion.{png,pdf}  Supplementary. Top: the same curves against the
                                  motion baseline (dashed). Bottom: paired
                                  difference MSE(motion) - MSE(HR uncertainty),
                                  mean over subjects with its 95% CI.
  risk_coverage_vs_motion.csv     Both rankings against random rejection and
                                  against each other, per head and regime.

Random rejection keeps an arbitrary subset of windows, so its expected MSE is the
full-coverage MSE at every coverage. The motion ranking does not depend on the
head, but its MSE does: it is computed on that head's own predictions.

Run from the repository root:
    python plot_upstream_risk_coverage.py
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy import stats

# Same labels, colors and markers as plot_r1_vs_f1.py.
HEADS = {
    'gaussian': dict(label='Gaussian NLL', color='#D95F02', marker='p'),
    'student_t': dict(label='Student-t NLL', color='#7B52AB', marker='h'),
    'mc_dropout': dict(label='MC Dropout', color='#009E91', marker='D'),
}
TITLES = {0: 'Heads-only fine-tuning (0%)', 25: 'Partial fine-tuning (25%)',
          100: 'Full fine-tuning (100%)'}
STYLE = {
    'font.family': 'serif', 'font.serif': ['DejaVu Serif', 'Times New Roman', 'serif'],
    'font.size': 8, 'axes.titlesize': 8.5, 'axes.titleweight': 'bold',
    'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'legend.fontsize': 7.5, 'axes.linewidth': 0.7, 'xtick.major.width': 0.6,
    'ytick.major.width': 0.6, 'pdf.fonttype': 42, 'ps.fonttype': 42,
}
DOTTED = (0, (1, 1.5))
DASHED = (0, (3.2, 1.6))
WIDTH = 7.14  # Inches: text width of the two-column IEEE page.


def marker_size(head):
    return 3.0 if head == 'mc_dropout' else 4.0


def subject_table(curves, regime, head, score):
    """Subjects x coverage (100, 90, ..., 10) MSE table of one curve."""
    rows = curves[(curves.finetuning == regime) & (curves.method == head) &
                  (curves.score == score)]
    table = rows.pivot(index='user_id', columns='coverage_pct', values='mse')
    return table.sort_index(axis=1, ascending=False)


def style_axis(ax):
    ax.set_xlim(103, 7)
    ax.set_xticks([100, 70, 40, 10])
    ax.grid(color='#D5D5D5', alpha=0.7, linewidth=0.5)
    ax.set_axisbelow(True)


def save(fig, stem):
    for ext in ('png', 'pdf'):
        fig.savefig(stem.with_suffix('.' + ext), dpi=450, facecolor='white')
    plt.close(fig)


def head_handles():
    return [Line2D([], [], color=s['color'], marker=s['marker'], linewidth=1.3,
                   markersize=marker_size(h) + 1, label=s['label'])
            for h, s in HEADS.items()]


def plot_main(curves, stem, regimes):
    """HR-uncertainty ranking against random rejection."""
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, len(regimes), figsize=(WIDTH, 2.2),
                                 sharey=True, squeeze=False)
        for ax, regime in zip(axes[0], regimes):
            for head, s in HEADS.items():
                table = subject_table(curves, regime, head, 'hr_uncertainty')
                x = table.columns.to_numpy(dtype=float)
                mean, sd = table.mean(), table.std(ddof=1)
                ax.fill_between(x, (mean - sd).to_numpy(), (mean + sd).to_numpy(), color=s['color'],
                                alpha=0.13, linewidth=0)
                ax.plot([100, 10], [mean[100.0]] * 2, color=s['color'],
                        linestyle=DOTTED, linewidth=1.1)
                ax.plot(x, mean, color=s['color'], marker=s['marker'], linewidth=1.3,
                        markersize=marker_size(head))
            style_axis(ax)
            ax.set_title(TITLES[regime])
            ax.set_xlabel('Coverage (%)')
        axes[0, 0].set_ylim(0, 1.8)  # MSE >= 0: the SD bands are cut at zero.
        axes[0, 0].set_ylabel('MSE (standardized HR)')
        handles = head_handles() + [
            Line2D([], [], color='#444444', linestyle=DOTTED, linewidth=1.3,
                   label='Random rejection')]
        fig.legend(handles=handles, loc='lower center', ncol=4, frameon=False,
                   columnspacing=2.0, handlelength=2.4, handletextpad=0.6)
        fig.tight_layout(rect=[0, 0.095, 1, 1], w_pad=1.2)
        save(fig, stem)


def plot_motion(curves, stem, regimes):
    """HR-uncertainty ranking against the motion baseline."""
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, len(regimes), figsize=(WIDTH, 4.35), sharey='row',
                                 sharex=True, squeeze=False,
                                 gridspec_kw={'height_ratios': [1.25, 1]})
        for k, regime in enumerate(regimes):
            top, low = axes[0, k], axes[1, k]
            low.axhline(0, color='#444444', linewidth=0.8)
            for head, s in HEADS.items():
                unc = subject_table(curves, regime, head, 'hr_uncertainty')
                mot = subject_table(curves, regime, head, 'motion')
                x, size = unc.columns.to_numpy(dtype=float), marker_size(head)
                top.plot(x, unc.mean(), color=s['color'], marker=s['marker'],
                         linewidth=1.3, markersize=size)
                top.plot(x, mot.mean(), color=s['color'], marker=s['marker'],
                         linestyle=DASHED, linewidth=1.0, markersize=size,
                         markerfacecolor='white', markeredgewidth=0.8)
                diff = mot - unc  # Paired: same subject, same predictions.
                half = stats.t.ppf(0.975, len(diff) - 1) * diff.std(ddof=1) / np.sqrt(len(diff))
                low.fill_between(x, (diff.mean() - half).to_numpy(),
                                 (diff.mean() + half).to_numpy(),
                                 color=s['color'], alpha=0.2, linewidth=0)
                low.plot(x, diff.mean(), color=s['color'], marker=s['marker'],
                         linewidth=1.3, markersize=size)
            style_axis(top)
            style_axis(low)
            top.set_title(TITLES[regime])
            low.set_xlabel('Coverage (%)')
        axes[0, 0].set_ylim(0, 1.65)
        axes[0, 0].set_ylabel('MSE (standardized HR)')
        axes[1, 0].set_ylabel('MSE difference\n(motion $-$ HR uncertainty)')
        axes[1, len(regimes) // 2].text(
            0.5, 0.06, 'above 0: HR uncertainty better\nbelow 0: motion better',
            transform=axes[1, len(regimes) // 2].transAxes, ha='center', va='bottom',
            fontsize=7, color='#444444')
        handles = head_handles() + [
            Line2D([], [], color='#444444', marker='o', linewidth=1.3, markersize=4,
                   label='HR uncertainty'),
            Line2D([], [], color='#444444', marker='o', linestyle=DASHED, linewidth=1.0,
                   markersize=4, markerfacecolor='white', label='Motion baseline')]
        fig.legend(handles=handles, loc='lower center', ncol=5, frameon=False,
                   columnspacing=1.6, handlelength=2.8, handletextpad=0.6)
        fig.tight_layout(rect=[0, 0.05, 1, 1], w_pad=1.2, h_pad=1.0)
        fig.align_ylabels(axes[:, 0])
        save(fig, stem)


def holm(p):
    """Holm-adjusted p-values."""
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    scaled = p[order] * np.arange(len(p), 0, -1)
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(np.maximum.accumulate(scaled), 1.0)
    return adjusted


def compare_rankings(curves, regimes):
    """Mean MSE over the ten coverages, per subject: HR uncertainty, motion, random.

    Relative improvement of a ranking = 100 * (full-coverage MSE - mean MSE) /
    full-coverage MSE, averaged over subjects. Tests are paired Wilcoxon tests on
    the subject-level mean MSE: one-sided against random rejection, two-sided
    between the rankings, each Holm-corrected over all head--regime settings.
    """
    rows = []
    for regime in regimes:
        for head in HEADS:
            unc = subject_table(curves, regime, head, 'hr_uncertainty')
            mot = subject_table(curves, regime, head, 'motion').loc[unc.index]
            full, u, m = unc[100.0], unc.mean(axis=1), mot.mean(axis=1)
            rows.append({
                'finetuning': regime, 'method': head, 'n_users': len(unc),
                'mse_full_coverage': full.mean(),
                'mse_mean_hr_uncertainty': u.mean(), 'mse_mean_motion': m.mean(),
                'rel_improvement_hr_uncertainty_pct': (100 * (full - u) / full).mean(),
                'rel_improvement_motion_pct': (100 * (full - m) / full).mean(),
                'users_hr_uncertainty_better_pct': 100 * (u < m).mean(),
                'p_hr_uncertainty_vs_random': stats.wilcoxon(full - u, alternative='greater')[1],
                'p_motion_vs_random': stats.wilcoxon(full - m, alternative='greater')[1],
                'p_hr_uncertainty_vs_motion': stats.wilcoxon(m - u)[1],
            })
    table = pd.DataFrame(rows)
    for column in [c for c in table if c.startswith('p_')]:
        table[column + '_holm'] = holm(table[column])
    return table


def make_outputs(curves, output_dir, regimes=None):
    """Write both figures and the comparison table; return the table."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    regimes = sorted(regimes or curves.finetuning.unique())
    plot_main(curves, output_dir / 'risk_coverage', regimes)
    plot_motion(curves, output_dir / 'risk_coverage_motion', regimes)
    table = compare_rankings(curves, regimes)
    table.to_csv(output_dir / 'risk_coverage_vs_motion.csv', index=False)
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--curves',
                        default='upstream_hr_risk_coverage/risk_coverage_per_user.csv')
    parser.add_argument('--output-dir', default=None,
                        help='Default: the folder of --curves.')
    args = parser.parse_args()
    curves = pd.read_csv(args.curves, dtype={'user_id': str})
    output_dir = args.output_dir or Path(args.curves).parent
    table = make_outputs(curves, output_dir)
    shown = ['finetuning', 'method', 'n_users', 'rel_improvement_hr_uncertainty_pct',
             'rel_improvement_motion_pct', 'p_hr_uncertainty_vs_motion_holm']
    print(table[shown].to_string(index=False, float_format='%.3g'))
    print('Saved figures and risk_coverage_vs_motion.csv to {}'.format(output_dir))


if __name__ == '__main__':
    main()
