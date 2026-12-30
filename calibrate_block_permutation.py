#!/usr/bin/env python3
"""How often does block_permutation_test.py give a false alarm?

Simulates scores and errors on the REAL activity blocks of the downstream
datasets (only the labels y of the .npz files are read) and counts how often
each criterion calls a score informative:

  shuffle test   p < 0.05 in block_permutation_test.py (one test, no Holm)
  interval rule  the bootstrap interval of the information estimate lies above
                 zero (above 0.04 for the conditional information)

Scenarios:
  unrelated       score unrelated to the errors; both vary mostly by block
  related         score related to the errors
  cond_unrelated  score related to a second score that drives the errors, but
                  adding nothing to it; the strength differs between subjects
  cond_related    score that adds information to the second score

In the "unrelated" scenarios, every detection is a false alarm (target: 5%).

    python calibrate_block_permutation.py --jobs 8
"""

from __future__ import annotations

import argparse
import os
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from block_permutation_test import combine, make_blocks, subject_tasks, subject_test

# name: (file template, subjects, mean error rate used in the simulation)
DATASETS = {
    "CAPTURE-24": ("capture24/capture24_subject_{}.npz", range(1, 151), .28),
    "HARTH": ("harth/harth_subject_{}.npz", range(0, 22), .42),
    "PAMAP2": ("pamap2/pamap_subject_{}_wrist.npz", (1, 2, 5, 6, 8), .33),
    "REALWORLD": ("realworld/realworld_subject_{}.npz", range(1, 16), .38),
    "USC-HAD": ("usc/usc_subject_{}.npz", range(1, 15), .36),
}
SCENARIOS = ("unrelated", "related", "cond_unrelated", "cond_related")
BLOCK_SHARE = .8     # share of the score variance that lies between blocks
BLOCK_ERROR_SD = 1.8  # SD between blocks of the log-odds of an error


def load_labels(root, name):
    template, subjects, _ = DATASETS[name]
    labels = []
    for s in subjects:
        with np.load(Path(root) / template.format(s), allow_pickle=False) as d:
            labels.append(np.unique(d["y"].reshape(-1), return_inverse=True)[1].reshape(-1))
    return labels


def simulate(labels, error_rate, scenario, rng):
    _, starts, lengths = make_blocks(labels, "block")
    n, k = len(labels), len(starts)
    block = np.repeat(np.arange(k), lengths)

    def score():
        return (np.sqrt(BLOCK_SHARE) * rng.normal(size=k)[block]
                + np.sqrt(1 - BLOCK_SHARE) * rng.normal(size=n))
    while True:
        first, second = score(), score()
        logit = np.log(error_rate / (1 - error_rate)) + BLOCK_ERROR_SD * rng.normal(size=k)[block]
        u, cond = first, None
        if scenario.startswith("cond"):
            cond = second
            logit = logit + .8 * second
            u = rng.uniform(.2, 1.2) * second + .7 * first
        if scenario in ("related", "cond_related"):
            logit = logit + first
        loss = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(float)
        if 0 < loss.mean() < 1:
            return loss, u, cond, labels


def one_study(task):
    name, labels, scenario, rep, n_perm = task
    rng = np.random.default_rng([rep, zlib.crc32(f"{name}|{scenario}".encode())])
    subjects = [(*simulate(y, DATASETS[name][2], scenario, rng), [rep, i])
                for i, y in enumerate(labels)]
    results = [subject_test(t) for t in subject_tasks(subjects, "block", n_perm)]
    _, _, p = combine(results, n_perm)
    real = np.array([r[0] for r in results])
    draws = real[rng.integers(0, len(real), (1000, len(real)))].mean(axis=1)
    return p < .05, np.percentile(draws, 2.5) > (.04 if scenario.startswith("cond") else 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="downstream_datasets")
    ap.add_argument("--datasets", nargs="*", default=list(DATASETS), choices=list(DATASETS))
    ap.add_argument("--reps", type=int, default=300, help="Simulated studies per scenario.")
    ap.add_argument("--reps-capture24", type=int, default=50, help="Same, for CAPTURE-24 (slow).")
    ap.add_argument("--n-perm", type=int, default=200)
    ap.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--output", type=Path, default=Path("figures/block_permutation/calibration.csv"))
    args = ap.parse_args()
    rows = []
    with ProcessPoolExecutor(args.jobs) as pool:
        for name in args.datasets:
            labels = load_labels(args.data, name)
            reps = args.reps_capture24 if name == "CAPTURE-24" else args.reps
            for scenario in SCENARIOS:
                out = np.array(list(pool.map(one_study, [(name, labels, scenario, r, args.n_perm)
                                                         for r in range(reps)])), dtype=float)
                rows.append(dict(dataset=name, scenario=scenario, studies=reps,
                                 shuffle_test=out[:, 0].mean(), interval_rule=out[:, 1].mean()))
                print(f"{name:<12}{scenario:<16}{reps:>5} studies   shuffle test {out[:, 0].mean():.3f}"
                      f"   interval rule {out[:, 1].mean():.3f}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output, index=False)
    print("Created:", args.output)


if __name__ == "__main__":
    main()
