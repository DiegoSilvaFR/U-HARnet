# U-HARnet

**Can the uncertainty of a heart-rate model tell us when an activity-recognition model is wrong?**

Smartwatches record heart rate (HR) automatically, but activity labels are costly to collect. So we train a model to predict HR from wrist acceleration, keep the uncertainty of its predictions, and test whether that uncertainty points to the errors of a human activity recognition (HAR) classifier.

This repository has the code, trained models and results of the paper *Cross-Task Uncertainty Transfer Through Information and Alignment in Human Activity Recognition* (see [Citation](#citation)).

![Overview of U-HARnet in four parts: wearable data, heart-rate regression, activity recognition, and uncertainty transfer](figures/pipeline.jpg)

1. **Data.** Smartwatch recordings from daily life give 10-second acceleration windows, each with its heart rate.
2. **Upstream task.** A pretrained encoder ([OxWearables `harnet10`](https://github.com/OxWearables/ssl-wearables)) learns to predict HR. We compare three uncertainty heads (Gaussian, Student-t, MC Dropout) and three amounts of fine-tuning (heads only, partial, full).
3. **Downstream task.** The encoder is reused for HAR, with a linear classifier tested on people it has never seen.
4. **Transfer.** The HR uncertainty *u* ranks the HAR predictions. If the ranking is useful, rejecting the most uncertain windows lowers the error rate.

## The main idea

A score can fail to detect errors for two different reasons: it knows nothing about them, or it knows something but ranks them in the wrong direction. The paper proves that the gain over random rejection splits exactly into these two parts:

$$R_{\text{all}} - \text{AURC} = \kappa \cdot \rho$$

- **AURC** is the area under the risk–coverage curve (lower is better), and **R_all** is the error rate with no rejection, which is also the expected AURC of random rejection.
- **κ, information:** how much the error rate changes with the score.
- **ρ, alignment** (from −1 to 1): positive if a higher score means more errors, negative if the ranking is inverted.

## Main results

We tested 45 settings: 5 HAR datasets × 3 uncertainty heads × 3 fine-tuning regimes.

- HR uncertainty was informative about HAR errors beyond chance in **30 of 45** settings.
- Its ranking was **inverted in 28 of 45**. Learning the direction from the training subjects corrected all 28, but reversed 4 others.
- The clearest benefit was on CAPTURE-24, where HR uncertainty lowered AURC by up to **48%** compared with random rejection. For reference, motion intensity alone reached 44%, and the classifier's entropy with the original encoder reached 48%.
- HR uncertainty added information to motion intensity in 31 of 45 settings. Once the classifier's entropy was added to both, it never significantly outperformed motion.
- Full fine-tuning with squared-error loss raised macro-F1 significantly on HARTH (0.53 to 0.62) and REALWORLD (0.66 to 0.76).

## What is in the repository

| Path | Contents |
| --- | --- |
| `ssl_wearables/` | Encoder code, HR training script, and all trained models (`output_hr/`) |
| `downstream_experiments.py`, `linear_probe.py` | HAR evaluation: retrieval, linear classifier, uncertainty scores, statistical tests |
| `kappa_rho_analysis.py`, `block_permutation_test.py` | Estimates of information and alignment, and the test against chance |
| `upstream_hr.py`, `benchmark_upstream_*.py` | HR evaluation |
| `plot_*.py` | One script per figure |
| `run_pipeline.sh` | HAR evaluation and its analysis, for all datasets |
| `downstream_results/`, `upstream_hr_risk_coverage/`, `figures/` | Stored results and figures |

**Not included:** the HAR datasets (download them from the links [below](#2-prepare-the-har-datasets)), the HR recordings of the 270 study participants, and the per-window score files, which the pipeline creates.

In file names and results, `0`, `25` and `100` are the percentage of the encoder that was fine-tuned: heads only, partial and full.

## Quick start: redraw the figures

This uses the stored results, so it needs no GPU, no datasets and no PyTorch.

```bash
git clone https://github.com/DiegoSilvaFR/U-HARnet.git    # about 250 MB, with the trained models
cd U-HARnet
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install numpy pandas scipy "matplotlib>=3.7"
```

Run the scripts from the repository root:

| Command | Figure in the paper |
| --- | --- |
| `python plot_upstream_risk_coverage.py` | Fig. 2: HR error vs. coverage |
| `python plot_r1_vs_f1.py` | Fig. 3: retrieval vs. classification |
| `python plot_aurc_improvement_heatmap.py` | Fig. 4: AURC gain over random rejection |
| `python plot_information_alignment_map.py` | Fig. 5: alignment |
| `python plot_retrieval_aurc_improvement_heatmap.py --motion-summary figures/retrieval_aurc_relative_improvement_summary.csv` | Fig. S1: AURC gain for retrieval errors |
| `python plot_motion_controls_heatmap.py` | Fig. S2: comparison with motion intensity |

Fig. 2 is saved in `upstream_hr_risk_coverage/` and the others in `figures/`.

## Reproduce the HAR experiments

### 1. Install the remaining packages

```bash
pip install torch scikit-learn pyarrow
```

A CUDA GPU is strongly recommended. Without one, the code falls back to the CPU, which is practical only for the smaller datasets. The first run downloads the original encoder through `torch.hub`.

### 2. Prepare the HAR datasets

| Dataset | `--dataset-name` | Files in `downstream_datasets/` | Subject IDs | Sensor |
| --- | --- | --- | --- | --- |
| [CAPTURE-24](https://ora.ox.ac.uk/objects/uuid:99d7c092-d865-4a19-b096-cc16440cd001) | `capture24` | `capture24/capture24_subject_<id>.npz` | 1–150 | Dominant wrist |
| [HARTH](https://archive.ics.uci.edu/dataset/779/harth) | `harth` | `harth/harth_subject_<id>.npz` | 0–21 | Right thigh |
| [PAMAP2](https://archive.ics.uci.edu/dataset/231/pamap2+physical+activity+monitoring) | `pamap` | `pamap2/pamap_subject_<id>.npz` | 1, 2, 5, 6, 8 | Dominant wrist |
| [REALWORLD](https://www.uni-mannheim.de/dws/research/projects/activity-recognition/dataset/dataset-realworld) | `realworld` | `realworld/realworld_subject_<id>.npz` | 1–15 | Forearm |
| [USC-HAD](https://sipi.usc.edu/had/) | `usc` | `usc/usc_subject_<id>.npz` | 1–14 | Right hip |

Each subject is one `.npz` file with two arrays:

| Array | Shape | Contents |
| --- | --- | --- |
| `X` | `(windows, 3, 300)` | Acceleration in **g**: 10 seconds at **30 Hz**, axes x, y, z |
| `y` | `(windows,)` | Integer activity label, with the same meaning for every subject |

The scripts that converted the original downloads are not part of the repository. The [example below](#use-your-own-har-dataset) shows how to write files in this format, and Section S-II-C of the Supplementary Material lists the activities used.

### 3. Run

On Linux, WSL or Git Bash:

```bash
bash run_pipeline.sh                        # all five datasets
DATASETS="harth usc" bash run_pipeline.sh   # only some of them
SKIP_DOWNSTREAM=1 bash run_pipeline.sh      # only the analysis, after a full run
```

This evaluates the models and creates Figs. 4, 5, S1 and S2. **It overwrites the stored results**, so commit or copy them first. Logs are saved in `logs/`.

To run a single dataset:

```bash
python downstream_experiments.py \
  --dataset-name harth \
  --dataset-root downstream_datasets/harth/harth_subject_ \
  --output-dir downstream_results/harth
```

### 4. Test the information against chance

This test decides which settings the paper calls informative. It reads the per-window files saved by step 3 and does not need a GPU:

```bash
python block_permutation_test.py --n-perm 50    # quick trial
python block_permutation_test.py                # full test, 2,000 shuffles
```

`python kappa_rho_analysis.py --help` lists the sensitivity checks (number of bins, thinning, retrieval errors).

## Reading the results

Each dataset folder in `downstream_results/` has one JSON file with the results of every subject and CSV files with the summaries and tests. `aurc_vs_random_*.csv` compares each score with random rejection, and `alignment_pairwise_holm_*.csv` compares the scores with each other.

The scores have these names in the files, where `<head>` is `gaussian`, `student_t` or `mc_dropout`:

| Score in the paper | Name in the files | Letter in the tests |
| --- | --- | --- |
| Raw HR | `<head>` | A |
| Aligned HR | `<head>/logistic_hr` | B |
| HAR entropy | `<head>/har_entropy` | C |
| HR+Entropy | `<head>/fusion` | D |
| Aligned entropy | `<head>/logistic_har_entropy` | E |
| Aligned motion | `<head>/logistic_motion` | F |
| Motion+Entropy | `<head>/motion_fusion` | G |
| HR+Motion+Entropy | `<head>/full_fusion` | H |

"Aligned" and "+" scores are logistic regressions fitted only on the training subjects. For example, `D_vs_E` asks whether HR uncertainty adds anything to the classifier's entropy. `CE` is a reference score from the encoder's original pretraining heads, which never saw heart rate.

## Use your own HAR dataset

You need labeled acceleration only, with no heart rate, from at least three subjects.

**1. Create one file per subject.** This example assumes a CSV already in g and at 30 Hz, with the columns `user_id, timestamp, acc_x, acc_y, acc_z, target` and the time in seconds. If your data has another sampling rate, filter and resample it first.

```python
from pathlib import Path
import numpy as np
import pandas as pd

FS, WINDOW = 30, 300                       # 30 Hz, 10 seconds
out = Path("downstream_datasets/mydataset")
out.mkdir(parents=True, exist_ok=True)

df = pd.read_csv("mydataset_30hz.csv").dropna().sort_values(["user_id", "timestamp"])
df["label"] = df["target"].astype("category").cat.codes

for user, rec in df.groupby("user_id"):
    # A window must not cross a change of activity or a gap in the recording.
    new_segment = rec["label"].diff().ne(0) | rec["timestamp"].diff().gt(1.5 / FS)
    X, y = [], []
    for _, seg in rec.groupby(new_segment.cumsum()):
        xyz = seg[["acc_x", "acc_y", "acc_z"]].to_numpy(np.float32)
        for i in range(0, len(xyz) - WINDOW + 1, WINDOW):
            X.append(xyz[i:i + WINDOW].T)  # (3, 300)
            y.append(seg["label"].iloc[0])
    np.savez_compressed(out / f"my_subject_{user}.npz", X=np.stack(X), y=np.array(y, dtype=np.int64))
```

**2. Register the subjects.** Add this at the top of `get_df_ids()` in `downstream_experiments.py`:

```python
if dataset_name.lower() == "mydataset":
    return [1, 2, 3, 4]                    # your subject IDs
```

**3. Run it.**

```bash
python downstream_experiments.py \
  --dataset-name mydataset \
  --dataset-root downstream_datasets/mydataset/my_subject_ \
  --output-dir downstream_results/mydataset
```

The encoder was pretrained on wrist data, so expect differences with other sensor positions.

## Train or evaluate the HR models

The trained models are already in `ssl_wearables/output_hr/`, so this is needed only to use your own recordings of acceleration and heart rate. The expected files are:

```text
user_stats.json                                    # {"001": {"mean": 77.4, "std": 12.1}, ...}
ssl_wearables/data/ssl/ssl_ai4wellness/data/
├── train/   file_list.csv, user_001.npz, ...
├── dev/     file_list.csv, user_001.npz, ...
└── test/    file_list.csv, user_001.npz, ...
```

Each `.npz` has `X` as above and `hr`, the mean HR of each window in bpm. `file_list.csv` has one column, `file_list`, with the paths from the repository root. `user_stats.json` holds each person's HR mean and standard deviation, used to standardize the target. In the paper, the three sets are different windows of the same 270 people.

Train one model, here Student-t with partial fine-tuning:

```bash
DATA=ssl_wearables/data/ssl/ssl_ai4wellness/data
python ssl_wearables/train_hr_uncertainty_oxford_partial25.py \
  --train-file-list $DATA/train/file_list.csv \
  --dev-file-list $DATA/dev/file_list.csv \
  --test-file-list $DATA/test/file_list.csv \
  --save-dir ssl_wearables/output_hr \
  --init-mode oxford_hub --z-hr \
  --regression-loss student_t \
  --oxford-trainable-fraction 0.25 --version 25 \
  --epochs 50 --num-sample-per-subject 1500 --num-sample-test 250
```

- `--regression-loss`: `gaussian`, `student_t` or `mc_dropout`.
- `--oxford-trainable-fraction`: `0`, `0.25` or `1`, with `--version` `1`, `25` or `100` so that the file gets the name the other scripts expect. The paper used 20 epochs for `0` and 50 for the others.
- The heads-only MC Dropout model must then be renamed to `mc_dropout_head.mdl`.
- A model with the same name in `--save-dir` is overwritten.

Evaluate the HR models on the test windows and redraw Fig. 2:

```bash
python upstream_hr.py --regimes 0,25,100
```

## Good to know

- **The classifier is not tuned.** All encoders and datasets share one simple configuration, because the goal is to compare them, not to reach the best HAR score.
- **PAMAP2 has only five subjects**, so no single comparison with random rejection can be significant there.
- **Small numerical differences are normal** on another GPU or PyTorch version. Package versions are not pinned.

## Citation

```bibtex
@unpublished{defranca2026crosstask,
  title  = {Cross-Task Uncertainty Transfer Through Information and Alignment in Human Activity Recognition},
  author = {de Fran{\c{c}}a, Diego S. and Pitombeira-Neto, Anselmo R. and Cruz, L{\'i}via A. and de Macedo, Jos{\'e} Antonio F.},
  year   = {2026},
  note   = {Manuscript}
}
```

Please also cite the [encoder](https://doi.org/10.1038/s41746-024-01062-3) and the datasets you use.

## License and acknowledgments

The encoder in `ssl_wearables/` comes from [OxWearables/ssl-wearables](https://github.com/OxWearables/ssl-wearables), Copyright © 2022, University of Oxford. It is under an [academic, non-commercial license](ssl_wearables/LICENSE.md), and the HR models here were fine-tuned from it. We thank its authors, the authors of the five HAR datasets, and the participants of the HR study.
