# 00 · Start here

SPAGHETTI-1 is our team's solution to the AN2DL 2026/27 Kaggle challenge: classify 256 × 256 galaxy images into 10 classes, scored with **weighted F1**. This page explains how the repository is organised and in which order to read it.

## Current status (2026-11-30)

| | |
| --- | --- |
| Best Kaggle public score | **0.8510**: `lb2_a` (3 ConvNeXt + DINOv2 5-fold mean ×2 + DINOv3) plus DINOv2 trained with pseudo-labels (5-fold mean, weight 2), `results/submissions/lb5_d_lb2a_plus_dinov2_pseudo_5fold_w2/` |
| Best single model | DINOv2 with soft pseudo-labels (P1), 5-fold mean: Kaggle **0.8495** alone, out-of-fold 0.8663 |
| Best single model | DINOv2-Base 336: out-of-fold weighted F1 **0.854** over all 5 folds (fold 0: 0.851, Kaggle 0.8321) |
| Most robust model | DINOv3 ViT-B/16 384 (validation 0.832, but only 0.7 points lower on Kaggle: 0.8253) |
| Trained so far | 10 fold-0 runs (ConvNeXt, DINOv2, DINOv3) plus DINOv2 folds 1–4; weights in `spaghetti1_weights_v2.zip` and `spaghetti1_weights_dinov2_5fold.zip` (all 5 DINOv2 folds, see 09) |
| Next | Round 3 (see 10): Test 1, per-class multipliers, done and dropped (Kaggle 0.8475 vs 0.8483); Test 2, soft pseudo-labelling of the test images (P1), done: single model +0.88 on Kaggle (0.8409). P1 is done on all 5 folds (out-of-fold 0.8663 vs 0.8537 for plain DINOv2); its 5-fold mean scores 0.8495 alone, and `lb5_d` (with it at weight 2) is the best ensemble, 0.8510. 5-fold DINOv3 is paused |

Lessons so far:

* Mixing model families helps; more resolution or a bigger ConvNeXt does not.
* The leaderboard is about 1.8 points below clean fold-0 validation.
* "Test-like" validation (validation images with test-like corruptions) tracks the leaderboard better; choose ensembles by both scores (see 10).

## Reading order

Read the documents in number order. Each one builds on the previous one.

| # | Document | Read it to learn |
| --- | --- | --- |
| 00 | [Start here](00_START_HERE.md) | Repository map, quick start, reading order |
| 01 | [Dataset and task](01_DATASET_AND_TASK.md) | Classes, metric, files, and the official rules we must respect |
| 02 | [EDA findings](02_EDA_FINDINGS.md) | What the exploratory analysis measured and how it shaped the plan |
| 03 | [Preprocessing](03_PREPROCESSING.md) | Every cleaning decision (aliens, blank frames, noise, duplicates, label conflicts) and its evidence |
| 04 | [Manifests and folds](04_MANIFESTS_AND_FOLDS.md) | Columns of `train_manifest.csv` / `test_manifest.csv`, CV folds, label policies |
| 05 | [Augmentation and transforms](05_AUGMENTATION_AND_TRANSFORMS.md) | What happens to an image between disk and model, and the switches to experiment with |
| 06 | [Sharing and loading data](06_SHARING_AND_LOADING_DATA.md) | Google Drive package, Colab notebook, `build_dataloaders` |
| 07 | [Next steps](07_NEXT_STEPS.md) | Experiment roadmap for the baseline and model phases |
| 08 | [Training and results](08_TRAINING_AND_RESULTS.md) | How to train a model, where results are saved, what was tested, and the results |
| 09 | [Model weights and reproduction](09_MODEL_WEIGHTS_AND_REPRODUCTION.md) | Weights package on Google Drive; checking scores and creating submissions without retraining |
| 10 | [Research review and plan](10_RESEARCH_REVIEW_AND_PLAN.md) | External deep-research findings checked against our data, and the experiments chosen next |
| 11 | [Training in the cloud](11_CLOUD_TRAINING.md) | Running experiment queues on Google Colab or Kaggle and bringing the results back |
| 12 | [Concepts and techniques explained](12_CONCEPTS_EXPLAINED.md) | Every idea and technique used in the project, in plain language, with a glossary |
| 13 | [Model architectures in pictures](13_MODEL_ARCHITECTURES.md) | Diagrams of the pipeline, ConvNeXt, the DINOv2/DINOv3 transformer, the best ensemble, and all scores |

**New to machine learning?** Read [12 · Concepts and techniques explained](12_CONCEPTS_EXPLAINED.md) first; it explains every term used in the other documents.

If you only want to train a model, read 00, 03 (summary table only), and 06, then open [notebooks/01_load_preprocessed_data.ipynb](../notebooks/01_load_preprocessed_data.ipynb). To train in Google Colab, read 11 and use [notebooks/03_colab_training.ipynb](../notebooks/03_colab_training.ipynb).

## Repository map

```text
├── docs/                       # numbered documentation (this folder) + figures/
├── manifests/                  # cleaned image lists and CV folds (tracked in git, shared by everyone)
│   ├── train_manifest.csv
│   ├── test_manifest.csv
│   └── preprocessing_summary.json
├── results/                    # lightweight results of every run + submission files (tracked in git)
├── configs/                    # experiment config files (.env format) and shared recipes
├── experiments/                # gpu_guard.py, kaggle_queue.py, combine_submissions.py, robustness_check.py,
│                               # class_multipliers.py, make_pseudo_labels.py, research_round1.ps1
├── notebooks/
│   ├── 01_load_preprocessed_data.ipynb   # Colab: load the cleaned data, build DataLoaders
│   ├── 02_kaggle_training.ipynb          # Kaggle (2 × T4): train config lists, export results
│   └── 03_colab_training.ipynb           # Google Colab: train config lists, results to Drive
├── spaghetti1/                 # Python package; run it with `python -m spaghetti1 <command>`
│   ├── config.py               # paths, class names, official counts, number of folds
│   ├── __main__.py             # command-line interface (all commands below)
│   ├── ingestion/              # step 1-2: download and verify the official data
│   ├── eda/                    # step 3: exploratory statistics and plots
│   ├── preprocessing/          # step 4-5: cleaning, manifests, folds, transforms, DataLoaders
│   ├── sharing/                # step 6-7: pack the cleaned data for Google Drive and fetch it back
│   └── training/               # step 8-10: train, evaluate, and predict; track results
├── data/  outputs/             # local only (ignored by git): raw data, reports, review sheets, zip
├── requirements.txt
└── .env.example
```

## Pipeline commands

Run them from the repository root with Python 3.12. The numbers match the code comments and the documents.

| Step | Command | Output | Who runs it |
| --- | --- | --- | --- |
| 1 | `python -m spaghetti1 download` | `data/raw/` (official data, 2.7 GB) | Whoever builds the package |
| 2 | `python -m spaghetti1 verify` | Console check of CSVs against files | Whoever builds the package |
| 3 | `python -m spaghetti1 eda` | `outputs/eda/` | Optional |
| 4 | `python -m spaghetti1 preprocess` | `manifests/` + `outputs/preprocessing/` (~4.5 min) | Whoever builds the package |
| 5 | `python -m spaghetti1 augment-preview` | `outputs/preprocessing/augmentation_preview.png` | Anyone changing augmentation |
| 6 | `python -m spaghetti1 export` | `outputs/export/spaghetti1_clean_v1.zip` (2.6 GB) | Whoever uploads to Drive |
| 7 | `python -m spaghetti1 fetch --source <Drive link>` | Extracted package, verified | Every teammate (or use the notebook) |
| 8 | `python -m spaghetti1 train --config configs/experiments/<name>.env` | `outputs/runs/<name>/` + a row in `outputs/runs/results.csv` | Whoever runs an experiment |
| 9 | `python -m spaghetti1 evaluate --run-dir <run>` | Validation score of saved weights | Anyone checking a result |
| 10 | `python -m spaghetti1 predict --run-dirs <run> ... --output-dir <dir>` | `submission.csv` from one model or an ensemble | Whoever submits |
| 11 | `python -m spaghetti1 export-weights` / `fetch-weights --source <link>` | Weights zip for Google Drive / verified local copy | Uploader / everyone |
| 12 | `python -m spaghetti1 export-results` | `results/` snapshot for git | Whoever finishes experiments |
| 13 | `python -m spaghetti1 list-models` | Model presets for `MODEL=` | Anyone writing a config |

Steps 1–6 have already been run. Teammates only need step 7, or notebook 01, which runs it for them.

## Results of the preprocessing in one table

| Finding | Count | Decision |
| --- | ---: | --- |
| Training images | 4,328 | |
| Alien overlays (train only, none in test) | 332 | Removed |
| Blank frames (no object) | 1 train, 2 test | Removed from train; test still gets a prediction |
| Kept training images | 3,995 | |
| Sky cutouts that appear more than once | 721 groups (1,717 images) | Kept in the same CV fold |
| Copies whose label differs from their original | 994 of 996 | Default: train with the original's label |
| Noisy kept images (noise σ ≥ 12) | 671, of which 657 are copies | Kept |
| Test images that duplicate a training image | 9 | Reported only |

Details and evidence are in [03 · Preprocessing](03_PREPROCESSING.md).
