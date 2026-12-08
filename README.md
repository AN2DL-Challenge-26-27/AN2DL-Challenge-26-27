# SPAGHETTI-1 | AN2DL 2026/27 galaxy classification

Classify 256 × 256 RGB galaxy images into 10 classes. Submissions are scored with **weighted F1**. The official data has 4,328 labelled training images and 14,736 test images. [Competition page](https://www.kaggle.com/competitions/an2dl2627)

**Start with [docs/00_START_HERE.md](docs/00_START_HERE.md).** The documentation is numbered 00–13 in reading order. New to machine learning? Start with [docs/12](docs/12_CONCEPTS_EXPLAINED.md), which explains every concept and technique used here, and [docs/13](docs/13_MODEL_ARCHITECTURES.md), which shows the architectures as diagrams.

## Quick start for teammates (Colab)

1. Open [notebooks/01_load_preprocessed_data.ipynb](notebooks/01_load_preprocessed_data.ipynb) in Colab and select a GPU runtime.
2. Paste the Google Drive link of `spaghetti1_clean_v1.zip` into `DATA_SOURCE`.
3. Run all cells. You get verified data and ready DataLoaders:

```python
from spaghetti1.sharing.fetch import prepare_dataset
from spaghetti1.preprocessing.loaders import build_dataloaders

data_dir = prepare_dataset("<Google Drive link>")
loaders = build_dataloaders(data_dir, fold=0, batch_size=64, image_size=224)
```

## Training in the cloud (Google Colab or Kaggle)

Open [notebooks/03_colab_training.ipynb](notebooks/03_colab_training.ipynb) in Colab (or [02_kaggle_training.ipynb](notebooks/02_kaggle_training.ipynb) on Kaggle), choose a plan (for example 5-fold DINOv2), and run it. Results and two zip files (results, weights) are written to your Google Drive. Guide: [docs/11](docs/11_CLOUD_TRAINING.md).

## Local setup

Use Python 3.12 in a virtual environment and run the commands from the repository root.

```bash
python -m pip install -r requirements.txt
cp .env.example .env            # optional: paths, workers, seed (PowerShell: Copy-Item .env.example .env)
```

| Step | Command | Result |
| --- | --- | --- |
| 1 | `python -m spaghetti1 download` | Official data in `data/raw/` (needs a Kaggle token, see [docs/01](docs/01_DATASET_AND_TASK.md)) |
| 2 | `python -m spaghetti1 verify` | CSVs checked against the PNG files |
| 3 | `python -m spaghetti1 eda` | Statistics and plots in `outputs/eda/` |
| 4 | `python -m spaghetti1 preprocess` | `manifests/` (cleaned lists, folds) and review sheets in `outputs/preprocessing/` |
| 5 | `python -m spaghetti1 augment-preview` | Grid of augmented training images |
| 6 | `python -m spaghetti1 export` | `outputs/export/spaghetti1_clean_v1.zip` for Google Drive |
| 7 | `python -m spaghetti1 fetch --source <link or path>` | Downloaded, extracted, and verified package |
| 8 | `python -m spaghetti1 train --config configs/experiments/<name>.env` | Trained model and metrics in `outputs/runs/<name>/` (see [docs/08](docs/08_TRAINING_AND_RESULTS.md)) |
| 9 | `python -m spaghetti1 evaluate --run-dir <run>` | Validation score of saved weights, without retraining |
| 10 | `python -m spaghetti1 predict --run-dirs <run> ... --output-dir <dir>` | `submission.csv` from one model or an ensemble |
| 11 | `python -m spaghetti1 export-weights` / `fetch-weights --source <link>` | Model-weights zip for Google Drive (see [docs/09](docs/09_MODEL_WEIGHTS_AND_REPRODUCTION.md)) |
| 12 | `python -m spaghetti1 export-results` | Lightweight results snapshot in `results/` |

## What the preprocessing found

| Finding | Decision |
| --- | --- |
| 332 training images carry an alien overlay; none in test | Removed |
| 1 blank training frame (2 in test) | Removed from training |
| 721 sky cutouts appear 2–6 times: a clean original plus brightened, noisy copies | Kept in the same CV fold |
| 994 of the 996 copies carry the neighbouring label (2↔3 or 5↔6) | By default, copies are trained with their original's label |
| Test images are corrupted in colour, brightness, noise, and overlays | Training augmentation simulates these corruptions |

Evidence and alternatives: [docs/03_PREPROCESSING.md](docs/03_PREPROCESSING.md).

## Results so far

![The SPAGHETTI-1 pipeline](docs/figures/13a_pipeline.png)

| Submission | Fold-0 validation | Kaggle public |
| --- | ---: | ---: |
| ConvNeXt Tiny-224 + Tiny-384 + Small-288 | 0.856 | 0.8371 |
| DINOv2-Base 336 alone | 0.851 | 0.8321 |
| DINOv3 ViT-B/16 384 alone | 0.832 | 0.8253 |
| ConvNeXt Tiny-384 + Small-288 + DINOv2 | 0.860 | 0.8424 |
| 3 ConvNeXt + DINOv2 + DINOv3 | 0.855 (test-like 0.861) | 0.8441 |
| **3 ConvNeXt + DINOv2 5-fold mean (weight 2) + DINOv3** | 0.856 (test-like 0.863)* | **0.8483** |

\* With the fold-0 DINOv2 model standing in for the 5-fold mean (see docs/10).
## Advanced Ensemble Optimization (FN-branch)

This branch extends the original training pipeline with additional experiments on model complementarity, pseudo-labelling, class-wise ensemble optimization and targeted data augmentation.

### Experimental approach

Starting from the strongest available ConvNeXt and DINOv2 ensembles, we investigated whether combining predictions at the class level could outperform conventional global weighted averaging.

The experimental workflow included:

- Global probability blending across different model families and training recipes.
- Out-of-fold (OOF) performance analysis and identification of challenging classes.
- Class-specific ensemble weights and prediction score calibration.
- Joint optimization of blending weights and class multipliers through cross-validation.
- Confidence-, disagreement- and margin-based adaptive ensembles.
- Class-specific augmentation and hard-example augmentation targeting classes 0, 6 and 7.

### Best submission: F10

Preliminary OOF analysis identified classes 0, 6 and 7 as the main sources of improvement potential. Instead of assigning the same ensemble weights to every class, F10 selectively incorporates predictions from a pseudo-labelled DINOv2 model into the Run28 ensemble.

The final decision score for each class is computed as:

$$s_c(x) = m_c \left[(1-w_c)p_{\mathrm{Run28}}(c|x) + w_c p_{\mathrm{P1}}(c|x)\right]$$

where `w` represents the class-specific blending weights and `m` represents the class-specific score multipliers.

The predicted class is the one with the highest resulting score.

#### Final configuration

| Class | DINOv2 P1 weight | Score multiplier |
| ---: | ---: | ---: |
| 0 | 0.0% | 1.5443 |
| 1 | 0.0% | 1.0100 |
| 2 | 1.0% | 1.0344 |
| 3 | 2.25% | 1.0050 |
| 4 | 0.0% | 0.9899 |
| 5 | 7.5% | 0.9899 |
| 6 | 5.5% | 0.9849 |
| 7 | 2.0% | 1.0100 |
| 8 | 0.0% | 0.9899 |
| 9 | 0.0% | 0.9849 |

The optimization preserves the strongest components of the original ensemble while selectively exploiting the complementary predictions of DINOv2 P1.

### Experimental results

| Experiment | Description | Kaggle public |
| --- | --- | ---: |
| Run23 | Reference ensemble | 0.8615 |
| F01 | Run23 + DINOv2 P1 + DINOv3 | 0.8609 |
| F01_v2 | Run23 (90%) + DINOv2 P1 (10%) | 0.8623 |
| Run28 | Refined pseudo-labelled ensemble | 0.8643 |
| F06 | Run28 (95%) + DINOv2 P1 (5%) | 0.8634 |
| F07 | Run28 (90%) + DINOv2 P1 (10%) | 0.8633 |
| **F10** | **Joint class-wise blending and calibration** | **0.8643** |
| F16 | Focused class-wise optimization | 0.8637 |
| F19 | Further ensemble refinement | 0.8641 |
| F25 | Refined ensemble configuration | 0.8640 |
| F26 | Refined ensemble configuration | 0.8640 |
| F32 | Selective Run35 blending for classes 0, 6 and 7 | 0.8639 |
| F33 | Confidence-based adaptive ensemble | 0.8629 |
| F34 | Disagreement-based adaptive ensemble | 0.8635 |
| F35 | Margin-based adaptive ensemble | 0.8620 |

#### Offline validation

| Configuration | OOF weighted F1 (proxy) |
| --- | ---: |
| Run28 proxy | 0.876402 |
| DINOv2 P1 | 0.860734 |
| **F10** | **0.877253** |

Offline evaluation was performed on 2,977 common OOF samples. A proxy ensemble was necessary because complete OOF predictions were unavailable for one of the Run28 components.

F10 improved the offline proxy by approximately 0.085 percentage points and matched the best public leaderboard score of **0.8643**.

### Additional augmentation experiments

Following the ensemble experiments, we investigated whether targeted augmentation could improve the underlying ConvNeXt-Base model rather than further optimizing ensemble weights.

| Experiment | Description |
| --- | --- |
| AUG01 | Class-specific augmentation targeting classes 0, 6 and 7 |
| AUG04 | Class-specific augmentation combined with hard-example augmentation |

Both experiments were designed around the Run35 training recipe, preserving the backbone, five-fold cross-validation, soft pseudo-labels, EMA and test-time augmentation.

### Conclusions and limitations

Class-wise blending proved to be a competitive alternative to global probability averaging. More complex adaptive ensemble strategies did not consistently improve leaderboard performance, suggesting diminishing returns from further post-processing.

The main remaining challenges are label ambiguity, irregular galaxy classification and the limited availability of fully comparable OOF predictions. Improvements measured on the offline proxy should therefore not be interpreted as guaranteed leaderboard improvements.

**Best public leaderboard weighted F1: 0.8643 (F10).**

## Repository layout

```text
docs/           numbered documentation (00-13), research reports, and figures
manifests/      train/test manifests with flags and CV folds (tracked; identical for everyone)
notebooks/      01_load_preprocessed_data.ipynb (Colab entry point), 02_kaggle_training.ipynb (Kaggle), 03_colab_training.ipynb (Colab)
results/        configs, learning curves, metrics, confusion matrices, submissions of every run
configs/        one .env-format file per experiment + shared recipes (see configs/README.md)
experiments/    GPU temperature guard, cloud queue, ensemble and robustness scripts
spaghetti1/     Python package: ingestion/, eda/, preprocessing/, sharing/, training/, config.py, __main__.py
data/, outputs/ local only, ignored by git
```

`.gitignore` keeps credentials (`.env`, Kaggle tokens), `data/`, and `outputs/` out of git.
