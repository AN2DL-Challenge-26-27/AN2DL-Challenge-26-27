# 10 · Research review and the next experiments

Previous: [09 · Model weights and reproduction](09_MODEL_WEIGHTS_AND_REPRODUCTION.md) · Next: [11 · Training in the cloud](11_CLOUD_TRAINING.md)

After the first experiments (see [08](08_TRAINING_AND_RESULTS.md)) we asked an external deep-research tool what architectures, recipes, and combinations work best for this task. We gave it our models, scores, weak classes, and constraints (general-purpose pretrained weights only, 8 GB laptop GPU or Colab). The full answer is kept in [research/2026-11-27_deep_research_galaxy10.md](research/2026-11-27_deep_research_galaxy10.md). This page records what we take from it and in which order we test it.

## What the report says, in one paragraph

Single supervised ImageNet ConvNets plateau around 0.845 on this kind of data, and our weak classes (irregular, tight spiral, loose spiral) are the known hard classes of Galaxy10 DECaLS. The largest remaining gains are expected from four sources:

* **a better training recipe:** no class weights, MixUp instead of label smoothing, EMA weights, layer-wise learning-rate decay, more stochastic depth;
* **diverse model families,** especially patch-14 vision transformers at 336–448 px (DINOv2, EVA-02), whose errors differ from ConvNeXt's;
* **5-fold training,** for reliable scores and fold ensembles;
* **soft pseudo-labelling of the 14,736 test images,** which contain most of the unique galaxies.

It estimates a realistic ceiling of about 0.90–0.91 without astronomy-specific pretraining.

## Checked against our own data

| Claim in the report | Our evidence | Verdict |
| --- | --- | --- |
| The test set holds most of the unique galaxies | 2,999 unique training skies (originals and unique images) + 14,736 test images = 17,735, the size of Galaxy10 DECaLS (17,736) | **Consistent**; makes pseudo-labelling attractive |
| 599 validation images give about ±1.5 points of noise | Same estimate as ours (08) | **Confirmed** |
| The same-family ConvNeXt models make the same mistakes | 75 of 107 errors shared (08) | **Confirmed** |
| Irregular, tight spiral, and loose spiral are the hard classes | Our F1: 0.35–0.60, 0.73–0.80, 0.67–0.72 | **Confirmed** |
| Avoid CutMix and aggressive crops | We never used CutMix; our scale jitter is 0.9–1.1 with ≤ 4% shift | Already in place |
| `1/√n` class weights hurt weighted F1 | Plausible, not measured | **Test (R1)** |
| EMA, MixUp, layer decay, drop path fix the over-fitting | ConvNeXt-Small reached 0.97 training accuracy | **Test (R1)** |
| DINOv2 at 336 px adds the most diversity | Not measured | **Test (R2)** |
| Published Galaxy10 scores quoted in the report | Not verified by us | Treated as indications only |

## Chosen approach and why

We follow the report's own "quick sanity check" first. It is the cheapest test of the two largest claims (recipe and model diversity) and is decided on fold 0 before investing in 5-fold training.

| Run | What changes | Question it answers | Compared with |
| --- | --- | --- | --- |
| **R1** | ConvNeXt-Tiny 224 with the new recipe: no class weights, no label smoothing, MixUp α 0.3 (off in the last 5 epochs), EMA 0.998, drop path 0.25, layer decay 0.85, head learning rate 3e-4, 30 epochs | Does the recipe alone beat the old one? | E1a (0.843, same model and policy) |
| **R2** | DINOv2-Base (`vit_base_patch14_reg4_dinov2.lvd142m`) at 336 px with the same recipe, layer decay 0.75, head learning rate 2e-4, batch 8 × 4 accumulation, gradient checkpointing, 25 epochs | Does a different family score as well and make different errors? | E2b/E3 (0.847) and the 3-model ensemble (0.856) |

Both runs use the `drop_copies` label policy so that they compare directly with E1a–E3.

**Layer-decay values.** timm splits ConvNeXt-Tiny into 20 learning-rate levels and ViT-B into 14. The report's suggested 0.75 for ConvNeXt would leave the first layers at 0.4% of the head's learning rate, so R1 uses 0.85 (lowest level about 4.5%). R2 uses 0.75 (lowest level about 2.4%).

**Success criteria.**

* R1 is adopted as the new default recipe if it is at least as good as E1a (0.843) and its training accuracy stays clearly below 0.97.
* R2 is worth scaling to 5 folds if it reaches about 0.84 or better on its own, **and** either it shares clearly fewer errors with the ConvNeXt runs (well below 70%) or adding it to the ensemble raises the fold-0 ensemble above 0.856.

## Later steps (only after R1/R2)

| Order | Step | Condition |
| ---: | --- | --- |
| 1 | 5-fold training of the best recipe for 2–3 families (ConvNeXt, DINOv2, and EVA-02 or Swin), so that scores use about 3,000 out-of-fold images | R1/R2 succeed |
| 2 | Temperature scaling, out-of-fold ensemble weights, regularised per-class multipliers for weighted F1 | 5-fold predictions available |
| 3 | One round of soft pseudo-labelling (class-stratified, temperature-sharpened) with a leakage-free fold-0 check | Diverse 5-fold teacher available |
| 4 | Polar-coordinate auxiliary model, `asinh` stretch, symmetric cross-entropy | If time remains |

Not planned: training rotation-equivariant networks from scratch (no pretrained weights) and astronomy-pretrained models (forbidden by the rules).

## How to run R1 and R2

The two runs are config files that inherit the shared recipe:

* [configs/recipes/research_v2.env](../configs/recipes/research_v2.env): the recipe;
* [configs/experiments/r1_convnext_tiny_224_recipe_fold0.env](../configs/experiments/r1_convnext_tiny_224_recipe_fold0.env);
* [configs/experiments/r2_dinov2_base_336_recipe_fold0.env](../configs/experiments/r2_dinov2_base_336_recipe_fold0.env), which uses the `dinov2_base` preset for size, batch, and learning rates.

[experiments/research_round1.ps1](../experiments/research_round1.ps1) runs both. That takes about 40–60 minutes on the laptop GPU:

```powershell
powershell -ExecutionPolicy Bypass -File experiments/research_round1.ps1
python -m spaghetti1 train --config configs/experiments/r2_dinov2_base_336_recipe_fold0.env --dry-run   # inspect settings
```

All options were tested on the CPU (2026-11-27) for both models, including DINOv2 at 336 px: layer-decay groups, MixUp soft targets, gradient accumulation, EMA updates, gradient checkpointing, prediction, and resuming. An end-to-end R1 smoke run with `--limit-batches 2` also passed. The GPU runs themselves are pending: Windows blocked GPU access after the previous training session, and a restart is needed.

## Results of round 1 (2026-11-27, fold 0, 599 validation images)

| Run | Weighted F1 | + TTA | Irregular (0) | Tight (6) | Loose (7) | Final train acc. | Time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E1a, old recipe (reference) | 0.843 | 0.844 | 0.51 | 0.78 | 0.70 | 0.92 | 8 min |
| **R1**, ConvNeXt-Tiny 224, research recipe | 0.831 | 0.828 | 0.39 | 0.75 | 0.70 | 0.86 | 11 min |
| **R2**, DINOv2-Base 336, research recipe | **0.852** | 0.839 | 0.38 | **0.81** | 0.72 | 0.86 | 70 min |

Times are with the GPU temperature guard (pauses at 82 °C, see below), which roughly doubles the wall time.

| Ensemble (average of TTA probabilities) | Weighted F1 |
| --- | ---: |
| Earlier best: Tiny-224 + Tiny-384 + Small-288 | 0.856 |
| Tiny-384 + DINOv2 | 0.857 |
| Tiny-384 + Small-288 + DINOv2 | 0.858 |
| **Tiny-224 + Tiny-384 + Small-288 + DINOv2** | **0.859** |

Share of errors also made by the other model, as a fraction of the smaller error set:

| Pair | Shared |
| --- | ---: |
| ConvNeXt-Tiny-384 vs ConvNeXt-Small-288 | 82% |
| DINOv2 vs each ConvNeXt run | 74–77% |
| R1 vs R2 | 85% |

### Verdict against the success criteria

* **R1 is not adopted.** The research recipe reduced over-fitting (training accuracy 0.86 instead of 0.92) but scored 1.2 points lower than the old recipe on ConvNeXt-Tiny. That difference is within noise, so it is not a clear loss either. The old recipe stays the default for ConvNeXt.
* **R2 passes.** It is the best single model so far (0.852). Its errors overlap less with ConvNeXt (74–77%) than ConvNeXt models overlap with each other (82%), though not "well below 70%". Adding it raises the fold-0 ensemble from 0.856 to 0.859. That gain is small (within the ±1.5-point noise), but it is consistent across combinations.
* **TTA remains unreliable:** it lowered R2 from 0.852 to 0.839, as it lowered Tiny-288 before.
* **The irregular class is still the weak point** (0.38–0.59). DINOv2 clearly improved tight spirals (0.81, the best so far) but not irregular galaxies. The 4-model ensemble reaches 0.59 on irregular galaxies.

### Recommended next steps

1. A 4-model submission (Tiny-224 + Tiny-384 + Small-288 + DINOv2). It needs DINOv2 test predictions: about 40 minutes with TTA under the temperature guard, or about 5 minutes without TTA.
2. 5-fold training of DINOv2 and ConvNeXt-Tiny-384, about 8 hours with the guard (overnight). It gives reliable out-of-fold scores on ~3,000 images and fold ensembles, which matter more than any further fold-0 comparison.
3. Then calibration and per-class multipliers on the out-of-fold predictions, and one round of soft pseudo-labelling (see "Later steps").

## GPU temperature guard

`experiments/gpu_guard.py` runs next to any training. It pauses the `spaghetti1` processes at 82 °C and resumes them at 72 °C after at least 45 s. During this round it paused about 75 times, and the GPU never exceeded 84 °C. Without it, the GPU sat at 85–86 °C. If the guard is killed during a pause, `python experiments/gpu_guard.py --resume-all` resumes the training.

## Status

| Run | Status | Weighted F1 | + TTA | Kaggle (alone) |
| --- | --- | ---: | ---: | ---: |
| R1 | Done | 0.831 | 0.828 | |
| R2 | Done | 0.852 | 0.839 | 0.8321 |
| N1 | Done | 0.840 | 0.833 | |
| N2 | Done | 0.832 | 0.843 | 0.8253 |
| 5-fold DINOv2 | Done (laptop folds 2-4, Colab fold 1) | OOF 0.854 | | |
| 5-fold DINOv3 | Paused (2026-12-01; fold 1 stopped after 2 epochs, configs ready) | | | |
| Test 1: per-class multipliers | Done, dropped: +0.17 points in nested CV, below the noise level | | | `lb3_a` 0.8475 (vs 0.8483) |
| Test 2: P1 (DINOv2 + soft pseudo-labels) | Done: clean +0.5, test-like +1.3 points over R2 | 0.856 | 0.853 | 0.8409 (R2: 0.8321) |
| 5-fold P1 | Done (all on the laptop): OOF 0.8663 vs 0.8537 for R2 | | | 0.8495 alone (`lb5_a`); `lb5_d` 0.8510 in ensemble |

**Best Kaggle score: 0.8510** (`lb5_d_lb2a_plus_dinov2_pseudo_5fold_w2`: `lb2_a` + the pseudo-labelled DINOv2 averaged over all 5 folds at weight 2, see "Round 3" at the end).

## Leaderboard round 1 (2026-11-27)

The first leaderboard score (3-model ConvNeXt ensemble: 0.8371, validation 0.856) showed a gap of about 2 points (see 08). Three more files test what DINOv2 adds on the real test set. DINOv2 is used **without TTA**: TTA lowered its own score (0.839 vs 0.851), and the ensembles score the same either way (4 models: 0.8593 without vs 0.8594 with). The files are built from saved probabilities by [experiments/combine_submissions.py](../experiments/combine_submissions.py) and stored in `results/submissions/`.

| File | Models | Val wF1 | Differs from the 0.8371 file | Kaggle public |
| --- | --- | ---: | ---: | ---: |
| `ensemble_tiny224_tiny384_small288` (reference) | ConvNeXt Tiny-224 + Tiny-384 + Small-288 | 0.856 | — | 0.8371 |
| `lb1_a_dinov2_alone` | DINOv2-Base 336 | 0.851 | 10.6% of test images | 0.8321 |
| `lb1_b_4models_convnext3_dinov2` | the three ConvNeXt + DINOv2 | 0.859 | 2.4% | 0.8410 |
| `lb1_c_tiny384_small288_dinov2` | Tiny-384 + Small-288 + DINOv2 | 0.860 | 3.4% | **0.8424** |

File A answers whether one DINOv2 model generalises better than the ConvNeXt ensemble. B and C answer whether adding DINOv2 to ConvNeXt lifts the leaderboard. B and C change only 2–3% of the predictions, so their scores will move by tenths of a point at most.

### What the leaderboard told us

* **Validation ranks submissions correctly.** All four files have the same order on the leaderboard as on fold-0 validation, with a nearly constant gap of 1.7–1.9 points. Local validation can therefore be used to choose between models; the leaderboard is only needed to confirm.
* **Model diversity pays off on the test set.** Adding DINOv2 to ConvNeXt raised the leaderboard from 0.8371 to 0.8424 (+0.5), although DINOv2 alone (0.8321) is weaker than the ConvNeXt ensemble.
* **The constant gap of about 1.8 points is structural:** it does not depend on the model. Likely causes are training on 80% of the data (fold-0 models) and a mild test-domain shift.
* **Best file at that point:** `lb1_c_tiny384_small288_dinov2`, 0.8424; later beaten by adding DINOv3 (0.8441, see below).

**Next (as planned at that point):** 5-fold training of DINOv2 and ConvNeXt-Tiny-384, then a third family, then pseudo-labelling. The current plan, after the DINOv3 results, is at the end of this page.

## Newer models: DINOv3 (2025), fold 0

Both runs use the same recipe as their counterparts, so the comparison is direct. Configs: `n1_dinov3_convnext_tiny_288_fold0.env` and `n2_dinov3_base_384_recipe_fold0.env`.

| Run | Weighted F1 | + TTA | Compared with | Shared errors | Effect on the best ensemble |
| --- | ---: | ---: | --- | ---: | --- |
| N1: DINOv3 ConvNeXt-Tiny 288 | 0.840 | 0.833 | ImageNet ConvNeXt-Tiny 288: 0.846 | 79–83% with the other models | none (best combos do not include it) |
| N2: DINOv3 ViT-B/16 384 | 0.832 | 0.843 | DINOv2-B 336: 0.851 | 84% with DINOv2 | lowers it: 0.860 → 0.852–0.858 |

**Verdict:** with the same recipe, DINOv3 is slightly weaker than DINOv2 on this task and adds no diversity. It also trains slower (95 vs 70 min on the laptop). DINOv2 remains the model for 5-fold training (`dinov2_5fold` in the Colab/Kaggle notebooks). A DINOv3 learning-rate search could change this, but it is not a priority.

### DINOv3 on the leaderboard, and robustness to corruptions

DINOv3 alone (no TTA) scored **0.8253** on Kaggle, only 0.7 points below its validation score (0.832). DINOv2 lost 1.9 points (0.851 → 0.8321). Scoring the fold-0 validation images with the test-like corruptions applied explains the difference:

| Drop from clean validation (points) | DINOv2 | DINOv3 | ConvNeXt-Tiny-384 | ConvNeXt-Small-288 |
| --- | ---: | ---: | ---: | ---: |
| Colour, brightness, noise, blur | −1.0 | **−0.1** | −0.8 | −1.3 |
| Same + an overlay on every image | −2.6 | **−0.9** | −2.8 | −1.3 |
| Colour casts only | −2.0 | **−0.3** | −1.0 | −1.1 |

DINOv3 is clearly more robust as a single model. On "test-like" validation (default corruption probabilities), DINOv3 is only 0.4 points behind DINOv2 (0.838 vs 0.842), matching the leaderboard far better than clean validation. **From now on, report test-like validation next to clean validation.**

In ensembles the robustness is already covered by ConvNeXt + DINOv2:

| Ensemble | Clean | Test-like | Heavy | Kaggle |
| --- | ---: | ---: | ---: | ---: |
| Tiny-384 + Small-288 + DINOv2 | 0.8596 | 0.8597 | 0.8410 | 0.8424 |
| 3 ConvNeXt + DINOv2 | 0.8593 | 0.8627 | 0.8405 | 0.8410 |
| 3 ConvNeXt + DINOv2 + DINOv3 (`lb1_d_...`) | 0.8547 | 0.8609 | 0.8431 | **0.8441** |

Adding DINOv3 was expected to be neutral. On Kaggle it **raised the best score from 0.8424 to 0.8441**, although clean validation ranked it lower (0.8547 vs 0.8596). The test-like and heavy-corruption scores pointed the right way. Two lessons:

* **Choose ensembles by clean and test-like validation together**, not by clean validation alone (`experiments/robustness_check.py`).
* **DINOv3 earns its place through robustness**, not through its clean score. Updated plan: 5-fold DINOv2 first (`dinov2_5fold`), then 5-fold DINOv3 (`dinov3_5fold`). The final ensemble combines both fold sets with the ConvNeXt models.

The gain is small (+0.17 points from 2.4% changed predictions). Since the final ranking uses a hidden part of the test set, avoid tuning finely on the public leaderboard.

## Leaderboard round 2: DINOv2 on 5 folds (2026-11-30)

DINOv2 (R2 recipe) was trained on all 5 folds: OOF weighted F1 **0.854** over 2,999 images (folds 0.851 / 0.838 / 0.863 / 0.865 / 0.850, see 08). Its test probabilities are the mean of the five fold models (`outputs/summary/fold_ensemble_r2_dinov2_base_336_recipe/`, written by `experiments/kaggle_queue.py`).

**How the ensemble weights were chosen.** The ConvNeXt and DINOv3 members exist only for fold 0, so ensembles can only be scored on the fold-0 validation images. There the fold-0 DINOv2 model stands in for the 5-fold mean, because the other four fold models were trained on those images. `experiments/robustness_check.py` now saves the fold-0 probabilities (`outputs/robustness/fold0_probabilities.npz`) and scores a grid of weights (ConvNeXt models at weight 1):

| Weights DINOv2 / DINOv3 | Clean | Test-like | Heavy | Mean |
| --- | ---: | ---: | ---: | ---: |
| 1 / 0 | 0.8593 | 0.8627 | 0.8405 | 0.8542 |
| 1 / 1 (round 1, `lb1_d`) | 0.8547 | 0.8609 | 0.8431 | 0.8529 |
| 1.5 / 0 | 0.8574 | 0.8624 | 0.8453 | 0.8550 |
| 2 / 0 | 0.8540 | **0.8659** | 0.8469 | 0.8556 |
| **2 / 1** | **0.8560** | 0.8630 | **0.8484** | **0.8558** |
| 3 / 1 | 0.8555 | 0.8592 | 0.8378 | 0.8508 |
| 1 / 2 | 0.8464 | 0.8607 | 0.8379 | 0.8483 |

The differences are within the noise of 599 images, but two signals agree: DINOv2 deserves more weight (and the 5-fold mean is stronger than the stand-in), and DINOv3 helps under heavy corruptions, as on Kaggle in round 1.

| File (`results/submissions/`) | Members (weights) | Kaggle public |
| --- | --- | ---: |
| `lb2_a_convnext3_dinov2x5fold_w2_dinov3` | 3 ConvNeXt (1) + DINOv2 5-fold (2) + DINOv3 (1) | **0.8483** |
| `lb2_b_convnext3_dinov2x5fold_w2` | 3 ConvNeXt (1) + DINOv2 5-fold (2) | not submitted |
| `lb2_c_lb1d_with_dinov2x5fold` | as `lb1_d`, DINOv2 as 5-fold mean | not submitted |
| `lb2_d_dinov2x5fold_alone` | DINOv2 5-fold mean alone | not submitted |

`lb2_a` changes 1.6% of the predictions of `lb1_d` and gains **+0.42 points (0.8441 to 0.8483)**, the largest single step since adding DINOv2. Lessons:

* **Fold averaging pays off.** Each fold model agrees with the 5-fold mean on only 94-95% of test images; averaging removes this model-to-model noise.
* The weight choice by clean + test-like + heavy validation worked again.
* Next: **5-fold DINOv3** (`r2`-style queue with the `n2_*_fold1..4` configs), then the same weight check with both fold sets.

## Round 3 (2026-12-01): post-processing and pseudo-labels

The 5-fold DINOv3 run is paused. Two cheaper questions come first: can the existing predictions be improved without training (Test 1), and does unlabelled test data help (Test 2)? Both are measured without leakage, and the success criteria were fixed before the results were seen.

### Test 1: per-class multipliers (no GPU)

`experiments/class_multipliers.py` (concept: [12](12_CONCEPTS_EXPLAINED.md), section 10). One factor per class multiplies the probabilities before the top class is chosen. The factors are fitted by coordinate ascent on a grid of 0.55-1.82, with an L1 penalty `lambda` that keeps them at 1 unless they help.

* **Nested CV** on the DINOv2 out-of-fold predictions (2,999 images): fit on four folds, score the fifth.
* **Transfer**: factors fitted on DINOv2 folds 1-4 only, applied to the fold-0 ensemble `lb2_a` on clean, test-like and heavy validation.
* **Success criterion** (fixed in advance): at least +0.5 points in nested CV and a positive transfer, with `lambda = 0.005` chosen beforehand.

| lambda | Nested CV OOF wF1 (base 0.8537) | Per-fold gain (points) | Transfer to `lb2_a`: clean / test-like / heavy | Mean transfer gain |
| ---: | ---: | --- | --- | ---: |
| 0 | 0.8539 (+0.02) | +0.26 −0.36 −0.32 +0.46 +0.09 | 0.8560→0.8572 / 0.8630→0.8625 / 0.8484→0.8424 | −0.17 |
| 0.002 | 0.8548 (+0.12) | +0.08 −0.06 +0.22 +0.44 −0.09 | 0.8560→0.8583 / 0.8630→0.8636 / 0.8484→0.8427 | −0.09 |
| **0.005** | **0.8554 (+0.17)** | +0.23 +0.15 +0.13 +0.44 −0.09 | 0.8560→0.8566 / 0.8630→0.8616 / 0.8484→0.8512 | +0.07 |
| 0.01 | 0.8531 (−0.06) | +0.00 −0.14 +0.00 +0.00 −0.15 | unchanged (all factors 1) | 0.00 |

**Verdict: no meaningful gain.** The best setting adds +0.17 points, a third of the criterion and well inside the noise of ±1.5 points per fold. Without a penalty the factors overfit: some folds get worse, and heavy-corruption validation drops by 0.6 points. The factors fitted on all five folds raise classes 0 (×1.28), 7 (×1.16) and 8 (×1.11); class 0 is the weakest class (F1 about 0.4-0.5). They change 161 of 14,736 `lb2_a` test predictions (1.1%).

`outputs/submissions/lb3_a_lb2a_class_multipliers/` was submitted as a leaderboard check. **Kaggle public: 0.8475**, against 0.8483 for `lb2_a` without factors (−0.08 points). The leaderboard confirms the validation verdict, so per-class multipliers are dropped. The full numbers are in `outputs/class_multipliers/report.json`.

### Test 2: soft pseudo-labelling (one GPU run)

**Teacher.** The fold-0 version of `lb2_a`: 3 ConvNeXt (TTA, weight 1), DINOv2 fold 0 (weight 2), DINOv3 fold 0 (weight 1). All five were trained without the fold-0 validation images, so the student's fold-0 score is free of leakage. The 5-fold DINOv2 mean is a stronger teacher, but four of its models saw those images.

**Pseudo-labels** (`experiments/make_pseudo_labels.py` → `outputs/pseudo/fold0_teacher_lb2a.csv`):

* the 2 blank test frames are left out;
* within each predicted class, the 60% most confident images are kept: 8,841 of 14,736 (class counts 436 / 931 / 1,388 / 1,093 / 214 / 1,015 / 765 / 1,372 / 714 / 913);
* sharpening with temperature 0.5 raises the mean teacher confidence from 0.905 to 0.99.

The same rule applied to the fold-0 validation images keeps 361 of 599. **94.5%** of the kept labels are correct, against 72.7% of the dropped ones, so the selection removes most of the teacher's errors.

**Student** (`configs/experiments/p1_dinov2_base_336_pseudo_fold0.env`): the R2 recipe on fold 0, unchanged except for `PSEUDO_LABELS`. Every epoch uses the 2,400 real training images plus 2,400 pseudo images drawn afresh (`PSEUDO_RATIO=1.0`). The training loader then yields probability vectors: one-hot rows for the real images, teacher rows for the pseudo images. MixUp mixes both (`engine.mixup_soft`). Epochs are twice as long, so expect about 2.5 h on the laptop with the guard. It also writes test probabilities.

**Success criterion** (fixed in advance): at least +1 point over R2 fold 0 (clean 0.8518) on both clean and test-like validation (`experiments/robustness_check.py`, which now adds the run as `dino2pl`). If it succeeds, the next step is pseudo-labelled DINOv2 on all 5 folds. For folds 1-4 there is no fully leakage-free teacher, because the ConvNeXt fold-0 models saw those folds; that only makes those validation scores slightly optimistic.

**Submissions after the run** (`experiments/combine_submissions.py`):

* `lb3_b_dinov2_pseudo_fold0_alone`: the direct A/B test against `lb1_a` (plain DINOv2 fold 0, Kaggle 0.8321);
* `lb3_c_lb2a_plus_dinov2_pseudo`: `lb2_a` plus the student at weight 1.

```powershell
& $py -u experiments\gpu_guard.py --idle-exit 1800        # in the background
& $py -m spaghetti1 train --config configs\experiments\p1_dinov2_base_336_pseudo_fold0.env --data-dir data\raw
$env:PYTHONPATH = "."; & $py experiments\robustness_check.py   # predicts only the new run (~3 min)
& $py experiments\combine_submissions.py
```

#### Test 2 results (2026-12-01, laptop, 132 min with the guard)

P1 peaked at epoch 20, with clean validation weighted F1 **0.8564** (TTA 0.8528). It led R2 at every early epoch: 0.596 vs 0.419 after epoch 1, 0.829 vs 0.797 after epoch 4. Per-class F1: 0:0.53, 1:0.90, 2:0.93, 3:0.95, 4:0.82, 5:0.87, 6:0.80, 7:0.72, 8:0.93, 9:0.94.

Fold-0 validation, no TTA (`experiments/robustness_check.py`, full output in `outputs/robustness/round3_report.txt`):

| Model / ensemble | Clean | Test-like | Heavy | Mean |
| --- | ---: | ---: | ---: | ---: |
| R2: DINOv2 fold 0 alone | 0.8514 | 0.8419 | 0.8249 | 0.8394 |
| **P1: DINOv2 + pseudo-labels, alone** | **0.8561** (+0.47) | **0.8548** (+1.29) | 0.8244 (−0.05) | **0.8451** |
| `lb2_a` (DINOv2 weight 2) | 0.8560 | 0.8630 | 0.8484 | 0.8558 |
| `lb2_a` with P1 instead of DINOv2 | 0.8558 | 0.8614 | 0.8467 | 0.8546 |
| `lb2_a` + P1 (weight 1) = `lb3_c` | 0.8489 | 0.8628 | 0.8433 | 0.8517 |
| `lb2_a` + P1 (weight 2) | 0.8506 | 0.8596 | 0.8429 | 0.8511 |

**Verdict: partly met.**

* **As a single model, P1 is clearly better under test-like conditions.** Test-like validation rises by +1.3 points, which passes the criterion. Clean validation rises by only +0.5 points, which misses it. Test-like validation has tracked the leaderboard better than clean validation (see "DINOv3 on the leaderboard"), so the single-model gain is probably real.
* **In the ensemble, P1 adds nothing.** The student learned from the very ensemble it would join, so it brings little new information. Its main gain, robustness, is already provided by ConvNeXt and DINOv3. Every combination scores at or below `lb2_a` on all three settings.

**Kaggle public:**

| File | Members | Kaggle | Compared with |
| --- | --- | ---: | --- |
| `lb3_b_dinov2_pseudo_fold0_alone` | P1 alone | **0.8409** | `lb1_a` (R2 alone) 0.8321: **+0.88** |
| `lb3_c_lb2a_plus_dinov2_pseudo` | `lb2_a` + P1 (weight 1) | **0.8494 (new best)** | `lb2_a` 0.8483: +0.11 |

**Lessons:**

* **Pseudo-labelling works on the leaderboard.** The single model gains +0.88 points. That is close to its test-like gain (+1.3) and much larger than its clean gain (+0.5). The gap between validation and leaderboard also shrinks: 1.5 points for P1, against 1.9 for R2. Test-like validation was the better guide once more.
* **Even the ensemble improves slightly**, although clean validation predicted a loss (0.8489 vs 0.8560). Test-like validation predicted no change (0.8628 vs 0.8630), which is closer. The gain is small, inside the noise of the public leaderboard.

**Next: P1 on all 5 folds** (`configs/experiments/p1_dinov2_base_336_pseudo_fold1..4.env`).

* All folds use the same pseudo-labels, so the five models differ only in their real training data, as R2 did. Fold averaging gave R2's largest single gain on the leaderboard (+0.42).
* The teacher (fold-0 models) was trained on folds 1-4. The validation scores of P1 folds 1-4 are therefore slightly optimistic. This does not affect the test predictions.
* The 5-fold P1 mean then replaces the 5-fold R2 mean, or joins it, in `lb2_a`.
* The pseudo-labels are in git (`results/pseudo/fold0_teacher_lb2a.csv`), so Colab can use them after cloning the repository.

**P1 folds 1-2 (laptop, 2026-12-01):** fold 1 scored 0.8658 (R2: 0.8383) and fold 2 scored 0.8598 (R2: 0.8627). Both are slightly optimistic, because the teacher saw these folds. Over folds 0-2 the out-of-fold weighted F1 is 0.8608 on 1,799 images. Folds 3-4 are training on Colab.

**Interim submissions from the 3-fold mean** (`dinov2_pseudo_folds` in `combine_submissions.py`). There is no new validation score: the fold-0 model is the stand-in, as for `dinov2_5fold`.

* `lb4_a_dinov2_pseudo_3fold_alone`: the mean of P1 folds 0-2. It changes 511 test predictions of `lb3_b` (0.8409).
* `lb4_b_lb2a_plus_dinov2_pseudo_3fold`: `lb3_c` with the 3-fold mean in place of the single P1 model. It changes 100 predictions of `lb3_c` (0.8494) and 193 of `lb2_a`. **Kaggle public: 0.8498 (new best).**

**P1 folds 3-4 (laptop, 2026-12-03):** fold 3 scored 0.8699 (R2: 0.8651) and fold 4 scored 0.8792 (R2: 0.8503). Both took about 2 h with the guard. **P1 on all 5 folds: out-of-fold weighted F1 0.8663 on 2,999 images, against 0.8537 for R2 (+1.3 points).**

| Fold | 0 | 1 | 2 | 3 | 4 | OOF |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| R2 (DINOv2) | 0.8514 | 0.8383 | 0.8627 | 0.8651 | 0.8503 | 0.8537 |
| P1 (DINOv2 + pseudo-labels) | 0.8564 | 0.8658 | 0.8598 | 0.8699 | 0.8792 | **0.8663** |

Folds 1-4 are slightly optimistic, because the teacher saw them; fold 0 is the leakage-free comparison. Each fold model agrees with the 5-fold mean on 95.6-96.3% of the test images.

`combine_submissions.py` now has two P1 means. `dinov2_pseudo_folds` is the frozen 3-fold mean (`outputs/summary/fold_ensemble_p1_folds012/`), so `lb4_*` stay reproducible; this was checked, and both are identical to the submitted files. `dinov2_pseudo_5fold` is the 5-fold mean. The new submissions:

| File | Members (weights) | Changes vs `lb4_b` | Kaggle |
| --- | --- | ---: | ---: |
| `lb5_d_lb2a_plus_dinov2_pseudo_5fold_w2` | `lb2_a` + P1 5-fold at weight 2 | 166 | **0.8510 (best)** |
| `lb5_c_convnext3_pseudo5fold_w2_dinov3` | P1 5-fold replaces R2 5-fold at weight 2 | 208 | 0.8507 |
| `lb5_a_dinov2_pseudo_5fold_alone` | P1 5-fold mean alone | 694 | 0.8495 |
| `lb5_b_lb2a_plus_dinov2_pseudo_5fold` | `lb4_b` with the 5-fold P1 mean (3 ConvNeXt 1, R2 5-fold 2, DINOv3 1, P1 5-fold 1) | 68 | 0.8495 |

There is no fair validation score for these weights: only fold 0 is leakage-free, and there the P1 fold-0 model stands in.

**Lessons from round 3 on the leaderboard:**

* **The 5-fold P1 mean alone scores 0.8495**, as high as the 6-model ensemble `lb5_b` and above every ensemble before round 3 (`lb2_a` 0.8483). As a single model, P1 went from 0.8409 (fold 0) to 0.8495 (5-fold mean): **+0.86 from fold averaging**, about twice the gain fold averaging gave R2 inside an ensemble.
* **More weight on P1 helps.** The ensembles rank by the P1 weight: weight 1 gives 0.8495 (`lb5_b`), weight 2 without R2 gives 0.8507 (`lb5_c`), and weight 2 with R2 gives 0.8510 (`lb5_d`). Each step is within the leaderboard noise, but the direction is consistent.
* **Whole round 3: 0.8483 → 0.8510 (+0.27).** Pseudo-labelling of the test images is the largest gain since adding DINOv2.

**Next ideas:** a second round of pseudo-labelling with the 5-fold P1 ensemble as the teacher; pseudo-labelling for a second family (ConvNeXt or DINOv3) so the ensemble gains diversity again; or resume the paused 5-fold DINOv3. The P1 weights are packed in `spaghetti1_weights_dinov2_pseudo_5fold.zip` (see 09).

Averaging P1 over three folds adds +0.04 on top of `lb3_c`. Each step of round 3 has gained a little on the leaderboard (0.8483 → 0.8494 → 0.8498), but these gains are within the noise of the public leaderboard. The 5-fold P1 mean (after Colab folds 3-4) is the planned final member.

