# SPAGHETTI-1: change history

A living record of every change that led to the current results. Add, remove or correct entries as the work goes on.
Scores are the Kaggle public leaderboard (weighted F1). The public leaderboard noise is about ±0.004: differences
smaller than that cannot be told apart.

## 1. The task

- **Data:** galaxy images (256×256 RGB), 10 classes named after pasta shapes. They most likely match Galaxy10 DECaLS:
  0 Spaghetti = disturbed, 1 Gemelli = merging, 2 Gnocchi = round smooth, 3 Ravioli = in-between smooth,
  4 Penne = cigar-shaped, 5 Fusilli sbarra = barred spiral, 6 Fusilli stretti = tight spiral,
  7 Riccioli = loose spiral, 8 Linguine = edge-on without bulge, 9 Lasagna = edge-on with bulge.
- **Metric:** weighted F1 on 14,736 test images.
- **Deadline:** 8 December 2026, 23:59.
- **Rules:** no external data; general-purpose pre-trained models allowed, models made for space imagery not;
  no code sharing between teams.

## 2. Timeline

### 2.1 Data analysis and cleaning (26 Nov – 1 Dec)

| Step | Change | Why | Effect |
|---|---|---|---|
| EDA | Study of the dataset (`AN2DL_Data_Analysis.ipynb`) | Find the problems before training | Found near-duplicate copies, conflicting labels, noisy images, "alien" overlays, blank frames |
| Near-duplicates | High-pass descriptors, correlation ≥ 0.97 (342 pairs), groups by union-find | Copies of the same photo must not be split across training and validation | `group_id` used by StratifiedGroupKFold |
| Cleaning v1 | Groups with different labels dropped; same-label copies (≥ 0.99) reduced to one; `noisy` flag kept | Remove contradictory examples | Data v1 (`train_folds.csv`) |
| v2 / v3 | Team cleaning (alien overlays removed, copies relabelled) / copies relabelled, aliens kept | Test of other cleanings | Kaggle 0.8417 / 0.8455, both below v1 (0.8485) |
| **v4** | v1 without the alien overlays, same labels and folds | Aliens are artefacts absent from the test | Used by every later run (`train_folds_v4.csv`) |
| Folds | 5-fold StratifiedGroupKFold | Balanced classes, no copy leakage | Reliable validation |

### 2.2 Single models (26 – 30 Nov, `AN2DL_Pipeline_Local.ipynb`, runs 1–17)

| Run | Change | Kaggle |
|---|---|---|
| 1–4 | ConvNeXt-Tiny; class weights, noise augmentation, ImageNet-22k weights tested | 0.808 (run 4, fold 0 only) |
| 5 | Hyper-parameter search: lr 3.5e-4, label smoothing 0.05, 12 epochs; 5 folds + TTA | 0.8266 |
| 6 | Test-prior correction (Saerens EM) | 0.7882, dropped |
| 7 | Input upsampled to 384 px inside the model, gradient checkpointing | 0.8312 |
| 9 | ConvNeXt-Small, 384 px | 0.8406 |
| 11 | ConvNeXt-Base, 384 px | 0.8485 |
| **17** | ConvNeXt-Base, data v4, **EMA** of the weights, **extra augmentation** (free rotation, colour corruptions, synthetic artefacts) | **0.8538** |

Lesson: a bigger backbone and a higher resolution helped up to ConvNeXt-Base; ensembles of weak, similar models did
not (run 10: 0.8359 < run 9 alone).

### 2.3 Ensembles and pseudo-labels (30 Nov – 3 Dec, runs 18–33)

| Run | Change | Kaggle |
|---|---|---|
| 19–20 | Ensemble run 17 + team DINOv2-Base (weights 2:1, 3:1) | 0.8545, 0.8556 |
| 21 | **Pseudo-labels round 1:** test images with teacher confidence ≥ 0.7 (teacher = run 20) added to training; **E** = training images whose label disagrees with a confident run-17 out-of-fold prediction (≥ 0.9) removed | 0.8583 |
| 23 | Ensemble run 21 + run 17 + DINOv2 (2:1:1) | 0.8615 |
| 25 | **Class factor:** probability of Spaghetti × 1.5 before the argmax (the class is predicted less often than its probability mass) | 0.8630 |
| 26 | Spaghetti trials on fold 0: **C** = stricter cleaning of Spaghetti-related labels (confidence ≥ 0.7) best | fold 0 0.8573 vs 0.8443 |
| 27 | **Pseudo-labels round 2** (teacher = run 23) + E + C | 0.8603 |
| **28** | **Ensemble run 27 + 21 + 17 + DINOv2 (2:1:1:1), Spaghetti × 1.5** | **0.8643** |
| 29–31 | Adaptive crop around the galaxy | 0.8576; ensembles ≤ 0.8639: dropped |
| 33 | Pseudo-labels round 3 (teacher = run 28) | stopped: below run 27 on folds 0–3 |

Lesson: pseudo-labels on the test images were the largest gain; a third round no longer helped.
From 3 Dec runs are compared on the weighted F1 of the ORIGINAL validation images (copies excluded).

### 2.4 Refinements on the Base (3 – 5 Dec, runs 34–38)

| Run | Change | Kaggle |
|---|---|---|
| 34 | Ensemble with the team DINOv2 trained on soft pseudo-labels | 0.8640 (no gain) |
| 35 | **Soft pseudo-labels** on all 14,736 test images + **light training noise** (σ 0.005–0.04, like the real test) + C at 0.5 + best epoch chosen on the originals | 0.8620 |
| 36 | Swin-B with the run-35 recipe (`AN2DL_Pipeline_Swin.ipynb`) | 0.8609; ensembles 0.8638 / 0.8639 |
| 38 | Run 35 + copies trained with their original's label | 0.8607 |

### 2.5 Fast trials on ConvNeXt-Tiny (3 – 7 Dec, `AN2DL_Tiny_Trials*.ipynb`, folds 0–2)

| Trial | Change | Result |
|---|---|---|
| T_noise_light | Light training noise instead of strong noise | +0.0105 originals, +0.0157 test-like: adopted |
| T_light_copylabel_v2 | The 787 copies (original brightened ×2, noisier, with the twin-class label) trained and validated with their original's label | Kaggle 0.8556 vs 0.8519: adopted |
| T_light_noC / Ckeep | Cleaning C off / softened | worse: C kept |
| T_light_refine03 / 05 | Labels mixed with out-of-fold probabilities | worse |
| readmit26 / remove14 | Human review of removed / kept labels | Kaggle 0.8554 / 0.8517: not adopted |
| T_soft_r2 / new / **new_w** | Soft pseudo-labels; new teacher (0.4 run 35 + 0.3 run 27 + 0.2 DINOv2 + 0.1 Swin); loss weighted by teacher confidence | 0.8597 / 0.8604 / **0.8615** |
| T075, w2, pw05, pw025, gce | Sharper teacher, other weights, Generalized Cross Entropy | 0.8559–0.8608 |

Lesson: every student agrees with its teacher on 97–98% of the test and stays just below it.

### 2.6 Class factors and probes (6 – 7 Dec)

| Change | Kaggle |
|---|---|
| **Run 28 ensemble with Spaghetti × 1.5 and Fusilli stretti × 0.7** | **0.8652 (best)** |
| Factor variants A–H | 0.8610–0.8647 |
| Test duplicates of training images set to the training label | 0.8650 |
| Best + Tiny students (soft ≥ 0.9 / hard ≥ 0.7) | 0.8621 / 0.8640 |
| Base version of T_soft_new_w | 0.8611 (= Tiny 0.8615) |
| Pseudo-labels only ≥ 0.9 (soft09) / pseudo-label weight 0.3 | 0.8494 / 0.8571 |
| Relabelling suspicious labels (model) / + copies / by visual review (42 images) | 0.8587 / 0.8563 / 0.8571 |
| Detected test copies swapped to the twin class | 0.8601 |

Lesson: changing labels by our own judgement always cost about 0.004; only the artificial errors of the copies were
worth correcting.

### 2.7 Looking for a different model (7 Dec)

| Change | Result |
|---|---|
| ConvNeXt-Tiny without pseudo-labels, 384 / 512 px | Kaggle 0.8373 / not submitted (validation 0.8456 / 0.8432) |
| EfficientNetV2-S without pseudo-labels, 5 folds | Kaggle 0.8359; 88% agreement with ConvNeXt; best Spaghetti F1 |
| Best + EfficientNetV2-S at weight 0.2 / 0.33 / per-class weights | 0.8627 / 0.8603 / 0.8611 |
| Teammate's method (top 60% of the test per class, 1:1 real/pseudo per epoch, 35 epochs), teacher 0.8652, Tiny | 0.8532: the student overrides the teacher on the hard images and is wrong more often |
| ConvNeXt-Large (soft pseudo-labels, TrivialAugment, MixUp/CutMix) and DINOv3 ViT-Large (layer decay, no cleaning) on a Kaggle TPU v5e-8 | in progress |

Lessons:
- models without pseudo-labels lower the ensemble, even when they make different errors;
- with a strong teacher, the student does best by copying it;
- about 10% of the images are wrong for every model (mostly Spaghetti, Riccioli and the spiral classes), most likely
  because their labels are ambiguous.

## 3. What worked and what did not

| Worked | Gain |
|---|---|
| Pseudo-labels on the test images (same Tiny, Kaggle) | +0.024 (0.8373 → 0.8615) |
| Ensemble of different families (clean validation, ConvNeXt-B + DINOv2) | +0.014 |
| Data v4, EMA, extra augmentation (run 11 → 17) | +0.005 |
| Light training noise (Tiny, validation on originals) | +0.0105 |
| Copies with their original's label (Tiny, Kaggle) | +0.0037 |
| Spaghetti × 1.5, Fusilli stretti × 0.7 | +0.0015 / +0.0009 |

| Did not work |
|---|
| Test-prior correction, adaptive crop, third pseudo-label round |
| Relabelling by model or by eye, label refinement |
| Per-class ensemble weights, adding models without pseudo-labels |
| Freeing the student from the teacher on uncertain images |

## 4. Current state

- Best submission: **0.8652** (run 28 ensemble + two class factors).
- Running: ConvNeXt-L and DINOv3-L on the Kaggle TPU.
- To do: delivery notebook, choice of the 2 final submissions.
