"""Build ensemble submissions from probabilities that were already saved (no GPU needed).

Run from the repository root after the ``predict`` calls listed in docs/10 ("Leaderboard
round 1"):

    python experiments/combine_submissions.py

Each member of an ensemble is a pair of saved arrays: validation probabilities (fold 0, same
order as ``split_fold``) and test probabilities (``sample_submission.csv`` order). The script
averages them, reports the validation weighted F1 of exactly that combination, checks the
submission format, and writes ``submission.csv`` + ``ensemble_info.json`` per ensemble into
``outputs/submissions/<name>/``.

An ensemble is a list of members (equal weights) or a dict ``{member: weight}`` (weighted mean).

``dinov2_5fold`` uses the mean test probabilities of the five DINOv2 fold models (written by
``experiments/kaggle_queue.py`` to ``outputs/summary/fold_ensemble_<group>/``). Its validation
array is the fold-0 model's, because the other four fold models were trained on the fold-0
validation images: the reported validation score of an ensemble with ``dinov2_5fold`` is
therefore a proxy (the fold-0 model stands in for the 5-fold mean, which is stronger).
"""

from datetime import datetime
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parent.parent
SUBMISSIONS = ROOT / "outputs" / "submissions"
CONVNEXT = SUBMISSIONS / "ensemble_tiny224_tiny384_small288"  # 8-way TTA probabilities
DINOV2 = SUBMISSIONS / "dinov2_base_336_notta"                 # no TTA (TTA lowered its score)
DINOV3 = ROOT / "outputs" / "runs" / "n2_dinov3_base_384_recipe_fold0"  # no TTA
DINOV2_5FOLD = ROOT / "outputs" / "summary" / "fold_ensemble_r2_dinov2_base_336_recipe"  # no TTA
PSEUDO = ROOT / "outputs" / "runs" / "p1_dinov2_base_336_pseudo_fold0"  # Test 2, no TTA
PSEUDO_5FOLD = ROOT / "outputs" / "summary" / "fold_ensemble_p1_dinov2_base_336_pseudo"  # mean of P1 folds 0-4 (kaggle_queue.py)
PSEUDO_3FOLD = ROOT / "outputs" / "summary" / "fold_ensemble_p1_folds012"  # frozen mean of P1 folds 0-2 (behind lb4_a / lb4_b)

MEMBERS = {
    "convnext_tiny_224": (CONVNEXT / "val_probabilities_e1_convnext_tiny_drop_copies_fold0.npy",
                          CONVNEXT / "test_probabilities_e1_convnext_tiny_drop_copies_fold0.npy"),
    "convnext_tiny_384": (CONVNEXT / "val_probabilities_e2_convnext_tiny_384_fold0.npy",
                          CONVNEXT / "test_probabilities_e2_convnext_tiny_384_fold0.npy"),
    "convnext_small_288": (CONVNEXT / "val_probabilities_e3_convnext_small_288_fold0.npy",
                           CONVNEXT / "test_probabilities_e3_convnext_small_288_fold0.npy"),
    "dinov2_base_336": (DINOV2 / "val_probabilities_r2_dinov2_base_336_recipe_fold0_notta.npy",
                        DINOV2 / "test_probabilities_r2_dinov2_base_336_recipe_fold0_notta.npy"),
    # DINOv3: probabilities saved by the training run itself (no TTA); Kaggle 0.8253 alone
    "dinov3_base_384": (DINOV3 / "val_probabilities.npy", DINOV3 / "test_probabilities.npy"),
    # DINOv2, 5 folds (OOF weighted F1 0.8537): mean test probabilities of the fold models; fold-0 validation (proxy)
    "dinov2_5fold": (DINOV2 / "val_probabilities_r2_dinov2_base_336_recipe_fold0_notta.npy",
                     DINOV2_5FOLD / "test_probabilities.npy"),
    # Test 2 (docs/10): DINOv2 fold 0 trained with soft pseudo-labels from the fold-0 lb2_a teacher (no TTA)
    "dinov2_pseudo_fold0": (PSEUDO / "val_probabilities.npy", PSEUDO / "test_probabilities.npy"),
    # P1 fold means; fold-0 validation (proxy, as for dinov2_5fold). The 3-fold mean is a frozen copy of
    # folds 0-2 (2026-12-01), so lb4_* stay reproducible; the 5-fold mean (OOF 0.8663) is from 2026-12-03.
    "dinov2_pseudo_folds": (PSEUDO / "val_probabilities.npy", PSEUDO_3FOLD / "test_probabilities.npy"),
    "dinov2_pseudo_5fold": (PSEUDO / "val_probabilities.npy", PSEUDO_5FOLD / "test_probabilities.npy"),
}

ENSEMBLES = {
    "lb1_a_dinov2_alone": ["dinov2_base_336"],
    "lb1_b_4models_convnext3_dinov2": ["convnext_tiny_224", "convnext_tiny_384", "convnext_small_288", "dinov2_base_336"],
    "lb1_c_tiny384_small288_dinov2": ["convnext_tiny_384", "convnext_small_288", "dinov2_base_336"],
    "lb1_d_5models_convnext3_dinov2_dinov3": ["convnext_tiny_224", "convnext_tiny_384", "convnext_small_288",
                                              "dinov2_base_336", "dinov3_base_384"],
    # Round 2 (2026-11-30): DINOv2 5-fold; weights from experiments/robustness_check.py (clean + test-like + heavy)
    "lb2_a_convnext3_dinov2x5fold_w2_dinov3": {"convnext_tiny_224": 1, "convnext_tiny_384": 1, "convnext_small_288": 1,
                                               "dinov2_5fold": 2, "dinov3_base_384": 1},
    "lb2_b_convnext3_dinov2x5fold_w2": {"convnext_tiny_224": 1, "convnext_tiny_384": 1, "convnext_small_288": 1,
                                        "dinov2_5fold": 2},
    "lb2_c_lb1d_with_dinov2x5fold": ["convnext_tiny_224", "convnext_tiny_384", "convnext_small_288",
                                     "dinov2_5fold", "dinov3_base_384"],
    "lb2_d_dinov2x5fold_alone": ["dinov2_5fold"],
    # Test 2 (docs/10): pseudo-labelled DINOv2 fold 0. lb3_b is the direct A/B against lb1_a
    # (plain DINOv2 fold 0 alone, Kaggle 0.8321); lb3_c adds it to the best ensemble lb2_a.
    "lb3_b_dinov2_pseudo_fold0_alone": ["dinov2_pseudo_fold0"],
    "lb3_c_lb2a_plus_dinov2_pseudo": {"convnext_tiny_224": 1, "convnext_tiny_384": 1, "convnext_small_288": 1,
                                      "dinov2_5fold": 2, "dinov3_base_384": 1, "dinov2_pseudo_fold0": 1},
    # P1 averaged over folds 0-2 (folds 3-4 still training): alone (vs lb3_b 0.8409) and in place of the
    # single P1 model in lb3_c (vs 0.8494). Validation is the fold-0 proxy, so it equals lb3_b / lb3_c.
    "lb4_a_dinov2_pseudo_3fold_alone": ["dinov2_pseudo_folds"],
    "lb4_b_lb2a_plus_dinov2_pseudo_3fold": {"convnext_tiny_224": 1, "convnext_tiny_384": 1, "convnext_small_288": 1,
                                            "dinov2_5fold": 2, "dinov3_base_384": 1, "dinov2_pseudo_folds": 1},
    # P1 on all 5 folds (OOF 0.8663 vs 0.8537 for R2). lb5_b is lb4_b with the 5-fold mean (vs 0.8498);
    # lb5_c lets the 5-fold P1 replace the 5-fold R2 at weight 2; lb5_d keeps both at weight 2.
    "lb5_a_dinov2_pseudo_5fold_alone": ["dinov2_pseudo_5fold"],
    "lb5_b_lb2a_plus_dinov2_pseudo_5fold": {"convnext_tiny_224": 1, "convnext_tiny_384": 1, "convnext_small_288": 1,
                                            "dinov2_5fold": 2, "dinov3_base_384": 1, "dinov2_pseudo_5fold": 1},
    "lb5_c_convnext3_pseudo5fold_w2_dinov3": {"convnext_tiny_224": 1, "convnext_tiny_384": 1, "convnext_small_288": 1,
                                              "dinov2_pseudo_5fold": 2, "dinov3_base_384": 1},
    "lb5_d_lb2a_plus_dinov2_pseudo_5fold_w2": {"convnext_tiny_224": 1, "convnext_tiny_384": 1, "convnext_small_288": 1,
                                               "dinov2_5fold": 2, "dinov3_base_384": 1, "dinov2_pseudo_5fold": 2},
}


def validation_labels() -> np.ndarray:
    import sys

    sys.path.insert(0, str(ROOT))
    from spaghetti1.preprocessing.dataset import load_train_manifest, split_fold

    _, validation = split_fold(load_train_manifest(), 0)
    return validation["label"].to_numpy()


def main() -> None:
    labels = validation_labels()
    ids = pd.read_csv(ROOT / "manifests" / "test_manifest.csv")["id"]
    reference = pd.read_csv(ROOT / "data" / "raw" / "sample_submission.csv")["id"]
    # members whose files do not exist yet (runs still to be trained) are skipped, with their ensembles
    loaded = {name: (np.load(val), np.load(test)) for name, (val, test) in MEMBERS.items()
              if val.is_file() and test.is_file()}
    for name in MEMBERS.keys() - loaded.keys():
        print(f"member {name:20s} not available yet (skipped)")
    for name, (val, test) in loaded.items():
        print(f"member {name:20s} validation wF1 {f1_score(labels, val.argmax(1), average='weighted'):.4f}")

    for name, members in ENSEMBLES.items():
        weights = members if isinstance(members, dict) else dict.fromkeys(members, 1.0)
        if not weights.keys() <= loaded.keys():
            continue
        total = sum(weights.values())
        val = sum(w * loaded[m][0] for m, w in weights.items()) / total
        test = sum(w * loaded[m][1] for m, w in weights.items()) / total
        score = f1_score(labels, val.argmax(1), average="weighted")
        submission = pd.DataFrame({"id": ids, "label": test.argmax(1).astype(int)})
        assert len(submission) == 14736 and submission["id"].is_unique and (submission["id"] == reference).all()
        assert submission["label"].between(0, 9).all() and not submission.isna().any().any()
        folder = SUBMISSIONS / name
        folder.mkdir(parents=True, exist_ok=True)
        submission.to_csv(folder / "submission.csv", index=False)
        info = {"created": datetime.now().strftime("%Y-%m-%d %H:%M"), "members": list(weights), "weights": weights,
                "member_files": {m: [str(p.relative_to(ROOT)) for p in MEMBERS[m]] for m in weights},
                "validation_weighted_f1_ensemble": round(score, 4), "test_rows": len(submission),
                "predicted_class_counts": submission["label"].value_counts().sort_index().to_dict()}
        (folder / "ensemble_info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        print(f"{name:34s} validation wF1 {score:.4f} -> {folder / 'submission.csv'}")


if __name__ == "__main__":
    main()
