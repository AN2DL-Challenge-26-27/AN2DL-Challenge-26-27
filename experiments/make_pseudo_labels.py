"""Test 2 (docs/10): soft pseudo-labels for the test images from a leakage-free teacher.

Run from the repository root (no GPU, a few seconds):

    python experiments/make_pseudo_labels.py

Writes ``results/pseudo/fold0_teacher_lb2a.csv`` (columns ``id, path, predicted, confidence,
p0..p9``; tracked in git so that Colab has it), which the ``p1_dinov2_base_336_pseudo_fold<k>``
configs train on. (The first fold-0 run read an identical copy from ``outputs/pseudo/``.)

Teacher. The fold-0 version of the best ensemble ``lb2_a``: ConvNeXt-Tiny-224, Tiny-384 and
Small-288 (8-way TTA, weight 1 each), DINOv2 fold 0 (weight 2) and DINOv3 fold 0 (weight 1).
All five were trained on folds 1-4 only, so a student validated on fold 0 has not seen the
fold-0 labels, not even indirectly through the teacher. (The 5-fold DINOv2 mean would be a
stronger teacher, but four of its models were trained on the fold-0 validation images.)

Selection and sharpening:

* blank test frames (``is_blank``) are left out;
* **class-stratified selection**: within every predicted class, keep the ``KEEP`` most
  confident share of images. This drops the most doubtful pseudo-labels while keeping the
  predicted class mix (a plain confidence threshold would remove mostly the hard classes);
* **temperature sharpening** ``p^(1/T)`` (renormalised) with ``T = 0.5`` makes the targets more
  decisive while keeping the teacher's doubt between neighbouring classes.

The same selection rule is applied to the fold-0 validation images to estimate how often the
kept pseudo-labels are right.
"""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from combine_submissions import MEMBERS  # noqa: E402
from spaghetti1.preprocessing.dataset import load_test_manifest, load_train_manifest, split_fold  # noqa: E402

TEACHER = {"convnext_tiny_224": 1, "convnext_tiny_384": 1, "convnext_small_288": 1,
           "dinov2_base_336": 2, "dinov3_base_384": 1}  # fold-0 models only (see docstring)
KEEP = 0.6           # share of the most confident images kept per predicted class
TEMPERATURE = 0.5    # sharpening: p ** (1 / T), renormalised
OUTPUT = ROOT / "results" / "pseudo" / "fold0_teacher_lb2a.csv"  # tracked in git (0.9 MB), so Colab has it


def mix(index: int) -> np.ndarray:
    """Weighted mean of the teacher members' validation (0) or test (1) probabilities."""
    return sum(w * np.load(MEMBERS[m][index]) for m, w in TEACHER.items()) / sum(TEACHER.values())


def select(probs: np.ndarray, keep: float = KEEP) -> np.ndarray:
    """Boolean mask: the ``keep`` most confident share of every predicted class."""
    predicted, confidence = probs.argmax(1), probs.max(1)
    mask = np.zeros(len(probs), dtype=bool)
    for c in np.unique(predicted):
        rows = np.flatnonzero(predicted == c)
        top = rows[np.argsort(-confidence[rows])[:max(1, round(keep * len(rows)))]]
        mask[top] = True
    return mask


def sharpen(probs: np.ndarray, temperature: float = TEMPERATURE) -> np.ndarray:
    powered = probs ** (1 / temperature)
    return powered / powered.sum(1, keepdims=True)


def main() -> None:
    # quality estimate on fold-0 validation (same teacher, same rule)
    _, val = split_fold(load_train_manifest(), 0)
    y = val["label"].to_numpy()
    val_probs = mix(0)
    kept = select(val_probs)
    print(f"teacher on fold-0 validation: weighted F1 {f1_score(y, val_probs.argmax(1), average='weighted'):.4f}, "
          f"accuracy {np.mean(val_probs.argmax(1) == y):.3f}")
    print(f"kept by the rule (KEEP={KEEP}): {kept.sum()} of {len(y)}, accuracy of the kept labels "
          f"{np.mean(val_probs[kept].argmax(1) == y[kept]):.3f}; dropped ones {np.mean(val_probs[~kept].argmax(1) == y[~kept]):.3f}")

    # pseudo-labels for the test set
    test = load_test_manifest()
    probs = mix(1)
    assert len(probs) == len(test)
    usable = ~test["is_blank"].to_numpy(bool)
    mask = np.zeros(len(test), dtype=bool)
    mask[np.flatnonzero(usable)[select(probs[usable])]] = True  # select among non-blank images only
    soft = sharpen(probs[mask])
    frame = test.loc[mask, ["id", "path"]].reset_index(drop=True)
    frame["predicted"] = probs[mask].argmax(1)
    frame["confidence"] = probs[mask].max(1).round(4)
    for c in range(soft.shape[1]):
        frame[f"p{c}"] = soft[:, c].round(5)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUTPUT, index=False)
    counts = frame["predicted"].value_counts().sort_index()
    info = {"teacher": TEACHER, "keep": KEEP, "temperature": TEMPERATURE, "images": len(frame),
            "of_test_images": len(test), "blank_left_out": int((~usable).sum()),
            "per_class": counts.to_dict(), "mean_confidence": round(float(frame["confidence"].mean()), 3),
            "mean_sharpened_max": round(float(soft.max(1).mean()), 3),
            "val_kept_accuracy": round(float(np.mean(val_probs[kept].argmax(1) == y[kept])), 3)}
    OUTPUT.with_suffix(".json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(f"test pseudo-labels: {len(frame):,} of {len(test):,} images (blank left out: {(~usable).sum()})")
    print("per predicted class: " + ", ".join(f"{c}:{n}" for c, n in counts.items()))
    print(f"mean teacher confidence {info['mean_confidence']}, after sharpening {info['mean_sharpened_max']}")
    print(f"-> {OUTPUT}")


if __name__ == "__main__":
    main()
