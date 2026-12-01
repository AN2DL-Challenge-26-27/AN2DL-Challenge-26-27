"""Test 1 (docs/10): per-class probability multipliers for weighted F1, checked without leakage.

Run from the repository root (no GPU needed, about a minute):

    python experiments/class_multipliers.py

Idea. The classifier predicts ``argmax_c p_c``. Weighted F1 rewards getting the large classes
right *and* the line between neighbouring classes (2/3, 5/6) in the right place. Multiplying
each class probability by a factor ``m_c`` (here: adding ``w_c = log m_c`` to the log
probabilities) moves those lines without retraining. The danger is overfitting: with ten free
factors and ~600 validation images per fold, almost any set of factors looks good on the data
it was fitted on. Therefore every number reported here is measured on images that were *not*
used to fit the factors.

What the script measures:

1. **Nested CV on the DINOv2 out-of-fold predictions** (2,999 images, five fold models): for
   each fold k, fit the factors on the other four folds and score fold k. The concatenated
   held-out predictions give an honest out-of-fold weighted F1, compared with the plain 0.854.
2. **Transfer to the ensemble**: factors fitted on DINOv2 folds 1-4 only are applied to the
   fold-0 ensemble ``lb2_a`` (3 ConvNeXt + DINOv2 x2 + DINOv3, fold-0 models) on clean,
   test-like and heavy validation (``outputs/robustness/fold0_probabilities.npz``). None of
   these images or labels were used for fitting.
3. The factors fitted on all five folds are applied to the test probabilities of ``lb2_a``
   and written as ``lb3_a_lb2a_class_multipliers``. ``ensemble_info.json`` records the
   verdict: "improves" needs at least ``MIN_GAIN`` (0.5) points in nested CV and a positive
   transfer; otherwise the submission is only an optional leaderboard check.

Fitting: coordinate ascent over a grid of log factors in [-0.6, 0.6] (factors 0.55-1.82),
three passes over the classes, with a small L1 penalty ``lam * sum |w_c|`` that keeps factors
at 1 unless they clearly help. Several penalties are reported; the submission uses the one
chosen in advance (``CHOSEN_LAMBDA``), not the best-looking one.
"""

from datetime import datetime
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from combine_submissions import ENSEMBLES, MEMBERS  # noqa: E402
from spaghetti1.preprocessing.dataset import load_train_manifest, split_fold  # noqa: E402

RUN = "r2_dinov2_base_336_recipe_fold{k}"
ROBUSTNESS = ROOT / "outputs" / "robustness" / "fold0_probabilities.npz"
OUTPUT = ROOT / "outputs" / "class_multipliers"
SUBMISSIONS = ROOT / "outputs" / "submissions"
GRID = np.round(np.arange(-0.6, 0.6001, 0.05), 2)
LAMBDAS = (0.0, 0.002, 0.005, 0.01)
CHOSEN_LAMBDA = 0.005  # fixed before looking at the results: ~0.25 F1 points per factor of 1.65
MIN_GAIN = 0.5  # points of OOF weighted F1 needed to call the factors an improvement
LB2A_FOLD0 = {"t224": 1, "t384": 1, "s288": 1, "dino2": 2, "dino3": 1}  # lb2_a with fold-0 stand-ins
SETTINGS = ("clean", "test-like", "heavy")
EPS = 1e-7


def wf1(labels: np.ndarray, log_probs: np.ndarray, w: np.ndarray | None = None) -> float:
    scores = log_probs if w is None else log_probs + w
    return f1_score(labels, scores.argmax(1), average="weighted")


def fit_multipliers(labels: np.ndarray, log_probs: np.ndarray, lam: float, passes: int = 3) -> np.ndarray:
    """Log factors ``w`` (one per class) that maximise weighted F1 minus ``lam * sum |w|``."""
    w = np.zeros(log_probs.shape[1])
    for _ in range(passes):
        changed = False
        for c in range(len(w)):
            best_value, best_objective = w[c], -np.inf
            for value in GRID:
                trial = w.copy()
                trial[c] = value
                objective = wf1(labels, log_probs, trial) - lam * np.abs(trial).sum()
                # strict ">" plus the grid running through 0 keeps the smaller factor on ties
                if objective > best_objective + 1e-12 or (abs(objective - best_objective) <= 1e-12
                                                          and abs(value) < abs(best_value)):
                    best_value, best_objective = value, objective
            changed |= best_value != w[c]
            w[c] = best_value
        if not changed:
            break
    return w


def load_oof() -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Per fold: (labels, log probabilities) of the DINOv2 fold model on its own validation images."""
    labels, log_probs = [], []
    for k in range(5):
        run = ROOT / "outputs" / "runs" / RUN.format(k=k)
        probs = np.load(run / "val_probabilities.npy")
        frame = pd.read_csv(run / "val_predictions.csv")
        assert len(frame) == len(probs), run
        labels.append(frame["label"].to_numpy())
        log_probs.append(np.log(probs + EPS))
    return labels, log_probs


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    y, L = load_oof()
    y_all, L_all = np.concatenate(y), np.concatenate(L)
    base_oof = wf1(y_all, L_all)
    report = {"created": datetime.now().strftime("%Y-%m-%d %H:%M"), "grid": [float(GRID[0]), float(GRID[-1])],
              "chosen_lambda": CHOSEN_LAMBDA, "baseline_oof_weighted_f1": round(base_oof, 4), "nested_cv": {},
              "transfer_to_lb2a_fold0": {}}

    # 1. nested CV on the DINOv2 OOF predictions
    print(f"DINOv2 OOF weighted F1 without factors: {base_oof:.4f} ({len(y_all)} images)\n")
    print("Nested CV (fit on 4 folds, score the 5th)")
    print(f"{'lambda':>7}  {'OOF wF1':>7}  {'gain':>6}  per-fold gain (points)")
    for lam in LAMBDAS:
        held_out, gains, factors = [], [], []
        for k in range(5):
            fit_y = np.concatenate([y[j] for j in range(5) if j != k])
            fit_L = np.concatenate([L[j] for j in range(5) if j != k])
            w = fit_multipliers(fit_y, fit_L, lam)
            factors.append(np.exp(w).round(3).tolist())
            held_out.append((L[k] + w).argmax(1))
            gains.append(100 * (wf1(y[k], L[k], w) - wf1(y[k], L[k])))
        score = f1_score(y_all, np.concatenate(held_out), average="weighted")
        print(f"{lam:7.3f}  {score:.4f}  {100 * (score - base_oof):+5.2f}  "
              + " ".join(f"{g:+5.2f}" for g in gains))
        report["nested_cv"][str(lam)] = {"oof_weighted_f1": round(score, 4),
                                         "gain_points": round(100 * (score - base_oof), 2),
                                         "per_fold_gain_points": [round(g, 2) for g in gains],
                                         "factors_per_outer_fold": factors}

    # 2. transfer: factors from DINOv2 folds 1-4 applied to the fold-0 ensemble (clean / test-like / heavy)
    _, val = split_fold(load_train_manifest(), 0)
    y0 = val["label"].to_numpy()
    cache = dict(np.load(ROBUSTNESS))
    fit_y = np.concatenate(y[1:])
    fit_L = np.concatenate(L[1:])
    print("\nTransfer to the fold-0 ensemble lb2_a (factors fitted on DINOv2 folds 1-4 only)")
    print(f"{'lambda':>7}  " + "  ".join(f"{s:>16}" for s in SETTINGS) + "   mean gain")
    for lam in LAMBDAS:
        w = fit_multipliers(fit_y, fit_L, lam)
        row, gains = {}, []
        for setting in SETTINGS:
            mix = sum(wt * cache[f"{setting}/{key}"] for key, wt in LB2A_FOLD0.items()) / sum(LB2A_FOLD0.values())
            before, after = wf1(y0, np.log(mix + EPS)), wf1(y0, np.log(mix + EPS), w)
            row[setting] = {"before": round(before, 4), "after": round(after, 4)}
            gains.append(100 * (after - before))
        print(f"{lam:7.3f}  " + "  ".join(f"{row[s]['before']:.4f}->{row[s]['after']:.4f}" for s in SETTINGS)
              + f"   {np.mean(gains):+5.2f}")
        report["transfer_to_lb2a_fold0"][str(lam)] = {**row, "mean_gain_points": round(float(np.mean(gains)), 2),
                                                      "factors": np.exp(w).round(3).tolist()}

    # 3. final factors (all five folds, chosen lambda) and the submission
    w_final = fit_multipliers(y_all, L_all, CHOSEN_LAMBDA)
    report["final_factors"] = np.exp(w_final).round(3).tolist()
    print(f"\nFinal factors (lambda {CHOSEN_LAMBDA}, all 5 folds): " + " ".join(f"{m:.2f}" for m in np.exp(w_final)))
    nested = report["nested_cv"][str(CHOSEN_LAMBDA)]["gain_points"]
    transfer = report["transfer_to_lb2a_fold0"][str(CHOSEN_LAMBDA)]["mean_gain_points"]
    # success criterion fixed in advance: >= MIN_GAIN points in nested CV and a positive transfer;
    # smaller gains are within the noise of ~600 images per fold
    if nested >= MIN_GAIN and transfer > 0:
        report["verdict"] = "improves"
    elif nested > 0 and transfer > 0:
        report["verdict"] = "positive but below the noise level (optional submission only)"
    else:
        report["verdict"] = "no improvement"
    print(f"Verdict at lambda {CHOSEN_LAMBDA}: nested CV {nested:+.2f} points, transfer {transfer:+.2f} points "
          f"-> {report['verdict']}")

    weights = ENSEMBLES["lb2_a_convnext3_dinov2x5fold_w2_dinov3"]
    test = sum(wt * np.load(MEMBERS[m][1]) for m, wt in weights.items()) / sum(weights.values())
    ids = pd.read_csv(ROOT / "manifests" / "test_manifest.csv")["id"]
    reference = pd.read_csv(ROOT / "data" / "raw" / "sample_submission.csv")["id"]
    before = test.argmax(1)
    after = (np.log(test + EPS) + w_final).argmax(1)
    report["test_predictions_changed"] = int((before != after).sum())
    print(f"lb2_a test predictions changed by the factors: {(before != after).sum()} of {len(after)}")
    name = "lb3_a_lb2a_class_multipliers"
    submission = pd.DataFrame({"id": ids, "label": after.astype(int)})
    assert len(submission) == 14736 and (submission["id"] == reference).all() and submission["label"].between(0, 9).all()
    folder = SUBMISSIONS / name
    folder.mkdir(parents=True, exist_ok=True)
    submission.to_csv(folder / "submission.csv", index=False)
    info = {"created": report["created"], "base": "lb2_a_convnext3_dinov2x5fold_w2_dinov3", "weights": weights,
            "class_factors": report["final_factors"], "lambda": CHOSEN_LAMBDA,
            "nested_cv_gain_points": nested, "transfer_gain_points": transfer, "verdict": report["verdict"],
            "test_predictions_changed": report["test_predictions_changed"],
            "predicted_class_counts": submission["label"].value_counts().sort_index().to_dict()}
    (folder / "ensemble_info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    (OUTPUT / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"-> {folder / 'submission.csv'}\n-> {OUTPUT / 'report.json'}")


if __name__ == "__main__":
    main()
