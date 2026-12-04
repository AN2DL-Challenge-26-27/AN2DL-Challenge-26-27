"""
CPU Class-wise Ensemble V2
Proxy optimization with 5-fold cross-fitting.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import json


# ============================================================
# 1. PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

BASE_DIR = ROOT / "outputs" / "final_ensemble" / "classwise_v2"

DATA_PATH = BASE_DIR / "classwise_v2_data.npz"
OUT_DIR = BASE_DIR / "results"

OUT_DIR.mkdir(parents=True, exist_ok=True)

if not DATA_PATH.is_file():
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

print(f"Repository: {ROOT}")
print(f"Input:      {DATA_PATH}")
print(f"Output:     {OUT_DIR}")


# ============================================================
# 2. LOAD DATA
# ============================================================

D = np.load(DATA_PATH, allow_pickle=False)

X, T, y, fold = [
    D[k] for k in ("X", "T", "y", "fold")
]

assert X.ndim == 3 and X.shape[1:] == (4, 10)
assert T.ndim == 3 and T.shape[1:] == (5, 10)
assert len(X) == len(y) == len(fold)
assert len(T) == len(D["ids"]) == len(D["baseline"])
assert np.isfinite(X).all()
assert np.isfinite(T).all()
assert np.isin(y, np.arange(10)).all()
assert np.isin(fold, np.arange(5)).all()

print(f"\nOOF shape:  {X.shape}")
print(f"Test shape: {T.shape}")
print(f"Validation samples: {len(y)}")
print(f"Test samples:       {len(T)}")


# ============================================================
# 3. BASELINE CONFIGURATION
# ============================================================

MODEL_NAMES = [
    "Run27",
    "Run21",
    "Run17",
    "P1",
    "R2"
]

FOCUS_CLASSES = [0, 5, 6, 7]

# Proxy baseline: excludes R2
B = np.tile(
    np.array([0.50, 0.25, 0.25, 0.00])[:, None],
    (1, 10)
)

# Run28 class correction
M = np.array([1.5] + [1.0] * 9)

R2_WEIGHT = 0.20
SHRINKAGE = 0.50
REGULARIZATION = 0.025


# ============================================================
# 4. METRICS
# ============================================================

def score(y, p):

    cm = np.bincount(
        10 * y + p.argmax(axis=1),
        minlength=100
    ).reshape(10, 10)

    support = cm.sum(axis=1)
    denominator = support + cm.sum(axis=0)

    f1 = np.divide(
        2 * cm.diagonal(),
        denominator,
        out=np.zeros(10),
        where=denominator > 0
    )

    weighted_f1 = f1 @ support / support.sum()

    return weighted_f1, f1


# ============================================================
# 5. ENSEMBLE PREDICTION
# ============================================================

def pred(x, w, m):

    return np.einsum("nmc,mc->nc", x, w) * m


def full(w):

    return np.vstack([
        (1 - R2_WEIGHT) * w,
        np.full((1, 10), R2_WEIGHT)
    ])


# ============================================================
# 6. CLASS-WISE OPTIMIZATION
# ============================================================

def fit(x, y, focus, limit, cal):

    w = B.copy()
    m = M.copy()

    def obj(w, m):

        weighted_f1 = score(
            y,
            pred(x, w, m)
        )[0]

        weight_penalty = REGULARIZATION * np.mean(
            (w - B) ** 2
        )

        multiplier_penalty = REGULARIZATION * np.mean(
            np.log(m / M) ** 2
        )

        return (
            weighted_f1
            - weight_penalty
            - multiplier_penalty
        )

    for _ in range(2):

        for c in focus:

            # Optimize model weights
            for i in range(4):

                for j in range(i + 1, 4):

                    for delta in [
                        -0.15,
                        -0.075,
                        -0.025,
                        0.025,
                        0.075,
                        0.15
                    ]:

                        q = w.copy()

                        q[i, c] += delta
                        q[j, c] -= delta

                        if q[:, c].min() < -1e-9:
                            continue

                        if (
                            np.max(abs(q[:, c] - B[:, c]))
                            > limit + 1e-9
                        ):
                            continue

                        if obj(q, m) > obj(w, m) + 1e-10:
                            w = q

            # Optimize class multipliers
            if cal:

                for v in [
                    0.80,
                    0.90,
                    0.95,
                    1.00,
                    1.05,
                    1.10,
                    1.20
                ]:

                    q = m.copy()
                    q[c] = M[c] * v

                    if obj(w, q) > obj(w, m) + 1e-10:
                        m = q

    return w, m


# ============================================================
# 7. MAIN
# ============================================================

def main():

    print("\n" + "=" * 65)
    print("CLASS-WISE ENSEMBLE V2")
    print("=" * 65)

    # --------------------------------------------------------
    # Baseline
    # --------------------------------------------------------

    base = pred(X, B, M)

    baseline_f1, baseline_class_f1 = score(y, base)

    print(f"\nProxy baseline F1: {baseline_f1:.6f}")

    # --------------------------------------------------------
    # Available R2 validation subset
    # --------------------------------------------------------

    idx = D["r2_idx"][D["r2_ok"]]
    r = D["r2_oof"][D["r2_ok"]]

    r = r / r.sum(axis=1, keepdims=True)

    xx = np.concatenate(
        [X[idx], r[:, None, :]],
        axis=1
    )

    r2_baseline = score(
        y[idx],
        pred(xx, full(B), M)
    )[0]

    print(f"R2 subset baseline: {r2_baseline:.6f}")
    print(f"R2 subset samples:  {len(idx)}")

    # --------------------------------------------------------
    # Experiments
    # --------------------------------------------------------

    experiments = [
        (
            "F11_focus",
            FOCUS_CLASSES,
            0.30,
            False
        ),
        (
            "F12_focus_joint",
            FOCUS_CLASSES,
            0.40,
            True
        ),
        (
            "F13_all_joint",
            list(range(10)),
            0.30,
            True
        )
    ]

    rows = []

    for name, focus, limit, cal in experiments:

        print("\n" + "-" * 65)
        print(f"Running {name}")
        print(f"Focus classes: {focus}")
        print(f"Weight limit:  {limit}")
        print(f"Calibration:   {cal}")
        print("-" * 65)

        held = np.zeros_like(base)
        diag = np.zeros((len(idx), 10))

        ws = []
        ms = []

        # ----------------------------------------------------
        # 5-fold cross-fitting
        # ----------------------------------------------------

        for f in range(5):

            tr = fold != f
            va = ~tr

            w, m = fit(
                X[tr],
                y[tr],
                focus,
                limit,
                cal
            )

            # Conservative shrinkage towards Run28
            w = B + SHRINKAGE * (w - B)
            m = M * (m / M) ** SHRINKAGE

            held[va] = pred(X[va], w, m)

            sel = fold[idx] == f

            diag[sel] = pred(
                xx[sel],
                full(w),
                m
            )

            ws.append(w)
            ms.append(m)

            fold_f1 = score(y[va], held[va])[0]

            print(
                f"Fold {f}: "
                f"F1 = {fold_f1:.6f}",
                flush=True
            )

        # ----------------------------------------------------
        # Aggregate fold parameters
        # ----------------------------------------------------

        w = np.mean(ws, axis=0)

        m = np.exp(
            np.mean(np.log(ms), axis=0)
        )

        final_weights = full(w)

        assert np.allclose(
            final_weights.sum(axis=0),
            1.0
        )

        assert final_weights.min() >= -1e-9

        # ----------------------------------------------------
        # Test predictions
        # ----------------------------------------------------

        probs = pred(T, final_weights, m)

        probs /= probs.sum(
            axis=1,
            keepdims=True
        )

        assert np.isfinite(probs).all()
        assert np.allclose(probs.sum(axis=1), 1.0)

        labels = probs.argmax(axis=1)

        # ----------------------------------------------------
        # Output directory
        # ----------------------------------------------------

        path = OUT_DIR / name

        path.mkdir(
            parents=True,
            exist_ok=True
        )

        # Submission
        pd.DataFrame({
            "id": D["ids"],
            "label": labels
        }).to_csv(
            path / "submission.csv",
            index=False
        )

        # Test probabilities
        np.save(
            path / "test_probabilities.npy",
            probs
        )

        # Class-wise weights
        weights_df = pd.DataFrame(
            final_weights.T,
            columns=MODEL_NAMES
        )

        weights_df["multiplier"] = m

        weights_df.to_csv(
            path / "weights.csv",
            index_label="class"
        )

        # ----------------------------------------------------
        # Validation metrics
        # ----------------------------------------------------

        proxy_f1, crossfit_class_f1 = score(y, held)

        r2_subset_f1 = score(y[idx], diag)[0]

        class_df = pd.DataFrame({
            "class": range(10),
            "support": np.bincount(y, minlength=10),
            "baseline": baseline_class_f1,
            "crossfit": crossfit_class_f1,
            "delta": crossfit_class_f1 - baseline_class_f1
        })

        class_df.to_csv(
            path / "class_f1.csv",
            index=False
        )

        changes = int(
            np.sum(labels != D["baseline"])
        )

        row = {
            "name": name,
            "proxy_f1": proxy_f1,
            "proxy_delta": proxy_f1 - baseline_f1,
            "r2_subset_f1": r2_subset_f1,
            "r2_subset_delta": r2_subset_f1 - r2_baseline,
            "changes": changes
        }

        rows.append(row)

        # Save experiment configuration
        config = {
            "name": name,
            "models": MODEL_NAMES,
            "focus_classes": focus,
            "weight_limit": limit,
            "calibration": cal,
            "r2_weight": R2_WEIGHT,
            "shrinkage": SHRINKAGE,
            "regularization": REGULARIZATION,
            "weights": final_weights.T.tolist(),
            "multipliers": m.tolist(),
            "metrics": row
        }

        with open(path / "config.json", "w") as file:
            json.dump(config, file, indent=4)

        # ----------------------------------------------------
        # Terminal results
        # ----------------------------------------------------

        print(f"\nProxy F1:     {proxy_f1:.6f}")
        print(f"Proxy delta:  {proxy_f1 - baseline_f1:+.6f}")
        print(f"R2 subset F1: {r2_subset_f1:.6f}")
        print(f"R2 delta:     {r2_subset_f1 - r2_baseline:+.6f}")
        print(f"Changes:      {changes}")

        print("\nClass-wise F1:")
        print(class_df.round(6).to_string(index=False))

        print("\nClass-wise weights (%):")

        display_weights = weights_df.copy()

        display_weights[MODEL_NAMES] *= 100

        print(display_weights.round(3).to_string())

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    summary = pd.DataFrame(rows)

    summary.to_csv(
        OUT_DIR / "summary.csv",
        index=False
    )

    print("\n" + "=" * 65)
    print("FINAL SUMMARY")
    print("=" * 65)

    print(summary.round(6).to_string(index=False))

    print(f"\nResults saved in:\n{OUT_DIR}")


if __name__ == "__main__":
    main()