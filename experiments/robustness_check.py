"""Ensemble scores on clean and test-like corrupted fold-0 validation images (docs/10).

Run from the repo root with PYTHONPATH=. :

    python experiments/robustness_check.py            # reuses saved probabilities if present
    python experiments/robustness_check.py --refresh  # recompute them on the GPU (~15 min)

Three validation settings are scored for every combination of the five fold-0 models:
``clean`` (the plain validation images), ``test-like`` (the default photometric corruptions and
overlays at their training probability, like the test images) and ``heavy`` (an overlay on
every image). The probabilities are saved to ``outputs/robustness/fold0_probabilities.npz`` so
that later questions (for example ensemble weights) need no GPU. The last table scores
weighted ensembles: the three ConvNeXt models at weight 1 and DINOv2 / DINOv3 at other
weights, because their 5-fold versions are stronger than one fold-0 model.
"""
import argparse
import itertools
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

from spaghetti1.preprocessing.dataset import load_train_manifest, split_fold

CACHE = Path("outputs/robustness/fold0_probabilities.npz")
SETTINGS = ("clean", "test-like", "heavy")
RUNS = {"t224": ("e1_convnext_tiny_drop_copies_fold0", True), "t384": ("e2_convnext_tiny_384_fold0", True),
        "s288": ("e3_convnext_small_288_fold0", True), "dino2": ("r2_dinov2_base_336_recipe_fold0", False),
        "dino3": ("n2_dinov3_base_384_recipe_fold0", False)}  # (run, TTA): the same choice as in the submissions


def compute(val) -> dict:
    """Predict the fold-0 validation images under each setting with every model (GPU)."""
    import torch
    from torch.utils.data import DataLoader

    from spaghetti1.config import DATA_DIR
    from spaghetti1.preprocessing.dataset import GalaxyDataset
    from spaghetti1.preprocessing.transforms import AugmentConfig, GalaxyTransform, PreprocessConfig
    from spaghetti1.training.engine import predict
    from spaghetti1.training.predict import load_run

    device, amp = torch.device("cuda"), torch.bfloat16
    still = dict(rotate=False, flip=False, scale_range=(1, 1), max_shift=0)
    augments = {"clean": None, "test-like": AugmentConfig(**still), "heavy": AugmentConfig(**still, p_artifact=1.0)}
    probabilities = {}
    for key, (run, tta) in RUNS.items():
        model, config = load_run(f"outputs/runs/{run}", device)
        for setting, augment in augments.items():
            torch.manual_seed(0)  # the same corruptions for every model
            transform = GalaxyTransform(PreprocessConfig(image_size=config["image_size"]), augment)
            loader = DataLoader(GalaxyDataset(val, DATA_DIR, transform), batch_size=32, num_workers=0)
            probabilities[f"{setting}/{key}"] = predict(model, loader, device, tta=tta, amp_dtype=amp)[0]
        del model
        torch.cuda.empty_cache()
        print("done", key, flush=True)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE, **probabilities)
    return probabilities


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--refresh", action="store_true", help="recompute the probabilities on the GPU")
    args = parser.parse_args()
    _, val = split_fold(load_train_manifest(), 0)
    y = val["label"].to_numpy()
    P = dict(np.load(CACHE)) if CACHE.is_file() and not args.refresh else compute(val)

    def score(setting: str, weights: dict) -> float:
        mix = sum(w * P[f"{setting}/{k}"] for k, w in weights.items() if w) / sum(weights.values())
        return f1_score(y, mix.argmax(1), average="weighted")

    rows = []
    for n in range(1, len(RUNS) + 1):
        for combo in itertools.combinations(RUNS, n):
            rows.append(([score(s, dict.fromkeys(combo, 1.0)) for s in SETTINGS], "+".join(combo)))
    rows.sort(key=lambda r: -sum(r[0]))
    print(f"{'models (equal weights)':38s} clean  test-like  heavy   mean")
    for scores, name in rows[:12]:
        print(f"{name:38s} {scores[0]:.4f}  {scores[1]:.4f}   {scores[2]:.4f}  {np.mean(scores):.4f}")

    print(f"\n{'weights t224/t384/s288/dino2/dino3':38s} clean  test-like  heavy   mean")
    for w2, w3 in itertools.product((1, 1.5, 2, 3), (0, 1, 1.5, 2)):
        weights = {"t224": 1, "t384": 1, "s288": 1, "dino2": w2, "dino3": w3}
        scores = [score(s, weights) for s in SETTINGS]
        label = "/".join(f"{w:g}" for w in weights.values())
        print(f"{label:38s} {scores[0]:.4f}  {scores[1]:.4f}   {scores[2]:.4f}  {np.mean(scores):.4f}")


if __name__ == "__main__":
    main()
