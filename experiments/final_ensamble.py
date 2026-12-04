from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1] / 'outputs' / 'final_ensemble'
INPUTS = BASE / 'inputs'
NAMES = ['edoardo', 'p1', 'r2', 'dinov3']
EXPERIMENTS = {
    # Prima serie
    'F01_conservative': (0.8, 0.1, 0, 0.1),
    'F02_p1': (0.8, 0.2, 0, 0),
    'F03_balanced': (0.7, 0.2, 0, 0.1),
    'F04_all': (0.6, 0.25, 0.05, 0.1),
    'F05_uniform': (0.25, 0.25, 0.25, 0.25),

    # Seconda serie
    'F01_v2': (0.9, 0.1, 0, 0),
    'F02_v2': (0.7, 0.3, 0, 0),
    'F03_v2': (0.6, 0.4, 0, 0),
}

def main():
    ref = pd.read_csv(INPUTS / 'sample_submission.csv')
    assert len(ref) == 14736 and ref.id.is_unique
    members = []
    for name in NAMES:
        folder = INPUTS / name
        p = np.load(folder / 'test_probabilities.npy', allow_pickle=False)
        s = pd.read_csv(folder / 'submission.csv')
        assert p.shape == (len(ref), 10), name
        assert np.isfinite(p).all() and (p >= 0).all(), name
        assert np.allclose(p.sum(1), 1, atol=1e-5), name
        assert s.id.equals(ref.id), name
        assert np.array_equal(p.argmax(1), s.label.to_numpy()), name
        members.append(p)
    baseline = members[0].argmax(1)
    for name, weights in EXPERIMENTS.items():
        p = sum(w * m for w, m in zip(weights, members)) / sum(weights)
        labels = p.argmax(1)
        folder = BASE / 'submissions' / name
        folder.mkdir(parents=True, exist_ok=True)
        ref.assign(label=labels)[['id', 'label']].to_csv(folder / 'submission.csv', index=False)
        np.save(folder / 'test_probabilities.npy', p)
        print(f'{name}: {(labels != baseline).sum()} changes | confidence {p.max(1).mean():.4f}')

if __name__ == '__main__':
    main()
