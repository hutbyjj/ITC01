import numpy as np
import pandas as pd

from .config import CLASSES

ASYM = {
    0: 8, 8: 0,
    1: 9, 9: 1,
    3: 5, 5: 3,
    4: 7, 7: 4,
    2: 0,
    6: 4,
}


def inject_asymmetric_noise(y, rate, seed):
    rng = np.random.RandomState(seed)
    clean = np.asarray(y, dtype=int)
    noisy = clean.copy()
    n = int(round(rate * len(clean)))
    picked = rng.choice(len(clean), size=n, replace=False)
    for i in picked:
        noisy[i] = ASYM[int(clean[i])]
    wrong = (noisy != clean).astype(int)
    return noisy.astype(int), wrong, picked.astype(int)


def make_noise_manifest(clean, noisy, wrong, original_idx):
    return pd.DataFrame({
        "sample_index": np.arange(len(clean)),
        "original_cifar_index": original_idx,
        "clean_label_id": np.asarray(clean, dtype=int),
        "clean_label": [CLASSES[int(x)] for x in clean],
        "noisy_label_id": np.asarray(noisy, dtype=int),
        "noisy_label": [CLASSES[int(x)] for x in noisy],
        "is_mislabeled": np.asarray(wrong, dtype=int),
    })
