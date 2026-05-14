from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.datasets import CIFAR10

from .utils import need_dir, need_file


class IndexedDataset(Dataset):
    def __init__(self, ds):
        self.ds = ds

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        x, y = self.ds[i]
        return x, int(y), int(i)


def load_cifar10(data_dir, transform):
    data_dir = Path(data_dir)
    need_dir(data_dir / "cifar-10-batches-py", "Put the CIFAR-10 python folder under data/ first.")
    train = CIFAR10(root=str(data_dir), train=True, transform=transform, download=False)
    test = CIFAR10(root=str(data_dir), train=False, transform=transform, download=False)
    return train, test


def load_cifar10n_labels(data_dir, key="aggre_label"):
    path = Path(data_dir) / "cifar10n" / "CIFAR-10_human.pt"
    need_file(path, "CIFAR-10N label file is not here.")
    try:
        obj = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        obj = torch.load(path, map_location="cpu")

    keys = [key, "aggre_label", "random_label1", "random_label2", "random_label3", "worse_label"]
    for k in keys:
        if isinstance(obj, dict) and k in obj:
            arr = np.asarray(obj[k], dtype=int)
            if len(arr) == 50000:
                return arr, k
    if isinstance(obj, dict):
        for k, v in obj.items():
            try:
                arr = np.asarray(v, dtype=int)
            except Exception:
                continue
            if len(arr) == 50000:
                return arr, str(k)
    raise ValueError(f"No length-50000 label array found in {path}")


def balanced_subset(labels, size, seed, n_classes=10):
    labels = np.asarray(labels, dtype=int)
    if size >= len(labels):
        return np.arange(len(labels), dtype=int)
    rng = np.random.RandomState(seed)
    per_class = max(1, size // n_classes)
    out = []
    for c in range(n_classes):
        idx = np.where(labels == c)[0]
        rng.shuffle(idx)
        out += idx[:per_class].tolist()
    if len(out) < size:
        rest = np.setdiff1d(np.arange(len(labels)), np.asarray(out, dtype=int))
        rng.shuffle(rest)
        out += rest[: size - len(out)].tolist()
    out = np.asarray(out[:size], dtype=int)
    rng.shuffle(out)
    return out
