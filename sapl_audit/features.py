from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import models
from tqdm import tqdm

from .datasets import IndexedDataset, load_cifar10
from .utils import need_file


def resnet18_features(weights_path, device):
    weights_path = Path(weights_path)
    need_file(weights_path, "ResNet18 state dict is missing.")
    weights = models.ResNet18_Weights.IMAGENET1K_V1
    model = models.resnet18(weights=None)
    state = torch.load(weights_path, map_location="cpu")
    model.load_state_dict(state)
    model.fc = torch.nn.Identity()
    model.to(device).eval()
    return model, weights.transforms()


@torch.no_grad()
def extract_features(ds, model, device, batch_size, num_workers, desc):
    loader = DataLoader(
        IndexedDataset(ds),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device == "cuda"),
    )
    xs, ys, ids = [], [], []
    for img, y, idx in tqdm(loader, desc=desc):
        feat = model(img.to(device, non_blocking=True)).detach().cpu().numpy().astype(np.float32)
        xs.append(feat)
        ys.append(y.numpy().astype(int))
        ids.append(idx.numpy().astype(int))
    X = np.concatenate(xs, axis=0).astype(np.float32)
    y = np.concatenate(ys, axis=0).astype(int)
    idx = np.concatenate(ids, axis=0).astype(int)
    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
    return X, y, idx


def load_or_make_features(data_dir, cache_dir, weights_path, device, batch_size, num_workers):
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    tr_cache = cache_dir / "cifar10_train_resnet18.npz"
    te_cache = cache_dir / "cifar10_test_resnet18.npz"
    if tr_cache.exists() and te_cache.exists():
        tr, te = np.load(tr_cache), np.load(te_cache)
        return (tr["X"].astype(np.float32), tr["y"].astype(int), tr["idx"].astype(int),
                te["X"].astype(np.float32), te["y"].astype(int), te["idx"].astype(int))

    model, transform = resnet18_features(weights_path, device)
    train_ds, test_ds = load_cifar10(data_dir, transform)
    Xtr, ytr, itr = extract_features(train_ds, model, device, batch_size, num_workers, "train features")
    Xte, yte, ite = extract_features(test_ds, model, device, batch_size, num_workers, "test features")
    np.savez(tr_cache, X=Xtr, y=ytr, idx=itr)
    np.savez(te_cache, X=Xte, y=yte, idx=ite)
    return Xtr, ytr, itr, Xte, yte, ite
