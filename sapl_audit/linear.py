import numpy as np
import torch
import torch.nn as nn

from .utils import set_seed


class LinearHead(nn.Module):
    def __init__(self, dim, n_classes=10):
        super().__init__()
        self.fc = nn.Linear(dim, n_classes)

    def forward(self, x):
        return self.fc(x)


def train_head(X, y, seed, device, epochs, lr, weight_decay, batch_size):
    set_seed(seed)
    X_t = torch.tensor(X, dtype=torch.float32, device=device)
    y_t = torch.tensor(y, dtype=torch.long, device=device)
    model = LinearHead(X.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.CrossEntropyLoss()
    n = len(y)
    batch_size = min(batch_size, n)

    model.train()
    for _ in range(epochs):
        order = torch.randperm(n, device=device)
        for s in range(0, n, batch_size):
            idx = order[s:s + batch_size]
            loss = loss_fn(model(X_t[idx]), y_t[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model


@torch.no_grad()
def predict_proba(model, X, device, batch_size=8192):
    model.eval()
    out = []
    for s in range(0, len(X), batch_size):
        xb = torch.tensor(X[s:s + batch_size], dtype=torch.float32, device=device)
        out.append(torch.softmax(model(xb), dim=1).cpu().numpy().astype(np.float32))
    return np.concatenate(out, axis=0)


def stratified_folds(y, n_folds, seed):
    rng = np.random.RandomState(seed)
    y = np.asarray(y, dtype=int)
    folds = [[] for _ in range(n_folds)]
    for c in range(10):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        for fold_id, part in enumerate(np.array_split(idx, n_folds)):
            folds[fold_id] += part.tolist()
    return [np.asarray(sorted(f), dtype=int) for f in folds]


def oof_probs(X, y, cfg, device, cache_path=None):
    if cache_path is not None and cache_path.exists():
        return np.load(cache_path).astype(np.float32)

    probs = np.zeros((len(y), 10), dtype=np.float32)
    all_idx = np.arange(len(y))
    for fold_id, val_idx in enumerate(stratified_folds(y, cfg.cv_folds, cfg.seed)):
        train_idx = np.setdiff1d(all_idx, val_idx, assume_unique=True)
        print(f"fold {fold_id + 1}/{cfg.cv_folds}: train={len(train_idx)}, val={len(val_idx)}")
        model = train_head(
            X[train_idx], y[train_idx], cfg.seed + 100 + fold_id, device,
            cfg.linear_epochs, cfg.linear_lr, cfg.weight_decay, cfg.linear_batch_size,
        )
        probs[val_idx] = predict_proba(model, X[val_idx], device)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, probs)
    return probs


def train_eval(X_train, y_train, X_test, y_test, cfg, device, seed, epochs):
    model = train_head(
        X_train, y_train, seed, device, epochs,
        cfg.linear_lr, cfg.weight_decay, cfg.linear_batch_size,
    )
    probs = predict_proba(model, X_test, device)
    acc = float((probs.argmax(axis=1) == y_test).mean())
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return acc
