import numpy as np
import pandas as pd

from .config import METHODS
from .linear import train_eval


def roc_auc(y, score):
    y = np.asarray(y, dtype=int)
    pos = y == 1
    neg = y == 0
    n_pos, n_neg = int(pos.sum()), int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = pd.Series(score).rank(method="average").to_numpy()
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def avg_precision(y, score):
    order = np.argsort(-score)
    y = np.asarray(y, dtype=int)[order]
    total = y.sum()
    if total == 0:
        return float("nan")
    prec = np.cumsum(y) / (np.arange(len(y)) + 1)
    return float((prec * y).sum() / total)


def detection_one(y_issue, score, ks):
    order = np.argsort(-score)
    out = {}
    for k in ks:
        kk = min(k, len(order))
        out[f"P@{k}"] = float(y_issue[order[:kk]].mean())
    out["AUROC"] = roc_auc(y_issue, score)
    out["AUPRC"] = avg_precision(y_issue, score)
    return out


def columns_for(method):
    return f"score_{method}", f"suggest_{method}"


def evaluate_detection(df, ks):
    y_issue = df["is_mislabeled"].to_numpy()
    rows = []
    for m in METHODS:
        row = detection_one(y_issue, df[f"score_{m}"].to_numpy(), ks)
        row["method"] = m
        rows.append(row)
    return pd.DataFrame(rows)[["method"] + [f"P@{k}" for k in ks] + ["AUROC", "AUPRC"]]


def evaluate_correction(df, topm_list):
    clean = df["clean_label"].to_numpy()
    noisy = df["noisy_label"].to_numpy()
    issue = df["is_mislabeled"].to_numpy().astype(bool)
    base = float((noisy == clean).mean())
    rows = []
    for top_m in topm_list:
        for m in METHODS:
            score_col, lab_col = columns_for(m)
            score = df[score_col].to_numpy()
            suggest = df[lab_col].to_numpy().astype(int)
            sel = np.argsort(-score)[:min(top_m, len(score))]
            new_y = noisy.copy()
            new_y[sel] = suggest[sel]
            rows.append({
                "top_m": int(len(sel)),
                "method": m,
                "baseline_noisy_label_accuracy": base,
                "selected_true_mislabeled_rate": float(issue[sel].mean()),
                "suggested_label_accuracy_on_selected": float((suggest[sel] == clean[sel]).mean()),
                "wrongly_changed_clean_rate": float(((~issue[sel]) & (suggest[sel] != clean[sel])).mean()),
                "label_accuracy_after_correction": float((new_y == clean).mean()),
                "label_accuracy_gain": float((new_y == clean).mean() - base),
            })
    return pd.DataFrame(rows)


def best_by_method(df, metric):
    return df.sort_values(metric, ascending=False).groupby("method", as_index=False).head(1).reset_index(drop=True)


def retrain_grid(df, X_train, y_noisy, X_test, y_test, cfg, device):
    rows = []
    base = train_eval(X_train, y_noisy, X_test, y_test, cfg, device, cfg.seed + 9000, cfg.retrain_epochs)
    clean_ref = train_eval(X_train, df["clean_label"].to_numpy(), X_test, y_test, cfg, device, cfg.seed + 9001, cfg.retrain_epochs)
    rows.append({"top_m": 0, "method": "Noisy_Labels", "test_accuracy": base})
    rows.append({"top_m": 0, "method": "Oracle_Clean_Labels_Reference", "test_accuracy": clean_ref})

    y0 = y_noisy.astype(int)
    for top_m in cfg.topm_list:
        for m in METHODS:
            score_col, lab_col = columns_for(m)
            sel = np.argsort(-df[score_col].to_numpy())[:min(top_m, len(df))]
            y = y0.copy()
            y[sel] = df[lab_col].to_numpy().astype(int)[sel]
            print(f"retrain {m} top_m={top_m}")
            acc = train_eval(
                X_train, y, X_test, y_test, cfg, device,
                cfg.seed + 10000 + int(top_m) + METHODS.index(m), cfg.retrain_epochs,
            )
            rows.append({"top_m": int(len(sel)), "method": m + "_Corrected", "test_accuracy": acc})
    return pd.DataFrame(rows)
