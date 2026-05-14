import numpy as np
import pandas as pd
from tqdm import tqdm

from .config import CLASSES


def rank01(x):
    return pd.Series(x).rank(method="average", pct=True).to_numpy(dtype=np.float32)


def robust_prototypes(X, y, keep_ratio=0.70):
    dim = X.shape[1]
    ctr = np.zeros((10, dim), dtype=np.float32)
    for c in range(10):
        idx = np.where(y == c)[0]
        if len(idx):
            ctr[c] = X[idx].mean(axis=0)
    ctr /= np.linalg.norm(ctr, axis=1, keepdims=True) + 1e-12

    out = np.zeros_like(ctr)
    for c in range(10):
        idx = np.where(y == c)[0]
        if len(idx) == 0:
            out[c] = ctr[c]
            continue
        sims = X[idx] @ ctr[c]
        keep_n = min(len(idx), max(5, int(round(keep_ratio * len(idx)))))
        out[c] = X[idx[np.argsort(-sims)[:keep_n]]].mean(axis=0)
    out /= np.linalg.norm(out, axis=1, keepdims=True) + 1e-12
    return out.astype(np.float32)


def knn_votes(Z, y, k, chunk_size, name):
    # Exact cosine KNN, chunked to keep memory manageable on a laptop.
    Z = Z.astype(np.float32)
    Z /= np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12
    n = len(y)
    kk = min(k, n - 1)
    major = np.zeros(n, dtype=int)
    maj_sup = np.zeros(n, dtype=np.float32)
    own_sup = np.zeros(n, dtype=np.float32)
    ZT = Z.T.copy()

    for start in tqdm(range(0, n, chunk_size), desc=name):
        end = min(start + chunk_size, n)
        sim = Z[start:end] @ ZT
        sim[np.arange(end - start), np.arange(start, end)] = -1e9
        neigh = np.argpartition(-sim, kth=kk - 1, axis=1)[:, :kk]
        for r in range(end - start):
            i = start + r
            counts = np.bincount(y[neigh[r]], minlength=10)
            m = int(np.argmax(counts))
            major[i] = m
            maj_sup[i] = counts[m] / float(kk)
            own_sup[i] = counts[int(y[i])] / float(kk)
    return major, maj_sup, own_sup


def cleanlab_score(y, probs):
    try:
        from cleanlab.rank import get_label_quality_scores
        q = get_label_quality_scores(labels=y, pred_probs=probs, method="normalized_margin")
        return 1.0 - np.asarray(q, dtype=np.float32), "cleanlab"
    except Exception as e:
        p = probs[np.arange(len(y)), y]
        tmp = probs.copy()
        tmp[np.arange(len(y)), y] = -1.0
        return np.maximum(0.0, tmp.max(axis=1) - p).astype(np.float32), f"fallback: {str(e)[:120]}"


def build_scores(X, y_clean, y_noisy, probs, cfg):
    n = len(y_noisy)
    p_y = probs[np.arange(n), y_noisy]
    lr_pred = probs.argmax(axis=1)
    loss = -np.log(p_y + 1e-12)

    other = probs.copy()
    other[np.arange(n), y_noisy] = -1.0
    margin = np.maximum(0.0, other.max(axis=1) - p_y)

    print("prototype scores")
    proto = robust_prototypes(X, y_noisy, cfg.trim_ratio)
    psim = X @ proto.T
    proto_pred = psim.argmax(axis=1)
    p0 = psim[np.arange(n), y_noisy]
    psim[np.arange(n), y_noisy] = -999.0
    proto_margin = np.maximum(0.0, psim.max(axis=1) - p0)

    print("feature KNN")
    knn_major, knn_sup, own_sup = knn_votes(X, y_noisy, cfg.knn_k, cfg.knn_chunk_size, "knn-feature")
    knn_conflict = 1.0 - own_sup

    print("logit KNN")
    z = np.log(probs + 1e-8).astype(np.float32)
    dknn_major, dknn_sup, dknn_own = knn_votes(z, y_noisy, cfg.knn_k, cfg.knn_chunk_size, "knn-logit")
    dknn_conflict = 1.0 - dknn_own

    cl_score, cl_status = cleanlab_score(y_noisy, probs)
    print("cleanlab:", cl_status)

    r_self = rank01(1.0 - p_y)
    r_margin = rank01(margin)
    r_proto = rank01(proto_margin)
    r_knn = rank01(knn_conflict)

    lp = ((lr_pred == proto_pred) & (lr_pred != y_noisy)).astype(np.float32)
    lk = ((lr_pred == knn_major) & (lr_pred != y_noisy)).astype(np.float32)
    pk = ((proto_pred == knn_major) & (proto_pred != y_noisy)).astype(np.float32)
    all3 = ((lr_pred == proto_pred) & (proto_pred == knn_major) & (lr_pred != y_noisy)).astype(np.float32)

    sapl_plus = 0.55*r_margin + 0.18*r_self + 0.17*r_proto + 0.05*r_knn + 0.04*lp + 0.03*lk + 0.04*pk + 0.12*all3
    sapl_guard = 0.78*r_margin + 0.10*r_proto + 0.04*r_knn + 0.08*all3 + 0.04*lp
    sapl_final = 0.52*r_margin + 0.14*r_self + 0.22*r_proto + 0.04*r_knn + 0.06*lp + 0.03*pk + 0.12*all3

    sapl_label = lr_pred.copy()
    sapl_label[pk == 1] = proto_pred[pk == 1]
    sapl_label[all3 == 1] = lr_pred[all3 == 1]

    df = pd.DataFrame({
        "sample_index": np.arange(n),
        "clean_label": y_clean.astype(int),
        "noisy_label": y_noisy.astype(int),
        "is_mislabeled": (y_clean != y_noisy).astype(int),
        "p_noisy_label": p_y,
        "lr_pred": lr_pred,
        "lr_pred_conf": probs.max(axis=1),
        "proto_pred": proto_pred,
        "proto_margin": proto_margin,
        "knn_major_label": knn_major,
        "knn_major_support": knn_sup,
        "knn_orig_support": own_sup,
        "deepknn_major_label": dknn_major,
        "deepknn_major_support": dknn_sup,
        "deepknn_orig_support": dknn_own,
        "cleanlab_status": cl_status,
        "score_SelfConfidence": 1.0 - p_y,
        "score_LossRanking": loss,
        "score_FeatureMargin": margin,
        "score_Cleanlab_CL": cl_score,
        "score_KNN_Semantic": knn_conflict,
        "score_DeepKNN_Logit": dknn_conflict,
        "score_RobustPrototype": proto_margin,
        "score_SAPL_Plus_Ours": sapl_plus,
        "score_SAPL_Guard_Ours": sapl_guard,
        "score_SAPL_Final_Ours": sapl_final,
        "suggest_SelfConfidence": lr_pred,
        "suggest_LossRanking": lr_pred,
        "suggest_FeatureMargin": lr_pred,
        "suggest_Cleanlab_CL": lr_pred,
        "suggest_KNN_Semantic": knn_major,
        "suggest_DeepKNN_Logit": dknn_major,
        "suggest_RobustPrototype": proto_pred,
        "suggest_SAPL_Plus_Ours": sapl_label,
        "suggest_SAPL_Guard_Ours": sapl_label,
        "suggest_SAPL_Final_Ours": sapl_label,
        "flag_lr_proto_agree": lp.astype(int),
        "flag_lr_knn_agree": lk.astype(int),
        "flag_proto_knn_agree": pk.astype(int),
        "flag_strong_consensus": all3.astype(int),
    })
    for col in ["clean_label", "noisy_label", "lr_pred", "proto_pred", "knn_major_label", "deepknn_major_label"]:
        df[col + "_name"] = [CLASSES[int(v)] for v in df[col]]
    return df
