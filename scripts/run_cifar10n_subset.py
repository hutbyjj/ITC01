#!/usr/bin/env python
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch.utils.data import Subset

from sapl_audit.config import ExperimentConfig
from sapl_audit.datasets import balanced_subset, load_cifar10, load_cifar10n_labels
from sapl_audit.evaluation import best_by_method, evaluate_correction, evaluate_detection
from sapl_audit.features import extract_features, resnet18_features
from sapl_audit.linear import oof_probs
from sapl_audit.noise import make_noise_manifest
from sapl_audit.scoring import build_scores
from sapl_audit.utils import save_json, set_seed


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--output", type=Path, default=Path("outputs/cifar10n_subset"))
    p.add_argument("--weights", type=Path, default=Path("data/weights/resnet18-f37072fd.pth"))
    p.add_argument("--train-size", type=int, default=3000)
    p.add_argument("--test-size", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--label-key", default="aggre_label")
    return p.parse_args()


def main():
    args = get_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = ExperimentConfig(data_dir=args.data, output_dir=args.output, weights_path=args.weights, seed=args.seed)
    cfg.topm_list = [100]
    cfg.detection_ks = [50, 100, 200, 500]
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = cfg.output_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    set_seed(cfg.seed)

    print("SAPL CIFAR-10N subset")
    labels_n, used_key = load_cifar10n_labels(cfg.data_dir, args.label_key)
    model, transform = resnet18_features(cfg.weights_path, device)
    train_full, test_full = load_cifar10(cfg.data_dir, transform)
    clean_full = np.asarray(train_full.targets, dtype=int)
    test_labels = np.asarray(test_full.targets, dtype=int)

    train_idx = balanced_subset(clean_full, args.train_size, cfg.seed + 777)
    test_idx = balanced_subset(test_labels, args.test_size, cfg.seed + 1777)
    X_train, y_clean, _ = extract_features(Subset(train_full, train_idx.tolist()), model, device, cfg.feature_batch_size, cfg.num_workers, "cifar10n train")
    X_test, y_test, _ = extract_features(Subset(test_full, test_idx.tolist()), model, device, cfg.feature_batch_size, cfg.num_workers, "cifar10n test")
    y_noisy = np.asarray(labels_n[train_idx], dtype=int)
    wrong = (y_noisy != y_clean).astype(int)
    make_noise_manifest(y_clean, y_noisy, wrong, train_idx).to_csv(cfg.output_dir / "noise_manifest_cifar10n.csv", index=False)

    probs = oof_probs(X_train, y_noisy, cfg, device, cache_path=cache_dir / f"oof_probs_cifar10n_seed{cfg.seed}.npy")
    df = build_scores(X_train, y_clean, y_noisy, probs, cfg)
    df.to_csv(cfg.output_dir / "all_candidates_with_scores_cifar10n.csv", index=False)

    det = evaluate_detection(df, cfg.detection_ks)
    det.to_csv(cfg.output_dir / "summary_detection_metrics_cifar10n.csv", index=False)
    corr = evaluate_correction(df, cfg.topm_list)
    corr.to_csv(cfg.output_dir / "summary_correction_quality_all_topm_cifar10n.csv", index=False)
    best = best_by_method(corr, "label_accuracy_after_correction")
    best.to_csv(cfg.output_dir / "best_correction_quality_by_method_cifar10n.csv", index=False)
    save_json({"label_key": used_key, "noise_rate": float(wrong.mean()), "train_size": len(y_clean), "test_size": len(y_test)}, cfg.output_dir / "run_config_cifar10n.json")
    print("done:", cfg.output_dir.resolve())


if __name__ == "__main__":
    import multiprocessing as mp
    mp.freeze_support()
    main()
