#!/usr/bin/env python
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import torch

from sapl_audit.config import ExperimentConfig
from sapl_audit.evaluation import best_by_method, evaluate_correction, evaluate_detection, retrain_grid
from sapl_audit.features import load_or_make_features
from sapl_audit.linear import oof_probs
from sapl_audit.noise import inject_asymmetric_noise, make_noise_manifest
from sapl_audit.plotting import plot_full_cifar10_figures
from sapl_audit.scoring import build_scores
from sapl_audit.utils import save_json, set_seed


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--output", type=Path, default=Path("outputs/full_cifar10"))
    p.add_argument("--weights", type=Path, default=Path("data/weights/resnet18-f37072fd.pth"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--knn-chunk-size", type=int, default=512)
    p.add_argument("--no-retrain", action="store_true")
    return p.parse_args()


def main():
    args = get_args()
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = ExperimentConfig(
        data_dir=args.data,
        output_dir=args.output,
        weights_path=args.weights,
        seed=args.seed,
        knn_chunk_size=args.knn_chunk_size,
        run_retrain=not args.no_retrain,
    )
    set_seed(cfg.seed)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = cfg.output_dir / "cache"
    fig_dir = cfg.output_dir / "figures"
    save_json({**cfg.as_dict(), "device": device}, cfg.output_dir / "run_config_full_cifar10.json")

    print("SAPL full CIFAR-10")
    print("device:", device)
    print("output:", cfg.output_dir.resolve())
    print("downloads: off")

    X_train, y_clean, train_idx, X_test, y_test, _ = load_or_make_features(
        cfg.data_dir, cache_dir, cfg.weights_path, device, cfg.feature_batch_size, cfg.num_workers
    )
    if len(y_clean) != 50000 or len(y_test) != 10000:
        raise RuntimeError(f"CIFAR-10 size mismatch: {len(y_clean)} train, {len(y_test)} test")

    y_noisy, wrong, _ = inject_asymmetric_noise(y_clean, cfg.noise_rate, cfg.seed)
    make_noise_manifest(y_clean, y_noisy, wrong, train_idx).to_csv(cfg.output_dir / "noise_manifest_full_cifar10.csv", index=False)
    print(f"noise rate: {wrong.mean():.4f}")

    probs = oof_probs(X_train, y_noisy, cfg, device, cache_path=cache_dir / f"oof_probs_seed{cfg.seed}.npy")
    scores_path = cfg.output_dir / "all_candidates_with_scores_full_cifar10.csv"
    if scores_path.exists():
        df = pd.read_csv(scores_path)
    else:
        df = build_scores(X_train, y_clean, y_noisy, probs, cfg)
        df.to_csv(scores_path, index=False)

    det = evaluate_detection(df, cfg.detection_ks)
    det.to_csv(cfg.output_dir / "summary_detection_metrics_full_cifar10.csv", index=False)
    corr = evaluate_correction(df, cfg.topm_list)
    corr.to_csv(cfg.output_dir / "summary_correction_quality_all_topm_full_cifar10.csv", index=False)
    best_corr = best_by_method(corr, "label_accuracy_after_correction")
    best_corr.to_csv(cfg.output_dir / "best_correction_quality_by_method_full_cifar10.csv", index=False)

    if cfg.run_retrain:
        rt = retrain_grid(df, X_train, y_noisy, X_test, y_test, cfg, device)
        rt.to_csv(cfg.output_dir / "summary_linear_retrain_all_topm_full_cifar10.csv", index=False)
        tmp = rt[~rt["method"].isin(["Noisy_Labels", "Oracle_Clean_Labels_Reference"])]
        best_rt = best_by_method(tmp, "test_accuracy")
        best_rt.to_csv(cfg.output_dir / "best_linear_retrain_by_method_full_cifar10.csv", index=False)
    else:
        rt, best_rt = pd.DataFrame(), pd.DataFrame()

    plot_full_cifar10_figures(det, corr, rt, best_corr, best_rt, fig_dir)
    report = {
        "noise_rate": float(wrong.mean()),
        "train_size": int(len(y_clean)),
        "test_size": int(len(y_test)),
        "best_auprc": det.sort_values("AUPRC", ascending=False).head(3).to_dict(orient="records"),
        "best_correction": best_corr.sort_values("label_accuracy_after_correction", ascending=False).head(3).to_dict(orient="records"),
    }
    if len(best_rt):
        report["best_retrain"] = best_rt.sort_values("test_accuracy", ascending=False).head(3).to_dict(orient="records")
    save_json(report, cfg.output_dir / "brief_report_full_cifar10.json")
    print(f"done in {(time.time() - t0) / 3600:.2f} h")


if __name__ == "__main__":
    import multiprocessing as mp
    mp.freeze_support()
    main()
