#!/usr/bin/env python
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from sapl_audit.plotting import plot_full_cifar10_figures


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--result-dir", type=Path, default=Path("outputs/full_cifar10"))
    args = p.parse_args()
    base = args.result_dir
    det = pd.read_csv(base / "summary_detection_metrics_full_cifar10.csv")
    corr = pd.read_csv(base / "summary_correction_quality_all_topm_full_cifar10.csv")
    best_corr = pd.read_csv(base / "best_correction_quality_by_method_full_cifar10.csv")
    rt_path = base / "summary_linear_retrain_all_topm_full_cifar10.csv"
    brt_path = base / "best_linear_retrain_by_method_full_cifar10.csv"
    rt = pd.read_csv(rt_path) if rt_path.exists() else pd.DataFrame()
    brt = pd.read_csv(brt_path) if brt_path.exists() else pd.DataFrame()
    plot_full_cifar10_figures(det, corr, rt, best_corr, brt, base / "figures")
    print("saved figures to", base / "figures")


if __name__ == "__main__":
    main()
