from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .config import METHODS, short_name


def _save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _clean(ax):
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_full_cifar10_figures(det, corr, retrain, best_corr, best_retrain, fig_dir):
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    metrics = [c for c in det.columns if c != "method"]
    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    axes = axes.ravel()
    for ax, metric in zip(axes, metrics):
        d = det.sort_values(metric, ascending=False)
        ax.bar([short_name(m) for m in d["method"]], d[metric])
        ax.set_title(metric)
        ax.tick_params(axis="x", labelrotation=45)
        _clean(ax)
    for ax in axes[len(metrics):]:
        ax.axis("off")
    fig.suptitle("Full CIFAR-10 detection metrics", y=1.02)
    fig.tight_layout()
    _save(fig, fig_dir / "fig_full_01_detection_metrics.png")

    p_cols = [c for c in det.columns if c.startswith("P@")]
    x = [int(c.split("@")[1]) for c in p_cols]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for _, row in det.iterrows():
        ax.plot(x, [row[c] for c in p_cols], marker="o", label=short_name(row["method"]))
    ax.set_xlabel("K")
    ax.set_ylabel("Precision@K")
    ax.legend(ncol=2, fontsize=8)
    _clean(ax)
    fig.tight_layout()
    _save(fig, fig_dir / "fig_full_02_precision_at_k_curves.png")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for m in METHODS:
        g = corr[corr["method"] == m].sort_values("top_m")
        ax.plot(g["top_m"], g["label_accuracy_after_correction"], marker="o", label=short_name(m))
    ax.set_xlabel("Top-M corrected samples")
    ax.set_ylabel("Label accuracy after correction")
    ax.legend(ncol=2, fontsize=8)
    _clean(ax)
    fig.tight_layout()
    _save(fig, fig_dir / "fig_full_03_label_accuracy_vs_topm.png")

    if len(retrain):
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for m in METHODS:
            g = retrain[retrain["method"] == m + "_Corrected"].sort_values("top_m")
            if len(g):
                ax.plot(g["top_m"], g["test_accuracy"], marker="o", label=short_name(m))
        for base in ["Noisy_Labels", "Oracle_Clean_Labels_Reference"]:
            g = retrain[retrain["method"] == base]
            if len(g):
                ax.axhline(g["test_accuracy"].iloc[0], linestyle="--", label=short_name(base))
        ax.set_xlabel("Top-M corrected samples")
        ax.set_ylabel("Test accuracy after retraining")
        ax.legend(ncol=2, fontsize=8)
        _clean(ax)
        fig.tight_layout()
        _save(fig, fig_dir / "fig_full_04_retrain_accuracy_vs_topm.png")

    if len(best_retrain):
        chosen = ["FeatureMargin", "Cleanlab_CL", "SAPL_Plus_Ours", "SAPL_Guard_Ours", "SAPL_Final_Ours"]
        labels = [short_name(m) for m in chosen]
        vals = [
            [float(det.loc[det.method == m, "AUPRC"].iloc[0]) for m in chosen],
            [float(best_corr.loc[best_corr.method == m, "label_accuracy_after_correction"].iloc[0]) for m in chosen],
            [float(best_retrain.loc[best_retrain.method == m + "_Corrected", "test_accuracy"].iloc[0]) for m in chosen],
        ]
        fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6))
        for ax, v, title in zip(axes, vals, ["AUPRC", "Best label accuracy", "Best retrain accuracy"]):
            ax.bar(labels, v)
            ax.set_title(title)
            ax.tick_params(axis="x", labelrotation=45)
            _clean(ax)
        fig.tight_layout()
        _save(fig, fig_dir / "fig_full_05_best_summary.png")
