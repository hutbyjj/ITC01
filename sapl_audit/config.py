from dataclasses import dataclass, field
from pathlib import Path

CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]

METHODS = [
    "SelfConfidence",
    "LossRanking",
    "FeatureMargin",
    "Cleanlab_CL",
    "KNN_Semantic",
    "DeepKNN_Logit",
    "RobustPrototype",
    "SAPL_Plus_Ours",
    "SAPL_Guard_Ours",
    "SAPL_Final_Ours",
]

ALIASES = {
    "SelfConfidence": "SC",
    "LossRanking": "Loss",
    "FeatureMargin": "FM",
    "Cleanlab_CL": "CL",
    "KNN_Semantic": "KNN",
    "DeepKNN_Logit": "DKNN",
    "RobustPrototype": "RP",
    "SAPL_Plus_Ours": "SAPL+",
    "SAPL_Guard_Ours": "SAPL-G",
    "SAPL_Final_Ours": "SAPL-F",
    "Noisy_Labels": "Noisy",
    "Oracle_Clean_Labels_Reference": "Oracle",
}


def short_name(name):
    base = str(name).replace("_Corrected", "")
    return ALIASES.get(base, str(name))


@dataclass
class ExperimentConfig:
    data_dir: Path = Path("data")
    output_dir: Path = Path("outputs/full_cifar10")
    weights_path: Path = Path("data/weights/resnet18-f37072fd.pth")

    seed: int = 42
    noise_rate: float = 0.20
    train_size: int = 50000
    test_size: int = 10000

    cv_folds: int = 5
    feature_batch_size: int = 128
    num_workers: int = 0
    linear_epochs: int = 35
    retrain_epochs: int = 25
    linear_lr: float = 0.03
    weight_decay: float = 1e-4
    linear_batch_size: int = 2048

    knn_k: int = 20
    knn_chunk_size: int = 512
    trim_ratio: float = 0.70
    topm_list: list[int] = field(default_factory=lambda: [1000, 3000, 5000, 8000, 10000, 12000])
    detection_ks: list[int] = field(default_factory=lambda: [100, 500, 1000, 5000, 10000])
    run_retrain: bool = True

    def as_dict(self):
        d = self.__dict__.copy()
        for k, v in list(d.items()):
            if isinstance(v, Path):
                d[k] = str(v)
        return d
