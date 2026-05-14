import json
import random
from pathlib import Path

import numpy as np
import torch


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def need_file(path, text):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{text}\nmissing: {path}")


def need_dir(path, text):
    path = Path(path)
    if not path.is_dir():
        raise FileNotFoundError(f"{text}\nmissing: {path}")
