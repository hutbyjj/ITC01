#!/usr/bin/env python
import argparse
import importlib
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--weights", type=Path, default=Path("data/weights/resnet18-f37072fd.pth"))
    args = p.parse_args()

    for name in ["numpy", "pandas", "torch", "torchvision", "matplotlib", "tqdm"]:
        try:
            mod = importlib.import_module(name)
            print("ok", name, getattr(mod, "__version__", ""))
        except Exception as e:
            print("missing", name, e)
    print("cifar10:", (args.data / "cifar-10-batches-py").exists())
    print("resnet18:", args.weights.exists())
    print("cifar10n:", (args.data / "cifar10n" / "CIFAR-10_human.pt").exists())


if __name__ == "__main__":
    main()
