# SAPL

Code for the SAPL label-auditing experiments in the paper.

The scripts do not download data or model weights. Put the files under `data/` first.

```text
data/
  cifar-10-batches-py/
  weights/resnet18-f37072fd.pth
  cifar10n/CIFAR-10_human.pt   # only for the CIFAR-10N run
```

Install:

```bash
pip install -r requirements.txt
```

Quick check:

```bash
python scripts/check_env.py
```

Full CIFAR-10 experiment:

```bash
python scripts/run_full_cifar10.py --data data --weights data/weights/resnet18-f37072fd.pth --output outputs/full_cifar10
```

Use a smaller KNN chunk if memory is tight:

```bash
python scripts/run_full_cifar10.py --knn-chunk-size 256
```

CIFAR-10N subset experiment:

```bash
python scripts/run_cifar10n_subset.py --data data --weights data/weights/resnet18-f37072fd.pth --output outputs/cifar10n_subset
```

Regenerate figures from existing CSV files:

```bash
python scripts/plot_from_results.py --result-dir outputs/full_cifar10
```

Main outputs are saved as CSV files under `outputs/`.
