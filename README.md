![SurfaceTrace AI](docs/assets/surfacetrace-banner.svg)

<p align="center">
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat&amp;logo=python&amp;logoColor=white&amp;labelColor=555555" alt="Python 3.11+" height="20"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.4%2B-EE4C2C?style=flat&amp;logo=pytorch&amp;logoColor=white&amp;labelColor=555555" alt="PyTorch 2.4+" height="20"></a>
  <a href="https://pytorch.org/vision/stable/"><img src="https://img.shields.io/badge/torchvision-0.19%2B-EE4C2C?style=flat&amp;logo=pytorch&amp;logoColor=white&amp;labelColor=555555" alt="torchvision 0.19+" height="20"></a>
  <a href="https://numpy.org/"><img src="https://img.shields.io/badge/NumPy-1.26%2B-013243?style=flat&amp;logo=numpy&amp;logoColor=white&amp;labelColor=555555" alt="NumPy 1.26+" height="20"></a>
  <a href="https://scipy.org/"><img src="https://img.shields.io/badge/SciPy-1.11%2B-8CAAE6?style=flat&amp;logo=scipy&amp;logoColor=white&amp;labelColor=555555" alt="SciPy 1.11+" height="20"></a>
</p>

# Industrial Visual Inspection — KolektorSDD2

Surface-defect inspection for manufactured metal components: a PASS/FAIL decision plus a
pixel mask that localizes the defect, with every number traceable to a reproducible command.

## Surface Defect Inspection Workflow

![Original image → ground truth mask → defect overlay](docs/assets/inspection_workflow.svg)

An actual training sample and its ground truth annotation, not model predictions.

Rebuild the figure with `python scripts/visualize_workflow.py`.

**Status: M1 complete (dataset audit). M2.1–M2.2 complete — classification pipeline implemented and validated on CPU; awaiting approval for the first GPU training run. No model results yet.**

## What exists today

| item | value |
|---|---|
| Audited dataset | KolektorSDD2 (official split preserved) |
| Samples | 3,335 (2,331 train / 1,004 test), 356 defective |
| Audit findings | 0 corrupt files, 2 accidental duplicate files, no train/test leakage detected |
| Splits | fit 1,981 / val 350 / test 1,004 (validation carved from train only) |
| Unit tests | 50 passing (25 audit + 25 classification), synthetic fixtures only |
| Classification | M2 pipeline + configs A0–A4 ready; only the A0 majority floor has been computed |

Read [`reports/dataset-audit.md`](reports/dataset-audit.md) for the measured numbers and
[`reports/m2-progress.md`](reports/m2-progress.md) for the M2 status, proposed first GPU run and
estimated runtime.

## Dataset

[KolektorSDD2](https://www.vicos.si/Downloads/KolektorSDD2/) — images of metal components with
pixel-level surface-defect annotations.

* **License: CC BY-NC-SA 4.0** — non-commercial use, attribution and share-alike.
  This repository's *code* is Apache-2.0; the dataset is licensed separately.
* Please cite: Božič, Tabernik, Skočaj. *Mixed supervision for surface-defect detection:
  from weakly to fully supervised learning*. Computers in Industry 131 (2021).

Raw images, masks and the archive are **not** committed (`data/raw/` is gitignored). Machine-readable
metadata (manifest, split id-lists, summary, report) **is** committed so results can be verified
without redistributing the dataset.

## Quickstart

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate
pip install -e ".[dev]"

# 1. Put the official archive at data/KolektorSDD2.zip, then:
python scripts/extract_dataset.py

# 2. Inspect the structure without reading pixels
python scripts/audit_dataset.py --show-layout

# 3. Full audit: manifest + splits + figures + report
python scripts/audit_dataset.py

# 4. Tests (synthetic data only — they never touch data/raw)
python -m pytest

# 5. M2 classification (CPU; GPU runs go through modal_app.py — see reports/m2-progress.md)
python scripts/train_classifier.py --config configs/cls_a0_majority.yaml --run-dir runs/A0-majority-baseline
python scripts/train_classifier.py --config configs/cls_a2_resnet18.yaml --print-config
python scripts/visualize_batch.py --config configs/cls_a2_resnet18.yaml
```

If the dataset is missing, `audit_dataset.py` stops and prints exactly which file is required; it
never produces placeholder statistics.

## Repository layout

```text
ind-visual-inspect/
├── README.md
├── LICENSE
├── pyproject.toml
├── modal_app.py                  # Modal GPU training integration
├── configs/
│   ├── dataset.yaml              # Dataset paths, counts and split parameters
│   └── cls_*.yaml                # Classification experiments (A0–A4)
├── src/
│   └── indvis/
│       ├── __init__.py
│       ├── dataset.py            # Image/mask pairing and validation
│       ├── splits.py             # Stratified, group-aware splits
│       ├── audit.py              # Statistics, duplicates and leakage checks
│       ├── classification.py     # Preprocessing and train/val dataloaders
│       ├── models.py             # SmallCNN and binary ResNet-18
│       ├── metrics.py            # Metrics, thresholds and bootstrap
│       ├── train.py              # Training loop and run artifacts
│       └── config.py             # Configuration validation and fingerprint
├── data/
│   ├── raw/                      # Local dataset; gitignored
│   ├── manifests/                # Audited samples and summary
│   └── splits/                   # Train/val/test IDs and split metadata
├── docs/
│   ├── assets/
│   ├── project-spec.md
│   └── experiment-plan.md
├── reports/
│   ├── dataset-audit.md
│   ├── experiments/              # Archived run summaries
│   └── figures/                  # Audit and preprocessing figures
├── scripts/
│   ├── extract_dataset.py
│   ├── audit_dataset.py
│   ├── train_classifier.py
│   ├── visualize_batch.py
│   └── visualize_workflow.py
└── tests/                        # Unit tests using synthetic fixtures
```

## Reproducibility contract

* The official test split is frozen; it is only ever used for final reporting.
* Hyperparameters and decision thresholds are selected on the validation split.
* `data/splits/splits.json` records the seed, fraction, strategy and a SHA-256 of each id list.
* `data/manifests/dataset_manifest.jsonl` records per-sample geometry, label, defect area and file
  hashes, so later stages can prove they are looking at the audited bytes.

## Roadmap

| milestone | scope | status |
|---|---|---|
| M1 | setup, spec, dataset audit, splits | done |
| M2 | binary PASS/FAIL classification baselines | in progress — pipeline done, training awaiting approval |
| M3 | defect segmentation (localization) | planned |
| M4 | model optimization / export | planned |
| M5 | inference service | planned |
| M6 | final report and retrospective | planned |

See [`docs/experiment-plan.md`](docs/experiment-plan.md) for the experiment matrix and
[`docs/project-spec.md`](docs/project-spec.md) for objectives, metrics and success criteria.

## License

Code: Apache-2.0 (see `LICENSE`). Dataset: CC BY-NC-SA 4.0, © the KolektorSDD2 authors.
