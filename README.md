![SurfaceTrace AI](reports/figures/surfacetrace-banner.svg)

# Industrial Visual Inspection — KolektorSDD2

Surface-defect inspection for manufactured metal components: a PASS/FAIL decision plus a
pixel mask that localizes the defect, with every number traceable to a reproducible command.

## Quy trình kiểm tra lỗi bề mặt

![Quy trình SurfaceTrace AI: ảnh gốc, mask chuẩn và ảnh chồng vùng lỗi; hai nhánh phân loại và phân vùng](reports/figures/inspection_workflow.png)

Ảnh minh họa dùng dữ liệu train thật: **ảnh gốc → mask chuẩn → chồng vùng lỗi**.
Mask trong hình là ground truth của KolektorSDD2. Nhánh phân loại PASS/FAIL đã có code M2;
nhánh phân vùng tạo mask dự đoán nằm trong kế hoạch M3.

Xem [phân tích dự án và ý nghĩa tên SurfaceTrace AI](docs/repository-analysis-and-naming.md).
Tạo lại hình bằng `python scripts/visualize_workflow.py`.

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

```
configs/dataset.yaml        paths, expected counts, split parameters
src/indvis/dataset.py       discovery, pairing, per-sample validation
src/indvis/splits.py        stratified / group-aware validation split + manifests
src/indvis/audit.py         statistics, duplicate & leakage checks, figures, report
scripts/extract_dataset.py  archive -> data/raw (zip-slip guarded)
scripts/audit_dataset.py    the audit entry point
tests/                      synthetic-fixture unit tests
docs/project-spec.md        product problem, objectives, architecture, metrics, criteria
docs/experiment-plan.md     experiment matrix for classification and segmentation
data/manifests/             per-sample manifest (JSONL) + summary (JSON)
data/splits/                train/val/test id lists + splits.json
reports/dataset-audit.md    generated audit report
configs/cls_*.yaml          M2 classification experiment configs (A0–A4)
src/indvis/classification.py  dataset, preprocessing, dataloaders (test split refused)
src/indvis/models.py        SmallCNN, ResNet-18 binary head
src/indvis/metrics.py       AP, ROC-AUC, confusion, threshold policies, bootstrap
src/indvis/train.py         training/validation loop and run artefacts
src/indvis/config.py        config loading, validation, fingerprint
scripts/train_classifier.py local training CLI
scripts/visualize_batch.py  preprocessed batch figure
modal_app.py                Modal GPU integration (not yet executed remotely)
reports/m2-progress.md      M2 status, evidence, proposed GPU run
reports/experiments/        archived run summaries (JSON)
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
