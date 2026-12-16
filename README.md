# Industrial Visual Inspection — KolektorSDD2

Surface-defect inspection for manufactured metal components: a PASS/FAIL decision plus a
pixel mask that localizes the defect, with every number traceable to a reproducible command.

**Status: Milestone 1 complete — repository setup and dataset audit. No model has been trained yet.**

## What exists today

| item | value |
|---|---|
| Audited dataset | KolektorSDD2 (official split preserved) |
| Samples | 3,335 (2,331 train / 1,004 test), 356 defective |
| Audit findings | 0 corrupt files, 2 accidental duplicate files, no train/test leakage detected |
| Splits | fit 1,981 / val 350 / test 1,004 (validation carved from train only) |
| Unit tests | 25 passing, synthetic fixtures only |

Read [`reports/dataset-audit.md`](reports/dataset-audit.md) for the measured numbers. There are no
model results in this repository yet, by design.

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
python -m pytest -q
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
| M2 | binary PASS/FAIL classification baselines | next |
| M3 | defect segmentation (localization) | planned |
| M4 | model optimization / export | planned |
| M5 | inference service | planned |
| M6 | final report and retrospective | planned |

See [`docs/experiment-plan.md`](docs/experiment-plan.md) for the experiment matrix and
[`docs/project-spec.md`](docs/project-spec.md) for objectives, metrics and success criteria.

## License

Code: Apache-2.0 (see `LICENSE`). Dataset: CC BY-NC-SA 4.0, © the KolektorSDD2 authors.
