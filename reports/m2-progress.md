# M2 progress report — binary defect classification (pipeline only)

_2026-12-16. Status: **M2.1–M2.2 implemented and validated on CPU. No GPU experiment has been run.**
Nothing in this report is a model result; the only numbers computed on real data are the A0 floor
and a CPU smoke run, both labelled as such._

## 1. What was implemented

| area | file(s) | notes |
|---|---|---|
| Dataset & preprocessing | `src/indvis/classification.py` | manifest-driven `ClassificationDataset`, aspect-preserving `ResizePad`, train-only augmentation, `build_dataloaders`; test split refused twice (dataset + loader) |
| Models | `src/indvis/models.py` | `SmallCNN` (~1.17 M params), `BinaryResNet18` (ImageNet init, 1-logit head); `majority` handled in `train.py` |
| Metrics | `src/indvis/metrics.py` | step-interpolated AP, ROC-AUC, confusion, precision/recall/F1/specificity/balanced accuracy/FAR/FRR, threshold policies, percentile bootstrap |
| Config | `src/indvis/config.py` | YAML + `--set key.subkey=value` overrides, validation, config fingerprint (sha256) |
| Training loop | `src/indvis/train.py` | explicit train/val loops, AMP, grad clip, cosine LR, early stopping and checkpointing on val AP, self-describing run directory |
| CLIs | `scripts/train_classifier.py`, `scripts/visualize_batch.py` | local CPU/GPU entry point; batch visualisation |
| Modal | `modal_app.py` | L4 function, persistent volumes `indvis-data` / `indvis-runs`, 1 h timeout — **written and inspected, not yet executed remotely** |
| Configs | `configs/cls_{a0,a1,a1w,a2,a3,a4}_*.yaml` | A0 majority, A1 small CNN, A1w weighted small CNN, A2 ResNet-18 pretrained, A3 A2 + augmentation, A4 A2 + `pos_weight=auto` |
| Tests | `tests/test_{classification,metrics,training}.py` | 25 new tests, synthetic fixtures only |

### Run directory produced by every trained model

`best.pt`, `history.jsonl` (per-epoch loss / val AP / val AUC / lr / time / peak GPU memory),
`curves.png`, `predictions_val.csv` (id, label, score, predicted), `metrics.json` (summary,
resolved config, fingerprint, environment, git commit, split file hashes and counts, history).
A `FileExistsError` prevents silently overwriting an existing run directory.

### Preprocessing (see `docs/experiment-plan.md` §8 for the rationale)

* Canvas **448 × 160** (H × W), aspect preserved (`ImageOps.pad`, BICUBIC), padded to the
  image's own median colour. Typical native size 229 × 637 → scale ≈ 0.70.
* ImageNet normalisation for both model families.
* A3 augmentation only: horizontal flip, ±3° rotation, colour jitter 0.2. No vertical flip, no
  random crop (a crop can remove the only defect and give it a PASS label).

## 2. Evidence collected on CPU

### 2.1 Unit tests

`python -m pytest` → **50 passed** (25 from M1 + 25 new), 1 warning. The new tests cover:

* metric parity with scikit-learn AP and ROC-AUC (including tied scores), known confusion
  matrix, threshold policies, bootstrap determinism, invalid-input errors;
* canvas shape/dtype/finiteness, ~80 content rows for an aspect-ratio check, deterministic
  validation transform, hflip only on train, refusal of the test subset and of test ids smuggled
  into `val.txt`, detection of image-size drift versus the manifest;
* forward shapes for both models, `pos_weight=auto` from train statistics only, overfitting a
  16-sample synthetic slice to AP = 1.0, run artefacts and `threshold_alternatives`, the
  majority baseline floor, config validation.

### 2.2 A0 majority baseline on the real validation split

Command: `python scripts/train_classifier.py --config configs/cls_a0_majority.yaml --run-dir runs/A0-majority-baseline`
(archived: `reports/experiments/A0-majority-baseline.json`).

| metric | value |
|---|---|
| validation n / positives / negatives | 350 / 37 / 313 (prevalence 0.1057) |
| Average Precision | 0.1057 (= prevalence; bootstrap 95% CI 0.074 – 0.137) |
| ROC-AUC | 0.500 |
| at threshold 0.50 | tp 0, fp 0, tn 313, fn 37 |
| precision / recall / F1 | 0.000 / 0.000 / 0.000 |
| specificity / balanced accuracy | 1.000 / 0.500 |
| false accept rate / false reject rate | 1.000 / 0.000 |

This is the floor every model has to beat: 89.4 % accuracy while missing every defect.

### 2.3 CPU smoke run (NOT an experimental result)

`python scripts/train_classifier.py --config configs/cls_a1_smallcnn.yaml --set train.epochs=2 --set data.num_workers=0 --set train.batch_size=16 --set eval.bootstrap_n=0 --run-dir runs/smoke-a1-cpu --limit-train 64 --limit-val 64 --device cpu`

* 64 train ids (only **3 defective** — they are the lowest numeric ids, not a balanced sample),
  64 val ids (9 defective), 2 epochs, ~9–10 s per epoch on this CPU.
* val AP 0.123 → 0.399 after epoch 2; final ROC-AUC 0.707; at threshold 0.4545: precision 0.600,
  recall 0.333, specificity 0.964, tp 3, fp 2, tn 53, fn 6.
* Purpose: prove the end-to-end path runs (loaders → forward → loss → backward → optimizer →
  checkpoint → reload → metrics → artefacts). The numbers are meaningless as a result.

### 2.4 Preprocessing visual check

`python scripts/visualize_batch.py --config configs/cls_a2_resnet18.yaml` →
`reports/figures/m2_batch_preprocessing.png` (train split, 4 PASS / 4 DEFECT, after the exact
training transform, de-normalised for display).

## 3. Limitations

* **Modal code is unverified.** `modal_app.py` was written against the installed `modal 1.7.0`
  API and the current documentation, but no remote function has been executed; the image build
  and the CUDA path are untested. Expect to fix something on the first remote run.
* **Volume state.** `indvis-data` and `indvis-runs` exist and are empty. The raw dataset must be
  uploaded once (see §5). An earlier upload attempt from Git Bash created a mis-named remote
  folder; it was removed. On Windows use PowerShell for `modal volume put`, because Git Bash
  rewrites `/KolektorSDD2` into a local Windows path.
* **Small validation positives.** 37 defective samples in validation → recall and F1 have wide
  bootstrap intervals; a one-sample change moves recall by ~2.7 points.
* **`recall_target = 0.95` is an illustrative business assumption**, not a confirmed
  requirement.
* **Local environment differs from the Modal image** (local torch 2.15.0+cpu vs pinned
  torch 2.5.1 / torchvision 0.20.1 in `modal_app.py`). The code avoids version-specific APIs;
  the smoke run will confirm.
* **A0 was recomputed with the current code**; the earlier `runs/` directories were deleted and
  regenerated (they are gitignored and were never reported as results).

## 4. Proposed first GPU experiment (awaiting approval)

**A2 — ResNet-18 pretrained, no augmentation, seed 42.** Rationale: it is the plan's main
baseline; it has the strongest starting point for a small dataset; and running it first tells us
whether transfer learning already reaches a useful AP before spending runs on scratch models
(A1) or augmentation (A3).

| setting | value |
|---|---|
| config | `configs/cls_a2_resnet18.yaml` |
| model | torchvision ResNet-18, ImageNet-1K V1 weights, `fc` → Linear(512, 1) |
| input | 448 × 160, ImageNet normalisation, no augmentation, no padding beyond aspect pad |
| loss | `BCEWithLogitsLoss`, `pos_weight = none` |
| optimizer | AdamW, lr 3e-4, weight decay 1e-4 |
| schedule | cosine over 20 epochs |
| batch / precision | 32, AMP on, grad clip 1.0 |
| epochs / stopping | max 20, early stop patience 5 on val AP, best checkpoint kept |
| metric / threshold | val AP, ROC-AUC, recall-floor(0.95) and max-F1 operating points, 1000-bootstrap CI; threshold selected on validation only |
| seed | 42 (one seed for the baseline; multi-seed repeats later) |
| split | `data/splits` (fit 1,981 / val 350); test split never loaded |
| hardware | Modal `L4` (24 GB), 1 function, timeout 3,600 s, retries 0 |
| persistence | checkpoints, history, curves, predictions → volume `indvis-runs`; summary → `reports/experiments/a2-resnet18-seed42.json` |

**GPU requirements.** Estimates only, to be replaced by the measured values in `history.jsonl`
(`peak_gpu_memory_gb`, `epoch_seconds`):

* any recent NVIDIA GPU with ≥ 8 GB suffices (L4 24 GB has ample headroom); a batch of 32
  ResNet-18 images at 448 × 160 with AMP should need roughly 1–3 GB including activations and
  optimizer state — **not yet measured**.
* the function requests an L4; the first call also builds the image (pip install of torch 2.5.1
  + torchvision 0.20.1), which is cached afterwards.

**Estimated runtime** (not measured on GPU):

* image build (first run only): ~2–4 min;
* training: 1,981 train images ≈ 62 batches/epoch + 350 val images; estimated 5–10 s/epoch →
  **20 epochs ≈ 2–4 min** wall time; on a slow first epoch allow more;
* total first run ≈ 5–10 min, later runs ≈ 3–5 min (within the 1 h timeout).
* cost on an L4 (Modal list price ≈ $0.80/GPU·h at the time of writing — check the current
  pricing page) ≈ **$0.05–0.15** per run including cold start.

## 5. Reproduction commands

Local CPU (Git Bash / PowerShell):

```bash
python -m pytest
python scripts/train_classifier.py --config configs/cls_a0_majority.yaml --run-dir runs/A0-majority-baseline
python scripts/train_classifier.py --config configs/cls_a2_resnet18.yaml --print-config
python scripts/visualize_batch.py --config configs/cls_a2_resnet18.yaml
```

Modal (PowerShell on Windows; `modal` must already be authenticated):

```powershell
# one-time: upload data to the persistent volume (raw data is not re-uploaded afterwards)
modal volume put indvis-data data/raw/KolektorSDD2 /KolektorSDD2
modal volume put indvis-data data/manifests /manifests
modal volume put indvis-data data/splits /splits

# 1. verify volume contents (CPU, cheap)
modal run modal_app.py::check_data

# 2. remote smoke run: 1 epoch on 64+64 samples
modal run modal_app.py --config configs/cls_a2_resnet18.yaml --epochs 1 --limit-train 64 --limit-val 64 --run-name smoke-a2

# 3. full baseline (proposed; run only after approval)
modal run modal_app.py --config configs/cls_a2_resnet18.yaml --run-name a2-resnet18-seed42
```

## 6. Next experiments (after the A2 result is reviewed)

1. Review A2 (val AP, ROC-AUC, operating points, CI, error analysis on val predictions).
2. A1 (small CNN from scratch) — is transfer learning needed at all?
3. A1w / A4 (`pos_weight=auto`) — does class weighting improve defect recall at acceptable
   false-reject rate?
4. A3 (augmentation) — only if A2 shows overfitting or misses small defects.
5. Multi-seed repeats of the best two, then a single final evaluation on the test split.

**Awaiting explicit approval before any Modal GPU job or full training run.**
