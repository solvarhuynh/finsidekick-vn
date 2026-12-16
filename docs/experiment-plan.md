# Experiment Plan

Companion to [`project-spec.md`](project-spec.md). This document fixes the protocol *before* any
model exists, so that results cannot be interpreted after the fact.

## 0. Split and evaluation policy (frozen)

| subset | source | size | defective | use |
|---|---|---|---|---|
| fit (`train.txt`) | official train minus validation | 1,981 | 209 | gradient updates |
| validation (`val.txt`) | official train, stratified sample, seed 42 | 350 | 37 | model selection, thresholds, ablations |
| test (`test.txt`) | official test, untouched | 1,004 | 110 | final reporting only |

Rules:

1. The official test split is never used for training, early stopping, threshold selection or
   architecture choice. One final evaluation per model family.
2. All decision thresholds are selected on validation and frozen before touching test.
3. The validation split was built with label stratification. A near-duplicate check
   (32×32 grayscale, cosine ≥ 0.95) found **no** duplicate groups, so grouping is a no-op here;
   the machinery stays in `src/indvis/splits.py` so the claim is re-checked, not assumed.
4. Every run records: config path + hash, git commit, seed, split manifest hash, device, wall time.
5. Reported numbers are produced by scripts and stored under `reports/experiments/`, never typed by
   hand.

Validation size (350 images, 37 positives) is small: a single val split can fluctuate by several
points of F1. Mitigation: 3 seeds per configuration, report mean ± std, and treat differences below
the seed spread as noise. If variance proves unmanageable, switch to 5-fold cross-validation *on the
training pool* (val folds rotate, test stays frozen) — decided before, not after, seeing results.

## 1. Task A — binary defect classification (PASS/FAIL)

Input: full image resized to a fixed size with aspect ratio preserved (panel images are ~230×640;
a square resize distorts the geometry that defines a scratch). The exact resize is a hyperparameter
but must be identical for training and evaluation of a given model.

### Experiment matrix

| id | model | purpose | key variables |
|---|---|---|---|
| A0 | constant predictor (all PASS) | floor: shows why accuracy is useless | — |
| A1 | small CNN from scratch (4 conv blocks) | is transfer learning actually needed? | — |
| A2 | ResNet-18, ImageNet weights | main baseline | resize 224×640 vs 224×224 |
| A3 | A2 + augmentation | does augmentation help with 209 positives? | hflip, small rotation, brightness/contrast, random crop |
| A4 | A2 + loss weighting | imbalance handling | BCE vs BCE(pos_weight) vs focal |
| A5 | A2/A3 + threshold study | operating point | threshold sweep on val, F1 and recall@FPR |
| A6 | ensemble / TTA (optional) | is the remaining gap model variance? | 3 seeds, hflip TTA |

### Fixed decisions

* Loss: binary cross-entropy with logits (documented alternatives tested in A4 only).
* Optimizer: AdamW, cosine schedule; learning rate chosen on validation per family.
* Early stopping on validation PR-AUC, patience recorded in the config.
* Reported metrics: PR-AUC, ROC-AUC, F1 at the val-selected threshold, recall at FPR ≤ 1% / 5%,
  confusion matrix, bootstrap 95% CI on the test set.
* Augmentation must not break physics: aggressive rotations and vertical flips change what "a
  scratch" looks like. Any augmentation is justified in the run note, not added by default.

## 2. Task B — defect segmentation (localization)

Input: full-resolution image (or a documented 0.5× downscale, which is then evaluated as a
segmentation resolution ablation, not as an afterthought). Output: one logit per pixel.

### Experiment matrix

| id | model | purpose | key variables |
|---|---|---|---|
| B0 | predict the mean mask | floor: what does "always the same blob" score? | — |
| B1 | U-Net, small, from scratch | does the architecture alone suffice? | — |
| B2 | U-Net + pretrained ResNet-18 encoder | main baseline | encoder depth |
| B3 | B2 + loss/interbalance | tiny defects vs background | BCE+Dice vs Dice-only vs BCE with pos_weight |
| B4 | B2 + resolution | does downscaling destroy thin defects? | 1.0× vs 0.5× |
| B5 | B2 + threshold study | pixel operating point | sweep on val, chosen for Dice then checked at high precision |

### Fixed decisions

* Defects are small: median defect area is ~1.5% of the panel, minimum observed 23 px. Pixel
  accuracy is banned as a headline metric.
* Masks are binarised at > 127 for training/evaluation; prediction threshold is a reported
  hyperparameter.
* Region-level metrics are computed by connected components on the predicted mask at the chosen
  threshold, matched to ground-truth components at IoU ≥ 0.1 / 0.3.
* Evaluated on the original mask geometry whenever the model outputs at full resolution; any
  upsampling used for scoring is stated.

## 3. Shared analysis protocol

1. **Threshold selection.** For each model, sweep the validation threshold and select for the
   primary criterion stated in the spec (F1 for T1; Dice for T2). Freeze. Then evaluate test.
2. **Uncertainty.** Bootstrap 1,000 resamples of the test set for every headline metric; report
   the 2.5–97.5 percentile interval.
3. **Failure analysis.** Inspect false negatives and false positives at the chosen operating point;
   bucket by defect area (small/medium/large) and by defect contrast. Write down the dominant
   failure mode before trying to fix it.
4. **Comparison discipline.** Compare models on the same split, same resize, same threshold policy.
   A model that wins by changing the preprocessing is reported as a preprocessing ablation, not as
   an architecture win.
5. **Negative results are results.** If a configuration underperforms and the reason is understood,
   it is recorded in the run note with the evidence.

## 4. Reproducibility checklist (per run)

- [ ] config file committed under `configs/`, with a hash in the results record
- [ ] git commit hash recorded
- [ ] split manifest hash recorded (`data/splits/splits.json`)
- [ ] seeds fixed (Python, NumPy, PyTorch; CUDA determinism noted)
- [ ] resize / normalization / augmentation documented
- [ ] device and wall time recorded
- [ ] metrics JSON written by the evaluation script, not typed manually
- [ ] figures regenerated from the stored predictions, not from a notebook state

## 5. Time budget (~40 h total)

| milestone | work | hours |
|---|---|---|
| M1 | setup, spec, plan, audit, splits, tests | 6 |
| M2 | classification: A0–A5, threshold study, writeup | 9 |
| M3 | segmentation: B0–B5, overlay gallery, writeup | 11 |
| M4 | optimization: export, latency, accuracy/latency trade-off | 6 |
| M5 | inference service + smoke test | 5 |
| M6 | final report, negative results, retrospective | 3 |

Buffer is intentionally thin: if a milestone overruns, the scope is cut (fewer ablations), not the
reporting standard.

## 6. Reporting template (per experiment)

```
## <id> <name>
Config: configs/<file>.yaml (sha256 prefix)   Commit: <hash>   Seed(s): <n>
Split: data/splits (val seed 42)              Device: <gpu>     Wall time: <hh:mm>
Preprocessing: <resize, normalization, augmentation>

Validation: <metric table at selected threshold>
Test (single evaluation): <metric table + bootstrap CI>
Failure analysis: <dominant failure mode, examples>
Decision: <adopt / reject / revisit, and why>
```

## 7. Explicit non-goals for M2/M3

* No test-time training, no pseudo-labelling on test.
* No architecture search beyond the listed matrix (time budget is 40 hours).
* No claim of deployment readiness before M5, and no latency numbers before they are measured.
