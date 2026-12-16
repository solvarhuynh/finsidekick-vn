# Industrial Visual Inspection System — Project Specification

Version 1.0 · Milestone 1 · dataset: KolektorSDD2.

## 1. Product problem

A manufacturing line produces machined metal components. Some arrive with surface defects
(scratches, spots, small surface breakdowns). Inspection today is manual: slow, tiring, and
inconsistent between operators and shifts. The product goal is a repeatable visual inspection
service that, for each part, returns

1. **PASS / FAIL** — the decision the line actually needs, and
2. **a pixel mask** naming the region that caused the failure — what an operator needs to confirm
   or override the decision, and what makes failures auditable instead of a black box.

The dataset is a stand-in for a real line: single camera, fixed lighting, one part family, images
cropped to the region of interest (~230 × 640 px). Domain shift to a second line is explicitly
out of scope.

## 2. ML objectives

Two tasks on the same data. They are kept separate because their failure costs and metrics differ,
and because a localization result is only meaningful if it is scored as segmentation, not as a
side-effect of classification.

| task | input | output | primary metric |
|---|---|---|---|
| T1 — defect classification | full image | defect probability → PASS/FAIL at a chosen threshold | F1 and recall at a fixed false-positive rate |
| T2 — defect segmentation | full image | per-pixel defect probability → mask at a chosen threshold | Dice / IoU, pixel ROC-AUC |

A part fails (T1) when the segmentation evidence or the classifier score crosses the operating
point; the mask (T2) explains the failure. Both models must be independently evaluable.

**Non-objectives (for now):** defect *type* classification (the dataset has a single defect class),
defect size measurement in millimetres (no calibration), process control actions, multi-camera
fusion, and any UI beyond the later inference milestone.

## 3. Technical architecture

```
raw archive ──► audit ──► manifest ──► splits ──► dataloaders ──► model ──► evaluation
  (local)      (M1)        (M1)         (M1)                       (M2/M3)
```

* **Data layer (this milestone).** Discovery is driven by the layout observed on disk, not by
  assumptions: `train/<id>.png` + `train/<id>_GT.png`. Every image has a mask; defect-free parts
  carry an all-zero mask, so labels come from mask content. Nothing is repaired silently:
  anomalies are reported and excluded from the manifest.
* **Model layer (M2/M3).** PyTorch. T1: ImageNet-pretrained CNN (ResNet-18 / EfficientNet-B0 class
  of models) producing one logit. T2: U-Net with a pretrained encoder producing one logit per pixel.
  Mixed supervision (image labels only) is a stretch goal, not a plan.
* **Training.** GPU on Modal. Config-driven runs (`configs/`), fixed seeds, per-run logs, no
  notebooks as source of truth. Checkpoints and runs are never committed.
* **Evaluation.** Validation selects thresholds and hyperparameters; the test set is evaluated once
  per model family, with val and test reported side by side.
* **Serving (M5).** Exported TorchScript/ONNX model behind a small FastAPI service with a stated
  latency budget. Not started, not designed in detail yet.
* **MLOps.** Reproducibility is carried by artefacts, not memory: config file, manifest hash,
  split hash, git commit, seed and metrics in one results record per run.

## 4. Milestone scope

**M1 — setup and data audit (this milestone).**

In scope: repository skeleton, project spec and experiment plan, dataset inspection/audit script,
machine-readable manifest, reproducible stratified validation split from the official training set
only, example visualizations from training data, focused unit tests on synthetic fixtures, and the
audit report.

Out of scope: any model, any training loop, any API, frontend, dashboard, Modal deployment,
container image, or analysis that would need a trained model.

Completion criterion: every number in `reports/dataset-audit.md` is reproduced by one command on a
fresh checkout with the archive in place, and the unit tests pass without the dataset present.

## 5. Evaluation metrics

**T1 — classification.** Defect prevalence is ~10.7%, so accuracy is meaningless.

* PR-AUC and ROC-AUC (threshold-free).
* F1 at the operating threshold selected on validation.
* Recall at FPR ≤ 1% and ≤ 5% (fixed-cost operating points, comparable across models).
* Confusion matrix at the chosen operating point, false-negative examples reviewed.
* Uncertainty: bootstrap 95% CI over the test set, and mean ± std over ≥ 3 seeds for training variance.

**T2 — segmentation.**

* Dice and IoU at the validation-selected pixel threshold.
* Pixel ROC-AUC, and per-image best Dice (localization quality independent of threshold calibration).
* Region-level: fraction of defective images with at least one predicted region overlapping the
  ground truth at IoU ≥ 0.1 and ≥ 0.3 (defect *found* vs defect *well outlined*).
* Every metric reported with the same preprocessing and resize policy used at inference.

## 6. Success criteria

Provisional, to be re-anchored after the first baseline run rather than adjusted afterwards:

| criterion | target |
|---|---|
| T1 test F1 | ≥ 0.95 |
| T1 test recall at FPR ≤ 5% | ≥ 0.95 |
| T2 test Dice | ≥ 0.60 |
| T2 defect localization (IoU ≥ 0.1) | ≥ 0.90 of defective images |
| Engineering | audit + splits reproducible from one command; no test-set peeking; all reported numbers generated by a script |

If a target is missed, the honest outcome is a documented negative result with an error analysis,
not a revised target. Targets are allowed to be revised only *before* the baseline is run.

## 7. Risks and known limitations

* **Small positive class.** 356 defective samples total; per-class estimates carry wide CIs, and
  small metric differences between models can be noise. Mitigations: repeated seeds, bootstrap CIs,
  fixed operating points.
* **Single-domain data.** One part family, one lighting setup, cropped images. Any claim about
  generalization beyond this domain is unsupported.
* **Annotation granularity.** One mask per defective image (up to 3 connected components observed).
  There is no defect-type label, and no guarantee that every tiny surface irregularity was annotated.
* **Threshold sensitivity.** Both tasks need an explicit operating point; results without a stated
  threshold are not comparable.
* **Reproducibility hazards.** Non-deterministic CUDA kernels; resized images whose interpolation is
  undocumented; silent dataset drift. Mitigations: manifest hashes, recorded preprocessing, fixed seeds.
* **License.** CC BY-NC-SA 4.0: non-commercial only; this is a research/portfolio project, not a
  product for sale.

## 8. Deliverables by milestone

| milestone | deliverable | evidence of success |
|---|---|---|
| M1 | audit report, manifest, splits, spec, plan | one-command reproduction, tests pass |
| M2 | classification baselines and threshold study | results table with val + test, CIs |
| M3 | segmentation baselines | Dice/IoU table, overlay gallery |
| M4 | optimization (export, batching, latency) | measured latency and accuracy delta |
| M5 | inference service | reproducible service + smoke test |
| M6 | final report | decisions, negative results, retrospective |
