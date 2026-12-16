"""Reusable training/validation loop for binary PASS/FAIL classification.

Pipeline, in the order the code runs it:

1. **Forward pass.** A batch of images ``[B, 3, H, W]`` goes through the
   network, producing one logit per image: ``logits = model(images)``.
2. **Loss.** ``BCEWithLogitsLoss`` compares logits with targets in ``[0, 1]``;
   it combines a sigmoid with the binary cross-entropy, which is numerically
   more stable than ``sigmoid`` followed by ``BCELoss``. An optional
   ``pos_weight`` (computed on the training split only) multiplies the positive
   term: with 209 positives out of 1,981 samples the gradient would otherwise be
   dominated by defect-free panels.
3. **Backward pass.** ``loss.backward()`` computes ``d loss / d parameter`` for
   every parameter with ``requires_grad``. With mixed precision the backward
   pass runs through the scaler so small gradients are not flushed to zero.
4. **Optimizer step.** AdamW updates each parameter using the gradient (plus
   decoupled weight decay). ``zero_grad`` happens before the next backward pass.

Checkpointing, early stopping and threshold selection all use validation data
only. The official test split is never loaded here.
"""

from __future__ import annotations

import csv
import json
import math
import platform
import random
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .classification import build_dataloaders
from .config import config_fingerprint
from .metrics import confusion_at, evaluate_predictions, select_threshold
from .models import build_model, count_parameters


@dataclass(frozen=True)
class TrainPaths:
    data_root: Path
    manifest: Path
    splits: Path


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[2],
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip() or None
    except Exception:  # git absent or not a repository: metadata is optional
        return None


def _log(message: str) -> None:
    print(message, flush=True)


def resolve_pos_weight(spec: object, stats: dict[str, object]) -> float | None:
    """Turn the config value into a concrete weight, using train statistics only."""
    if spec is None or spec == "none":
        return None
    if spec == "auto":
        positives = int(stats["train_positives"])
        samples = int(stats["train_samples"])
        if positives == 0:
            raise ValueError("training split contains no defective samples; cannot compute pos_weight")
        return (samples - positives) / positives
    value = float(spec)
    if value <= 0:
        raise ValueError(f"pos_weight must be positive, got {value}")
    return value


def _make_optimizer(config: dict, model: nn.Module) -> torch.optim.Optimizer:
    train_cfg = config["train"]
    if train_cfg["optimizer"] == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=float(train_cfg["lr"]), weight_decay=float(train_cfg["weight_decay"]))
    return torch.optim.SGD(
        model.parameters(),
        lr=float(train_cfg["lr"]),
        momentum=0.9,
        nesterov=True,
        weight_decay=float(train_cfg["weight_decay"]),
    )


def _make_scheduler(config: dict, optimizer: torch.optim.Optimizer):
    if config["train"]["scheduler"] == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, int(config["train"]["epochs"])))
    return None


def train_one_epoch(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    amp: bool,
    grad_clip: float,
    expected_shape: tuple[int, int, int],
) -> dict[str, float]:
    model.train()
    total_loss = 0.0
    total_samples = 0

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        if tuple(images.shape[1:]) != expected_shape:
            raise RuntimeError(f"batch images have shape {tuple(images.shape)}, expected [B, {expected_shape}]")

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=amp):
            logits = model(images)
            if logits.shape != targets.shape:
                raise RuntimeError(f"model returned {tuple(logits.shape)}, expected {tuple(targets.shape)}")
            loss = criterion(logits, targets)

        scaler.scale(loss).backward()
        if grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()

        batch_size = images.shape[0]
        total_loss += float(loss.detach().float()) * batch_size
        total_samples += batch_size

    if total_samples == 0:
        raise RuntimeError("training loader produced no samples")
    return {"loss": total_loss / total_samples, "samples": float(total_samples)}


@torch.no_grad()
def predict(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    device: torch.device,
    amp: bool,
) -> dict[str, object]:
    """Return scores (sigmoid of logits), targets, sample ids and mean loss."""
    model.eval()
    scores: list[float] = []
    targets: list[float] = []
    total_loss = 0.0
    total_samples = 0

    for images, batch_targets in loader:
        images = images.to(device, non_blocking=True)
        batch_targets = batch_targets.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=amp):
            logits = model(images)
            loss = criterion(logits, batch_targets)
        scores.extend(torch.sigmoid(logits.float()).cpu().tolist())
        targets.extend(batch_targets.float().cpu().tolist())
        total_loss += float(loss.detach().float()) * images.shape[0]
        total_samples += images.shape[0]

    return {
        "scores": scores,
        "labels": targets,
        "ids": list(loader.dataset.ids),
        "loss": total_loss / max(1, total_samples),
        "samples": total_samples,
    }


def threshold_comparison(scores, labels, recall_target: float) -> dict[str, dict[str, object]]:
    """Side-by-side operating points; both are selected on validation data only."""
    comparison: dict[str, dict[str, object]] = {}
    for policy in ("max_f1", "recall_floor"):
        selection = select_threshold(scores, labels, policy=policy, recall_target=recall_target)
        comparison[policy] = {
            "selection": selection,
            "at_threshold": confusion_at(scores, labels, float(selection["threshold"])),
        }
    return comparison


def _write_history(history: list[dict], path: Path) -> None:
    with open(path, "w", encoding="utf-8", newline="") as handle:
        for row in history:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def _write_predictions(ids: list[str], labels: list[float], scores: list[float], threshold: float, path: Path) -> None:
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sample_id", "label", "score", "predicted"])
        for sample_id, label, score in zip(ids, labels, scores):
            writer.writerow([sample_id, int(label), f"{score:.6f}", int(score >= threshold)])


def _plot_curves(history: list[dict], path: Path) -> Path | None:
    if not history:
        return None
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    axes[0].plot(epochs, [row["train_loss"] for row in history], label="train")
    axes[0].plot(epochs, [row["val_loss"] for row in history], label="val")
    axes[0].set(title="BCE loss", xlabel="epoch", ylabel="loss")
    axes[0].legend()

    axes[1].plot(epochs, [row["val_average_precision"] for row in history], color="tab:green")
    axes[1].set(title="validation AP", xlabel="epoch", ylabel="average precision")

    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def run_training(
    config: dict,
    paths: TrainPaths,
    device: str = "cpu",
    run_dir: str | Path | None = None,
    limit_train: int | None = None,
    limit_val: int | None = None,
) -> dict[str, object]:
    """Train one configuration and write a self-describing run directory."""
    started = time.perf_counter()
    seed = int(config["seed"])
    set_seed(seed)

    torch_device = torch.device(device)
    canvas = tuple(int(value) for value in config["data"]["canvas"])
    experiment = config["experiment"]
    timestamp = time.strftime("%Y%m%d-%H%M%S")

    run_path = Path(run_dir) if run_dir else Path(config["output"]["run_dir"]) / f"{experiment}_{timestamp}"
    run_path = run_path.resolve()
    if run_path.exists():
        raise FileExistsError(f"run directory already exists, refusing to overwrite: {run_path}")
    run_path.mkdir(parents=True, exist_ok=False)
    _log(f"[run] {experiment} -> {run_path}")

    train_loader, val_loader, data_stats = build_dataloaders(
        root=paths.data_root,
        manifest_path=paths.manifest,
        split_dir=paths.splits,
        canvas=canvas,
        batch_size=int(config["train"]["batch_size"]),
        num_workers=int(config["data"]["num_workers"]),
        seed=seed,
        augmentation=config["data"]["augmentation"],
        limit_train=limit_train,
        limit_val=limit_val,
        device=device,
    )
    _log(f"[data] train={data_stats['train_samples']} ({data_stats['train_positives']} defective), "
         f"val={data_stats['val_samples']} ({data_stats['val_positives']} defective), canvas={canvas}")

    model_name = config["model"]["name"]
    amp = bool(config["train"]["amp"]) and torch_device.type == "cuda"
    if torch_device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    # ---- A0: majority baseline, no optimisation -------------------------------
    if model_name == "majority":
        val_predictions = {
            "ids": list(val_loader.dataset.ids),
            "labels": [float(val_loader.dataset.records[i].label) for i in range(len(val_loader.dataset))],
            "scores": [0.0] * len(val_loader.dataset),
        }
        threshold = float(config["eval"]["threshold"])
        metrics = evaluate_predictions(
            val_predictions["scores"],
            val_predictions["labels"],
            threshold_policy="fixed",
            fixed_threshold=threshold,
            bootstrap_n=int(config["eval"]["bootstrap_n"]),
            seed=seed,
        )
        _write_predictions(val_predictions["ids"], val_predictions["labels"], val_predictions["scores"], threshold,
                           run_path / "predictions_val.csv")
        summary = {
            "experiment": experiment,
            "model": model_name,
            "seed": seed,
            "data": data_stats,
            "validation": metrics,
            "training": {"epochs": 0, "duration_s": 0.0, "peak_gpu_memory_gb": None},
            "run_dir": str(run_path),
        }
        _write_run_artifacts(run_path, config, summary, history=[], paths=paths, device=device,
                             duration=time.perf_counter() - started, peak_gpu_gb=None)
        _log_metrics("validation (majority baseline)", metrics)
        return summary

    # ---- trainable model ------------------------------------------------------
    if int(config["train"]["epochs"]) < 1:
        raise ValueError("train.epochs must be >= 1 for a trainable model")

    model = build_model(
        model_name,
        pretrained=bool(config["model"]["pretrained"]),
        dropout=float(config["model"]["dropout"]),
    ).to(torch_device)
    _log(f"[model] {model_name} trainable parameters={count_parameters(model):,}")

    pos_weight = resolve_pos_weight(config["train"]["pos_weight"], data_stats)
    weight_tensor = torch.tensor([pos_weight], dtype=torch.float32, device=torch_device) if pos_weight else None
    if pos_weight:
        _log(f"[loss] BCEWithLogitsLoss(pos_weight={pos_weight:.3f})")
    criterion = nn.BCEWithLogitsLoss(pos_weight=weight_tensor)

    optimizer = _make_optimizer(config, model)
    scheduler = _make_scheduler(config, optimizer)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    expected_shape = (3, canvas[0], canvas[1])
    history: list[dict] = []
    best_metric = -math.inf
    best_epoch = -1
    epochs_without_improvement = 0
    patience = int(config["train"]["patience"])
    checkpoint_metric = config["eval"]["checkpoint_metric"]
    best_path = run_path / "best.pt"

    for epoch in range(1, int(config["train"]["epochs"]) + 1):
        epoch_started = time.perf_counter()
        train_stats = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, torch_device,
            amp=amp, grad_clip=float(config["train"]["grad_clip"]), expected_shape=expected_shape,
        )
        val = predict(model, val_loader, criterion, torch_device, amp)
        val_metrics = evaluate_predictions(
            val["scores"], val["labels"], threshold_policy="max_f1",
            bootstrap_n=0, seed=seed,
        )
        val_ap = val_metrics["average_precision"]
        if val_ap is None:
            raise RuntimeError("validation split contains a single class; cannot compute AP")
        if not math.isfinite(val_ap):
            raise RuntimeError(f"non-finite validation AP at epoch {epoch}: {val_ap}")

        if scheduler is not None:
            scheduler.step()

        memory_gb = torch.cuda.max_memory_allocated() / 1e9 if torch_device.type == "cuda" else None
        row = {
            "epoch": epoch,
            "train_loss": train_stats["loss"],
            "val_loss": float(val["loss"]),
            "val_average_precision": float(val_ap),
            "val_roc_auc": float(val_metrics["roc_auc"]) if val_metrics["roc_auc"] is not None else None,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "epoch_seconds": time.perf_counter() - epoch_started,
            "peak_gpu_memory_gb": memory_gb,
        }
        history.append(row)
        _log(
            f"[epoch {epoch:02d}] train_loss={row['train_loss']:.4f} val_loss={row['val_loss']:.4f} "
            f"val_AP={row['val_average_precision']:.4f} val_AUC={row['val_roc_auc']:.4f} "
            f"lr={row['lr']:.2e} ({row['epoch_seconds']:.1f}s)"
        )

        current = row["val_average_precision"] if checkpoint_metric == "average_precision" else row["val_loss"] * -1
        if current > best_metric + 1e-6:
            best_metric = current
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save({"model": model.state_dict(), "config": config, "epoch": epoch, "val_ap": val_ap}, best_path)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                _log(f"[early-stop] no improvement in val AP for {patience} epoch(s); stopping at epoch {epoch}")
                break

    # ---- final validation metrics from the best checkpoint --------------------
    if not best_path.is_file():
        raise RuntimeError("no checkpoint was saved during training")
    checkpoint = torch.load(best_path, map_location=torch_device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    _log(f"[checkpoint] best epoch={best_epoch} val_AP={float(checkpoint['val_ap']):.4f}")

    val = predict(model, val_loader, criterion, torch_device, amp)
    metrics = evaluate_predictions(
        val["scores"], val["labels"],
        threshold_policy=config["eval"]["threshold_policy"],
        recall_target=float(config["eval"]["recall_target"]),
        bootstrap_n=int(config["eval"]["bootstrap_n"]),
        seed=seed,
    )
    # Operational comparison requested by the M2 plan: the F1-optimal point and the
    # most specific point that still meets an illustrative defect-recall target.
    metrics["threshold_alternatives"] = threshold_comparison(
        val["scores"], val["labels"], float(config["eval"]["recall_target"])
    )
    _write_predictions(val["ids"], val["labels"], val["scores"], float(metrics["at_threshold"]["threshold"]),
                       run_path / "predictions_val.csv")

    duration = time.perf_counter() - started
    peak_gpu_gb = torch.cuda.max_memory_allocated() / 1e9 if torch_device.type == "cuda" else None
    summary = {
        "experiment": experiment,
        "model": model_name,
        "pretrained": bool(config["model"]["pretrained"]),
        "pos_weight": pos_weight,
        "seed": seed,
        "data": data_stats,
        "validation": metrics,
        "training": {
            "epochs": len(history),
            "best_epoch": best_epoch,
            "duration_s": duration,
            "peak_gpu_memory_gb": peak_gpu_gb,
            "parameters": count_parameters(model),
        },
        "run_dir": str(run_path),
    }
    _write_history(history, run_path / "history.jsonl")
    _plot_curves(history, run_path / "curves.png")
    _write_run_artifacts(run_path, config, summary, history=history, paths=paths, device=device,
                         duration=duration, peak_gpu_gb=peak_gpu_gb)
    _log_metrics("validation", metrics)
    return summary


def _write_run_artifacts(
    run_path: Path,
    config: dict,
    summary: dict,
    history: list[dict],
    paths: TrainPaths,
    device: str,
    duration: float,
    peak_gpu_gb: float | None,
) -> None:
    split_meta_path = Path(paths.splits) / "splits.json"
    split_meta = json.loads(split_meta_path.read_text(encoding="utf-8")) if split_meta_path.is_file() else {}
    document = {
        "summary": summary,
        "config": config,
        "config_fingerprint": config_fingerprint(config),
        "environment": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "platform": platform.platform(),
            "device": device,
            "cuda": torch.cuda.is_available(),
            "duration_s": duration,
            "peak_gpu_memory_gb": peak_gpu_gb,
        },
        "source": {
            "git_commit": _git_commit(),
            "data_root": str(paths.data_root),
            "manifest": str(paths.manifest),
            "splits_dir": str(paths.splits),
            "split_files_sha256": split_meta.get("files_sha256", {}),
            "split_counts": split_meta.get("counts", {}),
            "split_seed": split_meta.get("seed"),
        },
        "history": history,
    }
    with open(run_path / "metrics.json", "w", encoding="utf-8", newline="") as handle:
        handle.write(json.dumps(document, indent=2, sort_keys=True, default=str) + "\n")


def _log_metrics(title: str, metrics: dict) -> None:
    from .metrics import format_metrics_table

    _log(f"[{title}]\n{format_metrics_table(metrics)}")
