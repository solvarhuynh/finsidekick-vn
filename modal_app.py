"""Minimal Modal integration for M2 training (GPU only where it is needed).

One-time setup (from the repository root, with an already-authorised Modal account):

    modal volume create indvis-data
    modal volume put indvis-data data/raw/KolektorSDD2 /KolektorSDD2
    modal volume put indvis-data data/manifests /manifests
    modal volume put indvis-data data/splits /splits
    modal volume create indvis-runs

The raw dataset lives on a persistent volume, so later runs do not re-upload it.

    # 1. verify the volume contents (cheap, CPU only)
    modal run modal_app.py::check_data

    # 2. smoke run: one epoch on 64+64 samples
    modal run modal_app.py --config configs/cls_a2_resnet18.yaml --epochs 1 \
        --limit-train 64 --limit-val 64 --run-name smoke-a2

    # 3. full baseline (bounded to one hour by the function timeout)
    modal run modal_app.py --config configs/cls_a2_resnet18.yaml --run-name a2-resnet18-seed42

Checkpoints and curves are written to the ``indvis-runs`` volume; a summary JSON is
also written to ``reports/experiments/`` on the machine that launches the run.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from indvis.config import load_config  # noqa: E402

APP_NAME = "indvis-m2"
DATA_VOLUME = "indvis-data"
RUNS_VOLUME = "indvis-runs"
DATA_MOUNT = "/data"
RUNS_MOUNT = "/runs"

app = modal.App(APP_NAME)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.5.1",
        "torchvision==0.20.1",
        "numpy>=1.26",
        "Pillow>=10.0",
        "scipy>=1.11",
        "PyYAML>=6.0",
        "matplotlib>=3.8",
    )
    .add_local_dir("src/indvis", remote_path="/root/indvis")
)

data_volume = modal.Volume.from_name(DATA_VOLUME, create_if_missing=True)
runs_volume = modal.Volume.from_name(RUNS_VOLUME, create_if_missing=True)


def _paths():
    from indvis.train import TrainPaths

    return TrainPaths(
        data_root=Path(DATA_MOUNT) / "KolektorSDD2",
        manifest=Path(DATA_MOUNT) / "manifests" / "dataset_manifest.jsonl",
        splits=Path(DATA_MOUNT) / "splits",
    )


@app.function(image=image, volumes={DATA_MOUNT: data_volume}, timeout=300)
def check_data() -> dict:
    """Confirm the volume holds the audited dataset, manifest and splits."""
    paths = _paths()
    split_counts = {}
    for subset in ("train", "val", "test"):
        split_file = paths.splits / f"{subset}.txt"
        split_counts[subset] = len(split_file.read_text(encoding="utf-8").splitlines()) if split_file.is_file() else None
    manifest_lines = (
        sum(1 for _ in open(paths.manifest, encoding="utf-8")) if paths.manifest.is_file() else None
    )
    report = {
        "data_root": str(paths.data_root),
        "exists": paths.data_root.is_dir(),
        "train_files": len(list((paths.data_root / "train").glob("*.png"))) if (paths.data_root / "train").is_dir() else 0,
        "test_files": len(list((paths.data_root / "test").glob("*.png"))) if (paths.data_root / "test").is_dir() else 0,
        "manifest_lines": manifest_lines,
        "split_counts": split_counts,
    }
    print(json.dumps(report, indent=2))
    return report


@app.function(
    image=image,
    gpu="L4",
    volumes={DATA_MOUNT: data_volume, RUNS_MOUNT: runs_volume},
    timeout=60 * 60,
    retries=0,
    env={"PYTHONPATH": "/root"},
)
def train_remote(config: dict, run_name: str, limit_train: int = 0, limit_val: int = 0) -> dict:
    from indvis.train import run_training

    summary = run_training(
        config,
        _paths(),
        device="cuda",
        run_dir=Path(RUNS_MOUNT) / run_name,
        limit_train=limit_train or None,
        limit_val=limit_val or None,
    )
    runs_volume.commit()
    summary["run_dir_remote"] = str(Path(RUNS_MOUNT) / run_name)
    return summary


@app.local_entrypoint()
def main(
    config: str = "configs/cls_a2_resnet18.yaml",
    run_name: str = "",
    epochs: int = 0,
    limit_train: int = 0,
    limit_val: int = 0,
    override: str = "",
) -> None:
    overrides = [item for item in override.split(";") if item.strip()]
    cfg = load_config(REPO_ROOT / config, overrides=overrides)
    if epochs:
        cfg["train"]["epochs"] = epochs
    name = run_name or f"{cfg['experiment']}-{time.strftime('%Y%m%d-%H%M%S')}"

    print(f"[modal] launching {name} on L4: epochs={cfg['train']['epochs']} "
          f"limit_train={limit_train or 'all'} limit_val={limit_val or 'all'}")
    summary = train_remote.remote(cfg, name, limit_train, limit_val)

    out_dir = REPO_ROOT / "reports" / "experiments"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / f"{name}.json"
    summary_path.write_text(json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8")

    metrics = summary["validation"]
    at = metrics["at_threshold"]
    print("\n=== remote run finished ===")
    print(f"run dir (volume): {summary.get('run_dir_remote')}")
    print(f"summary (local) : {summary_path}")
    print(f"val AP={metrics['average_precision']} ROC-AUC={metrics['roc_auc']}")
    print(f"at threshold {at['threshold']:.4f}: precision={at['precision']:.3f} "
          f"recall={at['recall']:.3f} f1={at['f1']:.3f} specificity={at['specificity']:.3f}")
    print(f"confusion: tp={at['tp']} fp={at['fp']} tn={at['tn']} fn={at['fn']}")
    training = summary["training"]
    print(f"duration={training['duration_s']:.1f}s peak_gpu_memory={training['peak_gpu_memory_gb']}")
