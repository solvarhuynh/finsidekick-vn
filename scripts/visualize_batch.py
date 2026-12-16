"""Render a preprocessed training batch to verify the M2 preprocessing.

Uses the same transform pipeline as training, so what you see is what the network
sees (de-normalised for display). Training split only.

    python scripts/visualize_batch.py --config configs/cls_a2_resnet18.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from indvis.classification import (  # noqa: E402
    IMAGENET_MEAN,
    IMAGENET_STD,
    ClassificationDataset,
    build_transform,
    load_manifest,
    load_split_ids,
)
from indvis.config import load_config  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/cls_a2_resnet18.yaml")
    parser.add_argument("--data-root", default="data/raw/KolektorSDD2")
    parser.add_argument("--manifest", default="data/manifests/dataset_manifest.jsonl")
    parser.add_argument("--splits", default="data/splits")
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--out", default="reports/figures/m2_batch_preprocessing.png")
    return parser.parse_args(argv)


def resolve(path: str | Path) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else REPO_ROOT / candidate


def denormalise(tensor) -> np.ndarray:
    array = tensor.detach().cpu().numpy().transpose(1, 2, 0)
    array = array * np.asarray(IMAGENET_STD) + np.asarray(IMAGENET_MEAN)
    return np.clip(array, 0.0, 1.0)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = load_config(resolve(args.config))
    canvas = tuple(config["data"]["canvas"])
    augmentation = config["data"]["augmentation"]

    records = load_manifest(resolve(args.manifest))
    train_ids = load_split_ids(resolve(args.splits), "train")
    positive_ids = [sample_id for sample_id in train_ids if records[sample_id].label == 1]
    negative_ids = [sample_id for sample_id in train_ids if records[sample_id].label == 0]
    half = max(1, args.n // 2)
    # One of each class in every pair, so the grid always shows both.
    ids = [item for pair in zip(negative_ids[:half], positive_ids[:half]) for item in pair][: args.n]
    if len(ids) < args.n:
        ids += [sample_id for sample_id in negative_ids[half : half + args.n - len(ids)]]
    dataset = ClassificationDataset(
        resolve(args.data_root),
        records,
        ids,
        canvas,
        build_transform(canvas, train=True, **augmentation),
        "train",
    )

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    columns = 4
    rows = (len(ids) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(3.2 * columns, 2.6 * rows), squeeze=False)
    for index, axis in enumerate(axes.ravel()):
        if index >= len(ids):
            axis.axis("off")
            continue
        tensor, label = dataset[index]
        axis.imshow(denormalise(tensor))
        record = records[ids[index]]
        axis.set_title(
            f"{record.sample_id} — {'DEFECT' if int(label) > 0 else 'PASS'}\n"
            f"native {record.width}x{record.height} → {canvas[1]}x{canvas[0]}",
            fontsize=7,
        )
        axis.axis("off")

    fig.suptitle(
        f"Training batch after preprocessing — {config['experiment']} "
        f"(canvas {canvas[0]}x{canvas[1]}, pad to own median colour)",
        fontsize=9,
    )
    fig.tight_layout()
    out_path = resolve(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"wrote {out_path} ({len(ids)} samples, train split)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
