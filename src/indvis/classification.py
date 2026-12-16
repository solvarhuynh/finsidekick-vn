"""Classification dataset built from the audited M1 manifest and split id-lists.

Preprocessing decision (documented in ``docs/experiment-plan.md``):

* Images are portrait panels of varying size (median 229 x 637 px, i.e. width x
  height). Squashing them to a square distorts exactly the geometry that defines
  a scratch, so every image is **resized with the aspect ratio preserved and then
  padded** onto a fixed canvas.
* Padding uses the image's own median colour instead of black: a black border is
  an artificial high-contrast edge that the network could latch onto.
* Normalisation uses ImageNet statistics for both model families so the choice of
  model does not change the input distribution.
* Augmentation is applied to training samples only. No random crop (defects are
  small and could be cropped away), no vertical flip (defect orientation is
  physically meaningful).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Only train/val are loadable at this milestone: the official test split must not
# be touched until the final evaluation.
ALLOWED_SPLITS = ("train", "val")


@dataclass(frozen=True)
class ManifestRecord:
    sample_id: str
    split: str
    image_path: str
    width: int
    height: int
    label: int

    @classmethod
    def from_dict(cls, row: dict) -> "ManifestRecord":
        try:
            sample_id = str(row["sample_id"])
            split = str(row["split"])
            image_path = str(row["image_path"])
            width = int(row["width"])
            height = int(row["height"])
            label = int(row["label"])
        except KeyError as exc:  # pragma: no cover - defensive
            raise ValueError(f"manifest row is missing field {exc.args[0]!r}: {row!r}") from exc
        if label not in (0, 1):
            raise ValueError(f"manifest label must be 0 or 1 for sample {sample_id}, got {label}")
        return cls(sample_id, split, image_path, width, height, label)


def load_manifest(path: str | Path) -> dict[str, ManifestRecord]:
    """Read ``dataset_manifest.jsonl`` written by the M1 audit."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"manifest not found: {path}. Run `python scripts/audit_dataset.py` (M1) first."
        )
    records: dict[str, ManifestRecord] = {}
    with open(path, encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = ManifestRecord.from_dict(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number} is not valid JSON") from exc
            if record.sample_id in records:
                raise ValueError(f"duplicate sample_id {record.sample_id!r} in {path}")
            records[record.sample_id] = record
    if not records:
        raise ValueError(f"manifest is empty: {path}")
    return records


def load_split_ids(split_dir: str | Path, subset: str) -> list[str]:
    """Read one ``<subset>.txt`` id list produced by the M1 split builder."""
    if subset not in (*ALLOWED_SPLITS, "test"):
        raise ValueError(f"unknown subset {subset!r}")
    path = Path(split_dir) / f"{subset}.txt"
    if not path.is_file():
        raise FileNotFoundError(f"split manifest not found: {path}. Run `python scripts/audit_dataset.py` (M1).")
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


class ResizePad:
    """Aspect-ratio-preserving resize followed by padding to a fixed canvas."""

    def __init__(self, canvas: tuple[int, int]) -> None:
        height, width = canvas
        if height <= 0 or width <= 0:
            raise ValueError(f"canvas must be positive, got {canvas}")
        self.height = int(height)
        self.width = int(width)

    def __call__(self, image: Image.Image) -> Image.Image:
        # Median colour of a downscaled copy is cheap and avoids a black border.
        sample = np.asarray(image.resize((32, 32), Image.BILINEAR))
        pad_colour = tuple(int(value) for value in np.median(sample.reshape(-1, sample.shape[-1]), axis=0))
        return ImageOps.pad(image, (self.width, self.height), method=Image.BICUBIC, color=pad_colour)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"ResizePad(canvas=({self.height}, {self.width}))"


class RandomRotate:
    """Small rotation about the centre, filling the corners with the image median colour."""

    def __init__(self, degrees: float) -> None:
        if degrees < 0:
            raise ValueError(f"rotation degrees must be >= 0, got {degrees}")
        self.degrees = float(degrees)

    def __call__(self, image: Image.Image) -> Image.Image:
        if self.degrees == 0:
            return image
        sample = np.asarray(image.resize((16, 16), Image.BILINEAR))
        fill = tuple(int(value) for value in np.median(sample.reshape(-1, sample.shape[-1]), axis=0))
        angle = float(np.random.uniform(-self.degrees, self.degrees))
        return image.rotate(angle, resample=Image.BICUBIC, expand=False, fillcolor=fill)


def build_transform(
    canvas: tuple[int, int],
    train: bool = False,
    hflip: bool = False,
    rotation_degrees: float = 0.0,
    color_jitter: float = 0.0,
) -> T.Compose:
    """Training transform when ``train=True``; deterministic preprocessing otherwise."""
    ops: list = []
    if train:
        if hflip:
            ops.append(T.RandomHorizontalFlip(p=0.5))
        if rotation_degrees > 0:
            ops.append(RandomRotate(rotation_degrees))
        if color_jitter > 0:
            ops.append(T.ColorJitter(brightness=color_jitter, contrast=color_jitter))
    ops.append(ResizePad(canvas))
    ops.append(T.ToTensor())
    ops.append(T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD))
    return T.Compose(ops)


class ClassificationDataset(Dataset):
    """(image, label) pairs resolved through the audited manifest."""

    def __init__(
        self,
        root: str | Path,
        records: dict[str, ManifestRecord],
        ids: list[str],
        canvas: tuple[int, int],
        transform,
        subset: str,
        check_image_size: bool = True,
    ) -> None:
        if subset not in ALLOWED_SPLITS:
            raise ValueError(
                f"subset {subset!r} is not loadable at this milestone (allowed: {ALLOWED_SPLITS}). "
                "The official test split is reserved for the final evaluation."
            )
        missing = [sample_id for sample_id in ids if sample_id not in records]
        if missing:
            raise KeyError(f"{len(missing)} id(s) from the {subset} split are absent from the manifest: {missing[:5]}")
        if not ids:
            raise ValueError(f"split {subset!r} is empty")
        self.root = Path(root)
        self.records = [records[sample_id] for sample_id in ids]
        self.ids = list(ids)
        self.canvas = (int(canvas[0]), int(canvas[1]))
        self.transform = transform
        self.subset = subset
        self.check_image_size = check_image_size

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        record = self.records[index]
        path = self.root / record.image_path
        try:
            with Image.open(path) as image:
                image.load()
                image = image.convert("RGB")
                if self.check_image_size and image.size != (record.width, record.height):
                    raise ValueError(
                        f"{record.sample_id}: image size {image.size} differs from the audited manifest "
                        f"{(record.width, record.height)}; the dataset changed since the audit"
                    )
                pixels = self.transform(image)
        except FileNotFoundError as exc:
            raise FileNotFoundError(f"image missing for sample {record.sample_id}: {path}") from exc

        if pixels.shape != (3, self.canvas[0], self.canvas[1]):
            raise RuntimeError(
                f"{record.sample_id}: transform produced {tuple(pixels.shape)}, expected "
                f"{(3, self.canvas[0], self.canvas[1])}"
            )
        if not torch.isfinite(pixels).all():
            raise RuntimeError(f"{record.sample_id}: transform produced non-finite values")
        return pixels, torch.tensor(float(record.label), dtype=torch.float32)


def _worker_init(worker_id: int) -> None:
    # Deterministic augmentation across runs with the same seed.
    seed = torch.initial_seed() % (2**32)
    np.random.seed(seed + worker_id)
    torch.manual_seed(seed + worker_id)


def build_dataloaders(
    root: str | Path,
    manifest_path: str | Path,
    split_dir: str | Path,
    canvas: tuple[int, int],
    batch_size: int,
    num_workers: int,
    seed: int,
    augmentation: dict | None = None,
    limit_train: int | None = None,
    limit_val: int | None = None,
    device: str = "cpu",
) -> tuple[DataLoader, DataLoader, dict[str, object]]:
    """Train/val loaders plus a small stats dict for logging and run metadata."""
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    augmentation = augmentation or {}

    records = load_manifest(manifest_path)
    train_ids = load_split_ids(split_dir, "train")
    val_ids = load_split_ids(split_dir, "val")

    # Guard: split files must agree with the audited "official split" field.
    for subset, ids in (("train", train_ids), ("val", val_ids)):
        wrong = [sample_id for sample_id in ids if records[sample_id].split != "train"]
        if wrong:
            raise ValueError(
                f"{subset} split contains {len(wrong)} sample(s) that are not part of the official train set "
                f"(e.g. {wrong[:3]}); refusing to train on the reserved test data"
            )

    if limit_train is not None:
        if limit_train <= 0:
            raise ValueError(f"limit_train must be positive, got {limit_train}")
        train_ids = train_ids[:limit_train]
    if limit_val is not None:
        if limit_val <= 0:
            raise ValueError(f"limit_val must be positive, got {limit_val}")
        val_ids = val_ids[:limit_val]

    train_transform = build_transform(canvas, train=True, **augmentation)
    val_transform = build_transform(canvas, train=False, **augmentation)

    train_dataset = ClassificationDataset(root, records, train_ids, canvas, train_transform, "train")
    val_dataset = ClassificationDataset(root, records, val_ids, canvas, val_transform, "val")

    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=device.startswith("cuda"),
        drop_last=False,
        generator=generator,
        worker_init_fn=_worker_init,
        persistent_workers=num_workers > 0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.startswith("cuda"),
        drop_last=False,
        persistent_workers=num_workers > 0,
    )

    train_positives = sum(records[sample_id].label for sample_id in train_ids)
    val_positives = sum(records[sample_id].label for sample_id in val_ids)
    stats: dict[str, object] = {
        "manifest": str(Path(manifest_path)),
        "train_samples": len(train_ids),
        "train_positives": int(train_positives),
        "val_samples": len(val_ids),
        "val_positives": int(val_positives),
        "train_prevalence": train_positives / len(train_ids),
        "val_prevalence": val_positives / len(val_ids),
        "canvas": list(canvas),
        "augmentation": dict(augmentation),
    }
    return train_loader, val_loader, stats
