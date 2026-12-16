"""KolektorSDD2 discovery, pairing and validation.

Layout observed in the official archive *before* this parser was written:

    <root>/train/<id>.png        RGB part image, ~230 x 630 px
    <root>/train/<id>_GT.png     single-channel mask, values {0, 255}, same size
    <root>/test/<id>.png
    <root>/test/<id>_GT.png
    <root>/split_weakly_*.pyb    author-provided semi-supervised split files

Design consequences:

* Every image ships with a mask; a defect-free part has an all-zero mask.
  The label therefore comes from mask *content*, never from mask presence.
* Names are canonical numeric ids (train 10xxx/11xxx/12xxx, test 2xxxx).
  Files that do not parse are reported as anomalies instead of being dropped
  silently: the real archive contains two Explorer-style duplicates
  (``10301 (copy).png``) that must never enter a manifest.
* Mask geometry is never resized here. A size mismatch is a dataset defect
  worth surfacing; resizing would hide it.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError
from scipy import ndimage as ndi

DEFAULT_IMAGE_PATTERN = r"^(?P<sample_id>\d+)\.png$"
DEFAULT_MASK_PATTERN = r"^(?P<sample_id>\d+)_GT\.png$"
DEFAULT_SPLITS = ("train", "test")
DEFAULT_MASK_THRESHOLD = 127


class DatasetLayoutError(RuntimeError):
    """The directory on disk does not look like KolektorSDD2."""


class ValidationError(RuntimeError):
    """A single image or mask failed validation."""


@dataclass(frozen=True)
class Anomaly:
    """A problem found while scanning the dataset."""

    kind: str
    split: str
    path: str  # POSIX path relative to the dataset root
    detail: str = ""

    def as_dict(self) -> dict[str, str]:
        return {
            "kind": self.kind,
            "split": self.split,
            "path": self.path,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class MaskStats:
    width: int
    height: int
    mode: str
    area_px: int
    fraction: float
    n_regions: int
    values: tuple[int, ...]
    is_binary: bool


@dataclass(frozen=True)
class Sample:
    """One validated (image, mask) pair."""

    sample_id: str
    split: str
    image_path: str  # POSIX path relative to the dataset root
    mask_path: str
    width: int
    height: int
    image_mode: str
    mask_mode: str
    label: int
    defect_area_px: int
    defect_fraction: float
    n_defect_regions: int
    image_sha256: str
    mask_sha256: str

    @property
    def is_defective(self) -> bool:
        return self.label == 1

    def as_dict(self) -> dict[str, object]:
        return {
            "sample_id": self.sample_id,
            "split": self.split,
            "image_path": self.image_path,
            "mask_path": self.mask_path,
            "width": self.width,
            "height": self.height,
            "image_mode": self.image_mode,
            "mask_mode": self.mask_mode,
            "label": self.label,
            "defect_area_px": self.defect_area_px,
            "defect_fraction": self.defect_fraction,
            "n_defect_regions": self.n_defect_regions,
            "image_sha256": self.image_sha256,
            "mask_sha256": self.mask_sha256,
        }


@dataclass(frozen=True)
class SplitDiscovery:
    images: dict[str, Path]
    masks: dict[str, Path]
    unparsed: list[Path]


@dataclass
class DatasetScan:
    root: Path
    samples: dict[str, list[Sample]]
    anomalies: list[Anomaly]
    raw_counts: dict[str, dict[str, int]]

    def all_samples(self) -> list[Sample]:
        return [sample for split in self.samples for sample in self.samples[split]]

    def abs_image(self, sample: Sample) -> Path:
        return self.root / sample.image_path

    def abs_mask(self, sample: Sample) -> Path:
        return self.root / sample.mask_path


def natural_key(value: str) -> tuple[int, str]:
    """Sort ids numerically when they are numeric, lexically otherwise."""
    return (0, value.zfill(20)) if value.isdigit() else (1, value)


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def discover_split(split_dir: Path, image_re: re.Pattern, mask_re: re.Pattern) -> SplitDiscovery:
    """Split one directory into {id: image}, {id: mask} and unmatched files."""
    images: dict[str, Path] = {}
    masks: dict[str, Path] = {}
    unparsed: list[Path] = []
    for path in sorted(split_dir.iterdir(), key=lambda p: p.name):
        if not path.is_file():
            continue
        mask_match = mask_re.match(path.name)
        if mask_match:
            masks[mask_match.group("sample_id")] = path
            continue
        image_match = image_re.match(path.name)
        if image_match:
            images[image_match.group("sample_id")] = path
            continue
        unparsed.append(path)
    return SplitDiscovery(images=images, masks=masks, unparsed=unparsed)


def inspect_image(path: Path) -> tuple[int, int, str]:
    """Return (width, height, mode), raising ValidationError if undecodable."""
    try:
        with Image.open(path) as image:
            image.load()  # forces full decode: catches truncated files
            return image.size[0], image.size[1], image.mode
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValidationError(f"unreadable image: {exc}") from exc


def inspect_mask(
    path: Path,
    expected_size: tuple[int, int] | None = None,
    threshold: int = DEFAULT_MASK_THRESHOLD,
) -> MaskStats:
    """Validate a mask and derive defect statistics from its content."""
    try:
        with Image.open(path) as image:
            image.load()
            mode, size = image.mode, image.size
            array = np.asarray(image)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValidationError(f"unreadable mask: {exc}") from exc

    if array.ndim != 2:
        raise ValidationError(f"mask must be single-channel, got shape {array.shape} (mode={mode})")
    if expected_size is not None and size != expected_size:
        raise ValidationError(f"mask size {size} does not match image size {expected_size}")

    values = tuple(int(value) for value in np.unique(array))
    is_binary = set(values) <= {0, 255}
    defect = array > threshold
    area_px = int(defect.sum())
    n_regions = 0
    if area_px:
        _, n_regions = ndi.label(defect, structure=np.ones((3, 3), dtype=bool))
    return MaskStats(
        width=size[0],
        height=size[1],
        mode=mode,
        area_px=area_px,
        fraction=area_px / float(size[0] * size[1]),
        n_regions=int(n_regions),
        values=values,
        is_binary=is_binary,
    )


def _relative(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def _format_values(values: tuple[int, ...], limit: int = 6) -> str:
    if len(values) <= limit:
        return ", ".join(str(value) for value in values)
    return f"{len(values)} distinct values in [{values[0]}, {values[-1]}]"


def describe_layout(
    root: str | Path,
    splits: Sequence[str] = DEFAULT_SPLITS,
    image_pattern: str = DEFAULT_IMAGE_PATTERN,
    mask_pattern: str = DEFAULT_MASK_PATTERN,
) -> dict[str, object]:
    """Report what is actually on disk, without validating pixels."""
    root = Path(root)
    if not root.is_dir():
        raise DatasetLayoutError(f"dataset root not found: {root}")
    image_re, mask_re = re.compile(image_pattern), re.compile(mask_pattern)
    layout: dict[str, object] = {
        "root": root.as_posix(),
        "root_entries": [
            {"name": entry.name, "type": "directory" if entry.is_dir() else "file"}
            for entry in sorted(root.iterdir(), key=lambda p: p.name)
        ],
        "splits": {},
    }
    split_info: dict[str, dict[str, object]] = {}
    for split in splits:
        split_dir = root / split
        if not split_dir.is_dir():
            split_info[split] = {"present": False}
            continue
        found = discover_split(split_dir, image_re, mask_re)
        split_info[split] = {
            "present": True,
            "images": len(found.images),
            "masks": len(found.masks),
            "unparsed": [path.name for path in found.unparsed],
        }
    layout["splits"] = split_info
    return layout


def scan_dataset(
    root: str | Path,
    splits: Sequence[str] = DEFAULT_SPLITS,
    image_pattern: str = DEFAULT_IMAGE_PATTERN,
    mask_pattern: str = DEFAULT_MASK_PATTERN,
    mask_threshold: int = DEFAULT_MASK_THRESHOLD,
) -> DatasetScan:
    """Discover, pair and validate every sample under ``root``.

    Unreadable or inconsistent files are recorded as anomalies and excluded from
    ``samples``; they are never silently repaired.
    """
    root = Path(root)
    if not root.is_dir():
        raise DatasetLayoutError(
            f"dataset root not found: {root}. Place the official KolektorSDD2 archive at "
            "data/KolektorSDD2.zip and run: python scripts/extract_dataset.py"
        )
    image_re, mask_re = re.compile(image_pattern), re.compile(mask_pattern)

    samples: dict[str, list[Sample]] = {}
    anomalies: list[Anomaly] = []
    raw_counts: dict[str, dict[str, int]] = {}

    for split in splits:
        split_dir = root / split
        if not split_dir.is_dir():
            raise DatasetLayoutError(f"missing split directory: {split_dir}")

        found = discover_split(split_dir, image_re, mask_re)
        raw_counts[split] = {
            "images": len(found.images),
            "masks": len(found.masks),
            "unparsed": len(found.unparsed),
        }

        for path in found.unparsed:
            anomalies.append(
                Anomaly(
                    kind="unparsed_filename",
                    split=split,
                    path=_relative(path, root),
                    detail="does not match the image or mask pattern",
                )
            )
        for sample_id in sorted(set(found.images) - set(found.masks)):
            anomalies.append(
                Anomaly(
                    kind="image_without_mask",
                    split=split,
                    path=_relative(found.images[sample_id], root),
                    detail=f"sample_id={sample_id}",
                )
            )
        for sample_id in sorted(set(found.masks) - set(found.images)):
            anomalies.append(
                Anomaly(
                    kind="mask_without_image",
                    split=split,
                    path=_relative(found.masks[sample_id], root),
                    detail=f"sample_id={sample_id}",
                )
            )

        split_samples: list[Sample] = []
        for sample_id in sorted(set(found.images) & set(found.masks)):
            image_path = found.images[sample_id]
            mask_path = found.masks[sample_id]
            try:
                width, height, image_mode = inspect_image(image_path)
            except ValidationError as exc:
                anomalies.append(
                    Anomaly("unreadable_image", split, _relative(image_path, root), f"sample_id={sample_id}: {exc}")
                )
                continue
            try:
                stats = inspect_mask(mask_path, expected_size=(width, height), threshold=mask_threshold)
            except ValidationError as exc:
                anomalies.append(
                    Anomaly("invalid_mask", split, _relative(mask_path, root), f"sample_id={sample_id}: {exc}")
                )
                continue

            if image_mode != "RGB":
                anomalies.append(
                    Anomaly("non_rgb_image", split, _relative(image_path, root), f"sample_id={sample_id}: mode={image_mode}")
                )
            if not stats.is_binary:
                anomalies.append(
                    Anomaly(
                        "non_binary_mask",
                        split,
                        _relative(mask_path, root),
                        f"sample_id={sample_id}: {_format_values(stats.values)} "
                        f"(binarised at >{mask_threshold})",
                    )
                )

            split_samples.append(
                Sample(
                    sample_id=sample_id,
                    split=split,
                    image_path=_relative(image_path, root),
                    mask_path=_relative(mask_path, root),
                    width=width,
                    height=height,
                    image_mode=image_mode,
                    mask_mode=stats.mode,
                    label=int(stats.area_px > 0),
                    defect_area_px=stats.area_px,
                    defect_fraction=stats.fraction,
                    n_defect_regions=stats.n_regions,
                    image_sha256=sha256_file(image_path),
                    mask_sha256=sha256_file(mask_path),
                )
            )

        samples[split] = sorted(split_samples, key=lambda sample: natural_key(sample.sample_id))

    return DatasetScan(root=root, samples=samples, anomalies=anomalies, raw_counts=raw_counts)
