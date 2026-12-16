"""Dataset, preprocessing and loader behaviour on synthetic panels."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import torch
from PIL import Image

from indvis.classification import (
    ClassificationDataset,
    ResizePad,
    build_dataloaders,
    build_transform,
    load_manifest,
    load_split_ids,
)

CANVAS = (96, 32)


def _dataset(fixture, subset="train", canvas=CANVAS, ids=None, records=None):
    records = records or load_manifest(fixture["manifest"])
    ids = ids or load_split_ids(fixture["splits"], subset)
    transform = build_transform(canvas, train=False)
    return ClassificationDataset(fixture["root"], records, ids, canvas, transform, subset)


def test_manifest_and_split_files_round_trip(tiny_classification_data):
    records = load_manifest(tiny_classification_data["manifest"])
    assert len(records) == 30
    assert len(load_split_ids(tiny_classification_data["splits"], "train")) == 20
    assert len(load_split_ids(tiny_classification_data["splits"], "val")) == 8
    assert sum(record.label for record in records.values()) == 12


def test_dataset_returns_normalised_canvas_tensor(tiny_classification_data):
    dataset = _dataset(tiny_classification_data)
    image, target = dataset[0]
    assert image.shape == (3, CANVAS[0], CANVAS[1])
    assert image.dtype == torch.float32
    assert target.dtype == torch.float32 and float(target) in (0.0, 1.0)
    assert dataset.ids == load_split_ids(tiny_classification_data["splits"], "train")


def test_resize_pad_keeps_aspect_ratio_and_pads_the_short_side():
    rng = np.random.default_rng(0)
    # 40 x 100 (w x h) into a 32 x 96 canvas: scaled to 32 x 80, padded vertically.
    pixels = rng.integers(0, 255, (100, 40, 3), dtype=np.uint8)
    padded = np.asarray(ResizePad(CANVAS)(Image.fromarray(pixels, mode="RGB")))
    assert padded.shape == (CANVAS[0], CANVAS[1], 3)
    varying_rows = int((padded.std(axis=1).max(axis=1) > 1e-6).sum())
    assert 78 <= varying_rows <= 82, f"expected ~80 content rows, got {varying_rows}"


def test_validation_transform_is_deterministic(tiny_classification_data):
    dataset = _dataset(tiny_classification_data, subset="val")
    first, _ = dataset[0]
    second, _ = dataset[0]
    assert np.array_equal(first.numpy(), second.numpy())


def test_hflip_applies_to_training_transform_only(tiny_classification_data):
    records = load_manifest(tiny_classification_data["manifest"])
    ids = load_split_ids(tiny_classification_data["splits"], "train")[:4]
    train_transform = build_transform(CANVAS, train=True, hflip=True)
    dataset = ClassificationDataset(tiny_classification_data["root"], records, ids, CANVAS, train_transform, "train")
    outputs = [dataset[index][0].numpy() for index in range(len(dataset)) for _ in range(8)]
    distinct = {output.tobytes() for output in outputs}
    assert len(distinct) > len(dataset), "hflip should produce more than one version per training sample"


def test_dataset_refuses_the_reserved_test_subset(tiny_classification_data):
    records = load_manifest(tiny_classification_data["manifest"])
    ids = load_split_ids(tiny_classification_data["splits"], "test")
    with pytest.raises(ValueError, match="test split is reserved"):
        ClassificationDataset(
            tiny_classification_data["root"], records, ids, CANVAS, build_transform(CANVAS), "test"
        )


def test_loader_rejects_test_ids_smuggled_into_validation(tiny_classification_data, tmp_path):
    splits_dir = tmp_path / "tampered_splits"
    splits_dir.mkdir()
    for subset in ("train", "val"):
        (splits_dir / f"{subset}.txt").write_text(
            (tiny_classification_data["splits"] / f"{subset}.txt").read_text(encoding="utf-8"), encoding="utf-8"
        )
    test_id = load_split_ids(tiny_classification_data["splits"], "test")[0]
    with open(splits_dir / "val.txt", "a", encoding="utf-8") as handle:
        handle.write(test_id + "\n")

    with pytest.raises(ValueError, match="reserved test data"):
        build_dataloaders(
            root=tiny_classification_data["root"],
            manifest_path=tiny_classification_data["manifest"],
            split_dir=splits_dir,
            canvas=CANVAS,
            batch_size=4,
            num_workers=0,
            seed=0,
        )


def test_image_size_drift_is_detected(tiny_classification_data):
    records = load_manifest(tiny_classification_data["manifest"])
    sample_id = load_split_ids(tiny_classification_data["splits"], "train")[0]
    records[sample_id] = dataclasses.replace(records[sample_id], width=records[sample_id].width + 1)
    dataset = _dataset(tiny_classification_data, records=records, ids=[sample_id])
    with pytest.raises(ValueError, match="differs from the audited manifest"):
        dataset[0]


def test_dataloader_batches_and_limits(tiny_classification_data):
    train_loader, val_loader, stats = build_dataloaders(
        root=tiny_classification_data["root"],
        manifest_path=tiny_classification_data["manifest"],
        split_dir=tiny_classification_data["splits"],
        canvas=CANVAS,
        batch_size=8,
        num_workers=0,
        seed=0,
        limit_train=16,
        limit_val=8,
    )
    images, targets = next(iter(train_loader))
    assert images.shape == (8, 3, CANVAS[0], CANVAS[1])
    assert targets.shape == (8,)
    assert stats["train_samples"] == 16 and stats["val_samples"] == 8
    assert stats["train_positives"] + (stats["train_samples"] - stats["train_positives"]) == 16
