"""Synthetic fixtures for the unit tests.

Everything here is generated inside ``tmp_path`` at test time. No value in these
tests comes from the real KolektorSDD2 dataset — real-data numbers exist only in
``reports/dataset-audit.md``, produced by ``scripts/audit_dataset.py``.

The fixture intentionally contains every failure mode the audit must survive:
an image without a mask, an orphan mask, an Explorer-style ``(copy)`` file, a
corrupt image, a mask with the wrong size, and a non-binary mask.
"""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

WIDTH, HEIGHT = 32, 96


def make_image(seed: int, size: tuple[int, int] = (WIDTH, HEIGHT)) -> Image.Image:
    rng = np.random.default_rng(seed)
    pixels = rng.integers(0, 256, (size[1], size[0], 3), dtype=np.uint8)
    return Image.fromarray(pixels, mode="RGB")


def make_mask(
    size: tuple[int, int] = (WIDTH, HEIGHT),
    rects: tuple[tuple[int, int, int, int], ...] = (),
    value: int = 255,
) -> Image.Image:
    array = np.zeros((size[1], size[0]), dtype=np.uint8)
    for x0, y0, x1, y1 in rects:
        array[y0:y1, x0:x1] = value
    return Image.fromarray(array, mode="L")


@pytest.fixture
def synthetic_dataset(tmp_path):
    root = tmp_path / "KolektorSDD2"
    train = root / "train"
    test = root / "test"
    train.mkdir(parents=True)
    test.mkdir()

    def put(split_dir, name: str, image: Image.Image) -> None:
        image.save(split_dir / name)

    # five defect-free samples
    for sample_id in (10001, 10003, 10005, 10007, 10008):
        put(train, f"{sample_id}.png", make_image(sample_id))
        put(train, f"{sample_id}_GT.png", make_mask())

    # defective: one region
    put(train, "10002.png", make_image(10002))
    put(train, "10002_GT.png", make_mask(rects=((4, 10, 12, 30),)))  # 8 x 20 = 160 px
    put(train, "10006.png", make_image(10006))
    put(train, "10006_GT.png", make_mask(rects=((0, 0, 6, 16),)))

    # defective: two separate regions
    put(train, "10004.png", make_image(10004))
    put(train, "10004_GT.png", make_mask(rects=((2, 4, 8, 20), (16, 40, 24, 60))))

    # defect-free mask using a non-binary value (binarised at >127)
    put(train, "10014.png", make_image(10014))
    put(train, "10014_GT.png", make_mask(rects=((1, 1, 9, 5),), value=200))  # 8 x 4 = 32 px

    # image without mask
    put(train, "10009.png", make_image(10009))

    # mask without image
    put(train, "10010_GT.png", make_mask())

    # Explorer-style duplicate of an existing image
    put(train, "10001 (copy).png", make_image(10001))

    # corrupt image, valid mask
    put(train, "10012_GT.png", make_mask())
    (train / "10012.png").write_bytes(b"this is not a png")

    # mask with the wrong geometry
    put(train, "10013.png", make_image(10013))
    put(train, "10013_GT.png", make_mask(size=(30, 90)))

    # byte-identical images under two different ids (near-duplicate probe)
    shared = make_image(9999)
    put(train, "10020.png", shared)
    put(train, "10020_GT.png", make_mask())
    put(train, "10021.png", shared)
    put(train, "10021_GT.png", make_mask())

    # official test split: 3 samples, 1 defective
    put(test, "20001.png", make_image(20001))
    put(test, "20001_GT.png", make_mask())
    put(test, "20002.png", make_image(20002))
    put(test, "20002_GT.png", make_mask(rects=((3, 3, 10, 20),)))
    put(test, "20003.png", make_image(20003))
    put(test, "20003_GT.png", make_mask())

    return root


SYNTHETIC_TRAIN_IDS = [
    "10001",
    "10002",
    "10003",
    "10004",
    "10005",
    "10006",
    "10007",
    "10008",
    "10014",
    "10020",
    "10021",
]


@pytest.fixture
def tiny_classification_data(tmp_path):
    """Miniature classification dataset: manifest + split id-lists + PNG images.

    Defective panels contain a bright square on dark noise so a small CNN can
    actually learn them in a handful of CPU epochs. Sizes vary to exercise the
    aspect-ratio-preserving resize + pad path.
    """
    import json

    root = tmp_path / "data"
    images_dir = root / "images"
    images_dir.mkdir(parents=True)
    splits_dir = tmp_path / "splits"
    splits_dir.mkdir()

    rng = np.random.default_rng(0)
    rows = []
    ids_by_subset = {"train": [], "val": [], "test": []}

    plan = (("train", 20, 8, "1"), ("val", 8, 3, "2"), ("test", 2, 1, "3"))
    for subset, count, positives, prefix in plan:
        for index in range(count):
            sample_id = f"{prefix}{index:04d}"
            label = 1 if index < positives else 0
            width = 30 + index % 5
            height = 92 + index % 9
            pixels = rng.integers(40, 60, (height, width, 3), dtype=np.uint8)
            if label:
                pixels[height // 2 - 6 : height // 2 + 6, width // 2 - 3 : width // 2 + 3] = 230
            Image.fromarray(pixels, mode="RGB").save(images_dir / f"{sample_id}.png")
            rows.append(
                {
                    "sample_id": sample_id,
                    "split": "test" if subset == "test" else "train",
                    "image_path": f"images/{sample_id}.png",
                    "mask_path": "",
                    "width": width,
                    "height": height,
                    "label": label,
                    "defect_area_px": 144 if label else 0,
                }
            )
            ids_by_subset[subset].append(sample_id)

    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    for subset, ids in ids_by_subset.items():
        (splits_dir / f"{subset}.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")

    return {
        "root": root,
        "manifest": manifest,
        "splits": splits_dir,
        "train_ids": ids_by_subset["train"],
        "val_ids": ids_by_subset["val"],
        "test_ids": ids_by_subset["test"],
    }
