"""Tests for discovery, pairing and per-sample validation (synthetic data only)."""

from __future__ import annotations

from collections import Counter

import pytest

from indvis.dataset import DatasetLayoutError, describe_layout, scan_dataset

from conftest import SYNTHETIC_TRAIN_IDS


@pytest.fixture
def scan(synthetic_dataset):
    return scan_dataset(synthetic_dataset)


def test_raw_counts_match_files_on_disk(scan):
    assert scan.raw_counts["train"] == {"images": 14, "masks": 14, "unparsed": 1}
    assert scan.raw_counts["test"] == {"images": 3, "masks": 3, "unparsed": 0}


def test_every_kept_sample_has_an_existing_pair(scan):
    assert [sample.sample_id for sample in scan.samples["train"]] == SYNTHETIC_TRAIN_IDS
    assert [sample.sample_id for sample in scan.samples["test"]] == ["20001", "20002", "20003"]
    for sample in scan.all_samples():
        assert sample.mask_path.endswith("_GT.png")
        assert (scan.root / sample.image_path).is_file()
        assert (scan.root / sample.mask_path).is_file()


def test_labels_and_areas_come_from_mask_content(scan):
    by_id = {sample.sample_id: sample for sample in scan.samples["train"]}

    defective = by_id["10002"]
    assert defective.label == 1
    assert defective.defect_area_px == 160
    assert defective.defect_fraction == pytest.approx(160 / (32 * 96))
    assert defective.n_defect_regions == 1

    two_regions = by_id["10004"]
    assert two_regions.n_defect_regions == 2

    defect_free = by_id["10001"]
    assert defect_free.label == 0
    assert defect_free.defect_area_px == 0
    assert defect_free.defect_fraction == 0.0


def test_non_binary_mask_is_flagged_and_binarised(scan):
    by_id = {sample.sample_id: sample for sample in scan.samples["train"]}
    sample = by_id["10014"]
    assert sample.label == 1
    assert sample.defect_area_px == 32
    kinds = {(anomaly.split, anomaly.kind) for anomaly in scan.anomalies}
    assert ("train", "non_binary_mask") in kinds


def test_anomalies_cover_every_injected_failure(scan):
    counts = Counter(anomaly.kind for anomaly in scan.anomalies)
    assert counts == {
        "unparsed_filename": 1,
        "image_without_mask": 1,
        "mask_without_image": 1,
        "unreadable_image": 1,
        "invalid_mask": 1,
        "non_binary_mask": 1,
    }
    unparsed = [anomaly for anomaly in scan.anomalies if anomaly.kind == "unparsed_filename"]
    assert unparsed[0].path == "train/10001 (copy).png"


def test_excluded_samples_do_not_leak_into_manifest_candidates(scan):
    ids = {sample.sample_id for sample in scan.samples["train"]}
    assert "10009" not in ids  # image without mask
    assert "10010" not in ids  # orphan mask
    assert "10012" not in ids  # corrupt image
    assert "10013" not in ids  # mask size mismatch


def test_describe_layout_reports_structure_without_decoding(synthetic_dataset):
    layout = describe_layout(synthetic_dataset)
    assert layout["splits"]["train"]["images"] == 14
    assert layout["splits"]["train"]["unparsed"] == ["10001 (copy).png"]
    assert layout["splits"]["test"]["masks"] == 3


def test_missing_dataset_raises_actionable_error(tmp_path):
    with pytest.raises(DatasetLayoutError) as excinfo:
        scan_dataset(tmp_path / "does-not-exist")
    assert "extract_dataset.py" in str(excinfo.value)


def test_missing_split_directory_raises(tmp_path):
    (tmp_path / "train").mkdir()
    with pytest.raises(DatasetLayoutError):
        scan_dataset(tmp_path)
