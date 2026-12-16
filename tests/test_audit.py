"""Tests for statistics, duplicate detection and artefact writing (synthetic data)."""

from __future__ import annotations

import json

import pytest

from indvis import audit
from indvis.dataset import scan_dataset


@pytest.fixture
def scan(synthetic_dataset):
    return scan_dataset(synthetic_dataset)


def test_summary_counts_and_id_overlap(scan):
    summary = audit.summarize(scan)
    assert summary["splits"]["train"]["images"] == 11
    assert summary["splits"]["train"]["defective"] == 4
    assert summary["splits"]["train"]["defect_free"] == 7
    assert summary["splits"]["test"]["defective"] == 1
    assert summary["id_overlaps"] == {"test::train": 0}


def test_annotation_stats_only_use_defective_samples(scan):
    stats = audit.annotation_stats(scan.samples["train"])
    assert stats["n_defective"] == 4
    # areas: 160 px, 96 px, two regions (96 + 160 = 256 px), 32 px
    assert stats["area_px"]["min"] == 32
    assert stats["area_px"]["max"] == 256
    assert stats["regions"]["max"] == 2


def test_exact_duplicates_detect_identical_images(scan):
    groups = audit.exact_duplicate_groups(scan.all_samples(), "image_sha256")
    duplicated = sorted({sample.sample_id for group in groups for sample in group if sample.split == "train"})
    assert duplicated == ["10020", "10021"]


def test_cross_split_hash_sharing_is_zero_for_images(scan):
    shared = audit.cross_split_shared_hashes(scan.all_samples(), "image_sha256")
    assert shared == {"test::train": 0}


def test_near_duplicate_detection_finds_the_identical_pair(scan):
    result = audit.near_duplicates(scan.all_samples(), scan.root, size=32, threshold=0.95)
    within_train = {(left, right) for left, right, _ in result.within_split_pairs["train"]}
    assert ("10020", "10021") in within_train
    assert result.n_cross == 0
    assert result.max_cross_similarity < 0.95


def test_stray_files_are_linked_to_their_canonical_sample(scan):
    matches = audit.stray_file_matches(scan)
    assert matches == [{"path": "train/10001 (copy).png", "duplicate_of": "10001", "kind": "image"}]


def test_manifest_jsonl_is_sorted_and_complete(scan, tmp_path):
    path = tmp_path / "manifest.jsonl"
    document = audit.write_manifest_jsonl(scan.all_samples(), path)

    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert document["n_samples"] == len(scan.all_samples()) == len(lines)
    ordering = [(line["split"], int(line["sample_id"])) for line in lines]
    assert ordering == sorted(ordering)
    required = {
        "sample_id",
        "split",
        "image_path",
        "mask_path",
        "label",
        "defect_area_px",
        "defect_fraction",
        "image_sha256",
        "mask_sha256",
    }
    assert required <= set(lines[0])


def test_plot_examples_writes_a_figure(scan, tmp_path):
    pytest.importorskip("matplotlib")
    out = audit.plot_examples(scan.samples["train"], scan.root, tmp_path / "defective.png", n=2, kind="defective")
    assert out is not None and out.is_file() and out.stat().st_size > 0
