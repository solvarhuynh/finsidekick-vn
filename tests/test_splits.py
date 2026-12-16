"""Tests for the validation split and split manifests (no dataset needed)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pytest

from indvis.splits import (
    read_split_manifest,
    stratified_group_split,
    union_find_groups,
    write_split_manifests,
)


@dataclass(frozen=True)
class Item:
    sample_id: str
    label: int


def make_items(n_defect_free: int = 100, n_defective: int = 20) -> list[Item]:
    items = [Item(f"1{index:04d}", 0) for index in range(n_defect_free)]
    items += [Item(f"2{index:04d}", 1) for index in range(n_defective)]
    return items


def test_split_is_deterministic_for_a_fixed_seed():
    items = make_items()
    first = stratified_group_split(items, val_fraction=0.15, seed=42)
    second = stratified_group_split(items, val_fraction=0.15, seed=42)
    other = stratified_group_split(items, val_fraction=0.15, seed=7)
    assert first == second
    assert first != other


def test_split_is_disjoint_and_complete():
    items = make_items()
    fit_ids, val_ids = stratified_group_split(items, val_fraction=0.15, seed=42)
    assert set(fit_ids).isdisjoint(val_ids)
    assert set(fit_ids) | set(val_ids) == {item.sample_id for item in items}


def test_split_is_stratified_by_label():
    items = make_items(n_defect_free=100, n_defective=20)
    fit_ids, val_ids = stratified_group_split(items, val_fraction=0.15, seed=42)
    label_of = {item.sample_id: item.label for item in items}
    val_positives = sum(label_of[sample_id] for sample_id in val_ids)
    fit_positives = sum(label_of[sample_id] for sample_id in fit_ids)
    assert val_positives == 3  # round(0.15 * 20)
    assert fit_positives == 17
    assert len(val_ids) >= 15
    assert len(fit_ids) >= 100


def test_union_find_groups_are_transitive():
    groups = union_find_groups([("a", "b"), ("b", "c"), ("d", "e")])
    assert groups["a"] == groups["b"] == groups["c"]
    assert groups["d"] == groups["e"]
    assert groups["a"] != groups["d"]


def test_group_split_keeps_groups_together():
    items = make_items(n_defect_free=40, n_defective=10)
    # pair every sample with its neighbour: a naive random split would separate them
    group_pairs = []
    for first, second in zip(items[::2], items[1::2]):
        group_pairs.append((first.sample_id, second.sample_id))
    groups = union_find_groups(group_pairs)

    fit_ids, val_ids = stratified_group_split(items, val_fraction=0.25, seed=0, groups=groups)
    group_of = {item.sample_id: groups[item.sample_id] for item in items}
    val_groups = {group_of[sample_id] for sample_id in val_ids}
    assert not any(group_of[sample_id] in val_groups for sample_id in fit_ids)
    assert val_ids  # the split still produced a validation subset


def test_val_fraction_must_be_a_fraction():
    with pytest.raises(ValueError):
        stratified_group_split(make_items(), val_fraction=0.0)


def test_duplicate_sample_ids_are_rejected():
    items = [Item("10001", 0), Item("10001", 1)]
    with pytest.raises(ValueError):
        stratified_group_split(items)


def test_manifest_roundtrip(tmp_path: Path):
    payload = {"train": ["10002", "10001"], "val": ["10003"], "test": ["20001"]}
    document = write_split_manifests(payload, tmp_path, {"seed": 42})

    assert document["counts"] == {"train": 2, "val": 1, "test": 1}
    assert read_split_manifest(tmp_path / "train.txt") == ["10001", "10002"]
    assert read_split_manifest(tmp_path / "test.txt") == ["20001"]

    sidecar = json.loads((tmp_path / "splits.json").read_text(encoding="utf-8"))
    assert sidecar["seed"] == 42
    assert set(sidecar["files_sha256"]) == {"train.txt", "val.txt", "test.txt"}
    assert (tmp_path / "train.txt").read_text(encoding="utf-8") == "10001\n10002\n"
