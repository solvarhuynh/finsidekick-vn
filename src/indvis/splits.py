"""Validation split construction for KolektorSDD2.

Policy: the official train/test split is never modified. The official test set
stays untouched and is only used for final reporting. Validation is carved out
of the official *training* set.

Group-aware splitting is supported so that near-duplicate images (should any
exist) cannot straddle fit/validation. On the real dataset the near-duplicate
check finds no such groups, so the split degenerates to a stratified one; the
machinery exists to keep the protocol honest if the check ever changes.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from .dataset import natural_key


def union_find_groups(pairs: Iterable[tuple[str, str]]) -> dict[str, str]:
    """Map every id appearing in ``pairs`` to a connected-component key."""
    parent: dict[str, str] = {}

    def find(node: str) -> str:
        parent.setdefault(node, node)
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for left, right in pairs:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[left_root] = right_root
    return {node: find(node) for node in list(parent)}


def stratified_group_split(
    samples: Sequence,
    val_fraction: float = 0.15,
    seed: int = 42,
    groups: Mapping[str, str] | None = None,
) -> tuple[list[str], list[str]]:
    """Split ``samples`` into (fit_ids, val_ids), stratified by label.

    ``samples`` only needs ``.sample_id`` and ``.label`` attributes. When
    ``groups`` maps sample_id -> group_id, whole groups move together and a group
    is treated as positive if any of its members is defective.
    """
    if not 0.0 < val_fraction < 1.0:
        raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction}")

    group_of = dict(groups or {})
    members: dict[str, list[str]] = {}
    labels: dict[str, int] = {}
    for sample in samples:
        if sample.sample_id in labels:
            raise ValueError(f"duplicate sample_id in split input: {sample.sample_id}")
        labels[sample.sample_id] = int(sample.label)
        members.setdefault(group_of.get(sample.sample_id, sample.sample_id), []).append(sample.sample_id)

    group_label = {group: int(any(labels[sid] for sid in ids)) for group, ids in members.items()}
    rng = random.Random(seed)

    val_ids: list[str] = []
    for cls in sorted(set(group_label.values())):
        group_ids = sorted(group for group, label in group_label.items() if label == cls)
        rng.shuffle(group_ids)  # deterministic: input order is sorted, then seeded
        total = sum(len(members[group]) for group in group_ids)
        target = round(val_fraction * total)

        chosen: list[str] = []
        count = 0
        for group in group_ids:
            if count >= target:
                break
            if count + len(members[group]) >= total:
                break  # never take every group of a class: fit would be empty
            chosen.append(group)
            count += len(members[group])
        if not chosen and len(group_ids) > 1:
            chosen = [group_ids[0]]
        for group in chosen:
            val_ids.extend(members[group])

    val_set = set(val_ids)
    fit_ids = [sample.sample_id for sample in samples if sample.sample_id not in val_set]
    return (
        sorted(fit_ids, key=natural_key),
        sorted(val_ids, key=natural_key),
    )


def write_split_manifests(
    split_ids: Mapping[str, Sequence[str]],
    out_dir: str | Path,
    metadata: Mapping[str, object],
) -> dict[str, object]:
    """Write plain-text id lists plus a JSON sidecar describing how they were made."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    files_sha256: dict[str, str] = {}
    for name in ("train", "val", "test"):
        ids = sorted(split_ids[name], key=natural_key)
        text = "\n".join(ids) + "\n"
        path = out_dir / f"{name}.txt"
        # newline="" prevents Windows \r\n so the hashes are machine-independent
        with open(path, "w", encoding="utf-8", newline="") as handle:
            handle.write(text)
        files_sha256[path.name] = hashlib.sha256(text.encode("utf-8")).hexdigest()

    document = {
        "generated_by": "src/indvis/splits.py",
        "counts": {name: len(split_ids[name]) for name in ("train", "val", "test")},
        **dict(metadata),
        "files_sha256": files_sha256,
    }
    with open(out_dir / "splits.json", "w", encoding="utf-8", newline="") as handle:
        handle.write(json.dumps(document, indent=2, sort_keys=True) + "\n")
    return document


def read_split_manifest(path: str | Path) -> list[str]:
    """Read a ``*.txt`` split manifest written by :func:`write_split_manifests`."""
    text = Path(path).read_text(encoding="utf-8")
    return [line.strip() for line in text.splitlines() if line.strip()]
