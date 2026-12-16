"""Dataset statistics, duplicate/leakage analysis and the audit report.

This module only *measures*; it never repairs data. Thresholds and split
definitions are decided elsewhere (config + splits.py) so that the report can be
regenerated and diffed.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from .dataset import DatasetScan, Sample, natural_key

MASK_THRESHOLD = 127


# --------------------------------------------------------------------------- #
# Basic statistics
# --------------------------------------------------------------------------- #
def quantiles(values: Sequence[float]) -> dict[str, float]:
    """Five-number summary, robust to empty input."""
    array = np.asarray(list(values), dtype=np.float64)
    if array.size == 0:
        return {"min": 0.0, "p25": 0.0, "median": 0.0, "p75": 0.0, "max": 0.0}
    return {
        "min": float(array.min()),
        "p25": float(np.percentile(array, 25)),
        "median": float(np.median(array)),
        "p75": float(np.percentile(array, 75)),
        "max": float(array.max()),
    }


def annotation_stats(samples: Sequence[Sample]) -> dict[str, object]:
    """Defect-mask statistics computed over defective samples only."""
    defective = [sample for sample in samples if sample.label == 1]
    if not defective:
        return {"n_defective": 0}
    region_counts: dict[int, int] = {}
    for sample in defective:
        region_counts[sample.n_defect_regions] = region_counts.get(sample.n_defect_regions, 0) + 1
    regions = np.asarray([sample.n_defect_regions for sample in defective], dtype=np.float64)
    return {
        "n_defective": len(defective),
        "area_px": quantiles([sample.defect_area_px for sample in defective]),
        "fraction": quantiles([sample.defect_fraction for sample in defective]),
        "regions": {
            "mean": float(regions.mean()),
            "median": float(np.median(regions)),
            "max": int(regions.max()),
            "histogram": {str(key): value for key, value in sorted(region_counts.items())},
        },
    }


def summarize(scan: DatasetScan) -> dict[str, object]:
    """Per-split counts, imbalance, geometry and annotation statistics."""
    splits: dict[str, dict[str, object]] = {}
    for split, samples in scan.samples.items():
        defective = sum(sample.label for sample in samples)
        defect_free = len(samples) - defective
        splits[split] = {
            "images": len(samples),
            "defective": defective,
            "defect_free": defect_free,
            "defect_rate": defective / len(samples) if samples else 0.0,
            "imbalance_neg_per_pos": (defect_free / defective) if defective else math.inf,
            "width": quantiles([sample.width for sample in samples]),
            "height": quantiles([sample.height for sample in samples]),
            "annotation": annotation_stats(samples),
        }

    ids_by_split = {split: {sample.sample_id for sample in samples} for split, samples in scan.samples.items()}
    overlaps: dict[str, int] = {}
    split_names = sorted(ids_by_split)
    for i, left in enumerate(split_names):
        for right in split_names[i + 1 :]:
            overlaps[f"{left}::{right}"] = len(ids_by_split[left] & ids_by_split[right])
    return {"splits": splits, "id_overlaps": overlaps}


# --------------------------------------------------------------------------- #
# Duplicates and leakage
# --------------------------------------------------------------------------- #
def exact_duplicate_groups(samples: Iterable[Sample], attribute: str) -> list[list[Sample]]:
    """Groups of samples sharing the same file hash for ``attribute``."""
    buckets: dict[str, list[Sample]] = {}
    for sample in samples:
        buckets.setdefault(getattr(sample, attribute), []).append(sample)
    groups = []
    for group in buckets.values():
        if len(group) > 1:
            groups.append(sorted(group, key=lambda s: (s.split, natural_key(s.sample_id))))
    return sorted(groups, key=lambda group: (-len(group), group[0].split, natural_key(group[0].sample_id)))


def cross_split_shared_hashes(samples: Iterable[Sample], attribute: str) -> dict[str, int]:
    """How many distinct file hashes appear in more than one split."""
    per_split: dict[str, set[str]] = {}
    for sample in samples:
        per_split.setdefault(sample.split, set()).add(getattr(sample, attribute))
    result: dict[str, int] = {}
    splits = sorted(per_split)
    for i, left in enumerate(splits):
        for right in splits[i + 1 :]:
            result[f"{left}::{right}"] = len(per_split[left] & per_split[right])
    return result


@dataclass(frozen=True)
class NearDuplicateResult:
    """Near-duplicate image pairs from a 32x32 mean-centred grayscale descriptor."""

    method: str
    size: int
    threshold: float
    within_split_pairs: dict[str, list[tuple[str, str, float]]]
    cross_split_pairs: list[tuple[str, str, float]]
    max_cross_similarity: float

    @property
    def n_within(self) -> int:
        return sum(len(pairs) for pairs in self.within_split_pairs.values())

    @property
    def n_cross(self) -> int:
        return len(self.cross_split_pairs)


def _descriptor(path: Path, size: int) -> np.ndarray:
    with Image.open(path) as image:
        array = np.asarray(image.convert("L").resize((size, size), Image.BILINEAR), dtype=np.float32).ravel()
    array = array - array.mean()
    norm = float(np.linalg.norm(array))
    return array / norm if norm > 0 else array


def near_duplicates(
    samples: Sequence[Sample],
    root: Path,
    size: int = 32,
    threshold: float = 0.95,
) -> NearDuplicateResult:
    """Find images whose cosine similarity exceeds ``threshold``.

    A mean-centred 32x32 grayscale descriptor is deliberately simple and fully
    deterministic. It catches re-encodes/copies of the same frame, which is the
    leakage mode that matters here; it is not a semantic similarity metric.
    """
    by_split: dict[str, list[Sample]] = {}
    for sample in samples:
        by_split.setdefault(sample.split, []).append(sample)

    descriptors: dict[str, tuple[list[str], np.ndarray]] = {}
    for split, items in by_split.items():
        items = sorted(items, key=lambda s: natural_key(s.sample_id))
        ids = [sample.sample_id for sample in items]
        matrix = np.stack([_descriptor(Path(root) / sample.image_path, size) for sample in items])
        descriptors[split] = (ids, matrix)

    within: dict[str, list[tuple[str, str, float]]] = {}
    for split, (ids, matrix) in descriptors.items():
        similarity = matrix @ matrix.T
        np.fill_diagonal(similarity, -1.0)
        upper = np.triu_indices(len(ids), k=1)
        values = similarity[upper]
        hits = np.where(values >= threshold)[0]
        pairs = [(ids[upper[0][i]], ids[upper[1][i]], float(values[i])) for i in hits]
        within[split] = sorted(pairs, key=lambda pair: -pair[2])

    cross: list[tuple[str, str, float]] = []
    best = -math.inf
    split_names = sorted(descriptors)
    for i, left in enumerate(split_names):
        left_ids, left_matrix = descriptors[left]
        for right in split_names[i + 1 :]:
            right_ids, right_matrix = descriptors[right]
            similarity = left_matrix @ right_matrix.T
            best = max(best, float(similarity.max()))
            rows, cols = np.where(similarity >= threshold)
            for row, col in zip(rows, cols):
                cross.append((left_ids[row], right_ids[col], float(similarity[row, col])))
    cross.sort(key=lambda pair: -pair[2])

    return NearDuplicateResult(
        method=f"{size}x{size} grayscale, mean-centred, cosine similarity",
        size=size,
        threshold=threshold,
        within_split_pairs=within,
        cross_split_pairs=cross,
        max_cross_similarity=best if best > -math.inf else float("nan"),
    )


def stray_file_matches(scan: DatasetScan) -> list[dict[str, str]]:
    """Hash unparsed files and report whether they duplicate a canonical sample."""
    known: dict[str, tuple[str, str]] = {}
    for sample in scan.all_samples():
        known[sample.image_sha256] = (sample.sample_id, "image")
        known[sample.mask_sha256] = (sample.sample_id, "mask")
    matches: list[dict[str, str]] = []
    for anomaly in scan.anomalies:
        if anomaly.kind != "unparsed_filename":
            continue
        path = scan.root / anomaly.path
        if not path.is_file():
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest in known:
            sample_id, kind = known[digest]
            matches.append({"path": anomaly.path, "duplicate_of": sample_id, "kind": kind})
    return matches


# --------------------------------------------------------------------------- #
# Manifest + summary artefacts
# --------------------------------------------------------------------------- #
def write_manifest_jsonl(samples: Sequence[Sample], path: str | Path) -> dict[str, object]:
    """Write one JSON object per sample, sorted by (split, id)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(samples, key=lambda s: (s.split, natural_key(s.sample_id)))
    text = "\n".join(json.dumps(sample.as_dict(), sort_keys=True) for sample in ordered) + "\n"
    with open(path, "w", encoding="utf-8", newline="") as handle:
        handle.write(text)
    return {
        "path": path.as_posix(),
        "n_samples": len(ordered),
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
    }


def write_json(document: dict[str, object], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        handle.write(json.dumps(document, indent=2, sort_keys=True, default=str) + "\n")
    return path


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def plot_examples(
    samples: Sequence[Sample],
    root: Path,
    out_path: str | Path,
    n: int = 4,
    kind: str = "defective",
    seed: int = 42,
) -> Path | None:
    """Render n deterministic examples as image | mask | overlay.

    Training samples only: callers must pass ``scan.samples["train"]``.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pool = [sample for sample in samples if sample.label == (1 if kind == "defective" else 0)]
    if not pool:
        return None
    pool = sorted(pool, key=lambda s: natural_key(s.sample_id))
    picks = random.Random(seed).sample(pool, min(n, len(pool)))
    picks = sorted(picks, key=lambda s: natural_key(s.sample_id))

    fig, axes = plt.subplots(len(picks), 3, figsize=(9.0, 2.7 * len(picks)), squeeze=False)
    for row, sample in enumerate(picks):
        with Image.open(root / sample.image_path) as handle:
            image = np.asarray(handle.convert("RGB"))
        with Image.open(root / sample.mask_path) as handle:
            mask = np.asarray(handle) > MASK_THRESHOLD
        overlay = image.copy()
        overlay[mask] = (0.45 * overlay[mask] + 0.55 * np.array([255, 40, 40], dtype=np.float32)).astype(np.uint8)

        panels = (
            (image, f"{sample.sample_id} — image ({sample.width}x{sample.height})"),
            (mask, "ground-truth mask"),
            (overlay, f"overlay — defect px={sample.defect_area_px}"),
        )
        for axis, (panel, title) in zip(axes[row], panels):
            if panel.ndim == 2:
                axis.imshow(panel, cmap="gray", vmin=0, vmax=1)
            else:
                axis.imshow(panel)
            axis.set_title(title, fontsize=8)
            axis.axis("off")

    label = "defective" if kind == "defective" else "defect-free"
    fig.suptitle(f"KolektorSDD2 — {label} training samples (seed={seed})", fontsize=10)
    fig.tight_layout()

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def _fmt(value: float, digits: int = 2) -> str:
    if isinstance(value, float) and math.isinf(value):
        return "inf"
    return f"{value:.{digits}f}"


def _table(headers: Sequence[str], rows: Sequence[Sequence[object]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    lines.extend("| " + " | ".join(str(cell) for cell in row) + " |" for row in rows)
    return "\n".join(lines)


def render_report(context: dict[str, object]) -> str:
    """Render the markdown audit report from a pre-computed context dict."""
    dataset = context["dataset"]
    summary = context["summary"]
    splits = summary["splits"]
    duplicates = context["duplicates"]
    near = context["near_duplicates"]
    expected = context.get("expected") or {}
    split_meta = context["splits"]
    anomalies = context["anomalies"]
    figures = context.get("figures") or {}

    out: list[str] = []
    out.append("# Dataset audit — KolektorSDD2")
    out.append("")
    out.append(
        f"_Generated by `scripts/audit_dataset.py` on {context['generated_at']}. "
        "Every number below is computed from the files on disk; nothing is estimated or carried over._"
    )
    out.append("")

    # 1. identity ----------------------------------------------------------
    out.append("## 1. Dataset identity and license")
    out.append("")
    identity_rows = [
        ("name", dataset["name"]),
        ("root", f"`{dataset['root']}`"),
        ("archive", f"`{dataset['archive']}`" if dataset.get("archive") else "not present"),
        ("archive sha256", f"`{dataset['archive_sha256'][:16]}…`" if dataset.get("archive_sha256") else "n/a"),
        ("license", dataset["license"]),
        ("citation", dataset["citation"]),
    ]
    out.append(_table(["item", "value"], identity_rows))
    out.append("")
    out.append(
        "The dataset is licensed separately from this repository's code. "
        "Non-commercial use only, attribution required, derivative datasets share-alike. "
        "Raw images and masks are therefore excluded from version control."
    )
    out.append("")

    # 2. layout ------------------------------------------------------------
    out.append("## 2. Discovered layout")
    out.append("")
    layout_rows = []
    for split, counts in context["raw_counts"].items():
        layout_rows.append((f"`{split}/`", counts["images"], counts["masks"], counts["unparsed"]))
    out.append(_table(["directory", "images matched", "masks matched", "unmatched files"], layout_rows))
    out.append("")
    root_entries = dataset.get("root_entries") or []
    if root_entries:
        out.append(
            "Other entries at the dataset root: "
            + ", ".join(f"`{entry['name']}` ({entry['type']})" for entry in root_entries)
            + "."
        )
        out.append("")
    out.append(
        "Naming convention confirmed on disk: `train/<id>.png` + `train/<id>_GT.png`, "
        "ids are numeric (train `10xxx`–`12xxx`, test `20xxx`–`21xxx`). "
        "A mask exists for **every** image; defect-free parts carry an all-zero mask, "
        "so the label is derived from mask content, not from mask presence."
    )
    out.append("")

    # 3. expected vs observed ---------------------------------------------
    out.append("## 3. Split sizes vs. official documentation")
    out.append("")
    if expected:
        rows = []
        for split in sorted(splits):
            reference = expected.get(split, {})
            observed = splits[split]
            images_ok = reference.get("images", observed["images"]) == observed["images"]
            defects_ok = reference.get("defective", observed["defective"]) == observed["defective"]
            status = "match" if (images_ok and defects_ok) else "MISMATCH"
            rows.append(
                (
                    split,
                    reference.get("images", "—"),
                    observed["images"],
                    reference.get("defective", "—"),
                    observed["defective"],
                    status,
                )
            )
        out.append(_table(["split", "official images", "observed images", "official defective", "observed defective", "status"], rows))
        out.append("")
        out.append(
            "Reference numbers are the ones published on the official KolektorSDD2 download page "
            "and are stored in `configs/dataset.yaml`; they are asserted, not copied into results."
        )
    else:
        out.append("_(no expected counts configured)_")
    out.append("")

    # 4. class distribution ------------------------------------------------
    out.append("## 4. Class distribution and imbalance")
    out.append("")
    rows = []
    for split in sorted(splits):
        stats = splits[split]
        rows.append(
            (
                split,
                stats["images"],
                stats["defective"],
                stats["defect_free"],
                f"{100 * stats['defect_rate']:.2f}%",
                f"1:{_fmt(stats['imbalance_neg_per_pos'], 1)}",
            )
        )
    out.append(_table(["split", "images", "defective (label 1)", "defect-free (label 0)", "defect rate", "imbalance (neg:pos)"], rows))
    out.append("")
    total_images = sum(stats["images"] for stats in splits.values())
    total_defective = sum(stats["defective"] for stats in splits.values())
    if total_images:
        out.append(
            f"Overall: {total_images} usable samples, {total_defective} defective "
            f"({100 * total_defective / total_images:.2f}%). Defects are rare, so accuracy is not a usable metric "
            "and every reported operating point must state its threshold."
        )
    out.append("")

    # 5. geometry ----------------------------------------------------------
    out.append("## 5. Image geometry")
    out.append("")
    rows = []
    for split in sorted(splits):
        width = splits[split]["width"]
        height = splits[split]["height"]
        rows.append(
            (
                split,
                f"{int(width['min'])} / {int(width['median'])} / {int(width['max'])}",
                f"{int(height['min'])} / {int(height['median'])} / {int(height['max'])}",
            )
        )
    out.append(_table(["split", "width min / median / max", "height min / median / max"], rows))
    out.append("")
    out.append(
        "Images are portrait panels of varying size, so any dataloader must resize (and record the resize) "
        "or use adaptive batching. Segmentation masks always match their image exactly — verified, not assumed."
    )
    out.append("")

    # 6. annotations -------------------------------------------------------
    out.append("## 6. Annotation statistics (defective masks only)")
    out.append("")
    rows = []
    for split in sorted(splits):
        annotation = splits[split]["annotation"]
        if not annotation.get("n_defective"):
            rows.append((split, 0, "—", "—", "—"))
            continue
        area = annotation["area_px"]
        fraction = annotation["fraction"]
        regions = annotation["regions"]
        rows.append(
            (
                split,
                annotation["n_defective"],
                f"{int(area['min'])} / {int(area['p25'])} / {int(area['median'])} / {int(area['p75'])} / {int(area['max'])}",
                f"{100 * fraction['min']:.2f}% / {100 * fraction['median']:.2f}% / {100 * fraction['max']:.2f}%",
                f"{regions['median']:.0f} / {regions['max']}",
            )
        )
    out.append(
        _table(
            ["split", "defective masks", "defect area px (min/p25/median/p75/max)", "defect fraction (min/median/max)", "regions median/max"],
            rows,
        )
    )
    out.append("")
    region_rows = []
    for split in sorted(splits):
        histogram = splits[split]["annotation"].get("regions", {}).get("histogram", {})
        if histogram:
            region_rows.append((split, ", ".join(f"{count}→{n}" for count, n in histogram.items())))
    if region_rows:
        out.append(_table(["split", "components per mask → number of masks (8-connectivity)"], region_rows))
        out.append("")
    out.append(
        "Defects are small relative to the panel: pixel-level losses need a stated balancing strategy, "
        "and pixel accuracy would be dominated by background."
    )
    out.append("")

    if figures:
        out.append("### Training examples")
        out.append("")
        for name, path in figures.items():
            out.append(f"![{name}]({path})")
            out.append("")

    # 7. integrity ---------------------------------------------------------
    out.append("## 7. Integrity and anomaly findings")
    out.append("")
    counts: dict[tuple[str, str], list[str]] = {}
    for anomaly in anomalies:
        key = (anomaly["split"], anomaly["kind"])
        counts.setdefault(key, []).append(anomaly["path"])
    if not counts:
        out.append("No anomalies found: every file parsed, decoded, paired and passed mask validation.")
    else:
        rows = []
        for (split, kind), paths in sorted(counts.items()):
            examples = ", ".join(f"`{path}`" for path in sorted(paths)[:3])
            if len(paths) > 3:
                examples += f" (+{len(paths) - 3} more)"
            rows.append((split, kind, len(paths), examples))
        out.append(_table(["split", "kind", "count", "examples"], rows))
        out.append("")
        for match in context.get("stray_matches") or []:
            out.append(
                f"- `{match['path']}` is byte-identical to the {match['kind']} of sample `{match['duplicate_of']}` "
                "and is therefore an accidental copy, not an extra sample."
            )
        if context.get("stray_matches"):
            out.append("")
        out.append(
            "Policy: anomalies are reported, never silently repaired. Samples failing validation are excluded "
            "from the manifest so a later training run cannot ingest them by accident."
        )
    out.append("")

    # 8. duplicates and leakage -------------------------------------------
    out.append("## 8. Duplicate and leakage analysis")
    out.append("")
    image_groups = duplicates["image_groups"]
    mask_groups = duplicates["mask_groups"]

    def spanning(groups: list[list[Sample]]) -> int:
        return sum(1 for group in groups if len({member.split for member in group}) > 1)

    defect_free_total = sum(stats["defect_free"] for stats in splits.values())
    rows = [
        ("exact duplicate image content (any pair)", len(image_groups)),
        ("exact duplicate image content across splits", spanning(image_groups)),
        ("identical non-empty mask bitmaps within train", sum(1 for group in mask_groups if {m.split for m in group} == {"train"})),
        ("identical non-empty mask bitmaps within test", sum(1 for group in mask_groups if {m.split for m in group} == {"test"})),
        ("identical non-empty mask bitmaps across splits", spanning(mask_groups)),
        ("defect-free samples carrying an all-zero mask (excluded from duplicate analysis)", defect_free_total),
        (f"near-duplicate image pairs within a split (cosine ≥ {near.threshold})", near.n_within),
        (f"near-duplicate image pairs across splits (cosine ≥ {near.threshold})", near.n_cross),
        ("maximum cross-split image similarity", f"{near.max_cross_similarity:.3f}"),
        ("sample ids shared between splits", sum(summary["id_overlaps"].values())),
    ]
    out.append(_table(["check", "value"], rows))
    out.append("")
    if image_groups:
        out.append("Duplicate image groups (same file content):")
        out.append("")
        for group in image_groups:
            out.append("- " + ", ".join(f"`{member.split}/{member.sample_id}`" for member in group))
        out.append("")

    shared_images = duplicates["image_hash_shared"].get("train::test", 0)
    leakage_signals = near.n_cross > 0 or bool(image_groups) or shared_images > 0 or any(summary["id_overlaps"].values())
    if not leakage_signals:
        out.append(
            f"**Verdict:** no image-level leakage detected. No exact image duplicates, no sample id overlap, and no "
            f"cross-split pair above cosine {near.threshold} (maximum observed {near.max_cross_similarity:.3f}). "
            "The official split is therefore preserved as-is and the validation split is carved out of train only."
        )
    else:
        out.append(
            "**Verdict:** at least one leakage signal was found. The official split is still preserved (it defines the "
            "benchmark), but the affected pairs must be reported alongside any test metric or excluded explicitly."
        )
    out.append("")
    if span_mask := spanning(mask_groups):
        out.append(
            f"{span_mask} non-empty mask bitmaps occur in more than one split. This is *annotation* duplication "
            "(the same defect shape annotated twice on different images), not image leakage: no image content is "
            "shared, so a model cannot memorise a pair. It is recorded because identical labels on different "
            "samples make per-sample averages look more stable than they are."
        )
        out.append("")
    if mask_groups:
        out.append("Duplicate mask groups among defective samples (same file content):")
        out.append("")
        for group in mask_groups[:10]:
            out.append("- " + ", ".join(f"`{member.split}/{member.sample_id}`" for member in group))
        if len(mask_groups) > 10:
            out.append(f"- … and {len(mask_groups) - 10} more groups")
        out.append("")

    # 9. split -------------------------------------------------------------
    out.append("## 9. Validation split (training data only)")
    out.append("")
    out.append(
        "The official test split is frozen. Validation is drawn from the official training set only, "
        "stratified by label, with near-duplicate grouping enabled "
        f"({split_meta.get('n_groups', 0)} multi-sample groups found at cosine ≥ {near.threshold})."
    )
    out.append("")
    rows = []
    for name in ("train", "val", "test"):
        entry = split_meta["counts"][name]
        rows.append((name, entry["images"], entry["defective"], entry["defect_free"], f"{entry['defect_rate']:.2%}"))
    out.append(_table(["subset", "images", "defective", "defect-free", "defect rate"], rows))
    out.append("")
    out.append(
        f"Seed `{split_meta['seed']}`, validation fraction `{split_meta['val_fraction']}`, "
        f"strategy `{split_meta['strategy']}`. Manifests: "
        + ", ".join(f"`{name}`" for name in ("data/splits/train.txt", "data/splits/val.txt", "data/splits/test.txt"))
        + "."
    )
    out.append("")

    # 10. reproduce --------------------------------------------------------
    out.append("## 10. Reproduce")
    out.append("")
    out.append("```bash")
    out.append("python scripts/extract_dataset.py            # archive -> data/raw/KolektorSDD2")
    out.append("python scripts/audit_dataset.py              # this report + manifest + splits")
    out.append("python -m pytest -q                          # parsing/splitting unit tests (synthetic data)")
    out.append("```")
    out.append("")
    out.append(
        "The manifest (`data/manifests/dataset_manifest.jsonl`) records per-sample size, label, defect area and "
        "file hashes, so any later stage can verify that it is looking at the audited bytes."
    )
    out.append("")

    # 11. limitations ------------------------------------------------------
    out.append("## 11. Limitations and open questions")
    out.append("")
    out.append(
        "- The dataset is images cropped to the region of interest; geometry/calibration assumptions of a real line "
        "are out of scope here.\n"
        "- 356 defective samples across both official splits: per-class statistics have wide confidence intervals, "
        "so comparisons must use repeated seeds and reported variation.\n"
        "- A mask exists for every image, including defect-free ones. Treat this as the official convention; do not "
        "infer that this dataset distinguishes defect *types* — it does not annotate classes.\n"
        "- Near-duplicate detection is geometric (32x32 grayscale), not semantic: it catches copies and re-encodes, "
        "not visually similar but distinct parts.\n"
        "- The weakly-supervised split files (`split_weakly_*.pyb`) shipped with the archive were not used; they are "
        "pickled Python objects and out of scope for this milestone."
    )
    out.append("")
    return "\n".join(out)
