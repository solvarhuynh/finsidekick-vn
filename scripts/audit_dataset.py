"""Audit KolektorSDD2 and write report, manifest, splits and example figures.

Run from the repository root:

    python scripts/audit_dataset.py
    python scripts/audit_dataset.py --show-layout   # structure only, no pixels read

If the dataset is absent the script stops and says exactly what is missing; it
never fabricates statistics.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from indvis import audit, dataset, splits  # noqa: E402  (after sys.path bootstrap)

MISSING_DATA_HELP = """\
Required inputs
  data/KolektorSDD2.zip   official archive from https://www.vicos.si/Downloads/KolektorSDD2/
                          (license: CC BY-NC-SA 4.0, non-commercial, attribution required)
Then run
  python scripts/extract_dataset.py
No statistics were produced.
"""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/dataset.yaml")
    parser.add_argument("--root", default=None, help="override dataset root from the config")
    parser.add_argument("--show-layout", action="store_true", help="print the discovered layout and exit")
    parser.add_argument("--no-figures", action="store_true", help="skip example visualisations")
    parser.add_argument("--strict", action="store_true", help="exit non-zero when anomalies are found")
    return parser.parse_args(argv)


def resolve(path: str | Path) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else REPO_ROOT / candidate


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def split_counts(samples: list[dataset.Sample]) -> dict[str, object]:
    defective = sum(sample.label for sample in samples)
    return {
        "images": len(samples),
        "defective": defective,
        "defect_free": len(samples) - defective,
        "defect_rate": defective / len(samples) if samples else 0.0,
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = yaml.safe_load(resolve(args.config).read_text(encoding="utf-8"))
    dataset_cfg = config["dataset"]
    audit_cfg = config.get("audit", {})
    split_cfg = config.get("splits", {})

    root = resolve(args.root or dataset_cfg["root"]).resolve()

    if args.show_layout:
        try:
            layout = dataset.describe_layout(
                root, dataset_cfg["splits"], dataset_cfg["image_pattern"], dataset_cfg["mask_pattern"]
            )
        except dataset.DatasetLayoutError as exc:
            print(f"ERROR: {exc}\n\n{MISSING_DATA_HELP}", file=sys.stderr)
            return 2
        print(json.dumps(layout, indent=2))
        return 0

    try:
        scan = dataset.scan_dataset(
            root,
            splits=dataset_cfg["splits"],
            image_pattern=dataset_cfg["image_pattern"],
            mask_pattern=dataset_cfg["mask_pattern"],
            mask_threshold=dataset_cfg.get("mask_threshold", 127),
        )
    except dataset.DatasetLayoutError as exc:
        print(f"ERROR: {exc}\n\n{MISSING_DATA_HELP}", file=sys.stderr)
        return 2

    # ------------------------------------------------------------------ audit
    summary = audit.summarize(scan)
    near = audit.near_duplicates(
        scan.all_samples(),
        scan.root,
        size=audit_cfg.get("near_duplicate_size", 32),
        threshold=audit_cfg.get("near_duplicate_cosine", 0.95),
    )
    defective_samples = [sample for sample in scan.all_samples() if sample.label == 1]
    duplicates = {
        "image_groups": audit.exact_duplicate_groups(scan.all_samples(), "image_sha256"),
        # Only defective masks: every defect-free sample ships the same all-zero mask
        # by construction, which is a convention, not evidence of duplication.
        "mask_groups": audit.exact_duplicate_groups(defective_samples, "mask_sha256"),
        "image_hash_shared": audit.cross_split_shared_hashes(scan.all_samples(), "image_sha256"),
        "mask_hash_shared": audit.cross_split_shared_hashes(defective_samples, "mask_sha256"),
    }
    stray_matches = audit.stray_file_matches(scan)

    # ------------------------------------------------------------------ split
    train_samples = scan.samples["train"]
    test_samples = scan.samples["test"]
    groups = splits.union_find_groups(near.within_split_pairs.get("train", []))
    fit_ids, val_ids = splits.stratified_group_split(
        train_samples,
        val_fraction=split_cfg.get("validation_fraction", 0.15),
        seed=split_cfg.get("seed", 42),
        groups=groups,
    )
    train_ids = [sample.sample_id for sample in train_samples]
    if set(fit_ids) & set(val_ids) or set(fit_ids) | set(val_ids) != set(train_ids):
        print("ERROR: internal split invariant violated", file=sys.stderr)
        return 6

    by_id = {sample.sample_id: sample for sample in train_samples}
    subset_counts = {
        "train": split_counts([by_id[sample_id] for sample_id in fit_ids]),
        "val": split_counts([by_id[sample_id] for sample_id in val_ids]),
        "test": split_counts(test_samples),
    }
    split_meta = {
        "seed": split_cfg.get("seed", 42),
        "val_fraction": split_cfg.get("validation_fraction", 0.15),
        "strategy": split_cfg.get("strategy", "stratified-by-label"),
        "n_groups": sum(1 for count in Counter(groups.values()).values() if count > 1),
        "near_duplicate_cosine": near.threshold,
        "counts": subset_counts,
        "source": {"train": "official train (minus val)", "val": "official train", "test": "official test (frozen)"},
    }
    manifest_doc = splits.write_split_manifests(
        {"train": fit_ids, "val": val_ids, "test": [sample.sample_id for sample in test_samples]},
        resolve(split_cfg.get("output_dir", "data/splits")),
        split_meta,
    )

    # --------------------------------------------------------------- artefacts
    manifest = audit.write_manifest_jsonl(
        scan.all_samples(), resolve(audit_cfg.get("manifest", "data/manifests/dataset_manifest.jsonl"))
    )

    figures: dict[str, str] = {}
    if not args.no_figures:
        figures_dir = resolve(audit_cfg.get("figures_dir", "reports/figures"))
        report_dir = resolve(audit_cfg.get("report", "reports/dataset-audit.md")).parent
        for kind, filename in (("defective", "train_defective_examples.png"), ("normal", "train_normal_examples.png")):
            out = audit.plot_examples(
                train_samples,
                scan.root,
                figures_dir / filename,
                n=audit_cfg.get("example_count", 4),
                kind=kind,
                seed=audit_cfg.get("example_seed", 42),
            )
            if out is not None:
                figures[kind] = out.relative_to(report_dir).as_posix()

    archive_path = dataset_cfg.get("archive")
    archive = resolve(archive_path) if archive_path else None
    if archive is not None and not archive.is_file():
        archive = None

    generated_at = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    context = {
        "generated_at": generated_at,
        "dataset": {
            "name": dataset_cfg.get("name", "KolektorSDD2"),
            "root": scan.root.relative_to(REPO_ROOT).as_posix() if scan.root.is_relative_to(REPO_ROOT) else scan.root.as_posix(),
            "archive": archive.relative_to(REPO_ROOT).as_posix() if archive and archive.is_relative_to(REPO_ROOT) else (archive.as_posix() if archive else None),
            "archive_sha256": sha256_file(archive) if archive else None,
            "root_entries": [
                {"name": entry.name, "type": "directory" if entry.is_dir() else "file"}
                for entry in sorted(scan.root.iterdir(), key=lambda p: p.name)
            ],
            "license": dataset_cfg.get("license", ""),
            "citation": dataset_cfg.get("citation", ""),
        },
        "expected": dataset_cfg.get("expected", {}),
        "raw_counts": scan.raw_counts,
        "summary": summary,
        "anomalies": [anomaly.as_dict() for anomaly in scan.anomalies],
        "stray_matches": stray_matches,
        "duplicates": duplicates,
        "near_duplicates": near,
        "splits": split_meta,
        "manifest": manifest,
    }

    report_path = resolve(audit_cfg.get("report", "reports/dataset-audit.md"))
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(audit.render_report(context), encoding="utf-8", newline="\n")

    summary_path = resolve(audit_cfg.get("summary", "data/manifests/dataset_summary.json"))
    audit.write_json(
        {
            "generated_at": generated_at,
            "dataset": context["dataset"],
            "raw_counts": scan.raw_counts,
            "summary": summary,
            "splits": split_meta,
            "manifest": manifest,
            "anomalies": context["anomalies"],
            "stray_matches": stray_matches,
            "duplicates": {
                "image_groups": len(duplicates["image_groups"]),
                "mask_groups": len(duplicates["mask_groups"]),
                "image_hash_shared": duplicates["image_hash_shared"],
                "mask_hash_shared": duplicates["mask_hash_shared"],
            },
            "near_duplicates": {
                "method": near.method,
                "threshold": near.threshold,
                "within_split_pairs": near.n_within,
                "cross_split_pairs": near.n_cross,
                "max_cross_similarity": near.max_cross_similarity,
            },
            "files": {
                "report": report_path.relative_to(REPO_ROOT).as_posix() if report_path.is_relative_to(REPO_ROOT) else report_path.as_posix(),
                "splits": (resolve(split_cfg.get("output_dir", "data/splits")) / "splits.json").as_posix(),
            },
        },
        summary_path,
    )

    # ------------------------------------------------------------------ output
    print(f"KolektorSDD2 audit — {scan.root}")
    for split in sorted(summary["splits"]):
        stats = summary["splits"][split]
        print(f"  {split:5s}: {stats['images']:5d} images, {stats['defective']:4d} defective ({100 * stats['defect_rate']:.2f}%)")
    print(f"  anomalies: {len(scan.anomalies)}")
    print(
        f"  near-duplicates (cosine>={near.threshold}): within={near.n_within} cross={near.n_cross} "
        f"max cross similarity={near.max_cross_similarity:.3f}"
    )
    print(
        "  splits: "
        + ", ".join(f"{name}={subset_counts[name]['images']}" for name in ("train", "val", "test"))
        + f" (val defective={subset_counts['val']['defective']})"
    )
    print(f"  manifest: {audit_cfg.get('manifest')} ({manifest['n_samples']} samples)")
    print(f"  report:   {report_path.relative_to(REPO_ROOT).as_posix()}")
    print(f"  splits:   {manifest_doc['counts']}")

    if args.strict and scan.anomalies:
        print("ERROR: --strict set and anomalies were found", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
