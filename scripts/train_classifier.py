"""Train a binary PASS/FAIL classifier on the audited KolektorSDD2 splits.

Examples (from the repository root):

    # A0 majority baseline: no optimisation, the floor of the metric table
    python scripts/train_classifier.py --config configs/cls_a0_majority.yaml

    # CPU smoke test on a tiny slice (never a reported experiment)
    python scripts/train_classifier.py --config configs/cls_a1_smallcnn.yaml \
        --set train.epochs=1 --limit-train 64 --limit-val 64 --device cpu

    # Real run is launched through Modal (see modal_app.py)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from indvis.config import ConfigError, load_config  # noqa: E402
from indvis.train import TrainPaths, run_training  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="experiment YAML (see configs/)")
    parser.add_argument("--set", dest="overrides", action="append", default=[], help="override key.subkey=value (repeatable)")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--data-root", default="data/raw/KolektorSDD2")
    parser.add_argument("--manifest", default="data/manifests/dataset_manifest.jsonl")
    parser.add_argument("--splits", default="data/splits")
    parser.add_argument("--run-dir", default=None, help="explicit output directory (must not exist)")
    parser.add_argument("--limit-train", type=int, default=None, help="use only the first N training samples (smoke)")
    parser.add_argument("--limit-val", type=int, default=None, help="use only the first N validation samples (smoke)")
    parser.add_argument("--print-config", action="store_true", help="print the effective config and exit")
    return parser.parse_args(argv)


def resolve(path: str | Path) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else REPO_ROOT / candidate


def resolve_device(requested: str) -> str:
    import torch

    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise SystemExit("ERROR: --device cuda requested but CUDA is not available")
    return requested


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        config = load_config(resolve(args.config), overrides=args.overrides)
    except ConfigError as exc:
        print(f"ERROR: invalid config: {exc}", file=sys.stderr)
        return 2

    if args.print_config:
        print(json.dumps(config, indent=2, sort_keys=True))
        return 0

    device = resolve_device(args.device)
    paths = TrainPaths(
        data_root=resolve(args.data_root),
        manifest=resolve(args.manifest),
        splits=resolve(args.splits),
    )
    summary = run_training(
        config,
        paths,
        device=device,
        run_dir=resolve(args.run_dir) if args.run_dir else None,
        limit_train=args.limit_train,
        limit_val=args.limit_val,
    )

    metrics = summary["validation"]
    at = metrics["at_threshold"]
    print("\n=== run summary ===")
    print(f"experiment : {summary['experiment']}")
    print(f"run dir    : {summary['run_dir']}")
    print(f"val AP     : {metrics['average_precision']:.4f}" if metrics["average_precision"] is not None else "val AP     : n/a")
    print(f"val ROC-AUC: {metrics['roc_auc']:.4f}" if metrics["roc_auc"] is not None else "val ROC-AUC: n/a")
    print(
        f"at threshold {at['threshold']:.4f}: precision={at['precision']:.3f} recall={at['recall']:.3f} "
        f"f1={at['f1']:.3f} specificity={at['specificity']:.3f}"
    )
    print(f"confusion  : tp={at['tp']} fp={at['fp']} tn={at['tn']} fn={at['fn']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
