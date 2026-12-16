"""Experiment configuration: YAML in, validated dict out.

Validation is explicit and fails with the dotted path of the offending key, so a
typo in ``--set train.lr=...`` cannot silently fall back to a default.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import yaml

DEFAULTS: dict = {
    "experiment": "unnamed",
    "seed": 42,
    "model": {"name": "small_cnn", "pretrained": True, "dropout": 0.0},
    "data": {
        "canvas": [448, 160],
        "augmentation": {"hflip": False, "rotation_degrees": 0.0, "color_jitter": 0.0},
        "num_workers": 4,
    },
    "train": {
        "epochs": 20,
        "batch_size": 32,
        "optimizer": "adamw",
        "lr": 3e-4,
        "weight_decay": 1e-4,
        "scheduler": "cosine",
        "patience": 5,
        "amp": True,
        "grad_clip": 0.0,
        "pos_weight": "none",
    },
    "eval": {
        "threshold_policy": "max_f1",
        "recall_target": 0.95,
        "bootstrap_n": 1000,
        "checkpoint_metric": "average_precision",
    },
    "output": {"run_dir": "runs"},
}


class ConfigError(ValueError):
    """Raised when an experiment config is malformed."""


def _merge(base: dict, override: dict) -> dict:
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ConfigError(message)


def validate(config: dict) -> dict:
    """Check every field the pipeline relies on and return the config unchanged."""
    _require(isinstance(config, dict), "config must be a mapping")

    _require(isinstance(config.get("experiment"), str) and config["experiment"], "experiment: non-empty string required")
    _require(isinstance(config.get("seed"), int) and config["seed"] >= 0, "seed: non-negative integer required")

    model = config.get("model", {})
    _require(model.get("name") in ("small_cnn", "resnet18", "majority"), "model.name: one of small_cnn|resnet18|majority")
    _require(isinstance(model.get("pretrained"), bool), "model.pretrained: boolean required")
    _require(0.0 <= float(model.get("dropout", 0.0)) < 1.0, "model.dropout: must be in [0, 1)")

    data = config.get("data", {})
    canvas = data.get("canvas")
    _require(
        isinstance(canvas, list) and len(canvas) == 2 and all(isinstance(value, int) and value > 0 for value in canvas),
        "data.canvas: [height, width] positive integers required",
    )
    if model["name"] != "majority":
        _require(
            canvas[0] % 32 == 0 and canvas[1] % 32 == 0,
            f"data.canvas: both sides must be multiples of 32 for the current architectures, got {canvas}",
        )
    _require(int(data.get("num_workers", 0)) >= 0, "data.num_workers: non-negative integer required")
    augmentation = data.get("augmentation", {})
    _require(isinstance(augmentation, dict), "data.augmentation: mapping required")
    _require(isinstance(augmentation.get("hflip", False), bool), "data.augmentation.hflip: boolean required")
    _require(float(augmentation.get("rotation_degrees", 0.0)) >= 0, "data.augmentation.rotation_degrees: >= 0")
    _require(float(augmentation.get("color_jitter", 0.0)) >= 0, "data.augmentation.color_jitter: >= 0")

    train = config.get("train", {})
    _require(train.get("optimizer") in ("adamw", "sgd"), "train.optimizer: adamw|sgd")
    _require(train.get("scheduler") in ("cosine", "none"), "train.scheduler: cosine|none")
    _require(float(train.get("lr", 0)) > 0, "train.lr: positive float required")
    _require(float(train.get("weight_decay", 0)) >= 0, "train.weight_decay: >= 0")
    _require(int(train.get("batch_size", 0)) > 0, "train.batch_size: positive integer required")
    _require(int(train.get("epochs", -1)) >= 0, "train.epochs: >= 0")
    _require(int(train.get("patience", 0)) >= 1, "train.patience: >= 1")
    _require(isinstance(train.get("amp"), bool), "train.amp: boolean required")
    _require(float(train.get("grad_clip", 0.0)) >= 0, "train.grad_clip: >= 0")
    pos_weight = train.get("pos_weight", "none")
    if not (isinstance(pos_weight, str) or isinstance(pos_weight, (int, float))):
        raise ConfigError("train.pos_weight: 'none' | 'auto' | positive number")
    if isinstance(pos_weight, str):
        _require(pos_weight in ("none", "auto"), "train.pos_weight: 'none' | 'auto' | positive number")
    else:
        _require(float(pos_weight) > 0, "train.pos_weight: positive number required")

    evaluation = config.get("eval", {})
    _require(
        evaluation.get("threshold_policy") in ("max_f1", "recall_floor", "fixed"),
        "eval.threshold_policy: max_f1|recall_floor|fixed",
    )
    _require(0.0 < float(evaluation.get("recall_target", 0.95)) <= 1.0, "eval.recall_target: (0, 1]")
    _require(int(evaluation.get("bootstrap_n", 0)) >= 0, "eval.bootstrap_n: >= 0")

    output = config.get("output", {})
    _require(isinstance(output.get("run_dir", "runs"), str), "output.run_dir: string required")

    if model["name"] == "majority":
        _require(int(train.get("epochs", 0)) == 0, "train.epochs: must be 0 for the majority baseline")
        _require(
            evaluation.get("threshold_policy") == "fixed",
            "eval.threshold_policy: must be 'fixed' for the majority baseline (all-PASS operating point)",
        )
        _require(
            "threshold" in evaluation,
            "eval.threshold: required for the majority baseline (e.g. 0.5, so every sample is predicted PASS)",
        )
    return config


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict:
    """Load YAML, merge over ``DEFAULTS``, apply ``key.subkey=value`` overrides, validate."""
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"config not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ConfigError(f"config root must be a mapping, got {type(raw).__name__}")
    config = _merge(DEFAULTS, raw)

    for override in overrides or []:
        if "=" not in override:
            raise ConfigError(f"override must look like key.subkey=value, got {override!r}")
        dotted, _, value = override.partition("=")
        keys = dotted.strip().split(".")
        target = config
        for key in keys[:-1]:
            if key not in target or not isinstance(target[key], dict):
                raise ConfigError(f"override {override!r}: unknown config section {'.'.join(keys[: keys.index(key) + 1])!r}")
            target = target[key]
        if keys[-1] not in target:
            raise ConfigError(f"override {override!r}: unknown key {dotted.strip()!r}")
        target[keys[-1]] = yaml.safe_load(value)

    return validate(config)


def config_fingerprint(config: dict) -> str:
    """Stable hash of the effective config, recorded in every run."""
    payload = json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()
