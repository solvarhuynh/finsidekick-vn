"""Binary classification metrics for an imbalanced PASS/FAIL task.

Definitions are stated explicitly because "PR-AUC" is ambiguous:

* ``average_precision`` is the area under the precision-recall curve using
  **step interpolation**: sum over the unique descending score thresholds of
  ``(recall_i - recall_{i-1}) * precision_i``. This is the definition used by
  ``sklearn.metrics.average_precision_score`` and by "AP" in most vision papers.
  It is **not** COCO's 101-point interpolated AP, and **not** the trapezoidal
  area under the PR curve (the trapezoid version is optimistically biased).
* ``roc_auc`` is the Mann-Whitney statistic: the probability that a defective
  sample scores above a defect-free one, with ties counted as half. Computed
  exactly via average ranks.

All thresholds use ``score >= threshold -> positive`` (PASS is the negative
class, i.e. label 0).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from scipy.stats import rankdata

METRIC_NAMES = ("average_precision", "roc_auc", "f1", "recall", "specificity")


def _validate(scores: Sequence[float], labels: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    scores_array = np.asarray(scores, dtype=np.float64).ravel()
    labels_array = np.asarray(labels, dtype=np.int64).ravel()
    if scores_array.shape != labels_array.shape:
        raise ValueError(
            f"scores and labels must have the same length, got {scores_array.shape} and {labels_array.shape}"
        )
    if scores_array.size == 0:
        raise ValueError("empty score/label arrays")
    if not np.all(np.isfinite(scores_array)):
        raise ValueError("scores contain NaN or infinity")
    unknown = np.setdiff1d(np.unique(labels_array), np.array([0, 1]))
    if unknown.size:
        raise ValueError(f"labels must be 0 or 1, found {unknown.tolist()}")
    return scores_array, labels_array


def _safe_div(numerator: float, denominator: float) -> float:
    return float(numerator) / float(denominator) if denominator else 0.0


def average_precision(scores: Sequence[float], labels: Sequence[int]) -> float:
    """Step-interpolated area under the precision-recall curve (sklearn AP)."""
    scores_array, labels_array = _validate(scores, labels)
    n_pos = int(labels_array.sum())
    if n_pos == 0:
        raise ValueError("average_precision is undefined without positive labels")

    order = np.argsort(-scores_array, kind="mergesort")
    sorted_scores = scores_array[order]
    sorted_labels = labels_array[order]

    tp = np.cumsum(sorted_labels)
    fp = np.cumsum(1 - sorted_labels)
    # Keep only the last index of each group of tied scores: a threshold can
    # only include all tied samples or none of them.
    last_of_group = np.r_[np.where(np.diff(sorted_scores) != 0)[0], sorted_scores.size - 1]
    tp_group = tp[last_of_group].astype(np.float64)
    fp_group = fp[last_of_group].astype(np.float64)

    precision = tp_group / (tp_group + fp_group)
    recall = tp_group / n_pos
    recall_prev = np.r_[0.0, recall[:-1]]
    return float(np.sum((recall - recall_prev) * precision))


def roc_auc(scores: Sequence[float], labels: Sequence[int]) -> float:
    """ROC-AUC via the Mann-Whitney U statistic (exact tie handling)."""
    scores_array, labels_array = _validate(scores, labels)
    n_pos = int(labels_array.sum())
    n_neg = int(labels_array.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        raise ValueError("roc_auc is undefined when only one class is present")

    ranks = rankdata(scores_array, method="average")
    rank_sum_pos = float(ranks[labels_array == 1].sum())
    return (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def confusion_at(scores: Sequence[float], labels: Sequence[int], threshold: float) -> dict[str, float]:
    """Confusion counts plus derived rates at a fixed threshold."""
    scores_array, labels_array = _validate(scores, labels)
    predicted = scores_array >= threshold

    tp = int(np.sum(predicted & (labels_array == 1)))
    fp = int(np.sum(predicted & (labels_array == 0)))
    fn = int(np.sum(~predicted & (labels_array == 1)))
    tn = int(np.sum(~predicted & (labels_array == 0)))

    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    specificity = _safe_div(tn, tn + fp)
    f1 = _safe_div(2 * precision * recall, precision + recall)

    return {
        "threshold": float(threshold),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "specificity": specificity,
        "balanced_accuracy": 0.5 * (recall + specificity),
        # False accept: a defective part passed as OK. False reject: a good part
        # failed. Named from the line's perspective, not the label's.
        "false_accept_rate": _safe_div(fn, tp + fn),
        "false_reject_rate": _safe_div(fp, tn + fp),
    }


def candidate_thresholds(scores: Sequence[float]) -> np.ndarray:
    """All distinct scores plus one above the max (the all-negative operating point)."""
    scores_array = np.asarray(scores, dtype=np.float64).ravel()
    unique = np.unique(scores_array)[::-1]
    return np.r_[unique, np.nextafter(unique[0], np.inf)] if unique.size else unique


def select_threshold(
    scores: Sequence[float],
    labels: Sequence[int],
    policy: str = "max_f1",
    recall_target: float = 0.95,
    fixed_threshold: float | None = None,
) -> dict[str, object]:
    """Choose an operating threshold on validation data only.

    Policies:
    * ``max_f1``: largest F1; ties broken by higher recall, then lower threshold.
    * ``recall_floor``: highest specificity subject to ``recall >= recall_target``.
      This is an **illustrative business assumption** (a missed defect costs more
      than a false reject), not a verified factory requirement. If the target is
      unreachable, the most sensitive threshold is returned with ``feasible=False``.
    * ``fixed``: use ``fixed_threshold`` unchanged (used by the majority baseline).
    """
    if policy == "fixed":
        if fixed_threshold is None:
            raise ValueError("policy='fixed' requires fixed_threshold")
        return {"policy": policy, "threshold": float(fixed_threshold), "feasible": True, "recall_target": None}

    scores_array, labels_array = _validate(scores, labels)
    thresholds = candidate_thresholds(scores_array)

    if policy == "max_f1":
        best = None
        for threshold in thresholds:
            stats = confusion_at(scores_array, labels_array, float(threshold))
            key = (stats["f1"], stats["recall"], -float(threshold))
            if best is None or key > best[0]:
                best = (key, stats)
        stats = best[1]
        return {
            "policy": policy,
            "threshold": float(stats["threshold"]),
            "feasible": True,
            "recall_target": None,
            "f1": stats["f1"],
            "recall": stats["recall"],
            "specificity": stats["specificity"],
        }

    if policy == "recall_floor":
        if not 0.0 < recall_target <= 1.0:
            raise ValueError(f"recall_target must be in (0, 1], got {recall_target}")
        best = None
        for threshold in thresholds:
            stats = confusion_at(scores_array, labels_array, float(threshold))
            if stats["recall"] + 1e-12 < recall_target:
                continue
            key = (stats["specificity"], stats["precision"], -float(threshold))
            if best is None or key > best[0]:
                best = (key, stats)
        if best is None:
            stats = confusion_at(scores_array, labels_array, float(thresholds.min()))
            return {
                "policy": policy,
                "threshold": float(stats["threshold"]),
                "feasible": False,
                "recall_target": recall_target,
                "f1": stats["f1"],
                "recall": stats["recall"],
                "specificity": stats["specificity"],
            }
        stats = best[1]
        return {
            "policy": policy,
            "threshold": float(stats["threshold"]),
            "feasible": True,
            "recall_target": recall_target,
            "f1": stats["f1"],
            "recall": stats["recall"],
            "specificity": stats["specificity"],
        }

    raise ValueError(f"unknown threshold policy: {policy!r}")


def bootstrap_ci(
    scores: Sequence[float],
    labels: Sequence[int],
    threshold: float,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, list[float]]:
    """Percentile bootstrap over validation samples at a *frozen* threshold.

    The threshold is not re-selected per resample: the interval describes the
    uncertainty of the metric at the chosen operating point, not of the tuning
    procedure. Resamples containing a single class are skipped (AP is undefined).
    """
    scores_array, labels_array = _validate(scores, labels)
    if n_boot <= 0:
        return {}

    rng = np.random.default_rng(seed)
    values: dict[str, list[float]] = {name: [] for name in METRIC_NAMES}
    n = scores_array.size
    skipped = 0

    for _ in range(n_boot):
        index = rng.integers(0, n, size=n)
        sample_scores = scores_array[index]
        sample_labels = labels_array[index]
        if sample_labels.min() == sample_labels.max():
            skipped += 1
            continue
        stats = confusion_at(sample_scores, sample_labels, threshold)
        values["average_precision"].append(average_precision(sample_scores, sample_labels))
        values["roc_auc"].append(roc_auc(sample_scores, sample_labels))
        values["f1"].append(stats["f1"])
        values["recall"].append(stats["recall"])
        values["specificity"].append(stats["specificity"])

    intervals: dict[str, list[float]] = {}
    for name, samples in values.items():
        if len(samples) < 2:
            continue
        array = np.asarray(samples, dtype=np.float64)
        intervals[name] = [float(np.percentile(array, 2.5)), float(np.percentile(array, 97.5))]
    if skipped:
        intervals["_skipped_resamples"] = [float(skipped), float(skipped)]
    return intervals


def evaluate_predictions(
    scores: Sequence[float],
    labels: Sequence[int],
    *,
    threshold_policy: str = "max_f1",
    recall_target: float = 0.95,
    fixed_threshold: float | None = None,
    bootstrap_n: int = 1000,
    seed: int = 42,
) -> dict[str, object]:
    """Threshold-free metrics + operating point + bootstrap intervals on one split."""
    scores_array, labels_array = _validate(scores, labels)
    n_pos = int(labels_array.sum())
    n_neg = int(labels_array.size - n_pos)

    selection = select_threshold(
        scores_array, labels_array, policy=threshold_policy, recall_target=recall_target, fixed_threshold=fixed_threshold
    )
    threshold = float(selection["threshold"])
    at_threshold = confusion_at(scores_array, labels_array, threshold)

    return {
        "n": int(scores_array.size),
        "positives": n_pos,
        "negatives": n_neg,
        "prevalence": _safe_div(n_pos, scores_array.size),
        "average_precision": average_precision(scores_array, labels_array) if n_pos and n_neg else None,
        "roc_auc": roc_auc(scores_array, labels_array) if n_pos and n_neg else None,
        "threshold_selection": selection,
        "at_threshold": at_threshold,
        "bootstrap_ci_95": bootstrap_ci(scores_array, labels_array, threshold, n_boot=bootstrap_n, seed=seed),
    }


def format_metrics_table(metrics: dict[str, object]) -> str:
    """Compact human-readable summary used in reports and console output."""
    at = metrics["at_threshold"]
    selection = metrics["threshold_selection"]
    lines = [
        f"n={metrics['n']} positives={metrics['positives']} prevalence={metrics['prevalence']:.3f}",
        f"AP={_fmt(metrics['average_precision'])}  ROC-AUC={_fmt(metrics['roc_auc'])}",
        f"threshold[{selection['policy']}]={at['threshold']:.4f}"
        + (f" (recall target {selection['recall_target']}, feasible={selection['feasible']})" if selection.get("recall_target") else ""),
        f"precision={at['precision']:.3f} recall={at['recall']:.3f} f1={at['f1']:.3f} specificity={at['specificity']:.3f}",
        f"balanced_acc={at['balanced_accuracy']:.3f}  FAR={at['false_accept_rate']:.3f}  FRR={at['false_reject_rate']:.3f}",
        f"confusion: tp={at['tp']} fp={at['fp']} tn={at['tn']} fn={at['fn']}",
    ]
    return "\n".join(lines)


def _fmt(value: float | None) -> str:
    return "n/a" if value is None or (isinstance(value, float) and math.isnan(value)) else f"{value:.3f}"
