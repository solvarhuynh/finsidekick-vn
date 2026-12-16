"""Metric definitions, threshold selection and bootstrap behaviour."""

from __future__ import annotations

import numpy as np
import pytest

from indvis.metrics import (
    average_precision,
    confusion_at,
    evaluate_predictions,
    roc_auc,
    select_threshold,
)


def test_perfect_separation_scores_one():
    scores = [0.9, 0.8, 0.2, 0.1]
    labels = [1, 1, 0, 0]
    assert average_precision(scores, labels) == pytest.approx(1.0)
    assert roc_auc(scores, labels) == pytest.approx(1.0)
    stats = confusion_at(scores, labels, 0.5)
    assert (stats["tp"], stats["fp"], stats["tn"], stats["fn"]) == (2, 0, 2, 0)
    assert stats["false_accept_rate"] == 0.0
    assert stats["false_reject_rate"] == 0.0
    assert stats["f1"] == 1.0


def test_constant_scores_equal_prevalence():
    # With no ranking ability, AP collapses to the positive rate and AUC to 0.5.
    scores = [0.5] * 8
    labels = [1, 1, 0, 0, 0, 0, 0, 0]
    assert average_precision(scores, labels) == pytest.approx(0.25)
    assert roc_auc(scores, labels) == pytest.approx(0.5)


def test_confusion_counts_and_rates_on_known_example():
    scores = [0.9, 0.6, 0.4, 0.3]
    labels = [1, 0, 1, 0]
    stats = confusion_at(scores, labels, 0.5)
    assert (stats["tp"], stats["fp"], stats["tn"], stats["fn"]) == (1, 1, 1, 1)
    assert stats["precision"] == pytest.approx(0.5)
    assert stats["recall"] == pytest.approx(0.5)
    assert stats["specificity"] == pytest.approx(0.5)
    assert stats["balanced_accuracy"] == pytest.approx(0.5)
    assert stats["false_accept_rate"] == pytest.approx(0.5)
    assert stats["false_reject_rate"] == pytest.approx(0.5)


def test_average_precision_and_auc_match_sklearn():
    sklearn_metrics = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(0)
    for _ in range(5):
        scores = np.round(rng.random(60), 2)  # rounding creates ties
        labels = rng.integers(0, 2, 60)
        if labels.min() == labels.max():
            continue
        assert average_precision(scores, labels) == pytest.approx(
            sklearn_metrics.average_precision_score(labels, scores), abs=1e-12
        )
        assert roc_auc(scores, labels) == pytest.approx(
            sklearn_metrics.roc_auc_score(labels, scores), abs=1e-12
        )


def test_max_f1_threshold_sits_between_classes():
    scores = [0.9, 0.8, 0.7, 0.1]
    labels = [1, 1, 0, 0]
    selection = select_threshold(scores, labels, policy="max_f1")
    assert selection["threshold"] == pytest.approx(0.8)
    assert selection["f1"] == pytest.approx(1.0)


def test_recall_floor_maximises_specificity():
    scores = [0.95, 0.7, 0.6, 0.5]
    labels = [1, 1, 0, 0]
    selection = select_threshold(scores, labels, policy="recall_floor", recall_target=1.0)
    assert selection["threshold"] == pytest.approx(0.7)
    assert selection["recall"] == pytest.approx(1.0)
    assert selection["specificity"] == pytest.approx(1.0)
    assert selection["feasible"] is True


def test_fixed_threshold_is_preserved():
    selection = select_threshold([0.2, 0.8], [0, 1], policy="fixed", fixed_threshold=0.5)
    assert selection["threshold"] == 0.5


def test_bootstrap_is_deterministic_and_bounded():
    rng = np.random.default_rng(1)
    scores = rng.random(80)
    labels = rng.integers(0, 2, 80)
    first = evaluate_predictions(scores, labels, bootstrap_n=200, seed=7)
    second = evaluate_predictions(scores, labels, bootstrap_n=200, seed=7)
    assert first["bootstrap_ci_95"] == second["bootstrap_ci_95"]
    for interval in first["bootstrap_ci_95"].values():
        if len(interval) != 2 or interval[0] == interval[1]:
            continue  # skip the skipped-resample counter
        assert 0.0 <= interval[0] <= interval[1] <= 1.0


def test_invalid_inputs_are_rejected_with_clear_errors():
    with pytest.raises(ValueError, match="same length"):
        average_precision([0.1, 0.2], [0])
    with pytest.raises(ValueError, match="labels must be 0 or 1"):
        average_precision([0.1, 0.9], [0, 2])
    with pytest.raises(ValueError, match="only one class"):
        roc_auc([0.1, 0.2], [1, 1])
    with pytest.raises(ValueError, match="unknown threshold policy"):
        select_threshold([0.1, 0.9], [0, 1], policy="nope")
