from __future__ import annotations

import numpy as np
import pytest

from freuid.metrics.freuid import (
    apcer_at_bpcer,
    audet,
    bpcer_apcer_at_threshold,
    det_curve,
    freuid_error_score,
)


def test_perfect_prediction_has_zero_error_metrics() -> None:
    y_true = np.array([0, 0, 1, 1])
    y_score = np.array([0.0, 0.1, 0.9, 1.0])

    bpcer, apcer, threshold = apcer_at_bpcer(y_true, y_score)

    assert bpcer == 0.0
    assert apcer == 0.0
    assert threshold == pytest.approx(0.9)
    assert audet(y_true, y_score) == pytest.approx(0.0)
    assert freuid_error_score(y_true, y_score) == pytest.approx(0.0)


def test_inverted_prediction_is_worse_than_perfect() -> None:
    y_true = np.array([0, 0, 1, 1])
    perfect = np.array([0.0, 0.1, 0.9, 1.0])
    inverted = 1.0 - perfect

    assert audet(y_true, inverted) > audet(y_true, perfect)
    assert apcer_at_bpcer(y_true, inverted)[1] > apcer_at_bpcer(y_true, perfect)[1]
    assert freuid_error_score(y_true, inverted) > freuid_error_score(y_true, perfect)


def test_constant_scores_are_handled_with_ties() -> None:
    y_true = np.array([0, 0, 1, 1])
    y_score = np.array([0.5, 0.5, 0.5, 0.5])

    curve = det_curve(y_true, y_score)
    assert curve.thresholds.tolist() == [np.inf, 0.5, -np.inf]
    assert apcer_at_bpcer(y_true, y_score)[1] == 1.0
    assert 0.0 <= audet(y_true, y_score) <= 1.0


def test_tied_scores_respect_threshold_equality_rule() -> None:
    y_true = np.array([0, 1, 0, 1])
    y_score = np.array([0.2, 0.2, 0.8, 0.8])

    bpcer, apcer = bpcer_apcer_at_threshold(y_true, y_score, threshold=0.8)

    assert bpcer == pytest.approx(0.5)
    assert apcer == pytest.approx(0.5)


def test_severe_class_imbalance_metrics_are_finite() -> None:
    y_true = np.array([0] * 1000 + [1])
    y_score = np.array([0.0] * 1000 + [1.0])

    assert np.isfinite(audet(y_true, y_score))
    assert apcer_at_bpcer(y_true, y_score)[1] == 0.0


def test_all_fraud_input_errors_clearly() -> None:
    with pytest.raises(ValueError, match="all-fraud"):
        audet([1, 1, 1], [0.1, 0.2, 0.3])


def test_all_genuine_input_errors_clearly() -> None:
    with pytest.raises(ValueError, match="all-genuine"):
        audet([0, 0, 0], [0.1, 0.2, 0.3])


def test_score_direction_sanity_higher_means_more_fraudulent() -> None:
    y_true = np.array([0, 0, 1, 1])
    correct_direction = np.array([0.05, 0.15, 0.85, 0.95])
    wrong_direction = -correct_direction

    assert freuid_error_score(y_true, correct_direction) < freuid_error_score(y_true, wrong_direction)
