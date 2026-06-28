"""Array-only implementation of the FREUID validation metrics.

Convention:
    y_true == 0 is bona-fide/genuine.
    y_true == 1 is fraudulent/attack.
    Larger y_score means more fraudulent.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DetCurve:
    """DET curve points with x=BPCER and y=APCER."""

    bpcer: np.ndarray
    apcer: np.ndarray
    thresholds: np.ndarray


@dataclass(frozen=True)
class FreuidMetrics:
    """Summary metrics for one set of labels and fraud scores."""

    audet: float
    apcer_at_1pct_bpcer: float
    bpcer_at_threshold: float
    threshold_at_1pct_bpcer: float
    freuid_error_score: float


def _validate_binary_inputs(y_true: object, y_score: object) -> tuple[np.ndarray, np.ndarray]:
    labels = np.asarray(y_true)
    scores = np.asarray(y_score, dtype=float)

    if labels.shape != scores.shape:
        raise ValueError(f"y_true and y_score must have the same shape; got {labels.shape} and {scores.shape}.")
    if labels.ndim != 1:
        raise ValueError(f"y_true and y_score must be one-dimensional arrays; got ndim={labels.ndim}.")
    if labels.size == 0:
        raise ValueError("y_true and y_score must not be empty.")
    if not np.all(np.isfinite(scores)):
        raise ValueError("y_score must contain only finite numeric values.")

    try:
        labels = labels.astype(int)
    except (TypeError, ValueError) as exc:
        raise ValueError("y_true must contain binary labels 0 and 1.") from exc

    unique_labels = set(np.unique(labels).tolist())
    if not unique_labels.issubset({0, 1}):
        raise ValueError(f"y_true must contain only binary labels 0 and 1; got {sorted(unique_labels)}.")
    if 0 not in unique_labels:
        raise ValueError("FREUID metrics require at least one genuine sample with label 0; got all-fraud input.")
    if 1 not in unique_labels:
        raise ValueError("FREUID metrics require at least one fraud sample with label 1; got all-genuine input.")

    return labels, scores


def bpcer_apcer_at_threshold(y_true: object, y_score: object, threshold: float) -> tuple[float, float]:
    """Return BPCER and APCER at a fraud-score threshold.

    A sample is predicted fraudulent when ``score >= threshold``.
    """

    labels, scores = _validate_binary_inputs(y_true, y_score)
    if not np.isfinite(threshold) and not np.isinf(threshold):
        raise ValueError("threshold must be a finite value or +/- infinity.")

    genuine_scores = scores[labels == 0]
    fraud_scores = scores[labels == 1]
    bpcer = float(np.mean(genuine_scores >= threshold))
    apcer = float(np.mean(fraud_scores < threshold))
    return bpcer, apcer


def _candidate_thresholds(scores: np.ndarray) -> np.ndarray:
    return np.concatenate(([np.inf], np.sort(np.unique(scores))[::-1], [-np.inf]))


def det_curve(y_true: object, y_score: object) -> DetCurve:
    """Compute DET curve points for all observed score thresholds."""

    labels, scores = _validate_binary_inputs(y_true, y_score)
    unique_scores_asc, inverse = np.unique(scores, return_inverse=True)
    genuine_counts_asc = np.bincount(inverse[labels == 0], minlength=len(unique_scores_asc)).astype(float)
    fraud_counts_asc = np.bincount(inverse[labels == 1], minlength=len(unique_scores_asc)).astype(float)

    thresholds_desc = unique_scores_asc[::-1]
    genuine_ge = np.cumsum(genuine_counts_asc[::-1])
    fraud_ge = np.cumsum(fraud_counts_asc[::-1])

    n_genuine = float(np.sum(labels == 0))
    n_fraud = float(np.sum(labels == 1))
    bpcer_at_scores = genuine_ge / n_genuine
    apcer_at_scores = 1.0 - (fraud_ge / n_fraud)

    thresholds = np.concatenate(([np.inf], thresholds_desc, [-np.inf]))
    bpcer_values = np.concatenate(([0.0], bpcer_at_scores, [1.0]))
    apcer_values = np.concatenate(([1.0], apcer_at_scores, [0.0]))

    return DetCurve(bpcer=bpcer_values.astype(float), apcer=apcer_values.astype(float), thresholds=thresholds)


def apcer_at_bpcer(
    y_true: object,
    y_score: object,
    target_bpcer: float = 0.01,
) -> tuple[float, float, float]:
    """Return ``(bpcer, apcer, threshold)`` with BPCER constrained by target.

    Among observed thresholds satisfying ``BPCER <= target_bpcer``, choose the
    threshold with the lowest APCER. Ties prefer the lower threshold because it
    accepts more borderline fraud samples under the documented equality rule.
    """

    if not 0.0 <= target_bpcer <= 1.0:
        raise ValueError(f"target_bpcer must be in [0, 1]; got {target_bpcer}.")

    curve = det_curve(y_true, y_score)
    eligible = np.where(curve.bpcer <= target_bpcer)[0]
    if eligible.size == 0:
        raise RuntimeError("No threshold satisfied the requested BPCER target.")

    best_idx = min(eligible, key=lambda idx: (curve.apcer[idx], curve.thresholds[idx]))
    return (
        float(curve.bpcer[best_idx]),
        float(curve.apcer[best_idx]),
        float(curve.thresholds[best_idx]),
    )


def audet(y_true: object, y_score: object) -> float:
    """Approximate area under the DET curve.

    Duplicate BPCER x-values are collapsed by keeping the lowest APCER observed
    at that BPCER. This mirrors the intended low-error envelope while avoiding
    dependence on an external scorer.
    """

    curve = det_curve(y_true, y_score)
    xs = np.unique(curve.bpcer)
    ys = np.array([np.min(curve.apcer[curve.bpcer == x]) for x in xs], dtype=float)
    order = np.argsort(xs)
    return float(np.trapezoid(ys[order], xs[order]))


def freuid_error_score(y_true: object, y_score: object) -> float:
    """Return the local combined FREUID error score from the guidance pack.

    Lower is better. The input score direction still follows the competition
    convention: larger ``y_score`` means more fraudulent.
    """

    au = audet(y_true, y_score)
    _, apcer, _ = apcer_at_bpcer(y_true, y_score, target_bpcer=0.01)
    gain_audet = 1.0 - au
    gain_apcer = 1.0 - apcer
    denominator = gain_audet + gain_apcer
    if denominator <= 0.0:
        return 1.0
    harmonic_gain = 2.0 * gain_audet * gain_apcer / denominator
    return float(1.0 - harmonic_gain)


def score_metrics(y_true: object, y_score: object, target_bpcer: float = 0.01) -> FreuidMetrics:
    """Compute the standard FREUID metric bundle."""

    au = audet(y_true, y_score)
    bpcer, apcer, threshold = apcer_at_bpcer(y_true, y_score, target_bpcer=target_bpcer)
    return FreuidMetrics(
        audet=au,
        apcer_at_1pct_bpcer=apcer,
        bpcer_at_threshold=bpcer,
        threshold_at_1pct_bpcer=threshold,
        freuid_error_score=freuid_error_score(y_true, y_score),
    )
