"""Frozen E017 fold calibration and anchor aggregation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .constants import FOLDS, SAFE_LOGIT_EPSILON


def safe_logit(scores: np.ndarray, epsilon: float = SAFE_LOGIT_EPSILON) -> np.ndarray:
    values = np.clip(np.asarray(scores, dtype=np.float64), epsilon, 1.0 - epsilon)
    return np.log(values) - np.log1p(-values)


def _sigmoid(values: np.ndarray) -> np.ndarray:
    z = np.asarray(values, dtype=np.float64)
    output = np.empty_like(z)
    positive = z >= 0.0
    output[positive] = 1.0 / (1.0 + np.exp(-z[positive]))
    exp_z = np.exp(z[~positive])
    output[~positive] = exp_z / (1.0 + exp_z)
    return output


def apply_platt(scores: np.ndarray, params: dict[str, Any]) -> np.ndarray:
    try:
        a = float(params["a"])
        b = float(params["b"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Platt parameters must contain finite numeric 'a' and 'b'.") from exc
    if not np.isfinite([a, b]).all():
        raise ValueError("Platt parameters must be finite.")
    return _sigmoid(a * safe_logit(scores) + b)


def load_calibration(path: str | Path) -> dict[str, Any]:
    calibration_path = Path(path)
    if not calibration_path.is_file():
        raise FileNotFoundError(f"Required E017 calibration is missing: {calibration_path}")
    payload = json.loads(calibration_path.read_text(encoding="utf-8"))
    if "platt" in payload:
        platt = payload["platt"]
        e002 = platt.get("e002_original")
        e005d = platt.get("e005d_original_plus_center_crop_0p95_mean")
        epsilon = float(payload.get("safe_logit_epsilon", SAFE_LOGIT_EPSILON))
    else:
        legacy = payload.get("calibration", {}).get("per_fold_platt", {})
        e002 = legacy.get("score_E002_original")
        e005d = legacy.get("score_E005d_original_plus_center_crop_0p95_mean")
        epsilon = SAFE_LOGIT_EPSILON
    if epsilon != SAFE_LOGIT_EPSILON:
        raise ValueError(
            f"Calibration safe-logit epsilon is {epsilon}, expected {SAFE_LOGIT_EPSILON}."
        )
    if not isinstance(e002, dict) or not isinstance(e005d, dict):
        raise ValueError("Calibration does not contain both frozen E017 Platt groups.")
    for fold in FOLDS:
        key = str(fold)
        if key not in e002 or key not in e005d:
            raise ValueError(f"Calibration is missing fold {fold} parameters.")
        for group in (e002, e005d):
            apply_platt(np.asarray([0.5]), group[key])
    return {"e002_original": e002, "e005d_original_center95_mean": e005d}


def fold_anchor_scores(
    e002_original: np.ndarray,
    e005d_original: np.ndarray,
    e005d_center95: np.ndarray,
    *,
    fold: int,
    calibration: dict[str, Any],
) -> np.ndarray:
    if fold not in FOLDS:
        raise ValueError(f"Unexpected fold: {fold}")
    e002 = np.asarray(e002_original, dtype=np.float64)
    e005d = np.asarray(e005d_original, dtype=np.float64)
    center = np.asarray(e005d_center95, dtype=np.float64)
    if e002.shape != e005d.shape or e002.shape != center.shape:
        raise ValueError("E017 fold component arrays must have identical shapes.")
    key = str(fold)
    e002_calibrated = apply_platt(e002, calibration["e002_original"][key])
    e005d_view_mean = 0.5 * (e005d + center)
    e005d_calibrated = apply_platt(
        e005d_view_mean, calibration["e005d_original_center95_mean"][key]
    )
    return 0.5 * (e002_calibrated + e005d_calibrated)


def mean_fold_anchor(fold_scores: np.ndarray) -> np.ndarray:
    values = np.asarray(fold_scores, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != len(FOLDS):
        raise ValueError(f"Expected E017 scores shaped [images, 5], got {values.shape}.")
    if not np.isfinite(values).all():
        raise ValueError("E017 fold scores contain non-finite values.")
    return values.mean(axis=1)
