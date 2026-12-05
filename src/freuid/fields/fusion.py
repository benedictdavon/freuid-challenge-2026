from __future__ import annotations

import numpy as np


def finite_minmax01(scores: np.ndarray) -> np.ndarray:
    values = np.asarray(scores, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Scores must be finite before fusion.")
    lo = float(values.min())
    hi = float(values.max())
    if hi <= lo:
        return np.zeros_like(values, dtype=float)
    return (values - lo) / (hi - lo)


def fixed_weight_fusion(anchor: np.ndarray, field_score: np.ndarray, field_weight: float) -> np.ndarray:
    if not 0.0 <= field_weight <= 1.0:
        raise ValueError("field_weight must be in [0, 1].")
    anchor_arr = finite_minmax01(np.asarray(anchor, dtype=float))
    field_arr = finite_minmax01(np.asarray(field_score, dtype=float))
    if anchor_arr.shape != field_arr.shape:
        raise ValueError("anchor and field_score must have the same shape.")
    return (1.0 - field_weight) * anchor_arr + field_weight * field_arr
