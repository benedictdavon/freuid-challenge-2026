"""Exact cohort-level rank normalization for E024C."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .constants import FOLDS


def rank01(values: np.ndarray) -> np.ndarray:
    vector = np.asarray(values, dtype=np.float64)
    if vector.ndim != 1:
        raise ValueError(f"rank01 expects a vector, got {vector.shape}.")
    if not np.isfinite(vector).all():
        raise ValueError("Cannot rank non-finite values.")
    if len(vector) <= 1:
        return np.zeros(len(vector), dtype=np.float64)
    ranks = pd.Series(vector).rank(method="average")
    return ((ranks - 1.0) / (len(vector) - 1.0)).to_numpy(dtype=np.float64)


def rank_fold_components(fold_components: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(fold_components, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != len(FOLDS):
        raise ValueError(f"Expected PatchCore components [images, 5], got {values.shape}.")
    ranked = np.empty_like(values, dtype=np.float64)
    for column in range(values.shape[1]):
        ranked[:, column] = rank01(values[:, column])
    return ranked, ranked.mean(axis=1)
