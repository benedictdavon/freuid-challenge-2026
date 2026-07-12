"""Final frozen E024C blend."""

from __future__ import annotations

import numpy as np

from .constants import E024C_ANCHOR_WEIGHT, E024C_PATCHCORE_WEIGHT


def combine_e024c(anchor_scores: np.ndarray, patchcore_ranks: np.ndarray) -> np.ndarray:
    anchor = np.asarray(anchor_scores, dtype=np.float64)
    ranks = np.asarray(patchcore_ranks, dtype=np.float64)
    if anchor.ndim != 1 or anchor.shape != ranks.shape:
        raise ValueError(
            f"E024C components must be same-shaped vectors, got {anchor.shape} and {ranks.shape}."
        )
    if not np.isfinite(anchor).all() or not np.isfinite(ranks).all():
        raise ValueError("E024C components contain non-finite values.")
    scores = E024C_ANCHOR_WEIGHT * anchor + E024C_PATCHCORE_WEIGHT * ranks
    if not np.isfinite(scores).all() or np.any(scores < 0.0) or np.any(scores > 1.0):
        raise ValueError("Final E024C scores must be finite and within [0, 1].")
    return scores
