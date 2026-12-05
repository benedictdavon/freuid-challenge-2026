from __future__ import annotations

import numpy as np
import torch

from freuid.anomaly.patchcore_scoring import pooled_distance_scores, score_patch_feature_cache


def test_distance_score_direction_farther_is_more_fraudulent() -> None:
    cache = {
        "ids": np.array(["near", "far"]),
        "labels": np.array([0, 1]),
        "patch_features": np.array([[[1.0, 0.0], [1.0, 0.0]], [[0.0, 1.0], [0.0, 1.0]]], dtype=np.float32),
    }
    memory = np.array([[1.0, 0.0]], dtype=np.float32)

    scores = score_patch_feature_cache(valid_cache=cache, memory_features=memory, fold=0, device=torch.device("cpu"))

    near = scores.loc[scores["id"] == "near", "patchcore_top10pct_mean_distance"].iloc[0]
    far = scores.loc[scores["id"] == "far", "patchcore_top10pct_mean_distance"].iloc[0]
    assert far > near


def test_topk_pooling_finite_values() -> None:
    pooled = pooled_distance_scores(np.array([0.0, 0.2, 0.4, 0.9], dtype=np.float32))

    assert all(np.isfinite(value) for value in pooled.values())
    assert np.isclose(pooled["patchcore_max_distance"], 0.9)
    assert np.isclose(pooled["patchcore_top10pct_mean_distance"], 0.9)
