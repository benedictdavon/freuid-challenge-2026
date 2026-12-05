from __future__ import annotations

import numpy as np
import torch

from freuid.anomaly.patchcore_category_scoring import (
    category_conditioned_patch_distances,
    generalized_pooled_scores,
    score_category_patch_feature_cache,
)


def test_same_category_search_and_global_fallback() -> None:
    patches = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    categories = np.array([0, 1], dtype=np.int16)
    memory = {"text_like": torch.tensor([[1.0, 0.0]], dtype=torch.float32)}
    global_memory = torch.tensor([[0.0, 1.0]], dtype=torch.float32)

    distances = category_conditioned_patch_distances(
        patches,
        categories,
        category_memory=memory,
        global_memory=global_memory,
        device=torch.device("cpu"),
    )

    assert np.allclose(distances, [0.0, 0.0], atol=1e-6)


def test_score_direction_and_robust_score_finite() -> None:
    cache = {
        "ids": np.array(["near", "far"]),
        "labels": np.array([0, 1]),
        "patch_features": np.array([[[1.0, 0.0]] * 64, [[0.0, 1.0]] * 64], dtype=np.float32),
        "patch_indices": np.tile(np.arange(64), (2, 1)),
        "patch_grid_shape": np.tile(np.array([[8, 8]], dtype=np.int16), (2, 1)),
    }
    bank = {
        "global_memory": torch.tensor([[1.0, 0.0]], dtype=torch.float32),
        "category_memory": {},
        "metadata": {},
    }

    scores = score_category_patch_feature_cache(valid_cache=cache, memory_bank=bank, fold=0, device=torch.device("cpu"))

    assert scores.loc[scores["id"] == "far", "gpc_robust_score"].iloc[0] > scores.loc[scores["id"] == "near", "gpc_robust_score"].iloc[0]
    assert np.isfinite(scores["gpc_robust_score"].to_numpy(dtype=float)).all()


def test_generalized_pooling_finite() -> None:
    pooled = generalized_pooled_scores(np.array([0.0, 0.25, 0.5, 1.0], dtype=np.float32))

    assert np.isfinite(list(pooled.values())).all()
    assert pooled["gpc_robust_score"] > 0.0

