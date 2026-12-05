from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from scripts.e024f_fraud_prototype_text_code_patchcore import (
    PrototypeSpec,
    _normalized_memory,
    candidate_grid,
    candidate_score,
    score_fraud_prototype_cache,
    update_top_bank,
)


def test_update_top_bank_keeps_highest_distance_patches() -> None:
    current_features = np.asarray([[1.0, 0.0], [2.0, 0.0]], dtype=np.float32)
    current_distances = np.asarray([0.2, 0.4], dtype=np.float32)
    batch_features = np.asarray([[3.0, 0.0], [4.0, 0.0], [5.0, 0.0]], dtype=np.float32)
    batch_distances = np.asarray([0.1, 0.9, 0.7], dtype=np.float32)

    features, distances = update_top_bank(
        current_features,
        current_distances,
        batch_features,
        batch_distances,
        limit=3,
    )

    np.testing.assert_allclose(distances, [0.9, 0.7, 0.4])
    np.testing.assert_allclose(features, [[4.0, 0.0], [5.0, 0.0], [2.0, 0.0]])


def test_candidate_grid_uses_small_prototype_variants_and_anchor_weights() -> None:
    grid = candidate_grid([PrototypeSpec("top1000", 1000), PrototypeSpec("top3000", 3000)])
    methods = {item["method"] for item in grid}

    assert len(grid) == 7
    assert "anchor_only" in methods
    assert "anchor_plus_0.03_fraudproto_top1000_text_code_max" in methods
    assert "anchor_plus_0.05_fraudproto_top3000_text_code_max" in methods
    assert "anchor_plus_0.07_fraudproto_top3000_text_code_max" in methods


def test_candidate_score_blends_anchor_with_selected_fraudproto_rank() -> None:
    frame = pd.DataFrame(
        {
            "anchor_score": [0.2, 0.8],
            "top1000_text_code_fold_rank": [1.0, 0.0],
        }
    )
    spec = {
        "method": "anchor_plus_0.05_fraudproto_top1000_text_code_max",
        "prototype_variant": "top1000",
        "max_patches_per_category": 1000,
        "anchor_weight": 0.05,
    }

    scored = candidate_score(frame, spec)

    np.testing.assert_allclose(scored, [0.24, 0.76])


def test_score_fraud_prototype_cache_uses_genuine_minus_fraud_distance() -> None:
    device = torch.device("cpu")
    valid_cache = {
        "ids": np.asarray(["genuine_like", "fraud_like"]),
        "labels": np.asarray([0, 1], dtype=np.int16),
        "patch_features": np.asarray(
            [
                [[1.0, 0.0], [0.0, 1.0]],
                [[0.0, 1.0], [1.0, 0.0]],
            ],
            dtype=np.float32,
        ),
        "patch_indices": np.asarray([[21, 51], [21, 51]], dtype=np.int16),
        "patch_grid_shape": np.asarray([[8, 8], [8, 8]], dtype=np.int16),
    }
    genuine_memory = {
        "category_memory": {
            "text_like": torch.tensor([[1.0, 0.0]], dtype=torch.float32),
            "code_like": torch.tensor([[0.0, 1.0]], dtype=torch.float32),
        },
        "global_memory": torch.tensor([[1.0, 0.0]], dtype=torch.float32),
        "metadata": {},
    }
    fraud_memory = {
        "text_like": _normalized_memory(torch.tensor([[0.0, 1.0]], dtype=torch.float32), device=device),
        "code_like": _normalized_memory(torch.tensor([[1.0, 0.0]], dtype=torch.float32), device=device),
    }

    scores = score_fraud_prototype_cache(
        valid_cache=valid_cache,
        genuine_memory_bank=genuine_memory,
        fraud_memory=fraud_memory,
        fold=0,
        device=device,
        distance_batch_size=16,
    )

    assert scores["error_flag"].tolist() == ["", ""]
    np.testing.assert_allclose(scores["text_like_fraudproto_top5_diff"].to_numpy(), [-1.0, 1.0], atol=1e-6)
    np.testing.assert_allclose(scores["code_like_fraudproto_top5_diff"].to_numpy(), [-1.0, 1.0], atol=1e-6)
    np.testing.assert_allclose(scores["text_code_fraudproto_max_raw_component"].to_numpy(), [-1.0, 1.0], atol=1e-6)
