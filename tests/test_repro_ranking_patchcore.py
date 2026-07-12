from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from freuid_repro.constants import CATEGORY_TO_INDEX, FEATURE_DIM
from freuid_repro.e024c import combine_e024c
from freuid_repro.patch_features import patch_features_from_map
from freuid_repro.patchcore import (
    TextCodeMemory,
    load_text_code_memory,
    position_grid_v1_categories,
    score_text_code_batch,
    top_fraction_mean,
)
from freuid_repro.ranking import rank01, rank_fold_components


def test_rank01_uses_average_ties_and_fixed_zero_for_singletons() -> None:
    np.testing.assert_allclose(
        rank01(np.array([3.0, 1.0, 1.0, 2.0])),
        np.array([1.0, 1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0]),
        rtol=0.0,
        atol=1e-15,
    )
    np.testing.assert_array_equal(rank01(np.array([7.0])), np.array([0.0]))


def test_fold_ranking_is_cohort_order_invariant_and_rejects_invalid_shapes() -> None:
    components = np.array(
        [
            [0.4, 0.1, 0.2, 0.7, 0.9],
            [0.1, 0.1, 0.4, 0.5, 0.3],
            [0.8, 0.6, 0.4, 0.2, 0.1],
            [0.2, 0.9, 0.8, 0.5, 0.3],
        ],
        dtype=np.float64,
    )
    ranked, mean_rank = rank_fold_components(components)
    permutation = np.array([2, 0, 3, 1])
    shuffled_ranked, shuffled_mean = rank_fold_components(components[permutation])

    np.testing.assert_array_equal(shuffled_ranked[np.argsort(permutation)], ranked)
    np.testing.assert_array_equal(shuffled_mean[np.argsort(permutation)], mean_rank)
    np.testing.assert_array_equal(mean_rank, ranked.mean(axis=1))
    with pytest.raises(ValueError, match=r"\[images, 5\]"):
        rank_fold_components(np.ones((4, 4)))
    with pytest.raises(ValueError, match="non-finite"):
        rank01(np.array([0.0, np.nan]))


def test_position_grid_and_top_five_percent_semantics_are_exact() -> None:
    categories = position_grid_v1_categories()
    assert categories.shape == (64,)
    assert np.count_nonzero(categories == CATEGORY_TO_INDEX["text_like"]) == 12
    assert np.count_nonzero(categories == CATEGORY_TO_INDEX["code_like"]) == 4

    twelve = np.arange(12, dtype=np.float32)
    hundred = np.arange(100, dtype=np.float32)
    assert top_fraction_mean(twelve) == 11.0
    assert top_fraction_mean(hundred) == pytest.approx(np.mean([95, 96, 97, 98, 99]))


def test_patch_feature_shape_normalization_and_text_code_scoring() -> None:
    feature_map = torch.ones((2, FEATURE_DIM, 12, 12), dtype=torch.float32)
    patches = patch_features_from_map(feature_map)
    assert patches.shape == (2, 64, FEATURE_DIM)
    torch.testing.assert_close(
        torch.linalg.vector_norm(patches, dim=-1),
        torch.ones((2, 64)),
        rtol=1e-5,
        atol=1e-5,
    )

    text_memory = torch.zeros((1, FEATURE_DIM), dtype=torch.float32)
    code_memory = torch.zeros((1, FEATURE_DIM), dtype=torch.float32)
    text_memory[0, 0] = 1.0
    code_memory[0, 1] = 1.0
    synthetic = torch.zeros((1, 64, FEATURE_DIM), dtype=torch.float32)
    synthetic[:, :, 0] = 1.0
    categories = position_grid_v1_categories()
    code_indices = np.flatnonzero(categories == CATEGORY_TO_INDEX["code_like"])
    text_indices = np.flatnonzero(categories == CATEGORY_TO_INDEX["text_like"])
    synthetic[:, code_indices, 0] = 0.0
    synthetic[:, code_indices, 1] = 1.0
    synthetic[:, text_indices[0], 0] = -1.0
    memory = TextCodeMemory(text_like=text_memory, code_like=code_memory, metadata={})

    np.testing.assert_array_equal(score_text_code_batch(synthetic, memory), np.array([2.0], dtype=np.float32))


def test_minimized_memory_loader_rejects_extra_categories(tmp_path: Path) -> None:
    path = tmp_path / "memory.pt"
    payload = {
        "category_memory": {
            "text_like": torch.eye(1, FEATURE_DIM, dtype=torch.float32),
            "code_like": torch.eye(1, FEATURE_DIM, dtype=torch.float32),
        },
        "metadata": {
            "fold": 2,
            "feature_dim": FEATURE_DIM,
            "category_assignment": "position_grid_v1",
        },
    }
    torch.save(payload, path)
    loaded = load_text_code_memory(path, fold=2, device="cpu")
    assert loaded.text_like.shape == (1, FEATURE_DIM)
    assert loaded.code_like.shape == (1, FEATURE_DIM)

    payload["category_memory"]["global"] = torch.eye(1, FEATURE_DIM)
    torch.save(payload, path)
    with pytest.raises(ValueError, match="categories mismatch"):
        load_text_code_memory(path, fold=2, device="cpu")


def test_final_e024c_blend_is_exact_and_fail_closed() -> None:
    np.testing.assert_allclose(
        combine_e024c(np.array([0.2, 0.8]), np.array([1.0, 0.0])),
        np.array([0.24, 0.76]),
        rtol=0.0,
        atol=1e-15,
    )
    with pytest.raises(ValueError, match="same-shaped"):
        combine_e024c(np.array([0.2]), np.array([0.1, 0.2]))
    with pytest.raises(ValueError, match=r"within \[0, 1\]"):
        combine_e024c(np.array([1.0]), np.array([2.0]))
