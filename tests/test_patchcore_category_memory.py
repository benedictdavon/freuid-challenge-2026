from __future__ import annotations

import numpy as np
import pytest

from freuid.anomaly.patchcore_categories import CATEGORY_NAMES, assign_patch_categories
from freuid.anomaly.patchcore_category_memory import build_category_memory_bank


def _cache() -> dict[str, np.ndarray]:
    return {
        "ids": np.array(["g0", "f1", "g2"]),
        "labels": np.array([0, 1, 0]),
        "patch_features": np.arange(3 * 64 * 2, dtype=np.float32).reshape(3, 64, 2),
        "patch_indices": np.tile(np.arange(64), (3, 1)),
        "patch_grid_shape": np.tile(np.array([[8, 8]], dtype=np.int16), (3, 1)),
    }


def test_category_assignment_produces_valid_labels() -> None:
    categories = assign_patch_categories(np.tile(np.arange(64), (2, 1)), np.tile(np.array([[8, 8]]), (2, 1)))

    assert categories.shape == (2, 64)
    assert set(np.unique(categories)).issubset(set(range(len(CATEGORY_NAMES))))


def test_visual_category_assignment_uses_texture_stats() -> None:
    patch_indices = np.tile(np.arange(64), (1, 1))
    grid = np.array([[8, 8]], dtype=np.int16)
    visual = np.zeros((1, 64, 11), dtype=np.float32)
    visual[0, 28, [0, 1, 2, 3, 5, 6, 8, 9, 10]] = [0.30, 0.20, 0.05, 0.65, 0.12, 0.08, 0.15, 0.03, 0.14]
    visual[0, 52, [0, 1, 2, 3, 5, 6, 8, 9, 10]] = [0.35, 0.22, 0.21, 0.70, 0.14, 0.05, 0.18, 0.20, 0.18]
    visual[0, 27, [0, 3, 5, 6, 7, 8, 10]] = [0.15, 0.70, 0.18, 0.45, 0.25, 0.14, 0.12]

    categories = assign_patch_categories(patch_indices, grid, patch_visual_stats=visual)

    assert categories[0, 28] == CATEGORY_NAMES.index("text_like")
    assert categories[0, 52] == CATEGORY_NAMES.index("code_like")
    assert categories[0, 27] == CATEGORY_NAMES.index("photo_like")


def test_category_memory_is_genuine_only_and_excludes_validation_ids() -> None:
    memory = build_category_memory_bank(train_cache=_cache(), validation_ids=np.array(["valid0"]), max_memory_patches=20, seed=3)

    assert memory["metadata"]["genuine_train_image_count"] == 2
    assert int(memory["global_memory"].shape[0]) == 20

    with pytest.raises(ValueError, match="leaks validation ids"):
        build_category_memory_bank(train_cache=_cache(), validation_ids=np.array(["g0"]), max_memory_patches=20)


def test_category_memory_records_visual_assignment_when_stats_present() -> None:
    cache = _cache()
    cache["patch_visual_stats"] = np.zeros((3, 64, 11), dtype=np.float32)

    memory = build_category_memory_bank(train_cache=cache, validation_ids=np.array(["valid0"]), max_memory_patches=20, seed=3)

    assert memory["metadata"]["category_assignment"] == "visual_stats_v1"
    assert memory["metadata"]["visual_stats"] is True
