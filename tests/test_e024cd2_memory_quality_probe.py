from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts.e024cd2_memory_quality_probe import (
    CODE_COL,
    TEXT_COL,
    VARIANTS,
    e024c_fixed_scores,
    select_memory_indices,
    subset_cache_rows,
)


def _cache() -> dict[str, np.ndarray]:
    ids = np.asarray([f"id{i}" for i in range(8)])
    return {
        "ids": ids,
        "labels": np.zeros(len(ids), dtype=np.int16),
        "type_or_group": np.asarray(["A", "A", "A", "A", "B", "B", "B", "B"]),
        "patch_features": np.zeros((len(ids), 2, 3), dtype=np.float32),
        "patch_indices": np.tile(np.asarray([[0, 1]], dtype=np.int16), (len(ids), 1)),
        "patch_grid_shape": np.tile(np.asarray([[1, 2]], dtype=np.int16), (len(ids), 1)),
        "hook_location": np.asarray(["constant_metadata"]),
    }


def test_subset_cache_rows_only_slices_row_aligned_arrays() -> None:
    cache = _cache()
    subset = subset_cache_rows(cache, np.asarray([1, 3, 5]))

    assert subset["ids"].tolist() == ["id1", "id3", "id5"]
    assert subset["patch_features"].shape == (3, 2, 3)
    assert subset["hook_location"].tolist() == ["constant_metadata"]


def test_confident_genuine_selects_lower_anchor_half() -> None:
    cache = _cache()
    anchor_by_id = {f"id{i}": float(i) for i in range(8)}

    selected, summary = select_memory_indices(
        cache,
        variant=VARIANTS["confident_genuine"],
        anchor_by_id=anchor_by_id,
        confident_quantile=0.50,
        seed=42,
        fold=0,
    )

    assert cache["ids"][selected].tolist() == ["id0", "id1", "id2", "id3"]
    assert summary["selected_rows"] == 4
    assert summary["global_confidence_threshold"] == pytest.approx(3.5)


def test_type_balanced_confident_selects_each_type_before_balancing() -> None:
    cache = _cache()
    anchor_by_id = {"id0": 0.1, "id1": 0.2, "id2": 0.9, "id3": 1.0, "id4": 0.3, "id5": 0.4, "id6": 0.8, "id7": 0.9}

    selected, summary = select_memory_indices(
        cache,
        variant=VARIANTS["type_balanced_confident_genuine"],
        anchor_by_id=anchor_by_id,
        confident_quantile=0.50,
        seed=42,
        fold=0,
    )

    assert cache["ids"][selected].tolist() == ["id0", "id1", "id4", "id5"]
    assert summary["selected_type_counts"] == {"A": 2, "B": 2}


def test_e024c_fixed_scores_uses_fold_local_rank_max_text_code() -> None:
    anchor = pd.DataFrame(
        {
            "id": ["a", "b", "c", "d"],
            "fold": [0, 0, 1, 1],
            "label": [0, 1, 0, 1],
            "anchor_score": [0.2, 0.8, 0.4, 0.6],
        }
    )
    scores = pd.DataFrame(
        {
            "id": ["a", "b", "c", "d"],
            "fold": [0, 0, 1, 1],
            "label": [0, 1, 0, 1],
            TEXT_COL: [10.0, 30.0, 40.0, 20.0],
            CODE_COL: [20.0, 10.0, 10.0, 50.0],
        }
    )

    blended = e024c_fixed_scores(scores, anchor)

    assert blended["text_code_max_fold_rank"].tolist() == [0.0, 1.0, 0.0, 1.0]
    np.testing.assert_allclose(blended["candidate_score"].to_numpy(), [0.19, 0.81, 0.38, 0.62])
