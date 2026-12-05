from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.e024c2_text_code_oof_squeeze import add_component_transforms
from scripts.e024d_visual_text_code_nested import candidate_grid, candidate_score


def _frame() -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "id": [f"id{i}" for i in range(6)],
            "fold": [0, 0, 0, 1, 1, 1],
            "label": [0, 1, 0, 1, 0, 1],
            "anchor_score": [0.05, 0.40, 0.90, 0.35, 0.60, 0.95],
            "text_like_raw_component": [0.1, 0.9, 0.2, 0.8, 0.3, 0.7],
            "code_like_raw_component": [0.8, 0.2, 0.4, 0.1, 0.9, 0.5],
        }
    )
    text = frame["text_like_raw_component"].to_numpy(dtype=float)
    code = frame["code_like_raw_component"].to_numpy(dtype=float)
    frame["text_code_max_raw_component"] = np.maximum(text, code)
    frame["text_code_w70_30_raw_component"] = 0.7 * text + 0.3 * code
    frame["text_code_w50_50_raw_component"] = 0.5 * text + 0.5 * code
    frame["text_code_w30_70_raw_component"] = 0.3 * text + 0.7 * code
    add_component_transforms(frame)
    return frame


def test_grid_is_limited_to_visual_text_code_plan() -> None:
    methods = {spec["method"] for spec in candidate_grid()}

    assert "anchor_only" in methods
    assert "standalone_text_like_raw" in methods
    assert "standalone_code_like_fold_rank" in methods
    assert "anchor_plus_0.05_text_code_max_fold_rank_rank_ge_0p50" in methods
    assert "anchor_plus_0.10_text_code_max_fold_rank_none" not in methods
    assert all("photo_like" not in method for method in methods)


def test_candidate_score_keeps_low_rank_rows_untouched_when_gated() -> None:
    frame = _frame()
    spec = {
        "method": "anchor_plus_0.07_text_like_fold_rank_rank_ge_0p70",
        "mode": "blend",
        "component": "text_like",
        "transform": "fold_rank",
        "weight": 0.07,
        "gate": "rank_ge_0p70",
    }

    scored = candidate_score(frame, spec)
    anchor = frame["anchor_score"].to_numpy(dtype=float)
    protected = frame["text_like_fold_rank"].to_numpy(dtype=float) < 0.70

    np.testing.assert_allclose(scored[protected], anchor[protected])
    assert np.any(np.abs(scored[~protected] - anchor[~protected]) > 0.0)


def test_standalone_candidate_uses_requested_component_transform() -> None:
    frame = _frame()
    spec = {
        "method": "standalone_text_code_max_fold_rank",
        "mode": "standalone",
        "component": "text_code_max",
        "transform": "fold_rank",
        "weight": 1.0,
        "gate": "none",
    }

    np.testing.assert_allclose(candidate_score(frame, spec), frame["text_code_max_fold_rank"].to_numpy(dtype=float))
