from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.e024c2_text_code_oof_squeeze import (
    TRANSFORMS,
    add_component_transforms,
    candidate_grid,
    candidate_score,
    gate_mask,
)


def _frame() -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "id": [f"id{i}" for i in range(8)],
            "fold": [0, 0, 0, 0, 1, 1, 1, 1],
            "label": [0, 1, 0, 1, 0, 1, 0, 1],
            "anchor_score": [0.05, 0.30, 0.60, 0.95, 0.10, 0.35, 0.65, 0.90],
            "anchor_rank": [0.0, 0.333333, 0.666667, 1.0, 0.0, 0.333333, 0.666667, 1.0],
            "text_like_raw_component": [0.1, 0.8, 0.2, 9.0, 0.2, 0.3, 0.7, 4.0],
            "code_like_raw_component": [0.9, 0.1, 0.4, 0.2, 0.1, 0.8, 0.2, 0.7],
        }
    )
    text = frame["text_like_raw_component"].to_numpy(dtype=float)
    code = frame["code_like_raw_component"].to_numpy(dtype=float)
    frame["text_code_max_raw_component"] = np.maximum(text, code)
    frame["text_code_w70_30_raw_component"] = 0.7 * text + 0.3 * code
    frame["text_code_w50_50_raw_component"] = 0.5 * text + 0.5 * code
    frame["text_code_w30_70_raw_component"] = 0.3 * text + 0.7 * code
    add_component_transforms(frame)
    frame["text_code_disagreement_abs"] = np.abs(frame["text_like_fold_rank"] - frame["code_like_fold_rank"])
    return frame


def test_candidate_grid_covers_requested_squeeze_space() -> None:
    grid = candidate_grid()
    methods = {item["method"] for item in grid}

    assert len(grid) == 481
    assert "anchor_only" in methods
    assert "anchor_plus_0.10_text_like_fold_rank_rank_ge_0p70" in methods
    assert "anchor_plus_0.07_text_code_w70_30_clip_p95_fold_rank_anchor_uncertainty_band" in methods
    assert "anchor_plus_0.03_text_code_w30_70_zscore_global_rank_text_code_disagreement_high" in methods
    assert set(TRANSFORMS) == {"fold_rank", "clip_p95_fold_rank", "clip_p99_fold_rank", "zscore_global_rank"}


def test_anchor_uncertainty_gate_excludes_extreme_anchor_ranks() -> None:
    frame = _frame()
    mask = gate_mask(frame, frame["text_code_max_fold_rank"].to_numpy(dtype=float), "anchor_uncertainty_band")

    assert mask.tolist() == [False, True, True, False, False, True, True, False]


def test_candidate_score_applies_gate_without_touching_protected_rows() -> None:
    frame = _frame()
    spec = {
        "method": "anchor_plus_0.10_text_like_fold_rank_rank_ge_0p70",
        "component": "text_like",
        "component_description": "text_like only",
        "transform": "fold_rank",
        "weight": 0.10,
        "gate": "rank_ge_0p70",
    }

    scored = candidate_score(frame, spec)
    anchor = frame["anchor_score"].to_numpy(dtype=float)
    protected = frame["text_like_fold_rank"].to_numpy(dtype=float) < 0.70

    np.testing.assert_allclose(scored[protected], anchor[protected])
    assert np.any(np.abs(scored[~protected] - anchor[~protected]) > 0.0)


def test_clipped_transform_reduces_extreme_tail_rank_resolution() -> None:
    frame = _frame()

    assert frame["text_like_clip_p95_fold_rank"].nunique() <= frame["text_like_fold_rank"].nunique()
    assert frame["text_like_clip_p99_fold_rank"].between(0.0, 1.0).all()
    assert frame["text_like_zscore_global_rank"].between(0.0, 1.0).all()
