from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.e024c_text_code_only_patchcore import candidate_grid, candidate_score, promotion_decision


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": [f"id{i}" for i in range(6)],
            "fold": [0, 0, 1, 1, 4, 4],
            "label": [0, 1, 0, 1, 0, 1],
            "anchor_score": [0.1, 0.8, 0.2, 0.7, 0.3, 0.9],
            "text_like_rank": [0.2, 0.8, 0.4, 0.7, 0.1, 0.9],
            "code_like_rank": [0.1, 0.6, 0.3, 0.2, 0.8, 0.4],
            "text_code_max_rank": [0.2, 0.8, 0.4, 0.7, 0.8, 0.9],
        }
    )


def test_candidate_grid_matches_requested_policy() -> None:
    grid = candidate_grid()
    methods = {item["method"] for item in grid}

    assert len(grid) == 13
    assert "anchor_only" in methods
    assert "anchor_plus_0.03_text_like_fold_rank" in methods
    assert "anchor_plus_0.05_code_like_fold_rank_text_or_code_ge_0p50" in methods
    assert "anchor_plus_0.05_text_code_max_fold_rank" in methods


def test_text_or_code_gate_preserves_low_category_rank_rows() -> None:
    frame = _frame()
    spec = {
        "method": "anchor_plus_0.05_text_like_fold_rank_text_or_code_ge_0p50",
        "component": "text_like",
        "weight": 0.05,
        "gate": "text_or_code_ge_0p50",
    }
    scored = candidate_score(frame, spec)
    anchor = frame["anchor_score"].to_numpy(dtype=float)
    gated_off = (frame["text_like_rank"].to_numpy(dtype=float) < 0.50) & (frame["code_like_rank"].to_numpy(dtype=float) < 0.50)

    np.testing.assert_allclose(scored[gated_off], anchor[gated_off])
    assert np.any(np.abs(scored[~gated_off] - anchor[~gated_off]) > 0.0)


def test_promotion_decision_requires_all_checks() -> None:
    nested_summary = pd.DataFrame(
        [
            {
                "freuid_error_score": 0.033,
                "apcer_delta_vs_anchor": 0.0,
            }
        ]
    )
    nested_selection = pd.DataFrame(
        [
            {"heldout_fold": 0, "freuid_delta_vs_anchor": 0.1, "apcer_delta_vs_anchor": 0.0},
            {"heldout_fold": 1, "freuid_delta_vs_anchor": 0.0, "apcer_delta_vs_anchor": 0.0},
            {"heldout_fold": 2, "freuid_delta_vs_anchor": 0.1, "apcer_delta_vs_anchor": 0.0},
            {"heldout_fold": 3, "freuid_delta_vs_anchor": 0.1, "apcer_delta_vs_anchor": 0.0},
            {"heldout_fold": 4, "freuid_delta_vs_anchor": 0.1, "apcer_delta_vs_anchor": 0.0},
        ]
    )

    assert promotion_decision(nested_selection, nested_summary)["decision"] == "promote_local_candidate"
    nested_selection.loc[nested_selection["heldout_fold"].eq(1), "freuid_delta_vs_anchor"] = -0.001
    assert promotion_decision(nested_selection, nested_summary)["decision"] == "reject_or_keep_diagnostic"
