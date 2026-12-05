from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.e024e_multiscale_text_code_patchcore import (
    add_multiscale_components,
    candidate_grid,
    candidate_score,
    decision_payload,
)


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": ["a", "b", "c", "d"],
            "fold": [0, 0, 1, 1],
            "label": [0, 1, 0, 1],
            "anchor_score": [0.2, 0.8, 0.3, 0.7],
            "e024c_score": [0.2, 0.8, 0.3, 0.7],
            "mid_text_like_top5_distance": [1.0, 5.0, 6.0, 2.0],
            "mid_code_like_top5_distance": [2.0, 4.0, 1.0, 3.0],
            "final_text_like_top5_distance": [9.0, 7.0, 2.0, 8.0],
            "final_code_like_top5_distance": [1.0, 6.0, 3.0, 4.0],
        }
    )


def test_candidate_grid_matches_requested_multiscale_blends() -> None:
    grid = candidate_grid()
    methods = {item["method"] for item in grid}

    assert len(grid) == 7
    assert "anchor_only" in methods
    assert "anchor_plus_0.05_multiscale_mid70_final30" in methods
    assert "anchor_plus_0.07_multiscale_mid50_final50" in methods
    assert "anchor_plus_0.05_multiscale_mid30_final70" in methods


def test_add_multiscale_components_uses_fold_local_ranked_mid_and_final_scores() -> None:
    frame = add_multiscale_components(_frame())

    assert frame["mid_text_code_fold_rank"].tolist() == [0.0, 1.0, 1.0, 0.0]
    assert frame["final_text_code_fold_rank"].tolist() == [1.0, 0.0, 0.0, 1.0]
    np.testing.assert_allclose(frame["multiscale_mid70_final30_component"].to_numpy(), [0.3, 0.7, 0.7, 0.3])
    np.testing.assert_allclose(frame["multiscale_mid30_final70_component"].to_numpy(), [0.7, 0.3, 0.3, 0.7])


def test_candidate_score_blends_anchor_with_selected_multiscale_component() -> None:
    frame = add_multiscale_components(_frame())
    spec = {
        "method": "anchor_plus_0.05_multiscale_mid70_final30",
        "scale_blend": "mid70_final30",
        "mid_weight": 0.7,
        "final_weight": 0.3,
        "anchor_weight": 0.05,
    }

    scored = candidate_score(frame, spec)

    expected = 0.95 * frame["anchor_score"].to_numpy(dtype=float) + 0.05 * frame["multiscale_mid70_final30_component"].to_numpy(dtype=float)
    np.testing.assert_allclose(scored, expected)


def test_decision_payload_rejects_nested_candidate_when_fold4_regresses_vs_e024c() -> None:
    fixed_metrics = pd.DataFrame(
        [
            {
                "fold": "all",
                "method": "anchor_plus_0.05_multiscale_mid70_final30",
                "freuid_error_score": 0.0327,
                "apcer_at_1pct_bpcer": 0.057,
                "audet": 0.007,
            }
        ]
    )
    nested_summary = pd.DataFrame(
        [
            {
                "freuid_error_score": 0.0327,
                "apcer_at_1pct_bpcer": 0.057,
                "freuid_delta_vs_e024c": 0.0001,
            }
        ]
    )
    nested_selection = pd.DataFrame(
        [
            {"heldout_fold": 0, "freuid_delta_vs_e024c": 0.1, "apcer_delta_vs_e024c": 0.0},
            {"heldout_fold": 1, "freuid_delta_vs_e024c": 0.1, "apcer_delta_vs_e024c": 0.0},
            {"heldout_fold": 2, "freuid_delta_vs_e024c": 0.1, "apcer_delta_vs_e024c": 0.0},
            {"heldout_fold": 3, "freuid_delta_vs_e024c": 0.1, "apcer_delta_vs_e024c": 0.0},
            {"heldout_fold": 4, "freuid_delta_vs_e024c": -0.001, "apcer_delta_vs_e024c": 0.0},
        ]
    )

    decision = decision_payload(
        fixed_metrics=fixed_metrics,
        nested_selection=nested_selection,
        nested_summary=nested_summary,
        runtime_seconds=1.0,
        feature_summary=pd.DataFrame(),
        memory_summary=pd.DataFrame(),
        feature_layer=4,
        spatial_size=12,
    )

    assert decision["decision"] == "reject_nested_safety_gate"
    assert decision["checks"]["nested_oof_beats_e024c"]
    assert not decision["checks"]["fold4_not_worse_than_e024c"]
