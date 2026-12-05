from __future__ import annotations

import numpy as np
import pandas as pd

from freuid.fields.selective_rescore import add_field_scores, fixed_blend_candidates, merge_anchor_features
from freuid.metrics.freuid import score_metrics


def test_selective_blend_keeps_non_gated_anchor_scores() -> None:
    anchor = pd.DataFrame(
        {
            "id": ["a", "b", "c", "d"],
            "fold": [0, 0, 4, 4],
            "label": [0, 1, 0, 1],
            "score_e002": [0.1, 0.8, 0.2, 0.7],
            "score_e005d": [0.1, 0.7, 0.2, 0.8],
            "score_e014_best_fusion_if_available": [0.1, 0.7, 0.2, 0.8],
            "anchor_A": [0.1, 0.75, 0.2, 0.75],
            "anchor_B_if_available": [0.1, 0.75, 0.2, 0.75],
            "primary_anchor_score": [0.1, 0.75, 0.2, 0.75],
        }
    )
    features = pd.DataFrame(
        {
            "id": ["b", "d"],
            "fold": [0, 4],
            "label": [1, 1],
            "gate_name": ["G6", "G6"],
            "signature_present": [1, 0],
            "signature_area_ratio": [0.1, 0.0],
            "main_face_score": [0.9, 0.2],
            "portrait_box_area_ratio": [0.2, 0.05],
            "barcode_present": [0, 1],
            "code_area_ratio": [0.0, 0.2],
            "symbol_count": [1, 0],
            "symbol_area_ratio": [0.1, 0.0],
        }
    )
    full = merge_anchor_features(anchor, features)
    full, field_cols = add_field_scores(full)
    candidates = fixed_blend_candidates(full, field_cols)
    for method, scores in candidates.items():
        if method == "primary_anchor":
            continue
        non_gated = full["has_sam3_features"] == 0
        np.testing.assert_allclose(scores.loc[non_gated].to_numpy(), full.loc[non_gated, "primary_anchor_score"].to_numpy())


def test_higher_score_means_more_fraudulent_metric_direction() -> None:
    labels = np.array([0, 0, 1, 1])
    good_scores = np.array([0.05, 0.10, 0.90, 0.95])
    bad_scores = 1.0 - good_scores
    assert score_metrics(labels, good_scores).freuid_error_score < score_metrics(labels, bad_scores).freuid_error_score
