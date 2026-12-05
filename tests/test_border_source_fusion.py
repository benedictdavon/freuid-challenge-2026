from __future__ import annotations

import numpy as np
import pandas as pd

from freuid.regions.border_source_fusion import evaluate_anchor_and_region_fusions, promotion_decision, rank_normalize_by_fold


def _frame() -> pd.DataFrame:
    labels = np.array([0, 0, 0, 1, 1, 1, 0, 0, 1, 1], dtype=int)
    anchor = np.array([0.02, 0.05, 0.10, 0.35, 0.60, 0.85, 0.03, 0.08, 0.42, 0.90])
    region = np.array([0.01, 0.04, 0.09, 0.50, 0.70, 0.95, 0.02, 0.07, 0.55, 0.98])
    return pd.DataFrame(
        {
            "id": [f"id{i}" for i in range(len(labels))],
            "fold": [0] * 6 + [4] * 4,
            "label": labels,
            "primary_anchor_score": anchor,
            "doc_crop_score": region,
        }
    )


def test_rank_normalization_finite_by_fold() -> None:
    frame = _frame()
    ranks = rank_normalize_by_fold(frame, "doc_crop_score")
    assert np.isfinite(ranks).all()
    assert ranks.min() >= 0.0
    assert ranks.max() <= 1.0


def test_fusion_scores_are_finite_and_higher_fraud_direction() -> None:
    frame = _frame()
    metrics, overlap, methods = evaluate_anchor_and_region_fusions(frame)
    assert not metrics.empty
    assert not overlap.empty
    assert "anchor_only" in methods
    assert np.isfinite(metrics["freuid_error_score"].to_numpy(dtype=float)).all()
    for scores in methods.values():
        assert np.mean(scores[frame["label"].to_numpy() == 1]) > np.mean(scores[frame["label"].to_numpy() == 0])


def test_promotion_decision_shape() -> None:
    frame = _frame()
    metrics, overlap, _methods = evaluate_anchor_and_region_fusions(frame)
    decision = promotion_decision(metrics, overlap, min_delta=0.0)
    assert "verdict" in decision
    assert len(decision["fold_decisions"]) == 2

