from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts.e017_seed_bagging_diagnostic import (
    MAIN_SEED_BAG_CANDIDATE,
    PRIMARY_ANCHOR,
    candidate_scores,
    error_overlap,
    evaluate_candidates,
    promotion_decision,
    validate_seed_bagging_frame,
)


def _toy_frame() -> pd.DataFrame:
    rows = []
    for fold in (0, 4):
        for index in range(20):
            label = 0 if index < 10 else 1
            seed42 = 0.05 if label == 0 else (0.04 if index < 15 else 0.90)
            seed202 = 0.04 if label == 0 else 0.92
            e002 = 0.03 if label == 0 else (0.12 if index < 14 else 0.85)
            rows.append(
                {
                    "id": f"{fold}_{index}",
                    "fold": fold,
                    "label": label,
                    "score_e002": e002,
                    "score_e005d_seed42": seed42,
                    "score_e005d_seed202": seed202,
                }
            )
    return pd.DataFrame(rows)


def test_validate_seed_bagging_frame_rejects_duplicate_ids() -> None:
    frame = _toy_frame()
    duplicate = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)

    with pytest.raises(ValueError, match="duplicate ids"):
        validate_seed_bagging_frame(duplicate)


def test_candidate_scores_include_main_and_primary_anchor() -> None:
    frame = _toy_frame()

    candidates, params = candidate_scores(frame)

    assert PRIMARY_ANCHOR in candidates
    assert MAIN_SEED_BAG_CANDIDATE in candidates
    assert "per_fold_platt" in params
    assert np.isfinite(candidates[MAIN_SEED_BAG_CANDIDATE].to_numpy(dtype=float)).all()


def test_promotion_decision_promotes_stable_improving_seed_bag() -> None:
    frame = _toy_frame()
    candidates = {
        PRIMARY_ANCHOR: frame["score_e005d_seed42"],
        MAIN_SEED_BAG_CANDIDATE: frame["score_e005d_seed202"],
    }
    metrics = evaluate_candidates(frame, candidates)
    overlap = error_overlap(frame, candidates)

    decision = promotion_decision(metrics, overlap)

    assert decision["verdict"] == "promote_to_next_fold_or_full_oof"
    assert decision["stable_folds"] == 2
    assert decision["improved_folds"] >= 1
