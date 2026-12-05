from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.e024f2_public_submission import (
    build_public_e024f2_predictions,
    build_public_fraudproto_rank_frame,
    public_fraudproto_score_path,
)


def test_build_public_fraudproto_rank_frame_uses_mean_fold_rank(tmp_path) -> None:
    prediction_dir = tmp_path / "predictions"
    (prediction_dir / "top1000").mkdir(parents=True)
    pd.DataFrame(
        {
            "id": ["a", "b", "c"],
            "text_code_fraudproto_max_raw_component": [0.1, 0.9, 0.5],
        }
    ).to_csv(public_fraudproto_score_path(prediction_dir, "top1000", 0), index=False)
    pd.DataFrame(
        {
            "id": ["a", "b", "c"],
            "text_code_fraudproto_max_raw_component": [0.8, 0.2, 0.4],
        }
    ).to_csv(public_fraudproto_score_path(prediction_dir, "top1000", 1), index=False)

    ranks = build_public_fraudproto_rank_frame(prediction_dir, "top1000", folds=(0, 1)).sort_values("id").reset_index(drop=True)

    assert ranks["id"].tolist() == ["a", "b", "c"]
    np.testing.assert_allclose(ranks["top1000_fraudproto_rank_fold0"], [0.0, 1.0, 0.5])
    np.testing.assert_allclose(ranks["top1000_fraudproto_rank_fold1"], [1.0, 0.0, 0.5])
    np.testing.assert_allclose(ranks["e024f2_top1000_fraudproto_rank"], [0.5, 0.5, 0.5])


def test_build_public_e024f2_predictions_applies_agree_rank_side_gate(tmp_path) -> None:
    e024c_path = tmp_path / "e024c.csv"
    output_path = tmp_path / "e024f2.csv"
    pd.DataFrame(
        {
            "id": ["low_agree", "disagree", "high_agree"],
            "score": [0.20, 0.40, 0.60],
            "e017_anchor_score": [0.10, 0.20, 0.30],
            "e024c_text_code_rank": [0.10, 0.80, 0.90],
        }
    ).to_csv(e024c_path, index=False)
    ranks = pd.DataFrame(
        {
            "id": ["low_agree", "disagree", "high_agree"],
            "e024f2_top1000_fraudproto_rank": [0.20, 0.20, 1.00],
        }
    )

    predictions = build_public_e024f2_predictions(e024c_predictions_path=e024c_path, fraudproto_ranks=ranks, output_path=output_path)

    np.testing.assert_allclose(predictions["e024f2_fraudproto_score"].to_numpy(), [0.107, 0.20, 0.349])
    np.testing.assert_allclose(predictions["score"].to_numpy(), [0.107, 0.40, 0.349])
    assert predictions["e024f2_use_fraudproto"].tolist() == [True, False, True]
    assert output_path.exists()
