from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.e024c_public_inference import (
    build_public_e024c_predictions,
    build_submission_stub,
    build_text_code_rank_frame,
    public_score_path,
)


def test_build_text_code_rank_frame_uses_foldwise_text_code_max(tmp_path) -> None:
    prediction_dir = tmp_path / "predictions"
    prediction_dir.mkdir()
    pd.DataFrame(
        {
            "id": ["a", "b", "c"],
            "text_like_top5_distance": [0.1, 0.7, 0.3],
            "code_like_top5_distance": [0.6, 0.2, 0.4],
        }
    ).to_csv(public_score_path(prediction_dir, 0), index=False)
    pd.DataFrame(
        {
            "id": ["a", "b", "c"],
            "text_like_top5_distance": [0.9, 0.4, 0.1],
            "code_like_top5_distance": [0.2, 0.8, 0.3],
        }
    ).to_csv(public_score_path(prediction_dir, 1), index=False)

    ranks = build_text_code_rank_frame(prediction_dir, folds=(0, 1)).sort_values("id").reset_index(drop=True)

    assert ranks["id"].tolist() == ["a", "b", "c"]
    np.testing.assert_allclose(ranks["text_code_max_fold0"], [0.6, 0.7, 0.4])
    np.testing.assert_allclose(ranks["text_code_max_fold1"], [0.9, 0.8, 0.3])
    np.testing.assert_allclose(ranks["e024c_text_code_rank"], [0.75, 0.75, 0.0])


def test_build_public_e024c_predictions_uses_validated_weight(tmp_path) -> None:
    anchor_path = tmp_path / "anchor.csv"
    output_path = tmp_path / "e024c.csv"
    pd.DataFrame({"id": ["a", "b", "c"], "score": [0.2, 0.4, 0.8]}).to_csv(anchor_path, index=False)
    ranks = pd.DataFrame({"id": ["a", "b", "c"], "e024c_text_code_rank": [0.0, 0.5, 1.0]})

    predictions = build_public_e024c_predictions(anchor_path=anchor_path, text_code_ranks=ranks, output_path=output_path)

    np.testing.assert_allclose(predictions["score"].to_numpy(), [0.19, 0.405, 0.81])
    assert output_path.exists()


def test_build_submission_stub_preserves_sample_order_and_private_zeroes(tmp_path) -> None:
    predictions = pd.DataFrame({"id": ["public_b", "public_a"], "score": [0.7, 0.2]})
    sample_path = tmp_path / "sample.csv"
    resolution_path = tmp_path / "resolution.csv"
    output_path = tmp_path / "submission.csv"
    pd.DataFrame({"id": ["private_x", "public_a", "public_b"], "label": [0.0, 0.0, 0.0]}).to_csv(sample_path, index=False)
    pd.DataFrame(
        {
            "id": ["public_a", "public_b", "private_x"],
            "status": ["available_public_test", "available_public_test", "unreleased_private_placeholder"],
        }
    ).to_csv(resolution_path, index=False)

    stats = build_submission_stub(
        predictions=predictions,
        sample_submission_path=sample_path,
        resolution_path=resolution_path,
        output_path=output_path,
    )

    submission = pd.read_csv(output_path, dtype={"id": str})
    assert submission["id"].tolist() == ["private_x", "public_a", "public_b"]
    np.testing.assert_allclose(submission["label"].to_numpy(), [0.0, 0.2, 0.7])
    assert stats["private_placeholder_rows"] == 1
    assert stats["private_nonzero_placeholders"] == 0
