from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.e020_final_hardening import blend_logit, blend_rank, validate_submission_stub


def test_validate_submission_stub_accepts_ordered_zero_placeholders(tmp_path) -> None:
    sample = tmp_path / "sample.csv"
    submission = tmp_path / "submission.csv"
    pd.DataFrame({"id": ["a", "b", "c"], "label": [0, 0, 0]}).to_csv(sample, index=False)
    pd.DataFrame({"id": ["a", "b", "c"], "label": [0.25, 0.75, 0.0]}).to_csv(submission, index=False)

    result = validate_submission_stub(submission, sample, {"a", "b"})

    assert result["status"] == "pass"
    assert result["available_public_rows"] == 2
    assert result["private_placeholder_rows"] == 1
    assert result["nonzero_private_placeholders"] == 0


def test_validate_submission_stub_rejects_reordered_ids(tmp_path) -> None:
    sample = tmp_path / "sample.csv"
    submission = tmp_path / "submission.csv"
    pd.DataFrame({"id": ["a", "b", "c"], "label": [0, 0, 0]}).to_csv(sample, index=False)
    pd.DataFrame({"id": ["b", "a", "c"], "label": [0.75, 0.25, 0.0]}).to_csv(submission, index=False)

    result = validate_submission_stub(submission, sample, {"a", "b"})

    assert result["status"] == "fail"
    assert "id order differs" in result["issues"]


def test_blend_helpers_preserve_index_and_bounds() -> None:
    frame = pd.DataFrame({"fold": [0, 0, 4, 4]}, index=[10, 11, 20, 21])
    primary = pd.Series([0.1, 0.9, 0.2, 0.8], index=frame.index)
    secondary = pd.Series([0.2, 0.7, 0.4, 0.6], index=frame.index)

    logit_blend = blend_logit(primary, secondary, 0.05)
    rank_blend = blend_rank(frame, primary, secondary, 0.05)

    assert logit_blend.index.tolist() == frame.index.tolist()
    assert rank_blend.index.tolist() == frame.index.tolist()
    assert np.isfinite(logit_blend.to_numpy()).all()
    assert np.isfinite(rank_blend.to_numpy()).all()
    assert ((logit_blend >= 0.0) & (logit_blend <= 1.0)).all()
    assert ((rank_blend >= 0.0) & (rank_blend <= 1.0)).all()
