from __future__ import annotations

import pandas as pd

from scripts.e014_candidate_b_public_submission import build_submission


def test_build_submission_accepts_available_public_status(tmp_path) -> None:
    sample = tmp_path / "sample_submission.csv"
    resolution = tmp_path / "test_id_resolution.csv"
    output = tmp_path / "submission.csv"
    pd.DataFrame({"id": ["a", "b", "c"], "label": [0.0, 0.0, 0.0]}).to_csv(sample, index=False)
    pd.DataFrame(
        {
            "id": ["a", "b", "c"],
            "status": ["available_public_test", "unreleased_private_placeholder", "available_public_test"],
            "image_path": ["public/a.jpg", "", "public/c.jpg"],
            "resolved_path": ["data/public/a.jpg", "", "data/public/c.jpg"],
        }
    ).to_csv(resolution, index=False)
    candidate = pd.DataFrame({"id": ["a", "c"], "score": [0.25, 0.75]})

    stats = build_submission(candidate, sample, resolution, output)
    submission = pd.read_csv(output, dtype={"id": str})

    assert stats["rows"] == 3
    assert stats["available_public_rows"] == 2
    assert stats["private_placeholder_rows"] == 1
    assert stats["nonzero_private_placeholders"] == 0
    assert submission["id"].tolist() == ["a", "b", "c"]
    assert submission["label"].tolist() == [0.25, 0.0, 0.75]
