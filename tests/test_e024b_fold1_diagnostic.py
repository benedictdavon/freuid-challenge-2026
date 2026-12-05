from __future__ import annotations

import numpy as np
import pandas as pd

from freuid.metrics.freuid import score_metrics
from scripts.e024b_fold1_diagnostic import candidate_grid, candidate_score, evaluate_candidates, metric_bundle_fast, nested_select


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": [f"id{i}" for i in range(12)],
            "fold": [0] * 4 + [1] * 4 + [2] * 4,
            "label": [0, 0, 1, 1] * 3,
            "anchor_score": [0.01, 0.20, 0.70, 0.90, 0.02, 0.30, 0.65, 0.85, 0.03, 0.25, 0.60, 0.95],
            "gpc_p99_rank": [0.05, 0.40, 0.80, 0.95, 0.06, 0.45, 0.75, 0.90, 0.07, 0.35, 0.70, 1.00],
            "anchor_rank": [0.00, 0.33, 0.66, 1.00] * 3,
        }
    )


def test_candidate_score_low_risk_gate_preserves_rows() -> None:
    frame = _frame()
    scored = candidate_score(frame, 0.10, gate="protect_anchor_low20_p99_ge_0p50")
    plain = candidate_score(frame, 0.10, gate="none")

    preserved = (frame["anchor_rank"].to_numpy() < 0.20) | (frame["gpc_p99_rank"].to_numpy() < 0.50)
    np.testing.assert_allclose(scored[preserved], frame["anchor_score"].to_numpy()[preserved])
    assert np.any(np.abs(scored[~preserved] - plain[~preserved]) < 1e-12)


def test_nested_select_returns_one_selection_per_fold() -> None:
    frame = _frame()
    candidates = candidate_grid((0.03, 0.05), ("none", "p99_ge_0p50"))
    metrics, overlap = evaluate_candidates(frame, candidates)
    selection, summary = nested_select(frame, candidates)

    assert set(metrics["fold"].astype(str)) == {"all", "0", "1", "2"}
    assert set(overlap["fold"].astype(str)) == {"all", "0", "1", "2"}
    assert selection["heldout_fold"].tolist() == [0, 1, 2]
    assert summary.loc[0, "method"] == "nested_selected_e024b"
    assert np.isfinite(summary.loc[0, "freuid_error_score"])


def test_metric_bundle_fast_matches_project_metric() -> None:
    labels = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    scores = np.array([0.05, 0.20, 0.30, 0.95, 0.40, 0.60, 0.80, 0.99])

    fast = metric_bundle_fast(labels, scores)
    expected = score_metrics(labels, scores)

    assert fast["freuid_error_score"] == expected.freuid_error_score
    assert fast["audet"] == expected.audet
    assert fast["apcer_at_1pct_bpcer"] == expected.apcer_at_1pct_bpcer
    assert fast["threshold_at_1pct_bpcer"] == expected.threshold_at_1pct_bpcer
