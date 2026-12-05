from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.e025a_genuine_tail_selective_rescue import (
    attach_cross_fitted_genuine_percentiles,
    candidate_grid,
    candidate_score,
    genuine_percentile,
    prepare_percentiles,
)


def test_genuine_percentile_uses_the_declared_plus_one_formula() -> None:
    values = np.asarray([0.0, 0.5, 1.0, 2.0])
    calibration = np.asarray([0.0, 0.5, 1.0])

    np.testing.assert_allclose(genuine_percentile(values, calibration), [0.5, 0.75, 1.0, 1.0])


def test_cross_fitted_percentiles_exclude_the_target_fold_genuine_rows() -> None:
    frame = pd.DataFrame(
        {
            "fold": [0, 0, 1, 1],
            "label": [0, 1, 0, 1],
            "score": [100.0, 50.0, 0.0, 0.2],
        }
    )

    result = attach_cross_fitted_genuine_percentiles(frame, ("score",))

    # Fold 0 calibrates only against fold 1's genuine score (0.0), so 50 and 100 are both tail value 1.0.
    np.testing.assert_allclose(result.loc[result["fold"].eq(0), "q_score"], [1.0, 1.0])
    # Fold 1 calibrates only against fold 0's genuine score (100.0).
    np.testing.assert_allclose(result.loc[result["fold"].eq(1), "q_score"], [0.5, 0.5])


def test_rescue_is_one_sided_and_limited_to_the_tail_gate() -> None:
    frame = pd.DataFrame(
        {
            "q_e024c_score": [0.96, 0.96, 0.80],
            "q_e024c2_mean_raw": [0.99, 0.96, 1.00],
            "q_e024c_max_raw": [0.99, 0.96, 1.00],
            "q_text_like_raw": [0.99, 0.96, 1.00],
            "q_code_like_raw": [0.99, 0.96, 1.00],
        }
    )
    spec = {
        "family": "local_aggressive_e024c2_tail_interpolation",
        "base_component": "e024c_score",
        "auxiliary_component": "e024c2_mean_raw",
        "gate_mode": "max_aux",
        "weight": 0.08,
        "delta": 0.02,
        "base_lower": 0.95,
        "base_upper": 0.995,
        "aux_threshold": 0.98,
    }

    scores, mask = candidate_score(frame, spec)

    np.testing.assert_array_equal(mask, [True, False, False])
    np.testing.assert_allclose(scores, [0.9608, 0.96, 0.80])
    assert np.all(scores >= frame["q_e024c_score"].to_numpy())


def test_both_text_and_code_gate_requires_both_genuine_tail_percentiles() -> None:
    raw = pd.DataFrame(
        {
            "fold": [0, 0, 1, 1],
            "label": [0, 1, 0, 1],
            "e005d_score": [0.1, 0.9, 0.2, 0.8],
            "e024c_score": [0.1, 0.9, 0.2, 0.8],
            "e024c_max_raw": [0.1, 0.9, 0.2, 0.8],
            "e024c2_mean_raw": [0.1, 0.9, 0.2, 0.8],
            "text_like_top5_distance": [0.1, 0.9, 0.2, 0.8],
            "code_like_top5_distance": [0.9, 0.1, 0.2, 0.8],
        }
    )
    frame = prepare_percentiles(raw, cross_fitted=True)
    spec = {
        "family": "public_safe_e024c2",
        "base_component": "e005d_score",
        "auxiliary_component": "e024c2_mean_raw",
        "gate_mode": "both_text_code",
        "weight": 0.08,
        "delta": 0.0,
        "base_lower": 0.5,
        "base_upper": 1.0,
        "aux_threshold": 0.9,
    }

    _scores, mask = candidate_score(frame, spec)

    assert not mask[1]


def test_grid_contains_public_safe_local_and_both_agree_variants() -> None:
    grid = candidate_grid(("e005d_score", "e024c_score", "e024c_max_raw", "e024c2_mean_raw", "fraudproto_top1000_raw"))
    families = {str(spec["family"]) for spec in grid}
    modes = {str(spec["gate_mode"]) for spec in grid}

    assert "public_safe" in families
    assert "local_aggressive_e024c2_tail_interpolation" in families
    assert "local_aggressive_fraudproto" in families
    assert "both_text_code" in modes
