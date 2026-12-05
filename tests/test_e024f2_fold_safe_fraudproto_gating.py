from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.e024f_fraud_prototype_text_code_patchcore import PrototypeSpec
from scripts.e024f2_fold_safe_fraudproto_gating import candidate_grid, candidate_score, nested_candidate_grid, overlap_vs_e024c


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "anchor_score": [0.2, 0.8, 0.4],
            "e024c_score": [0.25, 0.75, 0.45],
            "e024c_text_code_fold_rank": [0.8, 0.4, 0.7],
            "top1000_text_code_fold_rank": [1.0, 0.0, 0.9],
        }
    )


def test_candidate_grid_includes_requested_fold_safe_families() -> None:
    grid = candidate_grid([PrototypeSpec("top1000", 1000)])
    methods = {str(spec["method"]) for spec in grid}

    assert "e024c_baseline" in methods
    assert "fraudproto_top1000_w0p07_gate_e024c_rank_ge_0p7" in methods
    assert "fraudproto_top1000_w0p05_blend_e024c0p75_e024f0p25" in methods
    assert "fraudproto_top1000_w0p03_agree_anchor_direction" in methods
    assert "fraudproto_top1000_w0p07_cap_delta_0p02" in methods


def test_nested_candidate_grid_excludes_plain_e024f_controls() -> None:
    nested = nested_candidate_grid(candidate_grid([PrototypeSpec("top1000", 1000)]))
    strategies = {str(spec["strategy"]) for spec in nested}

    assert "plain_e024f" not in strategies
    assert "e024c_baseline" in strategies
    assert "agree_rank_side" in strategies


def test_gate_uses_e024f_only_above_e024c_rank_threshold() -> None:
    spec = {
        "method": "gate",
        "prototype_variant": "top1000",
        "anchor_weight": 0.10,
        "strategy": "gate_e024c_rank",
        "gate_threshold": 0.70,
    }

    scores = candidate_score(_frame(), spec)

    np.testing.assert_allclose(scores, [0.28, 0.75, 0.45])


def test_blend_combines_e024c_and_e024f_scores() -> None:
    spec = {
        "method": "blend",
        "prototype_variant": "top1000",
        "anchor_weight": 0.10,
        "strategy": "blend_e024c_e024f",
        "blend_e024c_share": 0.75,
    }

    scores = candidate_score(_frame(), spec)

    np.testing.assert_allclose(scores, [0.2575, 0.7425, 0.45])


def test_cap_limits_per_image_e024f_correction_vs_e024c() -> None:
    spec = {
        "method": "cap",
        "prototype_variant": "top1000",
        "anchor_weight": 0.50,
        "strategy": "cap_delta_vs_e024c",
        "cap_value": 0.05,
    }

    scores = candidate_score(_frame(), spec)

    np.testing.assert_allclose(scores, [0.30, 0.70, 0.50])


def test_overlap_vs_e024c_renames_baseline_error_counts() -> None:
    labels = np.asarray([0, 0, 1, 1])
    e024c = np.asarray([0.1, 0.9, 0.8, 0.2])
    candidate = np.asarray([0.1, 0.9, 0.1, 0.9])

    overlap = overlap_vs_e024c(labels, e024c, candidate)

    assert "e024c_false_negatives" in overlap
    assert "new_false_negatives_vs_e024c" in overlap
    assert "new_false_negatives_vs_anchor" not in overlap
