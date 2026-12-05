from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from scripts.e017_tta_probe import (
    build_tta_transform,
    build_public_candidate_scores,
    candidate_scores,
    center_crop_fraction,
    evaluate_candidates,
    promotion_decision,
    validate_diagnostic_frame,
)


def _config() -> dict:
    return {
        "model": {
            "image_size": 16,
            "mean": [0.5, 0.5, 0.5],
            "std": [0.5, 0.5, 0.5],
            "interpolation": "nearest",
        },
        "augmentations": {
            "safe_only": False,
            "resize_behavior": "direct_square_resize_no_padding",
            "valid": {"resize_behavior": "direct_square_resize_no_padding"},
        },
    }


def test_center_crop_fraction_is_stable() -> None:
    image = Image.new("RGB", (100, 60), (255, 255, 255))

    cropped = center_crop_fraction(image, 0.95)

    assert cropped.size == (95, 57)
    with pytest.raises(ValueError):
        center_crop_fraction(image, 0.0)


def test_tta_transforms_return_finite_tensors() -> None:
    image = Image.new("RGB", (20, 10), (10, 20, 30))

    for view in ("original", "letterbox", "center_crop_0p95", "hflip"):
        tensor = build_tta_transform(_config(), view)(image)
        assert tuple(tensor.shape) == (3, 16, 16)
        assert torch.isfinite(tensor).all()


def test_validate_diagnostic_frame_rejects_duplicate_ids() -> None:
    frame = pd.DataFrame(
        {
            "id": ["a", "a"],
            "label": [0, 1],
            "fold": [0, 0],
            "score_E002_original": [0.1, 0.9],
            "score_E005d_original": [0.1, 0.9],
        }
    )

    with pytest.raises(ValueError, match="duplicate"):
        validate_diagnostic_frame(frame)


def test_candidate_scores_and_promotion_decision_shape() -> None:
    labels = np.array([0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1], dtype=int)
    base = np.array([0.02, 0.04, 0.12, 0.18, 0.35, 0.50, 0.70, 0.90, 0.03, 0.08, 0.45, 0.92])
    tta = np.array([0.01, 0.03, 0.08, 0.14, 0.55, 0.60, 0.82, 0.95, 0.02, 0.05, 0.62, 0.97])
    frame = pd.DataFrame(
        {
            "id": [f"id{i}" for i in range(len(labels))],
            "label": labels,
            "fold": [0] * 8 + [4] * 4,
            "score_E002_original": base,
            "score_E005d_original": base,
            "score_E002_letterbox": tta,
            "score_E005d_letterbox": tta,
            "score_e014_best_fusion": base,
        }
    )

    candidates, _params = candidate_scores(frame, ["original", "letterbox"])
    metrics = evaluate_candidates(frame, candidates)
    from scripts.e017_tta_probe import error_overlap

    overlap = error_overlap(frame, candidates)
    decision = promotion_decision(metrics, overlap, min_fold_delta=0.0)

    assert "primary_anchor_current_best_available" in candidates
    assert not metrics.empty
    assert decision["required_folds"] == 2
    assert "selected_method" in decision


def test_candidate_scores_accept_non_contiguous_indices() -> None:
    frame = pd.DataFrame(
        {
            "id": ["a", "b", "c", "d"],
            "label": [0, 1, 0, 1],
            "fold": [0, 0, 4, 4],
            "score_E002_original": [0.1, 0.8, 0.2, 0.9],
            "score_E005d_original": [0.1, 0.7, 0.3, 0.95],
            "score_E002_letterbox": [0.2, 0.9, 0.25, 0.85],
            "score_E005d_letterbox": [0.05, 0.75, 0.28, 0.93],
            "score_e014_best_fusion": [0.1, 0.8, 0.2, 0.9],
        },
        index=[10, 11, 55987, 55988],
    )

    candidates, _params = candidate_scores(frame, ["original", "letterbox"])
    metrics = evaluate_candidates(frame, candidates)

    assert "primary_anchor_current_best_available" in candidates
    assert set(metrics["fold"]) == {0, 4, "fold0_fold4"}


def test_build_public_candidate_scores_applies_fold_params() -> None:
    e002 = pd.DataFrame(
        {
            "id": ["a", "b"],
            "score_1": [0.1, 0.9],
            "score_2": [0.2, 0.8],
            "score_3": [0.3, 0.7],
            "score_4": [0.4, 0.6],
            "score_5": [0.5, 0.5],
        }
    )
    e005d = e002.copy()
    tta = pd.DataFrame(
        {
            "id": ["a", "b"],
            "score_1": [0.2, 0.8],
            "score_2": [0.3, 0.7],
            "score_3": [0.4, 0.6],
            "score_4": [0.5, 0.5],
            "score_5": [0.6, 0.4],
        }
    )
    params = {
        "calibration": {
            "per_fold_platt": {
                "score_E002_original": {str(fold): {"a": 1.0, "b": 0.0} for fold in range(5)},
                "score_E005d_original_plus_center_crop_0p95_mean": {
                    str(fold): {"a": 1.0, "b": 0.0} for fold in range(5)
                },
            }
        }
    }

    result = build_public_candidate_scores(e002, e005d, tta, params)

    assert result["id"].tolist() == ["a", "b"]
    assert np.isfinite(result["score"].to_numpy()).all()
    assert result.loc[result["id"] == "b", "score"].iloc[0] > result.loc[result["id"] == "a", "score"].iloc[0]
