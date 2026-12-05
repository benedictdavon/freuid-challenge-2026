from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from freuid.external.forensic_fusion import (
    BASELINE_METHOD,
    CALIBRATED_DIAGNOSTIC_METHOD,
    build_e017_fusion_frame,
    checkpoint_prefixes,
    error_overlap,
    evaluate_candidates,
    fit_foldswap_logistic,
    prefix_feature_row,
    prefixed_numeric_columns,
    promotion_decision,
    unavailable_checkpoint_row,
    validate_forensic_feature_frame,
)


def _feature_row(row_id: str, prefix: str = "localization") -> dict[str, object]:
    base = unavailable_checkpoint_row(prefix, "ICCV2025_DeepID_Localization_1st_Sunlight.pt", "")
    base[f"{prefix}_available"] = True
    base[f"{prefix}_error_flag"] = False
    base[f"{prefix}_sunlight_fraud_score"] = 0.25
    base[f"{prefix}_map_min"] = 0.3
    base[f"{prefix}_map_mean"] = 0.4
    return {"id": row_id, **base}


def _full_feature_frame(ids: list[str]) -> pd.DataFrame:
    rows = []
    for index, row_id in enumerate(ids):
        row: dict[str, object] = {"id": row_id}
        for prefix in checkpoint_prefixes():
            features = unavailable_checkpoint_row(prefix, f"{prefix}.pt", "")
            features[f"{prefix}_available"] = True
            features[f"{prefix}_error_flag"] = False
            features[f"{prefix}_sunlight_fraud_score"] = index / max(1, len(ids) - 1)
            features[f"{prefix}_map_min"] = 1.0 - features[f"{prefix}_sunlight_fraud_score"]
            row.update(features)
        rows.append(row)
    return pd.DataFrame(rows)


def _toy_fold_frame() -> pd.DataFrame:
    rows = []
    for fold in (0, 4):
        for index in range(20):
            label = 0 if index < 10 else 1
            e005d = 0.0 if label == 0 else (0.0 if index < 15 else 0.9)
            forensic = 0.0 if label == 0 else 1.0
            bad = 0.0 if label == 0 else (0.0 if index in {15, 16, 17} else 1.0)
            rows.append(
                {
                    "id": f"{fold}_{index}",
                    "fold": fold,
                    "label": label,
                    "e005d_score": e005d,
                    "candidate_good": forensic,
                    "candidate_bad": bad,
                    "localization_sunlight_fraud_score": forensic,
                    "localization_map_min": 1.0 - forensic,
                    "detection_sunlight_fraud_score": forensic,
                    "detection_map_min": 1.0 - forensic,
                }
            )
    return pd.DataFrame(rows)


def test_prefix_feature_row_namespaces_sunlight_features() -> None:
    prefixed = prefix_feature_row(
        "localization",
        {
            "checkpoint_name": "ICCV2025_DeepID_Localization_1st_Sunlight.pt",
            "checkpoint_type": "localization",
            "sunlight_real_score": 0.2,
            "sunlight_fraud_score": 0.8,
            "map_min": 0.1,
            "map_mean": 0.5,
            "runtime_ms": 12.0,
        },
    )

    assert prefixed["localization_checkpoint_name"].endswith("Sunlight.pt")
    assert prefixed["localization_available"] is True
    assert prefixed["localization_sunlight_fraud_score"] == pytest.approx(0.8)
    assert prefixed["localization_map_min"] == pytest.approx(0.1)
    assert "map_min" not in prefixed
    assert "sunlight_fraud_score" not in prefixed


def test_validate_forensic_feature_frame_rejects_duplicate_ids_and_nonfinite_values() -> None:
    valid = _full_feature_frame(["a", "b"])
    validate_forensic_feature_frame(valid)

    duplicate = pd.concat([valid, valid.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate ids"):
        validate_forensic_feature_frame(duplicate)

    nonfinite = valid.copy()
    nonfinite.loc[0, "localization_map_min"] = np.inf
    with pytest.raises(ValueError, match="non-finite"):
        validate_forensic_feature_frame(nonfinite)


def test_build_e017_fusion_frame_rejects_duplicate_oof_ids() -> None:
    features = _full_feature_frame(["a", "b"])
    e005d = pd.DataFrame(
        {
            "id": ["a", "a"],
            "label": [0, 1],
            "fold": [0, 0],
            "score": [0.1, 0.9],
        }
    )
    with pytest.raises(ValueError, match="duplicate ids"):
        build_e017_fusion_frame(features, e005d)


def test_build_e017_fusion_frame_merges_finite_features() -> None:
    ids = ["a", "b"]
    features = _full_feature_frame(ids)
    e005d = pd.DataFrame({"id": ids, "label": [0, 1], "fold": [0, 0], "score": [0.1, 0.9]})

    merged = build_e017_fusion_frame(features, e005d)

    assert merged["e005d_score"].tolist() == [0.1, 0.9]
    for prefix in checkpoint_prefixes():
        assert set(prefixed_numeric_columns(prefix)).issubset(merged.columns)


def test_promotion_decision_passes_when_both_folds_improve_without_new_false_negatives() -> None:
    frame = _toy_fold_frame()
    candidates = {
        BASELINE_METHOD: frame["e005d_score"],
        "E017_good": frame["candidate_good"],
    }
    metrics = evaluate_candidates(frame, candidates)
    overlap = error_overlap(frame, candidates, metrics)

    decision = promotion_decision(metrics, overlap)

    assert decision["verdict"] == "promote_to_all_fold_oof_scoring"
    assert decision["passed_folds"] == 2
    assert all(result["passed"] for result in decision["fold_results"])


def test_promotion_decision_rejects_new_false_negative_heavy_candidate() -> None:
    frame = _toy_fold_frame()
    candidates = {
        BASELINE_METHOD: frame["e005d_score"],
        "E017_bad": frame["candidate_bad"],
    }
    metrics = evaluate_candidates(frame, candidates)
    overlap = error_overlap(frame, candidates, metrics)

    decision = promotion_decision(metrics, overlap)

    assert decision["verdict"] == "reject_or_deprioritize_no_forensic_gain"
    assert decision["passed_folds"] == 0


def test_calibrated_diagnostic_baseline_does_not_trigger_promotion() -> None:
    frame = _toy_fold_frame()
    candidates = {
        BASELINE_METHOD: frame["e005d_score"],
        CALIBRATED_DIAGNOSTIC_METHOD: frame["candidate_good"],
    }
    metrics = evaluate_candidates(frame, candidates)
    overlap = error_overlap(frame, candidates, metrics)

    decision = promotion_decision(metrics, overlap)

    assert decision["verdict"] == "reject_or_deprioritize_no_forensic_gain"
    assert decision["passed_folds"] == 0


def test_fit_foldswap_logistic_returns_finite_scores_for_fold0_fold4() -> None:
    frame = _toy_fold_frame()

    result = fit_foldswap_logistic(frame)

    assert result.skipped_reason is None
    assert result.scores is not None
    assert len(result.scores) == len(frame)
    assert np.isfinite(result.scores.to_numpy()).all()
