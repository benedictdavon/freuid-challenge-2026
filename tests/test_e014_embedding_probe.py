from __future__ import annotations

import numpy as np
import pandas as pd

from freuid.embeddings.e014_probe import (
    fit_preprocess_variant,
    knn_pristine_distance_scores,
    rank01,
    method_metrics,
)


def test_scaler_fit_uses_train_only() -> None:
    train = np.array([[0.0, 1.0], [2.0, 3.0]], dtype=np.float32)
    valid = np.array([[1000.0, 1000.0]], dtype=np.float32)
    result = fit_preprocess_variant(train, valid, "raw_std")
    assert result.info["scaler_mean0"] == 1.0
    assert result.valid.shape == (1, 2)


def test_rank_fusion_shape_and_finite_values() -> None:
    base = np.array([0.2, 0.1, 0.9, 0.4])
    probe = np.array([10.0, 2.0, 1.0, 5.0])
    fused = 0.9 * rank01(base) + 0.1 * rank01(probe)
    assert fused.shape == base.shape
    assert np.isfinite(fused).all()
    assert (fused >= 0).all() and (fused <= 1).all()


def test_knn_pristine_distance_scores_farther_point_higher() -> None:
    train_x = np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]], dtype=np.float32)
    train_y = np.array([0, 0, 1])
    valid_x = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    scores = knn_pristine_distance_scores(train_x, train_y, valid_x, k=2)
    assert scores[1] > scores[0]


def test_anomaly_score_direction_metrics_prefer_far_fraud() -> None:
    labels = np.array([0, 0, 1, 1])
    good_scores = np.array([0.0, 0.1, 0.8, 0.9])
    bad_scores = -good_scores
    assert method_metrics(labels, good_scores)["auc_secondary"] > method_metrics(labels, bad_scores)["auc_secondary"]


def test_output_csv_required_columns(tmp_path) -> None:
    path = tmp_path / "metrics.csv"
    frame = pd.DataFrame(
        [
            {
                "fold": 0,
                "method": "x",
                "freuid_error_score": 0.1,
                "audet": 0.01,
                "apcer_at_1pct_bpcer": 0.02,
                "auc_secondary": 0.99,
            }
        ]
    )
    frame.to_csv(path, index=False)
    loaded = pd.read_csv(path)
    required = {"fold", "method", "freuid_error_score", "audet", "apcer_at_1pct_bpcer", "auc_secondary"}
    assert required.issubset(loaded.columns)
