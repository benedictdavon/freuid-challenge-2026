from __future__ import annotations

import numpy as np
import pandas as pd

from freuid.anomaly.patchcore_fusion import evaluate_patchcore_fusions, fold_local_rank_normalize


def _toy_frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for fold in (0, 4):
        for index in range(20):
            label = 0 if index < 10 else 1
            rows.append(
                {
                    "id": f"{fold}_{index}",
                    "fold": fold,
                    "label": label,
                    "anchor_score": 0.05 if label == 0 else (0.04 if index < 14 else 0.9),
                    "anchor_method": "toy_anchor",
                }
            )
    anchor = pd.DataFrame(rows)
    scores = anchor[["id", "fold", "label"]].copy()
    scores["patchcore_max_distance"] = [0.01 if label == 0 else 0.8 for label in scores["label"]]
    scores["patchcore_top1pct_mean_distance"] = scores["patchcore_max_distance"]
    scores["patchcore_top5pct_mean_distance"] = scores["patchcore_max_distance"]
    scores["patchcore_top10pct_mean_distance"] = scores["patchcore_max_distance"]
    scores["patchcore_p99_distance"] = scores["patchcore_max_distance"]
    return anchor, scores


def test_fold_local_rank_normalization() -> None:
    frame = pd.DataFrame({"fold": [0, 0, 4, 4], "score": [10.0, 20.0, 100.0, 200.0]})

    ranked = fold_local_rank_normalize(frame, "score")

    assert np.allclose(ranked, [0.0, 1.0, 0.0, 1.0])


def test_fusion_keeps_non_nan_scores_and_reports_fn_overlap() -> None:
    anchor, scores = _toy_frames()

    merged, metrics, overlap = evaluate_patchcore_fusions(scores, anchor, patchcore_cols=["patchcore_max_distance"])

    assert np.isfinite(merged["patchcore_max_distance"].to_numpy(dtype=float)).all()
    assert "anchor_plus_0.05_patchcore_max_distance_fold_rank" in set(metrics["method"])
    assert overlap["recovered_anchor_false_negatives"].max() > 0

