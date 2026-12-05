from __future__ import annotations

import numpy as np
import pandas as pd

from freuid.anomaly.patchcore_category_scoring import GPC_SCORE_COLUMNS
from freuid.anomaly.patchcore_fusion import evaluate_patchcore_fusions


def test_generalized_fusion_score_finite() -> None:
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
    for column in GPC_SCORE_COLUMNS:
        scores[column] = [0.01 if label == 0 else 0.8 for label in scores["label"]]

    merged, metrics, overlap = evaluate_patchcore_fusions(scores, anchor, patchcore_cols=list(GPC_SCORE_COLUMNS))

    assert np.isfinite(merged["gpc_robust_score"].to_numpy(dtype=float)).all()
    assert "anchor_plus_0.05_gpc_robust_score_fold_rank" in set(metrics["method"])
    assert overlap["recovered_anchor_false_negatives"].max() > 0

