from __future__ import annotations

import pandas as pd

from freuid.fields.selective_gating import GateConfig, assign_gate_flags, capped_ids, long_gate_manifest


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": [f"id{i}" for i in range(12)],
            "fold": [0] * 6 + [4] * 6,
            "label": [0, 1, 0, 1, 0, 1] * 2,
            "score_e002": [0.1, 0.2, 0.52, 0.57, 0.9, 0.95, 0.12, 0.18, 0.55, 0.60, 0.88, 0.97],
            "score_e005d": [0.1, 0.8, 0.50, 0.55, 0.91, 0.30, 0.10, 0.77, 0.54, 0.61, 0.89, 0.33],
            "primary_anchor_score": [0.1, 0.2, 0.49, 0.54, 0.9, 0.95, 0.12, 0.18, 0.52, 0.58, 0.88, 0.97],
        }
    )


def test_gate_flags_are_label_free_when_thresholds_fixed() -> None:
    frame = _frame()
    thresholds = {0: 0.5, 4: 0.55}
    first = assign_gate_flags(frame, thresholds)
    flipped = frame.copy()
    flipped["label"] = 1 - flipped["label"]
    second = assign_gate_flags(flipped, thresholds)
    gate_cols = [col for col in first.columns if col.startswith("gate_")]
    pd.testing.assert_frame_equal(first[gate_cols], second[gate_cols])


def test_manifest_cap_is_deterministic_and_bounded() -> None:
    frame = assign_gate_flags(_frame(), {0: 0.5, 4: 0.55})
    config = GateConfig(primary_gate="G6", hard_cap=3, seed=42)
    manifest = long_gate_manifest(frame, config)
    selected = manifest.loc[manifest["selected_for_sam3"].astype(bool)]
    assert len(selected) <= 3
    assert selected["gate_name"].nunique() == 1
    assert selected["gate_name"].iloc[0] == "G6"
    assert capped_ids(manifest.loc[manifest["gate_name"] == "G6"], 3, seed=42) == selected.sort_values("gate_cap_rank")["id"].tolist()
