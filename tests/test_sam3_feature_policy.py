from __future__ import annotations

import numpy as np
import pandas as pd

from freuid.fields.field_features import Box
from freuid.fields.sam3_feature_extraction import derive_image_features, make_raw_box_row, make_timing_row, select_group_boxes
from freuid.fields.sam3_prompt_policy import FAST_PROMPTS, PROMPTS, group_for_prompt


def test_fast_prompt_policy_is_subset_not_full_alias_list() -> None:
    assert FAST_PROMPTS == (
        "face",
        "headshot",
        "signature",
        "document title",
        "logo",
        "barcode",
        "QR code",
        "PDF417 barcode",
        "guilloche pattern",
    )
    assert set(FAST_PROMPTS).issubset(set(PROMPTS))
    assert len(FAST_PROMPTS) < len(PROMPTS)
    assert group_for_prompt("face").name == "portrait_identity"
    assert group_for_prompt("guilloche pattern").diagnostic_only is True


def test_feature_derivation_is_finite_and_has_no_export_path_columns() -> None:
    record = {"id": "a", "fold": 0, "label": 1, "gate_name": "G6"}
    raw = pd.DataFrame(
        [
            make_raw_box_row(raw_box_id=0, record=record, width=100, height=100, prompt="face", alias_rank=1, score=0.9, box=Box(10, 10, 40, 40), runtime_ms=10),
            make_raw_box_row(raw_box_id=1, record=record, width=100, height=100, prompt="headshot", alias_rank=1, score=0.8, box=Box(5, 5, 50, 60), runtime_ms=10),
            make_raw_box_row(raw_box_id=2, record=record, width=100, height=100, prompt="signature", alias_rank=1, score=0.7, box=Box(60, 70, 95, 80), runtime_ms=10),
            make_raw_box_row(raw_box_id=3, record=record, width=100, height=100, prompt="logo", alias_rank=1, score=0.6, box=Box(0, 0, 99, 99), runtime_ms=10),
        ]
    )
    timing = pd.DataFrame([make_timing_row(record, "face", 10, 1), make_timing_row(record, "headshot", 10, 1)])
    raw, selected = select_group_boxes(raw, min_area_ratio=0.0005, near_full_area_ratio=0.95, nms_iou=0.5, max_total_selected=8)
    features = derive_image_features(pd.DataFrame([record]), raw, selected, timing)
    numeric = features.select_dtypes(include=[np.number])
    assert np.isfinite(numeric.to_numpy(dtype=float)).all()
    forbidden = [col for col in features.columns if "crop_path" in col or "mask_path" in col or "visualization_path" in col or "raw_image_path" in col]
    assert forbidden == []
    assert features.loc[0, "signature_present"] == 1
    assert features.loc[0, "portrait_identity_present"] == 1
