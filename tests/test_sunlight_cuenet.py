from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from freuid.external.sunlight_cuenet import (
    DEFAULT_API_CHECKPOINT_NAME,
    compute_fraud_map_stats,
    discover_checkpoints,
    fraud_score_from_real_score,
    infer_checkpoint_type,
    real_score_from_forged_map,
    select_checkpoint,
)


def test_sunlight_score_direction_converts_real_to_fraud() -> None:
    assert fraud_score_from_real_score(0.93) == pytest.approx(0.07)
    assert fraud_score_from_real_score(0.0) == pytest.approx(1.0)
    assert fraud_score_from_real_score(1.0) == pytest.approx(0.0)


def test_sunlight_map_stats_are_numeric_and_use_forged_max() -> None:
    forged_map = np.array([[0.0, 0.2], [0.6, 0.9]], dtype=float)

    stats = compute_fraud_map_stats(forged_map)

    assert stats["map_max"] == pytest.approx(0.9)
    assert stats["map_mean"] == pytest.approx(0.425)
    assert stats["map_std"] == pytest.approx(np.std(forged_map))
    assert stats["map_p99"] == pytest.approx(np.quantile(forged_map.reshape(-1), 0.99))
    assert stats["map_top1pct_mean"] == pytest.approx(0.9)
    assert stats["map_top5pct_mean"] == pytest.approx(0.9)
    assert stats["map_area_gt_0p3"] == pytest.approx(0.5)
    assert stats["map_area_gt_0p5"] == pytest.approx(0.5)
    assert stats["map_area_gt_0p7"] == pytest.approx(0.25)
    assert stats["cc_count_gt_0p5"] == pytest.approx(1.0)
    assert stats["cc_largest_area_ratio_gt_0p5"] == pytest.approx(0.5)
    assert stats["full_mean"] == pytest.approx(0.425)
    assert stats["upper_left_mean"] == pytest.approx(0.0)
    assert real_score_from_forged_map(forged_map) == pytest.approx(0.1)


def test_checkpoint_type_inference_from_names() -> None:
    assert infer_checkpoint_type(Path(DEFAULT_API_CHECKPOINT_NAME)) == "localization"
    assert infer_checkpoint_type(Path("ICCV2025_DeepID_Detection_1st_Sunlight-002.pt")) == "detection"
    assert infer_checkpoint_type(Path("Re-MTKD_Official_AAAI2025-001.pt")) == "general_ifdl"
    assert infer_checkpoint_type(Path("ICCV2025_DeepID_Sunlight_backbone.pt")) == "backbone"


def test_checkpoint_selection_prefers_default_then_detection(tmp_path: Path) -> None:
    default = tmp_path / DEFAULT_API_CHECKPOINT_NAME
    detection = tmp_path / "ICCV2025_DeepID_Detection_1st_Sunlight-002.pt"
    backbone = tmp_path / "ICCV2025_DeepID_Sunlight_backbone.pt"
    detection.write_bytes(b"det")
    backbone.write_bytes(b"backbone")

    selected_without_default = select_checkpoint(tmp_path)
    assert selected_without_default.path == detection
    assert selected_without_default.candidate_type == "detection"

    default.write_bytes(b"loc")
    selected_with_default = select_checkpoint(tmp_path)
    assert selected_with_default.path == default
    assert selected_with_default.candidate_type == "localization"

    infos = discover_checkpoints(tmp_path)
    assert [info.name for info in infos] == sorted([default.name, detection.name, backbone.name], key=str.lower)
