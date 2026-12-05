from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from freuid.fields.field_features import Box
from freuid.regions.border_source_features import compute_region_features
from freuid.regions.document_geometry import detect_document_region, full_image_box


def test_full_image_box_behavior() -> None:
    box = full_image_box(40, 20)
    assert box == Box(0.0, 0.0, 40.0, 20.0)


def test_document_detection_falls_back_for_blank_image() -> None:
    image = Image.new("RGB", (80, 50), (255, 255, 255))
    detection = detect_document_region(image)
    assert detection.fallback_used is True
    assert detection.box == Box(0.0, 0.0, 80.0, 50.0)


def test_document_detection_finds_large_document_like_box() -> None:
    image = Image.new("RGB", (120, 80), (30, 30, 30))
    draw = ImageDraw.Draw(image)
    draw.rectangle((15, 10, 105, 70), fill=(235, 235, 235), outline=(0, 0, 0), width=3)
    detection = detect_document_region(image)
    assert detection.box.x1 <= 20
    assert detection.box.y1 <= 15
    assert detection.box.x2 >= 100
    assert detection.box.y2 >= 65
    assert 0.0 <= detection.confidence <= 1.0


def test_region_feature_values_are_finite() -> None:
    arr = np.zeros((40, 60, 3), dtype=np.uint8)
    arr[:, :30] = [240, 240, 240]
    arr[:, 30:] = [80, 90, 120]
    image = Image.fromarray(arr, mode="RGB")
    features = compute_region_features(image, Box(0, 0, 60, 40))
    assert features
    assert all(np.isfinite(float(value)) for value in features.values())
    assert 0.0 <= features["edge_density"] <= 1.0

