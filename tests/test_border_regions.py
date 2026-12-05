from __future__ import annotations

from freuid.fields.field_features import Box, clip_box
from freuid.regions.border_regions import REGION_NAMES, define_border_regions, valid_box


def test_box_clipping_and_degenerate_rejection() -> None:
    assert clip_box(Box(-5, -3, 12, 9), 10, 8) == Box(0.0, 0.0, 10.0, 8.0)
    assert clip_box(Box(5, 5, 5, 6), 10, 8) is None
    assert valid_box(Box(1, 1, 1.5, 6), 10, 8) is False


def test_border_and_corner_regions_are_valid() -> None:
    regions = define_border_regions(Box(10, 8, 90, 58), 100, 70)
    names = [region.region_name for region in regions]
    assert names == REGION_NAMES
    assert all(valid_box(region.box, 100, 70) for region in regions)
    by_name = {region.region_name: region.box for region in regions}
    assert by_name["top_border"].y2 <= by_name["inner_document_without_border"].y1
    assert by_name["left_border"].x2 <= by_name["inner_document_without_border"].x1


def test_fallback_regions_use_full_image() -> None:
    regions = define_border_regions(Box(20, 20, 25, 25), 80, 40, fallback_used=True)
    doc = {region.region_name: region.box for region in regions}["document_crop"]
    assert doc == Box(0.0, 0.0, 80.0, 40.0)
    assert all(valid_box(region.box, 80, 40) for region in regions)

