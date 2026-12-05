from __future__ import annotations

from dataclasses import dataclass

from freuid.fields.field_features import Box, box_area, clip_box
from freuid.regions.document_geometry import full_image_box


REGION_NAMES = [
    "document_crop",
    "top_border",
    "bottom_border",
    "left_border",
    "right_border",
    "top_left_corner",
    "top_right_corner",
    "bottom_left_corner",
    "bottom_right_corner",
    "center_texture_patch",
    "inner_document_without_border",
]


@dataclass(frozen=True)
class RegionBox:
    region_name: str
    box: Box


def valid_box(box: Box, width: int, height: int, *, min_side: float = 2.0) -> bool:
    clipped = clip_box(box, width, height)
    if clipped is None:
        return False
    return (clipped.x2 - clipped.x1) >= min_side and (clipped.y2 - clipped.y1) >= min_side and box_area(clipped) > 0.0


def _clip_or_full(box: Box, width: int, height: int) -> Box:
    return clip_box(box, width, height) or full_image_box(width, height)


def define_border_regions(document_box: Box, width: int, height: int, *, fallback_used: bool = False) -> list[RegionBox]:
    doc = full_image_box(width, height) if fallback_used else _clip_or_full(document_box, width, height)
    doc_w = max(1.0, doc.x2 - doc.x1)
    doc_h = max(1.0, doc.y2 - doc.y1)
    bw_x = min(max(doc_w * 0.10, 4.0), max(4.0, doc_w * 0.25))
    bw_y = min(max(doc_h * 0.10, 4.0), max(4.0, doc_h * 0.25))
    corner_w = min(max(doc_w * 0.20, 8.0), doc_w)
    corner_h = min(max(doc_h * 0.20, 8.0), doc_h)
    center_w = max(4.0, doc_w * 0.35)
    center_h = max(4.0, doc_h * 0.35)
    cx = (doc.x1 + doc.x2) / 2.0
    cy = (doc.y1 + doc.y2) / 2.0

    raw = {
        "document_crop": doc,
        "top_border": Box(doc.x1, doc.y1, doc.x2, doc.y1 + bw_y),
        "bottom_border": Box(doc.x1, doc.y2 - bw_y, doc.x2, doc.y2),
        "left_border": Box(doc.x1, doc.y1, doc.x1 + bw_x, doc.y2),
        "right_border": Box(doc.x2 - bw_x, doc.y1, doc.x2, doc.y2),
        "top_left_corner": Box(doc.x1, doc.y1, doc.x1 + corner_w, doc.y1 + corner_h),
        "top_right_corner": Box(doc.x2 - corner_w, doc.y1, doc.x2, doc.y1 + corner_h),
        "bottom_left_corner": Box(doc.x1, doc.y2 - corner_h, doc.x1 + corner_w, doc.y2),
        "bottom_right_corner": Box(doc.x2 - corner_w, doc.y2 - corner_h, doc.x2, doc.y2),
        "center_texture_patch": Box(cx - center_w / 2.0, cy - center_h / 2.0, cx + center_w / 2.0, cy + center_h / 2.0),
        "inner_document_without_border": Box(doc.x1 + bw_x, doc.y1 + bw_y, doc.x2 - bw_x, doc.y2 - bw_y),
    }
    regions: list[RegionBox] = []
    for name in REGION_NAMES:
        box = clip_box(raw[name], width, height)
        if box is None or not valid_box(box, width, height):
            box = doc
        regions.append(RegionBox(name, box))
    return regions

