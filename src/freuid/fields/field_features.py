from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Box:
    x1: float
    y1: float
    x2: float
    y2: float


def clip_box(box: Box, width: int, height: int) -> Box | None:
    if width <= 0 or height <= 0:
        return None
    x1 = max(0.0, min(float(width), float(box.x1)))
    y1 = max(0.0, min(float(height), float(box.y1)))
    x2 = max(0.0, min(float(width), float(box.x2)))
    y2 = max(0.0, min(float(height), float(box.y2)))
    if x2 <= x1 or y2 <= y1:
        return None
    return Box(x1=x1, y1=y1, x2=x2, y2=y2)


def box_area(box: Box) -> float:
    return max(0.0, float(box.x2) - float(box.x1)) * max(0.0, float(box.y2) - float(box.y1))


def box_width(box: Box) -> float:
    return max(0.0, float(box.x2) - float(box.x1))


def box_height(box: Box) -> float:
    return max(0.0, float(box.y2) - float(box.y1))


def box_area_ratio(box: Box, width: int, height: int) -> float:
    denom = max(1.0, float(width) * float(height))
    return box_area(box) / denom


def box_aspect_ratio(box: Box) -> float:
    h = max(1e-9, float(box.y2) - float(box.y1))
    return max(0.0, float(box.x2) - float(box.x1)) / h


def box_center(box: Box) -> tuple[float, float]:
    return ((float(box.x1) + float(box.x2)) / 2.0, (float(box.y1) + float(box.y2)) / 2.0)


def box_iou(left: Box, right: Box) -> float:
    x1 = max(float(left.x1), float(right.x1))
    y1 = max(float(left.y1), float(right.y1))
    x2 = min(float(left.x2), float(right.x2))
    y2 = min(float(left.y2), float(right.y2))
    intersection = box_area(Box(x1=x1, y1=y1, x2=x2, y2=y2))
    if intersection <= 0.0:
        return 0.0
    union = box_area(left) + box_area(right) - intersection
    if union <= 0.0:
        return 0.0
    return intersection / union


def box_contains_ratio(outer: Box, inner: Box) -> float:
    x1 = max(float(outer.x1), float(inner.x1))
    y1 = max(float(outer.y1), float(inner.y1))
    x2 = min(float(outer.x2), float(inner.x2))
    y2 = min(float(outer.y2), float(inner.y2))
    intersection = box_area(Box(x1=x1, y1=y1, x2=x2, y2=y2))
    inner_area = box_area(inner)
    if inner_area <= 0.0:
        return 0.0
    return intersection / inner_area


def expand_box(box: Box, width: int, height: int, pad_fraction: float) -> Box | None:
    pad_fraction = max(0.0, float(pad_fraction))
    w = float(box.x2) - float(box.x1)
    h = float(box.y2) - float(box.y1)
    expanded = Box(
        x1=box.x1 - w * pad_fraction,
        y1=box.y1 - h * pad_fraction,
        x2=box.x2 + w * pad_fraction,
        y2=box.y2 + h * pad_fraction,
    )
    return clip_box(expanded, width, height)
