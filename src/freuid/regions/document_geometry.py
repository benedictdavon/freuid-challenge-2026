from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFilter
from scipy import ndimage as ndi

from freuid.fields.field_features import Box, box_area_ratio, box_aspect_ratio, clip_box


@dataclass(frozen=True)
class DocumentDetection:
    box: Box
    confidence: float
    method: str
    fallback_used: bool
    edge_density_inside_doc: float
    edge_density_near_border: float


def load_rgb_image(path: str | Path) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("RGB")


def full_image_box(width: int, height: int) -> Box:
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image dimensions: {width}x{height}")
    return Box(0.0, 0.0, float(width), float(height))


def _contrast_gray(image: Image.Image, max_side: int = 768) -> tuple[np.ndarray, float, float]:
    width, height = image.size
    scale = min(1.0, float(max_side) / float(max(width, height)))
    if scale < 1.0:
        resized = image.resize((max(8, round(width * scale)), max(8, round(height * scale))), Image.Resampling.BILINEAR)
    else:
        resized = image
    blurred = resized.convert("L").filter(ImageFilter.GaussianBlur(radius=1.0))
    gray = np.asarray(blurred, dtype=np.float32) / 255.0
    lo, hi = np.percentile(gray, [1.0, 99.0])
    if hi > lo:
        gray = np.clip((gray - lo) / (hi - lo), 0.0, 1.0)
    return gray, width / resized.size[0], height / resized.size[1]


def _edge_mask(gray: np.ndarray) -> np.ndarray:
    gy, gx = np.gradient(gray)
    mag = np.hypot(gx, gy)
    if not np.isfinite(mag).all() or float(np.max(mag)) < 1e-6:
        return np.zeros_like(gray, dtype=bool)
    threshold = max(float(np.percentile(mag, 82.0)), float(mag.mean() + 0.75 * mag.std()))
    if threshold <= 1e-6:
        return np.zeros_like(gray, dtype=bool)
    edges = mag >= threshold
    edges = ndi.binary_closing(edges, structure=np.ones((3, 3), dtype=bool), iterations=1)
    edges = ndi.binary_dilation(edges, structure=np.ones((5, 5), dtype=bool), iterations=1)
    return edges


def _score_component(
    component: tuple[slice, slice],
    edge_mask: np.ndarray,
    image_area: float,
) -> tuple[float, Box, float]:
    y_slice, x_slice = component
    y1, y2 = int(y_slice.start or 0), int(y_slice.stop or 0)
    x1, x2 = int(x_slice.start or 0), int(x_slice.stop or 0)
    box = Box(float(x1), float(y1), float(x2), float(y2))
    area_ratio = ((x2 - x1) * (y2 - y1)) / max(1.0, image_area)
    aspect = (x2 - x1) / max(1.0, y2 - y1)
    region = edge_mask[y1:y2, x1:x2]
    density = float(region.mean()) if region.size else 0.0
    border_penalty = 0.0
    h, w = edge_mask.shape
    if x1 <= 1 or y1 <= 1 or x2 >= w - 1 or y2 >= h - 1:
        border_penalty = 0.12
    aspect_score = float(np.exp(-abs(np.log(max(aspect, 1e-6) / 1.55))))
    area_score = min(1.0, area_ratio / 0.35)
    score = 0.45 * area_score + 0.30 * min(1.0, density * 8.0) + 0.25 * aspect_score - border_penalty
    return score, box, density


def detect_document_region(image: Image.Image, *, min_area_ratio: float = 0.18) -> DocumentDetection:
    width, height = image.size
    fallback = full_image_box(width, height)
    if width < 16 or height < 16:
        return DocumentDetection(fallback, 0.0, "full_image_tiny_input", True, 0.0, 0.0)

    gray, scale_x, scale_y = _contrast_gray(image)
    edges = _edge_mask(gray)
    labeled, count = ndi.label(edges)
    objects = ndi.find_objects(labeled)
    image_area = float(edges.shape[0] * edges.shape[1])

    best: tuple[float, Box, float] | None = None
    for component in objects[: max(count, 0)]:
        if component is None:
            continue
        score, box, density = _score_component(component, edges, image_area)
        area_ratio = ((box.x2 - box.x1) * (box.y2 - box.y1)) / max(1.0, image_area)
        if area_ratio < min_area_ratio:
            continue
        if best is None or score > best[0]:
            best = (score, box, density)

    if best is None:
        inside = float(edges.mean()) if edges.size else 0.0
        if inside >= 0.05:
            edge_inside, edge_border = edge_density_summary(image, fallback)
            return DocumentDetection(fallback, min(0.50, inside * 1.5), "full_frame_edge_document", False, edge_inside, edge_border)
        return DocumentDetection(fallback, 0.0, "full_image_no_large_edge_component", True, inside, inside)

    score, small_box, _density = best
    pad_x = max(2.0, (small_box.x2 - small_box.x1) * 0.035)
    pad_y = max(2.0, (small_box.y2 - small_box.y1) * 0.035)
    scaled = Box(
        (small_box.x1 - pad_x) * scale_x,
        (small_box.y1 - pad_y) * scale_y,
        (small_box.x2 + pad_x) * scale_x,
        (small_box.y2 + pad_y) * scale_y,
    )
    clipped = clip_box(scaled, width, height) or fallback
    area = box_area_ratio(clipped, width, height)
    if area < min_area_ratio:
        return DocumentDetection(fallback, 0.0, "full_image_low_area_component", True, float(edges.mean()), float(edges.mean()))

    edge_inside, edge_border = edge_density_summary(image, clipped)
    confidence = float(np.clip(score, 0.0, 1.0))
    return DocumentDetection(clipped, confidence, "edge_connected_component_bbox", False, edge_inside, edge_border)


def edge_density_summary(image: Image.Image, box: Box) -> tuple[float, float]:
    gray, scale_x, scale_y = _contrast_gray(image)
    edges = _edge_mask(gray)
    scaled = Box(box.x1 / scale_x, box.y1 / scale_y, box.x2 / scale_x, box.y2 / scale_y)
    clipped = clip_box(scaled, edges.shape[1], edges.shape[0])
    if clipped is None:
        value = float(edges.mean()) if edges.size else 0.0
        return value, value
    x1, y1, x2, y2 = map(lambda v: int(round(v)), (clipped.x1, clipped.y1, clipped.x2, clipped.y2))
    inside = edges[y1:y2, x1:x2]
    if inside.size == 0:
        return 0.0, 0.0
    bw = max(1, int(round(0.08 * min(x2 - x1, y2 - y1))))
    border = np.zeros_like(inside, dtype=bool)
    border[:bw, :] = True
    border[-bw:, :] = True
    border[:, :bw] = True
    border[:, -bw:] = True
    return float(inside.mean()), float(inside[border].mean()) if border.any() else float(inside.mean())


def detection_record(detection: DocumentDetection, width: int, height: int) -> dict[str, Any]:
    box = detection.box
    return {
        "document_box_x1": float(box.x1),
        "document_box_y1": float(box.y1),
        "document_box_x2": float(box.x2),
        "document_box_y2": float(box.y2),
        "document_box_area_ratio": float(box_area_ratio(box, width, height)),
        "document_box_aspect_ratio": float(box_aspect_ratio(box)),
        "document_detection_confidence": float(detection.confidence),
        "document_detection_method": detection.method,
        "document_fallback_used": bool(detection.fallback_used),
        "rectified_possible": False,
        "edge_density_inside_doc": float(detection.edge_density_inside_doc),
        "edge_density_near_border": float(detection.edge_density_near_border),
    }
