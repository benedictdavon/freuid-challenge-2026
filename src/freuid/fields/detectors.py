from __future__ import annotations

from dataclasses import dataclass
from importlib import util as importlib_util
from typing import Protocol

import numpy as np
from PIL import Image, ImageFilter

from freuid.fields.field_features import Box, box_area_ratio, clip_box


@dataclass(frozen=True)
class RegionProposal:
    detector_stage: str
    region_type: str
    box: Box
    confidence: float
    error_flag: bool = False
    error_message: str = ""


@dataclass(frozen=True)
class DetectorInventory:
    text_detector: str
    face_detector: str
    sam_implementation: str
    dependencies: dict[str, bool]
    fallback_notes: list[str]


class FieldDetector(Protocol):
    name: str

    def detect(self, image: Image.Image) -> list[RegionProposal]:
        ...


def dependency_inventory() -> DetectorInventory:
    deps = {
        "Pillow": importlib_util.find_spec("PIL") is not None,
        "torch": importlib_util.find_spec("torch") is not None,
        "cv2": importlib_util.find_spec("cv2") is not None,
        "paddleocr": importlib_util.find_spec("paddleocr") is not None,
        "paddle": importlib_util.find_spec("paddle") is not None,
        "segment_anything": importlib_util.find_spec("segment_anything") is not None,
        "mobile_sam": importlib_util.find_spec("mobile_sam") is not None,
        "insightface": importlib_util.find_spec("insightface") is not None,
        "retinaface": importlib_util.find_spec("retinaface") is not None,
    }
    notes: list[str] = []
    text_detector = "PaddleOCR text detection"
    if not (deps["paddleocr"] and deps["paddle"]):
        text_detector = "classical text-density detector"
        notes.append("PaddleOCR/Paddle unavailable; selected documented classical text-density fallback.")
    face_detector = "InsightFace/RetinaFace"
    if deps["retinaface"]:
        face_detector = "RetinaFace"
    elif not deps["insightface"]:
        face_detector = "layout/photo fallback boxes"
        notes.append("Dedicated face detector unavailable; selected layout/photo fallback boxes.")
    sam = "segment_anything"
    if not deps["segment_anything"]:
        sam = "skipped"
        notes.append("SAM package unavailable; detector-only smoke test selected.")
    return DetectorInventory(
        text_detector=text_detector,
        face_detector=face_detector,
        sam_implementation=sam,
        dependencies=deps,
        fallback_notes=notes,
    )


class ClassicalTextDensityDetector:
    name = "classical_text_density"

    def __init__(self, *, max_boxes: int = 3) -> None:
        self.max_boxes = max_boxes

    def detect(self, image: Image.Image) -> list[RegionProposal]:
        width, height = image.size
        if width < 8 or height < 8:
            return []
        score_image = _resized_for_scoring(image, max_side=384)
        scale_x = width / score_image.size[0]
        scale_y = height / score_image.size[1]
        gray = np.asarray(score_image.convert("L").filter(ImageFilter.FIND_EDGES), dtype=np.float32) / 255.0
        rows: list[tuple[float, Box]] = []
        grid_x, grid_y = 4, 6
        for gy in range(grid_y):
            for gx in range(grid_x):
                x1 = int(round(gx * score_image.size[0] / grid_x))
                y1 = int(round(gy * score_image.size[1] / grid_y))
                x2 = int(round((gx + 1) * score_image.size[0] / grid_x))
                y2 = int(round((gy + 1) * score_image.size[1] / grid_y))
                tile = gray[y1:y2, x1:x2]
                if tile.size == 0:
                    continue
                edge_density = float((tile > np.percentile(gray, 75.0)).mean())
                contrast = float(tile.std())
                if edge_density < 0.015 or contrast < 0.015:
                    continue
                confidence = min(1.0, edge_density * 3.0 + contrast)
                box = clip_box(Box(x1 * scale_x, y1 * scale_y, x2 * scale_x, y2 * scale_y), width, height)
                if box is not None and 0.002 <= box_area_ratio(box, width, height) <= 0.45:
                    rows.append((confidence, box))
        rows.sort(key=lambda item: item[0], reverse=True)
        proposals: list[RegionProposal] = []
        for confidence, box in rows:
            if _overlaps_existing(box, [p.box for p in proposals], max_iou=0.35):
                continue
            proposals.append(RegionProposal(self.name, "text_box", box, confidence))
            if len(proposals) >= self.max_boxes:
                break
        if proposals:
            group = _union_box([proposal.box for proposal in proposals], width, height)
            if group is not None:
                proposals.append(RegionProposal(self.name, "text_group_box", group, max(p.confidence for p in proposals)))
        return proposals


class PaddleOCRTextDetector:
    name = "paddleocr_text_detection"

    def __init__(self, *, max_boxes: int = 12) -> None:
        self.max_boxes = max_boxes
        self._ocr = None

    def detect(self, image: Image.Image) -> list[RegionProposal]:
        width, height = image.size
        try:
            result = self._get_ocr().predict(np.asarray(image.convert("RGB")))
            boxes = _extract_paddle_boxes(result)
        except Exception as exc:
            return [RegionProposal(self.name, "text_box", Box(0.0, 0.0, 1.0, 1.0), 0.0, True, f"PaddleOCR failed: {exc}")]
        proposals: list[RegionProposal] = []
        for points, confidence in boxes[: self.max_boxes]:
            arr = np.asarray(points, dtype=float)
            if arr.ndim != 2 or arr.shape[1] < 2:
                continue
            box = clip_box(Box(float(arr[:, 0].min()), float(arr[:, 1].min()), float(arr[:, 0].max()), float(arr[:, 1].max())), width, height)
            if box is not None and 0.0005 <= box_area_ratio(box, width, height) <= 0.70:
                proposals.append(RegionProposal(self.name, "text_box", box, float(confidence)))
        if proposals:
            group = _union_box([proposal.box for proposal in proposals], width, height)
            if group is not None:
                proposals.append(RegionProposal(self.name, "text_group_box", group, max(p.confidence for p in proposals)))
        return proposals

    def _get_ocr(self):
        if self._ocr is None:
            from paddleocr import PaddleOCR

            self._ocr = PaddleOCR(
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=False,
                text_det_limit_side_len=960,
            )
        return self._ocr


class RetinaFaceDetector:
    name = "retinaface"

    def __init__(self, *, threshold: float = 0.90) -> None:
        self.threshold = threshold
        self._model = None

    def detect(self, image: Image.Image) -> list[RegionProposal]:
        width, height = image.size
        try:
            from retinaface import RetinaFace

            if self._model is None:
                self._model = RetinaFace.build_model()
            faces = RetinaFace.detect_faces(np.asarray(image.convert("RGB")), threshold=self.threshold, model=self._model)
        except Exception as exc:
            return [RegionProposal(self.name, "face_box", Box(0.0, 0.0, 1.0, 1.0), 0.0, True, f"RetinaFace failed: {exc}")]
        if not isinstance(faces, dict):
            return []
        proposals: list[RegionProposal] = []
        for face in faces.values():
            if not isinstance(face, dict):
                continue
            area = face.get("facial_area")
            if not area or len(area) != 4:
                continue
            box = clip_box(Box(float(area[0]), float(area[1]), float(area[2]), float(area[3])), width, height)
            if box is not None:
                proposals.append(RegionProposal(self.name, "face_box", box, float(face.get("score", 0.0))))
        return proposals


class LayoutFallbackDetector:
    name = "layout_fallback"

    def detect(self, image: Image.Image) -> list[RegionProposal]:
        width, height = image.size
        candidates = [
            ("photo_fallback_box", Box(0.05 * width, 0.12 * height, 0.38 * width, 0.62 * height), 0.25),
            ("photo_fallback_box", Box(0.62 * width, 0.12 * height, 0.95 * width, 0.62 * height), 0.20),
            ("document_panel_box", Box(0.0, 0.0, float(width), float(height)), 0.50),
            ("stamp_candidate_box", Box(0.58 * width, 0.50 * height, 0.95 * width, 0.86 * height), 0.15),
            ("border_candidate_box", Box(0.0, 0.0, float(width), 0.14 * height), 0.15),
        ]
        proposals: list[RegionProposal] = []
        for region_type, box, confidence in candidates:
            clipped = clip_box(box, width, height)
            if clipped is not None:
                proposals.append(RegionProposal(self.name, region_type, clipped, confidence))
        return proposals


def build_default_detectors() -> list[FieldDetector]:
    detectors: list[FieldDetector] = []
    if importlib_util.find_spec("paddleocr") is not None and importlib_util.find_spec("paddle") is not None:
        detectors.append(PaddleOCRTextDetector())
    else:
        detectors.append(ClassicalTextDensityDetector())
    if importlib_util.find_spec("retinaface") is not None:
        detectors.append(RetinaFaceDetector())
    detectors.append(LayoutFallbackDetector())
    return detectors


def run_detectors(image: Image.Image, detectors: list[FieldDetector] | None = None) -> list[RegionProposal]:
    proposals: list[RegionProposal] = []
    for detector in detectors or build_default_detectors():
        proposals.extend(detector.detect(image))
    return proposals


def _resized_for_scoring(image: Image.Image, max_side: int) -> Image.Image:
    width, height = image.size
    side = max(width, height)
    if side <= max_side:
        return image
    scale = max_side / side
    return image.resize((max(8, round(width * scale)), max(8, round(height * scale))), Image.Resampling.BILINEAR)


def _union_box(boxes: list[Box], width: int, height: int) -> Box | None:
    if not boxes:
        return None
    return clip_box(
        Box(
            min(box.x1 for box in boxes),
            min(box.y1 for box in boxes),
            max(box.x2 for box in boxes),
            max(box.y2 for box in boxes),
        ),
        width,
        height,
    )


def _overlaps_existing(box: Box, existing: list[Box], max_iou: float) -> bool:
    return any(_iou(box, other) > max_iou for other in existing)


def _iou(a: Box, b: Box) -> float:
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, a.x2 - a.x1) * max(0.0, a.y2 - a.y1)
    area_b = max(0.0, b.x2 - b.x1) * max(0.0, b.y2 - b.y1)
    denom = area_a + area_b - inter
    return 0.0 if denom <= 0.0 else inter / denom


def _extract_paddle_boxes(result: object) -> list[tuple[np.ndarray, float]]:
    boxes: list[tuple[np.ndarray, float]] = []
    stack = [result]
    while stack:
        item = stack.pop()
        if item is None:
            continue
        if hasattr(item, "json"):
            try:
                stack.append(item.json)
                continue
            except Exception:
                pass
        if isinstance(item, dict):
            for key in ("dt_polys", "rec_polys", "text_det_polys", "boxes"):
                value = item.get(key)
                if value is not None:
                    for box in value:
                        boxes.append((np.asarray(box, dtype=float), 1.0))
            for key in ("res", "data", "result"):
                if key in item:
                    stack.append(item[key])
            continue
        if isinstance(item, (list, tuple)):
            if len(item) >= 1 and _looks_like_box(item[0]):
                confidence = 1.0
                if len(item) >= 2 and isinstance(item[1], (list, tuple)) and len(item[1]) >= 2:
                    try:
                        confidence = float(item[1][1])
                    except Exception:
                        confidence = 1.0
                boxes.append((np.asarray(item[0], dtype=float), confidence))
            else:
                stack.extend(item)
    deduped: list[tuple[np.ndarray, float]] = []
    seen: set[tuple[int, ...]] = set()
    for box, confidence in boxes:
        arr = np.asarray(box, dtype=float)
        if arr.ndim != 2 or arr.shape[1] < 2 or len(arr) < 2:
            continue
        arr = arr[:, :2]
        key = tuple(np.round(arr.reshape(-1), 1).astype(int).tolist())
        if key in seen:
            continue
        seen.add(key)
        deduped.append((arr, confidence))
    return deduped


def _looks_like_box(value: object) -> bool:
    try:
        arr = np.asarray(value, dtype=float)
    except Exception:
        return False
    return arr.ndim == 2 and arr.shape[1] >= 2 and len(arr) >= 2
