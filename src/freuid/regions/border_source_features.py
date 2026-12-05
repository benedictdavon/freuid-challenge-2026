from __future__ import annotations

from io import BytesIO
from typing import Any

import numpy as np
from PIL import Image, ImageFilter

from freuid.fields.field_features import Box, box_area_ratio, box_aspect_ratio, clip_box


def crop_array(image: Image.Image, box: Box, *, max_side: int = 128) -> np.ndarray:
    width, height = image.size
    clipped = clip_box(box, width, height)
    if clipped is None:
        raise ValueError(f"Invalid crop box {box} for image {width}x{height}")
    crop = image.crop((int(round(clipped.x1)), int(round(clipped.y1)), int(round(clipped.x2)), int(round(clipped.y2))))
    if max(crop.size) > max_side:
        scale = max_side / float(max(crop.size))
        crop = crop.resize((max(2, round(crop.size[0] * scale)), max(2, round(crop.size[1] * scale))), Image.Resampling.BILINEAR)
    return np.asarray(crop.convert("RGB"), dtype=np.uint8)


def _gray(rgb: np.ndarray) -> np.ndarray:
    return (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.float32) / 255.0


def _entropy(gray_u8: np.ndarray) -> float:
    hist = np.bincount(gray_u8.reshape(-1), minlength=256).astype(np.float64)
    prob = hist / max(1.0, hist.sum())
    nz = prob > 0
    return float(-(prob[nz] * np.log2(prob[nz])).sum())


def _laplacian_abs(gray: np.ndarray) -> np.ndarray:
    padded = np.pad(gray, 1, mode="edge")
    return np.abs(
        padded[:-2, 1:-1]
        + padded[2:, 1:-1]
        + padded[1:-1, :-2]
        + padded[1:-1, 2:]
        - 4.0 * padded[1:-1, 1:-1]
    )


def _jpeg_q75_residual_mean(rgb: np.ndarray) -> float:
    image = Image.fromarray(rgb, mode="RGB")
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=75)
    buffer.seek(0)
    with Image.open(buffer) as recompressed:
        rec = np.asarray(recompressed.convert("RGB"), dtype=np.float32)
    return float(np.mean(np.abs(rgb.astype(np.float32) - rec)) / 255.0)


def compute_region_features(image: Image.Image, box: Box) -> dict[str, Any]:
    width, height = image.size
    clipped = clip_box(box, width, height)
    if clipped is None:
        raise ValueError(f"Invalid region box {box}")
    rgb = crop_array(image, clipped)
    gray = _gray(rgb)
    gray_u8 = np.clip(gray * 255.0, 0, 255).astype(np.uint8)
    gy, gx = np.gradient(gray)
    gradient = np.hypot(gx, gy)
    edge_threshold = max(float(np.percentile(gradient, 85.0)), float(gradient.mean() + gradient.std()))
    lap = _laplacian_abs(gray)
    blur = np.asarray(Image.fromarray(gray_u8).filter(ImageFilter.GaussianBlur(radius=1.0)), dtype=np.float32) / 255.0
    highpass = np.abs(gray - blur)
    color = rgb.astype(np.float32) / 255.0
    features = {
        "area_ratio": float(box_area_ratio(clipped, width, height)),
        "aspect_ratio": float(box_aspect_ratio(clipped)),
        "mean_brightness": float(np.mean(gray)),
        "std_brightness": float(np.std(gray)),
        "edge_density": float(np.mean(gradient >= edge_threshold)) if gradient.size else 0.0,
        "laplacian_variance": float(np.var(lap)),
        "highpass_mean_abs": float(np.mean(highpass)),
        "jpeg_q75_recompression_mean_abs": _jpeg_q75_residual_mean(rgb),
        "color_std": float(np.mean(np.std(color, axis=(0, 1)))) if color.size else 0.0,
        "entropy": _entropy(gray_u8),
    }
    return {key: (0.0 if not np.isfinite(value) else value) for key, value in features.items()}
