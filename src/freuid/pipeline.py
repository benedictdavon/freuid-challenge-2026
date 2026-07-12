from __future__ import annotations

import argparse
import importlib.util
import json
import random
import sys
import time
from io import BytesIO
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from PIL import Image, ImageEnhance, ImageFilter
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models, transforms
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

from freuid.metrics.freuid import apcer_at_bpcer, score_metrics


PLACEHOLDER_WARNING = (
    "Unavailable sample-submission IDs are filled with 0.0. "
    "Organizer confirmation is pending for this workflow."
)

BPCER_TARGETS = (0.001, 0.005, 0.01, 0.02, 0.05, 0.10)

FIXED_VIEW_BOXES: dict[str, tuple[float, float, float, float]] = {
    "full": (0.00, 0.00, 1.00, 1.00),
    "top_band": (0.00, 0.00, 1.00, 0.33),
    "middle_band": (0.00, 0.33, 1.00, 0.66),
    "bottom_band": (0.00, 0.66, 1.00, 1.00),
    "upper_left": (0.00, 0.00, 0.50, 0.50),
    "upper_right": (0.50, 0.00, 1.00, 0.50),
    "middle_left": (0.00, 0.25, 0.50, 0.75),
    "middle_right": (0.50, 0.25, 1.00, 0.75),
    "bottom_left_corner": (0.00, 0.75, 0.25, 1.00),
    "bottom_right_corner": (0.75, 0.75, 1.00, 1.00),
}


class BCEFocalMixLoss(nn.Module):
    """Stable BCE-with-logits plus binary focal-loss mixture."""

    def __init__(
        self,
        *,
        focal_alpha: float = 0.25,
        focal_gamma: float = 1.5,
        focal_weight: float = 0.25,
        bce_weight: float = 0.75,
    ) -> None:
        super().__init__()
        if focal_gamma < 0.0:
            raise ValueError("focal_gamma must be non-negative.")
        if focal_weight < 0.0 or bce_weight < 0.0:
            raise ValueError("focal_weight and bce_weight must be non-negative.")
        if focal_weight == 0.0 and bce_weight == 0.0:
            raise ValueError("At least one of focal_weight or bce_weight must be positive.")
        if not 0.0 <= focal_alpha <= 1.0:
            raise ValueError("focal_alpha must be in [0, 1].")
        self.focal_alpha = float(focal_alpha)
        self.focal_gamma = float(focal_gamma)
        self.focal_weight = float(focal_weight)
        self.bce_weight = float(bce_weight)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        targets = targets.to(dtype=logits.dtype)
        bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        pt = torch.exp(-bce)
        alpha_t = self.focal_alpha * targets + (1.0 - self.focal_alpha) * (1.0 - targets)
        focal = alpha_t * torch.pow(1.0 - pt, self.focal_gamma) * bce
        mixed = self.bce_weight * bce + self.focal_weight * focal
        return mixed.mean()


class RunLogger:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.file = path.open("a", encoding="utf-8")

    def info(self, message: str = "") -> None:
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{timestamp}] {message}" if message else ""
        print(line, flush=True)
        self.file.write(line + "\n")
        self.file.flush()

    def section(self, title: str) -> None:
        self.info("")
        self.info(f"== {title} ==")

    def item(self, key: str, value: object, indent: int = 2) -> None:
        self.info(f"{' ' * indent}{key:<30} {value}")

    def progress(self, label: str, current: int, total: int, extra: str = "") -> None:
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        suffix = f" | {extra}" if extra else ""
        self.file.write(f"[{timestamp}] {label} progress {current}/{total}{suffix}\n")
        self.file.flush()

    def close(self) -> None:
        self.file.close()


class ProgressBar:
    def __init__(self, label: str, total: int, *, logger: RunLogger, width: int = 28) -> None:
        self.label = label
        self.total = max(1, total)
        self.logger = logger
        self.width = width
        self.started = time.time()
        self.last_render = 0.0

    def update(self, current: int, extra: str = "", *, force: bool = False) -> None:
        now = time.time()
        if not force and current < self.total and now - self.last_render < 5.0:
            return
        self.last_render = now
        fraction = min(1.0, current / self.total)
        filled = int(self.width * fraction)
        bar = "#" * filled + "-" * (self.width - filled)
        elapsed = now - self.started
        suffix = f" | {extra}" if extra else ""
        print(
            f"\r{self.label:<18} [{bar}] {current:>5}/{self.total:<5} "
            f"{fraction * 100:5.1f}% elapsed={elapsed:7.1f}s{suffix}",
            end="",
            flush=True,
        )
        self.logger.progress(self.label, current, self.total, extra=extra)

    def close(self, extra: str = "") -> None:
        self.update(self.total, extra=extra, force=True)
        print("", flush=True)


class ModelEma:
    def __init__(self, model: nn.Module, decay: float) -> None:
        self.decay = decay
        self.shadow = {
            name: parameter.detach().clone()
            for name, parameter in model.state_dict().items()
            if torch.is_floating_point(parameter)
        }

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        state = model.state_dict()
        for name, value in state.items():
            if name in self.shadow:
                self.shadow[name].mul_(self.decay).add_(value.detach(), alpha=1.0 - self.decay)

    def state_dict(self, model: nn.Module) -> dict[str, torch.Tensor]:
        state = {name: value.detach().clone() for name, value in model.state_dict().items()}
        for name, value in self.shadow.items():
            state[name] = value.detach().clone()
        return state

    @torch.no_grad()
    def apply_to(self, model: nn.Module) -> dict[str, torch.Tensor]:
        backup = {name: value.detach().clone() for name, value in model.state_dict().items() if name in self.shadow}
        state = model.state_dict()
        for name, value in self.shadow.items():
            state[name].copy_(value)
        return backup

    @torch.no_grad()
    def restore(self, model: nn.Module, backup: dict[str, torch.Tensor]) -> None:
        state = model.state_dict()
        for name, value in backup.items():
            state[name].copy_(value)


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def resolve_image_path(data_root: Path, image_path: str) -> Path:
    path = Path(image_path)
    if path.is_absolute():
        return path
    candidates = [data_root / path, data_root / path.name]
    if path.parts:
        candidates.append(data_root / path.parts[0] / path)
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


class ImageFrameDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, data_root: Path, transform: Any, require_label: bool) -> None:
        self.frame = frame.reset_index(drop=True).copy()
        self.data_root = data_root
        self.transform = transform
        self.require_label = require_label

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.frame.iloc[index]
        path = resolve_image_path(self.data_root, str(row["image_path"]))
        with Image.open(path) as image:
            tensor = self.transform(image.convert("RGB"))
        item: dict[str, Any] = {"image": tensor, "id": str(row["id"])}
        if self.require_label:
            item["label"] = torch.tensor(float(row["label"]), dtype=torch.float32)
        return item


def configured_view_names(config: dict[str, Any]) -> list[str]:
    views_cfg = config.get("views", {}) or {}
    fixed = list(views_cfg.get("fixed", []) or [])
    dynamic = list(views_cfg.get("dynamic", []) or [])
    view_names = fixed + dynamic
    max_views = views_cfg.get("max_views")
    if max_views is not None:
        view_names = view_names[: int(max_views)]
    return view_names


def is_multi_view_config(config: dict[str, Any]) -> bool:
    return bool(config.get("model", {}).get("multi_view", False) or configured_view_names(config))


def _normalized_to_pixel_box(
    box: tuple[float, float, float, float],
    width: int,
    height: int,
) -> tuple[int, int, int, int] | None:
    x1, y1, x2, y2 = box
    px1 = int(np.floor(max(0.0, min(1.0, x1)) * width))
    py1 = int(np.floor(max(0.0, min(1.0, y1)) * height))
    px2 = int(np.ceil(max(0.0, min(1.0, x2)) * width))
    py2 = int(np.ceil(max(0.0, min(1.0, y2)) * height))
    px1 = max(0, min(width - 1, px1))
    py1 = max(0, min(height - 1, py1))
    px2 = max(px1 + 1, min(width, px2))
    py2 = max(py1 + 1, min(height, py2))
    if px2 <= px1 or py2 <= py1:
        return None
    return px1, py1, px2, py2


def _contrast_gray_array(image: Image.Image) -> np.ndarray:
    gray = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
    lo, hi = np.percentile(gray, [1.0, 99.0])
    if hi > lo:
        gray = np.clip((gray - lo) / (hi - lo), 0.0, 1.0)
    return gray


def _tile_candidates(width: int, height: int, grid: int = 4) -> list[tuple[int, int, int, int]]:
    boxes: list[tuple[int, int, int, int]] = []
    for gy in range(grid):
        for gx in range(grid):
            x1 = int(round(gx * width / grid))
            y1 = int(round(gy * height / grid))
            x2 = int(round((gx + 1) * width / grid))
            y2 = int(round((gy + 1) * height / grid))
            if x2 > x1 and y2 > y1:
                boxes.append((x1, y1, x2, y2))
    return boxes


def _dynamic_density_box(image: Image.Image, selector: str) -> tuple[tuple[int, int, int, int] | None, float]:
    width, height = image.size
    if width < 8 or height < 8:
        return None, 0.0
    score_image = image
    scale_back_x = 1.0
    scale_back_y = 1.0
    max_side = max(width, height)
    if max_side > 128:
        scale = 128.0 / max_side
        score_size = (max(8, int(round(width * scale))), max(8, int(round(height * scale))))
        score_image = image.resize(score_size, Image.Resampling.BILINEAR)
        scale_back_x = width / score_size[0]
        scale_back_y = height / score_size[1]
    score_width, score_height = score_image.size
    gray = _contrast_gray_array(score_image)
    grad_y, grad_x = np.gradient(gray)
    edge = np.hypot(grad_x, grad_y)
    edge_threshold = float(np.percentile(edge, 70.0))
    best_box: tuple[int, int, int, int] | None = None
    best_score = -1.0
    for box in _tile_candidates(score_width, score_height, grid=4):
        x1, y1, x2, y2 = box
        tile = gray[y1:y2, x1:x2]
        tile_edge = edge[y1:y2, x1:x2]
        if tile.size == 0:
            continue
        contrast = float(tile.std())
        if contrast < 0.015:
            continue
        edge_mean = float(tile_edge.mean())
        if selector == "text_density_patch":
            gx_tile = np.abs(grad_x[y1:y2, x1:x2])
            gy_tile = np.abs(grad_y[y1:y2, x1:x2])
            horizontal_structure = float(gx_tile.mean() / (gy_tile.mean() + 1e-6))
            ink_fraction = float((tile_edge > edge_threshold).mean())
            score = edge_mean * (1.0 + min(horizontal_structure, 3.0)) * (0.5 + ink_fraction)
        else:
            score = edge_mean * min(1.0, contrast * 8.0)
        if score > best_score:
            best_box = box
            best_score = score
    if best_box is None or best_score <= 0.0:
        return None, 0.0
    x1, y1, x2, y2 = best_box
    scaled_box = (
        max(0, min(width - 1, int(round(x1 * scale_back_x)))),
        max(0, min(height - 1, int(round(y1 * scale_back_y)))),
        max(1, min(width, int(round(x2 * scale_back_x)))),
        max(1, min(height, int(round(y2 * scale_back_y)))),
    )
    return scaled_box, float(best_score)


def compute_view_records(image: Image.Image, view_names: list[str]) -> list[dict[str, Any]]:
    width, height = image.size
    records: list[dict[str, Any]] = []
    fallback_box = _normalized_to_pixel_box(FIXED_VIEW_BOXES["full"], width, height)
    if fallback_box is None:
        raise ValueError(f"Invalid image dimensions for crop generation: {image.size}")
    for view_name in view_names:
        selector_score = 1.0
        fallback_used = False
        fallback_reason = ""
        if view_name in FIXED_VIEW_BOXES:
            pixel_box = _normalized_to_pixel_box(FIXED_VIEW_BOXES[view_name], width, height)
            if pixel_box is None:
                pixel_box = fallback_box
                fallback_used = True
                fallback_reason = "invalid_fixed_box"
                selector_score = 0.0
        elif view_name in {"text_density_patch", "edge_density_patch"}:
            pixel_box, selector_score = _dynamic_density_box(image, view_name)
            if pixel_box is None:
                fallback_view = "middle_band" if "middle_band" in FIXED_VIEW_BOXES else "full"
                pixel_box = _normalized_to_pixel_box(FIXED_VIEW_BOXES[fallback_view], width, height) or fallback_box
                fallback_used = True
                fallback_reason = "dynamic_selector_failed"
        else:
            raise ValueError(f"Unsupported crop view name: {view_name}")
        x1, y1, x2, y2 = pixel_box
        records.append(
            {
                "crop_name": view_name,
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "x1_norm": x1 / width,
                "y1_norm": y1 / height,
                "x2_norm": x2 / width,
                "y2_norm": y2 / height,
                "width": width,
                "height": height,
                "selector_score": float(selector_score),
                "selector_fallback_used": bool(fallback_used),
                "selector_fallback_reason": fallback_reason,
            }
        )
    return records


class MultiViewImageFrameDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, data_root: Path, transform: Any, require_label: bool, view_names: list[str]) -> None:
        if not view_names:
            raise ValueError("Multi-view dataset requires at least one configured view.")
        self.frame = frame.reset_index(drop=True).copy()
        self.data_root = data_root
        self.transform = transform
        self.require_label = require_label
        self.view_names = list(view_names)

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.frame.iloc[index]
        path = resolve_image_path(self.data_root, str(row["image_path"]))
        with Image.open(path) as image:
            rgb = image.convert("RGB")
            view_tensors = []
            for record in compute_view_records(rgb, self.view_names):
                crop = rgb.crop((record["x1"], record["y1"], record["x2"], record["y2"]))
                view_tensors.append(self.transform(crop))
        item: dict[str, Any] = {"image": torch.stack(view_tensors, dim=0), "id": str(row["id"])}
        if self.require_label:
            item["label"] = torch.tensor(float(row["label"]), dtype=torch.float32)
        return item


def build_dataset(
    frame: pd.DataFrame,
    data_root: Path,
    transform: Any,
    require_label: bool,
    config: dict[str, Any],
) -> Dataset:
    if is_multi_view_config(config):
        return MultiViewImageFrameDataset(frame, data_root, transform, require_label, configured_view_names(config))
    return ImageFrameDataset(frame, data_root, transform, require_label)


def _resize_interpolation(name: str | None) -> InterpolationMode:
    key = str(name or RESIZE_INTERPOLATION).lower()
    if key == "bicubic":
        return InterpolationMode.BICUBIC
    if key == "nearest":
        return InterpolationMode.NEAREST
    return InterpolationMode.BILINEAR


class LetterboxResize:
    def __init__(self, size: int, interpolation: InterpolationMode, fill: tuple[int, int, int] = (255, 255, 255)) -> None:
        self.size = size
        self.interpolation = {
            InterpolationMode.NEAREST: Image.Resampling.NEAREST,
            InterpolationMode.BILINEAR: Image.Resampling.BILINEAR,
            InterpolationMode.BICUBIC: Image.Resampling.BICUBIC,
        }.get(interpolation, Image.Resampling.BILINEAR)
        self.fill = fill

    def __call__(self, image: Image.Image) -> Image.Image:
        width, height = image.size
        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid image size for letterbox resize: {image.size}")
        scale = min(self.size / width, self.size / height)
        resized_width = max(1, round(width * scale))
        resized_height = max(1, round(height * scale))
        resized = image.resize((resized_width, resized_height), self.interpolation)
        canvas = Image.new("RGB", (self.size, self.size), self.fill)
        left = (self.size - resized_width) // 2
        top = (self.size - resized_height) // 2
        canvas.paste(resized, (left, top))
        return canvas


class ResidualForensicTransform:
    """Build a 3-channel residual tensor from an already resized document image."""

    def __init__(
        self,
        resize: Any,
        *,
        jpeg_quality: int = 75,
        include_jpeg: bool = True,
        eps: float = 1e-6,
    ) -> None:
        self.resize = resize
        self.jpeg_quality = int(jpeg_quality)
        self.include_jpeg = bool(include_jpeg)
        self.eps = float(eps)

    def _jpeg_residual(self, gray: np.ndarray) -> np.ndarray:
        pil_gray = Image.fromarray(np.clip(gray * 255.0, 0, 255).astype(np.uint8), mode="L")
        buffer = BytesIO()
        pil_gray.save(buffer, format="JPEG", quality=self.jpeg_quality)
        buffer.seek(0)
        with Image.open(buffer) as recompressed:
            recompressed_gray = np.asarray(recompressed.convert("L"), dtype=np.float32) / 255.0
        return np.abs(gray - recompressed_gray)

    @staticmethod
    def _laplacian_abs(gray: np.ndarray) -> np.ndarray:
        padded = np.pad(gray, 1, mode="edge")
        laplacian = (
            padded[:-2, 1:-1]
            + padded[2:, 1:-1]
            + padded[1:-1, :-2]
            + padded[1:-1, 2:]
            - 4.0 * padded[1:-1, 1:-1]
        )
        return np.abs(laplacian)

    @staticmethod
    def _sobel_magnitude(gray: np.ndarray) -> np.ndarray:
        padded = np.pad(gray, 1, mode="edge")
        gx = (
            -padded[:-2, :-2]
            - 2.0 * padded[1:-1, :-2]
            - padded[2:, :-2]
            + padded[:-2, 2:]
            + 2.0 * padded[1:-1, 2:]
            + padded[2:, 2:]
        )
        gy = (
            -padded[:-2, :-2]
            - 2.0 * padded[:-2, 1:-1]
            - padded[:-2, 2:]
            + padded[2:, :-2]
            + 2.0 * padded[2:, 1:-1]
            + padded[2:, 2:]
        )
        return np.hypot(gx, gy)

    def _robust_normalize(self, channel: np.ndarray) -> np.ndarray:
        scale = float(np.percentile(channel, 99.0))
        if not np.isfinite(scale) or scale <= self.eps:
            return np.zeros_like(channel, dtype=np.float32)
        return np.clip(channel / (scale + self.eps), 0.0, 1.0).astype(np.float32)

    def __call__(self, image: Image.Image) -> torch.Tensor:
        resized = self.resize(image.convert("RGB"))
        gray_image = resized.convert("L")
        gray = np.asarray(gray_image, dtype=np.float32) / 255.0
        blur = np.asarray(gray_image.filter(ImageFilter.GaussianBlur(radius=1.0)), dtype=np.float32) / 255.0
        channels = [
            self._laplacian_abs(gray),
            np.abs(gray - blur),
            self._jpeg_residual(gray) if self.include_jpeg else self._sobel_magnitude(gray),
        ]
        normalized = np.stack([self._robust_normalize(channel) for channel in channels], axis=0)
        tensor = torch.from_numpy(normalized)
        return (tensor - 0.5) / 0.5


class CaptureJpegAugment:
    """Conservative in-memory capture/JPEG augmentation for document images."""

    def __init__(
        self,
        config: dict[str, Any],
        *,
        interpolation: InterpolationMode,
        fill: tuple[int, int, int],
    ) -> None:
        self.config = config
        self.interpolation = interpolation
        self.fill = fill

    @staticmethod
    def _enabled(cfg: dict[str, Any]) -> bool:
        return bool(cfg.get("enabled", False))

    @staticmethod
    def _probability(cfg: dict[str, Any]) -> float:
        return float(cfg.get("probability", 0.0))

    @staticmethod
    def _maybe(probability: float) -> bool:
        return probability > 0.0 and random.random() < probability

    def _jpeg_compress(self, image: Image.Image, cfg: dict[str, Any]) -> Image.Image:
        quality = random.randint(int(cfg.get("quality_min", 60)), int(cfg.get("quality_max", 100)))
        buffer = BytesIO()
        image.save(buffer, format="JPEG", quality=quality)
        buffer.seek(0)
        with Image.open(buffer) as recompressed:
            return recompressed.convert("RGB").copy()

    def _brightness_contrast(self, image: Image.Image, cfg: dict[str, Any]) -> Image.Image:
        brightness_limit = float(cfg.get("brightness_limit", 0.12))
        contrast_limit = float(cfg.get("contrast_limit", 0.12))
        brightness = 1.0 + random.uniform(-brightness_limit, brightness_limit)
        contrast = 1.0 + random.uniform(-contrast_limit, contrast_limit)
        image = ImageEnhance.Brightness(image).enhance(brightness)
        return ImageEnhance.Contrast(image).enhance(contrast)

    def _white_balance(self, image: Image.Image, cfg: dict[str, Any]) -> Image.Image:
        strength = str(cfg.get("strength", "mild")).lower()
        limit = 0.04 if strength == "mild" else 0.08
        warmth = random.uniform(-limit, limit)
        array = np.asarray(image, dtype=np.float32)
        array[..., 0] *= 1.0 + warmth
        array[..., 2] *= 1.0 - warmth
        return Image.fromarray(np.clip(array, 0, 255).astype(np.uint8), mode="RGB")

    def _perspective(self, image: Image.Image, cfg: dict[str, Any]) -> Image.Image:
        scale_min = float(cfg.get("scale_min", 0.02))
        scale_max = float(cfg.get("scale_max", 0.05))
        distortion_scale = random.uniform(scale_min, scale_max)
        width, height = image.size
        startpoints, endpoints = transforms.RandomPerspective.get_params(width, height, distortion_scale)
        return TF.perspective(
            image,
            startpoints,
            endpoints,
            interpolation=self.interpolation,
            fill=self.fill,
        )

    def _rotate(self, image: Image.Image, cfg: dict[str, Any]) -> Image.Image:
        degrees = float(cfg.get("degrees", 3.0))
        angle = random.uniform(-degrees, degrees)
        return TF.rotate(image, angle, interpolation=self.interpolation, fill=self.fill)

    def _sensor_noise(self, image: Image.Image, cfg: dict[str, Any]) -> Image.Image:
        strength = str(cfg.get("strength", "mild")).lower()
        sigma = 3.0 if strength == "mild" else 6.0
        array = np.asarray(image, dtype=np.float32)
        noise = np.random.normal(loc=0.0, scale=sigma, size=array.shape).astype(np.float32)
        return Image.fromarray(np.clip(array + noise, 0, 255).astype(np.uint8), mode="RGB")

    def __call__(self, image: Image.Image) -> Image.Image:
        image = image.convert("RGB")
        jpeg_cfg = self.config.get("jpeg_compression", {}) or {}
        blur_cfg = self.config.get("gaussian_blur", {}) or {}
        light_cfg = self.config.get("brightness_contrast", {}) or {}
        wb_cfg = self.config.get("color_temperature_or_white_balance", {}) or {}
        perspective_cfg = self.config.get("perspective", {}) or {}
        rotation_cfg = self.config.get("rotation", {}) or {}
        noise_cfg = self.config.get("sensor_noise", {}) or {}

        if self._enabled(perspective_cfg) and self._maybe(self._probability(perspective_cfg)):
            image = self._perspective(image, perspective_cfg)
        if self._enabled(rotation_cfg) and self._maybe(self._probability(rotation_cfg)):
            image = self._rotate(image, rotation_cfg)
        if self._enabled(light_cfg) and self._maybe(self._probability(light_cfg)):
            image = self._brightness_contrast(image, light_cfg)
        if self._enabled(wb_cfg) and self._maybe(self._probability(wb_cfg)):
            image = self._white_balance(image, wb_cfg)
        if self._enabled(blur_cfg) and self._maybe(self._probability(blur_cfg)):
            sigma = random.uniform(float(blur_cfg.get("sigma_min", 0.10)), float(blur_cfg.get("sigma_max", 1.00)))
            image = image.filter(ImageFilter.GaussianBlur(radius=sigma))
        if self._enabled(noise_cfg) and self._maybe(self._probability(noise_cfg)):
            image = self._sensor_noise(image, noise_cfg)
        if self._enabled(jpeg_cfg) and self._maybe(self._probability(jpeg_cfg)):
            image = self._jpeg_compress(image, jpeg_cfg)
        return image


def _pad_fill_from_config(augmentations: dict[str, Any]) -> tuple[int, int, int]:
    pad_value = str((augmentations.get("preprocessing", {}) or {}).get("pad_value", augmentations.get("pad_value", "white"))).lower()
    if pad_value == "model_mean":
        return tuple(int(round(value * 255.0)) for value in IMAGENET_MEAN)
    if pad_value in {"black", "zero"}:
        return (0, 0, 0)
    return (255, 255, 255)


def _resize_step(image_size: int, interpolation: InterpolationMode, behavior: str | None, fill: tuple[int, int, int]) -> Any:
    if str(behavior or "").lower() in {"letterbox", "pad", "resize_pad", "resize-pad"}:
        return LetterboxResize(image_size, interpolation, fill=fill)
    return transforms.Resize((image_size, image_size), interpolation=interpolation)


def _float_sequence(values: Any, default: list[float]) -> list[float]:
    if values is None:
        return list(default)
    result = [float(value) for value in values]
    if len(result) != 3:
        raise ValueError(f"Expected a 3-value RGB normalization sequence, got {values!r}.")
    return result


def build_transforms(image_size: int, augmentations: dict[str, Any] | None = None) -> tuple[Any, Any]:
    augmentations = augmentations or {}
    normalize = transforms.Normalize(
        mean=_float_sequence(augmentations.get("mean"), IMAGENET_MEAN),
        std=_float_sequence(augmentations.get("std"), IMAGENET_STD),
    )
    interpolation = _resize_interpolation(augmentations.get("interpolation"))
    train_cfg = augmentations.get("train", {}) or {}
    valid_cfg = augmentations.get("valid", {}) or {}
    train_behavior = train_cfg.get("resize_behavior", augmentations.get("resize_behavior"))
    valid_behavior = valid_cfg.get("resize_behavior", augmentations.get("resize_behavior"))
    fill = _pad_fill_from_config(augmentations)
    if str(augmentations.get("input_type", "")).lower() == "residual_3ch":
        residual_cfg = augmentations.get("residual", {}) or {}
        include_jpeg = "jpeg_q75_absdiff" in set(augmentations.get("residual_channels", []) or [])
        train_resize = _resize_step(image_size, interpolation, train_behavior, fill)
        eval_resize = _resize_step(image_size, interpolation, valid_behavior, fill)
        return (
            ResidualForensicTransform(
                train_resize,
                jpeg_quality=int(residual_cfg.get("jpeg_quality", 75)),
                include_jpeg=include_jpeg,
            ),
            ResidualForensicTransform(
                eval_resize,
                jpeg_quality=int(residual_cfg.get("jpeg_quality", 75)),
                include_jpeg=include_jpeg,
            ),
        )
    train_steps: list[Any] = [_resize_step(image_size, interpolation, train_behavior, fill)]
    if bool(augmentations.get("enabled", False)) and str(augmentations.get("policy", "")).lower() == "conservative_capture_jpeg":
        train_steps.append(CaptureJpegAugment(augmentations, interpolation=interpolation, fill=fill))
    if augmentations.get("safe_only", True):
        train_steps.append(transforms.ColorJitter(brightness=0.05, contrast=0.05, saturation=0.03, hue=0.0))
    train_steps.extend([transforms.ToTensor(), normalize])
    eval_steps = [_resize_step(image_size, interpolation, valid_behavior, fill), transforms.ToTensor(), normalize]
    return transforms.Compose(train_steps), transforms.Compose(eval_steps)


def transform_config(config: dict[str, Any]) -> dict[str, Any]:
    augmentations = dict(config.get("augmentations", {}) or {})
    preprocessing = dict(config.get("preprocessing", {}) or {})
    model_cfg = config.get("model", {}) or {}
    residual_cfg = dict(config.get("residual", {}) or {})
    if model_cfg.get("input_type"):
        augmentations["input_type"] = model_cfg.get("input_type")
    if model_cfg.get("residual_channels"):
        augmentations["residual_channels"] = list(model_cfg.get("residual_channels", []) or [])
    if residual_cfg:
        augmentations["residual"] = residual_cfg
    for key in ("mean", "std", "interpolation"):
        if key in model_cfg:
            augmentations[key] = model_cfg[key]
    if preprocessing:
        augmentations["preprocessing"] = preprocessing
        if preprocessing.get("mode") == "letterbox_pad":
            augmentations.setdefault("resize_behavior", "letterbox")
            augmentations.setdefault("pad_value", preprocessing.get("pad_value", "model_mean"))
            augmentations.setdefault("train", {}).setdefault("resize_behavior", "letterbox")
            augmentations.setdefault("valid", {}).setdefault("resize_behavior", "letterbox")
    return augmentations


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
RESIZE_INTERPOLATION = "bilinear"


def _base_model_metadata(model_cfg: dict[str, Any]) -> dict[str, Any]:
    requested_library = str(model_cfg.get("library", "torchvision")).lower()
    requested_name = str(model_cfg.get("name", "convnext_tiny"))
    return {
        "requested_library": requested_library,
        "requested_name": requested_name,
        "resolved_library": requested_library,
        "resolved_name": requested_name,
        "pretrained": bool(model_cfg.get("pretrained", False)),
        "pretrained_source": None,
        "fallback_used": False,
        "weights_name": None,
        "image_size": int(model_cfg.get("image_size", 384)),
        "mean": IMAGENET_MEAN,
        "std": IMAGENET_STD,
        "interpolation": RESIZE_INTERPOLATION,
    }


def _torchvision_model_metadata(model_cfg: dict[str, Any], resolved_name: str, weights: Any, fallback_used: bool) -> dict[str, Any]:
    metadata = _base_model_metadata(model_cfg)
    metadata.update(
        {
            "resolved_library": "torchvision",
            "resolved_name": resolved_name,
            "pretrained_source": "torchvision" if weights is not None else None,
            "fallback_used": fallback_used,
            "weights_name": str(weights) if weights is not None else None,
        }
    )
    return metadata


def _apply_model_metadata(config: dict[str, Any], metadata: dict[str, Any]) -> None:
    config.setdefault("model", {}).update(metadata)


class FrozenDinoFeatureClassifier(nn.Module):
    def __init__(self, backbone: nn.Module, feature_dim: int, hidden_dim: int, dropout: float, pooling: str = "cls") -> None:
        super().__init__()
        self.backbone = backbone
        self.pooling = pooling
        for parameter in self.backbone.parameters():
            parameter.requires_grad = False
        self.head = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def _pool_features(self, features: Any) -> torch.Tensor:
        cls_token: torch.Tensor | None = None
        patch_tokens: torch.Tensor | None = None

        if isinstance(features, dict):
            if "x_norm_clstoken" in features:
                cls_token = features["x_norm_clstoken"]
            elif "pooled" in features:
                cls_token = features["pooled"]
            elif "features" in features:
                cls_token = features["features"]

            for key in ("x_norm_patchtokens", "patch_tokens", "tokens"):
                if key in features:
                    patch_tokens = features[key]
                    break

            if patch_tokens is None and "x_norm_tokens" in features:
                tokens = features["x_norm_tokens"]
                if tokens.ndim == 3 and tokens.shape[1] > 1:
                    cls_token = tokens[:, 0]
                    patch_tokens = tokens[:, 1:]

            if cls_token is None and patch_tokens is None:
                raise RuntimeError(f"DINOv2 backbone returned a feature dict without supported token keys: {sorted(features)}")
        else:
            if features.ndim == 3:
                cls_token = features[:, 0]
                patch_tokens = features[:, 1:] if features.shape[1] > 1 else features
            elif features.ndim == 2:
                cls_token = features
            else:
                raise RuntimeError(f"DINOv2 backbone returned unsupported feature shape: {tuple(features.shape)}")

        if self.pooling == "cls":
            if cls_token is None:
                raise RuntimeError("DINOv2 cls pooling requested, but no CLS feature was returned.")
            return cls_token

        if patch_tokens is None:
            raise RuntimeError(f"DINOv2 {self.pooling} pooling requested, but no patch tokens were returned.")
        mean_patch = patch_tokens.mean(dim=1) if patch_tokens.ndim == 3 else patch_tokens

        if self.pooling == "mean_patch":
            return mean_patch
        if self.pooling == "cls_plus_mean":
            if cls_token is None:
                raise RuntimeError("DINOv2 cls_plus_mean pooling requested, but no CLS feature was returned.")
            return torch.cat([cls_token, mean_patch], dim=1)
        raise ValueError(f"Unsupported DINOv2 pooling mode: {self.pooling}")

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        self.backbone.eval()
        with torch.no_grad():
            if hasattr(self.backbone, "forward_features"):
                features = self.backbone.forward_features(image)
            else:
                features = self.backbone(image)
        features = self._pool_features(features)
        return self.head(features)


class MultiViewLateFusionClassifier(nn.Module):
    def __init__(
        self,
        encoder: nn.Module,
        feature_dim: int,
        view_names: list[str],
        *,
        full_weight: float,
        mean_crop_weight: float,
        max_crop_weight: float,
    ) -> None:
        super().__init__()
        if "full" not in view_names:
            raise ValueError("Multi-view late fusion requires a `full` view.")
        if len(view_names) < 2:
            raise ValueError("Multi-view late fusion requires at least one crop in addition to `full`.")
        self.encoder = encoder
        self.crop_head = nn.Linear(feature_dim, 1)
        self.view_names = list(view_names)
        self.full_view_index = self.view_names.index("full")
        self.crop_indices = [index for index, name in enumerate(self.view_names) if name != "full"]
        self.full_weight = float(full_weight)
        self.mean_crop_weight = float(mean_crop_weight)
        self.max_crop_weight = float(max_crop_weight)

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        if images.ndim != 5:
            raise ValueError(f"Expected multi-view image tensor [B,V,C,H,W], got {tuple(images.shape)}")
        batch_size, view_count = images.shape[:2]
        if view_count != len(self.view_names):
            raise ValueError(f"Expected {len(self.view_names)} views, got {view_count}")
        flat = images.reshape(batch_size * view_count, *images.shape[2:])
        features = self.encoder(flat)
        if features.ndim > 2:
            features = torch.flatten(features, start_dim=1)
        view_logits = self.crop_head(features).reshape(batch_size, view_count)
        full_logit = view_logits[:, self.full_view_index]
        crop_logits = view_logits[:, self.crop_indices]
        mean_crop_logit = crop_logits.mean(dim=1)
        max_crop_logit = crop_logits.max(dim=1).values
        doc_logit = (
            self.full_weight * full_logit
            + self.mean_crop_weight * mean_crop_logit
            + self.max_crop_weight * max_crop_logit
        )
        return {
            "logit": doc_logit,
            "full_logit": full_logit,
            "mean_crop_logit": mean_crop_logit,
            "max_crop_logit": max_crop_logit,
            "view_logits": view_logits,
        }


def _unpack_model_output(output: torch.Tensor | dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    if isinstance(output, dict):
        return output["logit"].view(-1), {key: value for key, value in output.items() if key != "logit"}
    return output.view(-1), {}


def _build_dinov2_model(config: dict[str, Any], model_cfg: dict[str, Any]) -> tuple[nn.Module, list[str], dict[str, Any]]:
    if bool(model_cfg.get("allow_fallback", False)):
        raise RuntimeError("DINOv2 DINOv2 requires model.allow_fallback=false; silent backend fallback is not allowed.")
    if not bool(model_cfg.get("pretrained", True)):
        raise RuntimeError("DINOv2 requires pretrained DINOv2 weights; random DINOv2 is not a valid substitute.")
    if str(model_cfg.get("library", "timm")).lower() != "timm":
        raise RuntimeError("DINOv2 is configured for the resolved timm DINOv2 backend only.")
    if importlib.util.find_spec("timm") is None:
        raise RuntimeError("DINOv2 DINOv2 requested timm, but timm is not installed.")

    import timm  # type: ignore

    arch = str(model_cfg.get("arch", model_cfg.get("name", "vit_small_patch14_dinov2")))
    head_cfg = model_cfg.get("head", {}) or {}
    hidden_dim = int(head_cfg.get("hidden_dim", 512))
    dropout = float(head_cfg.get("dropout", 0.2))
    backbone = timm.create_model(arch, pretrained=True, num_classes=0)
    pooling = str(model_cfg.get("pooling", "cls"))
    if pooling not in {"cls", "mean_patch", "cls_plus_mean"}:
        raise ValueError(f"Unsupported DINOv2 pooling mode: {pooling}")
    backbone_feature_dim = int(getattr(backbone, "num_features", 0) or 384)
    feature_dim = backbone_feature_dim * 2 if pooling == "cls_plus_mean" else backbone_feature_dim
    classifier = FrozenDinoFeatureClassifier(backbone, feature_dim=feature_dim, hidden_dim=hidden_dim, dropout=dropout, pooling=pooling)
    pretrained_cfg = getattr(backbone, "pretrained_cfg", {}) or {}
    metadata = _base_model_metadata(model_cfg)
    metadata.update(
        {
            "experiment_id": config.get("experiment", {}).get("id"),
            "requested_family": model_cfg.get("family", "dinov2"),
            "requested_arch": model_cfg.get("requested_arch", model_cfg.get("arch", arch)),
            "requested_resolution": int(model_cfg.get("resolution", model_cfg.get("image_size", 518))),
            "resolved_library": "timm",
            "resolved_arch": pretrained_cfg.get("architecture") or arch,
            "resolved_name": pretrained_cfg.get("architecture") or arch,
            "pretrained_source": "timm_hf_hub",
            "weights_name": pretrained_cfg.get("hf_hub_id") or pretrained_cfg.get("url") or pretrained_cfg.get("tag"),
            "license": pretrained_cfg.get("license"),
            "frozen_backbone": True,
            "fallback_used": False,
            "feature_dim": feature_dim,
            "backbone_feature_dim": backbone_feature_dim,
            "pooling": pooling,
            "head": {"type": "mlp", "hidden_dim": hidden_dim, "dropout": dropout},
            "image_mean": list(pretrained_cfg.get("mean", IMAGENET_MEAN)),
            "image_std": list(pretrained_cfg.get("std", IMAGENET_STD)),
            "mean": list(pretrained_cfg.get("mean", IMAGENET_MEAN)),
            "std": list(pretrained_cfg.get("std", IMAGENET_STD)),
            "interpolation": pretrained_cfg.get("interpolation", "bicubic"),
        }
    )
    _apply_model_metadata(config, metadata)
    return classifier, [], metadata


def _multi_view_metadata(
    config: dict[str, Any],
    model_cfg: dict[str, Any],
    metadata: dict[str, Any],
    feature_dim: int,
) -> dict[str, Any]:
    aggregation = model_cfg.get("aggregation", {}) or {}
    views = configured_view_names(config)
    metadata.update(
        {
            "experiment_id": config.get("experiment", {}).get("id"),
            "requested_family": model_cfg.get("requested_family", model_cfg.get("family", "efficientnetv2")),
            "requested_arch": model_cfg.get("requested_arch", model_cfg.get("arch", model_cfg.get("name"))),
            "requested_resolution": int(model_cfg.get("requested_resolution", model_cfg.get("resolution", model_cfg.get("image_size", 384)))),
            "resolved_arch": metadata.get("resolved_name"),
            "allow_fallback": bool(model_cfg.get("allow_fallback", True)),
            "feature_dim": int(feature_dim),
            "image_size": int(model_cfg.get("image_size", model_cfg.get("resolution", 384))),
            "preprocessing": config.get("preprocessing", {}).get("mode", "letterbox_pad"),
            "multi_view": True,
            "view_names": views,
            "aggregation": {
                "type": aggregation.get("type", "fixed_late_fusion"),
                "full_weight": float(aggregation.get("full_weight", 0.50)),
                "mean_crop_weight": float(aggregation.get("mean_crop_weight", 0.25)),
                "max_crop_weight": float(aggregation.get("max_crop_weight", 0.25)),
            },
        }
    )
    return metadata


def _single_view_metadata(config: dict[str, Any], model_cfg: dict[str, Any], metadata: dict[str, Any]) -> dict[str, Any]:
    residual_cfg = config.get("residual", {}) or {}
    metadata.update(
        {
            "experiment_id": config.get("experiment", {}).get("id"),
            "requested_family": model_cfg.get("requested_family", model_cfg.get("family", metadata.get("resolved_name"))),
            "requested_arch": model_cfg.get("requested_arch", model_cfg.get("arch", model_cfg.get("name"))),
            "requested_resolution": int(model_cfg.get("requested_resolution", model_cfg.get("resolution", model_cfg.get("image_size", 384)))),
            "resolved_arch": metadata.get("resolved_name"),
            "allow_fallback": bool(model_cfg.get("allow_fallback", True)),
            "image_size": int(model_cfg.get("image_size", model_cfg.get("resolution", 384))),
            "preprocessing": config.get("preprocessing", {}).get("mode", "resize"),
            "input_type": model_cfg.get("input_type", "rgb"),
            "residual_channels": list(model_cfg.get("residual_channels", []) or []),
            "residual_normalization": residual_cfg.get("normalization"),
            "residual_jpeg_quality": residual_cfg.get("jpeg_quality"),
        }
    )
    return metadata


def _timm_model_metadata_from_probe(
    config: dict[str, Any],
    model_cfg: dict[str, Any],
    name: str,
    *,
    multi_view: bool,
) -> dict[str, Any]:
    import timm  # type: ignore

    num_classes = 0 if multi_view or str(model_cfg.get("family", "")).lower() == "dinov2" else int(model_cfg.get("num_classes", 1))
    model = timm.create_model(name, pretrained=False, num_classes=num_classes)
    pretrained_cfg = getattr(model, "pretrained_cfg", {}) or {}
    metadata = _base_model_metadata(model_cfg)
    metadata.update(
        {
            "resolved_library": "timm",
            "resolved_name": name,
            "pretrained_source": "timm" if bool(model_cfg.get("pretrained", False)) and bool(model_cfg.get("allow_pretrained_download", False)) else None,
            "fallback_used": False,
            "weights_name": pretrained_cfg.get("tag") or pretrained_cfg.get("hf_hub_id") or pretrained_cfg.get("url"),
            "mean": list(pretrained_cfg.get("mean", IMAGENET_MEAN)),
            "std": list(pretrained_cfg.get("std", IMAGENET_STD)),
            "interpolation": pretrained_cfg.get("interpolation", RESIZE_INTERPOLATION),
        }
    )
    feature_dim = int(getattr(model, "num_features", 0) or model_cfg.get("feature_dim", 0) or 0)
    if multi_view:
        metadata = _multi_view_metadata(config, model_cfg, metadata, feature_dim)
    else:
        metadata = _single_view_metadata(config, model_cfg, metadata)
    return metadata


def _torchvision_resolved_metadata(
    config: dict[str, Any],
    model_cfg: dict[str, Any],
    name: str,
    *,
    fallback_used: bool,
) -> dict[str, Any]:
    pretrained = bool(model_cfg.get("pretrained", False))
    allow_download = bool(model_cfg.get("allow_pretrained_download", False))
    weights = None
    feature_dim = 0
    if name == "convnext_tiny":
        if pretrained and allow_download:
            weights = models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1
        metadata = _torchvision_model_metadata(model_cfg, "convnext_tiny", weights, fallback_used=fallback_used)
        feature_dim = int(model_cfg.get("feature_dim", 768))
    elif name == "convnext_small":
        if pretrained and allow_download:
            weights = models.ConvNeXt_Small_Weights.IMAGENET1K_V1
        metadata = _torchvision_model_metadata(model_cfg, "convnext_small", weights, fallback_used=fallback_used)
        feature_dim = int(model_cfg.get("feature_dim", 768))
    elif name in {"efficientnet_v2_s", "tf_efficientnetv2_s", "efficientnetv2_s"}:
        if pretrained and allow_download:
            weights = models.EfficientNet_V2_S_Weights.IMAGENET1K_V1
        metadata = _torchvision_model_metadata(model_cfg, "efficientnet_v2_s", weights, fallback_used=fallback_used)
        feature_dim = int(model_cfg.get("feature_dim", 1280))
    else:
        raise ValueError(f"Unsupported torchvision fallback model {name!r}; supported: convnext_tiny, convnext_small, efficientnet_v2_s.")
    if is_multi_view_config(config):
        return _multi_view_metadata(config, model_cfg, metadata, feature_dim)
    return _single_view_metadata(config, model_cfg, metadata)


def resolve_model_metadata(config: dict[str, Any]) -> dict[str, Any]:
    """Resolve preprocessing-critical model metadata before transform construction."""
    model_cfg = config.get("model", {})
    if str(model_cfg.get("family", "")).lower() == "dinov2":
        if str(model_cfg.get("library", "timm")).lower() != "timm":
            raise RuntimeError("DINOv2 requires the resolved timm backend.")
        if importlib.util.find_spec("timm") is None:
            raise RuntimeError("DINOv2 requested timm, but timm is not installed.")
        name = str(model_cfg.get("arch", model_cfg.get("name", "vit_small_patch14_dinov2")))
        metadata = _timm_model_metadata_from_probe(config, model_cfg, name, multi_view=False)
        _apply_model_metadata(config, metadata)
        return metadata

    name = str(model_cfg.get("name", "convnext_tiny"))
    prefer_timm = str(model_cfg.get("library", "torchvision")).lower() == "timm"
    allow_fallback = bool(model_cfg.get("allow_fallback", True))
    multi_view = is_multi_view_config(config)

    if prefer_timm and importlib.util.find_spec("timm") is not None:
        try:
            metadata = _timm_model_metadata_from_probe(config, model_cfg, name, multi_view=multi_view)
            _apply_model_metadata(config, metadata)
            return metadata
        except Exception as exc:
            if not allow_fallback:
                raise RuntimeError(f"model.library=timm was requested, but timm could not resolve metadata for {name!r}: {exc}") from exc
            name = str(model_cfg.get("fallback_name", name))

    if prefer_timm:
        if not allow_fallback:
            raise RuntimeError("model.library=timm was requested, but timm is not installed and model.allow_fallback=false.")
        name = str(model_cfg.get("fallback_name", name))

    metadata = _torchvision_resolved_metadata(config, model_cfg, name, fallback_used=prefer_timm)
    _apply_model_metadata(config, metadata)
    return metadata


def _build_torchvision_multi_view_model(
    config: dict[str, Any],
    model_cfg: dict[str, Any],
    name: str,
    weights: Any,
    fallback_used: bool,
) -> tuple[nn.Module, dict[str, Any]]:
    if name in {"efficientnet_v2_s", "tf_efficientnetv2_s", "efficientnetv2_s"}:
        base = models.efficientnet_v2_s(weights=weights)
        feature_dim = int(base.classifier[1].in_features)
        encoder = nn.Sequential(base.features, base.avgpool, nn.Flatten(1))
        resolved_name = "efficientnet_v2_s"
    elif name in {"convnext_tiny", "convnext_small"}:
        if name == "convnext_small":
            base = models.convnext_small(weights=weights)
            resolved_name = "convnext_small"
        else:
            base = models.convnext_tiny(weights=weights)
            resolved_name = "convnext_tiny"
        feature_dim = int(base.classifier[2].in_features)
        encoder = nn.Sequential(base.features, base.avgpool, nn.Flatten(1))
    else:
        raise ValueError(f"Unsupported multi-view torchvision model {name!r}.")
    aggregation = model_cfg.get("aggregation", {}) or {}
    model = MultiViewLateFusionClassifier(
        encoder,
        feature_dim,
        configured_view_names(config),
        full_weight=float(aggregation.get("full_weight", 0.50)),
        mean_crop_weight=float(aggregation.get("mean_crop_weight", 0.25)),
        max_crop_weight=float(aggregation.get("max_crop_weight", 0.25)),
    )
    metadata = _torchvision_model_metadata(model_cfg, resolved_name, weights, fallback_used=fallback_used)
    metadata = _multi_view_metadata(config, model_cfg, metadata, feature_dim)
    _apply_model_metadata(config, metadata)
    return model, metadata


def build_model(config: dict[str, Any]) -> tuple[nn.Module, list[str], dict[str, Any]]:
    model_cfg = config.get("model", {})
    if str(model_cfg.get("family", "")).lower() == "dinov2":
        return _build_dinov2_model(config, model_cfg)

    name = str(model_cfg.get("name", "convnext_tiny"))
    pretrained = bool(model_cfg.get("pretrained", False))
    allow_download = bool(model_cfg.get("allow_pretrained_download", False))
    prefer_timm = str(model_cfg.get("library", "torchvision")).lower() == "timm"
    allow_fallback = bool(model_cfg.get("allow_fallback", True))
    deviations: list[str] = []
    multi_view = is_multi_view_config(config)

    if prefer_timm and importlib.util.find_spec("timm") is not None:
        import timm  # type: ignore

        try:
            if multi_view:
                feature_model = timm.create_model(name, pretrained=pretrained and allow_download, num_classes=0)
                feature_dim = int(getattr(feature_model, "num_features", 0) or model_cfg.get("feature_dim", 0))
                if feature_dim <= 0:
                    raise RuntimeError(f"Could not resolve timm feature dimension for {name}.")
                aggregation = model_cfg.get("aggregation", {}) or {}
                model = MultiViewLateFusionClassifier(
                    feature_model,
                    feature_dim,
                    configured_view_names(config),
                    full_weight=float(aggregation.get("full_weight", 0.50)),
                    mean_crop_weight=float(aggregation.get("mean_crop_weight", 0.25)),
                    max_crop_weight=float(aggregation.get("max_crop_weight", 0.25)),
                )
            else:
                model = timm.create_model(name, pretrained=pretrained and allow_download, num_classes=1)
            metadata = _base_model_metadata(model_cfg)
            pretrained_cfg = getattr(feature_model if multi_view else model, "pretrained_cfg", {}) or {}
            metadata.update(
                {
                    "resolved_library": "timm",
                    "resolved_name": name,
                    "pretrained_source": "timm" if pretrained and allow_download else None,
                    "fallback_used": False,
                    "weights_name": pretrained_cfg.get("tag") or pretrained_cfg.get("hf_hub_id") or pretrained_cfg.get("url"),
                    "mean": list(pretrained_cfg.get("mean", IMAGENET_MEAN)),
                    "std": list(pretrained_cfg.get("std", IMAGENET_STD)),
                    "interpolation": pretrained_cfg.get("interpolation", RESIZE_INTERPOLATION),
                }
            )
            if multi_view:
                metadata = _multi_view_metadata(config, model_cfg, metadata, feature_dim)
            else:
                metadata = _single_view_metadata(config, model_cfg, metadata)
            _apply_model_metadata(config, metadata)
            if pretrained and not allow_download:
                deviations.append("pretrained=True requested, but allow_pretrained_download=False; timm weights not loaded.")
            return model, deviations, metadata
        except Exception as exc:
            if not allow_fallback:
                raise RuntimeError(f"model.library=timm was requested, but timm could not build {name!r}: {exc}") from exc
            deviations.append(f"timm backend was available but could not build {name!r}: {exc}; used torchvision fallback.")
            name = str(model_cfg.get("fallback_name", name))

    if prefer_timm:
        if not allow_fallback:
            raise RuntimeError("model.library=timm was requested, but timm is not installed and model.allow_fallback=false.")
        if importlib.util.find_spec("timm") is None:
            deviations.append("timm is not installed in the selected conda environment; used torchvision fallback.")
        name = str(model_cfg.get("fallback_name", name))

    weights = None
    if name in {"convnext_tiny", "convnext_small"}:
        if pretrained and allow_download:
            if name == "convnext_small":
                weights = models.ConvNeXt_Small_Weights.IMAGENET1K_V1
            else:
                weights = models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1
        elif pretrained:
            deviations.append("pretrained=True requested, but allow_pretrained_download=False; used weights=None.")
        if multi_view:
            model, metadata = _build_torchvision_multi_view_model(config, model_cfg, name, weights, fallback_used=prefer_timm)
            return model, deviations, metadata
        if name == "convnext_small":
            model = models.convnext_small(weights=weights)
            resolved_name = "convnext_small"
        else:
            model = models.convnext_tiny(weights=weights)
            resolved_name = "convnext_tiny"
        in_features = model.classifier[2].in_features
        model.classifier[2] = nn.Linear(in_features, 1)
        metadata = _torchvision_model_metadata(model_cfg, resolved_name, weights, fallback_used=prefer_timm)
        metadata = _single_view_metadata(config, model_cfg, metadata)
        _apply_model_metadata(config, metadata)
        return model, deviations, metadata

    if name in {"efficientnet_v2_s", "tf_efficientnetv2_s", "efficientnetv2_s"}:
        if pretrained and allow_download:
            weights = models.EfficientNet_V2_S_Weights.IMAGENET1K_V1
        elif pretrained:
            deviations.append("pretrained=True requested, but allow_pretrained_download=False; used weights=None.")
        if multi_view:
            model, metadata = _build_torchvision_multi_view_model(config, model_cfg, name, weights, fallback_used=prefer_timm)
            return model, deviations, metadata
        model = models.efficientnet_v2_s(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, 1)
        metadata = _torchvision_model_metadata(model_cfg, "efficientnet_v2_s", weights, fallback_used=prefer_timm)
        metadata = _single_view_metadata(config, model_cfg, metadata)
        _apply_model_metadata(config, metadata)
        return model, deviations, metadata

    raise ValueError(f"Unsupported torchvision fallback model {name!r}; supported: convnext_tiny, convnext_small, efficientnet_v2_s.")


def _split_file_for_fold(config: dict[str, Any], fold: int | None) -> Path:
    split_cfg = config["split"]
    if fold is not None and "fold_files" in split_cfg:
        fold_files = split_cfg["fold_files"]
        key = str(fold)
        if isinstance(fold_files, dict) and key in fold_files:
            return Path(fold_files[key])
        if isinstance(fold_files, list) and 0 <= fold < len(fold_files):
            return Path(fold_files[fold])
        raise ValueError(f"No split file configured for fold {fold}.")
    return Path(split_cfg["assignment_file"])


def configured_folds(config: dict[str, Any]) -> list[int]:
    fold_files = config.get("split", {}).get("fold_files")
    if isinstance(fold_files, dict):
        return sorted(int(k) for k in fold_files)
    if isinstance(fold_files, list):
        return list(range(len(fold_files)))
    return [int(config.get("split", {}).get("fold", 0))]


def resolve_training_folds(config: dict[str, Any], requested_folds: list[int] | None, all_folds: bool) -> list[int]:
    if all_folds:
        return configured_folds(config)
    if requested_folds is not None:
        return [int(fold) for fold in requested_folds]
    return [int(config.get("split", {}).get("fold", 0))]


def load_split(config: dict[str, Any], fold: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_csv = Path(config["data"]["train_csv"])
    split_file = _split_file_for_fold(config, fold)
    metadata = pd.read_csv(train_csv).reset_index(drop=True)
    metadata["row_index"] = np.arange(len(metadata), dtype=int)
    split = pd.read_csv(split_file)
    train_rows = split.loc[split["role"] == "train", "row_index"].astype(int).to_numpy()
    valid_rows = split.loc[split["role"] == "valid", "row_index"].astype(int).to_numpy()
    train_df = metadata.iloc[train_rows].copy()
    valid_df = metadata.iloc[valid_rows].copy()
    if valid_df["label"].nunique() < 2:
        raise ValueError(f"Validation fold from {split_file} must contain both labels.")
    return train_df, valid_df


def _loss_config(config: dict[str, Any]) -> dict[str, Any]:
    loss_cfg = config.get("loss")
    if isinstance(loss_cfg, dict):
        return dict(loss_cfg)
    legacy_loss = config.get("training", {}).get("loss")
    if legacy_loss is None:
        return {"name": "bce"}
    if isinstance(legacy_loss, str):
        normalized = legacy_loss.strip()
        if normalized in {"BCEWithLogitsLoss", "bce", "BCE"}:
            return {"name": "bce", "legacy": normalized}
        raise ValueError(f"Unsupported legacy training.loss value: {legacy_loss}")
    if isinstance(legacy_loss, dict):
        return dict(legacy_loss)
    raise ValueError(f"Unsupported loss configuration: {loss_cfg!r}")


def build_loss(
    config: dict[str, Any],
    train_df: pd.DataFrame | None = None,
    *,
    device: torch.device | str | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    loss_cfg = _loss_config(config)
    name = str(loss_cfg.get("name", "bce")).strip().lower()
    resolved: dict[str, Any] = {"name": name}
    target_device = torch.device(device) if device is not None else torch.device("cpu")
    if name in {"bce", "bcewithlogitsloss"}:
        return nn.BCEWithLogitsLoss(), {"name": "bce", "implementation": "BCEWithLogitsLoss"}
    if name == "bce_pos_weight":
        raw_pos_weight = loss_cfg.get("pos_weight", "auto")
        if raw_pos_weight == "auto":
            if train_df is None:
                raise ValueError("pos_weight: auto requires the training fold dataframe.")
            label_col = str(config.get("data", {}).get("label_col", "label"))
            labels = train_df[label_col].astype(int).to_numpy()
            positives = int((labels == 1).sum())
            negatives = int((labels == 0).sum())
            if positives <= 0 or negatives <= 0:
                raise ValueError("pos_weight: auto requires both positive and negative training labels.")
            pos_weight = float(negatives / positives)
            resolved.update({"pos_weight": pos_weight, "pos_weight_source": "auto_train_fold", "positives": positives, "negatives": negatives})
        else:
            pos_weight = float(raw_pos_weight)
            if pos_weight <= 0.0:
                raise ValueError("pos_weight must be positive.")
            resolved.update({"pos_weight": pos_weight, "pos_weight_source": "config"})
        weight_tensor = torch.tensor([pos_weight], dtype=torch.float32, device=target_device)
        return nn.BCEWithLogitsLoss(pos_weight=weight_tensor), resolved
    if name == "bce_focal_mix":
        params = {
            "focal_alpha": float(loss_cfg.get("focal_alpha", 0.25)),
            "focal_gamma": float(loss_cfg.get("focal_gamma", 1.5)),
            "focal_weight": float(loss_cfg.get("focal_weight", 0.25)),
            "bce_weight": float(loss_cfg.get("bce_weight", 0.75)),
        }
        resolved.update(params)
        return BCEFocalMixLoss(**params), resolved
    raise ValueError(f"Unsupported loss.name: {name}")


def binary_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    labels = np.asarray(y_true).astype(int)
    scores = np.asarray(y_score, dtype=float)
    pos = labels == 1
    neg = labels == 0
    if not pos.any() or not neg.any():
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=float)
    unique_scores, inverse, counts = np.unique(scores, return_inverse=True, return_counts=True)
    del unique_scores
    for group in np.where(counts > 1)[0]:
        idx = np.where(inverse == group)[0]
        ranks[idx] = float(np.mean(ranks[idx]))
    n_pos = float(pos.sum())
    n_neg = float(neg.sum())
    return float((ranks[pos].sum() - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg))


def threshold_table(y_true: np.ndarray, y_score: np.ndarray) -> pd.DataFrame:
    rows = []
    for target in BPCER_TARGETS:
        bpcer, apcer, threshold = apcer_at_bpcer(y_true, y_score, target_bpcer=target)
        rows.append({"target_bpcer": target, "bpcer": bpcer, "apcer": apcer, "threshold": threshold})
    return pd.DataFrame(rows)


def parse_type_columns(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    if "type" in result.columns:
        parts = result["type"].astype(str).str.split("_", n=1, expand=True)
        if "country" not in result.columns:
            result["country"] = parts[0]
        if "subtype" not in result.columns:
            result["subtype"] = parts[1].fillna("unknown") if parts.shape[1] > 1 else "unknown"
    else:
        result["type"] = "unknown"
        result["country"] = "unknown"
        result["subtype"] = "unknown"
    if "is_digital" not in result.columns:
        result["is_digital"] = "unknown"
    return result


def metric_row(y_true: np.ndarray, y_score: np.ndarray) -> dict[str, Any]:
    metrics = asdict(score_metrics(y_true, y_score))
    metrics["auc_secondary"] = binary_auc(y_true, y_score)
    return metrics


def grouped_metrics(frame: pd.DataFrame, group_col: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for group, group_df in frame.groupby(group_col, dropna=False):
        labels = group_df["label"].astype(int).to_numpy()
        scores = group_df["score"].astype(float).to_numpy()
        row: dict[str, Any] = {
            group_col: group,
            "rows": len(group_df),
            "positive_rate": float(np.mean(labels)) if len(labels) else float("nan"),
        }
        if len(np.unique(labels)) == 2:
            row.update(metric_row(labels, scores))
        else:
            row.update(
                {
                    "audet": np.nan,
                    "apcer_at_1pct_bpcer": np.nan,
                    "bpcer_at_threshold": np.nan,
                    "threshold_at_1pct_bpcer": np.nan,
                    "freuid_error_score": np.nan,
                    "auc_secondary": np.nan,
                    "note": "single_class_group",
                }
            )
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["freuid_error_score", "apcer_at_1pct_bpcer"], ascending=[False, False], na_position="last")


def write_detailed_validation_outputs(
    config: dict[str, Any],
    fold: int,
    epoch: int,
    tag: str,
    predictions: pd.DataFrame,
    valid_df: pd.DataFrame,
    global_metrics: dict[str, Any],
    deviations: list[str],
) -> dict[str, str]:
    report_dir = Path(config["outputs"].get("report_dir", "reports"))
    exp_id = config["experiment"]["id"]
    prefix = f"{exp_id}_fold{fold}_{tag}_epoch{epoch}"
    report_dir.mkdir(parents=True, exist_ok=True)

    detail = valid_df.set_index("id").loc[predictions["id"]].reset_index()
    detail["score"] = predictions["score"].to_numpy(dtype=float)
    detail = parse_type_columns(detail)

    paths: dict[str, str] = {}
    tables = {
        "by_type": grouped_metrics(detail, "type"),
        "by_country": grouped_metrics(detail, "country"),
        "by_subtype": grouped_metrics(detail, "subtype"),
        "by_is_digital": grouped_metrics(detail, "is_digital"),
        "threshold_table": threshold_table(detail["label"].astype(int).to_numpy(), detail["score"].astype(float).to_numpy()),
    }
    tables["worst_type"] = tables["by_type"].head(20)
    for name, table in tables.items():
        path = report_dir / f"{prefix}_{name}.csv"
        table.to_csv(path, index=False)
        paths[name] = str(path)

    md_path = report_dir / f"{prefix}_validation.md"
    lines = [
        f"# {exp_id} Fold {fold} {tag.title()} Epoch {epoch} Validation",
        "",
        "Higher score means more fraudulent. FREUID error score is lower better.",
        "",
        "## Global Metrics",
    ]
    for key in ["validation_loss", "freuid_error_score", "audet", "apcer_at_1pct_bpcer", "auc_secondary", "bpcer_at_threshold", "threshold_at_1pct_bpcer"]:
        if key in global_metrics:
            lines.append(f"- {key}: {global_metrics[key]}")
    lines.extend(["", "## Output Tables"])
    for name, path in paths.items():
        lines.append(f"- {name}: `{path}`")
    if deviations:
        lines.extend(["", "## Deviations"])
        for deviation in deviations:
            lines.append(f"- {deviation}")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    paths["validation_report"] = str(md_path)
    return paths


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    criterion: nn.Module,
    device: torch.device,
    *,
    amp: bool,
    accumulation_steps: int,
    max_batches: int | None,
    logger: RunLogger,
    epoch: int,
    ema: ModelEma | None = None,
) -> dict[str, float]:
    model.train()
    total_loss = 0.0
    total_rows = 0
    optimizer.zero_grad(set_to_none=True)
    start = time.time()
    total_batches = min(len(loader), max_batches) if max_batches is not None else len(loader)
    progress = ProgressBar(f"train epoch {epoch}", total_batches, logger=logger)
    last_step = 0
    for step, batch in enumerate(loader, start=1):
        last_step = step
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True).view(-1)
        with torch.amp.autocast("cuda", enabled=amp):
            logits, _ = _unpack_model_output(model(images))
            loss = criterion(logits, labels) / accumulation_steps
        scaler.scale(loss).backward()
        if step % accumulation_steps == 0:
            scaler.step(optimizer)
            scaler.update()
            if ema is not None:
                ema.update(model)
            optimizer.zero_grad(set_to_none=True)
        total_loss += float(loss.detach().cpu()) * accumulation_steps * len(labels)
        total_rows += len(labels)
        progress.update(step, extra=f"loss={total_loss / max(1, total_rows):.5f}")
        if max_batches is not None and step >= max_batches:
            break
    if total_rows and last_step % accumulation_steps != 0:
        scaler.step(optimizer)
        scaler.update()
        if ema is not None:
            ema.update(model)
        optimizer.zero_grad(set_to_none=True)
    progress.close(extra=f"loss={total_loss / max(1, total_rows):.5f}")
    return {"train_loss": total_loss / max(1, total_rows), "train_rows": total_rows, "train_seconds": time.time() - start}


@torch.no_grad()
def predict(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    amp: bool,
    max_batches: int | None = None,
    label: str = "predict",
    logger: RunLogger,
    criterion: nn.Module | None = None,
) -> tuple[pd.DataFrame, dict[str, float]]:
    model.eval()
    rows: list[dict[str, Any]] = []
    total_loss = 0.0
    total_label_rows = 0
    total_batches = min(len(loader), max_batches) if max_batches is not None else len(loader)
    progress = ProgressBar(label, total_batches, logger=logger)
    for step, batch in enumerate(loader, start=1):
        images = batch["image"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=amp):
            logits, details = _unpack_model_output(model(images))
            scores = torch.sigmoid(logits).detach().cpu().numpy()
            if criterion is not None and "label" in batch:
                labels = batch["label"].to(device, non_blocking=True).view(-1)
                loss = criterion(logits, labels)
                total_loss += float(loss.detach().cpu()) * len(labels)
                total_label_rows += len(labels)
        detail_arrays: dict[str, np.ndarray] = {}
        for key in ("full_logit", "mean_crop_logit", "max_crop_logit"):
            if key in details:
                detail_arrays[key] = details[key].detach().cpu().numpy()
        if "view_logits" in details and hasattr(model, "view_names"):
            view_logits = details["view_logits"].detach().cpu().numpy()
            for view_index, view_name in enumerate(getattr(model, "view_names")):
                detail_arrays[f"view_{view_name}_logit"] = view_logits[:, view_index]
        logits_array = logits.detach().cpu().numpy()
        for row_index, (image_id, score) in enumerate(zip(batch["id"], scores)):
            row = {"id": str(image_id), "score": float(score), "logit": float(logits_array[row_index])}
            if detail_arrays:
                row["image_id"] = str(image_id)
                for key, values in detail_arrays.items():
                    row[key] = float(values[row_index])
            rows.append(row)
        progress.update(step, extra=f"rows={len(rows)}")
        if max_batches is not None and step >= max_batches:
            break
    progress.close(extra=f"rows={len(rows)}")
    stats = {}
    if total_label_rows:
        stats["validation_loss"] = total_loss / total_label_rows
    return pd.DataFrame(rows), stats


def build_submission(sample_submission: Path, resolution_csv: Path, predictions: pd.DataFrame, output_path: Path) -> dict[str, int]:
    sample = pd.read_csv(sample_submission)
    resolution = pd.read_csv(resolution_csv, dtype={"id": str, "status": str, "image_path": str, "resolved_path": str})
    sample["id"] = sample["id"].astype(str)
    predictions = predictions.copy()
    predictions["id"] = predictions["id"].astype(str)
    available_ids = set(resolution.loc[resolution["status"] == "available_local_test", "id"])
    prediction_ids = set(predictions["id"])
    missing = available_ids - prediction_ids
    extra = prediction_ids - available_ids
    if missing:
        raise RuntimeError(f"Missing predictions for {len(missing)} available local test ids.")
    if extra:
        raise RuntimeError(f"Unexpected predictions for {len(extra)} ids not marked available.")
    pred_map = dict(zip(predictions["id"], predictions["score"]))
    output = sample[["id"]].copy()
    output["label"] = output["id"].map(pred_map).fillna(0.0).astype(float)
    if output["id"].tolist() != sample["id"].tolist():
        raise RuntimeError("Submission id order does not match sample submission.")
    if not np.isfinite(output["label"]).all() or not ((output["label"] >= 0) & (output["label"] <= 1)).all():
        raise RuntimeError("Submission scores must be finite and in [0, 1].")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False)
    return {"rows": len(output), "available_local_test_ids": len(available_ids), "unavailable_test_placeholder_ids": len(output) - len(available_ids)}


def _checkpoint_sort_key(metrics: dict[str, Any]) -> tuple[float, float]:
    return (float(metrics["freuid_error_score"]), float(metrics["apcer_at_1pct_bpcer"]))


def _format_fold_path(value: str | Path, fold: int) -> Path:
    return Path(str(value).format(fold=fold))


def maybe_load_initial_checkpoint(
    model: nn.Module,
    config: dict[str, Any],
    fold: int,
    logger: RunLogger | None = None,
) -> dict[str, Any] | None:
    training_cfg = config.get("training", {}) or {}
    checkpoint_value = training_cfg.get("init_checkpoint")
    template_value = training_cfg.get("init_checkpoint_template")
    if checkpoint_value and template_value:
        raise ValueError("Configure only one of training.init_checkpoint or training.init_checkpoint_template.")
    if not checkpoint_value and not template_value:
        return None
    checkpoint_path = _format_fold_path(template_value, fold) if template_value else Path(str(checkpoint_value))
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Initial checkpoint does not exist: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state_dict = checkpoint.get("model_state_dict") if isinstance(checkpoint, dict) else checkpoint
    if not isinstance(state_dict, dict):
        raise ValueError(f"Initial checkpoint does not contain a model state dict: {checkpoint_path}")
    strict = bool(training_cfg.get("init_checkpoint_strict", True))
    load_result = model.load_state_dict(state_dict, strict=strict)
    missing_keys = list(getattr(load_result, "missing_keys", []))
    unexpected_keys = list(getattr(load_result, "unexpected_keys", []))
    info = {
        "path": str(checkpoint_path),
        "strict": strict,
        "missing_keys": missing_keys,
        "unexpected_keys": unexpected_keys,
        "source_epoch": checkpoint.get("epoch") if isinstance(checkpoint, dict) else None,
        "source_fold": checkpoint.get("fold") if isinstance(checkpoint, dict) else None,
    }
    if logger is not None:
        logger.item("init_checkpoint", checkpoint_path)
        logger.item("init_checkpoint_strict", strict)
        if info["source_epoch"] is not None:
            logger.item("init_checkpoint_source_epoch", info["source_epoch"])
        if missing_keys:
            logger.item("init_checkpoint_missing_keys", ",".join(missing_keys[:10]))
        if unexpected_keys:
            logger.item("init_checkpoint_unexpected_keys", ",".join(unexpected_keys[:10]))
    return info


def build_train_sampler(
    train_df: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[WeightedRandomSampler | None, bool, dict[str, Any] | None]:
    training_cfg = config.get("training", {}) or {}
    weight_col = training_cfg.get("sample_weight_col")
    if not weight_col:
        return None, True, None
    weight_col = str(weight_col)
    if weight_col not in train_df.columns:
        raise ValueError(f"training.sample_weight_col={weight_col!r} is missing from the training frame.")
    weights = train_df[weight_col].to_numpy(dtype=float)
    if len(weights) == 0:
        raise ValueError("Weighted sampler requires at least one training row.")
    if not np.isfinite(weights).all() or np.any(weights <= 0.0):
        raise ValueError(f"Sample weights in {weight_col!r} must be finite and strictly positive.")
    epoch_multiplier = float(training_cfg.get("weighted_sampler_epoch_multiplier", 1.0))
    if not np.isfinite(epoch_multiplier) or epoch_multiplier <= 0.0:
        raise ValueError("training.weighted_sampler_epoch_multiplier must be a finite positive value.")
    num_samples = max(1, int(round(len(weights) * epoch_multiplier)))
    sampler = WeightedRandomSampler(
        weights=torch.as_tensor(weights, dtype=torch.double),
        num_samples=num_samples,
        replacement=True,
    )
    stats = {
        "sample_weight_col": weight_col,
        "sample_weight_min": float(np.min(weights)),
        "sample_weight_mean": float(np.mean(weights)),
        "sample_weight_max": float(np.max(weights)),
        "sample_weight_p95": float(np.quantile(weights, 0.95)),
        "weighted_sampler_num_samples": int(num_samples),
        "weighted_sampler_epoch_multiplier": float(epoch_multiplier),
    }
    return sampler, False, stats


def train_one_fold(
    config: dict[str, Any],
    config_path: Path,
    fold: int,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    exp_id = config["experiment"]["id"]
    run_dir = Path(args.run_dir) if args.run_dir else Path(config["outputs"].get("run_dir", f"outputs/runs/{exp_id}")) / f"fold{fold}"
    run_dir.mkdir(parents=True, exist_ok=True)
    log_file = Path(args.log_file) if args.log_file else Path(config["outputs"]["log_dir"]) / f"{exp_id}_fold{fold}_console_log.txt"
    if config["outputs"].get("console_log"):
        log_file = Path(str(config["outputs"]["console_log"]).format(fold=fold))
    logger = RunLogger(log_file)
    logger.section(f"{exp_id} fold {fold}")
    logger.item("command", " ".join(sys.argv))
    logger.item("config", config_path)
    logger.item("split_file", _split_file_for_fold(config, fold))
    logger.item("device", torch.cuda.get_device_name(0))

    started = time.time()
    train_df, valid_df = load_split(config, fold)
    resolved_model_metadata = resolve_model_metadata(config)
    image_size = int(resolved_model_metadata.get("image_size", config["model"]["image_size"]))
    transforms_config = transform_config(config)
    train_tf, eval_tf = build_transforms(image_size, transforms_config)
    data_root = Path(config["data"]["root"])
    batch_size = int(args.batch_size or config["training"]["batch_size"])
    accumulation_steps = int(args.grad_accum_steps or config["training"].get("grad_accum_steps", config["training"].get("accumulation_steps", 1)))
    amp = bool(config["training"].get("amp", True))
    epochs = int(args.epochs or config["training"]["epochs"])
    patience = config["training"].get("early_stopping_patience")
    patience = int(patience) if patience is not None else None
    max_valid_batches = args.max_valid_batches
    if max_valid_batches is not None and epochs > 2:
        logger.item("warning", "--max-valid-batches should only be used for short bug-check runs.")

    logger.section("Data")
    logger.item("train_rows", len(train_df))
    logger.item("valid_rows", len(valid_df))
    logger.item("batch_size", batch_size)
    logger.item("grad_accum_steps", accumulation_steps)
    logger.item("amp", amp)
    logger.item("early_stopping_patience", patience if patience is not None else "disabled")
    logger.item("transform_mean", transforms_config.get("mean", IMAGENET_MEAN))
    logger.item("transform_std", transforms_config.get("std", IMAGENET_STD))
    logger.item("transform_interpolation", transforms_config.get("interpolation", RESIZE_INTERPOLATION))

    train_dataset = build_dataset(train_df, data_root, train_tf, require_label=True, config=config)
    valid_dataset = build_dataset(valid_df, data_root, eval_tf, require_label=True, config=config)
    view_names = configured_view_names(config)
    if view_names:
        logger.item("view_count", len(view_names))
        logger.item("view_names", ",".join(view_names))

    train_sampler, train_shuffle, sampler_info = build_train_sampler(train_df, config)
    if sampler_info is not None:
        logger.section("Sampler")
        for key, value in sampler_info.items():
            logger.item(key, value)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=train_shuffle,
        sampler=train_sampler,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    logger.section("Model")
    model, deviations, model_metadata = build_model(config)
    for deviation in deviations:
        logger.item("deviation", deviation)
    for key, value in model_metadata.items():
        logger.item(f"model_{key}", value)
    init_checkpoint_info = maybe_load_initial_checkpoint(model, config, fold, logger=logger)
    model.to(device)
    ema = None
    if bool(config["training"].get("ema", False)):
        ema = ModelEma(model, decay=float(config["training"].get("ema_decay", 0.999)))
        logger.item("ema", f"enabled decay={ema.decay}")

    criterion, loss_info = build_loss(config, train_df, device=device)
    logger.section("Loss")
    for key, value in loss_info.items():
        logger.item(f"loss_{key}", value)
    trainable_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable_parameters:
        raise RuntimeError("No trainable model parameters found.")
    logger.item("trainable_parameters", sum(parameter.numel() for parameter in trainable_parameters))
    logger.item("total_parameters", sum(parameter.numel() for parameter in model.parameters()))
    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=float(config["training"]["learning_rate"]),
        weight_decay=float(config["training"]["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, epochs),
        eta_min=float(config["training"].get("min_lr", 0.0)),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    best_key: tuple[float, float] | None = None
    best_epoch = -1
    best_metrics: dict[str, Any] = {}
    best_predictions: pd.DataFrame | None = None
    all_epoch_rows: list[dict[str, Any]] = []
    no_improve_epochs = 0
    last_predictions: pd.DataFrame | None = None
    stopped_early = False
    checkpoint_dir = Path(config["outputs"]["checkpoints_dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_checkpoint = checkpoint_dir / f"{exp_id}_fold{fold}_best.pt"
    final_checkpoint = checkpoint_dir / f"{exp_id}_fold{fold}_final.pt"

    logger.section("Training")
    for epoch in range(1, epochs + 1):
        logger.info("")
        logger.info(f"-- epoch {epoch}/{epochs} --")
        train_stats = train_epoch(
            model,
            train_loader,
            optimizer,
            scaler,
            criterion,
            device,
            amp=amp,
            accumulation_steps=accumulation_steps,
            max_batches=args.max_train_batches,
            logger=logger,
            epoch=epoch,
            ema=ema,
        )
        ema_backup = ema.apply_to(model) if ema is not None else None
        predictions, valid_stats = predict(
            model,
            valid_loader,
            device,
            amp=amp,
            max_batches=max_valid_batches,
            label=f"valid epoch {epoch}",
            logger=logger,
            criterion=criterion,
        )
        if ema is not None and ema_backup is not None:
            ema.restore(model, ema_backup)
        last_predictions = predictions.copy()
        labels = valid_df.set_index("id").loc[predictions["id"], "label"].astype(int).to_numpy()
        scores = predictions["score"].to_numpy(dtype=float)
        metrics = {**metric_row(labels, scores), **valid_stats, **train_stats}
        metrics["epoch"] = epoch
        metrics["fold"] = fold
        metrics["valid_rows"] = int(len(predictions))
        metrics["lr"] = float(optimizer.param_groups[0]["lr"])
        all_epoch_rows.append(metrics)
        key = _checkpoint_sort_key(metrics)
        improved = best_key is None or key < best_key
        if improved:
            best_key = key
            best_epoch = epoch
            best_metrics = metrics.copy()
            best_predictions = predictions.copy()
            checkpoint_state = ema.state_dict(model) if ema is not None else model.state_dict()
            torch.save(
                {
                    "model_state_dict": checkpoint_state,
                    "config": config,
                    "metrics": metrics,
                    "fold": fold,
                    "epoch": epoch,
                    "model_metadata": model_metadata,
                },
                best_checkpoint,
            )
            no_improve_epochs = 0
        else:
            no_improve_epochs += 1
        logger.item("validation_loss", f"{metrics['validation_loss']:.6f}", indent=4)
        logger.item("freuid_error_score", f"{metrics['freuid_error_score']:.6f}", indent=4)
        logger.item("audet", f"{metrics['audet']:.6f}", indent=4)
        logger.item("apcer_at_1pct_bpcer", f"{metrics['apcer_at_1pct_bpcer']:.6f}", indent=4)
        logger.item("auc_secondary", f"{metrics['auc_secondary']:.6f}", indent=4)
        logger.item("checkpoint", "best updated" if improved else "no change", indent=4)
        scheduler.step()
        if patience is not None and no_improve_epochs >= patience:
            logger.item("early_stopping", f"triggered after {no_improve_epochs} non-improving epochs", indent=4)
            stopped_early = True
            break

    completed_epoch = int(all_epoch_rows[-1]["epoch"])
    final_state = ema.state_dict(model) if ema is not None else model.state_dict()
    torch.save(
        {
            "model_state_dict": final_state,
            "config": config,
            "metrics": all_epoch_rows[-1],
            "fold": fold,
            "epoch": completed_epoch,
            "model_metadata": model_metadata,
        },
        final_checkpoint,
    )
    if last_predictions is None:
        raise RuntimeError("No final predictions were produced.")
    final_predictions = last_predictions.copy()
    final_metrics = all_epoch_rows[-1].copy()
    if best_predictions is None:
        raise RuntimeError("No best checkpoint was selected.")

    outputs: dict[str, Any] = {
        "fold": fold,
        "best_epoch": best_epoch,
        "best_checkpoint": str(best_checkpoint),
        "final_checkpoint": str(final_checkpoint),
        "completed_epoch": completed_epoch,
        "stopped_early": stopped_early,
        "runtime_seconds": time.time() - started,
        "peak_gpu_memory_gb": float(torch.cuda.max_memory_allocated(device) / (1024**3)),
        "score_direction": "higher_score_means_more_fraudulent",
        "requested_model_library": model_metadata["requested_library"],
        "resolved_model_library": model_metadata["resolved_library"],
        "resolved_pretrained_source": model_metadata["pretrained_source"],
        "resolved_weights_name": model_metadata["weights_name"],
        "fallback_used": model_metadata["fallback_used"],
        "model": model_metadata,
    }
    if init_checkpoint_info is not None:
        outputs["init_checkpoint"] = init_checkpoint_info
    metrics_path = run_dir / "epoch_metrics.csv"
    pd.DataFrame(all_epoch_rows).to_csv(metrics_path, index=False)
    outputs["epoch_metrics"] = str(metrics_path)

    oof_template = config["outputs"].get("oof_predictions", f"outputs/oof/{exp_id}_fold{{fold}}_oof.csv")
    oof_path = Path(str(oof_template).format(fold=fold))
    oof_path.parent.mkdir(parents=True, exist_ok=True)
    oof = best_predictions.copy()
    oof["label"] = valid_df.set_index("id").loc[oof["id"], "label"].astype(int).to_numpy()
    oof["fold"] = fold
    oof["best_epoch"] = best_epoch
    oof.to_csv(oof_path, index=False)
    outputs["oof_predictions"] = str(oof_path)

    best_report_paths = write_detailed_validation_outputs(config, fold, best_epoch, "best", best_predictions, valid_df, best_metrics, deviations)
    final_report_paths = write_detailed_validation_outputs(config, fold, completed_epoch, "final", final_predictions, valid_df, final_metrics, deviations)
    outputs["best_report_paths"] = best_report_paths
    outputs["final_report_paths"] = final_report_paths
    outputs["best_metrics"] = best_metrics
    outputs["final_metrics"] = final_metrics

    summary_path = run_dir / "run_summary.json"
    summary_path.write_text(json.dumps(outputs, indent=2, default=str) + "\n", encoding="utf-8")
    (run_dir / "effective_config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    logger.section("Fold Summary")
    logger.item("best_epoch", best_epoch)
    logger.item("best_checkpoint", best_checkpoint)
    logger.item("epoch_metrics", metrics_path)
    logger.item("oof_predictions", oof_path)
    logger.item("best_freuid", f"{best_metrics['freuid_error_score']:.6f}")
    logger.item("best_apcer_at_1pct_bpcer", f"{best_metrics['apcer_at_1pct_bpcer']:.6f}")
    logger.item("runtime_seconds", f"{outputs['runtime_seconds']:.2f}")
    logger.item("peak_gpu_memory_gb", f"{outputs['peak_gpu_memory_gb']:.3f}")
    logger.close()
    return outputs


def train_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train FREUID experiments with per-epoch validation and fold-aware outputs.")
    parser.add_argument("--config", default="configs/sanity_convnext_tiny_384.yaml")
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--force", action="store_true", help="Run even if training.enabled is false in the config.")
    fold_group = parser.add_mutually_exclusive_group()
    fold_group.add_argument("--fold", type=int, nargs="+", default=None, metavar="FOLD", help="Train one or more explicit folds, e.g. --fold 0 or --fold 1 2 3 4.")
    fold_group.add_argument("--all-folds", action="store_true")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum-steps", type=int, default=None)
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-valid-batches", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--log-file", default=None)
    args = parser.parse_args(argv)

    config_path = Path(args.config)
    config = load_yaml(config_path)
    if not config.get("training", {}).get("enabled", False) and not args.force:
        raise RuntimeError("training.enabled is false; pass --force only for intentional sanity/plumbing runs.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for training.")
    set_seed(int(config["experiment"].get("seed", 42)))
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(device)

    folds = resolve_training_folds(config, args.fold, args.all_folds)
    summaries = [train_one_fold(config, config_path, int(fold), args, device) for fold in folds]

    exp_id = config["experiment"]["id"]
    aggregate_dir = Path(config["outputs"].get("run_dir", f"outputs/runs/{exp_id}"))
    aggregate_dir.mkdir(parents=True, exist_ok=True)
    (aggregate_dir / "training_summary.json").write_text(json.dumps(summaries, indent=2, default=str) + "\n", encoding="utf-8")

    oof_outputs = [summary.get("oof_predictions") for summary in summaries if summary.get("oof_predictions")]
    if oof_outputs and config["outputs"].get("combined_oof_predictions"):
        combined_oof_path = Path(config["outputs"]["combined_oof_predictions"])
        combined_oof_path.parent.mkdir(parents=True, exist_ok=True)
        combined_oof = pd.concat([pd.read_csv(path) for path in oof_outputs], ignore_index=True)
        combined_oof.to_csv(combined_oof_path, index=False)

        metrics = asdict(score_metrics(combined_oof["label"].to_numpy(), combined_oof["score"].to_numpy()))
        metrics["auc_secondary"] = binary_auc(combined_oof["label"].to_numpy(), combined_oof["score"].to_numpy())
        aggregate_metrics_path = aggregate_dir / "aggregate_oof_metrics.csv"
        pd.DataFrame([metrics]).to_csv(aggregate_metrics_path, index=False)

        validation_report = config["outputs"].get("validation_report")
        if validation_report:
            report_path = Path(validation_report)
            report_path.parent.mkdir(parents=True, exist_ok=True)
            lines = [
                f"# {exp_id} Validation Summary",
                "",
                f"- Combined OOF predictions: `{combined_oof_path}`",
                f"- Aggregate metrics: `{aggregate_metrics_path}`",
                f"- Rows: {len(combined_oof)}",
                f"- AuDET: {metrics['audet']:.6f}",
                f"- APCER @ 1% BPCER: {metrics['apcer_at_1pct_bpcer']:.6f}",
                f"- FREUID error score: {metrics['freuid_error_score']:.6f}",
                f"- AUC secondary: {metrics['auc_secondary']:.6f}",
                "",
                "Lower FREUID error score is better. Scores use higher = more fraudulent.",
            ]
            report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_checkpoint_model(config: dict[str, Any], checkpoint_path: Path, device: torch.device) -> tuple[nn.Module, list[str]]:
    model, deviations, _model_metadata = build_model(config)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, deviations


def validate_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate a FREUID checkpoint on the configured validation split.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--max-valid-batches", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--log-file", default=None)
    args = parser.parse_args(argv)

    config = load_yaml(Path(args.config))
    run_dir = Path(args.run_dir) if args.run_dir else Path(config["outputs"].get("run_dir", f"outputs/runs/{config['experiment']['id']}")) / f"fold{args.fold}_validate"
    log_file = Path(args.log_file) if args.log_file else Path(config["outputs"]["log_dir"]) / f"{config['experiment']['id']}_fold{args.fold}_validate_log.txt"
    logger = RunLogger(log_file)
    logger.section("validate")
    logger.item("command", " ".join(sys.argv))
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for validation.")
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(device)
    train_df, valid_df = load_split(config, args.fold)
    _, eval_tf = build_transforms(int(config["model"]["image_size"]), transform_config(config))
    loader = DataLoader(
        build_dataset(valid_df, Path(config["data"]["root"]), eval_tf, require_label=True, config=config),
        batch_size=int(config["training"]["batch_size"]),
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    model, deviations = load_checkpoint_model(config, Path(args.checkpoint), device)
    criterion, loss_info = build_loss(config, train_df, device=device)
    logger.section("Loss")
    for key, value in loss_info.items():
        logger.item(f"loss_{key}", value)
    predictions, valid_stats = predict(model, loader, device, amp=bool(config["training"].get("amp", True)), max_batches=args.max_valid_batches, label="valid", logger=logger, criterion=criterion)
    labels = valid_df.set_index("id").loc[predictions["id"], "label"].astype(int).to_numpy()
    metrics = {**metric_row(labels, predictions["score"].to_numpy(dtype=float)), **valid_stats, "valid_rows": len(predictions)}
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "validate_metrics.csv"
    pd.DataFrame([metrics]).to_csv(metrics_path, index=False)
    report_paths = write_detailed_validation_outputs(config, args.fold, int(metrics.get("epoch", -1)), "manual", predictions, valid_df, metrics, deviations)
    logger.item("validation_metrics", metrics_path)
    logger.item("validation_report", report_paths["validation_report"])
    logger.close()


def infer_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run inference for available FREUID local test IDs.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--checkpoints", nargs="+", default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--save-fold-columns", action="store_true", help="Keep per-checkpoint score columns in addition to the averaged score.")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--log-file", default=None)
    args = parser.parse_args(argv)

    config = load_yaml(Path(args.config))
    predictions_dir = Path(config["outputs"]["predictions_dir"])
    output_path = Path(args.output) if args.output else predictions_dir / "public_test_predictions.csv"
    log_file = Path(args.log_file) if args.log_file else Path(config["outputs"]["log_dir"]) / f"{config['experiment']['id']}_infer_log.txt"
    logger = RunLogger(log_file)
    logger.section("infer")
    logger.item("command", " ".join(sys.argv))
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for inference.")
    device = torch.device(args.device)
    logger.item("device", device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    _, eval_tf = build_transforms(int(config["model"]["image_size"]), transform_config(config))
    resolution = pd.read_csv("reports/test_id_resolution.csv", dtype={"id": str, "status": str, "image_path": str, "resolved_path": str})
    public_df = resolution[resolution["status"] == "available_local_test"][["id", "image_path"]].copy()
    batch_size = int(args.batch_size or config["training"]["batch_size"])
    loader = DataLoader(
        build_dataset(public_df, Path(config["data"]["root"]), eval_tf, require_label=False, config=config),
        batch_size=batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    checkpoint_paths = [Path(path) for path in (args.checkpoints or [])]
    if args.checkpoint:
        checkpoint_paths.append(Path(args.checkpoint))
    if not checkpoint_paths:
        raise ValueError("Pass --checkpoint for one model or --checkpoints for fold-averaged inference.")

    fold_predictions: list[pd.DataFrame] = []
    for index, checkpoint_path in enumerate(checkpoint_paths, start=1):
        logger.item("checkpoint", checkpoint_path)
        model, _ = load_checkpoint_model(config, checkpoint_path, device)
        predictions, _ = predict(
            model,
            loader,
            device,
            amp=bool(config["training"].get("amp", True)) and device.type == "cuda",
            label=f"public ckpt {index}/{len(checkpoint_paths)}",
            logger=logger,
        )
        fold_predictions.append(predictions[["id", "score"]].rename(columns={"score": f"score_{index}"}))
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    predictions = fold_predictions[0]
    for fold_df in fold_predictions[1:]:
        predictions = predictions.merge(fold_df, on="id", how="inner", validate="one_to_one")
    score_cols = [column for column in predictions.columns if column.startswith("score_")]
    predictions["score"] = predictions[score_cols].mean(axis=1)
    output_cols = ["id", *score_cols, "score"] if args.save_fold_columns else ["id", "score"]
    predictions = predictions[output_cols]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output_path, index=False)
    logger.item("local_test_predictions", output_path)
    logger.item("available_local_test_ids", len(predictions))
    if device.type == "cuda":
        logger.item("peak_gpu_memory_gb", f"{float(torch.cuda.max_memory_allocated(device) / (1024**3)):.3f}")
    logger.close()


def submit_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Create a FREUID submission CSV from local test predictions.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--output", default=None)
    parser.add_argument("--log-file", default=None)
    args = parser.parse_args(argv)

    config = load_yaml(Path(args.config))
    output_path = Path(args.output) if args.output else Path(config["outputs"]["submission_path"])
    log_file = Path(args.log_file) if args.log_file else Path(config["outputs"]["log_dir"]) / f"{config['experiment']['id']}_submit_log.txt"
    logger = RunLogger(log_file)
    logger.section("submit")
    logger.item("command", " ".join(sys.argv))
    predictions = pd.read_csv(args.predictions)
    score_col = "score" if "score" in predictions.columns else "label" if "label" in predictions.columns else None
    if score_col is None or "id" not in predictions.columns:
        raise ValueError("Predictions CSV must include id and score or label columns.")
    predictions = predictions[["id", score_col]].rename(columns={score_col: "score"})
    stats = build_submission(Path(config["data"]["sample_submission"]), Path("reports/test_id_resolution.csv"), predictions, output_path)
    logger.item("warning", PLACEHOLDER_WARNING)
    logger.item("submission", output_path)
    logger.item("submission_rows", stats["rows"])
    logger.item("available_local_test_ids", stats["available_local_test_ids"])
    logger.item("unavailable_test_placeholder_ids", stats["unavailable_test_placeholder_ids"])
    logger.close()


if __name__ == "__main__":
    train_main()
