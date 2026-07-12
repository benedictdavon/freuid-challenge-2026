from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from freuid.embeddings.e005d_embeddings import (
    default_e005d_checkpoint_path,
    default_e005d_config_path,
    load_e005d_fold_config,
    split_frame,
)
from freuid.pipeline import RunLogger, build_dataset, build_model, build_transforms, transform_config


EXPERIMENT_LABEL = "E024A_vanilla_patchcore_e005d_features"
FEATURE_HOOK = "torchvision EfficientNetV2-S: model.features output before avgpool"
VISUAL_STAT_NAMES = (
    "edge_density",
    "horizontal_edge_density",
    "vertical_edge_density",
    "entropy",
    "brightness_mean",
    "brightness_std",
    "saturation_mean",
    "saturation_std",
    "local_contrast",
    "dark_pixel_ratio",
    "high_frequency_magnitude",
)


def feature_hook_location(feature_layer: int | None = None) -> str:
    if feature_layer is None:
        return FEATURE_HOOK
    return f"torchvision EfficientNetV2-S: model.features[0:{int(feature_layer) + 1}] output before avgpool"


class E005dSpatialFeatureExtractor(nn.Module):
    """Expose the frozen E005d EfficientNetV2-S spatial feature map."""

    hook_location = FEATURE_HOOK

    def __init__(self, model: nn.Module, spatial_size: int | None = 8, normalize: bool = True, feature_layer: int | None = None) -> None:
        super().__init__()
        if not hasattr(model, "features"):
            raise TypeError("E005d spatial feature extraction expects a model with a .features module.")
        self.model = model
        self.spatial_size = spatial_size
        self.normalize = normalize
        self.feature_layer = feature_layer
        self.hook_location = feature_hook_location(feature_layer)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        if self.feature_layer is None:
            feature_map = self.model.features(image)
        else:
            feature_map = image
            layers = list(self.model.features)
            if int(self.feature_layer) < 0 or int(self.feature_layer) >= len(layers):
                raise ValueError(f"feature_layer must be in [0, {len(layers) - 1}], got {self.feature_layer}.")
            for layer_index in range(int(self.feature_layer) + 1):
                feature_map = layers[layer_index](feature_map)
        if self.spatial_size is not None:
            feature_map = F.adaptive_avg_pool2d(feature_map, (int(self.spatial_size), int(self.spatial_size)))
        patches = feature_map.flatten(2).transpose(1, 2)
        if self.normalize:
            patches = F.normalize(patches, p=2, dim=-1, eps=1e-12)
        return patches


def default_patch_feature_path(fold: int, split: str, sample_name: str | None = None) -> Path:
    suffix = f"_{sample_name}" if sample_name else ""
    return Path("outputs") / "anomaly" / EXPERIMENT_LABEL / f"fold{fold}_{split}{suffix}_patch_features.npz"


def _load_checkpoint_model(config: dict[str, Any], checkpoint_path: Path, device: torch.device) -> nn.Module:
    model, _deviations, _metadata = build_model(config)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model


def _select_patch_indices(total_patches: int, max_patches: int | None, *, seed: int, row_index: int) -> np.ndarray:
    if max_patches is None or total_patches <= int(max_patches):
        return np.arange(total_patches, dtype=np.int64)
    rng = np.random.default_rng(int(seed) + int(row_index) * 1009)
    return np.sort(rng.choice(total_patches, size=int(max_patches), replace=False)).astype(np.int64)


def _stats_config(config: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
    augmentations = transform_config(config)
    mean = augmentations.get("mean") or (0.485, 0.456, 0.406)
    std = augmentations.get("std") or (0.229, 0.224, 0.225)
    mean_t = torch.tensor([float(value) for value in mean], dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor([float(value) for value in std], dtype=torch.float32).view(1, 3, 1, 1)
    return mean_t, std_t


def _box_blur(gray: torch.Tensor) -> torch.Tensor:
    return F.avg_pool2d(gray, kernel_size=5, stride=1, padding=2)


def compute_patch_visual_stats(
    images: torch.Tensor,
    *,
    spatial_size: int,
    mean: torch.Tensor,
    std: torch.Tensor,
) -> torch.Tensor:
    if images.ndim != 4 or images.shape[1] != 3:
        raise ValueError(f"Expected normalized RGB tensor [B, 3, H, W], got {tuple(images.shape)}")
    mean = mean.to(device=images.device, dtype=images.dtype)
    std = std.to(device=images.device, dtype=images.dtype)
    rgb = torch.clamp(images * std + mean, 0.0, 1.0)
    gray = (0.299 * rgb[:, 0:1] + 0.587 * rgb[:, 1:2] + 0.114 * rgb[:, 2:3]).clamp(0.0, 1.0)
    max_rgb = rgb.max(dim=1, keepdim=True).values
    min_rgb = rgb.min(dim=1, keepdim=True).values
    saturation = (max_rgb - min_rgb) / torch.clamp(max_rgb, min=1e-6)

    sobel_x = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=images.device, dtype=images.dtype).view(1, 1, 3, 3)
    sobel_y = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], device=images.device, dtype=images.dtype).view(1, 1, 3, 3)
    gx = F.conv2d(gray, sobel_x, padding=1).abs()
    gy = F.conv2d(gray, sobel_y, padding=1).abs()
    edge = torch.sqrt(gx.square() + gy.square())
    edge_density = (edge > 0.20).to(dtype=images.dtype)
    horizontal_edge_density = (gy > 0.15).to(dtype=images.dtype)
    vertical_edge_density = (gx > 0.15).to(dtype=images.dtype)

    local_mean = F.adaptive_avg_pool2d(gray, (int(spatial_size), int(spatial_size)))
    local_mean_sq = F.adaptive_avg_pool2d(gray.square(), (int(spatial_size), int(spatial_size)))
    brightness_std = torch.sqrt(torch.clamp(local_mean_sq - local_mean.square(), min=0.0))
    sat_mean = F.adaptive_avg_pool2d(saturation, (int(spatial_size), int(spatial_size)))
    sat_mean_sq = F.adaptive_avg_pool2d(saturation.square(), (int(spatial_size), int(spatial_size)))
    saturation_std = torch.sqrt(torch.clamp(sat_mean_sq - sat_mean.square(), min=0.0))
    blurred = _box_blur(gray)
    high_frequency = (gray - blurred).abs()
    high_frequency_magnitude = F.adaptive_avg_pool2d(high_frequency, (int(spatial_size), int(spatial_size)))
    local_contrast = brightness_std
    dark_ratio = F.adaptive_avg_pool2d((gray < 0.22).to(dtype=images.dtype), (int(spatial_size), int(spatial_size)))
    edge_mean = F.adaptive_avg_pool2d(edge_density, (int(spatial_size), int(spatial_size)))
    horizontal_mean = F.adaptive_avg_pool2d(horizontal_edge_density, (int(spatial_size), int(spatial_size)))
    vertical_mean = F.adaptive_avg_pool2d(vertical_edge_density, (int(spatial_size), int(spatial_size)))

    bins = []
    for low, high in ((0.0, 0.125), (0.125, 0.25), (0.25, 0.375), (0.375, 0.5), (0.5, 0.625), (0.625, 0.75), (0.75, 0.875), (0.875, 1.01)):
        bins.append(F.adaptive_avg_pool2d(((gray >= low) & (gray < high)).to(dtype=images.dtype), (int(spatial_size), int(spatial_size))))
    probs = torch.stack(bins, dim=0).clamp_min(1e-8)
    entropy = -(probs * torch.log2(probs)).sum(dim=0) / 3.0

    stats = torch.cat(
        [
            edge_mean,
            horizontal_mean,
            vertical_mean,
            entropy,
            local_mean,
            brightness_std,
            sat_mean,
            saturation_std,
            local_contrast,
            dark_ratio,
            high_frequency_magnitude,
        ],
        dim=1,
    )
    return stats.flatten(2).transpose(1, 2)


@torch.no_grad()
def extract_patch_features_for_frame(
    *,
    config: dict[str, Any],
    checkpoint_path: Path,
    frame: pd.DataFrame,
    fold: int,
    split: str,
    output_path: Path,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    logger: RunLogger,
    spatial_size: int | None = 8,
    max_patches_per_image: int | None = 64,
    seed: int = 42,
    amp: bool = True,
    include_visual_stats: bool = False,
    feature_layer: int | None = None,
) -> dict[str, Any]:
    _, eval_tf = build_transforms(int(config["model"]["image_size"]), transform_config(config))
    loader = DataLoader(
        build_dataset(frame, Path(config["data"]["root"]), eval_tf, require_label="label" in frame.columns, config=config),
        batch_size=int(batch_size),
        shuffle=False,
        num_workers=int(num_workers),
        pin_memory=device.type == "cuda",
    )
    model = _load_checkpoint_model(config, checkpoint_path, device)
    extractor = E005dSpatialFeatureExtractor(model, spatial_size=spatial_size, normalize=True, feature_layer=feature_layer).to(device).eval()
    stats_mean, stats_std = _stats_config(config)

    ids: list[str] = []
    feature_rows: list[np.ndarray] = []
    visual_stat_rows: list[np.ndarray] = []
    grid_rows: list[tuple[int, int]] = []
    patch_index_rows: list[np.ndarray] = []
    started = time.time()
    rows_seen = 0
    for step, batch in enumerate(loader, start=1):
        images = batch["image"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=amp and device.type == "cuda"):
            batch_patches = extractor(images)
        if include_visual_stats:
            if spatial_size is None:
                raise ValueError("Visual patch statistics require a fixed spatial_size.")
            batch_visual_stats = compute_patch_visual_stats(images.float(), spatial_size=int(spatial_size), mean=stats_mean, std=stats_std)
            visual_stats_np = batch_visual_stats.detach().float().cpu().numpy()
        else:
            visual_stats_np = None
        patches_np = batch_patches.detach().float().cpu().numpy()
        total_patches = patches_np.shape[1]
        side = int(round(total_patches**0.5))
        grid_shape = (side, side) if side * side == total_patches else (1, total_patches)
        for local_index in range(patches_np.shape[0]):
            selected = _select_patch_indices(
                total_patches,
                max_patches_per_image,
                seed=seed,
                row_index=rows_seen + local_index,
            )
            feature_rows.append(patches_np[local_index, selected, :].astype(np.float32, copy=False))
            if visual_stats_np is not None:
                visual_stat_rows.append(visual_stats_np[local_index, selected, :].astype(np.float32, copy=False))
            grid_rows.append(grid_shape)
            patch_index_rows.append(selected)
        ids.extend(str(value) for value in batch["id"])
        rows_seen += patches_np.shape[0]
        if step == 1 or step == len(loader) or step % 25 == 0:
            logger.info(f"{split} fold {fold}: batch {step}/{len(loader)}, rows={rows_seen}")

    if not feature_rows:
        raise ValueError("No patch features were extracted.")
    patch_counts = {row.shape[0] for row in feature_rows}
    if len(patch_counts) != 1:
        raise ValueError(f"Patch feature cache requires a fixed patch count per image; got {sorted(patch_counts)}.")
    patch_features = np.stack(feature_rows, axis=0).astype(np.float32)
    patch_visual_stats = np.stack(visual_stat_rows, axis=0).astype(np.float32) if visual_stat_rows else None
    patch_indices = np.stack(patch_index_rows, axis=0).astype(np.int16)
    indexed = frame.reset_index(drop=True).set_index("id")
    labels = indexed.loc[ids, "label"].astype(int).to_numpy(dtype=np.int16) if "label" in frame.columns else np.full(len(ids), -1, dtype=np.int16)
    row_index = indexed.loc[ids, "row_index"].astype(int).to_numpy(dtype=np.int64) if "row_index" in frame.columns else np.arange(len(ids), dtype=np.int64)
    image_paths = indexed.loc[ids, "image_path"].astype(str).to_numpy(dtype=str) if "image_path" in frame.columns else np.array([""] * len(ids), dtype=str)
    type_values = indexed.loc[ids, "type"].astype(str).to_numpy(dtype=str) if "type" in frame.columns else np.array(["unknown"] * len(ids), dtype=str)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "ids": np.asarray(ids),
        "labels": labels,
        "fold": np.full(len(ids), int(fold), dtype=np.int16),
        "row_index": row_index,
        "patch_features": patch_features,
        "patch_grid_shape": np.asarray(grid_rows, dtype=np.int16),
        "patch_indices": patch_indices,
        "image_paths": image_paths,
        "type_or_group": type_values,
        "hook_location": np.asarray([extractor.hook_location]),
        "checkpoint_path": np.asarray([str(checkpoint_path)]),
        "feature_layer": np.asarray([-1 if feature_layer is None else int(feature_layer)], dtype=np.int16),
        "spatial_size": np.asarray([-1 if spatial_size is None else int(spatial_size)], dtype=np.int16),
        "max_patches_per_image": np.asarray([-1 if max_patches_per_image is None else int(max_patches_per_image)], dtype=np.int16),
    }
    if patch_visual_stats is not None:
        payload["patch_visual_stats"] = patch_visual_stats
        payload["patch_visual_stat_names"] = np.asarray(VISUAL_STAT_NAMES)
    np.savez(output_path, **payload)
    seconds = time.time() - started
    return {
        "rows": int(len(ids)),
        "patches_per_image": int(patch_features.shape[1]),
        "feature_dim": int(patch_features.shape[2]),
        "patch_grid_shape": list(map(int, grid_rows[0])),
        "visual_stats": bool(patch_visual_stats is not None),
        "seconds": float(seconds),
        "output_path": str(output_path),
        "hook_location": extractor.hook_location,
        "feature_layer": None if feature_layer is None else int(feature_layer),
    }


def load_patch_feature_cache(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def load_fold_frame(fold: int, split: str, max_rows: int | None = None) -> tuple[dict[str, Any], pd.DataFrame, Path, Path]:
    config_path = default_e005d_config_path(fold)
    checkpoint_path = default_e005d_checkpoint_path(fold)
    config = load_e005d_fold_config(fold, config_path)
    frame = split_frame(config, fold, split)
    if max_rows is not None:
        frame = frame.head(int(max_rows)).copy()
    return config, frame, config_path, checkpoint_path
