"""Final EfficientNet feature-map capture for the frozen PatchCore branch."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .constants import FEATURE_DIM, PATCH_GRID_SIZE, PATCHES_PER_IMAGE


def patch_features_from_map(feature_map: torch.Tensor) -> torch.Tensor:
    if feature_map.ndim != 4 or int(feature_map.shape[1]) != FEATURE_DIM:
        raise ValueError(
            f"Expected final feature map [B, {FEATURE_DIM}, H, W], "
            f"got {tuple(feature_map.shape)}."
        )
    pooled = F.adaptive_avg_pool2d(feature_map, (PATCH_GRID_SIZE, PATCH_GRID_SIZE))
    patches = pooled.flatten(2).transpose(1, 2)
    patches = F.normalize(patches, p=2, dim=-1, eps=1e-12)
    if tuple(patches.shape[1:]) != (PATCHES_PER_IMAGE, FEATURE_DIM):
        raise RuntimeError(f"Unexpected patch feature shape: {tuple(patches.shape)}")
    return patches


def forward_with_patch_features(
    model: nn.Module, images: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    if not hasattr(model, "features"):
        raise TypeError("Patch extraction requires an EfficientNet model.features module.")
    captured: list[torch.Tensor] = []

    def hook(_module: nn.Module, _inputs: tuple[object, ...], output: torch.Tensor) -> None:
        captured.append(output)

    handle = model.features.register_forward_hook(hook)
    try:
        logits = model(images)
    finally:
        handle.remove()
    if len(captured) != 1:
        raise RuntimeError(f"Expected exactly one final feature-map hook call, got {len(captured)}.")
    return logits, patch_features_from_map(captured[0])
