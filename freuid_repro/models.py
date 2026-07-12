"""Frozen EfficientNetV2-S construction and strict checkpoint loading."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torchvision import models

from .constants import FEATURE_DIM


def resolve_device(requested: str | torch.device | None = None) -> torch.device:
    if requested is None or str(requested).lower() == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    if device.type not in {"cpu", "cuda"}:
        raise ValueError(f"Unsupported inference device: {device}")
    return device


def build_model() -> nn.Module:
    model = models.efficientnet_v2_s(weights=None)
    if int(model.classifier[1].in_features) != FEATURE_DIM:
        raise RuntimeError(
            "Unexpected EfficientNetV2-S classifier width: "
            f"{model.classifier[1].in_features} (expected {FEATURE_DIM})."
        )
    model.classifier[1] = nn.Linear(FEATURE_DIM, 1)
    return model


def load_checkpoint_model(
    checkpoint_path: str | Path, device: str | torch.device
) -> nn.Module:
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"Required checkpoint is missing: {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError(f"Checkpoint lacks required 'model_state_dict': {path}")
    state_dict = checkpoint["model_state_dict"]
    if not isinstance(state_dict, dict):
        raise ValueError(f"Checkpoint 'model_state_dict' is not a mapping: {path}")
    model = build_model()
    model.load_state_dict(state_dict, strict=True)
    model.to(torch.device(device))
    model.eval()
    return model
