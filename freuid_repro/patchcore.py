"""Frozen text/code position-grid PatchCore scoring."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .constants import (
    CATEGORY_TO_INDEX,
    FEATURE_DIM,
    PATCH_GRID_SIZE,
    PATCHES_PER_IMAGE,
    RUNTIME_CATEGORIES,
    TOP_PATCH_FRACTION,
)


@dataclass(slots=True)
class TextCodeMemory:
    text_like: torch.Tensor
    code_like: torch.Tensor
    metadata: dict[str, Any]


def position_grid_v1_categories(
    grid_size: int = PATCH_GRID_SIZE, border_margin: float = 0.15
) -> np.ndarray:
    if grid_size <= 0:
        raise ValueError("grid_size must be positive.")
    indices = np.arange(grid_size * grid_size, dtype=np.int64)
    rows = indices // grid_size
    cols = indices % grid_size
    x = (cols.astype(float) + 0.5) / float(grid_size)
    y = (rows.astype(float) + 0.5) / float(grid_size)
    border = (
        (x <= border_margin)
        | (x >= 1.0 - border_margin)
        | (y <= border_margin)
        | (y >= 1.0 - border_margin)
    )
    code_zone = (y >= 0.75) & (x >= 0.35) & ~border
    symbol_zone = (y < 0.35) & (x >= 0.35) & (x <= 0.65) & ~border
    photo_zone = (y >= 0.25) & (y < 0.65) & (x < 0.50) & ~border
    text_zone = (y < 0.65) & ~border & ~photo_zone & ~symbol_zone
    background_zone = (y >= 0.50) & ~border

    categories = np.full(indices.shape, CATEGORY_TO_INDEX["other"], dtype=np.int16)
    categories[background_zone] = CATEGORY_TO_INDEX["background_texture"]
    categories[text_zone] = CATEGORY_TO_INDEX["text_like"]
    categories[photo_zone] = CATEGORY_TO_INDEX["photo_like"]
    categories[symbol_zone] = CATEGORY_TO_INDEX["symbol_like"]
    categories[code_zone] = CATEGORY_TO_INDEX["code_like"]
    categories[border] = CATEGORY_TO_INDEX["border_corner"]
    return categories


def _validated_memory_tensor(value: object, name: str, device: torch.device) -> torch.Tensor:
    if not isinstance(value, torch.Tensor):
        raise ValueError(f"Memory category {name!r} is not a tensor.")
    if value.ndim != 2 or int(value.shape[0]) == 0 or int(value.shape[1]) != FEATURE_DIM:
        raise ValueError(
            f"Memory category {name!r} must be non-empty [N, {FEATURE_DIM}], "
            f"got {tuple(value.shape)}."
        )
    if value.dtype != torch.float32:
        raise ValueError(f"Memory category {name!r} must be float32, got {value.dtype}.")
    tensor = value.contiguous().to(device=device, dtype=torch.float32)
    if not bool(torch.isfinite(tensor).all()):
        raise ValueError(f"Memory category {name!r} contains non-finite values.")
    return F.normalize(tensor, p=2, dim=1, eps=1e-12)


def load_text_code_memory(
    path: str | Path, *, fold: int, device: str | torch.device
) -> TextCodeMemory:
    memory_path = Path(path)
    if not memory_path.is_file():
        raise FileNotFoundError(f"Required text/code memory is missing: {memory_path}")
    payload = torch.load(memory_path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or not isinstance(payload.get("category_memory"), dict):
        raise ValueError(f"Invalid text/code memory payload: {memory_path}")
    metadata = payload.get("metadata")
    if not isinstance(metadata, dict):
        raise ValueError(f"Text/code memory lacks metadata: {memory_path}")
    if metadata.get("category_assignment") != "position_grid_v1":
        raise ValueError(
            f"Memory category assignment must be 'position_grid_v1': {memory_path}"
        )
    if int(metadata.get("feature_dim", -1)) != FEATURE_DIM:
        raise ValueError(f"Memory feature dimension is not {FEATURE_DIM}: {memory_path}")
    if "fold" in metadata and int(metadata["fold"]) != int(fold):
        raise ValueError(
            f"Memory fold mismatch: expected {fold}, metadata has {metadata['fold']}."
        )
    category_memory = payload["category_memory"]
    missing = set(RUNTIME_CATEGORIES) - set(category_memory)
    extra = set(category_memory) - set(RUNTIME_CATEGORIES)
    if missing or extra:
        raise ValueError(
            f"Minimized memory categories mismatch; missing={sorted(missing)}, extra={sorted(extra)}."
        )
    resolved = torch.device(device)
    return TextCodeMemory(
        text_like=_validated_memory_tensor(category_memory["text_like"], "text_like", resolved),
        code_like=_validated_memory_tensor(category_memory["code_like"], "code_like", resolved),
        metadata=dict(metadata),
    )


def _nearest_cosine(patches: torch.Tensor, memory: torch.Tensor) -> np.ndarray:
    query = F.normalize(patches.to(dtype=torch.float32), p=2, dim=1, eps=1e-12)
    distances = 1.0 - torch.max(query @ memory.T, dim=1).values
    return distances.detach().to(device="cpu", dtype=torch.float32).numpy()


def top_fraction_mean(
    distances: np.ndarray, fraction: float = TOP_PATCH_FRACTION
) -> float:
    values = np.asarray(distances, dtype=np.float32)
    if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
        raise ValueError("Patch distances must be a finite non-empty vector.")
    count = max(1, int(np.ceil(values.size * fraction)))
    top = np.partition(values, values.size - count)[values.size - count :]
    return float(np.mean(top))


def score_text_code_batch(
    patch_features: torch.Tensor, memory: TextCodeMemory
) -> np.ndarray:
    if patch_features.ndim != 3 or tuple(patch_features.shape[1:]) != (
        PATCHES_PER_IMAGE,
        FEATURE_DIM,
    ):
        raise ValueError(
            f"Expected patch features [B, {PATCHES_PER_IMAGE}, {FEATURE_DIM}], "
            f"got {tuple(patch_features.shape)}."
        )
    categories = position_grid_v1_categories()
    text_mask = torch.as_tensor(
        categories == CATEGORY_TO_INDEX["text_like"],
        dtype=torch.bool,
        device=patch_features.device,
    )
    code_mask = torch.as_tensor(
        categories == CATEGORY_TO_INDEX["code_like"],
        dtype=torch.bool,
        device=patch_features.device,
    )
    if not bool(text_mask.any()) or not bool(code_mask.any()):
        raise RuntimeError("position_grid_v1 produced an empty runtime category.")
    scores = np.empty(int(patch_features.shape[0]), dtype=np.float32)
    for image_index in range(int(patch_features.shape[0])):
        patches = patch_features[image_index]
        text = top_fraction_mean(_nearest_cosine(patches[text_mask], memory.text_like))
        code = top_fraction_mean(_nearest_cosine(patches[code_mask], memory.code_like))
        scores[image_index] = max(text, code)
    if not np.isfinite(scores).all():
        raise ValueError("Text/code PatchCore produced non-finite scores.")
    return scores
