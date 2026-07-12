from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from freuid.anomaly.patchcore_categories import CATEGORY_NAMES, assign_patch_categories
from freuid.anomaly.patchcore_memory import assert_no_id_overlap


def _sample_rows(total: int, limit: int, rng: np.random.Generator) -> np.ndarray:
    if total <= int(limit):
        return np.arange(total, dtype=np.int64)
    return np.sort(rng.choice(total, size=int(limit), replace=False)).astype(np.int64)


def build_category_memory_bank(
    *,
    train_cache: dict[str, np.ndarray],
    validation_ids: np.ndarray | None = None,
    max_memory_patches: int = 100000,
    max_memory_patches_per_category: int = 30000,
    seed: int = 42,
) -> dict[str, Any]:
    ids = np.asarray(train_cache["ids"]).astype(str)
    labels = np.asarray(train_cache["labels"]).astype(int)
    features = np.asarray(train_cache["patch_features"], dtype=np.float32)
    patch_indices = np.asarray(train_cache["patch_indices"], dtype=np.int64)
    patch_grid_shape = np.asarray(train_cache["patch_grid_shape"], dtype=np.int64)
    patch_visual_stats = np.asarray(train_cache["patch_visual_stats"], dtype=np.float32) if "patch_visual_stats" in train_cache else None
    if features.ndim != 3:
        raise ValueError(f"patch_features must be [images, patches, dim], got {features.shape}.")
    if patch_indices.shape != features.shape[:2]:
        raise ValueError(f"patch_indices shape {patch_indices.shape} does not match features {features.shape[:2]}.")
    genuine_mask = labels == 0
    if not genuine_mask.any():
        raise ValueError("Category PatchCore memory requires at least one genuine train image.")
    if validation_ids is not None:
        assert_no_id_overlap(ids[genuine_mask], validation_ids)

    rng = np.random.default_rng(int(seed))
    if genuine_mask.all():
        genuine_features = features
        genuine_patch_indices = patch_indices
        genuine_patch_grid_shape = patch_grid_shape
        genuine_visual_stats = patch_visual_stats
    else:
        genuine_features = features[genuine_mask]
        genuine_patch_indices = patch_indices[genuine_mask]
        genuine_patch_grid_shape = patch_grid_shape[genuine_mask]
        genuine_visual_stats = patch_visual_stats[genuine_mask] if patch_visual_stats is not None else None
    genuine_categories = assign_patch_categories(
        genuine_patch_indices,
        genuine_patch_grid_shape,
        patch_visual_stats=genuine_visual_stats,
    )
    flat_features = genuine_features.reshape(-1, genuine_features.shape[-1])
    flat_categories = genuine_categories.reshape(-1)

    global_take = _sample_rows(len(flat_features), int(max_memory_patches), rng)
    global_memory = flat_features[global_take].astype(np.float32, copy=False)

    non_empty_categories = [index for index in range(len(CATEGORY_NAMES)) if np.any(flat_categories == index)]
    equal_budget = max(1, int(max_memory_patches) // max(1, len(non_empty_categories)))
    category_budget = min(int(max_memory_patches_per_category), equal_budget)
    category_memory: dict[str, torch.Tensor] = {}
    category_patch_counts: dict[str, int] = {}
    selected_category_patch_counts: dict[str, int] = {}
    for index, name in enumerate(CATEGORY_NAMES):
        category_rows = np.where(flat_categories == index)[0]
        category_patch_counts[name] = int(len(category_rows))
        if len(category_rows) == 0:
            selected_category_patch_counts[name] = 0
            continue
        selected = category_rows[_sample_rows(len(category_rows), category_budget, rng)]
        selected_features = flat_features[selected].astype(np.float32, copy=False)
        category_memory[name] = torch.from_numpy(selected_features.copy())
        selected_category_patch_counts[name] = int(len(selected_features))

    return {
        "global_memory": torch.from_numpy(global_memory.copy()),
        "category_memory": category_memory,
        "metadata": {
            "category_names": list(CATEGORY_NAMES),
            "category_patch_counts": category_patch_counts,
            "selected_category_patch_counts": selected_category_patch_counts,
            "train_image_count": int(len(ids)),
            "genuine_train_image_count": int(genuine_mask.sum()),
            "global_memory_patch_count": int(len(global_memory)),
            "max_memory_patches": int(max_memory_patches),
            "max_memory_patches_per_category": int(max_memory_patches_per_category),
            "seed": int(seed),
            "feature_dim": int(features.shape[-1]),
            "category_assignment": "visual_stats_v1" if patch_visual_stats is not None else "position_grid_v1",
            "visual_stats": bool(patch_visual_stats is not None),
        },
    }


def save_category_memory_bank(path: Path, memory: dict[str, Any], *, fold: int) -> None:
    payload = dict(memory)
    payload["metadata"] = dict(memory["metadata"])
    payload["metadata"]["fold"] = int(fold)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_category_memory_bank(path: Path, device: torch.device | str = "cpu") -> dict[str, Any]:
    payload = torch.load(path, map_location=device, weights_only=False)
    category_memory = {str(key): value.to(device) for key, value in payload["category_memory"].items()}
    return {
        "global_memory": payload["global_memory"].to(device),
        "category_memory": category_memory,
        "metadata": payload["metadata"],
    }
