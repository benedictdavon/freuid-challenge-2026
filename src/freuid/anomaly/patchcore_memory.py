from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def assert_no_id_overlap(memory_source_ids: np.ndarray, validation_ids: np.ndarray) -> None:
    memory_unique = set(np.asarray(memory_source_ids).astype(str).tolist())
    valid_unique = set(np.asarray(validation_ids).astype(str).tolist())
    overlap = memory_unique.intersection(valid_unique)
    if overlap:
        sample = sorted(overlap)[:5]
        raise ValueError(f"PatchCore memory leaks validation ids: {sample}")


def _sample_indices(total: int, limit: int | None, rng: np.random.Generator) -> np.ndarray:
    if limit is None or total <= int(limit):
        return np.arange(total, dtype=np.int64)
    return np.sort(rng.choice(total, size=int(limit), replace=False)).astype(np.int64)


def build_genuine_memory_bank(
    *,
    train_cache: dict[str, np.ndarray],
    validation_ids: np.ndarray | None = None,
    max_patches_per_image: int = 64,
    max_memory_patches: int = 100000,
    seed: int = 42,
) -> dict[str, Any]:
    ids = np.asarray(train_cache["ids"]).astype(str)
    labels = np.asarray(train_cache["labels"]).astype(int)
    features = np.asarray(train_cache["patch_features"], dtype=np.float32)
    if features.ndim != 3:
        raise ValueError(f"patch_features must be [images, patches, dim], got {features.shape}.")
    genuine_mask = labels == 0
    if not genuine_mask.any():
        raise ValueError("PatchCore memory requires at least one genuine train image.")
    if validation_ids is not None:
        assert_no_id_overlap(ids[genuine_mask], validation_ids)

    rng = np.random.default_rng(int(seed))
    genuine_indices = np.where(genuine_mask)[0]
    patches_per_image = min(features.shape[1], int(max_patches_per_image))
    candidate_count = int(len(genuine_indices) * patches_per_image)
    if candidate_count > int(max_memory_patches):
        selected_global = np.sort(rng.choice(candidate_count, size=int(max_memory_patches), replace=False))
        memory = np.empty((len(selected_global), features.shape[2]), dtype=np.float32)
        source_ids: list[str] = []
        source_patch_indices: list[int] = []
        for out_index, global_index in enumerate(selected_global):
            genuine_position = int(global_index // patches_per_image)
            patch_slot = int(global_index % patches_per_image)
            image_index = int(genuine_indices[genuine_position])
            if features.shape[1] <= patches_per_image:
                patch_index = patch_slot
            else:
                image_rng = np.random.default_rng(int(seed) + image_index * 1009)
                patch_index = int(_sample_indices(features.shape[1], patches_per_image, image_rng)[patch_slot])
            memory[out_index] = features[image_index, patch_index, :]
            source_ids.append(ids[image_index])
            source_patch_indices.append(patch_index)
        return {
            "memory_features": memory.astype(np.float32, copy=False),
            "source_ids": np.asarray(source_ids),
            "source_patch_indices": np.asarray(source_patch_indices, dtype=np.int16),
            "genuine_image_count": int(genuine_mask.sum()),
            "memory_patch_count": int(len(memory)),
            "feature_dim": int(memory.shape[1]),
            "max_patches_per_image": int(max_patches_per_image),
            "max_memory_patches": int(max_memory_patches),
            "seed": int(seed),
        }

    memory_parts: list[np.ndarray] = []
    source_ids: list[str] = []
    source_patch_indices: list[int] = []
    for image_index in genuine_indices:
        selected = _sample_indices(features.shape[1], int(max_patches_per_image), rng)
        image_features = features[image_index, selected, :]
        memory_parts.append(image_features)
        source_ids.extend([ids[image_index]] * len(selected))
        source_patch_indices.extend(int(value) for value in selected)

    memory = np.concatenate(memory_parts, axis=0).astype(np.float32)
    return {
        "memory_features": memory.astype(np.float32),
        "source_ids": np.asarray(source_ids),
        "source_patch_indices": np.asarray(source_patch_indices, dtype=np.int16),
        "genuine_image_count": int(genuine_mask.sum()),
        "memory_patch_count": int(len(memory)),
        "feature_dim": int(memory.shape[1]),
        "max_patches_per_image": int(max_patches_per_image),
        "max_memory_patches": int(max_memory_patches),
        "seed": int(seed),
    }


def save_memory_bank(path: Path, memory: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **memory)


def load_memory_bank(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}
