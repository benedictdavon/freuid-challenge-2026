from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch


SCORE_COLUMNS = [
    "patchcore_max_distance",
    "patchcore_top1pct_mean_distance",
    "patchcore_top5pct_mean_distance",
    "patchcore_top10pct_mean_distance",
    "patchcore_p99_distance",
]


def pooled_distance_scores(distances: np.ndarray) -> dict[str, float]:
    values = np.asarray(distances, dtype=np.float32)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("distances must be a non-empty one-dimensional array.")
    if not np.all(np.isfinite(values)):
        raise ValueError("distances contain non-finite values.")

    def top_pct_mean(pct: float) -> float:
        k = max(1, int(np.ceil(values.size * pct)))
        top = np.partition(values, values.size - k)[values.size - k :]
        return float(np.mean(top))

    return {
        "patchcore_max_distance": float(np.max(values)),
        "patchcore_top1pct_mean_distance": top_pct_mean(0.01),
        "patchcore_top5pct_mean_distance": top_pct_mean(0.05),
        "patchcore_top10pct_mean_distance": top_pct_mean(0.10),
        "patchcore_p99_distance": float(np.quantile(values, 0.99)),
    }


def _nearest_cosine_distances(
    patches: np.ndarray,
    memory: torch.Tensor,
    *,
    device: torch.device,
    patch_chunk_size: int,
) -> np.ndarray:
    patch_tensor = torch.as_tensor(patches, dtype=torch.float32, device=device)
    patch_tensor = torch.nn.functional.normalize(patch_tensor, p=2, dim=1, eps=1e-12)
    nearest: list[np.ndarray] = []
    for start in range(0, patch_tensor.shape[0], int(patch_chunk_size)):
        chunk = patch_tensor[start : start + int(patch_chunk_size)]
        similarity = chunk @ memory.T
        max_similarity = torch.max(similarity, dim=1).values
        distances = 1.0 - max_similarity
        nearest.append(distances.detach().float().cpu().numpy())
    return np.concatenate(nearest, axis=0)


def score_patch_feature_cache(
    *,
    valid_cache: dict[str, np.ndarray],
    memory_features: np.ndarray,
    fold: int,
    device: torch.device,
    patch_chunk_size: int = 1024,
) -> pd.DataFrame:
    ids = np.asarray(valid_cache["ids"]).astype(str)
    labels = np.asarray(valid_cache["labels"]).astype(int)
    features = np.asarray(valid_cache["patch_features"], dtype=np.float32)
    if features.ndim != 3:
        raise ValueError(f"patch_features must be [images, patches, dim], got {features.shape}.")
    if memory_features.ndim != 2 or memory_features.shape[1] != features.shape[2]:
        raise ValueError(f"memory shape {memory_features.shape} is incompatible with feature shape {features.shape}.")

    memory = torch.as_tensor(memory_features, dtype=torch.float32, device=device)
    memory = torch.nn.functional.normalize(memory, p=2, dim=1, eps=1e-12)
    rows: list[dict[str, Any]] = []
    for index, image_id in enumerate(ids):
        started = time.time()
        error_flag = ""
        try:
            distances = _nearest_cosine_distances(
                features[index],
                memory,
                device=device,
                patch_chunk_size=patch_chunk_size,
            )
            pooled = pooled_distance_scores(distances)
        except Exception as exc:  # pragma: no cover - exercised through CLI safeguards.
            pooled = {column: float("nan") for column in SCORE_COLUMNS}
            error_flag = type(exc).__name__
        rows.append(
            {
                "id": image_id,
                "fold": int(fold),
                "label": int(labels[index]),
                **pooled,
                "runtime_ms": float((time.time() - started) * 1000.0),
                "error_flag": error_flag,
            }
        )
    return pd.DataFrame(rows)


def write_score_frame(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
