from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from freuid.anomaly.patchcore_categories import CATEGORY_NAMES, assign_patch_categories


GPC_SCORE_COLUMNS = [
    "gpc_max_distance",
    "gpc_top1pct_mean_distance",
    "gpc_top5pct_mean_distance",
    "gpc_top10pct_mean_distance",
    "gpc_p99_distance",
    "gpc_robust_score",
]
GPC_CATEGORY_TOP5_COLUMNS = [f"{name}_top5_distance" for name in CATEGORY_NAMES]


def generalized_pooled_scores(distances: np.ndarray) -> dict[str, float]:
    values = np.asarray(distances, dtype=np.float32)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("distances must be a non-empty one-dimensional array.")
    if not np.all(np.isfinite(values)):
        raise ValueError("distances contain non-finite values.")

    def top_pct_mean(pct: float) -> float:
        k = max(1, int(np.ceil(values.size * pct)))
        top = np.partition(values, values.size - k)[values.size - k :]
        return float(np.mean(top))

    top1 = top_pct_mean(0.01)
    top5 = top_pct_mean(0.05)
    p99 = float(np.quantile(values, 0.99))
    return {
        "gpc_max_distance": float(np.max(values)),
        "gpc_top1pct_mean_distance": top1,
        "gpc_top5pct_mean_distance": top5,
        "gpc_top10pct_mean_distance": top_pct_mean(0.10),
        "gpc_p99_distance": p99,
        "gpc_robust_score": float(0.45 * top1 + 0.35 * top5 + 0.20 * p99),
    }


def _nearest_cosine(patches: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
    patches = torch.nn.functional.normalize(patches, p=2, dim=1, eps=1e-12)
    memory = torch.nn.functional.normalize(memory, p=2, dim=1, eps=1e-12)
    return 1.0 - torch.max(patches @ memory.T, dim=1).values


def category_conditioned_patch_distances(
    patches: np.ndarray,
    categories: np.ndarray,
    *,
    category_memory: dict[str, torch.Tensor],
    global_memory: torch.Tensor,
    device: torch.device,
) -> np.ndarray:
    patch_tensor = torch.as_tensor(patches, dtype=torch.float32, device=device)
    category_values = np.asarray(categories, dtype=np.int16)
    output = torch.empty(patch_tensor.shape[0], dtype=torch.float32, device=device)
    for index, name in enumerate(CATEGORY_NAMES):
        mask_np = category_values == index
        if not np.any(mask_np):
            continue
        mask = torch.as_tensor(mask_np, dtype=torch.bool, device=device)
        memory = category_memory.get(name)
        if memory is None or memory.numel() == 0:
            memory = global_memory
        output[mask] = _nearest_cosine(patch_tensor[mask], memory.to(device))
    return output.detach().cpu().numpy()


def score_category_patch_feature_cache(
    *,
    valid_cache: dict[str, np.ndarray],
    memory_bank: dict[str, Any],
    fold: int,
    device: torch.device,
) -> pd.DataFrame:
    ids = np.asarray(valid_cache["ids"]).astype(str)
    labels = np.asarray(valid_cache["labels"]).astype(int)
    features = np.asarray(valid_cache["patch_features"], dtype=np.float32)
    patch_indices = np.asarray(valid_cache["patch_indices"], dtype=np.int64)
    patch_grid_shape = np.asarray(valid_cache["patch_grid_shape"], dtype=np.int64)
    patch_visual_stats = np.asarray(valid_cache["patch_visual_stats"], dtype=np.float32) if "patch_visual_stats" in valid_cache else None
    categories = assign_patch_categories(patch_indices, patch_grid_shape, patch_visual_stats=patch_visual_stats)
    global_memory = memory_bank["global_memory"].to(device)
    category_memory = {key: value.to(device) for key, value in memory_bank["category_memory"].items()}
    rows: list[dict[str, Any]] = []
    for image_index, image_id in enumerate(ids):
        started = time.time()
        error_flag = ""
        try:
            distances = category_conditioned_patch_distances(
                features[image_index],
                categories[image_index],
                category_memory=category_memory,
                global_memory=global_memory,
                device=device,
            )
            pooled = generalized_pooled_scores(distances)
            category_top5 = {}
            for category_index, category_name in enumerate(CATEGORY_NAMES):
                mask = categories[image_index] == category_index
                if np.any(mask):
                    category_top5[f"{category_name}_top5_distance"] = generalized_pooled_scores(distances[mask])["gpc_top5pct_mean_distance"]
                else:
                    category_top5[f"{category_name}_top5_distance"] = np.nan
        except Exception as exc:  # pragma: no cover - CLI safeguard.
            pooled = {column: float("nan") for column in GPC_SCORE_COLUMNS}
            category_top5 = {column: float("nan") for column in GPC_CATEGORY_TOP5_COLUMNS}
            error_flag = type(exc).__name__
        rows.append(
            {
                "id": image_id,
                "fold": int(fold),
                "label": int(labels[image_index]),
                **pooled,
                **category_top5,
                "runtime_ms": float((time.time() - started) * 1000.0),
                "error_flag": error_flag,
            }
        )
    return pd.DataFrame(rows)


def write_category_score_frame(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
