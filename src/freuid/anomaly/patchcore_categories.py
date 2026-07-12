from __future__ import annotations

import numpy as np


CATEGORY_NAMES = (
    "text_like",
    "photo_like",
    "border_corner",
    "background_texture",
    "code_like",
    "symbol_like",
    "other",
)
CATEGORY_TO_INDEX = {name: index for index, name in enumerate(CATEGORY_NAMES)}


def assign_patch_categories(
    patch_indices: np.ndarray,
    patch_grid_shape: np.ndarray,
    *,
    patch_visual_stats: np.ndarray | None = None,
    border_margin: float = 0.15,
) -> np.ndarray:
    """Assign deterministic document-layout categories.

    Older E024A/E024B caches contain only sampled feature-map patch indices, so
    the fallback uses coarse positions. E024D caches may additionally contain
    patch-level visual statistics, in which case text/code/photo/background
    assignments use both visual texture and layout.
    """

    indices = np.asarray(patch_indices, dtype=np.int64)
    grids = np.asarray(patch_grid_shape, dtype=np.int64)
    if indices.ndim != 2:
        raise ValueError(f"patch_indices must be [images, patches], got {indices.shape}.")
    if grids.ndim != 2 or grids.shape[1] != 2:
        raise ValueError(f"patch_grid_shape must be [images, 2], got {grids.shape}.")
    if len(grids) != len(indices):
        raise ValueError("patch_indices and patch_grid_shape must have the same image count.")

    visual = None if patch_visual_stats is None else np.asarray(patch_visual_stats, dtype=np.float32)
    if visual is not None and visual.shape[:2] != indices.shape:
        raise ValueError(f"patch_visual_stats shape {visual.shape} does not match patch_indices {indices.shape}.")

    categories = np.full(indices.shape, CATEGORY_TO_INDEX["other"], dtype=np.int16)
    for image_index in range(indices.shape[0]):
        height, width = int(grids[image_index, 0]), int(grids[image_index, 1])
        if height <= 0 or width <= 0:
            raise ValueError(f"Invalid patch grid shape: {(height, width)}")
        patch_rows = indices[image_index] // width
        patch_cols = indices[image_index] % width
        x = (patch_cols.astype(float) + 0.5) / float(width)
        y = (patch_rows.astype(float) + 0.5) / float(height)

        border = (x <= border_margin) | (x >= 1.0 - border_margin) | (y <= border_margin) | (y >= 1.0 - border_margin)
        image_categories = _assign_position_categories(indices.shape[1], x, y, border)
        if visual is not None:
            image_categories = _assign_visual_categories(image_categories, visual[image_index], x, y, border)
        categories[image_index] = image_categories
    return categories


def _assign_position_categories(patch_count: int, x: np.ndarray, y: np.ndarray, border: np.ndarray) -> np.ndarray:
    code_zone = (y >= 0.75) & (x >= 0.35) & ~border
    symbol_zone = (y < 0.35) & (x >= 0.35) & (x <= 0.65) & ~border
    photo_zone = (y >= 0.25) & (y < 0.65) & (x < 0.50) & ~border
    text_zone = (y < 0.65) & ~border & ~photo_zone & ~symbol_zone
    background_zone = (y >= 0.50) & ~border

    image_categories = np.full(patch_count, CATEGORY_TO_INDEX["other"], dtype=np.int16)
    image_categories[background_zone] = CATEGORY_TO_INDEX["background_texture"]
    image_categories[text_zone] = CATEGORY_TO_INDEX["text_like"]
    image_categories[photo_zone] = CATEGORY_TO_INDEX["photo_like"]
    image_categories[symbol_zone] = CATEGORY_TO_INDEX["symbol_like"]
    image_categories[code_zone] = CATEGORY_TO_INDEX["code_like"]
    image_categories[border] = CATEGORY_TO_INDEX["border_corner"]
    return image_categories


def _assign_visual_categories(
    base_categories: np.ndarray,
    stats: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    border: np.ndarray,
) -> np.ndarray:
    if stats.shape[1] < 11:
        raise ValueError(f"Expected at least 11 visual stats, got {stats.shape[1]}.")
    edge = stats[:, 0]
    horizontal = stats[:, 1]
    vertical = stats[:, 2]
    entropy = stats[:, 3]
    brightness_std = stats[:, 5]
    saturation_mean = stats[:, 6]
    saturation_std = stats[:, 7]
    local_contrast = stats[:, 8]
    dark_ratio = stats[:, 9]
    high_frequency = stats[:, 10]

    texture = np.maximum.reduce([edge, local_contrast, high_frequency])
    line_texture = np.maximum(horizontal, vertical)
    low_color = saturation_mean < 0.30
    colorful = (saturation_mean >= 0.30) | (saturation_std >= 0.18)
    high_detail = (texture >= 0.12) | (entropy >= 0.55)
    text_like = ~border & low_color & high_detail & (line_texture >= 0.08)
    code_like = text_like & ((y >= 0.68) | ((horizontal >= 0.12) & (vertical >= 0.12) & (dark_ratio >= 0.08)))
    symbol_like = ~border & high_detail & low_color & (y < 0.42) & (x >= 0.25) & (x <= 0.75) & ~code_like
    photo_like = ~border & colorful & ((brightness_std >= 0.10) | (entropy >= 0.65)) & ~code_like
    background_like = ~border & (texture < 0.08) & (brightness_std < 0.08) & (dark_ratio < 0.10)

    categories = base_categories.copy()
    categories[background_like] = CATEGORY_TO_INDEX["background_texture"]
    categories[photo_like] = CATEGORY_TO_INDEX["photo_like"]
    categories[text_like] = CATEGORY_TO_INDEX["text_like"]
    categories[symbol_like] = CATEGORY_TO_INDEX["symbol_like"]
    categories[code_like] = CATEGORY_TO_INDEX["code_like"]
    categories[border] = CATEGORY_TO_INDEX["border_corner"]
    return categories


def category_count_dict(categories: np.ndarray) -> dict[str, int]:
    values = np.asarray(categories, dtype=np.int16).reshape(-1)
    return {name: int((values == index).sum()) for index, name in enumerate(CATEGORY_NAMES)}
