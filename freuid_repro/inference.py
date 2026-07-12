"""Deterministic, bounded-memory inference orchestration for E024C."""

from __future__ import annotations

import gc
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .constants import (
    CALIBRATION_PATH,
    DEFAULT_ASSETS_DIR,
    DEFAULT_BATCH_SIZE,
    E002_CHECKPOINT_PATTERN,
    E005D_CHECKPOINT_PATTERN,
    FOLDS,
    TEXT_CODE_MEMORY_PATTERN,
)
from .e017_anchor import fold_anchor_scores, load_calibration, mean_fold_anchor
from .e024c import combine_e024c
from .image_io import (
    ImageInput,
    discover_images,
    inputs_from_paths,
    read_rgb_image,
    validate_readable_images,
)
from .models import load_checkpoint_model, resolve_device
from .patch_features import forward_with_patch_features
from .patchcore import load_text_code_memory, score_text_code_batch
from .preprocessing import build_transform
from .ranking import rank_fold_components
from .validation import validate_prediction_mapping, verify_asset_manifest


class _ImageDataset(Dataset[dict[str, object]]):
    def __init__(self, inputs: Sequence[ImageInput], *, include_center: bool) -> None:
        self.inputs = list(inputs)
        self.original_transform = build_transform(center_crop=False)
        self.center_transform = build_transform(center_crop=True) if include_center else None

    def __len__(self) -> int:
        return len(self.inputs)

    def __getitem__(self, index: int) -> dict[str, object]:
        item = self.inputs[index]
        image = read_rgb_image(item.path)
        try:
            result: dict[str, object] = {
                "id": item.id,
                "original": self.original_transform(image),
            }
            if self.center_transform is not None:
                result["center95"] = self.center_transform(image)
            return result
        finally:
            image.close()


@dataclass(slots=True)
class InferenceComponents:
    ids: list[str]
    e017_fold_scores: np.ndarray
    e017_anchor: np.ndarray
    patchcore_fold_scores: np.ndarray
    patchcore_fold_ranks: np.ndarray
    patchcore_mean_rank: np.ndarray
    final_scores: np.ndarray
    device: str


def _loader(
    inputs: Sequence[ImageInput], *, batch_size: int, include_center: bool, device: torch.device
) -> DataLoader[dict[str, object]]:
    return DataLoader(
        _ImageDataset(inputs, include_center=include_center),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
        drop_last=False,
    )


def _batch_size(value: int | None) -> int:
    resolved = DEFAULT_BATCH_SIZE if value is None else int(value)
    if resolved <= 0:
        raise ValueError(f"batch_size must be positive, got {resolved}.")
    return resolved


def _check_order(
    inputs: Sequence[ImageInput], cursor: int, batch_ids: Sequence[str]
) -> None:
    expected = [item.id for item in inputs[cursor : cursor + len(batch_ids)]]
    if list(batch_ids) != expected:
        raise RuntimeError("Data loader changed deterministic image order.")


@torch.inference_mode()
def _score_e002(
    model: torch.nn.Module,
    inputs: Sequence[ImageInput],
    *,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    scores = np.empty(len(inputs), dtype=np.float32)
    cursor = 0
    for batch in _loader(inputs, batch_size=batch_size, include_center=False, device=device):
        batch_ids = [str(value) for value in batch["id"]]
        _check_order(inputs, cursor, batch_ids)
        images = batch["original"].to(device, non_blocking=device.type == "cuda")
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            logits = model(images)
        batch_scores = torch.sigmoid(logits.flatten()).detach().float().cpu().numpy()
        scores[cursor : cursor + len(batch_ids)] = batch_scores
        cursor += len(batch_ids)
    if cursor != len(inputs) or not np.isfinite(scores).all():
        raise RuntimeError("E002 scoring did not produce one finite score per image.")
    return scores


@torch.inference_mode()
def _score_e005d_and_patchcore(
    model: torch.nn.Module,
    memory_path: Path,
    fold: int,
    inputs: Sequence[ImageInput],
    *,
    batch_size: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    original_scores = np.empty(len(inputs), dtype=np.float32)
    center_scores = np.empty(len(inputs), dtype=np.float32)
    patch_scores = np.empty(len(inputs), dtype=np.float32)
    memory = load_text_code_memory(memory_path, fold=fold, device=device)
    cursor = 0
    for batch in _loader(inputs, batch_size=batch_size, include_center=True, device=device):
        batch_ids = [str(value) for value in batch["id"]]
        _check_order(inputs, cursor, batch_ids)
        original = batch["original"].to(device, non_blocking=device.type == "cuda")
        center = batch["center95"].to(device, non_blocking=device.type == "cuda")
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            original_logits, patch_features = forward_with_patch_features(model, original)
            center_logits = model(center)
        count = len(batch_ids)
        original_scores[cursor : cursor + count] = (
            torch.sigmoid(original_logits.flatten()).detach().float().cpu().numpy()
        )
        center_scores[cursor : cursor + count] = (
            torch.sigmoid(center_logits.flatten()).detach().float().cpu().numpy()
        )
        patch_scores[cursor : cursor + count] = score_text_code_batch(
            patch_features.float(), memory
        )
        cursor += count
    arrays = (original_scores, center_scores, patch_scores)
    if cursor != len(inputs) or any(not np.isfinite(array).all() for array in arrays):
        raise RuntimeError("E005d/PatchCore scoring did not produce finite complete outputs.")
    return arrays


def _release_model(model: torch.nn.Module) -> None:
    if next(model.parameters()).device.type == "cuda":
        model.to("cpu")
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def predict_components(
    inputs: Sequence[ImageInput],
    *,
    assets_dir: str | Path = DEFAULT_ASSETS_DIR,
    batch_size: int | None = None,
    device: str | torch.device | None = None,
    verify_assets: bool = True,
) -> InferenceComponents:
    ordered = sorted(inputs, key=lambda item: (item.id, item.path.name))
    if not ordered:
        raise ValueError("Inference cohort is empty.")
    if len({item.id for item in ordered}) != len(ordered):
        raise ValueError("Inference cohort contains duplicate IDs.")
    root = Path(assets_dir)
    if verify_assets:
        verify_asset_manifest(root)
    validate_readable_images(ordered)
    calibration = load_calibration(root / CALIBRATION_PATH)
    resolved_device = resolve_device(device)
    resolved_batch_size = _batch_size(batch_size)

    image_count = len(ordered)
    anchor_folds = np.empty((image_count, len(FOLDS)), dtype=np.float64)
    patch_folds = np.empty((image_count, len(FOLDS)), dtype=np.float32)
    for column, fold in enumerate(FOLDS):
        e002_model = load_checkpoint_model(
            root / E002_CHECKPOINT_PATTERN.format(fold=fold), resolved_device
        )
        try:
            e002_original = _score_e002(
                e002_model,
                ordered,
                batch_size=resolved_batch_size,
                device=resolved_device,
            )
        finally:
            _release_model(e002_model)
            del e002_model

        e005d_model = load_checkpoint_model(
            root / E005D_CHECKPOINT_PATTERN.format(fold=fold), resolved_device
        )
        try:
            e005d_original, e005d_center, fold_patch = _score_e005d_and_patchcore(
                e005d_model,
                root / TEXT_CODE_MEMORY_PATTERN.format(fold=fold),
                fold,
                ordered,
                batch_size=resolved_batch_size,
                device=resolved_device,
            )
        finally:
            _release_model(e005d_model)
            del e005d_model
        anchor_folds[:, column] = fold_anchor_scores(
            e002_original,
            e005d_original,
            e005d_center,
            fold=fold,
            calibration=calibration,
        )
        patch_folds[:, column] = fold_patch

    anchor = mean_fold_anchor(anchor_folds)
    fold_ranks, mean_rank = rank_fold_components(patch_folds)
    final = combine_e024c(anchor, mean_rank)
    return InferenceComponents(
        ids=[item.id for item in ordered],
        e017_fold_scores=anchor_folds,
        e017_anchor=anchor,
        patchcore_fold_scores=patch_folds,
        patchcore_fold_ranks=fold_ranks,
        patchcore_mean_rank=mean_rank,
        final_scores=final,
        device=str(resolved_device),
    )


def predict_labels(
    image_paths: Sequence[str | Path],
    *,
    assets_dir: str | Path = DEFAULT_ASSETS_DIR,
    batch_size: int | None = None,
    device: str | torch.device | None = None,
    verify_assets: bool = True,
) -> dict[str, float]:
    inputs = inputs_from_paths(image_paths)
    components = predict_components(
        inputs,
        assets_dir=assets_dir,
        batch_size=batch_size,
        device=device,
        verify_assets=verify_assets,
    )
    predictions = {
        image_id: float(score)
        for image_id, score in zip(components.ids, components.final_scores, strict=True)
    }
    validate_prediction_mapping(inputs, predictions)
    return predictions


def run_inference(
    data_dir: str | Path,
    *,
    assets_dir: str | Path = DEFAULT_ASSETS_DIR,
    batch_size: int | None = None,
    device: str | torch.device | None = None,
) -> tuple[list[ImageInput], dict[str, float], str]:
    inputs = discover_images(data_dir)
    components = predict_components(
        inputs, assets_dir=assets_dir, batch_size=batch_size, device=device
    )
    predictions = {
        image_id: float(score)
        for image_id, score in zip(components.ids, components.final_scores, strict=True)
    }
    validate_prediction_mapping(inputs, predictions)
    return inputs, predictions, components.device
