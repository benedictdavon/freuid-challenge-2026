#!/usr/bin/env python
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from freuid.anomaly.patch_features import extract_patch_features_for_frame, load_fold_frame, load_patch_feature_cache
from freuid.anomaly.patchcore_categories import CATEGORY_NAMES, assign_patch_categories
from freuid.anomaly.patchcore_category_memory import load_category_memory_bank
from freuid.anomaly.patchcore_category_scoring import generalized_pooled_scores
from freuid.anomaly.patchcore_fusion import error_overlap, load_preferred_anchor_scores
from freuid.pipeline import RunLogger
from scripts.e024b_fold1_diagnostic import fold_rank, markdown_table, metric_bundle_fast
from scripts.e024cd2_memory_quality_probe import CODE_COL, TEXT_COL, load_existing_e024c_frame


EXPERIMENT_LABEL = "E024F_fraud_prototype_text_code_patchcore"
FEATURE_LABEL = "E024A_vanilla_patchcore_e005d_features"
E024B_LABEL = "E024B_generalized_patchcore_e005d_features"
GOAL_REPORT_LABEL = "E024_patchcore_overnight_goal"
E024C_BASELINE_FREUID = 0.03281090682004606
E024C_BASELINE_APCER = 0.057246226190751185
TEXT_INDEX = CATEGORY_NAMES.index("text_like")
CODE_INDEX = CATEGORY_NAMES.index("code_like")
TEXT_CODE_CATEGORIES = (("text_like", TEXT_INDEX), ("code_like", CODE_INDEX))
ANCHOR_WEIGHTS = (0.03, 0.05, 0.07)


@dataclass(frozen=True)
class PrototypeSpec:
    name: str
    max_patches_per_category: int


def feature_path(feature_dir: Path, fold: int, split: str) -> Path:
    return feature_dir / f"fold{int(fold)}_{split}_patch_features.npz"


def fraud_feature_path(feature_dir: Path, fold: int) -> Path:
    return feature_dir / f"fold{int(fold)}_train_fraud_patch_features.npz"


def score_path(prediction_dir: Path, variant: str, fold: int) -> Path:
    return prediction_dir / variant / f"fold{int(fold)}_fraudproto_scores.csv"


def prototype_specs(values: list[int]) -> list[PrototypeSpec]:
    unique = sorted({int(value) for value in values})
    if not unique or unique[0] <= 0:
        raise ValueError("--prototype-patches values must be positive integers.")
    return [PrototypeSpec(name=f"top{value}", max_patches_per_category=value) for value in unique]


def _category_memory_tensor(memory_bank: dict[str, Any], category_name: str) -> torch.Tensor:
    memory = memory_bank["category_memory"].get(category_name)
    if memory is None or memory.numel() == 0:
        raise ValueError(f"Missing non-empty genuine memory for category {category_name}.")
    return memory


def cache_label_counts(path: Path) -> dict[int, int]:
    with np.load(path, allow_pickle=False) as data:
        labels = np.asarray(data["labels"]).astype(int)
    values, counts = np.unique(labels, return_counts=True)
    return {int(value): int(count) for value, count in zip(values, counts)}


def ensure_fraud_train_feature_cache(
    *,
    fold: int,
    output_dir: Path,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    force_extract: bool,
) -> tuple[Path, dict[str, Any]]:
    output_path = fraud_feature_path(output_dir, fold)
    if output_path.exists() and not force_extract:
        label_counts = cache_label_counts(output_path)
        if int(label_counts.get(1, 0)) <= 0:
            raise ValueError(f"Existing fraud train feature cache has no fraud labels: {output_path}")
        return output_path, {
            "fold": int(fold),
            "fraud_feature_cache_path": str(output_path),
            "fraud_feature_cache_created": False,
            "fraud_feature_cache_rows": int(sum(label_counts.values())),
            "fraud_feature_cache_label_counts": label_counts,
        }

    config, frame, config_path, checkpoint_path = load_fold_frame(int(fold), "train")
    labels = frame["label"].astype(int)
    fraud_frame = frame.loc[labels.eq(1)].copy()
    if fraud_frame.empty:
        raise ValueError(f"Fold {fold} split frame has no train fraud rows.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    log = RunLogger(output_dir / "fraud_train_feature_extract.log")
    log.section(f"fold{fold}_train_fraud_final")
    log.item("config", config_path)
    log.item("checkpoint", checkpoint_path)
    log.item("fraud_rows", len(fraud_frame))
    summary = extract_patch_features_for_frame(
        config=config,
        checkpoint_path=checkpoint_path,
        frame=fraud_frame,
        fold=int(fold),
        split="train_fraud",
        output_path=output_path,
        batch_size=int(batch_size),
        num_workers=int(num_workers),
        device=device,
        logger=log,
        spatial_size=8,
        max_patches_per_image=64,
        include_visual_stats=False,
        feature_layer=None,
    )
    log.close()
    return output_path, {
        "fold": int(fold),
        "fraud_feature_cache_path": str(output_path),
        "fraud_feature_cache_created": True,
        "fraud_feature_cache_rows": int(len(fraud_frame)),
        "fraud_feature_cache_label_counts": {1: int(len(fraud_frame))},
        **{f"fraud_feature_{key}": value for key, value in summary.items() if key != "output_path"},
    }


def _normalized_memory(memory: torch.Tensor | np.ndarray, *, device: torch.device) -> torch.Tensor:
    memory_tensor = torch.as_tensor(memory, dtype=torch.float32, device=device)
    if memory_tensor.ndim != 2 or memory_tensor.shape[0] == 0:
        raise ValueError(f"Memory must be a non-empty [patches, dim] tensor, got {tuple(memory_tensor.shape)}.")
    return torch.nn.functional.normalize(memory_tensor, p=2, dim=1, eps=1e-12)


def nearest_cosine_distance_batched(
    patches: np.ndarray,
    normalized_memory: torch.Tensor,
    *,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    patch_array = np.asarray(patches, dtype=np.float32)
    if len(patch_array) == 0:
        return np.asarray([], dtype=np.float32)
    chunks: list[np.ndarray] = []
    for start in range(0, len(patch_array), int(batch_size)):
        batch = torch.as_tensor(patch_array[start : start + int(batch_size)], dtype=torch.float32, device=device)
        batch = torch.nn.functional.normalize(batch, p=2, dim=1, eps=1e-12)
        distances = 1.0 - torch.max(batch @ normalized_memory.T, dim=1).values
        chunks.append(distances.detach().cpu().numpy().astype(np.float32, copy=False))
    return np.concatenate(chunks, axis=0)


def _take_top(features: np.ndarray, distances: np.ndarray, limit: int) -> tuple[np.ndarray, np.ndarray]:
    feature_array = np.asarray(features, dtype=np.float32)
    distance_array = np.asarray(distances, dtype=np.float32)
    if len(distance_array) == 0:
        return feature_array.reshape(0, feature_array.shape[-1] if feature_array.ndim == 2 else 0), distance_array
    if feature_array.ndim != 2 or len(feature_array) != len(distance_array):
        raise ValueError("Feature/distance arrays must have matching first dimensions.")
    limit = min(int(limit), len(distance_array))
    if limit <= 0:
        raise ValueError("Top-k limit must be positive.")
    if len(distance_array) > limit:
        selected = np.argpartition(distance_array, len(distance_array) - limit)[len(distance_array) - limit :]
    else:
        selected = np.arange(len(distance_array), dtype=np.int64)
    order = selected[np.argsort(-distance_array[selected], kind="mergesort")]
    return feature_array[order].astype(np.float32, copy=True), distance_array[order].astype(np.float32, copy=True)


def update_top_bank(
    current_features: np.ndarray,
    current_distances: np.ndarray,
    batch_features: np.ndarray,
    batch_distances: np.ndarray,
    *,
    limit: int,
) -> tuple[np.ndarray, np.ndarray]:
    if len(batch_distances) == 0:
        return current_features, current_distances
    if len(current_distances) == 0:
        return _take_top(batch_features, batch_distances, limit)
    combined_features = np.concatenate([current_features, np.asarray(batch_features, dtype=np.float32)], axis=0)
    combined_distances = np.concatenate([current_distances, np.asarray(batch_distances, dtype=np.float32)], axis=0)
    return _take_top(combined_features, combined_distances, limit)


def build_fraud_prototype_superset(
    *,
    train_cache: dict[str, np.ndarray],
    genuine_memory_bank: dict[str, Any],
    fold: int,
    max_patches_per_category: int,
    device: torch.device,
    train_row_batch_size: int,
    distance_batch_size: int,
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict[str, Any]]:
    ids = np.asarray(train_cache["ids"]).astype(str)
    labels = np.asarray(train_cache["labels"]).astype(int)
    features = np.asarray(train_cache["patch_features"], dtype=np.float32)
    patch_indices = np.asarray(train_cache["patch_indices"], dtype=np.int64)
    patch_grid_shape = np.asarray(train_cache["patch_grid_shape"], dtype=np.int64)
    patch_visual_stats = np.asarray(train_cache["patch_visual_stats"], dtype=np.float32) if "patch_visual_stats" in train_cache else None
    categories = assign_patch_categories(patch_indices, patch_grid_shape, patch_visual_stats=patch_visual_stats)
    if features.ndim != 3 or categories.shape != features.shape[:2]:
        raise ValueError(f"Unexpected feature/category shapes: features={features.shape}, categories={categories.shape}.")
    fraud_mask_all = labels == 1
    if not fraud_mask_all.any():
        raise ValueError(f"Fold {fold} has no fraud rows in train cache.")

    normalized_genuine = {
        name: _normalized_memory(_category_memory_tensor(genuine_memory_bank, name), device=device) for name, _index in TEXT_CODE_CATEGORIES
    }
    feature_dim = int(features.shape[-1])
    top_features = {name: np.empty((0, feature_dim), dtype=np.float32) for name, _index in TEXT_CODE_CATEGORIES}
    top_distances = {name: np.empty((0,), dtype=np.float32) for name, _index in TEXT_CODE_CATEGORIES}
    candidate_patch_counts = {name: 0 for name, _index in TEXT_CODE_CATEGORIES}
    candidate_image_counts = {name: 0 for name, _index in TEXT_CODE_CATEGORIES}
    started = time.time()

    for start in range(0, len(ids), int(train_row_batch_size)):
        end = min(start + int(train_row_batch_size), len(ids))
        row_fraud_mask = fraud_mask_all[start:end]
        if not row_fraud_mask.any():
            continue
        feature_chunk = features[start:end]
        category_chunk = categories[start:end]
        for category_name, category_index in TEXT_CODE_CATEGORIES:
            patch_mask = row_fraud_mask[:, None] & (category_chunk == category_index)
            if not np.any(patch_mask):
                continue
            patch_features = feature_chunk[patch_mask].astype(np.float32, copy=False)
            distances = nearest_cosine_distance_batched(
                patch_features,
                normalized_genuine[category_name],
                device=device,
                batch_size=int(distance_batch_size),
            )
            candidate_patch_counts[category_name] += int(len(patch_features))
            candidate_image_counts[category_name] += int(np.any(patch_mask, axis=1).sum())
            top_features[category_name], top_distances[category_name] = update_top_bank(
                top_features[category_name],
                top_distances[category_name],
                patch_features,
                distances,
                limit=int(max_patches_per_category),
            )

    for category_name, _category_index in TEXT_CODE_CATEGORIES:
        if len(top_distances[category_name]) == 0:
            raise ValueError(f"Fold {fold} selected no fraud prototype patches for {category_name}.")

    summary = {
        "fold": int(fold),
        "fraud_train_images": int(fraud_mask_all.sum()),
        "train_images": int(len(ids)),
        "feature_dim": feature_dim,
        "patches_per_image": int(features.shape[1]),
        "max_superset_patches_per_category": int(max_patches_per_category),
        "text_like_candidate_patches": int(candidate_patch_counts["text_like"]),
        "code_like_candidate_patches": int(candidate_patch_counts["code_like"]),
        "text_like_candidate_images": int(candidate_image_counts["text_like"]),
        "code_like_candidate_images": int(candidate_image_counts["code_like"]),
        "text_like_superset_patches": int(len(top_distances["text_like"])),
        "code_like_superset_patches": int(len(top_distances["code_like"])),
        "text_like_min_selected_genuine_distance": float(np.min(top_distances["text_like"])),
        "code_like_min_selected_genuine_distance": float(np.min(top_distances["code_like"])),
        "text_like_max_selected_genuine_distance": float(np.max(top_distances["text_like"])),
        "code_like_max_selected_genuine_distance": float(np.max(top_distances["code_like"])),
        "seconds": float(time.time() - started),
        "prototype_source": "fraud train rows only; text/code patches only; top patches by distance to fold-local genuine text/code memory",
    }
    return {name: (top_features[name], top_distances[name]) for name, _index in TEXT_CODE_CATEGORIES}, summary


def fraud_memory_for_spec(
    superset: dict[str, tuple[np.ndarray, np.ndarray]],
    spec: PrototypeSpec,
    *,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    output = {}
    for category_name, _category_index in TEXT_CODE_CATEGORIES:
        features, _distances = superset[category_name]
        selected = features[: min(int(spec.max_patches_per_category), len(features))]
        output[category_name] = _normalized_memory(selected, device=device)
    return output


def _top5(values: np.ndarray) -> float:
    if len(values) == 0:
        return 0.0
    return float(generalized_pooled_scores(np.asarray(values, dtype=np.float32))["gpc_top5pct_mean_distance"])


def score_fraud_prototype_cache(
    *,
    valid_cache: dict[str, np.ndarray],
    genuine_memory_bank: dict[str, Any],
    fraud_memory: dict[str, torch.Tensor],
    fold: int,
    device: torch.device,
    distance_batch_size: int,
) -> pd.DataFrame:
    ids = np.asarray(valid_cache["ids"]).astype(str)
    labels = np.asarray(valid_cache["labels"]).astype(int)
    features = np.asarray(valid_cache["patch_features"], dtype=np.float32)
    patch_indices = np.asarray(valid_cache["patch_indices"], dtype=np.int64)
    patch_grid_shape = np.asarray(valid_cache["patch_grid_shape"], dtype=np.int64)
    patch_visual_stats = np.asarray(valid_cache["patch_visual_stats"], dtype=np.float32) if "patch_visual_stats" in valid_cache else None
    categories = assign_patch_categories(patch_indices, patch_grid_shape, patch_visual_stats=patch_visual_stats)
    normalized_genuine = {
        name: _normalized_memory(_category_memory_tensor(genuine_memory_bank, name), device=device) for name, _index in TEXT_CODE_CATEGORIES
    }
    rows: list[dict[str, Any]] = []
    for image_index, image_id in enumerate(ids):
        started = time.time()
        error_flag = ""
        row: dict[str, Any] = {"id": str(image_id), "fold": int(fold), "label": int(labels[image_index])}
        try:
            raw_components = []
            for category_name, category_index in TEXT_CODE_CATEGORIES:
                patch_features = features[image_index][categories[image_index] == category_index]
                genuine_distances = nearest_cosine_distance_batched(
                    patch_features,
                    normalized_genuine[category_name],
                    device=device,
                    batch_size=int(distance_batch_size),
                )
                fraud_distances = nearest_cosine_distance_batched(
                    patch_features,
                    fraud_memory[category_name],
                    device=device,
                    batch_size=int(distance_batch_size),
                )
                diff = genuine_distances - fraud_distances
                diff_score = _top5(diff)
                row[f"{category_name}_genuine_top5_distance"] = _top5(genuine_distances)
                row[f"{category_name}_fraud_top5_distance"] = _top5(fraud_distances)
                row[f"{category_name}_fraudproto_top5_diff"] = float(diff_score)
                raw_components.append(float(diff_score))
            row["text_code_fraudproto_max_raw_component"] = float(max(raw_components))
        except Exception as exc:  # pragma: no cover - CLI safeguard.
            error_flag = type(exc).__name__
            for category_name, _category_index in TEXT_CODE_CATEGORIES:
                row[f"{category_name}_genuine_top5_distance"] = float("nan")
                row[f"{category_name}_fraud_top5_distance"] = float("nan")
                row[f"{category_name}_fraudproto_top5_diff"] = float("nan")
            row["text_code_fraudproto_max_raw_component"] = float("nan")
        row["runtime_ms"] = float((time.time() - started) * 1000.0)
        row["error_flag"] = error_flag
        rows.append(row)
    return pd.DataFrame(rows)


def score_folds(
    *,
    folds: tuple[int, ...],
    specs: list[PrototypeSpec],
    feature_dir: Path,
    fraud_feature_dir: Path,
    genuine_memory_dir: Path,
    prediction_dir: Path,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    train_row_batch_size: int,
    distance_batch_size: int,
    force_extract_fraud: bool,
    force_score: bool,
    keep_fraud_train_cache: bool,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    prediction_dir.mkdir(parents=True, exist_ok=True)
    max_superset = max(spec.max_patches_per_category for spec in specs)
    frames_by_variant: dict[str, list[pd.DataFrame]] = {spec.name: [] for spec in specs}
    summary_rows: list[dict[str, Any]] = []
    for fold in folds:
        existing = {spec.name: score_path(prediction_dir, spec.name, fold) for spec in specs}
        if all(path.exists() for path in existing.values()) and not force_score:
            for spec in specs:
                frames_by_variant[spec.name].append(pd.read_csv(existing[spec.name], dtype={"id": str}))
            summary_rows.append(
                {
                    "fold": int(fold),
                    "prototype_variant": "all",
                    "skipped_existing_scores": True,
                    "score_paths": ";".join(str(path) for path in existing.values()),
                }
            )
            continue

        print(f"[E024F] fold {fold}: preparing train fraud cache, valid cache, and genuine memory")
        base_train_path = feature_path(feature_dir, fold, "train")
        base_label_counts = cache_label_counts(base_train_path)
        cleanup_train_path = False
        extract_summary: dict[str, Any] = {
            "base_train_feature_cache_path": str(base_train_path),
            "base_train_feature_cache_label_counts": base_label_counts,
            "used_fraud_feature_fallback": False,
        }
        train_path = base_train_path
        if int(base_label_counts.get(1, 0)) <= 0:
            train_path, fraud_summary = ensure_fraud_train_feature_cache(
                fold=int(fold),
                output_dir=fraud_feature_dir,
                batch_size=int(batch_size),
                num_workers=int(num_workers),
                device=device,
                force_extract=bool(force_extract_fraud),
            )
            cleanup_train_path = bool(fraud_summary.get("fraud_feature_cache_created", False)) and not keep_fraud_train_cache
            extract_summary = {
                **extract_summary,
                **fraud_summary,
                "used_fraud_feature_fallback": True,
                "fraud_feature_cache_cleanup_after_scoring": bool(cleanup_train_path),
            }
        train_cache = load_patch_feature_cache(train_path)
        valid_cache = load_patch_feature_cache(feature_path(feature_dir, fold, "valid"))
        genuine_memory = load_category_memory_bank(genuine_memory_dir / f"fold{int(fold)}_category_memory_bank.pt", device="cpu")
        superset, superset_summary = build_fraud_prototype_superset(
            train_cache=train_cache,
            genuine_memory_bank=genuine_memory,
            fold=int(fold),
            max_patches_per_category=int(max_superset),
            device=device,
            train_row_batch_size=int(train_row_batch_size),
            distance_batch_size=int(distance_batch_size),
        )
        for spec in specs:
            output_path = existing[spec.name]
            if output_path.exists() and not force_score:
                scores = pd.read_csv(output_path, dtype={"id": str})
                skipped = True
            else:
                print(f"[E024F] fold {fold}: scoring {spec.name}")
                fraud_memory = fraud_memory_for_spec(superset, spec, device=device)
                scores = score_fraud_prototype_cache(
                    valid_cache=valid_cache,
                    genuine_memory_bank=genuine_memory,
                    fraud_memory=fraud_memory,
                    fold=int(fold),
                    device=device,
                    distance_batch_size=int(distance_batch_size),
                )
                output_path.parent.mkdir(parents=True, exist_ok=True)
                scores.to_csv(output_path, index=False)
                skipped = False
                del fraud_memory
            frames_by_variant[spec.name].append(scores)
            text_features, text_distances = superset["text_like"]
            code_features, code_distances = superset["code_like"]
            selected_text = min(int(spec.max_patches_per_category), len(text_features))
            selected_code = min(int(spec.max_patches_per_category), len(code_features))
            summary_rows.append(
                {
                    **superset_summary,
                    **extract_summary,
                    "prototype_variant": spec.name,
                    "max_patches_per_category": int(spec.max_patches_per_category),
                    "text_like_selected_patches": int(selected_text),
                    "code_like_selected_patches": int(selected_code),
                    "text_like_selected_min_genuine_distance": float(np.min(text_distances[:selected_text])),
                    "code_like_selected_min_genuine_distance": float(np.min(code_distances[:selected_code])),
                    "skipped_existing_scores": skipped,
                    "score_path": str(output_path),
                }
            )
        del train_cache, valid_cache, genuine_memory, superset
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if cleanup_train_path:
            try:
                train_path.unlink(missing_ok=True)
            except TypeError:  # pragma: no cover - Python <3.8 compatibility.
                if train_path.exists():
                    train_path.unlink()

    combined = {variant: pd.concat(parts, ignore_index=True) for variant, parts in frames_by_variant.items()}
    for variant, frame in combined.items():
        required = {
            "id",
            "fold",
            "label",
            "text_like_fraudproto_top5_diff",
            "code_like_fraudproto_top5_diff",
            "text_code_fraudproto_max_raw_component",
        }
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"Fraud prototype score frame {variant} missing columns: {sorted(missing)}")
        values = frame["text_code_fraudproto_max_raw_component"].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            bad = int((~np.isfinite(values)).sum())
            raise ValueError(f"Fraud prototype score frame {variant} has {bad} non-finite component values.")
    return combined, pd.DataFrame(summary_rows)


def build_model_frame(
    *,
    anchor: pd.DataFrame,
    e024c_frame: pd.DataFrame,
    score_frames: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    frame = anchor.merge(
        e024c_frame[["id", "fold", "label", "candidate_score"]].rename(columns={"candidate_score": "e024c_score"}),
        on=["id", "fold", "label"],
        how="inner",
        validate="one_to_one",
    )
    if len(frame) != len(anchor):
        raise ValueError(f"Anchor/E024C mismatch: anchor={len(anchor)} merged={len(frame)}")
    for variant, scores in score_frames.items():
        columns = [
            "id",
            "fold",
            "label",
            "text_like_fraudproto_top5_diff",
            "code_like_fraudproto_top5_diff",
            "text_code_fraudproto_max_raw_component",
        ]
        renamed = scores[columns].rename(
            columns={
                "text_like_fraudproto_top5_diff": f"{variant}_text_like_fraudproto_top5_diff",
                "code_like_fraudproto_top5_diff": f"{variant}_code_like_fraudproto_top5_diff",
                "text_code_fraudproto_max_raw_component": f"{variant}_text_code_raw_component",
            }
        )
        frame = frame.merge(renamed, on=["id", "fold", "label"], how="inner", validate="one_to_one")
        if len(frame) != len(anchor):
            raise ValueError(f"Anchor/{variant} score mismatch: anchor={len(anchor)} merged={len(frame)}")
        raw_col = f"{variant}_text_code_raw_component"
        if not np.isfinite(frame[raw_col].to_numpy(dtype=float)).all():
            raise ValueError(f"Non-finite raw component for {variant}.")
        frame[f"{variant}_text_code_fold_rank"] = fold_rank(frame, raw_col)
    return frame.sort_values(["fold", "id"]).reset_index(drop=True)


def candidate_grid(specs: list[PrototypeSpec]) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = [
        {
            "method": "anchor_only",
            "prototype_variant": "anchor",
            "max_patches_per_category": 0,
            "anchor_weight": 0.0,
        }
    ]
    for spec in specs:
        for weight in ANCHOR_WEIGHTS:
            candidates.append(
                {
                    "method": f"anchor_plus_{weight:.2f}_fraudproto_{spec.name}_text_code_max",
                    "prototype_variant": spec.name,
                    "max_patches_per_category": int(spec.max_patches_per_category),
                    "anchor_weight": float(weight),
                }
            )
    return candidates


def candidate_score(frame: pd.DataFrame, spec: dict[str, Any]) -> np.ndarray:
    anchor = frame["anchor_score"].to_numpy(dtype=float)
    weight = float(spec["anchor_weight"])
    if weight == 0.0:
        return anchor
    component_col = f"{spec['prototype_variant']}_text_code_fold_rank"
    if component_col not in frame.columns:
        raise ValueError(f"Missing fraud-prototype component column: {component_col}")
    component = frame[component_col].to_numpy(dtype=float)
    return (1.0 - weight) * anchor + weight * component


def evaluate_fixed(frame: pd.DataFrame, candidates: list[dict[str, Any]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    metric_rows: list[dict[str, Any]] = []
    overlap_rows: list[dict[str, Any]] = []
    labels_all = frame["label"].to_numpy(dtype=int)
    anchor_all = frame["anchor_score"].to_numpy(dtype=float)
    e024c_all = frame["e024c_score"].to_numpy(dtype=float)
    e024c_metrics_all = metric_bundle_fast(labels_all, e024c_all)
    for spec in candidates:
        scores = candidate_score(frame, spec)
        metrics = metric_bundle_fast(labels_all, scores)
        metric_rows.append(
            {
                "fold": "all",
                **spec,
                **metrics,
                "freuid_delta_vs_e024c": float(e024c_metrics_all["freuid_error_score"]) - float(metrics["freuid_error_score"]),
                "apcer_delta_vs_e024c": float(metrics["apcer_at_1pct_bpcer"]) - float(e024c_metrics_all["apcer_at_1pct_bpcer"]),
            }
        )
        overlap_rows.append({"fold": "all", **spec, **error_overlap(labels_all, anchor_all, scores)})
        for fold, group in frame.groupby("fold", sort=True):
            positions = frame.index.get_indexer(group.index)
            labels = group["label"].to_numpy(dtype=int)
            fold_scores = scores[positions]
            fold_metrics = metric_bundle_fast(labels, fold_scores)
            e024c_metrics = metric_bundle_fast(labels, group["e024c_score"].to_numpy(dtype=float))
            metric_rows.append(
                {
                    "fold": int(fold),
                    **spec,
                    **fold_metrics,
                    "freuid_delta_vs_e024c": float(e024c_metrics["freuid_error_score"]) - float(fold_metrics["freuid_error_score"]),
                    "apcer_delta_vs_e024c": float(fold_metrics["apcer_at_1pct_bpcer"]) - float(e024c_metrics["apcer_at_1pct_bpcer"]),
                }
            )
            overlap_rows.append({"fold": int(fold), **spec, **error_overlap(labels, group["anchor_score"].to_numpy(dtype=float), fold_scores)})
    return pd.DataFrame(metric_rows), pd.DataFrame(overlap_rows)


def nested_select(frame: pd.DataFrame, candidates: list[dict[str, Any]]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    nested_scores = np.empty(len(frame), dtype=float)
    rows: list[dict[str, Any]] = []
    folds = sorted(int(fold) for fold in frame["fold"].unique())
    for heldout in folds:
        train = frame.loc[frame["fold"].astype(int) != heldout].copy()
        train_rows = []
        for spec in candidates:
            train_scores = candidate_score(train, spec)
            train_rows.append({**spec, **metric_bundle_fast(train["label"].to_numpy(dtype=int), train_scores)})
        best = pd.DataFrame(train_rows).sort_values(["freuid_error_score", "apcer_at_1pct_bpcer", "audet", "method"]).iloc[0]
        selected = {
            "method": str(best["method"]),
            "prototype_variant": str(best["prototype_variant"]),
            "max_patches_per_category": int(best["max_patches_per_category"]),
            "anchor_weight": float(best["anchor_weight"]),
        }
        heldout_mask = frame["fold"].astype(int) == heldout
        heldout_frame = frame.loc[heldout_mask].copy()
        heldout_scores = candidate_score(heldout_frame, selected)
        nested_scores[np.flatnonzero(heldout_mask.to_numpy())] = heldout_scores
        labels = heldout_frame["label"].to_numpy(dtype=int)
        heldout_metrics = metric_bundle_fast(labels, heldout_scores)
        e024c_metrics = metric_bundle_fast(labels, heldout_frame["e024c_score"].to_numpy(dtype=float))
        anchor_metrics = metric_bundle_fast(labels, heldout_frame["anchor_score"].to_numpy(dtype=float))
        rows.append(
            {
                "heldout_fold": int(heldout),
                "selected_method": selected["method"],
                "selected_prototype_variant": selected["prototype_variant"],
                "selected_max_patches_per_category": selected["max_patches_per_category"],
                "selected_anchor_weight": selected["anchor_weight"],
                "train_freuid": float(best["freuid_error_score"]),
                "heldout_freuid": float(heldout_metrics["freuid_error_score"]),
                "heldout_audet": float(heldout_metrics["audet"]),
                "heldout_apcer": float(heldout_metrics["apcer_at_1pct_bpcer"]),
                "heldout_auc": float(heldout_metrics["auc_secondary"]),
                "e024c_freuid": float(e024c_metrics["freuid_error_score"]),
                "e024c_apcer": float(e024c_metrics["apcer_at_1pct_bpcer"]),
                "anchor_freuid": float(anchor_metrics["freuid_error_score"]),
                "anchor_apcer": float(anchor_metrics["apcer_at_1pct_bpcer"]),
                "freuid_delta_vs_e024c": float(e024c_metrics["freuid_error_score"]) - float(heldout_metrics["freuid_error_score"]),
                "apcer_delta_vs_e024c": float(heldout_metrics["apcer_at_1pct_bpcer"]) - float(e024c_metrics["apcer_at_1pct_bpcer"]),
                "freuid_delta_vs_anchor": float(anchor_metrics["freuid_error_score"]) - float(heldout_metrics["freuid_error_score"]),
                "apcer_delta_vs_anchor": float(heldout_metrics["apcer_at_1pct_bpcer"]) - float(anchor_metrics["apcer_at_1pct_bpcer"]),
                **error_overlap(labels, heldout_frame["anchor_score"].to_numpy(dtype=float), heldout_scores),
            }
        )
    nested_frame = frame[["id", "fold", "label", "anchor_score", "e024c_score"]].assign(e024f_nested_score=nested_scores)
    labels = nested_frame["label"].to_numpy(dtype=int)
    nested_metrics = metric_bundle_fast(labels, nested_scores)
    e024c_metrics = metric_bundle_fast(labels, nested_frame["e024c_score"].to_numpy(dtype=float))
    anchor_metrics = metric_bundle_fast(labels, nested_frame["anchor_score"].to_numpy(dtype=float))
    summary = pd.DataFrame(
        [
            {
                "method": "nested_selected_e024f_fraud_prototype_text_code",
                **nested_metrics,
                "e024c_freuid": float(e024c_metrics["freuid_error_score"]),
                "e024c_apcer": float(e024c_metrics["apcer_at_1pct_bpcer"]),
                "anchor_freuid": float(anchor_metrics["freuid_error_score"]),
                "anchor_apcer": float(anchor_metrics["apcer_at_1pct_bpcer"]),
                "freuid_delta_vs_e024c": float(e024c_metrics["freuid_error_score"]) - float(nested_metrics["freuid_error_score"]),
                "apcer_delta_vs_e024c": float(nested_metrics["apcer_at_1pct_bpcer"]) - float(e024c_metrics["apcer_at_1pct_bpcer"]),
                "freuid_delta_vs_anchor": float(anchor_metrics["freuid_error_score"]) - float(nested_metrics["freuid_error_score"]),
                "apcer_delta_vs_anchor": float(nested_metrics["apcer_at_1pct_bpcer"]) - float(anchor_metrics["apcer_at_1pct_bpcer"]),
                **error_overlap(labels, nested_frame["anchor_score"].to_numpy(dtype=float), nested_scores),
            }
        ]
    )
    return pd.DataFrame(rows), summary, nested_frame


def score_correlations(frame: pd.DataFrame, specs: list[PrototypeSpec]) -> pd.DataFrame:
    components = {
        "anchor_score": frame["anchor_score"].to_numpy(dtype=float),
        "e024c_score": frame["e024c_score"].to_numpy(dtype=float),
    }
    for spec in specs:
        components[f"{spec.name}_text_code_fold_rank"] = frame[f"{spec.name}_text_code_fold_rank"].to_numpy(dtype=float)
    rows = []
    names = list(components)
    for left_index, left in enumerate(names):
        for right in names[left_index + 1 :]:
            rows.append(
                {
                    "left": left,
                    "right": right,
                    "pearson": float(pd.Series(components[left]).corr(pd.Series(components[right]), method="pearson")),
                    "spearman": float(pd.Series(components[left]).corr(pd.Series(components[right]), method="spearman")),
                }
            )
    return pd.DataFrame(rows)


def decision_payload(
    *,
    fixed_metrics: pd.DataFrame,
    nested_selection: pd.DataFrame,
    nested_summary: pd.DataFrame,
    runtime_seconds: float,
) -> dict[str, Any]:
    summary = nested_summary.iloc[0]
    fixed = fixed_metrics.loc[fixed_metrics["fold"].astype(str).eq("all")].sort_values(
        ["freuid_error_score", "apcer_at_1pct_bpcer", "audet", "method"]
    )
    best_fixed = fixed.iloc[0]
    nested_beats_e024c = float(summary["freuid_error_score"]) < E024C_BASELINE_FREUID
    nested_apcer_ok = float(summary["apcer_at_1pct_bpcer"]) <= E024C_BASELINE_APCER + 1e-12
    fold1 = nested_selection.loc[nested_selection["heldout_fold"].astype(int).eq(1)].iloc[0]
    fold4 = nested_selection.loc[nested_selection["heldout_fold"].astype(int).eq(4)].iloc[0]
    fold1_ok = bool(float(fold1["freuid_delta_vs_e024c"]) >= -1e-12 and float(fold1["apcer_delta_vs_e024c"]) <= 1e-12)
    fold4_ok = bool(float(fold4["freuid_delta_vs_e024c"]) >= -1e-12 and float(fold4["apcer_delta_vs_e024c"]) <= 1e-12)
    no_fold_apcer_worse = bool((nested_selection["apcer_delta_vs_e024c"].astype(float) <= 1e-12).all())
    promoted = bool(nested_beats_e024c and nested_apcer_ok and fold1_ok and fold4_ok and no_fold_apcer_worse)
    if promoted:
        decision = "promote_nested_oof_candidate"
        next_action = "Run public-transfer sanity before generating exactly one public E024F candidate."
    elif nested_beats_e024c:
        decision = "reject_nested_safety_gate"
        next_action = "Do not generate public E024F; nested OOF improves but fold/APCER safety failed."
    else:
        decision = "reject_no_nested_improvement"
        next_action = "Do not generate public E024F; keep E024C as the accepted PatchCore/public-best candidate."
    return {
        "decision": decision,
        "checks": {
            "nested_oof_beats_e024c": nested_beats_e024c,
            "nested_apcer_not_worse_than_e024c": nested_apcer_ok,
            "fold1_not_worse_than_e024c": fold1_ok,
            "fold4_not_worse_than_e024c": fold4_ok,
            "no_heldout_fold_apcer_worse_than_e024c": no_fold_apcer_worse,
        },
        "best_fixed_method": str(best_fixed["method"]),
        "best_fixed_freuid": float(best_fixed["freuid_error_score"]),
        "best_fixed_apcer": float(best_fixed["apcer_at_1pct_bpcer"]),
        "nested_freuid": float(summary["freuid_error_score"]),
        "nested_apcer": float(summary["apcer_at_1pct_bpcer"]),
        "nested_delta_vs_e024c": float(summary["freuid_delta_vs_e024c"]),
        "runtime_seconds": float(runtime_seconds),
        "next_action": next_action,
    }


def write_report(
    *,
    report_path: Path,
    fixed_metrics: pd.DataFrame,
    fixed_overlap: pd.DataFrame,
    nested_selection: pd.DataFrame,
    nested_summary: pd.DataFrame,
    correlation: pd.DataFrame,
    prototype_summary: pd.DataFrame,
    decision: dict[str, Any],
) -> None:
    fixed = fixed_metrics.merge(
        fixed_overlap,
        on=["fold", "method", "prototype_variant", "max_patches_per_category", "anchor_weight"],
        how="inner",
        validate="one_to_one",
    )
    all_view = fixed.loc[fixed["fold"].astype(str).eq("all")].sort_values(
        ["freuid_error_score", "apcer_at_1pct_bpcer", "audet", "method"]
    )
    top_methods = set(all_view.head(10)["method"].astype(str))
    fold_view = fixed.loc[fixed["method"].isin(top_methods)].sort_values(["method", "fold"])
    lines = [
        "# E024F Fraud-Prototype Text/Code PatchCore",
        "",
        "Scope: local OOF-only fraud-prototype PatchCore using existing E024A final 8x8 validation patch feature caches and existing E024B genuine text/code memory banks. When the E024A train cache is genuine-only, the script extracts fold-train fraud-only final 8x8 numeric patch tensors into a temporary cache and removes it after scoring unless explicitly kept. Fraud prototype memories are built fold-locally from train fraud images only, text/code patches only, and the top patches by distance to the fold-local genuine text/code memory. No neural training, fine-tuning, checkpoint modification, public inference, submission generation, raw image export, crop export, mask export, heatmap export, or public-LB tuning was run.",
        "",
        "Formula: `fraudproto_component = distance_to_genuine_memory - distance_to_fraud_prototype_memory`, aggregated as top-5-percent mean per text/code category, then `max(text_like, code_like)` and fold-rank blend with the E017 anchor.",
        "",
        f"- decision: `{decision['decision']}`",
        f"- nested FREUID/APCER: `{decision['nested_freuid']:.9f}`/`{decision['nested_apcer']:.9f}`",
        f"- nested FREUID delta vs E024C: `{decision['nested_delta_vs_e024c']:.9f}`",
        f"- best fixed method: `{decision['best_fixed_method']}` FREUID/APCER `{decision['best_fixed_freuid']:.9f}`/`{decision['best_fixed_apcer']:.9f}`",
        f"- runtime seconds: `{decision['runtime_seconds']:.2f}`",
        f"- next action: {decision['next_action']}",
        "",
        "## Decision Checks",
        "",
        markdown_table(pd.DataFrame([decision["checks"]])),
        "",
        "## Candidate Grid",
        "",
        "- prototype sizes: top-1000, top-3000, and top-5000 train-fraud text/code patches per category unless overridden.",
        "- anchor fusion weights: `0.03`, `0.05`, `0.07`.",
        "- components are fold-rank normalized before anchor blending.",
        "",
        "## Nested Summary",
        "",
        markdown_table(nested_summary, max_rows=10),
        "",
        "## Nested Held-Out Fold Selection",
        "",
        markdown_table(nested_selection, max_rows=20),
        "",
        "## Fixed All-Fold Metrics",
        "",
        markdown_table(
            all_view[
                [
                    "method",
                    "prototype_variant",
                    "anchor_weight",
                    "freuid_error_score",
                    "audet",
                    "apcer_at_1pct_bpcer",
                    "auc_secondary",
                    "freuid_delta_vs_e024c",
                    "apcer_delta_vs_e024c",
                    "recovered_anchor_false_negatives",
                    "new_false_negatives_vs_anchor",
                ]
            ],
            max_rows=20,
        ),
        "",
        "## Fold Metrics For Top Fixed Methods",
        "",
        markdown_table(
            fold_view[
                [
                    "method",
                    "fold",
                    "freuid_error_score",
                    "audet",
                    "apcer_at_1pct_bpcer",
                    "auc_secondary",
                    "freuid_delta_vs_e024c",
                    "apcer_delta_vs_e024c",
                    "recovered_anchor_false_negatives",
                    "new_false_negatives_vs_anchor",
                ]
            ],
            max_rows=100,
        ),
        "",
        "## Component Correlations",
        "",
        markdown_table(correlation, max_rows=30),
        "",
        "## Prototype Memory Summary",
        "",
        markdown_table(prototype_summary, max_rows=50),
    ]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_experiment(args: argparse.Namespace) -> None:
    started = time.perf_counter()
    folds = tuple(int(fold) for fold in args.folds)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    specs = prototype_specs([int(value) for value in args.prototype_patches])
    score_frames, prototype_summary = score_folds(
        folds=folds,
        specs=specs,
        feature_dir=args.feature_dir,
        fraud_feature_dir=args.fraud_feature_dir,
        genuine_memory_dir=args.genuine_memory_dir,
        prediction_dir=args.prediction_dir,
        device=device,
        batch_size=int(args.batch_size),
        num_workers=int(args.num_workers),
        train_row_batch_size=int(args.train_row_batch_size),
        distance_batch_size=int(args.distance_batch_size),
        force_extract_fraud=bool(args.force_extract_fraud),
        force_score=bool(args.force_score),
        keep_fraud_train_cache=bool(args.keep_fraud_train_cache),
    )
    anchor, anchor_info = load_preferred_anchor_scores(folds, prefer_e017=args.prefer_anchor == "e017")
    e024c_frame = load_existing_e024c_frame(args.e024b_prediction_dir, folds, anchor)
    frame = build_model_frame(anchor=anchor, e024c_frame=e024c_frame, score_frames=score_frames)
    candidates = candidate_grid(specs)
    fixed_metrics, fixed_overlap = evaluate_fixed(frame, candidates)
    nested_selection, nested_summary, nested_scores = nested_select(frame, candidates)
    correlation = score_correlations(frame, specs)
    decision = decision_payload(
        fixed_metrics=fixed_metrics,
        nested_selection=nested_selection,
        nested_summary=nested_summary,
        runtime_seconds=time.perf_counter() - started,
    )
    decision["anchor_info"] = anchor_info
    decision["prototype_sizes"] = [int(spec.max_patches_per_category) for spec in specs]
    decision["prototype_source"] = "train fraud images only; text/code patches only; top patch-level E024C anomaly distances to genuine memory"

    args.report_dir.mkdir(parents=True, exist_ok=True)
    fixed_metrics.to_csv(args.report_dir / "e024f_fixed_candidate_metrics.csv", index=False)
    fixed_overlap.to_csv(args.report_dir / "e024f_fixed_candidate_overlap.csv", index=False)
    nested_selection.to_csv(args.report_dir / "e024f_nested_selection.csv", index=False)
    nested_summary.to_csv(args.report_dir / "e024f_nested_summary.csv", index=False)
    nested_scores.to_csv(args.report_dir / "e024f_nested_oof_scores.csv", index=False)
    correlation.to_csv(args.report_dir / "e024f_component_correlations.csv", index=False)
    prototype_summary.to_csv(args.report_dir / "e024f_prototype_memory_summary.csv", index=False)
    (args.report_dir / "e024f_decision.json").write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    report_path = args.report_dir / "e024f_fraud_prototype_text_code_patchcore.md"
    write_report(
        report_path=report_path,
        fixed_metrics=fixed_metrics,
        fixed_overlap=fixed_overlap,
        nested_selection=nested_selection,
        nested_summary=nested_summary,
        correlation=correlation,
        prototype_summary=prototype_summary,
        decision=decision,
    )
    print(report_path)
    print(decision["decision"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run E024F fraud-prototype text/code PatchCore OOF validation.")
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--feature-dir", type=Path, default=Path("outputs/anomaly") / FEATURE_LABEL)
    parser.add_argument("--fraud-feature-dir", type=Path, default=Path("outputs/anomaly") / EXPERIMENT_LABEL)
    parser.add_argument("--genuine-memory-dir", type=Path, default=Path("outputs/anomaly") / E024B_LABEL)
    parser.add_argument("--e024b-prediction-dir", type=Path, default=Path("outputs/predictions") / E024B_LABEL)
    parser.add_argument("--prediction-dir", type=Path, default=Path("outputs/predictions") / EXPERIMENT_LABEL)
    parser.add_argument("--report-dir", type=Path, default=Path("reports") / GOAL_REPORT_LABEL)
    parser.add_argument("--prototype-patches", type=int, nargs="+", default=[1000, 3000, 5000])
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--train-row-batch-size", type=int, default=512)
    parser.add_argument("--distance-batch-size", type=int, default=4096)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--prefer-anchor", choices=["e017", "compact"], default="e017")
    parser.add_argument("--force-extract-fraud", action="store_true")
    parser.add_argument("--force-score", action="store_true")
    parser.add_argument("--keep-fraud-train-cache", action="store_true")
    return parser.parse_args()


def main() -> None:
    run_experiment(parse_args())


if __name__ == "__main__":
    main()
