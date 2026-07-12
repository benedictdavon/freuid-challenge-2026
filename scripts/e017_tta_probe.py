#!/usr/bin/env python
"""Score deterministic TTA views and evaluate fold-gated anchor fusions."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from scipy.optimize import minimize
from scipy.special import expit, logit
from torch.utils.data import DataLoader
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from freuid.metrics.freuid import bpcer_apcer_at_threshold, score_metrics
from freuid.pipeline import (
    RunLogger,
    build_dataset,
    build_transforms,
    load_checkpoint_model,
    load_split,
    load_yaml,
    transform_config,
)


EXPERIMENT = "E017_tta_probe"
E002_ID = "E002_effv2s_384_typegkf_pretrained"
E005D_ID = "E005d_effv2s_384_e002_safe_aug_lr1e4"
E014_ID = "E014a_e005d_embedding_svm_knn_anomaly_probe"
MODEL_IDS = {"E002": E002_ID, "E005d": E005D_ID}
DEFAULT_VIEWS = ("original", "letterbox", "center_crop_0p95")
HFLIP_VIEW = "hflip"
PRIMARY_ANCHOR = "primary_anchor_current_best_available"
EPS = 1e-6
AVAILABLE_TEST_STATUSES = {"available_local_test", "available_public_test"}


class ImageOperation:
    def __init__(self, op: str, fraction: float | None = None) -> None:
        self.op = op
        self.fraction = fraction

    def __call__(self, image: Image.Image) -> Image.Image:
        if self.op == "identity":
            return image
        if self.op == "hflip":
            return ImageOps.mirror(image)
        if self.op == "center_crop":
            if self.fraction is None:
                raise ValueError("center_crop operation requires a fraction.")
            return center_crop_fraction(image, self.fraction)
        raise ValueError(f"Unsupported image operation: {self.op}")


def center_crop_fraction(image: Image.Image, fraction: float) -> Image.Image:
    if not 0.0 < fraction <= 1.0:
        raise ValueError(f"center crop fraction must be in (0, 1], got {fraction}.")
    width, height = image.size
    crop_width = max(1, int(round(width * fraction)))
    crop_height = max(1, int(round(height * fraction)))
    left = max(0, (width - crop_width) // 2)
    top = max(0, (height - crop_height) // 2)
    return image.crop((left, top, left + crop_width, top + crop_height))


def tta_transform_config(config: dict[str, Any], view: str) -> dict[str, Any]:
    cfg = transform_config(config)
    if view == "letterbox":
        cfg["resize_behavior"] = "letterbox"
        cfg.setdefault("valid", {})["resize_behavior"] = "letterbox"
        cfg.setdefault("pad_value", "model_mean")
    return cfg


def build_tta_transform(config: dict[str, Any], view: str) -> Any:
    image_size = int(config["model"]["image_size"])
    _, eval_tf = build_transforms(image_size, tta_transform_config(config, view))
    if view == "original" or view == "letterbox":
        return eval_tf
    if view == "center_crop_0p95":
        return transforms.Compose([ImageOperation("center_crop", 0.95), eval_tf])
    if view == HFLIP_VIEW:
        return transforms.Compose([ImageOperation("hflip"), eval_tf])
    raise ValueError(f"Unsupported TTA view: {view}")


def effective_config_path(model_id: str, fold: int) -> Path:
    return Path("outputs") / "runs" / model_id / f"fold{fold}" / "effective_config.yaml"


def checkpoint_path(model_id: str, fold: int) -> Path:
    return Path("outputs") / "checkpoints" / model_id / f"{model_id}_fold{fold}_best.pt"


def score_output_path(output_dir: Path, model_key: str, fold: int, view: str, sample_rows: int | None = None) -> Path:
    suffix = f"_sample{sample_rows}" if sample_rows else ""
    return output_dir / f"fold{fold}_{model_key}_{view}{suffix}_scores.csv"


def score_fold_view(
    *,
    model_key: str,
    fold: int,
    view: str,
    output_dir: Path,
    batch_size: int | None,
    num_workers: int,
    max_rows: int | None,
    max_batches: int | None,
    device_name: str,
    force: bool,
) -> dict[str, Any]:
    model_id = MODEL_IDS[model_key]
    config_path = effective_config_path(model_id, fold)
    ckpt_path = checkpoint_path(model_id, fold)
    if not config_path.exists():
        raise FileNotFoundError(config_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(ckpt_path)
    output_path = score_output_path(output_dir, model_key, fold, view, max_rows)
    if output_path.exists() and not force:
        return {"path": str(output_path), "skipped_existing": True}

    config = load_yaml(config_path)
    _, valid_df = load_split(config, fold)
    if max_rows:
        valid_df = valid_df.head(int(max_rows)).copy()
    transform = build_tta_transform(config, view)
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    output_dir.mkdir(parents=True, exist_ok=True)
    logger = RunLogger(output_dir / f"fold{fold}_{model_key}_{view}_score_log.txt")
    logger.section("e017_tta_score")
    logger.item("model", model_key)
    logger.item("fold", fold)
    logger.item("view", view)
    logger.item("checkpoint", ckpt_path)
    logger.item("config", config_path)
    logger.item("rows", len(valid_df))
    started = time.time()

    loader = DataLoader(
        build_dataset(valid_df, Path(config["data"]["root"]), transform, require_label=True, config=config),
        batch_size=int(batch_size or config["training"]["batch_size"]),
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    model, deviations = load_checkpoint_model(config, ckpt_path, device)
    from freuid.pipeline import predict

    predictions, _stats = predict(
        model,
        loader,
        device,
        amp=bool(config["training"].get("amp", True)) and device.type == "cuda",
        max_batches=max_batches,
        label=f"{model_key} fold{fold} {view}",
        logger=logger,
    )
    labels = valid_df.set_index("id").loc[predictions["id"], "label"].astype(int).to_numpy()
    predictions["label"] = labels
    predictions["fold"] = int(fold)
    predictions["model"] = model_key
    predictions["model_id"] = model_id
    predictions["view"] = view
    predictions.to_csv(output_path, index=False)
    metrics = metric_bundle(labels, predictions["score"].to_numpy(dtype=float))
    runtime = time.time() - started
    summary = {
        "model": model_key,
        "model_id": model_id,
        "fold": int(fold),
        "view": view,
        "rows": int(len(predictions)),
        "path": str(output_path),
        "runtime_seconds": runtime,
        "score_direction": "higher_score_means_more_fraudulent",
        "metrics": metrics,
        "deviations": deviations,
    }
    if device.type == "cuda":
        summary["peak_gpu_memory_gb"] = float(torch.cuda.max_memory_allocated(device) / (1024**3))
    logger.item("output", output_path)
    logger.item("freuid", f"{metrics['freuid_error_score']:.6f}")
    logger.item("apcer", f"{metrics['apcer_at_1pct_bpcer']:.6f}")
    logger.item("runtime_seconds", f"{runtime:.2f}")
    logger.close()
    (output_dir / f"fold{fold}_{model_key}_{view}_summary.json").write_text(
        json.dumps(summary, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return summary


def score_public_view(
    *,
    model_key: str,
    view: str,
    output_dir: Path,
    batch_size: int | None,
    num_workers: int,
    device_name: str,
    force: bool,
) -> dict[str, Any]:
    model_id = MODEL_IDS[model_key]
    output_path = output_dir / f"public_{model_key}_{view}_predictions_with_folds.csv"
    if output_path.exists() and not force:
        return {"path": str(output_path), "skipped_existing": True}

    resolution = pd.read_csv("reports/test_id_resolution.csv", dtype={"id": str, "status": str, "image_path": str})
    public_df = resolution[resolution["status"].isin(AVAILABLE_TEST_STATUSES)][["id", "image_path"]].copy()
    if public_df.empty:
        raise ValueError("No available public-test rows found in reports/test_id_resolution.csv.")
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    logger = RunLogger(output_dir / f"public_{model_key}_{view}_score_log.txt")
    logger.section("e017_tta_public_score")
    logger.item("model", model_key)
    logger.item("view", view)
    logger.item("rows", len(public_df))
    started = time.time()

    fold_predictions: list[pd.DataFrame] = []
    for fold in range(5):
        config = load_yaml(effective_config_path(model_id, fold))
        transform = build_tta_transform(config, view)
        loader = DataLoader(
            build_dataset(public_df, Path(config["data"]["root"]), transform, require_label=False, config=config),
            batch_size=int(batch_size or config["training"]["batch_size"]),
            shuffle=False,
            num_workers=num_workers,
            pin_memory=device.type == "cuda",
        )
        ckpt_path = checkpoint_path(model_id, fold)
        logger.item("checkpoint", ckpt_path)
        model, _deviations = load_checkpoint_model(config, ckpt_path, device)
        from freuid.pipeline import predict

        predictions, _stats = predict(
            model,
            loader,
            device,
            amp=bool(config["training"].get("amp", True)) and device.type == "cuda",
            label=f"public {model_key} fold{fold} {view}",
            logger=logger,
        )
        fold_predictions.append(predictions[["id", "score"]].rename(columns={"score": f"score_{fold + 1}"}))
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    merged = fold_predictions[0]
    for fold_df in fold_predictions[1:]:
        merged = merged.merge(fold_df, on="id", how="inner", validate="one_to_one")
    score_cols = [f"score_{index}" for index in range(1, 6)]
    merged["score"] = merged[score_cols].mean(axis=1)
    if len(merged) != len(public_df):
        raise ValueError(f"Public prediction row mismatch: expected {len(public_df)}, got {len(merged)}")
    merged.to_csv(output_path, index=False)
    summary = {
        "model": model_key,
        "model_id": model_id,
        "view": view,
        "rows": int(len(merged)),
        "path": str(output_path),
        "runtime_seconds": time.time() - started,
        "score_direction": "higher_score_means_more_fraudulent",
    }
    if device.type == "cuda":
        summary["peak_gpu_memory_gb"] = float(torch.cuda.max_memory_allocated(device) / (1024**3))
    logger.item("output", output_path)
    logger.item("runtime_seconds", f"{summary['runtime_seconds']:.2f}")
    logger.close()
    (output_dir / f"public_{model_key}_{view}_summary.json").write_text(
        json.dumps(summary, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    return summary


def binary_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)
    pos = labels == 1
    neg = labels == 0
    if not pos.any() or not neg.any():
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=float)
    _, inverse, counts = np.unique(scores, return_inverse=True, return_counts=True)
    for group in np.where(counts > 1)[0]:
        idx = np.where(inverse == group)[0]
        ranks[idx] = float(np.mean(ranks[idx]))
    n_pos = float(pos.sum())
    n_neg = float(neg.sum())
    return float((ranks[pos].sum() - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg))


def metric_bundle(labels: np.ndarray, scores: np.ndarray) -> dict[str, float | int]:
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)
    metrics = score_metrics(labels, scores)
    bpcer_05, apcer_05 = bpcer_apcer_at_threshold(labels, scores, threshold=0.5)
    return {
        **asdict(metrics),
        "auc_secondary": float(binary_auc(labels, scores)),
        "bpcer_at_0p5": float(bpcer_05),
        "apcer_at_0p5": float(apcer_05),
        "rows": int(len(labels)),
        "positives": int((labels == 1).sum()),
        "negatives": int((labels == 0).sum()),
    }


def safe_logit(scores: np.ndarray) -> np.ndarray:
    return logit(np.clip(np.asarray(scores, dtype=float), EPS, 1.0 - EPS))


def fit_platt(scores: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    x = safe_logit(scores)
    y = np.asarray(labels, dtype=float)
    if len(np.unique(y)) != 2:
        raise ValueError("Platt scaling requires both labels.")

    def objective(params: np.ndarray) -> float:
        a, b = params
        z = a * x + b
        return float(np.mean(np.maximum(z, 0.0) - y * z + np.log1p(np.exp(-np.abs(z)))))

    result = minimize(objective, np.array([1.0, 0.0], dtype=float), method="BFGS")
    if not result.success:
        result = minimize(objective, np.array([1.0, 0.0], dtype=float), method="Nelder-Mead")
    if not result.success:
        raise RuntimeError(f"Platt scaling failed: {result.message}")
    return float(result.x[0]), float(result.x[1])


def apply_platt(scores: np.ndarray, params: tuple[float, float]) -> np.ndarray:
    a, b = params
    return expit(a * safe_logit(scores) + b)


def apply_platt_dict(scores: np.ndarray, params: dict[str, Any]) -> np.ndarray:
    return apply_platt(scores, (float(params["a"]), float(params["b"])))


def per_fold_platt(frame: pd.DataFrame, score_cols: list[str]) -> tuple[pd.DataFrame, dict[str, Any]]:
    output = frame.copy()
    params: dict[str, Any] = {}
    for col in score_cols:
        out_col = f"{col}_platt"
        output[out_col] = np.nan
        params[col] = {}
        for fold, group in output.groupby("fold", sort=True):
            fitted = fit_platt(group[col].to_numpy(dtype=float), group["label"].to_numpy(dtype=int))
            output.loc[group.index, out_col] = apply_platt(group[col].to_numpy(dtype=float), fitted)
            params[col][str(int(fold))] = {"a": fitted[0], "b": fitted[1]}
    return output, params


def rank01(values: np.ndarray) -> np.ndarray:
    series = pd.Series(np.asarray(values, dtype=float))
    if len(series) <= 1:
        return np.zeros(len(series), dtype=float)
    return ((series.rank(method="average") - 1.0) / (len(series) - 1.0)).to_numpy(dtype=float)


def load_oof_score(model_key: str, folds: list[int]) -> pd.DataFrame:
    model_id = MODEL_IDS[model_key]
    frames = []
    for fold in folds:
        path = Path("outputs") / "oof" / f"{model_id}_fold{fold}_oof.csv"
        if not path.exists():
            raise FileNotFoundError(path)
        frame = pd.read_csv(path, dtype={"id": str})
        required = {"id", "label", "fold", "score"}
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"{path} missing columns: {sorted(missing)}")
        frames.append(frame[["id", "label", "fold", "score"]])
    out = pd.concat(frames, ignore_index=True)
    return out.rename(columns={"score": f"score_{model_key}_original"})[["id", "label", "fold", f"score_{model_key}_original"]]


def load_tta_score(output_dir: Path, model_key: str, fold: int, view: str) -> pd.DataFrame:
    path = score_output_path(output_dir, model_key, fold, view)
    if not path.exists():
        raise FileNotFoundError(path)
    frame = pd.read_csv(path, dtype={"id": str})
    required = {"id", "label", "fold", "score"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{path} missing columns: {sorted(missing)}")
    return frame[["id", "label", "fold", "score"]].rename(columns={"score": f"score_{model_key}_{view}"})


def load_e014_best_fusion(folds: list[int]) -> pd.DataFrame | None:
    pred_path = Path("outputs") / "predictions" / E014_ID / "oof_predictions.csv"
    report_dir = Path("reports") / E014_ID
    fusion_path = report_dir / "allfold_oof_fusion_metrics.csv"
    if not pred_path.exists() or not fusion_path.exists():
        return None
    frame = pd.read_csv(pred_path, dtype={"id": str})
    fusion = pd.read_csv(fusion_path)
    best = fusion.sort_values(
        ["freuid_error_score", "apcer_at_1pct_bpcer", "audet", "auc_secondary"],
        ascending=[True, True, True, False],
    ).iloc[0]
    base_col = f"score__{best['base_method']}"
    if base_col not in frame.columns or "score__E005d" not in frame.columns:
        raise ValueError(f"E014 predictions missing required columns: score__E005d, {base_col}")
    frame = frame.loc[frame["fold"].astype(int).isin(folds)].copy().reset_index(drop=True)
    fused = np.empty(len(frame), dtype=float)
    for _fold, group in frame.groupby("fold", sort=True):
        idx = group.index.to_numpy()
        e005d_rank = rank01(group["score__E005d"].to_numpy(dtype=float))
        e014_rank = rank01(group[base_col].to_numpy(dtype=float))
        fused[idx] = float(best["e005d_weight"]) * e005d_rank + float(best["e014_weight"]) * e014_rank
    return frame[["id", "label", "fold"]].assign(score_e014_best_fusion=fused)


def load_diagnostic_frame(output_dir: Path, folds: list[int], views: list[str]) -> tuple[pd.DataFrame, dict[str, Any]]:
    frame = load_oof_score("E002", folds).merge(
        load_oof_score("E005d", folds),
        on=["id", "label", "fold"],
        how="inner",
        validate="one_to_one",
    )
    available_views: list[str] = []
    for view in views:
        if view == "original":
            continue
        view_frames = []
        for model_key in ("E002", "E005d"):
            parts = [load_tta_score(output_dir, model_key, fold, view) for fold in folds]
            view_frame = pd.concat(parts, ignore_index=True)
            view_frames.append(view_frame)
        for view_frame in view_frames:
            frame = frame.merge(view_frame, on=["id", "label", "fold"], how="inner", validate="one_to_one")
        available_views.append(view)
    e014 = load_e014_best_fusion(folds)
    e014_available = e014 is not None
    if e014 is not None:
        frame = frame.merge(e014, on=["id", "label", "fold"], how="left", validate="one_to_one")
    validate_diagnostic_frame(frame)
    info = {
        "rows": int(len(frame)),
        "folds": sorted(int(fold) for fold in frame["fold"].unique()),
        "views": ["original", *available_views],
        "e014_available": e014_available,
    }
    return frame.sort_values(["fold", "id"]).reset_index(drop=True), info


def validate_diagnostic_frame(frame: pd.DataFrame) -> None:
    if frame.empty:
        raise ValueError("TTA diagnostic frame is empty.")
    if frame["id"].duplicated().any():
        raise ValueError("TTA diagnostic frame contains duplicate ids.")
    required = {"id", "label", "fold", "score_E002_original", "score_E005d_original"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"TTA diagnostic frame missing columns: {sorted(missing)}")
    for col in [column for column in frame.columns if column.startswith("score_")]:
        values = frame[col].to_numpy(dtype=float)
        if not np.all(np.isfinite(values)):
            raise ValueError(f"TTA diagnostic frame contains non-finite values in {col}.")


def candidate_scores(frame: pd.DataFrame, views: list[str]) -> tuple[dict[str, pd.Series], dict[str, Any]]:
    model_score_cols = ["score_E002_original", "score_E005d_original"]
    working = frame.copy()
    for view in views:
        if view == "original":
            continue
        for model_key in ("E002", "E005d"):
            view_col = f"score_{model_key}_{view}"
            if view_col in working.columns:
                avg_col = f"score_{model_key}_original_plus_{view}_mean"
                working[avg_col] = 0.5 * (working[f"score_{model_key}_original"] + working[view_col])
                model_score_cols.extend([view_col, avg_col])
    calibrated, params = per_fold_platt(working, model_score_cols)

    candidates: dict[str, pd.Series] = {}
    candidates["E002_E005d_original_per_fold_platt_average"] = 0.5 * (
        calibrated["score_E002_original_platt"] + calibrated["score_E005d_original_platt"]
    )
    for view in views:
        if view == "original":
            continue
        e002_view = f"score_E002_original_plus_{view}_mean_platt"
        e005d_view = f"score_E005d_original_plus_{view}_mean_platt"
        if e002_view in calibrated.columns:
            candidates[f"E002_tta_{view}_E005d_original"] = 0.5 * (
                calibrated[e002_view] + calibrated["score_E005d_original_platt"]
            )
        if e005d_view in calibrated.columns:
            candidates[f"E002_original_E005d_tta_{view}"] = 0.5 * (
                calibrated["score_E002_original_platt"] + calibrated[e005d_view]
            )
        if e002_view in calibrated.columns and e005d_view in calibrated.columns:
            candidates[f"E002_E005d_tta_{view}"] = 0.5 * (calibrated[e002_view] + calibrated[e005d_view])

    if {"score_E002_original_plus_letterbox_mean_platt", "score_E005d_original_plus_letterbox_mean_platt", "score_E002_original_plus_center_crop_0p95_mean_platt", "score_E005d_original_plus_center_crop_0p95_mean_platt"}.issubset(calibrated.columns):
        candidates["E002_E005d_tta_letterbox_center_crop_mean"] = 0.5 * (
            0.5
            * (
                calibrated["score_E002_original_plus_letterbox_mean_platt"]
                + calibrated["score_E002_original_plus_center_crop_0p95_mean_platt"]
            )
            + 0.5
            * (
                calibrated["score_E005d_original_plus_letterbox_mean_platt"]
                + calibrated["score_E005d_original_plus_center_crop_0p95_mean_platt"]
            )
        )

    if "score_e014_best_fusion" in calibrated.columns and calibrated["score_e014_best_fusion"].notna().all():
        base_items = list(candidates.items())
        for name, scores in base_items:
            candidates[f"{name}_plus_0p05_E014"] = 0.95 * scores + 0.05 * calibrated["score_e014_best_fusion"]
        candidates[PRIMARY_ANCHOR] = candidates["E002_E005d_original_per_fold_platt_average_plus_0p05_E014"]
    else:
        candidates[PRIMARY_ANCHOR] = candidates["E002_E005d_original_per_fold_platt_average"]
    return candidates, {"per_fold_platt": params}


def evaluate_candidates(frame: pd.DataFrame, candidates: dict[str, pd.Series]) -> pd.DataFrame:
    groups: list[tuple[str | int, pd.Index]] = [
        (int(fold), idx) for fold, idx in frame.groupby("fold", sort=True).groups.items()
    ]
    if len(groups) > 1:
        groups.append(("_".join(f"fold{fold}" for fold, _ in groups), frame.index))
    rows: list[dict[str, Any]] = []
    labels = frame["label"].astype(int)
    for method, scores in candidates.items():
        finite_scores = pd.Series(scores, index=frame.index, dtype=float)
        if not np.all(np.isfinite(finite_scores.to_numpy(dtype=float))):
            raise ValueError(f"Candidate has non-finite scores: {method}")
        for fold_name, idx in groups:
            rows.append(
                {
                    "method": method,
                    "fold": fold_name,
                    **metric_bundle(labels.loc[idx].to_numpy(), finite_scores.loc[idx].to_numpy()),
                }
            )
    return pd.DataFrame(rows).sort_values(["fold", "freuid_error_score", "apcer_at_1pct_bpcer", "method"])


def error_overlap(frame: pd.DataFrame, candidates: dict[str, pd.Series], baseline_method: str = PRIMARY_ANCHOR) -> pd.DataFrame:
    baseline = pd.Series(candidates[baseline_method], index=frame.index, dtype=float)
    rows: list[dict[str, Any]] = []
    for fold, group in frame.groupby("fold", sort=True):
        labels = group["label"].to_numpy(dtype=int)
        idx = group.index
        base_scores = baseline.loc[idx].to_numpy(dtype=float)
        base_metrics = metric_bundle(labels, base_scores)
        base_threshold = float(base_metrics["threshold_at_1pct_bpcer"])
        base_fn = (labels == 1) & (base_scores < base_threshold)
        for method, scores in candidates.items():
            method_scores = pd.Series(scores, index=frame.index, dtype=float).loc[idx].to_numpy(dtype=float)
            metrics = metric_bundle(labels, method_scores)
            threshold = float(metrics["threshold_at_1pct_bpcer"])
            method_fn = (labels == 1) & (method_scores < threshold)
            rows.append(
                {
                    "fold": int(fold),
                    "method": method,
                    "baseline_false_negatives": int(base_fn.sum()),
                    "method_false_negatives": int(method_fn.sum()),
                    "recovered_baseline_false_negatives": int((base_fn & ~method_fn).sum()),
                    "new_false_negatives_vs_baseline": int((~base_fn & method_fn).sum()),
                    "false_negative_overlap": int((base_fn & method_fn).sum()),
                }
            )
    return pd.DataFrame(rows).sort_values(["fold", "new_false_negatives_vs_baseline", "method"])


def promotion_decision(
    metrics: pd.DataFrame,
    overlap: pd.DataFrame,
    *,
    baseline_method: str = PRIMARY_ANCHOR,
    min_fold_delta: float = 0.005,
    max_apcer_worse: float = 0.001,
) -> dict[str, Any]:
    fold_metrics = metrics.loc[metrics["fold"].apply(lambda value: isinstance(value, int))].copy()
    candidate_names = sorted(set(fold_metrics["method"]) - {baseline_method})
    combined_metrics = metrics.loc[~metrics["fold"].apply(lambda value: isinstance(value, int))].copy()
    fold_ids = sorted(int(fold) for fold in fold_metrics["fold"].unique())
    candidate_rows: list[dict[str, Any]] = []
    candidate_decisions: dict[str, list[dict[str, Any]]] = {}
    for method in candidate_names:
        decisions: list[dict[str, Any]] = []
        stable = 0
        improved_gate = 0
        improved_any = 0
        for fold in fold_ids:
            baseline = fold_metrics[(fold_metrics["fold"] == fold) & (fold_metrics["method"] == baseline_method)].iloc[0]
            candidate = fold_metrics[(fold_metrics["fold"] == fold) & (fold_metrics["method"] == method)].iloc[0]
            overlap_row = overlap[(overlap["fold"] == fold) & (overlap["method"] == method)].iloc[0]
            freuid_delta = float(baseline["freuid_error_score"]) - float(candidate["freuid_error_score"])
            apcer_delta = float(candidate["apcer_at_1pct_bpcer"]) - float(baseline["apcer_at_1pct_bpcer"])
            is_stable = freuid_delta >= 0.0 and apcer_delta <= max_apcer_worse
            is_improved_gate = is_stable and freuid_delta >= min_fold_delta
            stable += int(is_stable)
            improved_gate += int(is_improved_gate)
            improved_any += int(is_stable and freuid_delta > 0.0)
            decisions.append(
                {
                    "fold": int(fold),
                    "method": method,
                    "baseline_freuid": float(baseline["freuid_error_score"]),
                    "candidate_freuid": float(candidate["freuid_error_score"]),
                    "freuid_delta": freuid_delta,
                    "baseline_apcer": float(baseline["apcer_at_1pct_bpcer"]),
                    "candidate_apcer": float(candidate["apcer_at_1pct_bpcer"]),
                    "apcer_delta": apcer_delta,
                    "new_false_negatives_vs_baseline": int(overlap_row["new_false_negatives_vs_baseline"]),
                    "stable": bool(is_stable),
                    "improved_by_gate": bool(is_improved_gate),
                }
            )
        combined_delta = float("nan")
        combined_freuid = float("nan")
        combined_apcer = float("nan")
        combined = combined_metrics[combined_metrics["method"] == method]
        combined_baseline = combined_metrics[combined_metrics["method"] == baseline_method]
        if not combined.empty and not combined_baseline.empty:
            combined_freuid = float(combined.iloc[0]["freuid_error_score"])
            combined_apcer = float(combined.iloc[0]["apcer_at_1pct_bpcer"])
            combined_delta = float(combined_baseline.iloc[0]["freuid_error_score"]) - combined_freuid
        candidate_rows.append(
            {
                "method": method,
                "stable_folds": stable,
                "improved_gate_folds": improved_gate,
                "improved_any_folds": improved_any,
                "required_folds": len(fold_ids),
                "combined_freuid": combined_freuid,
                "combined_apcer": combined_apcer,
                "combined_freuid_delta": combined_delta,
            }
        )
        candidate_decisions[method] = decisions

    candidate_summary = pd.DataFrame(candidate_rows)
    stable_candidates = candidate_summary[
        (candidate_summary["stable_folds"] == candidate_summary["required_folds"])
        & (candidate_summary["combined_freuid_delta"].fillna(0.0) > 0.0)
    ].copy()
    if stable_candidates.empty:
        selected = candidate_summary.sort_values(
            ["stable_folds", "combined_freuid_delta", "combined_freuid"],
            ascending=[False, False, True],
        ).iloc[0]
        verdict = "reject_or_refine_tta"
    else:
        selected = stable_candidates.sort_values(
            ["improved_gate_folds", "combined_freuid_delta", "combined_freuid"],
            ascending=[False, False, True],
        ).iloc[0]
        if int(selected["improved_gate_folds"]) == int(selected["required_folds"]):
            verdict = "promote_to_full_oof"
        elif int(selected["improved_any_folds"]) == int(selected["required_folds"]):
            verdict = "promote_to_full_oof_near_gate"
        else:
            verdict = "stable_but_gain_below_gate"
    selected_method = str(selected["method"])
    decisions = candidate_decisions[selected_method]
    return {
        "verdict": verdict,
        "baseline_method": baseline_method,
        "selected_method": selected_method,
        "fold_decisions": decisions,
        "stable_folds": int(selected["stable_folds"]),
        "improved_gate_folds": int(selected["improved_gate_folds"]),
        "improved_any_folds": int(selected["improved_any_folds"]),
        "required_folds": int(selected["required_folds"]),
        "combined_freuid": float(selected["combined_freuid"]),
        "combined_apcer": float(selected["combined_apcer"]),
        "combined_freuid_delta": float(selected["combined_freuid_delta"]),
        "candidate_summary": candidate_rows,
        "min_fold_delta": min_fold_delta,
        "max_apcer_worse": max_apcer_worse,
    }


def dataframe_to_markdown(frame: pd.DataFrame, max_rows: int = 40) -> str:
    if frame.empty:
        return "_No rows._"
    view = frame.head(max_rows).copy()
    for col in view.columns:
        if pd.api.types.is_float_dtype(view[col]):
            view[col] = view[col].map(lambda value: "" if pd.isna(value) else f"{float(value):.6f}")
    view = view.astype(str)
    header = "| " + " | ".join(str(column) for column in view.columns) + " |"
    separator = "| " + " | ".join("---" for _ in view.columns) + " |"
    rows = ["| " + " | ".join(str(value).replace("|", "\\|") for value in row) + " |" for row in view.to_numpy()]
    return "\n".join([header, separator, *rows])


def _validate_public_fold_frame(frame: pd.DataFrame, path: Path) -> pd.DataFrame:
    required = {"id", "score_1", "score_2", "score_3", "score_4", "score_5"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{path} missing columns: {sorted(missing)}")
    if frame["id"].duplicated().any():
        raise ValueError(f"{path} contains duplicate ids.")
    return frame[["id", "score_1", "score_2", "score_3", "score_4", "score_5"]].copy()


def build_public_candidate_scores(
    e002_public: pd.DataFrame,
    e005d_public: pd.DataFrame,
    e005d_tta_public: pd.DataFrame,
    params: dict[str, Any],
) -> pd.DataFrame:
    merged = e002_public.merge(e005d_public, on="id", how="inner", suffixes=("_e002", "_e005d"), validate="one_to_one")
    merged = merged.merge(e005d_tta_public, on="id", how="inner", validate="one_to_one")
    fold_scores = []
    platt = params["calibration"]["per_fold_platt"]
    for fold in range(5):
        score_col = f"score_{fold + 1}"
        e002 = merged[f"{score_col}_e002"].to_numpy(dtype=float)
        e005d_original = merged[f"{score_col}_e005d"].to_numpy(dtype=float)
        e005d_center = merged[score_col].to_numpy(dtype=float)
        e005d_mean = 0.5 * (e005d_original + e005d_center)
        e002_cal = apply_platt_dict(e002, platt["score_E002_original"][str(fold)])
        e005d_cal = apply_platt_dict(
            e005d_mean,
            platt["score_E005d_original_plus_center_crop_0p95_mean"][str(fold)],
        )
        fold_scores.append(0.5 * (e002_cal + e005d_cal))
    score_array = np.vstack(fold_scores).mean(axis=0)
    if not np.all(np.isfinite(score_array)):
        raise ValueError("Public candidate contains non-finite scores.")
    return pd.DataFrame({"id": merged["id"].astype(str), "score": score_array})


def build_public_stub(sample_submission: Path, resolution_csv: Path, predictions: pd.DataFrame, output_path: Path) -> dict[str, int]:
    sample = pd.read_csv(sample_submission, dtype={"id": str})
    resolution = pd.read_csv(resolution_csv, dtype={"id": str, "status": str})
    predictions = predictions.copy()
    predictions["id"] = predictions["id"].astype(str)
    available_ids = set(resolution.loc[resolution["status"].isin(AVAILABLE_TEST_STATUSES), "id"])
    prediction_ids = set(predictions["id"])
    missing = available_ids - prediction_ids
    extra = prediction_ids - available_ids
    if missing:
        raise RuntimeError(f"Missing predictions for {len(missing)} available public-test ids.")
    if extra:
        raise RuntimeError(f"Unexpected predictions for {len(extra)} ids not marked available.")
    pred_map = dict(zip(predictions["id"], predictions["score"]))
    output = sample[["id"]].copy()
    output["label"] = output["id"].map(pred_map).fillna(0.0).astype(float)
    if output["id"].tolist() != sample["id"].tolist():
        raise RuntimeError("Submission id order does not match sample submission.")
    if not np.isfinite(output["label"]).all() or not ((output["label"] >= 0) & (output["label"] <= 1)).all():
        raise RuntimeError("Submission scores must be finite and in [0, 1].")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False)
    return {
        "rows": int(len(output)),
        "available_public_test_ids": int(len(available_ids)),
        "unavailable_test_placeholder_ids": int(len(output) - len(available_ids)),
    }


def build_public_candidate(output_dir: Path, report_dir: Path, submission_path: Path) -> dict[str, Any]:
    e002_path = Path("outputs/predictions") / E002_ID / "public_test_predictions_with_folds.csv"
    e005d_path = Path("outputs/predictions") / E005D_ID / "public_test_predictions_with_folds.csv"
    e005d_tta_path = output_dir / "public_E005d_center_crop_0p95_predictions_with_folds.csv"
    params_path = report_dir / "tta_params.json"
    e002_public = _validate_public_fold_frame(pd.read_csv(e002_path, dtype={"id": str}), e002_path)
    e005d_public = _validate_public_fold_frame(pd.read_csv(e005d_path, dtype={"id": str}), e005d_path)
    e005d_tta_public = _validate_public_fold_frame(pd.read_csv(e005d_tta_path, dtype={"id": str}), e005d_tta_path)
    params = json.loads(params_path.read_text(encoding="utf-8"))
    predictions = build_public_candidate_scores(e002_public, e005d_public, e005d_tta_public, params)
    prediction_path = output_dir / "E002_original_E005d_tta_center_crop_0p95_public_predictions.csv"
    predictions.to_csv(prediction_path, index=False)
    stats = build_public_stub(
        Path("data/sample_submission.csv"),
        Path("reports/test_id_resolution.csv"),
        predictions,
        submission_path,
    )
    summary = {
        "method": "E002_original_E005d_tta_center_crop_0p95",
        "prediction_path": str(prediction_path),
        "submission_path": str(submission_path),
        "score_direction": "higher_score_means_more_fraudulent",
        "score_min": float(predictions["score"].min()),
        "score_mean": float(predictions["score"].mean()),
        "score_max": float(predictions["score"].max()),
        **stats,
    }
    (report_dir / "public_candidate_summary.json").write_text(
        json.dumps(summary, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    return summary


def write_report(
    *,
    report_dir: Path,
    output_dir: Path,
    info: dict[str, Any],
    metrics: pd.DataFrame,
    overlap: pd.DataFrame,
    decision: dict[str, Any],
    calibration: dict[str, Any],
) -> Path:
    report_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "tta_metrics.csv"
    overlap_path = output_dir / "tta_error_overlap.csv"
    params_path = report_dir / "tta_params.json"
    report_path = report_dir / "tta_decision.md"
    metrics.to_csv(metrics_path, index=False)
    overlap.to_csv(overlap_path, index=False)
    params_path.write_text(
        json.dumps({"info": info, "decision": decision, "calibration": calibration}, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    fold_metrics = metrics.loc[metrics["fold"].apply(lambda value: isinstance(value, int))]
    best = fold_metrics.sort_values(["fold", "freuid_error_score", "apcer_at_1pct_bpcer"]).groupby("fold", group_keys=False).head(10)
    lines = [
        "# E017 Deterministic TTA Probe",
        "",
        f"- verdict: `{decision['verdict']}`",
        f"- baseline: `{decision['baseline_method']}`",
        f"- selected method: `{decision['selected_method']}`",
        f"- selected combined FREUID delta: `{decision['combined_freuid_delta']:.6f}`",
        f"- rows: `{info['rows']}`",
        f"- folds: `{info['folds']}`",
        f"- views: `{info['views']}`",
        f"- E014 available: `{info['e014_available']}`",
        "",
        "## Fold Decisions",
        "",
        dataframe_to_markdown(pd.DataFrame(decision["fold_decisions"]), max_rows=10),
        "",
        "## Best Metrics By Fold",
        "",
        dataframe_to_markdown(
            best[["method", "fold", "freuid_error_score", "audet", "apcer_at_1pct_bpcer", "auc_secondary"]],
            max_rows=50,
        ),
        "",
        "## Error Overlap Preview",
        "",
        dataframe_to_markdown(overlap.sort_values(["fold", "new_false_negatives_vs_baseline", "method"]).head(50)),
        "",
        "## Artifacts",
        "",
        f"- Metrics: `{metrics_path}`",
        f"- Error overlap: `{overlap_path}`",
        f"- Params: `{params_path}`",
    ]
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    score = subparsers.add_parser("score", help="Score deterministic TTA views.")
    score.add_argument("--folds", type=int, nargs="+", default=[0])
    score.add_argument("--models", choices=sorted(MODEL_IDS), nargs="+", default=["E002", "E005d"])
    score.add_argument("--views", nargs="+", default=list(DEFAULT_VIEWS))
    score.add_argument("--include-hflip", action="store_true")
    score.add_argument("--output-dir", type=Path, default=Path("outputs") / "predictions" / EXPERIMENT)
    score.add_argument("--batch-size", type=int, default=None)
    score.add_argument("--num-workers", type=int, default=0)
    score.add_argument("--max-rows", type=int, default=None)
    score.add_argument("--max-batches", type=int, default=None)
    score.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    score.add_argument("--force", action="store_true")

    score_public = subparsers.add_parser("score-public", help="Score a TTA view on available public-test IDs.")
    score_public.add_argument("--model", choices=sorted(MODEL_IDS), default="E005d")
    score_public.add_argument("--view", default="center_crop_0p95")
    score_public.add_argument("--output-dir", type=Path, default=Path("outputs") / "predictions" / EXPERIMENT)
    score_public.add_argument("--batch-size", type=int, default=None)
    score_public.add_argument("--num-workers", type=int, default=0)
    score_public.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    score_public.add_argument("--force", action="store_true")

    diagnose = subparsers.add_parser("diagnose", help="Evaluate TTA fusions against the current anchor.")
    diagnose.add_argument("--folds", type=int, nargs="+", default=[0])
    diagnose.add_argument("--views", nargs="+", default=list(DEFAULT_VIEWS))
    diagnose.add_argument("--include-hflip", action="store_true")
    diagnose.add_argument("--output-dir", type=Path, default=Path("outputs") / "predictions" / EXPERIMENT)
    diagnose.add_argument("--report-dir", type=Path, default=Path("reports") / EXPERIMENT)
    diagnose.add_argument("--min-fold-delta", type=float, default=0.005)
    diagnose.add_argument("--max-apcer-worse", type=float, default=0.001)

    public_candidate = subparsers.add_parser("build-public-candidate", help="Build calibrated public prediction and stub for the practical no-E014 candidate.")
    public_candidate.add_argument("--output-dir", type=Path, default=Path("outputs") / "predictions" / EXPERIMENT)
    public_candidate.add_argument("--report-dir", type=Path, default=Path("reports") / EXPERIMENT)
    public_candidate.add_argument(
        "--submission",
        type=Path,
        default=Path("outputs") / "submissions" / "E017_tta_E002_original_E005d_center_crop_public_stub.csv",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "score":
        views = list(args.views)
        if getattr(args, "include_hflip", False) and HFLIP_VIEW not in views:
            views.append(HFLIP_VIEW)
        summaries = []
        for fold in args.folds:
            for model_key in args.models:
                for view in views:
                    if view == "original":
                        continue
                    summaries.append(
                        score_fold_view(
                            model_key=model_key,
                            fold=int(fold),
                            view=view,
                            output_dir=args.output_dir,
                            batch_size=args.batch_size,
                            num_workers=args.num_workers,
                            max_rows=args.max_rows,
                            max_batches=args.max_batches,
                            device_name=args.device,
                            force=args.force,
                        )
                    )
        args.output_dir.mkdir(parents=True, exist_ok=True)
        summary_path = args.output_dir / "score_summary.json"
        summary_path.write_text(json.dumps(summaries, indent=2, default=str) + "\n", encoding="utf-8")
        print(f"score_summary={summary_path}")
        return

    if args.command == "score-public":
        summary = score_public_view(
            model_key=args.model,
            view=args.view,
            output_dir=args.output_dir,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            device_name=args.device,
            force=args.force,
        )
        print(f"public_score={summary['path']}")
        return

    if args.command == "build-public-candidate":
        summary = build_public_candidate(args.output_dir, args.report_dir, args.submission)
        print(f"public_predictions={summary['prediction_path']}")
        print(f"submission={summary['submission_path']}")
        return

    views = list(args.views)
    if getattr(args, "include_hflip", False) and HFLIP_VIEW not in views:
        views.append(HFLIP_VIEW)
    frame, info = load_diagnostic_frame(args.output_dir, [int(fold) for fold in args.folds], views)
    candidates, calibration = candidate_scores(frame, views)
    metrics = evaluate_candidates(frame, candidates)
    overlap = error_overlap(frame, candidates)
    decision = promotion_decision(
        metrics,
        overlap,
        min_fold_delta=float(args.min_fold_delta),
        max_apcer_worse=float(args.max_apcer_worse),
    )
    report_path = write_report(
        report_dir=args.report_dir,
        output_dir=args.output_dir,
        info=info,
        metrics=metrics,
        overlap=overlap,
        decision=decision,
        calibration=calibration,
    )
    print(f"Verdict: {decision['verdict']}")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
