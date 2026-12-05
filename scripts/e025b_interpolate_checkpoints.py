#!/usr/bin/env python
from __future__ import annotations

import argparse
import copy
import io
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from freuid.checkpoints.interpolation import (
    CheckpointCompatibilityError,
    assert_compatible_state_dicts,
    interpolate_state_dicts,
    recalibrate_batchnorm,
    reset_batchnorm_statistics,
)
from freuid.embeddings.e005d_embeddings import split_frame
from freuid.metrics.freuid import score_metrics
from freuid.pipeline import binary_auc, build_dataset, build_model, build_transforms, load_yaml, transform_config
from scripts.e025b_checkpoint_audit import checkpoint_path, config_path, markdown_table, payload_state_dict


EXPERIMENT_ID = "E025B_e002_e005d_checkpoint_interpolation"

def log(message: str) -> None:
    print(f"[E025B] {message}", flush=True)


def seed_everything(seed: int) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def alpha_label(alpha: float) -> str:
    return f"a{float(alpha):.2f}".replace(".", "p")


def metric_row(labels: np.ndarray, scores: np.ndarray) -> dict[str, Any]:
    metrics = score_metrics(labels, scores)
    threshold = float(metrics.threshold_at_1pct_bpcer)
    fraud = labels == 1
    genuine = labels == 0
    predictions = scores >= threshold
    return {
        "rows": int(len(labels)),
        "positives": int(fraud.sum()),
        "negatives": int(genuine.sum()),
        "freuid_error_score": float(metrics.freuid_error_score),
        "audet": float(metrics.audet),
        "apcer_at_1pct_bpcer": float(metrics.apcer_at_1pct_bpcer),
        "bpcer_at_threshold": float(metrics.bpcer_at_threshold),
        "threshold_at_1pct_bpcer": threshold,
        "auc_secondary": float(binary_auc(labels, scores)),
        "false_negatives": int((fraud & ~predictions).sum()),
        "false_positives": int((genuine & predictions).sum()),
        "score_mean": float(np.mean(scores)),
        "score_std": float(np.std(scores)),
        "score_p01": float(np.quantile(scores, 0.01)),
        "score_p50": float(np.quantile(scores, 0.50)),
        "score_p99": float(np.quantile(scores, 0.99)),
    }


def error_overlap(labels: np.ndarray, anchor_scores: np.ndarray, candidate_scores: np.ndarray) -> dict[str, int]:
    labels = np.asarray(labels, dtype=int)
    anchor_scores = np.asarray(anchor_scores, dtype=float)
    candidate_scores = np.asarray(candidate_scores, dtype=float)
    anchor_threshold = score_metrics(labels, anchor_scores).threshold_at_1pct_bpcer
    candidate_threshold = score_metrics(labels, candidate_scores).threshold_at_1pct_bpcer
    fraud = labels == 1
    anchor_fn = fraud & ~(anchor_scores >= anchor_threshold)
    candidate_fn = fraud & ~(candidate_scores >= candidate_threshold)
    return {
        "anchor_false_negatives": int(anchor_fn.sum()),
        "method_false_negatives": int(candidate_fn.sum()),
        "recovered_anchor_false_negatives": int((anchor_fn & ~candidate_fn).sum()),
        "new_false_negatives_vs_anchor": int((~anchor_fn & candidate_fn & fraud).sum()),
        "false_negative_overlap": int((anchor_fn & candidate_fn).sum()),
    }


def correlation_rows(frame: pd.DataFrame, baseline: pd.DataFrame, baseline_name: str) -> dict[str, float]:
    merged = frame.merge(baseline[["id", "fold", "label", "score"]], on=["id", "fold", "label"], suffixes=("", "_baseline"), validate="one_to_one")
    return {
        f"pearson_with_{baseline_name}": float(merged["score"].corr(merged["score_baseline"], method="pearson")),
        f"spearman_with_{baseline_name}": float(merged["score"].corr(merged["score_baseline"], method="spearman")),
    }


def endpoint_config(config: dict[str, Any], endpoint_key: str, fold: int) -> dict[str, Any]:
    return load_yaml(config_path(config["models"][endpoint_key], fold))


def endpoint_payload(config: dict[str, Any], endpoint_key: str, fold: int) -> tuple[Path, dict[str, Any], dict[str, torch.Tensor]]:
    path = checkpoint_path(config["models"][endpoint_key], fold)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    return path, payload, payload_state_dict(payload, path)


def fold_frame(config: dict[str, Any], fold: int, role: str, max_rows: int | None = None) -> pd.DataFrame:
    frame = split_frame(config, int(fold), role).reset_index(drop=True)
    expected_role = "valid" if role == "validation" else role
    if "role" in frame.columns and not frame["role"].astype(str).eq(expected_role).all():
        raise ValueError(f"fold {fold} {role} split includes unexpected role rows")
    if frame["id"].astype(str).duplicated().any():
        raise ValueError(f"fold {fold} {role} contains duplicate IDs")
    if max_rows is not None:
        frame = frame.head(int(max_rows)).reset_index(drop=True)
    return frame


def make_loader(config: dict[str, Any], frame: pd.DataFrame, *, batch_size: int, num_workers: int) -> DataLoader:
    _, evaluation_transform = build_transforms(int(config["model"]["image_size"]), transform_config(config))
    dataset = build_dataset(frame, Path(config["data"]["root"]), evaluation_transform, require_label=True, config=config)
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=False,
        num_workers=int(num_workers),
        pin_memory=torch.cuda.is_available(),
        persistent_workers=bool(num_workers > 0),
    )


def load_model(config: dict[str, Any], state_dict: dict[str, torch.Tensor], device: torch.device) -> torch.nn.Module:
    model, _deviations, _metadata = build_model(config)
    model.load_state_dict(state_dict, strict=True)
    model.to(device).eval()
    return model


@torch.no_grad()
def predict(model: torch.nn.Module, loader: DataLoader, device: torch.device, amp: bool, fold: int) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    model.eval()
    for batch in tqdm(loader, desc=f"fold {fold} prediction", unit="batch", dynamic_ncols=True):
        images = batch["image"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=bool(amp and device.type == "cuda")):
            logits = model(images).reshape(-1)
        scores = torch.sigmoid(logits).float().cpu().numpy()
        logits_np = logits.float().cpu().numpy()
        labels = batch["label"].detach().cpu().numpy().astype(int)
        for image_id, label, score, logit in zip(batch["id"], labels, scores, logits_np):
            rows.append({"id": str(image_id), "fold": int(fold), "label": int(label), "score": float(score), "logit": float(logit)})
    output = pd.DataFrame(rows)
    if output.empty or output["id"].duplicated().any() or not np.isfinite(output[["score", "logit"]]).all().all():
        raise ValueError("prediction output has duplicate IDs, no rows, or non-finite scores")
    return output


def save_checkpoint(path: Path, state_dict: dict[str, torch.Tensor], metadata: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": state_dict, "metadata": metadata}, path)


def load_saved_state(path: Path) -> dict[str, torch.Tensor]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    return payload_state_dict(payload, path)


def assert_prediction_reproducibility(first: pd.DataFrame, second: pd.DataFrame, *, context: str, atol: float = 1e-7) -> None:
    if not first["id"].equals(second["id"]):
        raise ValueError(f"{context}: checkpoint reload changed validation row order")
    if not np.allclose(first["score"], second["score"], atol=atol, rtol=0.0):
        raise ValueError(f"{context}: checkpoint reload changed scores")


def endpoint_oof(config: dict[str, Any], endpoint_key: str, fold: int) -> pd.DataFrame:
    path = Path(str(config["models"][endpoint_key]["oof_template"]).format(fold=int(fold)))
    frame = pd.read_csv(path, dtype={"id": str})[["id", "fold", "label", "score"]]
    # Legacy endpoint OOF files persisted probabilities only. The endpoint
    # reproduction control compares scores, but retaining a finite logit keeps
    # this frame compatible with the prediction artifact schema.
    clipped_scores = frame["score"].to_numpy(dtype=float).clip(1e-7, 1.0 - 1e-7)
    frame["logit"] = np.log(clipped_scores / (1.0 - clipped_scores))
    if frame["id"].duplicated().any():
        raise ValueError(f"duplicate IDs in endpoint OOF: {path}")
    return frame


def endpoint_reproduction(reference: pd.DataFrame, predicted: pd.DataFrame, *, name: str, config: dict[str, Any]) -> dict[str, Any]:
    merged = reference.merge(predicted, on=["id", "fold", "label"], suffixes=("_reference", "_predicted"), validate="one_to_one")
    if len(merged) != len(reference):
        raise ValueError(f"{name}: endpoint reproduction row mismatch")
    error = np.abs(merged["score_reference"] - merged["score_predicted"])
    spearman = float(merged["score_reference"].corr(merged["score_predicted"], method="spearman"))
    result = {
        "max_abs_prediction_error": float(error.max()),
        "mean_abs_prediction_error": float(error.mean()),
        "score_spearman": spearman,
        "reference_metrics": metric_row(merged["label"].to_numpy(int), merged["score_reference"].to_numpy(float)),
        "predicted_metrics": metric_row(merged["label"].to_numpy(int), merged["score_predicted"].to_numpy(float)),
    }
    limits = config["evaluation"]
    if result["max_abs_prediction_error"] > float(limits["endpoint_max_abs_prediction_error"]) or spearman < float(limits["endpoint_min_spearman"]):
        raise ValueError(f"{name}: material endpoint reproduction failure: {result}")
    return result


def parameter_snapshot(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {name: parameter.detach().cpu().clone() for name, parameter in model.named_parameters()}


def assert_parameters_unchanged(model: torch.nn.Module, before: dict[str, torch.Tensor]) -> None:
    changed = [name for name, parameter in model.named_parameters() if not torch.equal(before[name], parameter.detach().cpu())]
    if changed:
        raise RuntimeError(f"BatchNorm recalibration changed model parameters: {changed[:5]}")


def create_variant(
    *,
    config: dict[str, Any],
    fold: int,
    alpha: float,
    policy: str,
    train_frame: pd.DataFrame | None,
    valid_frame: pd.DataFrame,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    calibration_batch_size: int,
    checkpoint_root: Path,
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any]]:
    base_config = endpoint_config(config, "endpoint_a", fold)
    _, _payload_a, state_a = endpoint_payload(config, "endpoint_a", fold)
    _, _payload_b, state_b = endpoint_payload(config, "endpoint_b", fold)
    assert_compatible_state_dicts(state_a, state_b)
    state = interpolate_state_dicts(state_a, state_b, alpha, integer_policy=config["interpolation"]["integer_policy"])
    model = load_model(base_config, state, device)
    calibration_info: dict[str, Any] = {
        "fold": int(fold), "alpha": float(alpha), "bn_policy": policy, "rows": 0, "batches": 0,
        "batchnorm_modules": 0, "changed_running_statistics": 0, "runtime_seconds": 0.0, "peak_gpu_memory_gb": 0.0,
    }
    if policy == "recalibrated":
        if train_frame is None:
            raise ValueError("recalibrated policy requires a fold-training frame")
        if set(train_frame["id"].astype(str)) & set(valid_frame["id"].astype(str)):
            raise ValueError(f"fold {fold}: validation IDs entered BatchNorm recalibration")
        reset_count = reset_batchnorm_statistics(model)
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        before = parameter_snapshot(model)
        calibration_loader = make_loader(base_config, train_frame, batch_size=calibration_batch_size, num_workers=num_workers)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        started = time.time()
        result = recalibrate_batchnorm(model, tqdm(calibration_loader, desc=f"fold {fold} BN recalibration", unit="batch", dynamic_ncols=True), device, amp=bool(config["batchnorm_recalibration"]["amp"]))
        assert_parameters_unchanged(model, before)
        if result.changed_running_statistics <= 0:
            raise RuntimeError("BatchNorm recalibration did not change any running statistics")
        calibration_info.update(
            {
                "rows": result.rows,
                "batches": result.batches,
                "batchnorm_modules": max(reset_count, result.batchnorm_modules),
                "changed_running_statistics": result.changed_running_statistics,
                "runtime_seconds": float(time.time() - started),
                "peak_gpu_memory_gb": float(torch.cuda.max_memory_allocated(device) / 1024**3) if device.type == "cuda" else 0.0,
            }
        )
    elif policy != "direct":
        raise ValueError(f"unknown BatchNorm policy: {policy}")

    variant = f"{alpha_label(alpha)}_{policy}"
    checkpoint_path = checkpoint_root / f"fold{fold}_{variant}.pt"
    payload_metadata = {"fold": int(fold), "alpha": float(alpha), "bn_policy": policy}
    persist_checkpoint = policy == "recalibrated"
    if persist_checkpoint:
        save_checkpoint(checkpoint_path, model.state_dict(), payload_metadata)
        reloaded_state = load_saved_state(checkpoint_path)
        checkpoint_reference = str(checkpoint_path)
    else:
        serialized = io.BytesIO()
        torch.save({"model_state_dict": model.state_dict(), "metadata": payload_metadata}, serialized)
        serialized.seek(0)
        reloaded_state = payload_state_dict(torch.load(serialized, map_location="cpu", weights_only=False), Path("in_memory_direct_checkpoint"))
        checkpoint_reference = "in_memory_serialization_roundtrip"
    valid_loader = make_loader(base_config, valid_frame, batch_size=batch_size, num_workers=num_workers)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.time()
    first = predict(model, valid_loader, device, bool(config["evaluation"]["amp"]), fold)
    runtime_seconds = float(time.time() - started)
    peak_gb = float(torch.cuda.max_memory_allocated(device) / 1024**3) if device.type == "cuda" else 0.0
    reloaded_model = load_model(base_config, reloaded_state, device)
    second = predict(reloaded_model, valid_loader, device, bool(config["evaluation"]["amp"]), fold)
    assert_prediction_reproducibility(first, second, context=f"fold{fold} {variant}")
    first["variant"] = variant
    first["alpha"] = float(alpha)
    first["bn_policy"] = policy
    first["evaluation_runtime_seconds"] = runtime_seconds
    first["evaluation_peak_gpu_memory_gb"] = peak_gb
    evaluation_info = {"runtime_seconds": runtime_seconds, "peak_gpu_memory_gb": peak_gb, "checkpoint_path": checkpoint_reference}
    log(f"fold {fold} | {variant} | complete | calibration={calibration_info['runtime_seconds']:.1f}s | evaluation={runtime_seconds:.1f}s")
    return first, calibration_info, evaluation_info


def load_e024c_reference(folds: tuple[int, ...]) -> pd.DataFrame:
    from scripts.e026_evaluate import load_e017_anchor_scores, load_existing_e024c_frame

    anchor = load_e017_anchor_scores(folds)
    frame = load_existing_e024c_frame(Path("outputs/predictions/E024B_generalized_patchcore_e005d_features"), folds, anchor)
    return frame[["id", "fold", "label", "candidate_score"]].rename(columns={"candidate_score": "score"})


def candidate_reports(
    predictions: dict[str, list[pd.DataFrame]],
    e005d_reference: pd.DataFrame,
    e002_reference: pd.DataFrame,
    e024c_reference: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame]]:
    fold_rows: list[dict[str, Any]] = []
    correlation_rows: list[dict[str, Any]] = []
    overlap_rows: list[dict[str, Any]] = []
    combined: dict[str, pd.DataFrame] = {}
    for variant, frames in predictions.items():
        merged = pd.concat(frames, ignore_index=True).sort_values(["fold", "id"]).reset_index(drop=True)
        combined[variant] = merged
        alpha = float(merged["alpha"].iloc[0]) if "alpha" in merged else math.nan
        policy = str(merged["bn_policy"].iloc[0]) if "bn_policy" in merged else "endpoint"
        for fold, group in merged.groupby("fold", sort=True):
            labels = group["label"].to_numpy(dtype=int)
            scores = group["score"].to_numpy(dtype=float)
            fold_rows.append(
                {
                    "variant": variant,
                    "alpha": alpha,
                    "bn_policy": policy,
                    "fold": int(fold),
                    "runtime_seconds": float(group["evaluation_runtime_seconds"].iloc[0]) if "evaluation_runtime_seconds" in group else math.nan,
                    "peak_gpu_memory_gb": float(group["evaluation_peak_gpu_memory_gb"].iloc[0]) if "evaluation_peak_gpu_memory_gb" in group else math.nan,
                    **metric_row(labels, scores),
                }
            )
            e005d = e005d_reference.loc[e005d_reference["fold"].eq(int(fold))]
            e002 = e002_reference.loc[e002_reference["fold"].eq(int(fold))]
            e024c = e024c_reference.loc[e024c_reference["fold"].eq(int(fold))]
            candidate = group[["id", "fold", "label", "score"]]
            for name, baseline in (("e005d", e005d), ("e002", e002)):
                correlation_rows.append({"variant": variant, "alpha": alpha, "bn_policy": policy, "fold": int(fold), "baseline": name, **correlation_rows_for(candidate, baseline)})
            for name, baseline in (("e005d", e005d), ("e024c", e024c)):
                aligned = baseline.merge(candidate, on=["id", "fold", "label"], suffixes=("_baseline", "_candidate"), validate="one_to_one")
                overlap_rows.append({"variant": variant, "alpha": alpha, "bn_policy": policy, "fold": int(fold), "baseline": name, **error_overlap(aligned["label"].to_numpy(int), aligned["score_baseline"].to_numpy(float), aligned["score_candidate"].to_numpy(float))})
        labels = merged["label"].to_numpy(dtype=int)
        fold_rows.append(
            {
                "variant": variant,
                "alpha": alpha,
                "bn_policy": policy,
                "fold": "decision_all",
                "runtime_seconds": float(merged["evaluation_runtime_seconds"].sum()) if "evaluation_runtime_seconds" in merged else math.nan,
                "peak_gpu_memory_gb": float(merged["evaluation_peak_gpu_memory_gb"].max()) if "evaluation_peak_gpu_memory_gb" in merged else math.nan,
                **metric_row(labels, merged["score"].to_numpy(float)),
            }
        )
    return pd.DataFrame(fold_rows), pd.DataFrame(correlation_rows), pd.DataFrame(overlap_rows), combined


def correlation_rows_for(candidate: pd.DataFrame, baseline: pd.DataFrame) -> dict[str, float]:
    aligned = baseline.merge(candidate, on=["id", "fold", "label"], suffixes=("_baseline", "_candidate"), validate="one_to_one")
    return {
        "pearson": float(aligned["score_candidate"].corr(aligned["score_baseline"], method="pearson")),
        "spearman": float(aligned["score_candidate"].corr(aligned["score_baseline"], method="spearman")),
    }


def decide(metrics: pd.DataFrame, overlaps: pd.DataFrame, config: dict[str, Any]) -> dict[str, Any]:
    reference = metrics.loc[(metrics["variant"].eq("e005d_endpoint")) & metrics["fold"].eq("decision_all")].iloc[0]
    tolerance = float(config["validation"]["fold_freuid_material_tolerance"])
    max_new = int(config["validation"]["max_new_false_negatives"])
    candidates = []
    for alpha in config["interpolation"]["alphas"]:
        variant = f"{alpha_label(float(alpha))}_recalibrated"
        aggregate = metrics.loc[(metrics["variant"].eq(variant)) & metrics["fold"].eq("decision_all")].iloc[0]
        fold_checks = []
        for fold in config["decision_folds"]:
            candidate = metrics.loc[(metrics["variant"].eq(variant)) & metrics["fold"].eq(int(fold))].iloc[0]
            baseline = metrics.loc[(metrics["variant"].eq("e005d_endpoint")) & metrics["fold"].eq(int(fold))].iloc[0]
            one_fraud = 1.0 / max(1, int(baseline["positives"]))
            fold_checks.append(
                {
                    "fold": int(fold),
                    "freuid_safe": bool(float(candidate["freuid_error_score"]) <= float(baseline["freuid_error_score"]) + tolerance),
                    "apcer_safe": bool(float(candidate["apcer_at_1pct_bpcer"]) <= float(baseline["apcer_at_1pct_bpcer"]) + one_fraud + 1e-12),
                }
            )
        overlap = overlaps.loc[(overlaps["variant"].eq(variant)) & overlaps["baseline"].eq("e005d")]
        new_fn = int(overlap["new_false_negatives_vs_anchor"].sum())
        checks = {
            "aggregate_freuid_improves_e005d": bool(float(aggregate["freuid_error_score"]) < float(reference["freuid_error_score"])),
            "aggregate_apcer_improves_e005d": bool(float(aggregate["apcer_at_1pct_bpcer"]) < float(reference["apcer_at_1pct_bpcer"])),
            "fold0_safe": bool(all(item["freuid_safe"] and item["apcer_safe"] for item in fold_checks if item["fold"] == 0)),
            "fold1_safe": bool(all(item["freuid_safe"] and item["apcer_safe"] for item in fold_checks if item["fold"] == 1)),
            "fold4_safe": bool(all(item["freuid_safe"] and item["apcer_safe"] for item in fold_checks if item["fold"] == 4)),
            "new_false_negatives_within_limit": bool(new_fn <= max_new),
        }
        candidates.append({"alpha": float(alpha), "variant": variant, "checks": checks, "fold_checks": fold_checks, "new_false_negatives": new_fn, "aggregate": aggregate.to_dict()})
    passing = [item for item in candidates if all(item["checks"].values())]
    if passing:
        selected = min(passing, key=lambda item: (item["aggregate"]["freuid_error_score"], item["aggregate"]["apcer_at_1pct_bpcer"], item["alpha"]))
        decision = "promote_interpolated_backbone_full_oof"
    else:
        selected = min(candidates, key=lambda item: (item["aggregate"]["freuid_error_score"], item["aggregate"]["apcer_at_1pct_bpcer"], item["alpha"]))
        checks = selected["checks"]
        if not checks["fold1_safe"]:
            decision = "reject_fold1_regression"
        elif not checks["fold4_safe"]:
            decision = "reject_fold4_regression"
        elif not checks["new_false_negatives_within_limit"]:
            decision = "reject_excess_new_false_negatives"
        else:
            decision = "reject_no_safe_fixed_alpha"
    return {"decision": decision, "selected": selected, "candidates": candidates, "run_full_oof": bool(passing), "public_inference_allowed": False}


def run_smoke(config: dict[str, Any], device: torch.device, report_dir: Path, checkpoint_root: Path, prediction_root: Path) -> None:
    fold = int(config["smoke"]["fold"])
    base_config = endpoint_config(config, "endpoint_a", fold)
    train = fold_frame(base_config, fold, "train", int(config["smoke"]["recalibration_rows"]))
    valid = fold_frame(base_config, fold, "valid", int(config["smoke"]["validation_rows"]))
    frame, calibration, evaluation = create_variant(
        config=config,
        fold=fold,
        alpha=float(config["smoke"]["alpha"]),
        policy="recalibrated",
        train_frame=train,
        valid_frame=valid,
        device=device,
        batch_size=min(64, int(config["evaluation"]["batch_size"])),
        num_workers=0,
        calibration_batch_size=min(64, int(config["batchnorm_recalibration"]["batch_size"])),
        checkpoint_root=Path(config["outputs"]["checkpoints"]) / "smoke",
    )
    prediction_root.mkdir(parents=True, exist_ok=True)
    frame.to_csv(prediction_root / "smoke_fold0_a0p50_recalibrated.csv", index=False)
    lines = [
        "# E025B Smoke Report", "", "Smoke metrics are plumbing diagnostics only.", "",
        f"- fold: `{fold}`; alpha: `{config['smoke']['alpha']}`; train-only BN rows: `{calibration['rows']}`; validation rows: `{len(frame)}`",
        f"- BatchNorm modules/statistics changed: `{calibration['batchnorm_modules']}` / `{calibration['changed_running_statistics']}`",
        f"- checkpoint reload prediction reproduction: passed; finite scores: `{bool(np.isfinite(frame[['score', 'logit']]).all().all())}`",
        f"- metric FREUID/AuDET/APCER/AUC: `{metric_row(frame['label'].to_numpy(int), frame['score'].to_numpy(float))['freuid_error_score']:.6f}` / `{metric_row(frame['label'].to_numpy(int), frame['score'].to_numpy(float))['audet']:.6f}` / `{metric_row(frame['label'].to_numpy(int), frame['score'].to_numpy(float))['apcer_at_1pct_bpcer']:.6f}` / `{metric_row(frame['label'].to_numpy(int), frame['score'].to_numpy(float))['auc_secondary']:.6f}`",
        f"- calibration runtime/GPU GiB: `{calibration['runtime_seconds']:.2f}` / `{calibration['peak_gpu_memory_gb']:.3f}`; evaluation runtime/GPU GiB: `{evaluation['runtime_seconds']:.2f}` / `{evaluation['peak_gpu_memory_gb']:.3f}`",
        "- leakage check: train/validation IDs were asserted disjoint before recalibration.",
    ]
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "smoke_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(report_dir / "smoke_report.md")


def run_decision(config: dict[str, Any], device: torch.device, report_dir: Path, prediction_root: Path, oof_root: Path) -> None:
    folds = tuple(int(value) for value in config["decision_folds"])
    predictions: dict[str, list[pd.DataFrame]] = {"e005d_endpoint": [], "e002_endpoint": []}
    calibration_rows: list[dict[str, Any]] = []
    endpoint_rows: list[dict[str, Any]] = []
    e005d_reference_parts = []
    e002_reference_parts = []
    prediction_root.mkdir(parents=True, exist_ok=True)
    log(f"decision sweep starting | folds={list(folds)} | alphas={config['interpolation']['alphas']} | device={device}")
    for fold in folds:
        base_config = endpoint_config(config, "endpoint_a", fold)
        train = fold_frame(base_config, fold, "train")
        valid = fold_frame(base_config, fold, "valid")
        if set(train["id"].astype(str)) & set(valid["id"].astype(str)):
            raise ValueError(f"fold {fold}: train/validation ID leakage before recalibration")
        for endpoint_key, variant in (("endpoint_a", "e005d_endpoint"), ("endpoint_b", "e002_endpoint")):
            endpoint_cfg = endpoint_config(config, endpoint_key, fold)
            _path, _payload, state = endpoint_payload(config, endpoint_key, fold)
            model = load_model(endpoint_cfg, state, device)
            loader = make_loader(endpoint_cfg, valid, batch_size=int(config["evaluation"]["endpoint_reproduction_batch_size"]), num_workers=0)
            frame = predict(model, loader, device, bool(config["evaluation"]["amp"]), fold)
            frame["variant"] = variant
            frame["alpha"] = 0.0 if variant == "e005d_endpoint" else 1.0
            frame["bn_policy"] = "endpoint"
            reference = endpoint_oof(config, endpoint_key, fold)
            endpoint_rows.append({"fold": fold, "variant": variant, **endpoint_reproduction(reference, frame[["id", "fold", "label", "score", "logit"]], name=f"fold{fold} {variant}", config=config)})
            predictions[variant].append(frame)
            frame.to_csv(prediction_root / f"fold{fold}_{variant}.csv", index=False)
            (e005d_reference_parts if variant == "e005d_endpoint" else e002_reference_parts).append(reference)
        for alpha in (float(value) for value in config["interpolation"]["alphas"]):
            for policy in ("direct", "recalibrated"):
                variant = f"{alpha_label(alpha)}_{policy}"
                predictions.setdefault(variant, [])
                frame, calibration, _evaluation = create_variant(
                    config=config,
                    fold=fold,
                    alpha=alpha,
                    policy=policy,
                    train_frame=train if policy == "recalibrated" else None,
                    valid_frame=valid,
                    device=device,
                    batch_size=int(config["evaluation"]["batch_size"]),
                    num_workers=int(config["evaluation"]["num_workers"]),
                    calibration_batch_size=int(config["batchnorm_recalibration"]["batch_size"]),
                    checkpoint_root=Path(config["outputs"]["checkpoints"]) / "decision",
                )
                predictions[variant].append(frame)
                calibration_rows.append(calibration)
                frame.to_csv(prediction_root / f"fold{fold}_{variant}.csv", index=False)

    e005d_reference = pd.concat(e005d_reference_parts, ignore_index=True)
    e002_reference = pd.concat(e002_reference_parts, ignore_index=True)
    e024c_reference = load_e024c_reference(folds)
    metrics, correlations, overlaps, combined = candidate_reports(predictions, e005d_reference, e002_reference, e024c_reference)
    decision = decide(metrics, overlaps, config)
    report_dir.mkdir(parents=True, exist_ok=True)
    oof_root.mkdir(parents=True, exist_ok=True)
    for variant, frame in combined.items():
        frame.to_csv(oof_root / f"{variant}_decision_oof.csv", index=False)
    metrics.to_csv(report_dir / "fold_metrics.csv", index=False)
    aggregate = metrics.loc[metrics["fold"].eq("decision_all")].copy()
    aggregate.to_csv(report_dir / "aggregate_metrics.csv", index=False)
    correlations.to_csv(report_dir / "score_correlations.csv", index=False)
    overlaps.to_csv(report_dir / "error_overlap.csv", index=False)
    pd.DataFrame(calibration_rows).to_csv(report_dir / "batchnorm_recalibration.csv", index=False)
    pd.DataFrame(endpoint_rows).to_json(report_dir / "endpoint_reproduction.json", orient="records", indent=2)
    (report_dir / "decision.json").write_text(json.dumps(decision, indent=2, default=float) + "\n", encoding="utf-8")
    report_lines = [
        "# E025B Decision Folds Report", "", f"Decision: `{decision['decision']}`.", "",
        "## Aggregate Fixed-Alpha Table", "", markdown_table(aggregate), "",
        "## Gate", "", "```json", json.dumps(decision, indent=2, default=float), "```", "",
        "## Endpoint Reproduction", "", "```json", json.dumps(endpoint_rows, indent=2, default=float), "```", "",
        "Direct BatchNorm-stat interpolation is diagnostic only. Recalibrated variants are the promotion candidates. No public inference or submission was run.",
    ]
    (report_dir / "decision_folds_report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    final_lines = [
        "# E025B Final Report", "", f"Final decision: `{decision['decision']}`.", "",
        "Implemented strict full-state E005d/E002 interpolation with float32 arithmetic, reset BatchNorm counters, direct-stat diagnostics, and fold-train-only BatchNorm recalibration. Original endpoint checkpoints were not modified.", "",
        "## Aggregate Metrics", "", markdown_table(aggregate), "",
        "## Error Overlap", "", markdown_table(overlaps), "",
        "## BatchNorm Recalibration", "", markdown_table(pd.DataFrame(calibration_rows)), "",
        "## What Did Not Run", "", "Folds 2/3, full five-fold OOF, E025B2 PatchCore rebuild, public inference, submission generation, and Kaggle submission were not run unless the fixed-alpha gate promoted a candidate.",
    ]
    (report_dir / "final_report.md").write_text("\n".join(final_lines) + "\n", encoding="utf-8")
    log("decision sweep complete")
    print(json.dumps(decision, indent=2, default=float), flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run E025B checkpoint interpolation smoke or decision folds.")
    parser.add_argument("--config", type=Path, default=Path("configs/E025B_e002_e005d_checkpoint_interpolation.yaml"))
    parser.add_argument("--mode", choices=["smoke", "decision"], required=True)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = parser.parse_args(argv)
    config = load_yaml(args.config)
    seed_everything(int(config["experiment"]["seed"]))
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    report_dir = Path(config["outputs"]["reports"])
    if args.mode == "smoke":
        run_smoke(config, device, report_dir, Path(config["outputs"]["checkpoints"]), Path(config["outputs"]["predictions"]))
    else:
        run_decision(config, device, report_dir, Path(config["outputs"]["predictions"]), Path(config["outputs"]["oof"]))


if __name__ == "__main__":
    main()
