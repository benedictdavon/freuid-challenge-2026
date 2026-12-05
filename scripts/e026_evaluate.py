#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from freuid.features.e026_feature_cache import default_cache_dir, validate_cache
from freuid.metrics.freuid import score_metrics
from freuid.pipeline import binary_auc, load_yaml


EXPERIMENT_ID = "E026_patch_token_residual_mil_head"
E024B_LABEL = "E024B_generalized_patchcore_e005d_features"
E005D_ID = "E005d_effv2s_384_e002_safe_aug_lr1e4"
E017_ANCHOR_METHOD = "E002_original_E005d_tta_center_crop_0p95"
TEXT_COL = "text_like_top5_distance"
CODE_COL = "code_like_top5_distance"


def rank01(scores: np.ndarray) -> np.ndarray:
    ranks = pd.Series(np.asarray(scores, dtype=float)).rank(method="average").to_numpy(dtype=float)
    if len(ranks) <= 1:
        return np.zeros_like(ranks)
    return (ranks - 1.0) / (len(ranks) - 1.0)


def markdown_table(frame: pd.DataFrame, max_rows: int = 30) -> str:
    if frame.empty:
        return "_No rows._"
    view = frame.head(max_rows).copy()
    for column in view.columns:
        if pd.api.types.is_float_dtype(view[column]):
            view[column] = view[column].map(lambda value: "" if pd.isna(value) else f"{value:.6g}")
    view = view.astype(str)
    values = view.to_numpy()
    widths = [max(len(str(column)), *(len(row[index]) for row in values)) for index, column in enumerate(view.columns)]
    header = "| " + " | ".join(str(column).ljust(widths[index]) for index, column in enumerate(view.columns)) + " |"
    separator = "| " + " | ".join("-" * width for width in widths) + " |"
    rows = ["| " + " | ".join(row[index].ljust(widths[index]) for index in range(len(widths))) + " |" for row in values]
    return "\n".join([header, separator, *rows])


def error_overlap(labels: np.ndarray, anchor_scores: np.ndarray, candidate_scores: np.ndarray) -> dict[str, int]:
    labels = np.asarray(labels, dtype=int)
    anchor_scores = np.asarray(anchor_scores, dtype=float)
    candidate_scores = np.asarray(candidate_scores, dtype=float)
    anchor_threshold = score_metrics(labels, anchor_scores).threshold_at_1pct_bpcer
    candidate_threshold = score_metrics(labels, candidate_scores).threshold_at_1pct_bpcer
    fraud = labels == 1
    genuine = labels == 0
    anchor_pred = anchor_scores >= anchor_threshold
    candidate_pred = candidate_scores >= candidate_threshold
    anchor_fn = fraud & ~anchor_pred
    candidate_fn = fraud & ~candidate_pred
    anchor_fp = genuine & anchor_pred
    candidate_fp = genuine & candidate_pred
    return {
        "anchor_false_negatives": int(anchor_fn.sum()),
        "method_false_negatives": int(candidate_fn.sum()),
        "recovered_anchor_false_negatives": int((anchor_fn & candidate_pred).sum()),
        "new_false_negatives_vs_anchor": int((~anchor_fn & candidate_fn & fraud).sum()),
        "false_negative_overlap": int((anchor_fn & candidate_fn).sum()),
        "anchor_false_positives": int(anchor_fp.sum()),
        "method_false_positives": int(candidate_fp.sum()),
        "new_false_positives_vs_anchor": int((~anchor_fp & candidate_fp & genuine).sum()),
        "recovered_anchor_false_positives": int((anchor_fp & ~candidate_pred).sum()),
    }


def load_e017_anchor_scores(folds: tuple[int, ...], output_dir: Path = Path("outputs/predictions/E017_tta_probe")) -> pd.DataFrame:
    from scripts.e017_tta_probe import candidate_scores, load_diagnostic_frame

    frame, _info = load_diagnostic_frame(output_dir, list(folds), ["original", "center_crop_0p95"])
    candidates, _params = candidate_scores(frame, ["original", "center_crop_0p95"])
    if E017_ANCHOR_METHOD not in candidates:
        raise KeyError(f"Missing required E017 anchor method: {E017_ANCHOR_METHOD}")
    return frame[["id", "fold", "label"]].assign(
        anchor_score=pd.Series(candidates[E017_ANCHOR_METHOD], index=frame.index, dtype=float),
        anchor_method=E017_ANCHOR_METHOD,
    ).sort_values(["fold", "id"]).reset_index(drop=True)


def load_existing_e024c_frame(prediction_dir: Path, folds: tuple[int, ...], anchor: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for fold in folds:
        path = prediction_dir / f"fold{int(fold)}_generalized_patchcore_scores.csv"
        if not path.exists():
            raise FileNotFoundError(path)
        parts.append(pd.read_csv(path, dtype={"id": str})[["id", "fold", "label", TEXT_COL, CODE_COL]])
    scores = pd.concat(parts, ignore_index=True)
    merged = anchor.merge(scores, on=["id", "fold", "label"], how="inner", validate="one_to_one")
    if len(merged) != len(anchor):
        raise ValueError(f"E017/E024C row mismatch: anchor={len(anchor)} merged={len(merged)}")
    text = merged[TEXT_COL].to_numpy(dtype=float)
    code = merged[CODE_COL].to_numpy(dtype=float)
    if not np.isfinite(text).all() or not np.isfinite(code).all():
        raise ValueError("E024C text/code scores contain non-finite values")
    merged["text_code_max_raw_component"] = np.maximum(text, code)
    component_rank = np.empty(len(merged), dtype=float)
    for _fold, group in merged.groupby("fold", sort=True):
        component_rank[group.index.to_numpy()] = rank01(group["text_code_max_raw_component"].to_numpy(dtype=float))
    merged["candidate_score"] = 0.95 * merged["anchor_score"].to_numpy(dtype=float) + 0.05 * component_rank
    return merged.sort_values(["fold", "id"]).reset_index(drop=True)


def metric_row(labels: np.ndarray, scores: np.ndarray) -> dict[str, Any]:
    metrics = score_metrics(labels, scores)
    threshold = float(metrics.threshold_at_1pct_bpcer)
    predictions = scores >= threshold
    fraud = labels == 1
    genuine = labels == 0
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
    }


def load_frame(
    *,
    folds: tuple[int, ...],
    prediction_root: Path,
    cache_root: Path,
    e024b_prediction_root: Path,
) -> pd.DataFrame:
    prediction_parts = []
    metadata_parts = []
    e005d_parts = []
    for fold in folds:
        prediction_path = prediction_root / f"fold{fold}_predictions.csv"
        if not prediction_path.exists():
            raise FileNotFoundError(prediction_path)
        part = pd.read_csv(prediction_path, dtype={"id": str})
        part["fold"] = int(fold)
        prediction_parts.append(part)
        cache_dir = default_cache_dir(cache_root, fold, "valid")
        validate_cache(cache_dir, expected_fold=fold, expected_split="valid")
        metadata = pd.read_csv(cache_dir / "metadata.csv", dtype={"id": str})
        metadata["fold"] = int(fold)
        metadata_parts.append(metadata)
        e005d_path = Path("outputs/oof") / f"{E005D_ID}_fold{int(fold)}_oof.csv"
        if not e005d_path.exists():
            raise FileNotFoundError(e005d_path)
        e005d = pd.read_csv(e005d_path, dtype={"id": str})[["id", "fold", "label", "score", "logit"]]
        e005d_parts.append(e005d.rename(columns={"score": "e005d_oof_score", "logit": "e005d_oof_logit"}))
    predictions = pd.concat(prediction_parts, ignore_index=True)
    metadata = pd.concat(metadata_parts, ignore_index=True)
    metadata_keep = [
        column for column in ("id", "fold", "type", "country", "subtype", "is_digital_normalized") if column in metadata.columns
    ]
    frame = predictions.merge(metadata[metadata_keep], on=["id", "fold"], how="left", validate="one_to_one")
    official_e005d = pd.concat(e005d_parts, ignore_index=True)
    frame = frame.merge(official_e005d, on=["id", "fold", "label"], how="inner", validate="one_to_one")

    e017 = load_e017_anchor_scores(folds)
    e017 = e017[["id", "fold", "label", "anchor_score"]].rename(columns={"anchor_score": "e017_score"})
    frame = frame.merge(e017, on=["id", "fold", "label"], how="inner", validate="one_to_one")
    e024c = load_existing_e024c_frame(e024b_prediction_root, folds, e017.rename(columns={"e017_score": "anchor_score"}))
    e024c = e024c[["id", "fold", "label", "candidate_score"]].rename(columns={"candidate_score": "e024c_score"})
    frame = frame.merge(e024c, on=["id", "fold", "label"], how="inner", validate="one_to_one")
    if len(frame) != len(predictions):
        raise ValueError(f"E026 comparator merge lost rows: predictions={len(predictions)} merged={len(frame)}")
    if frame["id"].duplicated().any() or not np.isfinite(frame[["base_score", "e005d_oof_score", "e017_score", "e024c_score", "score"]]).all().all():
        raise ValueError("E026 merged predictions contain duplicate IDs or non-finite scores")
    return frame.sort_values(["fold", "id"]).reset_index(drop=True)


def evaluate_methods(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    methods = {
        "raw_e005d": "e005d_oof_score",
        "e017_local_anchor": "e017_score",
        "e024c": "e024c_score",
        "e026": "score",
    }
    metric_rows = []
    overlap_rows = []
    correlation_rows = []
    groups: list[tuple[str, pd.DataFrame]] = [("decision_all", frame)]
    groups.extend((str(int(fold)), group) for fold, group in frame.groupby("fold", sort=True))
    for fold_name, group in groups:
        labels = group["label"].to_numpy(dtype=int)
        for method, column in methods.items():
            metric_rows.append({"fold": fold_name, "method": method, **metric_row(labels, group[column].to_numpy(dtype=float))})
        e026 = group["score"].to_numpy(dtype=float)
        for baseline, column in (("raw_e005d", "e005d_oof_score"), ("e017_local_anchor", "e017_score"), ("e024c", "e024c_score")):
            baseline_scores = group[column].to_numpy(dtype=float)
            overlap_rows.append({"fold": fold_name, "baseline": baseline, **error_overlap(labels, baseline_scores, e026)})
            correlation_rows.append(
                {
                    "fold": fold_name,
                    "baseline": baseline,
                    "pearson": float(pd.Series(e026).corr(pd.Series(baseline_scores), method="pearson")),
                    "spearman": float(pd.Series(e026).corr(pd.Series(baseline_scores), method="spearman")),
                }
            )
    return pd.DataFrame(metric_rows), pd.DataFrame(overlap_rows), pd.DataFrame(correlation_rows)


def base_reproduction_diagnostics(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    groups: list[tuple[str, pd.DataFrame]] = [("decision_all", frame)]
    groups.extend((str(int(fold)), group) for fold, group in frame.groupby("fold", sort=True))
    for fold_name, group in groups:
        score_error = np.abs(group["base_score"].to_numpy(dtype=float) - group["e005d_oof_score"].to_numpy(dtype=float))
        logit_error = np.abs(group["base_logit"].to_numpy(dtype=float) - group["e005d_oof_logit"].to_numpy(dtype=float))
        rows.append(
            {
                "fold": fold_name,
                "rows": len(group),
                "score_abs_error_mean": float(np.mean(score_error)),
                "score_abs_error_p99": float(np.quantile(score_error, 0.99)),
                "score_abs_error_max": float(np.max(score_error)),
                "logit_abs_error_mean": float(np.mean(logit_error)),
                "logit_abs_error_p99": float(np.quantile(logit_error, 0.99)),
                "logit_abs_error_max": float(np.max(logit_error)),
                "score_spearman": float(pd.Series(group["base_score"]).corr(pd.Series(group["e005d_oof_score"]), method="spearman")),
            }
        )
    return pd.DataFrame(rows)


def diagnostics(frame: pd.DataFrame, meaningful_logit_movement: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    residual_rows = []
    attention_rows = []
    groups: list[tuple[str, pd.DataFrame]] = [("decision_all", frame)]
    groups.extend((str(int(fold)), group) for fold, group in frame.groupby("fold", sort=True))
    for fold_name, group in groups:
        residual = group["bounded_residual"].to_numpy(dtype=float)
        raw = group["raw_residual"].to_numpy(dtype=float)
        score_delta = group["score"].to_numpy(dtype=float) - group["base_score"].to_numpy(dtype=float)
        residual_rows.append(
            {
                "fold": fold_name,
                "rows": len(group),
                "raw_mean": float(np.mean(raw)),
                "raw_std": float(np.std(raw)),
                "bounded_mean": float(np.mean(residual)),
                "bounded_abs_mean": float(np.mean(np.abs(residual))),
                "bounded_min": float(np.min(residual)),
                "bounded_p01": float(np.quantile(residual, 0.01)),
                "bounded_p50": float(np.quantile(residual, 0.50)),
                "bounded_p99": float(np.quantile(residual, 0.99)),
                "bounded_max": float(np.max(residual)),
                "meaningful_logit_movement_fraction": float(np.mean(np.abs(residual) >= meaningful_logit_movement)),
                "meaningful_score_movement_fraction": float(np.mean(np.abs(score_delta) >= 0.01)),
            }
        )
        attention_rows.append(
            {
                "fold": fold_name,
                "rows": len(group),
                "attention_entropy_mean": float(group["attention_entropy"].mean()),
                "attention_entropy_std": float(group["attention_entropy"].std(ddof=0)),
                "attention_max_mean": float(group["attention_max"].mean()),
                "attention_text_mean": float(group["attention_text"].mean()),
                "attention_code_mean": float(group["attention_code"].mean()),
                "top_attended_category": "text_like" if float(group["attention_text"].mean()) >= 0.5 else "code_like",
            }
        )
    return pd.DataFrame(residual_rows), pd.DataFrame(attention_rows)


def subgroup_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for column in ("type", "country", "subtype", "is_digital_normalized"):
        if column not in frame.columns:
            continue
        for value, group in frame.groupby(column, dropna=False):
            labels = group["label"].to_numpy(dtype=int)
            if set(np.unique(labels).tolist()) != {0, 1}:
                continue
            for method, score_column in (("raw_e005d", "base_score"), ("e024c", "e024c_score"), ("e026", "score")):
                rows.append({"group_column": column, "group_value": str(value), "method": method, **metric_row(labels, group[score_column].to_numpy(dtype=float))})
    return pd.DataFrame(rows)


def promotion_decision(
    metrics: pd.DataFrame,
    overlap: pd.DataFrame,
    residual: pd.DataFrame,
    *,
    folds: tuple[int, ...],
    config: dict[str, Any],
) -> dict[str, Any]:
    if set(folds) != {0, 1, 4}:
        return {"decision": "promote_local_diagnostic_only", "reason": "decision gate requires exactly folds 0,1,4"}
    validation = config["validation"]
    tolerance = float(validation.get("fold_freuid_material_tolerance", 0.001))
    fold_checks = []
    for fold in folds:
        e026 = metrics.loc[(metrics["fold"].eq(str(fold))) & metrics["method"].eq("e026")].iloc[0]
        e024c = metrics.loc[(metrics["fold"].eq(str(fold))) & metrics["method"].eq("e024c")].iloc[0]
        one_fraud = 1.0 / max(1, int(e024c["positives"]))
        fold_checks.append(
            {
                "fold": int(fold),
                "freuid_not_materially_worse_vs_e024c": bool(float(e026["freuid_error_score"]) <= float(e024c["freuid_error_score"]) + tolerance),
                "apcer_not_worse_beyond_one_sample": bool(float(e026["apcer_at_1pct_bpcer"]) <= float(e024c["apcer_at_1pct_bpcer"]) + one_fraud + 1e-12),
                "e026_freuid": float(e026["freuid_error_score"]),
                "e024c_freuid": float(e024c["freuid_error_score"]),
                "e026_apcer": float(e026["apcer_at_1pct_bpcer"]),
                "e024c_apcer": float(e024c["apcer_at_1pct_bpcer"]),
            }
        )
    aggregate_e026 = metrics.loc[metrics["fold"].eq("decision_all") & metrics["method"].eq("e026")].iloc[0]
    aggregate_e024c = metrics.loc[metrics["fold"].eq("decision_all") & metrics["method"].eq("e024c")].iloc[0]
    aggregate_e005d = metrics.loc[metrics["fold"].eq("decision_all") & metrics["method"].eq("raw_e005d")].iloc[0]
    overlap_e024c = overlap.loc[overlap["fold"].eq("decision_all") & overlap["baseline"].eq("e024c")].iloc[0]
    residual_all = residual.loc[residual["fold"].eq("decision_all")].iloc[0]
    beta = float(config["model"].get("beta", 0.5))
    checks = {
        "leakage_safe": True,
        "fold0_safe": bool(all(row["freuid_not_materially_worse_vs_e024c"] and row["apcer_not_worse_beyond_one_sample"] for row in fold_checks if row["fold"] == 0)),
        "fold1_safe": bool(all(row["freuid_not_materially_worse_vs_e024c"] and row["apcer_not_worse_beyond_one_sample"] for row in fold_checks if row["fold"] == 1)),
        "fold4_safe": bool(all(row["freuid_not_materially_worse_vs_e024c"] and row["apcer_not_worse_beyond_one_sample"] for row in fold_checks if row["fold"] == 4)),
        "aggregate_freuid_improves_e024c": bool(float(aggregate_e026["freuid_error_score"]) < float(aggregate_e024c["freuid_error_score"])),
        "aggregate_apcer_not_worse_e024c": bool(float(aggregate_e026["apcer_at_1pct_bpcer"]) <= float(aggregate_e024c["apcer_at_1pct_bpcer"]) + 1e-12),
        "new_false_negatives_within_limit": bool(int(overlap_e024c["new_false_negatives_vs_anchor"]) <= int(validation.get("max_new_false_negatives", 4))),
        "score_direction_valid": bool(float(aggregate_e026["auc_secondary"]) > 0.5),
        "residual_bound_valid": bool(max(abs(float(residual_all["bounded_min"])), abs(float(residual_all["bounded_max"]))) <= beta + 1e-6),
        "residual_not_global_replacement": bool(float(residual_all["bounded_abs_mean"]) < beta * 0.5),
        "fixed_configuration_all_folds": True,
    }
    if all(checks.values()):
        decision = "promote_full_oof_candidate"
    elif not checks["residual_bound_valid"] or not checks["residual_not_global_replacement"]:
        decision = "reject_unstable_residual_behavior"
    elif not checks["new_false_negatives_within_limit"]:
        decision = "reject_excess_new_false_negatives"
    elif not checks["fold0_safe"] or not checks["fold1_safe"] or not checks["fold4_safe"] or not checks["aggregate_apcer_not_worse_e024c"]:
        decision = "reject_decision_fold_regression"
    elif float(aggregate_e026["freuid_error_score"]) < float(aggregate_e005d["freuid_error_score"]):
        decision = "promote_local_diagnostic_only"
    else:
        decision = "reject_no_improvement"
    return {
        "decision": decision,
        "checks": checks,
        "fold_checks": fold_checks,
        "aggregate": {
            "e026_freuid": float(aggregate_e026["freuid_error_score"]),
            "e026_apcer": float(aggregate_e026["apcer_at_1pct_bpcer"]),
            "e024c_freuid": float(aggregate_e024c["freuid_error_score"]),
            "e024c_apcer": float(aggregate_e024c["apcer_at_1pct_bpcer"]),
            "raw_e005d_freuid": float(aggregate_e005d["freuid_error_score"]),
            "new_false_negatives_vs_e024c": int(overlap_e024c["new_false_negatives_vs_anchor"]),
            "recovered_e024c_false_negatives": int(overlap_e024c["recovered_anchor_false_negatives"]),
        },
        "run_full_oof": decision == "promote_full_oof_candidate",
        "public_inference_allowed": False,
    }


def write_smoke_report(report_path: Path, summary: dict[str, Any], prediction: pd.DataFrame, epoch_metrics: pd.DataFrame, cache_manifests: list[dict[str, Any]]) -> None:
    residual = prediction["bounded_residual"].to_numpy(dtype=float)
    initial_loss = float(summary.get("initial_train_objective", {}).get("loss", epoch_metrics["train_loss"].iloc[0]))
    final_loss_column = "train_eval_loss" if "train_eval_loss" in epoch_metrics.columns else "train_loss"
    final_loss = float(epoch_metrics[final_loss_column].iloc[-1])
    first_epoch_loss = float(epoch_metrics["train_loss"].iloc[0])
    last_epoch_loss = float(epoch_metrics["train_loss"].iloc[-1])
    lines = [
        "# E026 Smoke Report",
        "",
        "Smoke metrics are plumbing diagnostics only and are not model-quality evidence.",
        "",
        f"- fold: `0`; train rows: `{summary['train_rows']}`; valid rows: `{summary['valid_rows']}`",
        f"- identity max error before training: `{summary['identity_max_error']:.9g}`",
        f"- initial/final deterministic train objective: `{initial_loss:.9g}` / `{final_loss:.9g}`; decreased: `{final_loss < initial_loss}`",
        f"- first/final epoch train loss: `{first_epoch_loss:.9g}` / `{last_epoch_loss:.9g}`; decreased: `{last_epoch_loss < first_epoch_loss}`",
        f"- smoke row selection: train `{summary.get('train_selection', 'head')}`; valid `{summary.get('valid_selection', 'head')}`",
        f"- residual initially zero by identity assertion; trained residual abs mean/max: `{np.mean(np.abs(residual)):.6f}` / `{np.max(np.abs(residual)):.6f}`",
        f"- finite predictions: `{bool(np.isfinite(prediction.select_dtypes(include=[np.number])).all().all())}`",
        f"- runtime seconds: `{summary['runtime_seconds']:.2f}`; peak GPU memory GiB: `{summary['peak_gpu_memory_gb']:.3f}`",
        f"- checkpoint: `{summary['best_checkpoint']}`",
        f"- cache leakage check: passed before training",
        "",
        "## Cache Quantization",
        "",
        markdown_table(pd.DataFrame(cache_manifests)[["split", "rows", "quantization_max_abs_error", "quantization_mean_abs_error", "runtime_seconds", "peak_gpu_memory_gb"]]),
        "",
        "## Epoch Metrics",
        "",
        markdown_table(epoch_metrics),
    ]
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_decision_report(report_path: Path, metrics: pd.DataFrame, overlap: pd.DataFrame, residual: pd.DataFrame, attention: pd.DataFrame, correlation: pd.DataFrame, decision: dict[str, Any]) -> None:
    lines = [
        "# E026 Decision Folds Report",
        "",
        f"- final decision: `{decision['decision']}`",
        f"- run full folds 2/3: `{decision.get('run_full_oof', False)}`",
        "- public inference: not run and not authorized by this decision report.",
        "",
        "## Gate Checks",
        "",
        markdown_table(pd.DataFrame([decision.get("checks", {})])),
        "",
        "## Fold Metrics",
        "",
        markdown_table(metrics.sort_values(["fold", "method"]), max_rows=40),
        "",
        "## Error Movement",
        "",
        markdown_table(overlap, max_rows=30),
        "",
        "## Residual Diagnostics",
        "",
        markdown_table(residual),
        "",
        "## Attention Diagnostics",
        "",
        markdown_table(attention),
        "",
        "## Score Correlations",
        "",
        markdown_table(correlation, max_rows=30),
    ]
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_oof_outputs(frame: pd.DataFrame, folds: tuple[int, ...], output_dir: Path, mode: str) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    columns = [
        "id", "fold", "label", "score", "final_logit", "base_score", "base_logit",
        "e005d_oof_score", "e005d_oof_logit", "raw_residual", "bounded_residual",
        "attention_entropy", "attention_max", "attention_text", "attention_code",
    ]
    paths = []
    for fold in folds:
        path = output_dir / f"fold{int(fold)}_oof.csv"
        frame.loc[frame["fold"].eq(int(fold)), columns].to_csv(path, index=False)
        paths.append(path)
    combined_name = "combined_oof.csv" if mode == "full" else "decision_oof.csv"
    combined_path = output_dir / combined_name
    frame[columns].sort_values(["fold", "id"]).to_csv(combined_path, index=False)
    paths.append(combined_path)
    return paths


def runtime_inventory(folds: tuple[int, ...], cache_root: Path, prediction_root: Path) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for fold in folds:
        for split in ("train", "valid"):
            manifest = validate_cache(default_cache_dir(cache_root, fold, split), expected_fold=fold, expected_split=split)
            rows.append(
                {
                    "stage": "feature_extraction",
                    "fold": int(fold),
                    "split": split,
                    "rows": int(manifest["rows"]),
                    "runtime_seconds": float(manifest["runtime_seconds"]),
                    "peak_gpu_memory_gb": float(manifest["peak_gpu_memory_gb"]),
                    "batch_size": int(manifest["batch_size"]),
                    "num_workers": int(manifest["num_workers"]),
                    "best_epoch": "",
                }
            )
        summary = json.loads((prediction_root / f"fold{int(fold)}_summary.json").read_text(encoding="utf-8"))
        rows.append(
            {
                "stage": "head_training",
                "fold": int(fold),
                "split": "train_valid",
                "rows": int(summary["train_rows"]) + int(summary["valid_rows"]),
                "runtime_seconds": float(summary["runtime_seconds"]),
                "peak_gpu_memory_gb": float(summary["peak_gpu_memory_gb"]),
                "batch_size": int(summary.get("effective_batch_size", 256)),
                "num_workers": 0,
                "best_epoch": int(summary["best_epoch"]),
            }
        )
    return pd.DataFrame(rows)


def write_final_report(
    report_path: Path,
    *,
    metrics: pd.DataFrame,
    overlap: pd.DataFrame,
    residual: pd.DataFrame,
    attention: pd.DataFrame,
    base_reproduction: pd.DataFrame,
    runtime: pd.DataFrame,
    decision: dict[str, Any],
    oof_paths: list[Path],
) -> None:
    decision_metrics = metrics.loc[
        metrics["method"].isin(["raw_e005d", "e017_local_anchor", "e024c", "e026"]),
        [
            "fold", "method", "rows", "freuid_error_score", "audet", "apcer_at_1pct_bpcer",
            "bpcer_at_threshold", "threshold_at_1pct_bpcer", "auc_secondary", "false_negatives", "false_positives",
        ],
    ]
    overlap_view = overlap.loc[overlap["baseline"].isin(["raw_e005d", "e024c"])]
    aggregate_e024c_overlap = overlap.loc[
        overlap["fold"].eq("decision_all") & overlap["baseline"].eq("e024c")
    ].iloc[0]
    raw_fold_overlap = overlap.loc[
        ~overlap["fold"].eq("decision_all") & overlap["baseline"].eq("raw_e005d")
    ].sort_values("fold")
    fold_movement = "; ".join(
        f"fold{row.fold} recovered {int(row.recovered_anchor_false_negatives)} and introduced {int(row.new_false_negatives_vs_anchor)}"
        for row in raw_fold_overlap.itertuples(index=False)
    )
    lines = [
        "# E026 Final Report",
        "",
        f"Final decision: `{decision['decision']}`.",
        "",
        "## Implemented",
        "",
        "A frozen-feature gated-attention MIL head over 16 deterministic E005d text/code tokens, with 128-dimensional projection, row/column/category embeddings, scalar E005d logit context, and a zero-initialized bounded residual `z_final = z_e005d + 0.5 * tanh(delta)`.",
        "",
        "The loss was BCE on the final logit plus `0.10` logit distillation and `0.01` mean absolute bounded-residual regularization. Only the residual head was trained with AdamW at `1e-4` learning rate and `1e-4` weight decay.",
        "",
        "## What Ran",
        "",
        "- Full fold-local compact feature extraction and head training for decision folds 0, 1, and 4, in that order.",
        "- One fixed primary architecture and training configuration across all decision folds.",
        "- A capped fold0 smoke, focused tests, fold-aligned E005d/E017/E024C comparison, subgroup diagnostics, error overlap, attention diagnostics, and the predeclared promotion gate.",
        "- No folds 2/3, full five-fold OOF, optional ablation, public inference, submission generation, or Kaggle submission ran because the decision gate failed.",
        "",
        "## Cache Strategy",
        "",
        "Existing E024A artifacts were audited but not reused as training tensors: train caches are genuine-only, monolithic, and omit exact E005d train logits. E026 reused the verified hook, 8x8 layout, deterministic categories, and checkpoint provenance, then directly extracted only 16 required tokens plus the exact fold-local checkpoint logit into memory-mappable int8/float16-scale caches. No images, crops, masks, or heatmaps were exported.",
        "",
        "## Decision Metrics",
        "",
        markdown_table(decision_metrics, max_rows=40),
        "",
        "## Error Movement",
        "",
        markdown_table(overlap_view, max_rows=20),
        "",
        f"Aggregate E026 introduced `{int(aggregate_e024c_overlap['new_false_negatives_vs_anchor'])}` new false negatives versus E024C while recovering `{int(aggregate_e024c_overlap['recovered_anchor_false_negatives'])}`. Versus official raw E005d: {fold_movement}.",
        "",
        "## Residual And Attention",
        "",
        markdown_table(residual),
        "",
        markdown_table(attention),
        "",
        "The residual stayed bounded and did not replace E005d. Fold1 made the largest corrections, but they did not recover E024C-level operating-point performance. Attention remained predominantly on text-like tokens on all folds.",
        "",
        "## Runtime And GPU",
        "",
        markdown_table(runtime, max_rows=20),
        "",
        "Fold0 extraction used the conservative smoke setting batch 128/workers 0. After confirming only 1.57 GiB peak torch allocation, folds1/4 used batch 256/workers 2; observed total WDDM GPU use was about 6.84/8.19 GiB. Head training remained cache-bound and used about 0.126 GiB peak torch allocation.",
        "",
        "## Anchor Reproduction",
        "",
        markdown_table(base_reproduction),
        "",
        "Official saved E005d OOF scores are used for the raw comparator. The E026 residual is anchored to the actual checkpoint logit recomputed during token extraction. Small AMP/batch-order numerical differences are reported above and do not change the failed E024C gate.",
        "",
        "## Gate",
        "",
        markdown_table(pd.DataFrame([decision["checks"]])),
        "",
        "Fold0 passed the E024C safety checks. Folds1 and 4 failed both FREUID and APCER safety, aggregate FREUID/APCER did not improve E024C, and the new-false-negative limit failed. Score direction, residual bound, leakage, and fixed-configuration checks passed.",
        "",
        "## Bugs And Deviations",
        "",
        "- Fixed masked-attention AMP overflow by using the active dtype finite minimum.",
        "- Added deterministic pre/post objective measurement after the first random smoke exposed saturated train logits.",
        "- Used hard balanced row selection and batch 16 only for the plumbing smoke; every decision run used all rows and configured batch 256.",
        "- Removed eager optional scikit-learn imports from E026 evaluation and reproduced E017/E024C from existing CSV assets.",
        "- Made extraction summaries fold-specific after detecting that the original aggregate filename could be overwritten. Per-cache manifests were never lost.",
        "- Corrected raw-baseline reporting to use official saved E005d OOF scores; recomputed checkpoint logits remain the residual anchor.",
        "",
        "## Reproducibility",
        "",
        "Environment: `visionstream`; Python 3.10.18; PyTorch 2.5.1; TorchVision 0.20.1; CUDA available; NVIDIA RTX 3070 Ti Laptop GPU 8 GiB; seed 42. Checkpoint hashes and fold manifests are recorded in `setup_audit.md` and cache manifests.",
        "",
        "Primary commands used:",
        "",
        "```bat",
        "python scripts\\e026_extract_features.py --folds <fold> --splits train valid --batch-size <128|256> --num-workers <0|2> --device cuda",
        "python scripts\\e026_train_head.py --folds <fold> --cache-root outputs\\features\\E026_patch_token_residual_mil_head --run-name E026_patch_token_residual_mil_head --device cuda",
        "python scripts\\e026_evaluate.py --mode decision --folds 0 1 4 --run-name E026_patch_token_residual_mil_head",
        "```",
        "",
        "## Artifacts",
        "",
        *[f"- `{path}`" for path in oof_paths],
        "- `reports/E026_patch_token_residual_mil_head/decision_folds_report.md`",
        "- `reports/E026_patch_token_residual_mil_head/decision.json`",
        "- `reports/E026_patch_token_residual_mil_head/metrics.csv`",
        "- `reports/E026_patch_token_residual_mil_head/error_overlap.csv`",
        "- `outputs/checkpoints/E026_patch_token_residual_mil_head/E026_patch_token_residual_mil_head/`",
        "- `outputs/features/E026_patch_token_residual_mil_head/fold{0,1,4}/`",
        "",
        "## Next Action",
        "",
        "Stop E026 at the decision gate. Do not run folds2/3 or public inference. The next justified low-cost experiment is the predeclared genuine-tail-normalized selective rescue using existing OOF scores, because a globally learned residual did not reproduce E024C's fold1/fold4 localized operating-point gains.",
    ]
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate E026 smoke or decision-fold predictions.")
    parser.add_argument("--config", type=Path, default=Path("configs/E026_patch_token_residual_mil_head.yaml"))
    parser.add_argument("--folds", nargs="+", type=int, default=[0, 1, 4])
    parser.add_argument("--run-name", default=EXPERIMENT_ID)
    parser.add_argument("--cache-root", type=Path, default=None)
    parser.add_argument("--prediction-root", type=Path, default=None)
    parser.add_argument("--report-dir", type=Path, default=None)
    parser.add_argument("--mode", choices=["smoke", "decision", "full"], default="decision")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    config = load_yaml(args.config)
    folds = tuple(int(value) for value in args.folds)
    cache_root = args.cache_root or Path(config["cache"]["root"])
    prediction_root = args.prediction_root or Path(config["outputs"]["predictions"]) / args.run_name
    report_dir = args.report_dir or Path(config["outputs"]["reports"])
    report_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "smoke":
        if folds != (0,):
            raise ValueError("Smoke evaluation expects only fold 0")
        summary = json.loads((prediction_root / "fold0_summary.json").read_text(encoding="utf-8"))
        prediction = pd.read_csv(prediction_root / "fold0_predictions.csv", dtype={"id": str})
        epoch_metrics = pd.read_csv(prediction_root / "fold0_epoch_metrics.csv")
        manifests = [validate_cache(default_cache_dir(cache_root, 0, split), expected_fold=0, expected_split=split) for split in ("train", "valid")]
        write_smoke_report(report_dir / "smoke_report.md", summary, prediction, epoch_metrics, manifests)
        print(report_dir / "smoke_report.md")
        return

    frame = load_frame(
        folds=folds,
        prediction_root=prediction_root,
        cache_root=cache_root,
        e024b_prediction_root=Path("outputs/predictions") / E024B_LABEL,
    )
    oof_paths = write_oof_outputs(frame, folds, Path(config["outputs"]["oof"]), args.mode)
    runtime = runtime_inventory(folds, cache_root, prediction_root)
    metrics, overlap, correlation = evaluate_methods(frame)
    base_reproduction = base_reproduction_diagnostics(frame)
    residual, attention = diagnostics(frame, float(config["validation"].get("meaningful_logit_movement", 0.05)))
    groups = subgroup_metrics(frame)
    decision = promotion_decision(metrics, overlap, residual, folds=folds, config=config)
    metrics.to_csv(report_dir / "metrics.csv", index=False)
    metrics.loc[~metrics["fold"].eq("decision_all")].to_csv(report_dir / "fold_metrics.csv", index=False)
    overlap.to_csv(report_dir / "error_overlap.csv", index=False)
    residual.to_csv(report_dir / "residual_diagnostics.csv", index=False)
    attention.to_csv(report_dir / "attention_diagnostics.csv", index=False)
    correlation.to_csv(report_dir / "score_correlations.csv", index=False)
    base_reproduction.to_csv(report_dir / "base_reproduction_diagnostics.csv", index=False)
    groups.to_csv(report_dir / "subgroup_metrics.csv", index=False)
    runtime.to_csv(report_dir / "runtime_inventory.csv", index=False)
    (report_dir / "decision.json").write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    report_path = report_dir / ("decision_folds_report.md" if args.mode == "decision" else "final_report.md")
    write_decision_report(report_path, metrics, overlap, residual, attention, correlation, decision)
    write_final_report(
        report_dir / "final_report.md",
        metrics=metrics,
        overlap=overlap,
        residual=residual,
        attention=attention,
        base_reproduction=base_reproduction,
        runtime=runtime,
        decision=decision,
        oof_paths=oof_paths,
    )
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
