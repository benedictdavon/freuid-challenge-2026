from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit

from freuid.embeddings.e014_probe import rank01
from freuid.metrics.freuid import bpcer_apcer_at_threshold, score_metrics
from freuid.pipeline import binary_auc


E002_ID = "E002_effv2s_384_typegkf_pretrained"
E005D_ID = "E005d_effv2s_384_e002_safe_aug_lr1e4"
E014_ID = "E014a_e005d_embedding_svm_knn_anomaly_probe"
EPS = 1e-6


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


def per_fold_platt(frame: pd.DataFrame, score_cols: list[str]) -> tuple[pd.DataFrame, dict[str, dict[str, dict[str, float]]]]:
    output = frame.copy()
    params: dict[str, dict[str, dict[str, float]]] = {}
    for col in score_cols:
        out_col = f"{col}_per_fold_platt"
        output[out_col] = np.nan
        params[col] = {}
        for fold, group in output.groupby("fold", sort=True):
            fitted = fit_platt(group[col].to_numpy(dtype=float), group["label"].to_numpy(dtype=int))
            idx = group.index.to_numpy()
            output.loc[idx, out_col] = apply_platt(group[col].to_numpy(dtype=float), fitted)
            params[col][str(int(fold))] = {"a": fitted[0], "b": fitted[1]}
    return output, params


def load_oof(exp_id: str, oof_dir: Path) -> pd.DataFrame:
    path = oof_dir / f"{exp_id}_oof.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    frame = pd.read_csv(path, dtype={"id": str})
    required = {"id", "label", "fold", "score"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{path} missing columns: {sorted(missing)}")
    if frame["id"].duplicated().any():
        raise ValueError(f"{path} contains duplicate ids.")
    return frame[["id", "label", "fold", "score"]].copy()


def load_e014_oof(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    frame = pd.read_csv(path, dtype={"id": str})
    required = {"id", "label", "fold", "score__E005d"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{path} missing columns: {sorted(missing)}")
    if frame["id"].duplicated().any():
        raise ValueError(f"{path} contains duplicate ids.")
    return frame


def best_e014_columns(e014: pd.DataFrame, report_dir: Path) -> tuple[str, dict[str, Any]]:
    fusion = pd.read_csv(report_dir / "allfold_oof_fusion_metrics.csv")
    best_fusion = fusion.sort_values(
        ["freuid_error_score", "apcer_at_1pct_bpcer", "audet", "auc_secondary"],
        ascending=[True, True, True, False],
    ).iloc[0]
    base_method = str(best_fusion["base_method"])
    base_col = f"score__{base_method}"
    if base_col not in e014.columns:
        raise ValueError(f"Best E014 fusion base column not found: {base_col}")

    e005d_weight = float(best_fusion["e005d_weight"])
    e014_weight = float(best_fusion["e014_weight"])
    fused = np.empty(len(e014), dtype=float)
    for _, group in e014.groupby("fold", sort=True):
        idx = group.index.to_numpy()
        e005d_rank = rank01(group["score__E005d"].to_numpy(dtype=float))
        e014_rank = rank01(group[base_col].to_numpy(dtype=float))
        fused[idx] = e005d_weight * e005d_rank + e014_weight * e014_rank
    e014["score__best_e014_fusion"] = fused
    info = {
        "available": True,
        "best_fusion_method": str(best_fusion["method"]),
        "best_fusion_base_method": base_method,
        "best_fusion_column": "score__best_e014_fusion",
        "best_fusion_freuid": float(best_fusion["freuid_error_score"]),
        "best_fusion_e005d_weight": e005d_weight,
        "best_fusion_e014_weight": e014_weight,
    }
    return "score__best_e014_fusion", info


def build_anchor_scores(
    *,
    folds: tuple[int, ...] = (0, 4),
    oof_dir: Path = Path("outputs/oof"),
    e014_predictions_path: Path = Path("outputs/predictions") / E014_ID / "oof_predictions.csv",
    e014_report_dir: Path = Path("reports") / E014_ID,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    e002 = load_oof(E002_ID, oof_dir).rename(columns={"score": "score_e002"})
    e005d = load_oof(E005D_ID, oof_dir).rename(columns={"score": "score_e005d"})
    merged = e002.merge(e005d, on=["id", "label", "fold"], how="inner", validate="one_to_one")
    if len(merged) != len(e002) or len(merged) != len(e005d):
        raise ValueError(f"OOF overlap mismatch: E002={len(e002)}, E005d={len(e005d)}, merged={len(merged)}")

    e014_info: dict[str, Any] = {"available": False}
    e014 = load_e014_oof(e014_predictions_path)
    if e014 is not None:
        fusion_col, e014_info = best_e014_columns(e014, e014_report_dir)
        metadata_cols = [col for col in ["id", "row_index", "image_path", "type", "is_digital", "split"] if col in e014.columns]
        e014_view = e014[[*metadata_cols, "label", "fold", fusion_col]].rename(columns={fusion_col: "score_e014_best_fusion_if_available"})
        merged = merged.merge(e014_view, on=["id", "label", "fold"], how="inner", validate="one_to_one")
        if len(merged) != len(e014):
            raise ValueError(f"E014 overlap mismatch: E014={len(e014)}, merged={len(merged)}")
    else:
        merged["score_e014_best_fusion_if_available"] = np.nan

    calibrated, platt_params = per_fold_platt(merged, ["score_e002", "score_e005d"])
    calibrated["anchor_A"] = 0.5 * calibrated["score_e002_per_fold_platt"] + 0.5 * calibrated["score_e005d_per_fold_platt"]
    if e014_info.get("available", False):
        calibrated["anchor_B_if_available"] = 0.95 * calibrated["anchor_A"] + 0.05 * calibrated["score_e014_best_fusion_if_available"]
        calibrated["primary_anchor_score"] = calibrated["anchor_B_if_available"]
        primary = "anchor_B_if_available"
    else:
        calibrated["anchor_B_if_available"] = np.nan
        calibrated["primary_anchor_score"] = calibrated["anchor_A"]
        primary = "anchor_A"

    selected = calibrated.loc[calibrated["fold"].astype(int).isin(folds)].copy()
    columns = [
        "id",
        "fold",
        "label",
        "score_e002",
        "score_e005d",
        "score_e014_best_fusion_if_available",
        "anchor_A",
        "anchor_B_if_available",
        "primary_anchor_score",
    ]
    for extra in ["row_index", "type", "is_digital", "split"]:
        if extra in selected.columns:
            columns.append(extra)
    selected = selected[columns].sort_values(["fold", "id"]).reset_index(drop=True)
    validate_anchor_frame(selected)
    info = {
        "e002_id": E002_ID,
        "e005d_id": E005D_ID,
        "e014_id": E014_ID,
        "e014": e014_info,
        "calibration": {"per_fold_platt": platt_params},
        "primary_anchor_column": primary,
        "folds": list(folds),
        "rows": int(len(selected)),
    }
    return selected, info


def validate_anchor_frame(frame: pd.DataFrame) -> None:
    required = {
        "id",
        "fold",
        "label",
        "score_e002",
        "score_e005d",
        "anchor_A",
        "primary_anchor_score",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Anchor frame missing columns: {sorted(missing)}")
    if frame["id"].duplicated().any():
        raise ValueError("Anchor frame contains duplicate ids.")
    numeric_cols = [col for col in required if col != "id"]
    for col in numeric_cols:
        values = frame[col].to_numpy(dtype=float)
        if not np.all(np.isfinite(values)):
            raise ValueError(f"Anchor column contains non-finite values: {col}")
    if "anchor_B_if_available" in frame.columns and frame["anchor_B_if_available"].notna().any():
        values = frame.loc[frame["anchor_B_if_available"].notna(), "anchor_B_if_available"].to_numpy(dtype=float)
        if not np.all(np.isfinite(values)):
            raise ValueError("anchor_B_if_available contains non-finite values.")


def metric_bundle(labels: np.ndarray, scores: np.ndarray) -> dict[str, float | int]:
    metrics = score_metrics(np.asarray(labels, dtype=int), np.asarray(scores, dtype=float))
    bpcer_05, apcer_05 = bpcer_apcer_at_threshold(np.asarray(labels, dtype=int), np.asarray(scores, dtype=float), threshold=0.5)
    return {
        "rows": int(len(labels)),
        "positives": int((np.asarray(labels) == 1).sum()),
        "negatives": int((np.asarray(labels) == 0).sum()),
        "freuid_error_score": float(metrics.freuid_error_score),
        "audet": float(metrics.audet),
        "apcer_at_1pct_bpcer": float(metrics.apcer_at_1pct_bpcer),
        "bpcer_at_threshold": float(metrics.bpcer_at_threshold),
        "threshold_at_1pct_bpcer": float(metrics.threshold_at_1pct_bpcer),
        "auc_secondary": float(binary_auc(np.asarray(labels, dtype=int), np.asarray(scores, dtype=float))),
        "bpcer_at_0p5": float(bpcer_05),
        "apcer_at_0p5": float(apcer_05),
    }


def summarize_anchor_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    methods = {
        "E002_raw": "score_e002",
        "E005d_raw": "score_e005d",
        "anchor_A_E002_E005d_per_fold_platt_average": "anchor_A",
        "primary_anchor": "primary_anchor_score",
    }
    rows: list[dict[str, Any]] = []
    for method, col in methods.items():
        if col not in frame.columns or frame[col].isna().all():
            continue
        labels = frame["label"].to_numpy(dtype=int)
        scores = frame[col].to_numpy(dtype=float)
        rows.append({"method": method, "fold": "fold0_fold4", **metric_bundle(labels, scores)})
        for fold, group in frame.groupby("fold", sort=True):
            rows.append({"method": method, "fold": int(fold), **metric_bundle(group["label"].to_numpy(dtype=int), group[col].to_numpy(dtype=float))})
    return pd.DataFrame(rows)


def validate_split_match(anchor: pd.DataFrame, split_dir: Path, folds: tuple[int, ...]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for fold in folds:
        split_path = split_dir / f"leave_one_type_out_fold{fold}.csv"
        if not split_path.exists():
            rows.append({"fold": int(fold), "split_path": str(split_path), "exists": False})
            continue
        split = pd.read_csv(split_path, dtype={"id": str})
        valid_ids = set(split.loc[split["role"] == "valid", "id"].astype(str))
        anchor_ids = set(anchor.loc[anchor["fold"].astype(int) == int(fold), "id"].astype(str))
        rows.append(
            {
                "fold": int(fold),
                "split_path": str(split_path),
                "exists": True,
                "valid_rows": int(len(valid_ids)),
                "anchor_rows": int(len(anchor_ids)),
                "missing_from_anchor": int(len(valid_ids - anchor_ids)),
                "extra_in_anchor": int(len(anchor_ids - valid_ids)),
                "matches": bool(valid_ids == anchor_ids),
            }
        )
    return rows


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
