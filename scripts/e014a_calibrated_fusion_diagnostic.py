from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from freuid.embeddings.e014_probe import method_metrics, rank01
from freuid.metrics.freuid import bpcer_apcer_at_threshold, score_metrics
from freuid.pipeline import binary_auc


E002_ID = "E002_effv2s_384_typegkf_pretrained"
E005D_ID = "E005d_effv2s_384_e002_safe_aug_lr1e4"
E014_ID = "E014a_e005d_embedding_svm_knn_anomaly_probe"

OOF_DIR = Path("outputs/oof")
E014_PREDICTIONS = Path("outputs/predictions") / E014_ID / "oof_predictions.csv"
E014_REPORT_DIR = Path("reports") / E014_ID
REPORT_DIR = Path("reports") / "E014a_calibrated_fusion_diagnostic"
EPS = 1e-6


def safe_logit(scores: np.ndarray) -> np.ndarray:
    return logit(np.clip(scores.astype(float), EPS, 1.0 - EPS))


def load_oof(exp_id: str) -> pd.DataFrame:
    path = OOF_DIR / f"{exp_id}_oof.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    frame = pd.read_csv(path, dtype={"id": str})
    required = {"id", "label", "fold", "score"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{path} missing columns: {sorted(missing)}")
    if frame["id"].duplicated().any():
        raise ValueError(f"{path} contains duplicate ids.")
    folds = set(frame["fold"].astype(int).unique())
    if folds != {0, 1, 2, 3, 4}:
        raise ValueError(f"{path} expected folds [0, 1, 2, 3, 4], found {sorted(folds)}")
    return frame[["id", "label", "fold", "score"]].copy()


def load_e014_oof() -> pd.DataFrame:
    if not E014_PREDICTIONS.exists():
        raise FileNotFoundError(E014_PREDICTIONS)
    frame = pd.read_csv(E014_PREDICTIONS, dtype={"id": str})
    required = {"id", "label", "fold", "score__E005d"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{E014_PREDICTIONS} missing columns: {sorted(missing)}")
    if frame["id"].duplicated().any():
        raise ValueError(f"{E014_PREDICTIONS} contains duplicate ids.")
    return frame


def metric_bundle(labels: np.ndarray, scores: np.ndarray) -> dict[str, float | int]:
    metrics = score_metrics(labels.astype(int), scores.astype(float))
    bpcer_05, apcer_05 = bpcer_apcer_at_threshold(labels.astype(int), scores.astype(float), threshold=0.5)
    return {
        "rows": int(len(labels)),
        "positives": int((labels == 1).sum()),
        "negatives": int((labels == 0).sum()),
        "freuid_error_score": float(metrics.freuid_error_score),
        "audet": float(metrics.audet),
        "apcer_at_1pct_bpcer": float(metrics.apcer_at_1pct_bpcer),
        "bpcer_at_threshold": float(metrics.bpcer_at_threshold),
        "threshold_at_1pct_bpcer": float(metrics.threshold_at_1pct_bpcer),
        "auc_secondary": float(binary_auc(labels.astype(int), scores.astype(float))),
        "bpcer_at_0p5": float(bpcer_05),
        "apcer_at_0p5": float(apcer_05),
        "score_min": float(np.min(scores)),
        "score_mean": float(np.mean(scores)),
        "score_max": float(np.max(scores)),
    }


def metric_row(method: str, labels: np.ndarray, scores: np.ndarray, notes: str = "") -> dict[str, Any]:
    return {"method": method, **metric_bundle(labels, scores), "notes": notes}


def markdown_table(df: pd.DataFrame, cols: list[str], digits: int = 6) -> str:
    view = df[cols].copy()
    for col in view.columns:
        if pd.api.types.is_float_dtype(view[col]):
            view[col] = view[col].map(lambda value: "" if pd.isna(value) else f"{value:.{digits}f}")
    view = view.astype(str)
    header = "| " + " | ".join(view.columns) + " |"
    separator = "| " + " | ".join(["---"] * len(view.columns)) + " |"
    rows = ["| " + " | ".join(row) + " |" for row in view.to_numpy()]
    return "\n".join([header, separator, *rows])


def fit_platt(scores: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    x = safe_logit(scores)
    y = labels.astype(float)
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


def per_fold_rank_scores(frame: pd.DataFrame, score_col: str) -> np.ndarray:
    out = np.empty(len(frame), dtype=float)
    for _, group in frame.groupby("fold", sort=True):
        idx = group.index.to_numpy()
        out[idx] = rank01(group[score_col].to_numpy(dtype=float))
    return out


def best_e014_columns(e014: pd.DataFrame) -> tuple[str, str, dict[str, Any]]:
    metrics = pd.read_csv(E014_REPORT_DIR / "allfold_oof_metrics.csv")
    fusion = pd.read_csv(E014_REPORT_DIR / "allfold_oof_fusion_metrics.csv")

    standalone = metrics[metrics["method"] != "E005d"].sort_values(
        ["freuid_error_score", "apcer_at_1pct_bpcer", "audet", "auc_secondary"],
        ascending=[True, True, True, False],
    ).iloc[0]
    standalone_method = str(standalone["method"])
    standalone_col = f"score__{standalone_method}"
    if standalone_col not in e014.columns:
        raise ValueError(f"Best E014 standalone column not found: {standalone_col}")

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
        "best_standalone_method": standalone_method,
        "best_standalone_column": standalone_col,
        "best_standalone_freuid": float(standalone["freuid_error_score"]),
        "best_fusion_method": str(best_fusion["method"]),
        "best_fusion_base_method": base_method,
        "best_fusion_column": "score__best_e014_fusion",
        "best_fusion_freuid": float(best_fusion["freuid_error_score"]),
        "best_fusion_e005d_weight": e005d_weight,
        "best_fusion_e014_weight": e014_weight,
    }
    return standalone_col, "score__best_e014_fusion", info


def merge_inputs() -> tuple[pd.DataFrame, dict[str, Any]]:
    e002 = load_oof(E002_ID).rename(columns={"score": "score_e002"})
    e005d = load_oof(E005D_ID).rename(columns={"score": "score_e005d"})
    e014 = load_e014_oof()
    standalone_col, fusion_col, e014_info = best_e014_columns(e014)
    e014_view = e014[["id", "label", "fold", standalone_col, fusion_col]].rename(
        columns={standalone_col: "score_e014_best_standalone", fusion_col: "score_e014_best_fusion"}
    )

    merged = e002.merge(e005d, on=["id", "label", "fold"], how="inner", validate="one_to_one")
    merged = merged.merge(e014_view, on=["id", "label", "fold"], how="inner", validate="one_to_one")
    if len(merged) != len(e002) or len(merged) != len(e005d) or len(merged) != len(e014):
        raise ValueError(f"OOF overlap mismatch: E002={len(e002)}, E005d={len(e005d)}, E014={len(e014)}, merged={len(merged)}")
    return merged.sort_values(["fold", "id"]).reset_index(drop=True), e014_info


def add_anchor_scores(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    calibrated, params = per_fold_platt(frame, ["score_e002", "score_e005d"])
    calibrated["score_anchor_e005d_platt"] = calibrated["score_e005d_per_fold_platt"]
    calibrated["score_anchor_e002_e005d_platt_average"] = (
        0.5 * calibrated["score_e002_per_fold_platt"] + 0.5 * calibrated["score_e005d_per_fold_platt"]
    )
    calibrated["score_e014_best_standalone_rank"] = per_fold_rank_scores(calibrated, "score_e014_best_standalone")
    return calibrated, {"per_fold_platt": params}


def fixed_weight_metrics(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    labels = frame["label"].to_numpy(dtype=int)
    rows: list[dict[str, Any]] = []
    fold_rows: list[dict[str, Any]] = []
    anchors = {
        "E005d_per_fold_platt": "score_anchor_e005d_platt",
        "E002_E005d_per_fold_platt_average": "score_anchor_e002_e005d_platt_average",
    }
    e014_sources = {
        "best_e014_standalone_rank": "score_e014_best_standalone_rank",
        "best_e014_fusion": "score_e014_best_fusion",
    }
    for anchor_name, anchor_col in anchors.items():
        for source_name, e014_col in e014_sources.items():
            for e014_weight in (0.05, 0.10, 0.15):
                anchor_weight = 1.0 - e014_weight
                method = f"{anchor_name}_{anchor_weight:.2f}_{source_name}_{e014_weight:.2f}"
                scores = anchor_weight * frame[anchor_col].to_numpy(dtype=float) + e014_weight * frame[e014_col].to_numpy(dtype=float)
                rows.append(
                    metric_row(
                        method,
                        labels,
                        scores,
                        "Fixed-weight blend of calibrated anchor and existing E014 OOF score.",
                    )
                )
                for fold, group in frame.assign(_score=scores).groupby("fold", sort=True):
                    fold_rows.append(
                        {
                            "method": method,
                            "fold": int(fold),
                            **metric_bundle(group["label"].to_numpy(dtype=int), group["_score"].to_numpy(dtype=float)),
                        }
                    )
    metrics = pd.DataFrame(rows).sort_values(
        ["freuid_error_score", "apcer_at_1pct_bpcer", "audet", "auc_secondary"],
        ascending=[True, True, True, False],
    )
    fold_metrics = pd.DataFrame(fold_rows).sort_values(["method", "fold"]).reset_index(drop=True)
    return metrics.reset_index(drop=True), fold_metrics


def meta_fusion(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    feature_cols = ["score_e002", "score_e005d", "score_e014_best_standalone", "score_e014_best_fusion"]
    labels = frame["label"].to_numpy(dtype=int)
    meta_scores = np.empty(len(frame), dtype=float)
    fold_rows: list[dict[str, Any]] = []
    params: dict[str, Any] = {"feature_cols": feature_cols, "folds": {}}

    for fold in sorted(frame["fold"].astype(int).unique()):
        train_mask = frame["fold"].astype(int).to_numpy() != fold
        valid_mask = ~train_mask
        train_x = frame.loc[train_mask, feature_cols].to_numpy(dtype=float)
        valid_x = frame.loc[valid_mask, feature_cols].to_numpy(dtype=float)
        train_y = labels[train_mask]

        scaler = StandardScaler()
        train_t = scaler.fit_transform(train_x)
        valid_t = scaler.transform(valid_x)
        model = LogisticRegression(C=1.0, class_weight="balanced", solver="lbfgs", max_iter=2000, random_state=42)
        model.fit(train_t, train_y)
        fold_scores = model.predict_proba(valid_t)[:, 1]
        meta_scores[valid_mask] = fold_scores

        fold_rows.append(
            {
                "method": "fold_aware_logistic_meta_fusion",
                "fold": int(fold),
                **metric_bundle(labels[valid_mask], fold_scores),
            }
        )
        params["folds"][str(int(fold))] = {
            "train_rows": int(train_mask.sum()),
            "valid_rows": int(valid_mask.sum()),
            "intercept": float(model.intercept_[0]),
            "coef": {col: float(coef) for col, coef in zip(feature_cols, model.coef_[0])},
            "scaler_mean": {col: float(value) for col, value in zip(feature_cols, scaler.mean_)},
            "scaler_scale": {col: float(value) for col, value in zip(feature_cols, scaler.scale_)},
        }

    metrics = pd.DataFrame(
        [
            metric_row(
                "fold_aware_logistic_meta_fusion",
                labels,
                meta_scores,
                "Train meta-model on folds != k and evaluate on fold k.",
            )
        ]
    )
    scored = frame[["id", "label", "fold", *feature_cols]].copy()
    scored["score_meta_logistic"] = meta_scores
    return metrics, pd.DataFrame(fold_rows).sort_values(["method", "fold"]).reset_index(drop=True), {"meta_model": params, "scores": scored}


def baseline_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    labels = frame["label"].to_numpy(dtype=int)
    methods = {
        "E002_raw": "score_e002",
        "E005d_raw": "score_e005d",
        "E005d_per_fold_platt": "score_anchor_e005d_platt",
        "E002_E005d_per_fold_platt_average": "score_anchor_e002_e005d_platt_average",
        "E014_best_standalone_raw": "score_e014_best_standalone",
        "E014_best_standalone_rank": "score_e014_best_standalone_rank",
        "E014_best_fusion": "score_e014_best_fusion",
    }
    rows = [metric_row(method, labels, frame[col].to_numpy(dtype=float)) for method, col in methods.items()]
    return pd.DataFrame(rows).sort_values(
        ["freuid_error_score", "apcer_at_1pct_bpcer", "audet", "auc_secondary"],
        ascending=[True, True, True, False],
    ).reset_index(drop=True)


def write_report(
    baseline: pd.DataFrame,
    fixed: pd.DataFrame,
    meta: pd.DataFrame,
    e014_info: dict[str, Any],
) -> None:
    best_fixed = fixed.iloc[0]
    meta_row = meta.iloc[0]
    lines = [
        "# E014a Calibrated Fusion Diagnostic",
        "",
        "This diagnostic uses existing OOF predictions only. No model inference, embedding extraction, public-test scoring, or submission generation was run.",
        "",
        "## Selected E014 Inputs",
        "",
        f"- Best standalone: `{e014_info['best_standalone_method']}` FREUID {e014_info['best_standalone_freuid']:.6f}",
        f"- Best fusion: `{e014_info['best_fusion_method']}` FREUID {e014_info['best_fusion_freuid']:.6f}",
        "",
        "## Baselines",
        "",
        markdown_table(
            baseline,
            ["method", "freuid_error_score", "audet", "apcer_at_1pct_bpcer", "auc_secondary", "threshold_at_1pct_bpcer"],
        ),
        "",
        "## Fixed-Weight Blends",
        "",
        markdown_table(
            fixed,
            ["method", "freuid_error_score", "audet", "apcer_at_1pct_bpcer", "auc_secondary", "threshold_at_1pct_bpcer"],
        ),
        "",
        "## Fold-Aware Logistic Meta-Fusion",
        "",
        markdown_table(
            meta,
            ["method", "freuid_error_score", "audet", "apcer_at_1pct_bpcer", "auc_secondary", "threshold_at_1pct_bpcer"],
        ),
        "",
        "## Decision Notes",
        "",
        f"- Best fixed blend: `{best_fixed['method']}` FREUID {float(best_fixed['freuid_error_score']):.6f}.",
        f"- Fold-aware logistic meta-fusion FREUID: {float(meta_row['freuid_error_score']):.6f}.",
        "- Fixed blends include both the requested best E014 standalone signal, rank-normalized per fold for scale compatibility, and the existing best E014 rank-fusion score.",
        "- Logistic meta-fusion trains only on folds != k for each held-out fold k, but the E014 standalone/fusion choices themselves come from the existing E014 OOF diagnostics.",
        "",
        "## Generated Artifacts",
        "",
        f"- `{REPORT_DIR / 'baseline_metrics.csv'}`",
        f"- `{REPORT_DIR / 'fixed_weight_metrics.csv'}`",
        f"- `{REPORT_DIR / 'fixed_weight_fold_metrics.csv'}`",
        f"- `{REPORT_DIR / 'meta_fusion_metrics.csv'}`",
        f"- `{REPORT_DIR / 'meta_fusion_fold_metrics.csv'}`",
        f"- `{REPORT_DIR / 'meta_fusion_oof_predictions.csv'}`",
        f"- `{REPORT_DIR / 'diagnostic_params.json'}`",
    ]
    (REPORT_DIR / "E014a_calibrated_fusion_diagnostic.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    merged, e014_info = merge_inputs()
    merged, platt_info = add_anchor_scores(merged)

    baseline = baseline_metrics(merged)
    fixed, fixed_fold = fixed_weight_metrics(merged)
    meta, meta_fold, meta_info = meta_fusion(merged)

    baseline.to_csv(REPORT_DIR / "baseline_metrics.csv", index=False)
    fixed.to_csv(REPORT_DIR / "fixed_weight_metrics.csv", index=False)
    fixed_fold.to_csv(REPORT_DIR / "fixed_weight_fold_metrics.csv", index=False)
    meta.to_csv(REPORT_DIR / "meta_fusion_metrics.csv", index=False)
    meta_fold.to_csv(REPORT_DIR / "meta_fusion_fold_metrics.csv", index=False)
    meta_info["scores"].to_csv(REPORT_DIR / "meta_fusion_oof_predictions.csv", index=False)
    (REPORT_DIR / "diagnostic_params.json").write_text(
        json.dumps({"e014": e014_info, "calibration": platt_info, "meta_model": meta_info["meta_model"]}, indent=2) + "\n",
        encoding="utf-8",
    )
    write_report(baseline, fixed, meta, e014_info)

    print(f"best_fixed_method={fixed.iloc[0]['method']}")
    print(f"best_fixed_freuid={float(fixed.iloc[0]['freuid_error_score']):.6f}")
    print(f"meta_fusion_freuid={float(meta.iloc[0]['freuid_error_score']):.6f}")
    print(f"report={REPORT_DIR / 'E014a_calibrated_fusion_diagnostic.md'}")


if __name__ == "__main__":
    main()
