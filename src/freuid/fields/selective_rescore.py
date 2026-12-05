from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from freuid.embeddings.e014_probe import rank01
from freuid.fields.selective_anchor import metric_bundle
from freuid.metrics.freuid import score_metrics


FIELD_SCORE_GROUPS: dict[str, list[str]] = {
    "signature_field_anomaly": ["signature_present", "signature_area_ratio", "signature_region_crop_score", "signature_position_x", "signature_position_y"],
    "portrait_field_anomaly": [
        "main_face_score",
        "main_portrait_score",
        "portrait_box_area_ratio",
        "face_area_over_portrait_area",
        "face_inside_portrait_ratio",
        "face_center_offset_from_portrait_center",
        "num_face_instances",
        "secondary_face_count",
    ],
    "code_field_anomaly": ["barcode_present", "qr_present", "bottom_code_present", "code_area_ratio", "bottom_code_area_ratio", "code_crop_score"],
    "symbol_field_anomaly": ["symbol_count", "symbol_area_ratio", "stamp_or_seal_present", "largest_symbol_crop_score"],
}


def merge_anchor_features(anchor: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    feature = features.copy()
    drop_cols = [col for col in ["fold", "label"] if col in feature.columns]
    feature = feature.drop(columns=drop_cols)
    merged = anchor.merge(feature, on="id", how="left", validate="one_to_one")
    merged["has_sam3_features"] = merged["gate_name"].notna().astype(int) if "gate_name" in merged.columns else 0
    if "gate_name" not in merged.columns:
        merged["gate_name"] = ""
    numeric_cols = merged.select_dtypes(include=[np.number]).columns
    merged[numeric_cols] = merged[numeric_cols].replace([np.inf, -np.inf], np.nan)
    feature_numeric_cols = [col for col in numeric_cols if col not in {"fold", "label", "score_e002", "score_e005d", "score_e014_best_fusion_if_available", "anchor_A", "anchor_B_if_available", "primary_anchor_score"}]
    merged[feature_numeric_cols] = merged[feature_numeric_cols].fillna(0.0)
    return merged


def available_feature_cols(frame: pd.DataFrame, requested: list[str]) -> list[str]:
    return [col for col in requested if col in frame.columns]


def anomaly_score(frame: pd.DataFrame, feature_cols: list[str], gated_mask: pd.Series) -> pd.Series:
    scores = pd.Series(0.5, index=frame.index, dtype=float)
    cols = available_feature_cols(frame, feature_cols)
    if not cols:
        return scores
    gated = frame.loc[gated_mask].copy()
    if len(gated) < 2:
        return scores
    raw = pd.Series(0.0, index=gated.index, dtype=float)
    for fold, group in gated.groupby("fold", sort=True):
        idx = group.index
        values = group[cols].astype(float)
        med = values.median(axis=0)
        mad = (values - med).abs().median(axis=0).replace(0.0, np.nan)
        scale = mad.fillna(values.std(axis=0).replace(0.0, np.nan)).fillna(1.0)
        z = ((values - med) / scale).abs()
        raw.loc[idx] = z.mean(axis=1).to_numpy(dtype=float)
    for fold, group in raw.groupby(frame.loc[raw.index, "fold"], sort=True):
        if len(group) <= 1 or group.nunique() <= 1:
            scores.loc[group.index] = 0.5
        else:
            scores.loc[group.index] = rank01(group.to_numpy(dtype=float))
    return scores.clip(0.0, 1.0)


def add_field_scores(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    out = frame.copy()
    gated_mask = out["has_sam3_features"].astype(bool)
    score_cols: list[str] = []
    for name, cols in FIELD_SCORE_GROUPS.items():
        out[name] = anomaly_score(out, cols, gated_mask)
        score_cols.append(name)
    linear_cols = sorted({col for cols in FIELD_SCORE_GROUPS.values() for col in cols if col in out.columns})
    out["linear_feature_anomaly"] = anomaly_score(out, linear_cols, gated_mask)
    score_cols.append("linear_feature_anomaly")
    return out, score_cols


def selective_blend(anchor_scores: pd.Series, field_scores: pd.Series, gated_mask: pd.Series, weight: float) -> pd.Series:
    out = anchor_scores.astype(float).copy()
    mask = gated_mask.astype(bool)
    out.loc[mask] = (1.0 - float(weight)) * anchor_scores.loc[mask].astype(float) + float(weight) * field_scores.loc[mask].astype(float)
    return out


def fixed_blend_candidates(frame: pd.DataFrame, field_score_cols: list[str]) -> dict[str, pd.Series]:
    candidates: dict[str, pd.Series] = {"primary_anchor": frame["primary_anchor_score"].astype(float)}
    gated_mask = frame["has_sam3_features"].astype(bool)
    for field_col in field_score_cols:
        for weight in (0.05, 0.10, 0.15):
            method = f"anchor_{1.0 - weight:.2f}_{field_col}_{weight:.2f}"
            candidates[method] = selective_blend(frame["primary_anchor_score"], frame[field_col], gated_mask, weight)
    return candidates


def foldswap_logistic_candidate(frame: pd.DataFrame) -> tuple[pd.Series | None, dict[str, Any]]:
    feature_cols = sorted({col for cols in FIELD_SCORE_GROUPS.values() for col in cols if col in frame.columns})
    if not feature_cols:
        return None, {"skipped": True, "reason": "no_feature_columns"}
    output = frame["primary_anchor_score"].astype(float).copy()
    details: dict[str, Any] = {"feature_cols": feature_cols, "folds": {}}
    folds = sorted(frame["fold"].astype(int).unique())
    if set(folds) != {0, 4}:
        return None, {"skipped": True, "reason": f"expected_folds_0_4_found_{folds}"}
    for train_fold, valid_fold in [(4, 0), (0, 4)]:
        train = frame.loc[(frame["fold"].astype(int) == train_fold) & (frame["has_sam3_features"].astype(bool))]
        valid = frame.loc[(frame["fold"].astype(int) == valid_fold) & (frame["has_sam3_features"].astype(bool))]
        if len(train) < 10 or len(valid) == 0 or train["label"].nunique() < 2:
            details["folds"][str(valid_fold)] = {"skipped": True, "train_rows": int(len(train)), "valid_rows": int(len(valid))}
            continue
        scaler = StandardScaler()
        train_x = scaler.fit_transform(train[feature_cols].astype(float).to_numpy())
        valid_x = scaler.transform(valid[feature_cols].astype(float).to_numpy())
        model = LogisticRegression(C=0.05, class_weight="balanced", solver="lbfgs", max_iter=2000, random_state=42)
        model.fit(train_x, train["label"].to_numpy(dtype=int))
        output.loc[valid.index] = model.predict_proba(valid_x)[:, 1]
        details["folds"][str(valid_fold)] = {
            "skipped": False,
            "train_fold": int(train_fold),
            "train_rows": int(len(train)),
            "valid_rows": int(len(valid)),
            "intercept": float(model.intercept_[0]),
        }
    if all(value.get("skipped", False) for value in details["folds"].values()):
        return None, {"skipped": True, "reason": "no_fold_had_enough_gated_rows", "details": details}
    return output, details


def evaluate_candidates(frame: pd.DataFrame, candidates: dict[str, pd.Series]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for method, scores in candidates.items():
        for fold, group in frame.assign(_score=scores).groupby("fold", sort=True):
            rows.append({"method": method, "fold": int(fold), **metric_bundle(group["label"].to_numpy(dtype=int), group["_score"].to_numpy(dtype=float))})
    return pd.DataFrame(rows).sort_values(["fold", "freuid_error_score", "apcer_at_1pct_bpcer", "method"]).reset_index(drop=True)


def error_overlap(frame: pd.DataFrame, candidates: dict[str, pd.Series]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    baseline = candidates["primary_anchor"]
    for method, scores in candidates.items():
        if method == "primary_anchor":
            continue
        for fold, group in frame.assign(_baseline=baseline, _score=scores).groupby("fold", sort=True):
            labels = group["label"].to_numpy(dtype=int)
            base_scores = group["_baseline"].to_numpy(dtype=float)
            cand_scores = group["_score"].to_numpy(dtype=float)
            base_thr = score_metrics(labels, base_scores).threshold_at_1pct_bpcer
            cand_thr = score_metrics(labels, cand_scores).threshold_at_1pct_bpcer
            base_pred = base_scores >= base_thr
            cand_pred = cand_scores >= cand_thr
            fraud = labels == 1
            genuine = labels == 0
            base_fn = fraud & ~base_pred
            cand_fn = fraud & ~cand_pred
            base_fp = genuine & base_pred
            cand_fp = genuine & cand_pred
            rows.append(
                {
                    "method": method,
                    "fold": int(fold),
                    "baseline_false_negatives": int(base_fn.sum()),
                    "method_false_negatives": int(cand_fn.sum()),
                    "recovered_anchor_false_negatives": int((base_fn & cand_pred).sum()),
                    "new_false_negatives_vs_anchor": int((~base_fn & cand_fn & fraud).sum()),
                    "baseline_false_positives": int(base_fp.sum()),
                    "method_false_positives": int(cand_fp.sum()),
                    "new_false_positives_vs_anchor": int((~base_fp & cand_fp & genuine).sum()),
                    "recovered_anchor_false_positives": int((base_fp & ~cand_pred).sum()),
                }
            )
    return pd.DataFrame(rows)


def promotion_decision(metrics: pd.DataFrame, overlap: pd.DataFrame) -> dict[str, Any]:
    decisions: list[dict[str, Any]] = []
    for fold, group in metrics.groupby("fold", sort=True):
        baseline = group.loc[group["method"] == "primary_anchor"].iloc[0]
        candidates = group.loc[group["method"] != "primary_anchor"].sort_values(["freuid_error_score", "apcer_at_1pct_bpcer"])
        if candidates.empty:
            continue
        best = candidates.iloc[0]
        overlap_row = overlap.loc[(overlap["fold"].astype(int) == int(fold)) & (overlap["method"] == best["method"])]
        new_fn = int(overlap_row["new_false_negatives_vs_anchor"].iloc[0]) if len(overlap_row) else 0
        decisions.append(
            {
                "fold": int(fold),
                "best_method": str(best["method"]),
                "baseline_freuid": float(baseline["freuid_error_score"]),
                "best_freuid": float(best["freuid_error_score"]),
                "freuid_delta": float(baseline["freuid_error_score"] - best["freuid_error_score"]),
                "baseline_apcer": float(baseline["apcer_at_1pct_bpcer"]),
                "best_apcer": float(best["apcer_at_1pct_bpcer"]),
                "new_false_negatives_vs_anchor": new_fn,
                "promote_fold": bool(
                    (float(baseline["freuid_error_score"]) - float(best["freuid_error_score"]) >= 0.005)
                    and (float(best["apcer_at_1pct_bpcer"]) <= float(baseline["apcer_at_1pct_bpcer"]) + 1e-12)
                    and new_fn <= 1
                ),
            }
        )
    strong = len(decisions) == 2 and all(row["promote_fold"] for row in decisions)
    weak = any(row["promote_fold"] for row in decisions)
    if strong:
        verdict = "promote_strong_both_folds_improve"
    elif weak:
        verdict = "diagnostic_only_one_fold_improves"
    else:
        verdict = "reject_or_deprioritize_no_selective_rescore_gain"
    return {"verdict": verdict, "fold_decisions": decisions}
