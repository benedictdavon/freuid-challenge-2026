from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from freuid.embeddings.e014_probe import rank01
from freuid.fields.selective_anchor import build_anchor_scores, metric_bundle
from freuid.metrics.freuid import score_metrics


E016_SCORE_COLUMNS = [
    "doc_crop_score",
    "inner_doc_score",
    "border_score_max",
    "border_score_mean",
    "corner_score_max",
    "corner_score_mean",
    "center_texture_score",
    "region_score_max",
    "region_score_std",
    "border_pristine_knn_distance",
    "corner_pristine_knn_distance",
]
FUSION_WEIGHTS = (0.05, 0.10, 0.15)


def rank_normalize_by_fold(frame: pd.DataFrame, score_col: str) -> np.ndarray:
    out = np.full(len(frame), np.nan, dtype=float)
    for _fold, group in frame.groupby("fold", sort=True):
        idx = group.index.to_numpy()
        values = group[score_col].to_numpy(dtype=float)
        finite = np.isfinite(values)
        if finite.sum() == 0:
            out[idx] = 0.5
            continue
        ranked = np.full(len(values), 0.5, dtype=float)
        ranked[finite] = rank01(values[finite])
        out[idx] = ranked
    return out


def load_fusion_frame(region_scores: pd.DataFrame, *, folds: tuple[int, ...] = (0, 4)) -> tuple[pd.DataFrame, dict[str, Any]]:
    anchor, info = build_anchor_scores(folds=folds)
    merged = anchor.merge(region_scores, on=["id", "fold", "label"], how="inner", validate="one_to_one")
    if len(merged) != len(anchor):
        raise ValueError(f"Anchor/region score mismatch: anchor={len(anchor)} merged={len(merged)}")
    return merged.sort_values(["fold", "id"]).reset_index(drop=True), info


def evaluate_anchor_and_region_fusions(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, np.ndarray]]:
    methods: dict[str, np.ndarray] = {"anchor_only": frame["primary_anchor_score"].to_numpy(dtype=float)}
    available = [col for col in E016_SCORE_COLUMNS if col in frame.columns and frame[col].notna().any()]
    for col in available:
        normalized = rank_normalize_by_fold(frame, col)
        for weight in FUSION_WEIGHTS:
            anchor_weight = 1.0 - weight
            methods[f"anchor_{anchor_weight:.2f}_{col}_rank_{weight:.2f}"] = (
                anchor_weight * frame["primary_anchor_score"].to_numpy(dtype=float) + weight * normalized
            )

    metric_rows: list[dict[str, Any]] = []
    overlap_rows: list[dict[str, Any]] = []
    for fold, group in frame.groupby("fold", sort=True):
        labels = group["label"].to_numpy(dtype=int)
        anchor_scores = group["primary_anchor_score"].to_numpy(dtype=float)
        for method, scores in methods.items():
            fold_scores = scores[group.index.to_numpy()]
            metric_rows.append(
                {
                    "fold": int(fold),
                    "method": method,
                    "normalization": "fold_rank01" if method != "anchor_only" else "none",
                    **metric_bundle(labels, fold_scores),
                    "score_correlation_with_anchor": _corr(anchor_scores, fold_scores),
                }
            )
            overlap_rows.append({"fold": int(fold), "method": method, **error_overlap(labels, anchor_scores, fold_scores)})
    return pd.DataFrame(metric_rows), pd.DataFrame(overlap_rows), methods


def _corr(left: np.ndarray, right: np.ndarray) -> float:
    if len(left) < 2 or np.std(left) == 0.0 or np.std(right) == 0.0:
        return float("nan")
    return float(np.corrcoef(left, right)[0, 1])


def error_overlap(labels: np.ndarray, anchor_scores: np.ndarray, candidate_scores: np.ndarray) -> dict[str, int]:
    labels = np.asarray(labels).astype(int)
    anchor_threshold = score_metrics(labels, anchor_scores).threshold_at_1pct_bpcer
    candidate_threshold = score_metrics(labels, candidate_scores).threshold_at_1pct_bpcer
    anchor_pred = np.asarray(anchor_scores) >= anchor_threshold
    candidate_pred = np.asarray(candidate_scores) >= candidate_threshold
    fraud = labels == 1
    genuine = labels == 0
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
        "recovered_anchor_false_positives": int((anchor_fp & ~candidate_fp).sum()),
    }


def promotion_decision(metrics: pd.DataFrame, overlap: pd.DataFrame, *, min_delta: float = 0.005) -> dict[str, Any]:
    decisions: list[dict[str, Any]] = []
    promote = False
    for fold, group in metrics.groupby("fold", sort=True):
        baseline = group.loc[group["method"] == "anchor_only"].iloc[0]
        candidates = group.loc[group["method"] != "anchor_only"].copy()
        if candidates.empty:
            decisions.append({"fold": int(fold), "promote_fold": False, "reason": "no_candidates"})
            continue
        candidates["freuid_delta"] = float(baseline["freuid_error_score"]) - candidates["freuid_error_score"].astype(float)
        candidates = candidates.sort_values(["freuid_error_score", "apcer_at_1pct_bpcer", "audet", "auc_secondary"], ascending=[True, True, True, False])
        best = candidates.iloc[0]
        best_overlap = overlap[(overlap["fold"].astype(int) == int(fold)) & (overlap["method"] == best["method"])].iloc[0]
        promote_fold = (
            float(best["freuid_delta"]) >= min_delta
            and float(best["apcer_at_1pct_bpcer"]) <= float(baseline["apcer_at_1pct_bpcer"]) + 1e-12
            and int(best_overlap["new_false_negatives_vs_anchor"]) <= max(10, int(best_overlap["recovered_anchor_false_negatives"]))
        )
        promote = promote or bool(promote_fold)
        decisions.append(
            {
                "fold": int(fold),
                "best_method": str(best["method"]),
                "baseline_freuid": float(baseline["freuid_error_score"]),
                "best_freuid": float(best["freuid_error_score"]),
                "freuid_delta": float(best["freuid_delta"]),
                "baseline_apcer": float(baseline["apcer_at_1pct_bpcer"]),
                "best_apcer": float(best["apcer_at_1pct_bpcer"]),
                "recovered_anchor_false_negatives": int(best_overlap["recovered_anchor_false_negatives"]),
                "new_false_negatives_vs_anchor": int(best_overlap["new_false_negatives_vs_anchor"]),
                "promote_fold": bool(promote_fold),
            }
        )
    strong = len(decisions) >= 2 and all(row.get("promote_fold", False) for row in decisions)
    verdict = "promote_allfold" if promote else "reject_or_diagnostic_only"
    if strong:
        verdict = "strong_promote_allfold"
    return {"promote_to_allfold": bool(promote), "strong_promote": bool(strong), "verdict": verdict, "fold_decisions": decisions}

