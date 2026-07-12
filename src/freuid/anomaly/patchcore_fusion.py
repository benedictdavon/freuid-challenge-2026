from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from freuid.anomaly.patchcore_scoring import SCORE_COLUMNS
from freuid.fields.selective_anchor import build_anchor_scores, metric_bundle
from freuid.metrics.freuid import score_metrics


FUSION_WEIGHTS = (0.05, 0.10, 0.15)
E017_ANCHOR_METHOD = "E002_original_E005d_tta_center_crop_0p95"


def rank01(scores: np.ndarray) -> np.ndarray:
    ranks = pd.Series(np.asarray(scores, dtype=float)).rank(method="average").to_numpy(dtype=float)
    if len(ranks) <= 1:
        return np.zeros_like(ranks)
    return (ranks - 1.0) / (len(ranks) - 1.0)


def fold_local_rank_normalize(frame: pd.DataFrame, score_col: str) -> np.ndarray:
    output = np.empty(len(frame), dtype=float)
    for _, group in frame.groupby("fold", sort=True):
        idx = group.index.to_numpy()
        output[idx] = rank01(group[score_col].to_numpy(dtype=float))
    return output


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) <= 1 or np.std(a) == 0.0 or np.std(b) == 0.0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    return _pearson(rank01(a), rank01(b))


def load_e017_anchor_scores(folds: tuple[int, ...], output_dir: Path = Path("outputs/predictions/E017_tta_probe")) -> pd.DataFrame | None:
    required = []
    for fold in folds:
        required.extend(
            [
                output_dir / f"fold{fold}_E002_center_crop_0p95_scores.csv",
                output_dir / f"fold{fold}_E005d_center_crop_0p95_scores.csv",
            ]
        )
    if not all(path.exists() for path in required):
        return None
    import sys

    repo_root = Path(__file__).resolve().parents[3]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from scripts.e017_tta_probe import candidate_scores, load_diagnostic_frame

    frame, _info = load_diagnostic_frame(output_dir, list(folds), ["original", "center_crop_0p95"])
    candidates, _params = candidate_scores(frame, ["original", "center_crop_0p95"])
    if E017_ANCHOR_METHOD not in candidates:
        return None
    return frame[["id", "fold", "label"]].assign(
        anchor_score=pd.Series(candidates[E017_ANCHOR_METHOD], index=frame.index, dtype=float),
        anchor_method=E017_ANCHOR_METHOD,
    )


def load_preferred_anchor_scores(folds: tuple[int, ...], prefer_e017: bool = True) -> tuple[pd.DataFrame, dict[str, Any]]:
    if prefer_e017:
        e017 = load_e017_anchor_scores(folds)
        if e017 is not None:
            return e017.sort_values(["fold", "id"]).reset_index(drop=True), {"anchor_method": E017_ANCHOR_METHOD}
    anchor, info = build_anchor_scores(folds=folds)
    frame = anchor[["id", "fold", "label", "primary_anchor_score"]].rename(columns={"primary_anchor_score": "anchor_score"})
    frame["anchor_method"] = str(info["primary_anchor_column"])
    return frame.sort_values(["fold", "id"]).reset_index(drop=True), {"anchor_method": str(info["primary_anchor_column"]), "anchor_info": info}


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


def evaluate_patchcore_fusions(
    scores: pd.DataFrame,
    anchor: pd.DataFrame,
    *,
    patchcore_cols: list[str] | None = None,
    weights: tuple[float, ...] = FUSION_WEIGHTS,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    patchcore_cols = patchcore_cols or list(SCORE_COLUMNS)
    merged = anchor.merge(scores, on=["id", "fold", "label"], how="inner", validate="one_to_one")
    if len(merged) != len(anchor):
        raise ValueError(f"PatchCore score rows do not match anchor rows: anchor={len(anchor)} merged={len(merged)}.")
    if merged["id"].duplicated().any():
        raise ValueError("Merged fusion frame contains duplicate ids.")

    candidate_scores: dict[str, np.ndarray] = {"anchor_only": merged["anchor_score"].to_numpy(dtype=float)}
    method_meta: dict[str, dict[str, str]] = {"anchor_only": {"patchcore_score": "", "normalization": "none"}}
    for col in patchcore_cols:
        if col not in merged.columns:
            continue
        raw = merged[col].to_numpy(dtype=float)
        if not np.all(np.isfinite(raw)):
            raise ValueError(f"PatchCore score column has non-finite values: {col}")
        ranked = fold_local_rank_normalize(merged, col)
        candidate_scores[f"patchcore_standalone_{col}"] = raw
        method_meta[f"patchcore_standalone_{col}"] = {"patchcore_score": col, "normalization": "raw"}
        for weight in weights:
            method = f"anchor_plus_{weight:.2f}_{col}_fold_rank"
            candidate_scores[method] = (1.0 - weight) * merged["anchor_score"].to_numpy(dtype=float) + weight * ranked
            method_meta[method] = {"patchcore_score": col, "normalization": "fold_rank01"}

    metric_rows: list[dict[str, Any]] = []
    overlap_rows: list[dict[str, Any]] = []
    for fold, group in merged.groupby("fold", sort=True):
        idx = group.index.to_numpy()
        labels = group["label"].to_numpy(dtype=int)
        anchor_scores = candidate_scores["anchor_only"][idx]
        for method, method_scores_all in candidate_scores.items():
            method_scores = method_scores_all[idx]
            metric_rows.append(
                {
                    "fold": int(fold),
                    "method": method,
                    "anchor_method": str(group["anchor_method"].iloc[0]),
                    **method_meta[method],
                    **metric_bundle(labels, method_scores),
                    "pearson_with_anchor": _pearson(anchor_scores, method_scores),
                    "spearman_with_anchor": _spearman(anchor_scores, method_scores),
                }
            )
            overlap_rows.append({"fold": int(fold), "method": method, **error_overlap(labels, anchor_scores, method_scores)})
    return merged, pd.DataFrame(metric_rows), pd.DataFrame(overlap_rows)


def decision_summary(metrics: pd.DataFrame, overlap: pd.DataFrame) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for fold, group in metrics.groupby("fold", sort=True):
        anchor = group.loc[group["method"] == "anchor_only"].iloc[0]
        candidates = group.loc[group["method"] != "anchor_only"].copy()
        candidates["freuid_delta_vs_anchor"] = float(anchor["freuid_error_score"]) - candidates["freuid_error_score"].astype(float)
        candidates["apcer_delta_vs_anchor"] = candidates["apcer_at_1pct_bpcer"].astype(float) - float(anchor["apcer_at_1pct_bpcer"])
        best = candidates.sort_values(["freuid_error_score", "apcer_at_1pct_bpcer", "method"]).iloc[0]
        overlap_row = overlap[(overlap["fold"] == fold) & (overlap["method"] == best["method"])].iloc[0]
        rows.append(
            {
                "fold": int(fold),
                "anchor_freuid": float(anchor["freuid_error_score"]),
                "anchor_apcer": float(anchor["apcer_at_1pct_bpcer"]),
                "best_method": str(best["method"]),
                "best_freuid": float(best["freuid_error_score"]),
                "best_apcer": float(best["apcer_at_1pct_bpcer"]),
                "freuid_delta_vs_anchor": float(best["freuid_delta_vs_anchor"]),
                "apcer_delta_vs_anchor": float(best["apcer_delta_vs_anchor"]),
                "recovered_anchor_false_negatives": int(overlap_row["recovered_anchor_false_negatives"]),
                "new_false_negatives_vs_anchor": int(overlap_row["new_false_negatives_vs_anchor"]),
            }
        )
    improves = [row["freuid_delta_vs_anchor"] >= 0.005 and row["apcer_delta_vs_anchor"] <= 0.001 for row in rows]
    worsens = [row["freuid_delta_vs_anchor"] < 0.0 or row["apcer_delta_vs_anchor"] > 0.001 for row in rows]
    verdict = "promote_to_full_folds" if any(improves) and not any(worsens) else "reject_or_deprioritize"
    if len(improves) >= 2 and all(improves) and not any(worsens):
        verdict = "strong_promote_to_full_folds"
    return {"verdict": verdict, "fold_results": rows}
