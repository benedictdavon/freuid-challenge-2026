#!/usr/bin/env python
"""Evaluate E017 E005d seed-bagging OOF candidates."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from freuid.metrics.freuid import bpcer_apcer_at_threshold, score_metrics


E002_ID = "E002_effv2s_384_typegkf_pretrained"
E005D_ID = "E005d_effv2s_384_e002_safe_aug_lr1e4"
DEFAULT_NEW_SEED_ID = "E017_e005d_seed_bagging_probe_seed202"
DEFAULT_REPORT_DIR = Path("reports") / DEFAULT_NEW_SEED_ID
DEFAULT_OUTPUT_DIR = Path("outputs/predictions") / DEFAULT_NEW_SEED_ID
E014_ID = "E014a_e005d_embedding_svm_knn_anomaly_probe"
PRIMARY_ANCHOR = "primary_anchor_current_best_available"
MAIN_SEED_BAG_CANDIDATE = "E002_E005d_seed42_seed202_per_fold_platt_average"
EPS = 1e-6


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--new-seed-id", default=DEFAULT_NEW_SEED_ID)
    parser.add_argument("--oof-dir", type=Path, default=Path("outputs/oof"))
    parser.add_argument("--folds", type=int, nargs="*", default=None)
    parser.add_argument(
        "--e014-oof",
        type=Path,
        default=Path("outputs/predictions") / E014_ID / "oof_predictions.csv",
    )
    parser.add_argument("--e014-report-dir", type=Path, default=Path("reports") / E014_ID)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--max-material-freuid-worse", type=float, default=0.002)
    parser.add_argument("--max-material-apcer-worse", type=float, default=0.002)
    return parser.parse_args()


def _rename_oof(frame: pd.DataFrame, score_name: str) -> pd.DataFrame:
    return frame.rename(columns={"score": score_name})[["id", "label", "fold", score_name]].copy()


def binary_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=float)
    for value in np.unique(scores):
        tied = scores == value
        if tied.sum() > 1:
            ranks[tied] = ranks[tied].mean()
    rank_sum_pos = ranks[labels == 1].sum()
    return float((rank_sum_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def metric_bundle(labels: np.ndarray, scores: np.ndarray) -> dict[str, float | int]:
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)
    metrics = score_metrics(labels, scores)
    bpcer_05, apcer_05 = bpcer_apcer_at_threshold(labels, scores, threshold=0.5)
    return {
        "rows": int(len(labels)),
        "positives": int((labels == 1).sum()),
        "negatives": int((labels == 0).sum()),
        "freuid_error_score": float(metrics.freuid_error_score),
        "audet": float(metrics.audet),
        "apcer_at_1pct_bpcer": float(metrics.apcer_at_1pct_bpcer),
        "bpcer_at_threshold": float(metrics.bpcer_at_threshold),
        "threshold_at_1pct_bpcer": float(metrics.threshold_at_1pct_bpcer),
        "auc_secondary": float(binary_auc(labels, scores)),
        "bpcer_at_0p5": float(bpcer_05),
        "apcer_at_0p5": float(apcer_05),
    }


def rank01(values: np.ndarray) -> np.ndarray:
    series = pd.Series(np.asarray(values, dtype=float))
    if len(series) <= 1:
        return np.zeros(len(series), dtype=float)
    return ((series.rank(method="average") - 1.0) / (len(series) - 1.0)).to_numpy(dtype=float)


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
    for column in score_cols:
        out_col = f"{column}_per_fold_platt"
        output[out_col] = np.nan
        params[column] = {}
        for fold, group in output.groupby("fold", sort=True):
            fitted = fit_platt(group[column].to_numpy(dtype=float), group["label"].to_numpy(dtype=int))
            output.loc[group.index, out_col] = apply_platt(group[column].to_numpy(dtype=float), fitted)
            params[column][str(int(fold))] = {"a": fitted[0], "b": fitted[1]}
    return output, params


def _validate_oof(frame: pd.DataFrame, path: Path) -> pd.DataFrame:
    required = {"id", "label", "fold", "score"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{path} missing columns: {sorted(missing)}")
    if frame["id"].duplicated().any():
        raise ValueError(f"{path} contains duplicate ids.")
    return frame[["id", "label", "fold", "score"]].copy()


def load_oof(exp_id: str, oof_dir: Path, folds: list[int] | None = None) -> pd.DataFrame:
    if folds:
        fold_paths = [oof_dir / f"{exp_id}_fold{int(fold)}_oof.csv" for fold in folds]
        if all(path.exists() for path in fold_paths):
            frames = [pd.read_csv(path, dtype={"id": str}) for path in fold_paths]
            frame = pd.concat(frames, ignore_index=True)
            return _validate_oof(frame, fold_paths[0].parent / f"{exp_id}_fold{{fold}}_oof.csv")
    path = oof_dir / f"{exp_id}_oof.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    frame = pd.read_csv(path, dtype={"id": str})
    return _validate_oof(frame, path)


def load_e014_oof(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    frame = pd.read_csv(path, dtype={"id": str})
    required = {"id", "label", "fold", "score__E005d"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{path} missing columns: {sorted(missing)}")
    if frame["id"].duplicated().any():
        raise ValueError(f"{path} contains duplicate ids.")
    return frame


def best_e014_columns(e014: pd.DataFrame, report_dir: Path) -> tuple[str, dict[str, Any]]:
    fusion_path = report_dir / "allfold_oof_fusion_metrics.csv"
    fusion = pd.read_csv(fusion_path)
    best = fusion.sort_values(
        ["freuid_error_score", "apcer_at_1pct_bpcer", "audet", "auc_secondary"],
        ascending=[True, True, True, False],
    ).iloc[0]
    base_method = str(best["base_method"])
    base_col = f"score__{base_method}"
    if base_col not in e014.columns:
        raise ValueError(f"Best E014 fusion base column not found: {base_col}")
    fused = np.empty(len(e014), dtype=float)
    for _fold, group in e014.groupby("fold", sort=True):
        idx = group.index.to_numpy()
        e005d_rank = rank01(group["score__E005d"].to_numpy(dtype=float))
        e014_rank = rank01(group[base_col].to_numpy(dtype=float))
        fused[idx] = float(best["e005d_weight"]) * e005d_rank + float(best["e014_weight"]) * e014_rank
    e014["score__best_e014_fusion"] = fused
    return "score__best_e014_fusion", {
        "available": True,
        "best_fusion_method": str(best["method"]),
        "best_fusion_base_method": base_method,
        "best_fusion_freuid": float(best["freuid_error_score"]),
    }


def load_seed_bagging_frame(
    *,
    oof_dir: Path,
    new_seed_id: str,
    folds: list[int] | None = None,
    e014_oof: Path | None = None,
    e014_report_dir: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    e002 = _rename_oof(load_oof(E002_ID, oof_dir, folds=folds), "score_e002")
    seed42 = _rename_oof(load_oof(E005D_ID, oof_dir, folds=folds), "score_e005d_seed42")
    new_seed = _rename_oof(load_oof(new_seed_id, oof_dir, folds=folds), "score_e005d_seed202")

    frame = e002.merge(seed42, on=["id", "label", "fold"], how="inner", validate="one_to_one")
    frame = frame.merge(new_seed, on=["id", "label", "fold"], how="inner", validate="one_to_one")
    if frame.empty:
        raise ValueError("No overlapping OOF rows found for seed-bagging diagnostic.")

    e014_info: dict[str, Any] = {"available": False}
    if e014_oof is not None and e014_report_dir is not None:
        e014 = load_e014_oof(e014_oof)
        if e014 is not None:
            fusion_col, e014_info = best_e014_columns(e014, e014_report_dir)
            e014_view = e014[["id", "label", "fold", fusion_col]].rename(
                columns={fusion_col: "score_e014_best_fusion"}
            )
            frame = frame.merge(e014_view, on=["id", "label", "fold"], how="left", validate="one_to_one")

    validate_seed_bagging_frame(frame, require_e014=False)
    info = {
        "e002_id": E002_ID,
        "e005d_seed42_id": E005D_ID,
        "new_seed_id": new_seed_id,
        "e014": e014_info,
        "rows": int(len(frame)),
        "folds": sorted(int(fold) for fold in frame["fold"].unique()),
    }
    return frame.sort_values(["fold", "id"]).reset_index(drop=True), info


def validate_seed_bagging_frame(frame: pd.DataFrame, *, require_e014: bool = False) -> None:
    required = {"id", "label", "fold", "score_e002", "score_e005d_seed42", "score_e005d_seed202"}
    if require_e014:
        required.add("score_e014_best_fusion")
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Seed-bagging frame missing columns: {sorted(missing)}")
    if frame["id"].duplicated().any():
        raise ValueError("Seed-bagging frame contains duplicate ids.")
    for column in required.difference({"id"}):
        values = frame[column].to_numpy(dtype=float)
        if not np.all(np.isfinite(values)):
            raise ValueError(f"Seed-bagging frame contains non-finite values in {column}.")


def candidate_scores(frame: pd.DataFrame) -> tuple[dict[str, pd.Series], dict[str, Any]]:
    calibrated, platt_params = per_fold_platt(
        frame,
        ["score_e002", "score_e005d_seed42", "score_e005d_seed202"],
    )
    candidates: dict[str, pd.Series] = {
        "E005d_seed42_raw": calibrated["score_e005d_seed42"],
        "E005d_seed202_raw": calibrated["score_e005d_seed202"],
        "E005d_seed42_seed202_raw_average": 0.5
        * (calibrated["score_e005d_seed42"] + calibrated["score_e005d_seed202"]),
        "E005d_seed42_per_fold_platt": calibrated["score_e005d_seed42_per_fold_platt"],
        "E005d_seed202_per_fold_platt": calibrated["score_e005d_seed202_per_fold_platt"],
        "E005d_seed42_seed202_per_fold_platt_average": 0.5
        * (
            calibrated["score_e005d_seed42_per_fold_platt"]
            + calibrated["score_e005d_seed202_per_fold_platt"]
        ),
        "E002_E005d_seed42_per_fold_platt_average": 0.5
        * (calibrated["score_e002_per_fold_platt"] + calibrated["score_e005d_seed42_per_fold_platt"]),
        MAIN_SEED_BAG_CANDIDATE: (
            calibrated["score_e002_per_fold_platt"]
            + calibrated["score_e005d_seed42_per_fold_platt"]
            + calibrated["score_e005d_seed202_per_fold_platt"]
        )
        / 3.0,
    }
    candidates[PRIMARY_ANCHOR] = candidates["E002_E005d_seed42_per_fold_platt_average"]

    if "score_e014_best_fusion" in calibrated.columns and calibrated["score_e014_best_fusion"].notna().all():
        candidates["current_best_E002_E005d_seed42_plus_0p05_E014"] = (
            0.95 * candidates["E002_E005d_seed42_per_fold_platt_average"]
            + 0.05 * calibrated["score_e014_best_fusion"]
        )
        candidates["E002_E005d_seed42_seed202_plus_0p05_E014"] = (
            0.95 * candidates[MAIN_SEED_BAG_CANDIDATE] + 0.05 * calibrated["score_e014_best_fusion"]
        )
        candidates[PRIMARY_ANCHOR] = candidates["current_best_E002_E005d_seed42_plus_0p05_E014"]

    return candidates, {"per_fold_platt": platt_params}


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
    main_candidate: str = MAIN_SEED_BAG_CANDIDATE,
    baseline_method: str = PRIMARY_ANCHOR,
    max_material_freuid_worse: float = 0.002,
    max_material_apcer_worse: float = 0.002,
) -> dict[str, Any]:
    fold_metrics = metrics.loc[metrics["fold"].apply(lambda value: isinstance(value, int))].copy()
    decisions: list[dict[str, Any]] = []
    stable_folds = 0
    improved_folds = 0
    for fold in sorted(fold_metrics["fold"].unique()):
        baseline = fold_metrics[(fold_metrics["fold"] == fold) & (fold_metrics["method"] == baseline_method)].iloc[0]
        candidate = fold_metrics[(fold_metrics["fold"] == fold) & (fold_metrics["method"] == main_candidate)].iloc[0]
        overlap_row = overlap[(overlap["fold"] == fold) & (overlap["method"] == main_candidate)].iloc[0]
        freuid_delta = float(baseline["freuid_error_score"] - candidate["freuid_error_score"])
        apcer_delta = float(candidate["apcer_at_1pct_bpcer"] - baseline["apcer_at_1pct_bpcer"])
        stable = freuid_delta >= -max_material_freuid_worse and apcer_delta <= max_material_apcer_worse
        improved = freuid_delta > 0.0 and apcer_delta <= max_material_apcer_worse
        stable_folds += int(stable)
        improved_folds += int(improved)
        decisions.append(
            {
                "fold": int(fold),
                "baseline_freuid": float(baseline["freuid_error_score"]),
                "candidate_freuid": float(candidate["freuid_error_score"]),
                "freuid_delta": freuid_delta,
                "baseline_apcer": float(baseline["apcer_at_1pct_bpcer"]),
                "candidate_apcer": float(candidate["apcer_at_1pct_bpcer"]),
                "apcer_delta": apcer_delta,
                "new_false_negatives_vs_baseline": int(overlap_row["new_false_negatives_vs_baseline"]),
                "stable_enough": bool(stable),
                "improved": bool(improved),
            }
        )
    if stable_folds == len(decisions) and improved_folds > 0:
        verdict = "promote_to_next_fold_or_full_oof"
    elif stable_folds == len(decisions):
        verdict = "stable_but_no_gain_continue_only_if_compute_allows"
    else:
        verdict = "reject_or_rerun_seed_bagging"
    return {
        "verdict": verdict,
        "main_candidate": main_candidate,
        "baseline_method": baseline_method,
        "stable_folds": stable_folds,
        "improved_folds": improved_folds,
        "required_folds": len(decisions),
        "fold_decisions": decisions,
    }


def dataframe_to_markdown(frame: pd.DataFrame, max_rows: int = 30) -> str:
    if frame.empty:
        return "_No rows._"
    view = frame.head(max_rows).copy()
    columns = [str(column) for column in view.columns]
    rows = []
    for _, row in view.iterrows():
        rows.append([str(row[column]).replace("|", "\\|") for column in view.columns])
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join("---" for _ in columns) + " |"
    body = ["| " + " | ".join(values) + " |" for values in rows]
    return "\n".join([header, separator, *body])


def write_report(
    *,
    report_dir: Path,
    output_dir: Path,
    info: dict[str, Any],
    metrics: pd.DataFrame,
    overlap: pd.DataFrame,
    decision: dict[str, Any],
) -> Path:
    report_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "seed_bagging_metrics.csv"
    overlap_path = output_dir / "seed_bagging_error_overlap.csv"
    params_path = report_dir / "seed_bagging_params.json"
    report_path = report_dir / "seed_bagging_decision.md"
    metrics.to_csv(metrics_path, index=False)
    overlap.to_csv(overlap_path, index=False)
    params_path.write_text(json.dumps({"info": info, "decision": decision}, indent=2) + "\n", encoding="utf-8")

    fold_metrics = metrics.loc[metrics["fold"].apply(lambda value: isinstance(value, int))]
    top = fold_metrics.groupby("fold", group_keys=False).head(12)
    lines = [
        "# E017 E005d Seed-Bagging Diagnostic",
        "",
        f"- verdict: `{decision['verdict']}`",
        f"- main candidate: `{decision['main_candidate']}`",
        f"- baseline: `{decision['baseline_method']}`",
        f"- rows: `{info['rows']}`",
        f"- folds: `{info['folds']}`",
        "",
        "## Fold Decision",
        "",
        dataframe_to_markdown(pd.DataFrame(decision["fold_decisions"]), max_rows=10),
        "",
        "## Top Metrics By Fold",
        "",
        dataframe_to_markdown(
            top[
                [
                    "method",
                    "fold",
                    "freuid_error_score",
                    "audet",
                    "apcer_at_1pct_bpcer",
                    "auc_secondary",
                ]
            ],
            max_rows=40,
        ),
        "",
        "## Error Overlap",
        "",
        dataframe_to_markdown(overlap, max_rows=40),
        "",
        "## Artifacts",
        "",
        f"- Metrics: `{metrics_path}`",
        f"- Error overlap: `{overlap_path}`",
        f"- Params: `{params_path}`",
    ]
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


def main() -> None:
    args = parse_args()
    frame, info = load_seed_bagging_frame(
        oof_dir=args.oof_dir,
        new_seed_id=args.new_seed_id,
        folds=args.folds,
        e014_oof=args.e014_oof,
        e014_report_dir=args.e014_report_dir,
    )
    if args.folds:
        frame = frame.loc[frame["fold"].astype(int).isin(args.folds)].copy().reset_index(drop=True)
        if frame.empty:
            raise ValueError(f"No OOF rows found for requested folds: {args.folds}")
        info["rows"] = int(len(frame))
        info["folds"] = sorted(int(fold) for fold in frame["fold"].unique())
    candidates, calibration = candidate_scores(frame)
    info["calibration"] = calibration
    metrics = evaluate_candidates(frame, candidates)
    overlap = error_overlap(frame, candidates)
    decision = promotion_decision(
        metrics,
        overlap,
        max_material_freuid_worse=args.max_material_freuid_worse,
        max_material_apcer_worse=args.max_material_apcer_worse,
    )
    report_path = write_report(
        report_dir=args.report_dir,
        output_dir=args.output_dir,
        info=info,
        metrics=metrics,
        overlap=overlap,
        decision=decision,
    )
    print(f"Verdict: {decision['verdict']}")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
