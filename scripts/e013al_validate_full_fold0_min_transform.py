from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from freuid.metrics.freuid import score_metrics  # noqa: E402


EXP_ID = "E013aL_full_fold0_localization_min_transform_validation"
E005D_ID = "E005d_effv2s_384_e002_safe_aug_lr1e4"
DEFAULT_SCORES = Path("outputs/predictions") / EXP_ID / "fold0_scores.csv"
DEFAULT_E005D = Path("outputs/oof") / f"{E005D_ID}_oof.csv"
DEFAULT_REPORT_DIR = Path("reports") / EXP_ID
EPS = 1e-12

LOCKED_METHODS: tuple[dict[str, Any], ...] = (
    {"role": "Primary", "method": "E005d + 0.20 * (1 - localization_map_min)", "weight": 0.20, "feature": "localization_map_min", "invert": True},
    {"role": "Sensitivity", "method": "E005d + 0.15 * (1 - localization_map_min)", "weight": 0.15, "feature": "localization_map_min", "invert": True},
    {"role": "Sensitivity", "method": "E005d + 0.10 * (1 - localization_map_min)", "weight": 0.10, "feature": "localization_map_min", "invert": True},
    {"role": "Secondary", "method": "E005d + 0.10 * localization_right_third_mean", "weight": 0.10, "feature": "localization_right_third_mean", "invert": False},
)


def binary_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = labels.astype(int)
    pos = labels == 1
    neg = labels == 0
    if int(pos.sum()) == 0 or int(neg.sum()) == 0:
        return math.nan
    ranks = pd.Series(scores).rank(method="average").to_numpy()
    return float((ranks[pos].sum() - int(pos.sum()) * (int(pos.sum()) + 1) / 2.0) / (int(pos.sum()) * int(neg.sum())))


def percentile_rank(scores: np.ndarray) -> np.ndarray:
    ranks = pd.Series(scores).rank(method="average").to_numpy(dtype=float)
    return np.clip((ranks - 0.5) / len(ranks), 0.0, 1.0)


def minmax(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    lo = float(np.min(values))
    hi = float(np.max(values))
    if hi - lo < EPS:
        return np.full_like(values, 0.5, dtype=float)
    return np.clip((values - lo) / (hi - lo), 0.0, 1.0)


def metric_row(role: str, method: str, labels: np.ndarray, scores: np.ndarray, **extra: Any) -> dict[str, Any]:
    metrics = score_metrics(labels, scores)
    return {
        "role": role,
        "method": method,
        "rows": int(len(labels)),
        "positives": int((labels == 1).sum()),
        "negatives": int((labels == 0).sum()),
        "freuid_error_score": float(metrics.freuid_error_score),
        "audet": float(metrics.audet),
        "apcer_at_1pct_bpcer": float(metrics.apcer_at_1pct_bpcer),
        "bpcer_at_threshold": float(metrics.bpcer_at_threshold),
        "threshold_at_1pct_bpcer": float(metrics.threshold_at_1pct_bpcer),
        "auc_secondary": binary_auc(labels, scores),
        **extra,
    }


def markdown_table(frame: pd.DataFrame, columns: list[str]) -> str:
    view = frame.loc[:, columns].copy()
    if view.empty:
        return "_No rows._"
    for col in view.columns:
        if pd.api.types.is_float_dtype(view[col]):
            view[col] = view[col].map(lambda value: "" if pd.isna(value) else f"{value:.6f}")
    view = view.fillna("").astype(str)
    return "\n".join(
        [
            "| " + " | ".join(view.columns) + " |",
            "| " + " | ".join(["---"] * len(view.columns)) + " |",
            *["| " + " | ".join(row) + " |" for row in view.to_numpy()],
        ]
    )


def load_frame(scores_path: Path, e005d_path: Path, fold: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    scores = pd.read_csv(scores_path, dtype={"id": str})
    e005d = pd.read_csv(e005d_path, dtype={"id": str})
    e005d = e005d.loc[e005d["fold"].astype(int) == fold, ["id", "label", "fold", "score"]].rename(columns={"score": "e005d_score"})
    alias_map = {
        "map_min": "localization_map_min",
        "right_third_mean": "localization_right_third_mean",
    }
    for source, target in alias_map.items():
        if target not in scores.columns and source in scores.columns:
            scores[target] = scores[source]
    required = {"id", "error_flag", "checkpoint_name", "checkpoint_type", "localization_map_min", "localization_right_third_mean", "runtime_ms"}
    missing = required.difference(scores.columns)
    if missing:
        raise ValueError(f"Missing score columns: {sorted(missing)}")
    errors = scores.loc[scores["error_flag"].astype(bool)].copy()
    good = scores.loc[~scores["error_flag"].astype(bool)].copy()
    good["localization_map_min"] = pd.to_numeric(good["localization_map_min"], errors="coerce")
    good["localization_right_third_mean"] = pd.to_numeric(good["localization_right_third_mean"], errors="coerce")
    good = good.dropna(subset=["localization_map_min", "localization_right_third_mean"])
    frame = e005d.merge(
        good[["id", "checkpoint_name", "checkpoint_type", "localization_map_min", "localization_right_third_mean", "runtime_ms"]],
        on="id",
        how="left",
        validate="one_to_one",
    )
    missing_rows = frame[["localization_map_min", "localization_right_third_mean"]].isna().any(axis=1)
    if missing_rows.any():
        raise ValueError(f"Missing successful localization scores for {int(missing_rows.sum())} fold rows.")
    frame["label"] = frame["label"].astype(int)
    return frame, errors


def build_method_scores(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    e005d_rank = percentile_rank(frame["e005d_score"].to_numpy(dtype=float))
    scores = {
        "E005d": frame["e005d_score"].to_numpy(dtype=float),
        "standalone_1_minus_localization_map_min": minmax(1.0 - frame["localization_map_min"].to_numpy(dtype=float)),
        "standalone_localization_right_third_mean": minmax(frame["localization_right_third_mean"].to_numpy(dtype=float)),
    }
    for spec in LOCKED_METHODS:
        raw = frame[str(spec["feature"])].to_numpy(dtype=float)
        feature = minmax(1.0 - raw) if bool(spec["invert"]) else minmax(raw)
        weight = float(spec["weight"])
        scores[str(spec["method"])] = (1.0 - weight) * e005d_rank + weight * feature
    return scores


def build_outputs(frame: pd.DataFrame, scores: dict[str, np.ndarray]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    labels = frame["label"].to_numpy(dtype=int)
    rows = [
        metric_row("Baseline", "E005d", labels, scores["E005d"], feature="", weight=0.0),
        metric_row("Diagnostic", "standalone_1_minus_localization_map_min", labels, scores["standalone_1_minus_localization_map_min"], feature="localization_map_min", weight=1.0),
        metric_row("Diagnostic", "standalone_localization_right_third_mean", labels, scores["standalone_localization_right_third_mean"], feature="localization_right_third_mean", weight=1.0),
    ]
    baseline = rows[0]
    for spec in LOCKED_METHODS:
        row = metric_row(str(spec["role"]), str(spec["method"]), labels, scores[str(spec["method"])], feature=str(spec["feature"]), weight=float(spec["weight"]))
        row["delta_freuid_vs_e005d"] = row["freuid_error_score"] - float(baseline["freuid_error_score"])
        row["delta_apcer_vs_e005d"] = row["apcer_at_1pct_bpcer"] - float(baseline["apcer_at_1pct_bpcer"])
        rows.append(row)
    metrics = pd.DataFrame(rows)
    for col in ["delta_freuid_vs_e005d", "delta_apcer_vs_e005d"]:
        if col not in metrics.columns:
            metrics[col] = np.nan

    e005d_threshold = float(metrics.loc[metrics["method"] == "E005d", "threshold_at_1pct_bpcer"].iloc[0])
    e005d_fn = (labels == 1) & (scores["E005d"] < e005d_threshold)
    e005d_fp = (labels == 0) & (scores["E005d"] >= e005d_threshold)
    overlap_rows = []
    for spec in LOCKED_METHODS:
        method = str(spec["method"])
        threshold = float(metrics.loc[metrics["method"] == method, "threshold_at_1pct_bpcer"].iloc[0])
        fn = (labels == 1) & (scores[method] < threshold)
        fp = (labels == 0) & (scores[method] >= threshold)
        overlap_rows.append(
            {
                "role": str(spec["role"]),
                "method": method,
                "e005d_false_negatives": int(e005d_fn.sum()),
                "method_false_negatives": int(fn.sum()),
                "recovered_e005d_false_negatives": int((e005d_fn & ~fn).sum()),
                "new_false_negatives_vs_e005d": int((~e005d_fn & fn & (labels == 1)).sum()),
                "false_negative_overlap": int((e005d_fn & fn).sum()),
                "e005d_false_positives": int(e005d_fp.sum()),
                "method_false_positives": int(fp.sum()),
                "false_positive_overlap": int((e005d_fp & fp).sum()),
            }
        )
    overlap = pd.DataFrame(overlap_rows)

    dist_frame = frame[["label", "localization_map_min", "localization_right_third_mean"]].copy()
    dist_frame["one_minus_localization_map_min"] = 1.0 - dist_frame["localization_map_min"]
    dist_rows = []
    for name, group in [("all", dist_frame), ("genuine", dist_frame.loc[dist_frame["label"] == 0]), ("fraud", dist_frame.loc[dist_frame["label"] == 1])]:
        for feature in ["localization_map_min", "one_minus_localization_map_min", "localization_right_third_mean"]:
            s = group[feature].astype(float)
            dist_rows.append({"group": name, "feature": feature, "rows": int(len(s)), "mean": float(s.mean()), "std": float(s.std(ddof=0)), "p01": float(s.quantile(0.01)), "p50": float(s.quantile(0.50)), "p99": float(s.quantile(0.99))})
    return metrics, overlap, pd.DataFrame(dist_rows)


def write_report(report_dir: Path, frame: pd.DataFrame, errors: pd.DataFrame, metrics: pd.DataFrame, overlap: pd.DataFrame, distribution: pd.DataFrame, *, exp_id: str, fold: int) -> None:
    report_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(report_dir / "metrics.csv", index=False)
    overlap.to_csv(report_dir / "error_overlap.csv", index=False)
    distribution.to_csv(report_dir / "score_distribution.csv", index=False)
    errors.to_csv(report_dir / "score_errors.csv", index=False)
    primary = metrics.loc[metrics["method"] == "E005d + 0.20 * (1 - localization_map_min)"].iloc[0]
    base = metrics.loc[metrics["method"] == "E005d"].iloc[0]
    primary_overlap = overlap.loc[overlap["method"] == "E005d + 0.20 * (1 - localization_map_min)"].iloc[0]
    promote = bool(primary["freuid_error_score"] < base["freuid_error_score"] and primary["apcer_at_1pct_bpcer"] <= base["apcer_at_1pct_bpcer"])
    lines = [
        f"# {exp_id}",
        "",
        f"- Experiment: `{exp_id}`",
        f"- Fold: `{fold}` full validation rows",
        f"- Detection full fold-{fold} scoring: `not run`",
        "- Training/fine-tuning/public inference/submission generation: `not run`",
        f"- Successful evaluated rows: `{len(frame)}`",
        f"- Score error rows: `{len(errors)}`",
        "",
        "## Locked Fusion Metrics",
        "",
        markdown_table(metrics.loc[metrics["role"].isin(["Baseline", "Primary", "Sensitivity", "Secondary"])], ["role", "method", "freuid_error_score", "delta_freuid_vs_e005d", "audet", "apcer_at_1pct_bpcer", "delta_apcer_vs_e005d", "auc_secondary"]),
        "",
        "## Standalone Diagnostics",
        "",
        markdown_table(metrics.loc[metrics["role"] == "Diagnostic"], ["method", "freuid_error_score", "audet", "apcer_at_1pct_bpcer", "auc_secondary"]),
        "",
        "## Top-Error Overlap",
        "",
        markdown_table(overlap, ["role", "method", "e005d_false_negatives", "method_false_negatives", "recovered_e005d_false_negatives", "new_false_negatives_vs_e005d", "false_negative_overlap", "e005d_false_positives", "method_false_positives", "false_positive_overlap"]),
        "",
        "## Decision",
        "",
        f"- Primary promotion decision: `{'promote_to_all_fold_oof_scoring' if promote else f'do_not_promote_from_fold{fold}_validation'}`",
        f"- Primary recovered E005d false negatives: `{int(primary_overlap['recovered_e005d_false_negatives'])}`",
        f"- Primary new false negatives versus E005d: `{int(primary_overlap['new_false_negatives_vs_e005d'])}`",
    ]
    (report_dir / "validation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", default=str(DEFAULT_SCORES))
    parser.add_argument("--e005d-oof", default=str(DEFAULT_E005D))
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--report-dir", default=str(DEFAULT_REPORT_DIR))
    parser.add_argument("--experiment-id", default=EXP_ID)
    args = parser.parse_args()
    frame, errors = load_frame(Path(args.scores), Path(args.e005d_oof), args.fold)
    method_scores = build_method_scores(frame)
    metrics, overlap, distribution = build_outputs(frame, method_scores)
    write_report(Path(args.report_dir), frame, errors, metrics, overlap, distribution, exp_id=str(args.experiment_id), fold=int(args.fold))
    print(f"validation_report={Path(args.report_dir) / 'validation.md'}")
    print(f"metrics={Path(args.report_dir) / 'metrics.csv'}")


if __name__ == "__main__":
    main()
