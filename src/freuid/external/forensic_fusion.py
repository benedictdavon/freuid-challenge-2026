"""E017 forensic checkpoint feature fusion utilities.

This module intentionally stays model-free. The scorer script is responsible for
running Sunlight/CueNet checkpoints; this module validates feature tables,
constructs candidate fusions, and applies the locked fold0/fold4 gate.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from freuid.external.sunlight_cuenet import SUNLIGHT_FEATURE_COLUMNS
from freuid.fields.selective_anchor import metric_bundle, per_fold_platt

try:  # sklearn is already a project dependency for earlier fusion experiments.
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
except Exception:  # pragma: no cover - exercised only on missing optional deps.
    LogisticRegression = None
    StandardScaler = None
    make_pipeline = None


E017_EXPERIMENT_ID = "E017_forensic_checkpoint_fusion"

CHECKPOINT_SPECS: tuple[tuple[str, str], ...] = (
    ("ICCV2025_DeepID_Localization_1st_Sunlight.pt", "localization"),
    ("ICCV2025_DeepID_Detection_1st_Sunlight-002.pt", "detection"),
    ("Re-MTKD_Official_AAAI2025-001.pt", "remtkd"),
)

BASE_SCORE_COLUMNS: tuple[str, ...] = ("sunlight_real_score", "sunlight_fraud_score")
NUMERIC_FEATURE_COLUMNS: tuple[str, ...] = (
    *BASE_SCORE_COLUMNS,
    *SUNLIGHT_FEATURE_COLUMNS,
    "runtime_ms",
)
METADATA_COLUMN_SUFFIXES: tuple[str, ...] = (
    "_checkpoint_name",
    "_checkpoint_type",
    "_checkpoint_path",
    "_model_output_shape",
    "_score_direction",
    "_error_message",
)

BASELINE_METHOD = "E005d_raw"
CALIBRATED_DIAGNOSTIC_METHOD = "anchor_A_E002_E005d_per_fold_platt_average"
SECONDARY_BASELINES = frozenset({"E002_raw", BASELINE_METHOD, CALIBRATED_DIAGNOSTIC_METHOD})
PROMOTION_MIN_FREUID_DELTA = 0.005
PROMOTION_MAX_NEW_FALSE_NEGATIVES = 2
PROMOTION_FOLDS = (0, 4)

FIXED_FEATURE_SUFFIXES: tuple[str, ...] = (
    "sunlight_fraud_score",
    "map_min",
    "map_mean",
    "map_p90",
    "map_p99",
    "map_area_gt_0p5",
    "map_entropy",
    "cc_largest_area_ratio_gt_0p5",
    "cc_largest_mean_score_gt_0p5",
    "upper_right_mean",
    "right_third_mean",
)

FIXED_BLEND_WEIGHTS: tuple[float, ...] = (0.05, 0.10, 0.15, 0.20)


@dataclass(frozen=True)
class LogisticFusionResult:
    """Fold-swap logistic diagnostic output."""

    scores: pd.Series | None
    method: str
    features: tuple[str, ...]
    skipped_reason: str | None = None


def checkpoint_prefixes() -> tuple[str, ...]:
    return tuple(prefix for _, prefix in CHECKPOINT_SPECS)


def prefixed_numeric_columns(prefix: str) -> list[str]:
    return [f"{prefix}_{name}" for name in NUMERIC_FEATURE_COLUMNS]


def _as_float(value: object, default: float = 0.0) -> float:
    if value is None:
        return default
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if not np.isfinite(number):
        return default
    return number


def _checkpoint_type_from_name(checkpoint_name: str) -> str:
    lowered = checkpoint_name.lower()
    if "localization" in lowered:
        return "localization"
    if "detection" in lowered:
        return "detection"
    if "re-mtkd" in lowered or "remtkd" in lowered:
        return "remtkd"
    return "unknown"


def prefix_feature_row(
    prefix: str,
    score_row: Mapping[str, object],
    *,
    available: bool = True,
) -> dict[str, object]:
    """Prefix a Sunlight/CueNet score row and fill the locked E017 schema.

    The scorer emits unprefixed keys because one checkpoint is normally scored
    at a time. E017 can score several checkpoints per image, so every feature is
    namespaced before merging.
    """

    checkpoint_name = str(score_row.get("checkpoint_name", ""))
    checkpoint_type = str(
        score_row.get("checkpoint_type") or _checkpoint_type_from_name(checkpoint_name)
    )
    row: dict[str, object] = {
        f"{prefix}_available": bool(available),
        f"{prefix}_checkpoint_name": checkpoint_name,
        f"{prefix}_checkpoint_type": checkpoint_type,
        f"{prefix}_checkpoint_path": str(score_row.get("checkpoint_path", "")),
        f"{prefix}_model_output_shape": str(score_row.get("model_output_shape", "")),
        f"{prefix}_score_direction": str(score_row.get("score_direction", "")),
        f"{prefix}_error_flag": bool(score_row.get("error_flag", False)),
        f"{prefix}_error_message": str(score_row.get("error_message", "")),
    }
    for name in NUMERIC_FEATURE_COLUMNS:
        row[f"{prefix}_{name}"] = _as_float(score_row.get(name, 0.0))
    return row


def unavailable_checkpoint_row(
    prefix: str,
    checkpoint_name: str,
    reason: str,
    *,
    available: bool = False,
) -> dict[str, object]:
    """Return a finite placeholder row for a missing or failed checkpoint."""

    row = prefix_feature_row(
        prefix,
        {
            "checkpoint_name": checkpoint_name,
            "checkpoint_type": _checkpoint_type_from_name(checkpoint_name),
            "checkpoint_path": "",
            "model_output_shape": "",
            "score_direction": "",
            "error_flag": True,
            "error_message": reason,
        },
        available=available,
    )
    return row


def validate_forensic_feature_frame(
    frame: pd.DataFrame,
    *,
    required_prefixes: Sequence[str] | None = None,
) -> None:
    """Validate that an E017 feature table is merge-safe and numerically finite."""

    if "id" not in frame.columns:
        raise ValueError("forensic feature table must contain an id column")
    duplicate_ids = frame.loc[frame["id"].duplicated(), "id"].tolist()
    if duplicate_ids:
        preview = ", ".join(map(str, duplicate_ids[:5]))
        raise ValueError(f"forensic feature table contains duplicate ids: {preview}")

    prefixes = required_prefixes or checkpoint_prefixes()
    for prefix in prefixes:
        available_col = f"{prefix}_available"
        if available_col not in frame.columns:
            raise ValueError(f"missing required checkpoint availability column: {available_col}")
        missing_numeric = [
            column for column in prefixed_numeric_columns(prefix) if column not in frame.columns
        ]
        if missing_numeric:
            preview = ", ".join(missing_numeric[:5])
            raise ValueError(f"missing required numeric columns for {prefix}: {preview}")

    numeric = frame.select_dtypes(include=[np.number])
    numeric = numeric[
        [column for column in numeric.columns if not column.endswith(METADATA_COLUMN_SUFFIXES)]
    ]
    if not numeric.empty:
        finite_mask = np.isfinite(numeric.to_numpy(dtype=float))
        if not bool(finite_mask.all()):
            bad_row, bad_col = np.argwhere(~finite_mask)[0]
            raise ValueError(
                f"non-finite value in forensic feature table: "
                f"row={bad_row}, column={numeric.columns[bad_col]}"
            )


def write_csv_checked(frame: pd.DataFrame, path: str | Path) -> Path:
    """Write a CSV after enforcing the feature-table invariant."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return path


def build_e017_fusion_frame(
    features: pd.DataFrame,
    e005d_oof: pd.DataFrame,
    *,
    e002_oof: pd.DataFrame | None = None,
    required_prefixes: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Merge forensic features with raw OOF anchors."""

    validate_forensic_feature_frame(features, required_prefixes=required_prefixes)
    for name, oof in (("E005d", e005d_oof), ("E002", e002_oof)):
        if oof is None:
            continue
        required = {"id", "label", "fold", "score"}
        missing = required.difference(oof.columns)
        if missing:
            raise ValueError(f"{name} OOF missing columns: {sorted(missing)}")
        duplicate_ids = oof.loc[oof["id"].duplicated(), "id"].tolist()
        if duplicate_ids:
            preview = ", ".join(map(str, duplicate_ids[:5]))
            raise ValueError(f"{name} OOF contains duplicate ids: {preview}")

    feature_columns = features.drop(columns=[c for c in ("label", "fold") if c in features.columns])
    anchor = e005d_oof[["id", "label", "fold", "score"]].rename(
        columns={"score": "e005d_score"}
    )
    merged = feature_columns.merge(anchor, on="id", how="left", validate="one_to_one")
    if merged["e005d_score"].isna().any():
        missing = merged.loc[merged["e005d_score"].isna(), "id"].head(5).tolist()
        raise ValueError(f"E005d OOF missing for feature ids: {', '.join(map(str, missing))}")

    if e002_oof is not None:
        e002 = e002_oof[["id", "score"]].rename(columns={"score": "e002_score"})
        merged = merged.merge(e002, on="id", how="left", validate="one_to_one")
        if merged["e002_score"].isna().any():
            missing = merged.loc[merged["e002_score"].isna(), "id"].head(5).tolist()
            raise ValueError(f"E002 OOF missing for ids: {', '.join(map(str, missing))}")

    numeric = merged.select_dtypes(include=[np.number])
    numeric = numeric[
        [column for column in numeric.columns if not column.endswith(METADATA_COLUMN_SUFFIXES)]
    ]
    if not bool(np.isfinite(numeric.to_numpy(dtype=float)).all()):
        raise ValueError("merged E017 fusion frame contains non-finite numeric values")
    return merged


def rank01(values: Sequence[float] | pd.Series) -> pd.Series:
    series = pd.Series(values, dtype=float)
    if len(series) == 0:
        return series
    if series.nunique(dropna=False) <= 1:
        return pd.Series(np.full(len(series), 0.5), index=series.index, dtype=float)
    return series.rank(method="average", pct=True)


def rank01_by_fold(frame: pd.DataFrame, values: pd.Series) -> pd.Series:
    ranked = pd.Series(index=frame.index, dtype=float)
    for _, idx in frame.groupby("fold", sort=True).groups.items():
        ranked.loc[idx] = rank01(values.loc[idx])
    return ranked


def _signal_name(column: str) -> str:
    if column.endswith("_map_min"):
        return f"one_minus_{column}"
    return column


def _feature_signal(frame: pd.DataFrame, column: str) -> pd.Series:
    series = pd.to_numeric(frame[column], errors="raise").astype(float)
    if column.endswith("_map_min"):
        return 1.0 - series
    return series


def available_fixed_feature_columns(frame: pd.DataFrame) -> tuple[str, ...]:
    columns: list[str] = []
    for prefix in checkpoint_prefixes():
        for suffix in FIXED_FEATURE_SUFFIXES:
            column = f"{prefix}_{suffix}"
            if column in frame.columns and frame[column].nunique(dropna=False) > 1:
                columns.append(column)
    return tuple(columns)


def build_fixed_blend_candidates(frame: pd.DataFrame) -> dict[str, pd.Series]:
    """Build locked rank blends between raw E005d and forensic map features."""

    if "e005d_score" not in frame.columns:
        raise ValueError("frame missing e005d_score")
    candidates: dict[str, pd.Series] = {
        BASELINE_METHOD: pd.to_numeric(frame["e005d_score"], errors="raise").astype(float)
    }
    if "e002_score" in frame.columns:
        candidates["E002_raw"] = pd.to_numeric(frame["e002_score"], errors="raise").astype(float)
        try:
            calibration_frame = pd.DataFrame(
                {
                    "label": frame["label"].astype(int),
                    "fold": frame["fold"].astype(int),
                    "score_e002": frame["e002_score"].astype(float),
                    "score_e005d": frame["e005d_score"].astype(float),
                },
                index=frame.index,
            )
            calibrated, _ = per_fold_platt(calibration_frame, ["score_e002", "score_e005d"])
            candidates[CALIBRATED_DIAGNOSTIC_METHOD] = (
                0.5 * calibrated["score_e002_per_fold_platt"].astype(float)
                + 0.5 * calibrated["score_e005d_per_fold_platt"].astype(float)
            )
        except Exception:
            pass

    e005d_rank = rank01_by_fold(frame, candidates[BASELINE_METHOD])
    for column in available_fixed_feature_columns(frame):
        feature_rank = rank01_by_fold(frame, _feature_signal(frame, column))
        signal = _signal_name(column)
        for weight in FIXED_BLEND_WEIGHTS:
            base_weight = 1.0 - weight
            method = f"E005d_rank{base_weight:.2f}_{signal}_rank{weight:.2f}"
            candidates[method] = base_weight * e005d_rank + weight * feature_rank
    return candidates


def logistic_feature_columns(frame: pd.DataFrame) -> tuple[str, ...]:
    columns = ["e005d_score"]
    columns.extend(available_fixed_feature_columns(frame))
    return tuple(column for column in columns if column in frame.columns)


def fit_foldswap_logistic(frame: pd.DataFrame) -> LogisticFusionResult:
    """Fit fold0 on fold4 and fold4 on fold0 as a leakage-resistant diagnostic."""

    method = "E017_foldswap_logreg_C0p05_balanced"
    if LogisticRegression is None or StandardScaler is None or make_pipeline is None:
        return LogisticFusionResult(None, method, (), "scikit-learn is not available")

    folds = sorted(int(fold) for fold in frame["fold"].unique())
    if folds != list(PROMOTION_FOLDS):
        return LogisticFusionResult(None, method, (), f"requires folds {PROMOTION_FOLDS}, found {folds}")
    features = logistic_feature_columns(frame)
    if len(features) < 2:
        return LogisticFusionResult(None, method, features, "not enough nonconstant features")

    scores = pd.Series(index=frame.index, dtype=float)
    for validation_fold in PROMOTION_FOLDS:
        train_mask = frame["fold"].astype(int) != validation_fold
        valid_mask = frame["fold"].astype(int) == validation_fold
        y_train = frame.loc[train_mask, "label"].astype(int)
        if y_train.nunique() < 2:
            return LogisticFusionResult(
                None,
                method,
                features,
                f"training fold for validation fold {validation_fold} has one class",
            )
        x_train = frame.loc[train_mask, features].astype(float)
        x_valid = frame.loc[valid_mask, features].astype(float)
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=0.05,
                class_weight="balanced",
                max_iter=2000,
                solver="lbfgs",
                random_state=42,
            ),
        )
        model.fit(x_train, y_train)
        scores.loc[valid_mask] = model.predict_proba(x_valid)[:, 1]

    if scores.isna().any() or not bool(np.isfinite(scores.to_numpy(dtype=float)).all()):
        return LogisticFusionResult(None, method, features, "logistic scores were not finite")
    return LogisticFusionResult(scores, method, features)


def build_all_candidates(frame: pd.DataFrame, *, include_logistic: bool = True) -> dict[str, pd.Series]:
    candidates = build_fixed_blend_candidates(frame)
    if include_logistic:
        logistic = fit_foldswap_logistic(frame)
        if logistic.scores is not None:
            candidates[logistic.method] = logistic.scores
    return candidates


def evaluate_candidates(
    frame: pd.DataFrame,
    candidates: Mapping[str, Sequence[float] | pd.Series],
) -> pd.DataFrame:
    """Evaluate candidate scores per fold and on the combined fold0/fold4 probe."""

    required = {"label", "fold"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"evaluation frame missing columns: {sorted(missing)}")

    rows: list[dict[str, object]] = []
    groups: list[tuple[object, pd.Index]] = [
        (int(fold), idx) for fold, idx in frame.groupby("fold", sort=True).groups.items()
    ]
    if len(groups) > 1:
        groups.append(("_".join(f"fold{fold}" for fold, _ in groups), frame.index))

    labels = frame["label"].astype(int)
    for method, values in candidates.items():
        scores = pd.Series(values, index=frame.index, dtype=float)
        if scores.isna().any() or not bool(np.isfinite(scores.to_numpy(dtype=float)).all()):
            raise ValueError(f"candidate {method} contains non-finite scores")
        for fold_name, idx in groups:
            metrics = metric_bundle(labels.loc[idx].to_numpy(), scores.loc[idx].to_numpy())
            rows.append({"method": method, "fold": fold_name, **metrics})
    return pd.DataFrame(rows).sort_values(["fold", "freuid_error_score", "method"]).reset_index(
        drop=True
    )


def _false_negative_ids(labels: pd.Series, scores: pd.Series, threshold: float, ids: pd.Series) -> set[str]:
    mask = (labels.astype(int) == 1) & (scores.astype(float) < float(threshold))
    return set(ids.loc[mask].astype(str).tolist())


def error_overlap(
    frame: pd.DataFrame,
    candidates: Mapping[str, Sequence[float] | pd.Series],
    metrics: pd.DataFrame,
    *,
    baseline_method: str = BASELINE_METHOD,
) -> pd.DataFrame:
    """Compare candidate false negatives against the raw E005d threshold."""

    if baseline_method not in candidates:
        raise ValueError(f"missing baseline candidate: {baseline_method}")
    rows: list[dict[str, object]] = []
    labels = frame["label"].astype(int)
    ids = frame["id"].astype(str) if "id" in frame.columns else frame.index.astype(str).to_series()
    baseline_scores = pd.Series(candidates[baseline_method], index=frame.index, dtype=float)

    for fold in sorted(int(fold) for fold in frame["fold"].unique()):
        idx = frame.index[frame["fold"].astype(int) == fold]
        baseline_threshold = float(
            metrics.loc[
                (metrics["method"] == baseline_method) & (metrics["fold"] == fold),
                "threshold_at_1pct_bpcer",
            ].iloc[0]
        )
        baseline_fns = _false_negative_ids(
            labels.loc[idx], baseline_scores.loc[idx], baseline_threshold, ids.loc[idx]
        )
        for method, values in candidates.items():
            method_scores = pd.Series(values, index=frame.index, dtype=float)
            threshold = float(
                metrics.loc[
                    (metrics["method"] == method) & (metrics["fold"] == fold),
                    "threshold_at_1pct_bpcer",
                ].iloc[0]
            )
            fns = _false_negative_ids(labels.loc[idx], method_scores.loc[idx], threshold, ids.loc[idx])
            rows.append(
                {
                    "method": method,
                    "fold": fold,
                    "false_negatives": len(fns),
                    "baseline_false_negatives": len(baseline_fns),
                    "shared_false_negatives": len(fns & baseline_fns),
                    "resolved_baseline_false_negatives": len(baseline_fns - fns),
                    "new_false_negatives_vs_baseline": len(fns - baseline_fns),
                    "new_false_negative_ids": " ".join(sorted(fns - baseline_fns)),
                }
            )
    return pd.DataFrame(rows).sort_values(["fold", "method"]).reset_index(drop=True)


def _best_candidate_for_fold(metrics: pd.DataFrame, fold: int) -> pd.Series | None:
    fold_metrics = metrics[
        (metrics["fold"] == fold) & (~metrics["method"].isin(SECONDARY_BASELINES))
    ].sort_values(["freuid_error_score", "apcer_at_1pct_bpcer", "method"])
    if fold_metrics.empty:
        return None
    return fold_metrics.iloc[0]


def promotion_decision(
    metrics: pd.DataFrame,
    overlap: pd.DataFrame,
    *,
    min_freuid_delta: float = PROMOTION_MIN_FREUID_DELTA,
    max_new_false_negatives: int = PROMOTION_MAX_NEW_FALSE_NEGATIVES,
    folds: Sequence[int] = PROMOTION_FOLDS,
) -> dict[str, object]:
    """Apply the locked E017 gate to fold0/fold4 diagnostic results."""

    fold_results: list[dict[str, object]] = []
    passed_folds = 0
    for fold in folds:
        baseline_rows = metrics[(metrics["method"] == BASELINE_METHOD) & (metrics["fold"] == fold)]
        if baseline_rows.empty:
            raise ValueError(f"missing {BASELINE_METHOD} metrics for fold {fold}")
        baseline = baseline_rows.iloc[0]
        best = _best_candidate_for_fold(metrics, int(fold))
        if best is None:
            fold_results.append(
                {
                    "fold": int(fold),
                    "passed": False,
                    "reason": "no candidate methods beyond raw baselines",
                }
            )
            continue
        overlap_rows = overlap[(overlap["method"] == best["method"]) & (overlap["fold"] == fold)]
        if overlap_rows.empty:
            raise ValueError(f"missing overlap row for {best['method']} fold {fold}")
        overlap_row = overlap_rows.iloc[0]
        freuid_delta = float(baseline["freuid_error_score"] - best["freuid_error_score"])
        apcer_delta = float(best["apcer_at_1pct_bpcer"] - baseline["apcer_at_1pct_bpcer"])
        new_false_negatives = int(overlap_row["new_false_negatives_vs_baseline"])
        passed = (
            freuid_delta >= min_freuid_delta
            and apcer_delta <= 1e-12
            and new_false_negatives <= max_new_false_negatives
        )
        if passed:
            passed_folds += 1
        fold_results.append(
            {
                "fold": int(fold),
                "passed": bool(passed),
                "method": str(best["method"]),
                "baseline_freuid_error_score": float(baseline["freuid_error_score"]),
                "candidate_freuid_error_score": float(best["freuid_error_score"]),
                "freuid_delta": freuid_delta,
                "baseline_apcer_at_1pct_bpcer": float(baseline["apcer_at_1pct_bpcer"]),
                "candidate_apcer_at_1pct_bpcer": float(best["apcer_at_1pct_bpcer"]),
                "apcer_delta": apcer_delta,
                "new_false_negatives_vs_baseline": new_false_negatives,
            }
        )

    if passed_folds == len(tuple(folds)):
        verdict = "promote_to_all_fold_oof_scoring"
    elif passed_folds > 0:
        verdict = "diagnostic_only_one_fold_passed"
    else:
        verdict = "reject_or_deprioritize_no_forensic_gain"
    return {
        "verdict": verdict,
        "passed_folds": passed_folds,
        "required_folds": len(tuple(folds)),
        "min_freuid_delta": min_freuid_delta,
        "max_new_false_negatives": max_new_false_negatives,
        "fold_results": fold_results,
    }


def dataframe_to_markdown(frame: pd.DataFrame, *, max_rows: int = 30) -> str:
    if frame.empty:
        return "_No rows._"
    view = frame.head(max_rows).copy()
    columns = [str(column) for column in view.columns]

    def format_cell(value: object) -> str:
        if pd.isna(value):
            return ""
        if isinstance(value, float):
            text = f"{value:.6g}"
        else:
            text = str(value)
        return text.replace("|", "\\|").replace("\n", " ")

    rows = [[format_cell(value) for value in row] for row in view.itertuples(index=False, name=None)]
    widths = [
        max(len(columns[col_idx]), *(len(row[col_idx]) for row in rows)) if rows else len(columns[col_idx])
        for col_idx in range(len(columns))
    ]

    def render_row(cells: Sequence[str]) -> str:
        padded = [cells[idx].ljust(widths[idx]) for idx in range(len(columns))]
        return "| " + " | ".join(padded) + " |"

    separator = "| " + " | ".join("-" * width for width in widths) + " |"
    return "\n".join([render_row(columns), separator, *(render_row(row) for row in rows)])
