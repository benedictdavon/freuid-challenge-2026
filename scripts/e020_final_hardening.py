#!/usr/bin/env python
"""Freeze final FREUID candidates and run bounded no-training hardening probes."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.e017_tta_probe import (  # noqa: E402
    AVAILABLE_TEST_STATUSES,
    PRIMARY_ANCHOR,
    candidate_scores,
    dataframe_to_markdown,
    error_overlap,
    evaluate_candidates,
    load_diagnostic_frame,
    metric_bundle,
    promotion_decision,
    rank01,
    safe_logit,
)


E020_REPORT_DIR = Path("reports")
E020_OUTPUT_DIR = Path("outputs") / "predictions" / "E020_final_candidate_hardening"
E017_OUTPUT_DIR = Path("outputs") / "predictions" / "E017_tta_probe"
E005D_ID = "E005d_effv2s_384_e002_safe_aug_lr1e4"

RAW_E005D_SUBMISSION = Path("outputs") / "submissions" / f"{E005D_ID}_public_stub.csv"
RAW_E005D_PUBLIC = Path("outputs") / "predictions" / E005D_ID / "public_test_predictions.csv"
RAW_E005D_PUBLIC_WITH_FOLDS = Path("outputs") / "predictions" / E005D_ID / "public_test_predictions_with_folds.csv"
E017_TTA_SUBMISSION = Path("outputs") / "submissions" / "E017_tta_E002_original_E005d_center_crop_public_stub.csv"
E017_TTA_PUBLIC = E017_OUTPUT_DIR / "E002_original_E005d_tta_center_crop_0p95_public_predictions.csv"

COMPACT_LOCAL = PRIMARY_ANCHOR
LOCAL_BEST = "E002_original_E005d_tta_center_crop_0p95"
RAW_E005D = "raw_E005d_public_safe"
CURRENT_BEST_FREUID = 0.03410138695266851


@dataclass(frozen=True)
class CandidateSpec:
    key: str
    display_name: str
    role: str
    public_prediction_path: Path | None
    submission_path: Path | None
    public_lb: float | None
    notes: str


CANDIDATES = (
    CandidateSpec(
        key=RAW_E005D,
        display_name="raw E005d public-safe candidate",
        role="public_anchor",
        public_prediction_path=RAW_E005D_PUBLIC,
        submission_path=RAW_E005D_SUBMISSION,
        public_lb=0.16649,
        notes="Raw fold-averaged E005d public stub; best public sanity anchor.",
    ),
    CandidateSpec(
        key=COMPACT_LOCAL,
        display_name="E002+E005d+0.05E014 compact local candidate",
        role="compact_local_anchor",
        public_prediction_path=None,
        submission_path=None,
        public_lb=None,
        notes="Local-only compact candidate; no validated public E014 inference artifact is available.",
    ),
    CandidateSpec(
        key=LOCAL_BEST,
        display_name="E002 original + E005d center-crop TTA local-OOD best",
        role="local_oof_anchor",
        public_prediction_path=E017_TTA_PUBLIC,
        submission_path=E017_TTA_SUBMISSION,
        public_lb=0.20039,
        notes="Best practical local OOF candidate; public sanity submission was worse than raw E005d.",
    ),
)


def read_csv_checked(path: Path, **kwargs: Any) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path, **kwargs)


def distribution(values: pd.Series | np.ndarray) -> dict[str, float | int]:
    arr = np.asarray(values, dtype=float)
    return {
        "count": int(len(arr)),
        "min": float(np.min(arr)),
        "p01": float(np.quantile(arr, 0.01)),
        "p05": float(np.quantile(arr, 0.05)),
        "mean": float(np.mean(arr)),
        "median": float(np.quantile(arr, 0.50)),
        "p95": float(np.quantile(arr, 0.95)),
        "p99": float(np.quantile(arr, 0.99)),
        "max": float(np.max(arr)),
        "std": float(np.std(arr)),
    }


def validate_score_array(scores: np.ndarray, *, name: str) -> list[str]:
    issues: list[str] = []
    if not np.all(np.isfinite(scores)):
        issues.append(f"{name}: non-finite scores")
    if len(scores) and (float(np.min(scores)) < 0.0 or float(np.max(scores)) > 1.0):
        issues.append(f"{name}: scores outside [0, 1]")
    return issues


def available_public_ids(resolution_path: Path = Path("reports") / "test_id_resolution.csv") -> set[str]:
    resolution = read_csv_checked(resolution_path, dtype={"id": str, "status": str})
    return set(resolution.loc[resolution["status"].isin(AVAILABLE_TEST_STATUSES), "id"].astype(str))


def validate_public_predictions(path: Path, available_ids: set[str]) -> dict[str, Any]:
    frame = read_csv_checked(path, dtype={"id": str})
    score_col = "score" if "score" in frame.columns else "label"
    issues: list[str] = []
    if "id" not in frame.columns or score_col not in frame.columns:
        return {"status": "fail", "issues": "missing id/score columns"}
    if frame["id"].duplicated().any():
        issues.append("duplicate public prediction ids")
    ids = set(frame["id"].astype(str))
    missing = available_ids - ids
    extra = ids - available_ids
    if missing:
        issues.append(f"missing {len(missing)} available public ids")
    if extra:
        issues.append(f"{len(extra)} extra ids not marked available public")
    scores = frame[score_col].to_numpy(dtype=float)
    issues.extend(validate_score_array(scores, name=str(path)))
    return {
        "status": "pass" if not issues else "fail",
        "rows": int(len(frame)),
        "score_column": score_col,
        "score_min": float(np.min(scores)) if len(scores) else np.nan,
        "score_mean": float(np.mean(scores)) if len(scores) else np.nan,
        "score_max": float(np.max(scores)) if len(scores) else np.nan,
        "issues": "; ".join(issues),
    }


def validate_submission_stub(path: Path, sample_path: Path, available_ids: set[str]) -> dict[str, Any]:
    sample = read_csv_checked(sample_path, dtype={"id": str})
    stub = read_csv_checked(path, dtype={"id": str})
    label_col = "label" if "label" in stub.columns else "score"
    issues: list[str] = []
    if len(stub) != len(sample):
        issues.append(f"row count {len(stub)} != sample {len(sample)}")
    if stub["id"].astype(str).tolist() != sample["id"].astype(str).tolist():
        issues.append("id order differs from sample submission")
    if stub["id"].duplicated().any():
        issues.append("duplicate submission ids")
    scores = stub[label_col].to_numpy(dtype=float)
    issues.extend(validate_score_array(scores, name=str(path)))
    available_mask = stub["id"].astype(str).isin(available_ids)
    placeholder_scores = stub.loc[~available_mask, label_col].to_numpy(dtype=float)
    nonzero_placeholders = int(np.count_nonzero(np.abs(placeholder_scores) > 1e-12))
    if nonzero_placeholders:
        issues.append(f"{nonzero_placeholders} unavailable/private placeholders are nonzero")
    return {
        "status": "pass" if not issues else "fail",
        "rows": int(len(stub)),
        "sample_rows": int(len(sample)),
        "available_public_rows": int(available_mask.sum()),
        "private_placeholder_rows": int((~available_mask).sum()),
        "nonzero_private_placeholders": nonzero_placeholders,
        "score_min": float(np.min(scores)) if len(scores) else np.nan,
        "score_mean": float(np.mean(scores)) if len(scores) else np.nan,
        "score_max": float(np.max(scores)) if len(scores) else np.nan,
        "issues": "; ".join(issues),
    }


def build_full_candidate_frame() -> tuple[pd.DataFrame, dict[str, pd.Series], pd.DataFrame]:
    frame, _info = load_diagnostic_frame(E017_OUTPUT_DIR, [0, 1, 2, 3, 4], ["original", "center_crop_0p95"])
    candidates, _calibration = candidate_scores(frame, ["original", "center_crop_0p95"])
    selected: dict[str, pd.Series] = {
        RAW_E005D: frame["score_E005d_original"].astype(float),
        COMPACT_LOCAL: candidates[COMPACT_LOCAL],
        LOCAL_BEST: candidates[LOCAL_BEST],
    }
    metrics = evaluate_candidates(frame, selected)
    return frame, selected, metrics


def summarize_oof_distributions(frame: pd.DataFrame, candidates: dict[str, pd.Series]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for name, scores in candidates.items():
        series = pd.Series(scores, index=frame.index, dtype=float)
        for group_name, idx in [("all", frame.index), ("genuine", frame.index[frame["label"].to_numpy() == 0]), ("fraud", frame.index[frame["label"].to_numpy() == 1])]:
            rows.append({"candidate": name, "split": group_name, **distribution(series.loc[idx])})
    return pd.DataFrame(rows)


def load_public_score_series(spec: CandidateSpec) -> pd.Series | None:
    if spec.public_prediction_path is None or not spec.public_prediction_path.exists():
        return None
    frame = pd.read_csv(spec.public_prediction_path, dtype={"id": str})
    score_col = "score" if "score" in frame.columns else "label"
    return pd.Series(frame[score_col].to_numpy(dtype=float), index=frame["id"].astype(str), name=spec.key)


def rank_correlations(columns: dict[str, pd.Series], *, scope: str) -> pd.DataFrame:
    if len(columns) < 2:
        return pd.DataFrame(columns=["scope", "candidate_a", "candidate_b", "spearman", "pearson"])
    frame = pd.concat(columns.values(), axis=1, join="inner")
    rows: list[dict[str, Any]] = []
    names = list(frame.columns)
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            rows.append(
                {
                    "scope": scope,
                    "candidate_a": left,
                    "candidate_b": right,
                    "spearman": float(frame[left].corr(frame[right], method="spearman")),
                    "pearson": float(frame[left].corr(frame[right], method="pearson")),
                    "rows": int(len(frame)),
                }
            )
    return pd.DataFrame(rows)


def public_distributions() -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for spec in CANDIDATES:
        series = load_public_score_series(spec)
        if series is None:
            rows.append({"candidate": spec.key, "status": "not_available", "reason": spec.notes})
            continue
        rows.append({"candidate": spec.key, "status": "available", **distribution(series.to_numpy()), "reason": ""})
    return pd.DataFrame(rows)


def validation_rows() -> pd.DataFrame:
    available_ids = available_public_ids()
    sample_path = Path("data") / "sample_submission.csv"
    rows: list[dict[str, Any]] = []
    for spec in CANDIDATES:
        row: dict[str, Any] = {
            "candidate": spec.key,
            "display_name": spec.display_name,
            "role": spec.role,
            "score_direction": "higher_score_means_more_fraudulent",
            "public_lb": spec.public_lb,
            "notes": spec.notes,
        }
        if spec.public_prediction_path is None:
            row.update(
                {
                    "public_prediction_path": "",
                    "public_prediction_status": "not_available",
                    "submission_path": "",
                    "submission_status": "not_available",
                    "issues": "No public E014 artifact; candidate is local-only.",
                }
            )
            rows.append(row)
            continue
        pred_result = validate_public_predictions(spec.public_prediction_path, available_ids)
        sub_result: dict[str, Any] = {"status": "not_available", "issues": "missing submission path"}
        if spec.submission_path is not None:
            sub_result = validate_submission_stub(spec.submission_path, sample_path, available_ids)
        row.update(
            {
                "public_prediction_path": str(spec.public_prediction_path),
                "public_prediction_status": pred_result["status"],
                "public_prediction_rows": pred_result.get("rows", ""),
                "public_score_min": pred_result.get("score_min", ""),
                "public_score_mean": pred_result.get("score_mean", ""),
                "public_score_max": pred_result.get("score_max", ""),
                "submission_path": str(spec.submission_path or ""),
                "submission_status": sub_result["status"],
                "submission_rows": sub_result.get("rows", ""),
                "available_public_rows": sub_result.get("available_public_rows", ""),
                "private_placeholder_rows": sub_result.get("private_placeholder_rows", ""),
                "nonzero_private_placeholders": sub_result.get("nonzero_private_placeholders", ""),
                "submission_score_min": sub_result.get("score_min", ""),
                "submission_score_mean": sub_result.get("score_mean", ""),
                "submission_score_max": sub_result.get("score_max", ""),
                "issues": "; ".join(filter(None, [str(pred_result.get("issues", "")), str(sub_result.get("issues", ""))])),
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def blend_logit(primary: pd.Series, secondary: pd.Series, secondary_weight: float) -> pd.Series:
    blended = (1.0 - secondary_weight) * safe_logit(primary.to_numpy(dtype=float)) + secondary_weight * safe_logit(
        secondary.to_numpy(dtype=float)
    )
    return pd.Series(expit(blended), index=primary.index)


def blend_rank(frame: pd.DataFrame, primary: pd.Series, secondary: pd.Series, secondary_weight: float) -> pd.Series:
    output = pd.Series(index=primary.index, dtype=float)
    for _fold, group in frame.groupby("fold", sort=True):
        idx = group.index
        output.loc[idx] = (1.0 - secondary_weight) * rank01(primary.loc[idx].to_numpy(dtype=float)) + secondary_weight * rank01(
            secondary.loc[idx].to_numpy(dtype=float)
        )
    return output


def run_e019_blends(frame: pd.DataFrame, base_candidates: dict[str, pd.Series]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, pd.Series]]:
    primary = pd.Series(base_candidates[LOCAL_BEST], index=frame.index, dtype=float)
    secondary_map = {
        "raw_E005d_public_safe": pd.Series(base_candidates[RAW_E005D], index=frame.index, dtype=float),
        "compact_E002_E005d_E014": pd.Series(base_candidates[COMPACT_LOCAL], index=frame.index, dtype=float),
    }
    candidates: dict[str, pd.Series] = {LOCAL_BEST: primary}
    for secondary_name, secondary in secondary_map.items():
        candidates[f"E019_{LOCAL_BEST}_logit95_{secondary_name}_logit05"] = blend_logit(primary, secondary, 0.05)
        candidates[f"E019_{LOCAL_BEST}_rank95_{secondary_name}_rank05"] = blend_rank(frame, primary, secondary, 0.05)
    metrics = evaluate_candidates(frame, candidates)
    overlap = error_overlap(frame, candidates, baseline_method=LOCAL_BEST)
    return metrics, overlap, candidates


def run_tta_safety_probe() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    frame, _info = load_diagnostic_frame(E017_OUTPUT_DIR, [0, 4], ["original", "letterbox", "center_crop_0p95"])
    candidates, _calibration = candidate_scores(frame, ["original", "letterbox", "center_crop_0p95"])
    scoped = {
        PRIMARY_ANCHOR: candidates[PRIMARY_ANCHOR],
        "E017_variant_padded_resize_only_E002_original_E005d_tta_letterbox": candidates[
            "E002_original_E005d_tta_letterbox"
        ],
        "E017_variant_center_crop_only_E002_original_E005d_tta_center_crop_0p95": candidates[
            "E002_original_E005d_tta_center_crop_0p95"
        ],
    }
    metrics = evaluate_candidates(frame, scoped)
    overlap = error_overlap(frame, scoped, baseline_method=PRIMARY_ANCHOR)
    decision = promotion_decision(
        metrics,
        overlap,
        baseline_method=PRIMARY_ANCHOR,
        min_fold_delta=0.005,
        max_apcer_worse=0.001,
    )
    decision["operational_verdict"] = (
        "no_new_promotion_center_crop_already_frozen_local_best_padded_resize_rejected"
    )
    return metrics, overlap, decision


def write_selection_report(
    *,
    path: Path,
    validation: pd.DataFrame,
    oof_metrics: pd.DataFrame,
    oof_dist: pd.DataFrame,
    public_dist: pd.DataFrame,
    correlations: pd.DataFrame,
    e019_metrics: pd.DataFrame,
) -> None:
    combined_oof = oof_metrics.loc[~oof_metrics["fold"].apply(lambda value: isinstance(value, int))].copy()
    combined_e019 = e019_metrics.loc[~e019_metrics["fold"].apply(lambda value: isinstance(value, int))].copy()
    best_e019 = combined_e019.sort_values(["freuid_error_score", "apcer_at_1pct_bpcer"]).head(8)
    lines = [
        "# E020 Final Candidate Selection",
        "",
        "## Frozen Candidates",
        "",
        dataframe_to_markdown(validation[["candidate", "role", "public_prediction_status", "submission_status", "public_lb", "issues"]]),
        "",
        "## Combined OOF Metrics",
        "",
        dataframe_to_markdown(
            combined_oof[["method", "freuid_error_score", "audet", "apcer_at_1pct_bpcer", "auc_secondary", "rows"]],
            max_rows=20,
        ),
        "",
        "## OOF Score Distributions",
        "",
        dataframe_to_markdown(oof_dist[oof_dist["split"] == "all"], max_rows=20),
        "",
        "## Public Score Distributions",
        "",
        dataframe_to_markdown(public_dist, max_rows=20),
        "",
        "## Rank Correlations",
        "",
        dataframe_to_markdown(correlations, max_rows=20),
        "",
        "## E019 OOF-Only Blend Probe",
        "",
        dataframe_to_markdown(
            best_e019[["method", "freuid_error_score", "audet", "apcer_at_1pct_bpcer", "auc_secondary", "rows"]],
            max_rows=20,
        ),
        "",
        "## Selection",
        "",
        f"- Best local OOF remains `{LOCAL_BEST}` unless an E019 blend beats `{CURRENT_BEST_FREUID:.6f}` with stable folds.",
        "- Best public candidate remains raw E005d because it has the best known public LB and passes stub validation.",
        "- The compact E014 blend remains local-only because no validated public E014 inference artifact exists.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_mismatch_report(
    *,
    path: Path,
    oof_metrics: pd.DataFrame,
    public_dist: pd.DataFrame,
    correlations: pd.DataFrame,
    validation: pd.DataFrame,
) -> None:
    combined = oof_metrics.loc[~oof_metrics["fold"].apply(lambda value: isinstance(value, int))].set_index("method")
    raw = combined.loc[RAW_E005D]
    tta = combined.loc[LOCAL_BEST]
    public_corr = correlations[
        (correlations["scope"] == "public")
        & correlations["candidate_a"].isin([RAW_E005D, LOCAL_BEST])
        & correlations["candidate_b"].isin([RAW_E005D, LOCAL_BEST])
    ]
    raw_public = public_dist[public_dist["candidate"] == RAW_E005D].iloc[0]
    tta_public = public_dist[public_dist["candidate"] == LOCAL_BEST].iloc[0]
    validation_view = validation[["candidate", "public_lb", "public_prediction_status", "submission_status", "issues"]]
    lines = [
        "# E020 Public/Local Mismatch Diagnostic",
        "",
        "## Local vs Public Result",
        "",
        f"- Raw E005d OOF FREUID/APCER: `{raw['freuid_error_score']:.6f}` / `{raw['apcer_at_1pct_bpcer']:.6f}`.",
        f"- E017 local-best TTA OOF FREUID/APCER: `{tta['freuid_error_score']:.6f}` / `{tta['apcer_at_1pct_bpcer']:.6f}`.",
        "- Raw E005d public LB: `0.16649`.",
        "- E017 local-best TTA public LB: `0.20039`.",
        "",
        "## Public Distribution Shift",
        "",
        f"- Raw E005d public mean/p95/max: `{raw_public['mean']:.6f}` / `{raw_public['p95']:.6f}` / `{raw_public['max']:.6f}`.",
        f"- E017 TTA public mean/p95/max: `{tta_public['mean']:.6f}` / `{tta_public['p95']:.6f}` / `{tta_public['max']:.6f}`.",
        "",
        "## Public Rank Agreement",
        "",
        dataframe_to_markdown(public_corr, max_rows=5),
        "",
        "## Validation Status",
        "",
        dataframe_to_markdown(validation_view, max_rows=10),
        "",
        "## Conclusion",
        "",
        "E017 TTA is a real local OOF/APCER improvement but does not transfer to public LB. The mismatch is not a submission-format issue: both raw E005d and E017 TTA stubs preserve sample order, keep finite [0,1] scores, and fill unavailable private rows with zero. The likely risk is score calibration/operating-point transfer on the available public slice, not row plumbing.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_phase2_reports(
    *,
    tta_metrics: pd.DataFrame,
    tta_overlap: pd.DataFrame,
    tta_decision: dict[str, Any],
    e019_metrics: pd.DataFrame,
    e019_overlap: pd.DataFrame,
) -> None:
    tta_path = E020_REPORT_DIR / "E017_tta_variant_safety_probe.md"
    e019_path = E020_REPORT_DIR / "E019_checkpoint_logit_blend_probe.md"
    tta_fold_metrics = tta_metrics.loc[tta_metrics["fold"].apply(lambda value: isinstance(value, int))]
    lines = [
        "# E017 TTA Variant Safety Probe",
        "",
        "- Scope: existing fold0/fold4 predictions only; no public inference or submission.",
        "- Variants: padded resize only and center crop only, both as E002 original plus E005d original/transform TTA mean.",
        f"- Gate helper verdict: `{tta_decision['verdict']}`.",
        f"- Operational verdict: `{tta_decision['operational_verdict']}`.",
        "",
        "## Fold Metrics",
        "",
        dataframe_to_markdown(
            tta_fold_metrics[["method", "fold", "freuid_error_score", "audet", "apcer_at_1pct_bpcer", "auc_secondary"]],
            max_rows=20,
        ),
        "",
        "## Fold Decisions",
        "",
        dataframe_to_markdown(pd.DataFrame(tta_decision["fold_decisions"]), max_rows=20),
        "",
        "## Error Overlap",
        "",
        dataframe_to_markdown(tta_overlap, max_rows=20),
        "",
        "## Decision",
        "",
        "Padded resize is rejected because it worsens both fold0 and fold4. Center crop is already the frozen E017 full-OOF local-best candidate and is not a new improvement over `0.034101`, so no additional full OOF, public inference, or submission is triggered.",
    ]
    tta_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    combined = e019_metrics.loc[~e019_metrics["fold"].apply(lambda value: isinstance(value, int))].copy()
    fold_metrics = e019_metrics.loc[e019_metrics["fold"].apply(lambda value: isinstance(value, int))].copy()
    best = combined.sort_values(["freuid_error_score", "apcer_at_1pct_bpcer"]).head(10)
    improved = best[best["freuid_error_score"] < CURRENT_BEST_FREUID]
    verdict = "promote_full_oof_candidate" if not improved.empty else "reject_no_improvement_over_0p034101"
    lines = [
        "# E019 Checkpoint Logit/Rank Blend Probe",
        "",
        "- Scope: OOF-only, no public prediction generation and no public weight sweep.",
        "- Fixed blends: 95% local-best TTA with 5% raw E005d or compact E002+E005d+0.05E014, in logit and per-fold rank space.",
        f"- Verdict: `{verdict}`.",
        "",
        "## Combined OOF Metrics",
        "",
        dataframe_to_markdown(best[["method", "freuid_error_score", "audet", "apcer_at_1pct_bpcer", "auc_secondary", "rows"]], max_rows=10),
        "",
        "## Fold Metrics",
        "",
        dataframe_to_markdown(
            fold_metrics[["method", "fold", "freuid_error_score", "audet", "apcer_at_1pct_bpcer", "auc_secondary"]],
            max_rows=40,
        ),
        "",
        "## Error Overlap vs Local Best",
        "",
        dataframe_to_markdown(e019_overlap, max_rows=40),
        "",
        "## Decision",
        "",
        "The blend probe only promotes if combined OOF beats the frozen `0.034101` local best and does not create a fold-level APCER/FREUID regression that invalidates the gain.",
    ]
    e019_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_all() -> dict[str, Any]:
    E020_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    validation = validation_rows()
    frame, base_candidates, oof_metrics = build_full_candidate_frame()
    oof_dist = summarize_oof_distributions(frame, base_candidates)
    public_dist = public_distributions()
    oof_corr = rank_correlations({name: pd.Series(scores, index=frame.index, name=name) for name, scores in base_candidates.items()}, scope="oof")
    public_columns = {spec.key: series for spec in CANDIDATES if (series := load_public_score_series(spec)) is not None}
    public_corr = rank_correlations(public_columns, scope="public")
    correlations = pd.concat([oof_corr, public_corr], ignore_index=True)

    e019_metrics, e019_overlap, _e019_candidates = run_e019_blends(frame, base_candidates)
    tta_metrics, tta_overlap, tta_decision = run_tta_safety_probe()

    validation.to_csv(E020_REPORT_DIR / "E020_submission_validation.csv", index=False)
    oof_metrics.to_csv(E020_OUTPUT_DIR / "candidate_oof_metrics.csv", index=False)
    oof_dist.to_csv(E020_OUTPUT_DIR / "candidate_oof_score_distributions.csv", index=False)
    public_dist.to_csv(E020_OUTPUT_DIR / "candidate_public_score_distributions.csv", index=False)
    correlations.to_csv(E020_OUTPUT_DIR / "candidate_rank_correlations.csv", index=False)
    e019_metrics.to_csv(E020_OUTPUT_DIR / "e019_blend_oof_metrics.csv", index=False)
    e019_overlap.to_csv(E020_OUTPUT_DIR / "e019_blend_error_overlap.csv", index=False)
    tta_metrics.to_csv(E020_OUTPUT_DIR / "e017_tta_variant_fold0_fold4_metrics.csv", index=False)
    tta_overlap.to_csv(E020_OUTPUT_DIR / "e017_tta_variant_error_overlap.csv", index=False)
    (E020_OUTPUT_DIR / "e017_tta_variant_decision.json").write_text(json.dumps(tta_decision, indent=2) + "\n", encoding="utf-8")

    write_selection_report(
        path=E020_REPORT_DIR / "E020_final_candidate_selection.md",
        validation=validation,
        oof_metrics=oof_metrics,
        oof_dist=oof_dist,
        public_dist=public_dist,
        correlations=correlations,
        e019_metrics=e019_metrics,
    )
    write_mismatch_report(
        path=E020_REPORT_DIR / "E020_public_local_mismatch_diagnostic.md",
        oof_metrics=oof_metrics,
        public_dist=public_dist,
        correlations=correlations,
        validation=validation,
    )
    write_phase2_reports(
        tta_metrics=tta_metrics,
        tta_overlap=tta_overlap,
        tta_decision=tta_decision,
        e019_metrics=e019_metrics,
        e019_overlap=e019_overlap,
    )
    combined_e019 = e019_metrics.loc[~e019_metrics["fold"].apply(lambda value: isinstance(value, int))].copy()
    best_e019 = combined_e019.sort_values(["freuid_error_score", "apcer_at_1pct_bpcer"]).iloc[0]
    return {
        "validation_path": str(E020_REPORT_DIR / "E020_submission_validation.csv"),
        "selection_report": str(E020_REPORT_DIR / "E020_final_candidate_selection.md"),
        "mismatch_report": str(E020_REPORT_DIR / "E020_public_local_mismatch_diagnostic.md"),
        "best_e019_method": str(best_e019["method"]),
        "best_e019_freuid": float(best_e019["freuid_error_score"]),
        "best_e019_apcer": float(best_e019["apcer_at_1pct_bpcer"]),
        "new_improvement_over_current_best": bool(float(best_e019["freuid_error_score"]) < CURRENT_BEST_FREUID),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary-json", type=Path, default=E020_OUTPUT_DIR / "summary.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = run_all()
    args.summary_json.parent.mkdir(parents=True, exist_ok=True)
    args.summary_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
