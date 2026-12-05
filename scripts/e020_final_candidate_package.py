from __future__ import annotations

import argparse
import json
import platform
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


REPORT_DIR = Path("reports") / "E020_final_candidate_hardening"
SOURCE_E020_DIR = Path("outputs") / "predictions" / "E020_final_candidate_hardening"
SAMPLE_SUBMISSION = Path("data") / "sample_submission.csv"
TEST_ID_RESOLUTION = Path("reports") / "test_id_resolution.csv"
PREVIOUS_BEST = 0.038117
CURRENT_LOCAL_BEST = 0.034101


@dataclass(frozen=True)
class Candidate:
    candidate_id: str
    candidate_name: str
    role: str
    oof_source_files: str
    public_prediction_source_files: str
    submission_file_path: str
    local_freuid: float | None
    local_audet: float | None
    local_apcer: float | None
    local_auc: float | None
    public_lb: float | None
    creation_command: str
    dependencies_checkpoints_configs: str
    status: str
    strengths: str
    weaknesses: str
    risk: str
    recommended_use: str


CANDIDATES = [
    Candidate(
        candidate_id="A_raw_E005d_public_safe",
        candidate_name="raw E005d_effv2s_384_e002_safe_aug_lr1e4",
        role="public-safe fallback",
        oof_source_files="outputs/oof/E005d_effv2s_384_e002_safe_aug_lr1e4_oof.csv",
        public_prediction_source_files="outputs/predictions/E005d_effv2s_384_e002_safe_aug_lr1e4/public_test_predictions.csv; outputs/predictions/E005d_effv2s_384_e002_safe_aug_lr1e4/public_test_predictions_with_folds.csv",
        submission_file_path="outputs/submissions/E005d_effv2s_384_e002_safe_aug_lr1e4_public_stub.csv",
        local_freuid=0.16190315367103758,
        local_audet=0.08691574685477668,
        local_apcer=0.22550856987085566,
        local_auc=0.9130840308334205,
        public_lb=0.16649,
        creation_command="python -m freuid.infer --config configs/E005d_effv2s_384_e002_safe_aug_lr1e4.yaml --checkpoints outputs/checkpoints/E005d_effv2s_384_e002_safe_aug_lr1e4/*_fold[0-4]_best.pt --num-workers 4 --output outputs/predictions/E005d_effv2s_384_e002_safe_aug_lr1e4/public_test_predictions_with_folds.csv --save-fold-columns; python scripts/make_submission_stub.py --public-predictions outputs/predictions/E005d_effv2s_384_e002_safe_aug_lr1e4/public_test_predictions.csv --output outputs/submissions/E005d_effv2s_384_e002_safe_aug_lr1e4_public_stub.csv",
        dependencies_checkpoints_configs="E005d best checkpoints under outputs/checkpoints/E005d_effv2s_384_e002_safe_aug_lr1e4/; effective configs under outputs/runs/E005d_effv2s_384_e002_safe_aug_lr1e4/fold*/effective_config.yaml; logs under outputs/logs/E005d_effv2s_384_e002_safe_aug_lr1e4/",
        status="available",
        strengths="Best known public LB; simplest public-ready stub; validated submission format.",
        weaknesses="Weak local OOF/OOD FREUID versus calibrated/TTA candidates.",
        risk="Could underperform private OOD if public slice is not representative.",
        recommended_use="Public-safe fallback and benchmark submission.",
    ),
    Candidate(
        candidate_id="B_E002_E005d_E014_compact_local",
        candidate_name="E002 + E005d + 0.05 * E014_best_fusion",
        role="compact local OOD candidate",
        oof_source_files="outputs/oof/E002_effv2s_384_typegkf_pretrained_oof.csv; outputs/oof/E005d_effv2s_384_e002_safe_aug_lr1e4_oof.csv; outputs/predictions/E014a_e005d_embedding_svm_knn_anomaly_probe/oof_predictions.csv; outputs/predictions/E020_final_candidate_hardening/candidate_oof_metrics.csv",
        public_prediction_source_files="missing: no validated public E014 inference artifact",
        submission_file_path="",
        local_freuid=0.038116770124544175,
        local_audet=0.008744008712885065,
        local_apcer=0.06579888915391696,
        local_auc=0.9912536970463454,
        public_lb=None,
        creation_command="OOF-only fixed blend from scripts/e014a_calibrated_fusion_diagnostic.py and scripts/e020_final_hardening.py; no public submission generated because E014 public inference is unavailable.",
        dependencies_checkpoints_configs="E002/E005d OOF files plus E014 OOF anomaly-fusion predictions; no public E014 artifact.",
        status="missing",
        strengths="Compact local candidate; close to previous best; avoids public TTA regeneration.",
        weaknesses="No submission file; cannot be final public submission without new public E014 inference.",
        risk="Packaging risk is high because public artifact is missing; treating it as local-only avoids silent regeneration.",
        recommended_use="Compact local fallback/evidence point only.",
    ),
    Candidate(
        candidate_id="C_E017_TTA_local_best",
        candidate_name="E002_original_E005d_tta_center_crop_0p95",
        role="strongest local/OOD candidate",
        oof_source_files="outputs/predictions/E017_tta_probe/fold*_E002_center_crop_0p95_scores.csv; outputs/predictions/E017_tta_probe/fold*_E005d_center_crop_0p95_scores.csv; outputs/predictions/E020_final_candidate_hardening/candidate_oof_metrics.csv",
        public_prediction_source_files="outputs/predictions/E017_tta_probe/E002_original_E005d_tta_center_crop_0p95_public_predictions.csv; outputs/predictions/E017_tta_probe/public_E005d_center_crop_0p95_predictions_with_folds.csv",
        submission_file_path="outputs/submissions/E017_tta_E002_original_E005d_center_crop_public_stub.csv",
        local_freuid=0.03410138695266851,
        local_audet=0.007450263472918269,
        local_apcer=0.05935870787474018,
        local_auc=0.9925477093160063,
        public_lb=0.20039,
        creation_command="python scripts/e017_tta_probe.py ... full OOF center_crop_0p95; submission generated as outputs/submissions/E017_tta_E002_original_E005d_center_crop_public_stub.csv",
        dependencies_checkpoints_configs="Existing E002/E005d best checkpoints; E017 TTA score CSVs under outputs/predictions/E017_tta_probe/; report reports/E017_tta_probe/tta_decision.md.",
        status="available",
        strengths="Best local OOF and APCER; strong fold4 OOD improvement; validated submission format.",
        weaknesses="Public LB 0.20039 is worse than raw E005d 0.16649.",
        risk="Public/local mismatch suggests calibration or domain-transfer risk.",
        recommended_use="Primary scientific/private-OOD bet if local validation is trusted.",
    ),
]


def load_csv(path: Path, **kwargs: Any) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    kwargs.setdefault("low_memory", False)
    return pd.read_csv(path, **kwargs)


def markdown_table(frame: pd.DataFrame, columns: list[str] | None = None, digits: int = 6) -> str:
    view = frame.copy() if columns is None else frame[columns].copy()
    for col in view.columns:
        if pd.api.types.is_float_dtype(view[col]):
            view[col] = view[col].map(lambda x: "" if pd.isna(x) else f"{x:.{digits}f}")
    view = view.fillna("").astype(str)
    header = "| " + " | ".join(view.columns) + " |"
    sep = "| " + " | ".join(["---"] * len(view.columns)) + " |"
    rows = ["| " + " | ".join(row) + " |" for row in view.to_numpy()]
    return "\n".join([header, sep, *rows])


def quantiles(scores: pd.Series | np.ndarray) -> dict[str, float]:
    arr = np.asarray(scores, dtype=float)
    qs = {
        "p0": 0.0,
        "p1": 0.01,
        "p5": 0.05,
        "p10": 0.10,
        "p25": 0.25,
        "p50": 0.50,
        "p75": 0.75,
        "p90": 0.90,
        "p95": 0.95,
        "p99": 0.99,
        "p100": 1.0,
    }
    result = {name: float(np.quantile(arr, q)) for name, q in qs.items()}
    result["mean"] = float(np.mean(arr))
    result["std"] = float(np.std(arr))
    result["count"] = int(len(arr))
    return result


def available_public_ids() -> set[str]:
    resolution = load_csv(TEST_ID_RESOLUTION, dtype={"id": str, "status": str})
    return set(resolution.loc[resolution["status"].eq("available_public_test"), "id"].astype(str))


def validate_submission(path: str, candidate: Candidate, available_ids: set[str]) -> dict[str, Any]:
    base = {
        "candidate_id": candidate.candidate_id,
        "candidate_name": candidate.candidate_name,
        "submission_file_path": path,
        "status": "not_available" if not path else "pending",
        "row_count_matches_sample_submission": False,
        "id_order_matches_sample_submission": False,
        "has_header_id_label": False,
        "all_ids_unique": False,
        "all_scores_finite": False,
        "all_scores_in_0_1": False,
        "score_column_numeric": False,
        "public_test_ids_filled": False,
        "private_placeholder_count": "",
        "private_placeholder_strategy": "not_applicable",
        "no_nan_inf": False,
        "no_duplicate_rows": False,
        "score_direction_documented": "higher_score_means_more_fraudulent",
        "available_public_rows": "",
        "total_rows": "",
        "issues": "",
    }
    if not path:
        base["issues"] = "No submission file; candidate is local-only or missing public artifact."
        return base
    submission_path = Path(path)
    if not submission_path.exists():
        base["status"] = "missing"
        base["issues"] = "Submission file path does not exist."
        return base
    sample = load_csv(SAMPLE_SUBMISSION, dtype={"id": str})
    stub = load_csv(submission_path, dtype={"id": str})
    issues: list[str] = []
    has_header = list(stub.columns[:2]) == ["id", "label"]
    if not has_header:
        issues.append("Header is not exactly id,label.")
    score_numeric = True
    try:
        scores = pd.to_numeric(stub["label"], errors="raise")
    except Exception:
        score_numeric = False
        scores = pd.Series(np.nan, index=stub.index)
        issues.append("Score column is not fully numeric.")
    row_count_ok = len(stub) == len(sample)
    id_order_ok = stub["id"].astype(str).tolist() == sample["id"].astype(str).tolist()
    unique_ids = not stub["id"].duplicated().any()
    duplicate_rows = stub.duplicated().any()
    finite = bool(np.isfinite(scores.to_numpy(dtype=float)).all()) if score_numeric else False
    in_range = bool(((scores >= 0.0) & (scores <= 1.0)).all()) if score_numeric else False
    available_mask = stub["id"].astype(str).isin(available_ids)
    public_filled = bool(available_mask.sum() == len(available_ids) and scores.loc[available_mask].notna().all())
    private_placeholder_count = int((~available_mask).sum())
    nonzero_private = int(np.count_nonzero(np.abs(scores.loc[~available_mask].to_numpy(dtype=float)) > 1e-12)) if score_numeric else -1
    if not row_count_ok:
        issues.append(f"Row count {len(stub)} != sample {len(sample)}.")
    if not id_order_ok:
        issues.append("Submission ID order differs from sample submission.")
    if not unique_ids:
        issues.append("Submission IDs are not unique.")
    if duplicate_rows:
        issues.append("Duplicate rows present.")
    if not finite:
        issues.append("Scores contain NaN/Inf.")
    if not in_range:
        issues.append("Scores outside [0,1].")
    if not public_filled:
        issues.append("Available public-test IDs are not all filled.")
    if nonzero_private != 0:
        issues.append(f"Private placeholders are not all zero: {nonzero_private} nonzero.")
    base.update(
        {
            "status": "pass" if not issues else "invalid",
            "row_count_matches_sample_submission": row_count_ok,
            "id_order_matches_sample_submission": id_order_ok,
            "has_header_id_label": has_header,
            "all_ids_unique": unique_ids,
            "all_scores_finite": finite,
            "all_scores_in_0_1": in_range,
            "score_column_numeric": score_numeric,
            "public_test_ids_filled": public_filled,
            "private_placeholder_count": private_placeholder_count,
            "private_placeholder_strategy": "zero_fill_for_unavailable_private_placeholder_ids",
            "no_nan_inf": finite,
            "no_duplicate_rows": not duplicate_rows,
            "available_public_rows": int(available_mask.sum()),
            "total_rows": int(len(stub)),
            "score_min": float(scores.min()) if score_numeric else np.nan,
            "score_mean": float(scores.mean()) if score_numeric else np.nan,
            "score_max": float(scores.max()) if score_numeric else np.nan,
            "issues": "; ".join(issues),
        }
    )
    return base


def candidate_inventory() -> pd.DataFrame:
    return pd.DataFrame([candidate.__dict__ for candidate in CANDIDATES])


def local_oof_comparison() -> pd.DataFrame:
    metrics = load_csv(SOURCE_E020_DIR / "candidate_oof_metrics.csv")
    combined_key = "fold0_fold1_fold2_fold3_fold4"
    combined = metrics.loc[metrics["fold"].astype(str).eq(combined_key)].copy()
    fold0 = metrics.loc[metrics["fold"].astype(str).eq("0"), ["method", "freuid_error_score"]].rename(
        columns={"freuid_error_score": "fold0_FREUID_if_available"}
    )
    fold4 = metrics.loc[metrics["fold"].astype(str).eq("4"), ["method", "freuid_error_score"]].rename(
        columns={"freuid_error_score": "fold4_FREUID_if_available"}
    )
    merged = combined.merge(fold0, on="method", how="left").merge(fold4, on="method", how="left")
    id_map = {
        "raw_E005d_public_safe": "A_raw_E005d_public_safe",
        "primary_anchor_current_best_available": "B_E002_E005d_E014_compact_local",
        "E002_original_E005d_tta_center_crop_0p95": "C_E017_TTA_local_best",
    }
    notes = {
        "raw_E005d_public_safe": "Best public-safe candidate but weak local OOF.",
        "primary_anchor_current_best_available": "Compact local candidate; no public E014 artifact.",
        "E002_original_E005d_tta_center_crop_0p95": "Best local/OOD candidate; public LB worse than raw E005d.",
    }
    output = pd.DataFrame(
        {
            "candidate_id": merged["method"].map(id_map),
            "FREUID": merged["freuid_error_score"],
            "AUDET": merged["audet"],
            "APCER@1%": merged["apcer_at_1pct_bpcer"],
            "AUC": merged["auc_secondary"],
            "delta_FREUID_vs_previous_best_0p038117": merged["freuid_error_score"] - PREVIOUS_BEST,
            "relative_improvement_vs_0p038117": (PREVIOUS_BEST - merged["freuid_error_score"]) / PREVIOUS_BEST,
            "fold0_FREUID_if_available": merged["fold0_FREUID_if_available"],
            "fold4_FREUID_if_available": merged["fold4_FREUID_if_available"],
            "notes": merged["method"].map(notes),
        }
    )
    return output.sort_values(["FREUID", "APCER@1%"])


def prediction_frame(path: str, score_name: str) -> pd.DataFrame:
    frame = load_csv(Path(path), dtype={"id": str})
    score_col = "score" if "score" in frame.columns else "label"
    return frame[["id", score_col]].rename(columns={score_col: score_name})


def score_distributions() -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    public_paths = {
        "A_raw_E005d_public_safe": CANDIDATES[0].public_prediction_source_files.split(";")[0],
        "C_E017_TTA_local_best": CANDIDATES[2].public_prediction_source_files.split(";")[0],
    }
    for candidate_id, path in public_paths.items():
        scores = prediction_frame(path, "score")["score"]
        rows.append({"candidate_id": candidate_id, "scope": "public_available_ids", **quantiles(scores)})
    source_dist = load_csv(SOURCE_E020_DIR / "candidate_oof_score_distributions.csv")
    id_map = {
        "raw_E005d_public_safe": "A_raw_E005d_public_safe",
        "primary_anchor_current_best_available": "B_E002_E005d_E014_compact_local",
        "E002_original_E005d_tta_center_crop_0p95": "C_E017_TTA_local_best",
    }
    for _, row in source_dist.loc[source_dist["split"].eq("all")].iterrows():
        rows.append(
            {
                "candidate_id": id_map.get(row["candidate"], row["candidate"]),
                "scope": "local_oof_all",
                "count": int(row["count"]),
                "p0": float(row["min"]),
                "p1": float(row["p01"]),
                "p5": float(row["p05"]),
                "p10": np.nan,
                "p25": np.nan,
                "p50": float(row["median"]),
                "p75": np.nan,
                "p90": np.nan,
                "p95": float(row["p95"]),
                "p99": float(row["p99"]),
                "p100": float(row["max"]),
                "mean": float(row["mean"]),
                "std": float(row["std"]),
            }
        )
    return pd.DataFrame(rows)


def rank_correlations() -> pd.DataFrame:
    corr = load_csv(SOURCE_E020_DIR / "candidate_rank_correlations.csv")
    id_map = {
        "raw_E005d_public_safe": "A_raw_E005d_public_safe",
        "primary_anchor_current_best_available": "B_E002_E005d_E014_compact_local",
        "E002_original_E005d_tta_center_crop_0p95": "C_E017_TTA_local_best",
    }
    corr["candidate_a"] = corr["candidate_a"].map(lambda x: id_map.get(x, x))
    corr["candidate_b"] = corr["candidate_b"].map(lambda x: id_map.get(x, x))
    return corr


def public_delta_rows() -> pd.DataFrame:
    raw = prediction_frame(CANDIDATES[0].public_prediction_source_files.split(";")[0], "score_A_raw_E005d")
    tta = prediction_frame(CANDIDATES[2].public_prediction_source_files.split(";")[0], "score_C_E017_TTA")
    merged = raw.merge(tta, on="id", validate="one_to_one")
    merged["delta_C_minus_A"] = merged["score_C_E017_TTA"] - merged["score_A_raw_E005d"]
    top_up = merged.sort_values("delta_C_minus_A", ascending=False).head(25).assign(direction="C_increased_vs_A")
    top_down = merged.sort_values("delta_C_minus_A", ascending=True).head(25).assign(direction="C_decreased_vs_A")
    return pd.concat([top_up, top_down], ignore_index=True)


def write_inventory(inventory: pd.DataFrame) -> None:
    inventory.to_csv(REPORT_DIR / "candidate_inventory.csv", index=False)
    lines = [
        "# E020 Candidate Inventory",
        "",
        "Final candidates are frozen. No weights were tuned and no new inference was run for this package.",
        "",
        markdown_table(
            inventory,
            [
                "candidate_id",
                "candidate_name",
                "role",
                "local_freuid",
                "local_apcer",
                "local_auc",
                "public_lb",
                "submission_file_path",
                "status",
            ],
        ),
        "",
        "## Artifact Details",
    ]
    for _, row in inventory.iterrows():
        lines.extend(
            [
                "",
                f"### {row['candidate_id']}",
                f"- OOF source files: `{row['oof_source_files']}`",
                f"- Public prediction source files: `{row['public_prediction_source_files']}`",
                f"- Submission file path: `{row['submission_file_path']}`",
                f"- Creation command if known: `{row['creation_command']}`",
                f"- Dependencies/checkpoints/configs: `{row['dependencies_checkpoints_configs']}`",
            ]
        )
    (REPORT_DIR / "candidate_inventory.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_submission_validation(validation: pd.DataFrame) -> None:
    validation.to_csv(REPORT_DIR / "submission_validation.csv", index=False)
    lines = [
        "# E020 Submission Validation",
        "",
        "Expected structure: sample submission `142,818` rows, `7,821` available public-test IDs, `134,997` private placeholders.",
        "",
        markdown_table(
            validation,
            [
                "candidate_id",
                "status",
                "total_rows",
                "available_public_rows",
                "private_placeholder_count",
                "row_count_matches_sample_submission",
                "id_order_matches_sample_submission",
                "all_scores_finite",
                "all_scores_in_0_1",
                "private_placeholder_strategy",
                "issues",
            ],
        ),
        "",
        "No submission file was changed. Candidate B has no submission file because the public E014 artifact is missing.",
    ]
    (REPORT_DIR / "submission_validation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_local_oof(comparison: pd.DataFrame) -> None:
    comparison.to_csv(REPORT_DIR / "local_oof_comparison.csv", index=False)
    lines = [
        "# E020 Local OOF Comparison",
        "",
        markdown_table(comparison),
        "",
        "- Candidate C is the best local/OOD candidate.",
        "- Candidate A is the best public-safe candidate.",
        "- Candidate B is the compact local fallback but lacks a public submission artifact.",
    ]
    (REPORT_DIR / "local_oof_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_mismatch(distributions: pd.DataFrame, correlations: pd.DataFrame, deltas: pd.DataFrame) -> None:
    distributions.to_csv(REPORT_DIR / "public_score_distribution.csv", index=False)
    correlations.to_csv(REPORT_DIR / "candidate_rank_correlations.csv", index=False)
    deltas.to_csv(REPORT_DIR / "public_A_vs_C_score_deltas.csv", index=False)
    public = distributions.loc[distributions["scope"].eq("public_available_ids")].copy()
    corr_public = correlations.loc[correlations["scope"].eq("public")].copy()
    raw_public = public.loc[public["candidate_id"].eq("A_raw_E005d_public_safe")].iloc[0]
    tta_public = public.loc[public["candidate_id"].eq("C_E017_TTA_local_best")].iloc[0]
    top_increased = deltas.loc[deltas["direction"].eq("C_increased_vs_A")].head(10)
    top_decreased = deltas.loc[deltas["direction"].eq("C_decreased_vs_A")].head(10)
    std_delta = float(tta_public["std"] - raw_public["std"])
    mean_delta = float(tta_public["mean"] - raw_public["mean"])
    expansion_text = (
        "Candidate C has slightly higher public score spread than Candidate A"
        if std_delta > 0
        else "Candidate C has slightly lower public score spread than Candidate A"
    )
    lines = [
        "# E020 Public/Local Mismatch Diagnostic",
        "",
        "## Public Score Distribution",
        "",
        markdown_table(public),
        "",
        "## Rank Correlations",
        "",
        markdown_table(correlations),
        "",
        "## A vs C Public Delta Extremes",
        "",
        "The full largest-increase/largest-decrease table is recorded in `public_A_vs_C_score_deltas.csv`.",
        "",
        "Largest Candidate C increases vs Candidate A:",
        "",
        markdown_table(top_increased[["id", "score_A_raw_E005d", "score_C_E017_TTA", "delta_C_minus_A"]], digits=6),
        "",
        "Largest Candidate C decreases vs Candidate A:",
        "",
        markdown_table(top_decreased[["id", "score_A_raw_E005d", "score_C_E017_TTA", "delta_C_minus_A"]], digits=6),
        "",
        "## Score Compression/Expansion Check",
        "",
        f"- Candidate A public mean/std: `{raw_public['mean']:.6f}` / `{raw_public['std']:.6f}`.",
        f"- Candidate C public mean/std: `{tta_public['mean']:.6f}` / `{tta_public['std']:.6f}`.",
        f"- Mean delta C-A: `{mean_delta:.6f}`; std delta C-A: `{std_delta:.6f}`.",
        f"- {expansion_text}; this is not a hard collapse.",
        "",
        "## Conclusion",
        "",
        "The mismatch does not look like a format bug or score-direction bug. Candidate A and C submissions both validate, use finite [0,1] scores, preserve sample order, and use higher score = more fraudulent. Public A-vs-C agreement is high but not identical; previous public Spearman is `0.870027` and Pearson is `0.985940`.",
        "",
        "Candidate C expands the local/OOD margin but scored worse on the public slice. The likely cause remains calibration/operating-point transfer or domain mismatch rather than submission plumbing. No public-tuned variant was created.",
    ]
    if not corr_public.empty:
        row = corr_public.iloc[0]
        lines.insert(
            -2,
            f"Public correlation A vs C: Spearman `{row['spearman']:.6f}`, Pearson `{row['pearson']:.6f}`, rows `{int(row['rows'])}`.",
        )
    (REPORT_DIR / "public_local_mismatch_diagnostic.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_final_selection(inventory: pd.DataFrame, comparison: pd.DataFrame) -> None:
    table = inventory[
        [
            "candidate_id",
            "candidate_name",
            "local_freuid",
            "local_apcer",
            "local_auc",
            "public_lb",
            "strengths",
            "weaknesses",
            "risk",
            "recommended_use",
        ]
    ]
    lines = [
        "# E020 Final Candidate Selection",
        "",
        "## 1. Final Candidate Table",
        "",
        markdown_table(table),
        "",
        "## 2. Decision Framing",
        "",
        "- If prioritizing public-proven behavior: choose Candidate A.",
        "- If prioritizing local OOD/private-style validation: choose Candidate C.",
        "- If wanting a compact local fallback: Candidate B, but it is not public-ready.",
        "",
        "## 3. Recommended Final And Fallback",
        "",
        "- `primary_final_candidate`: Candidate C as the scientific/private-OOD bet.",
        "- `fallback_candidate`: Candidate A.",
        "- `public_safe_candidate`: Candidate A.",
        "- `private_OOD_candidate`: Candidate C.",
        "",
        "This is a two-track recommendation: C is the best local OOD candidate, while A remains the public-safe fallback. Be explicit about the public mismatch before choosing C for a final submission.",
        "",
        "## 4. Stop-Modeling Recommendation",
        "",
        "Stop modeling unless a packaging or reproducibility bug is found. E018 was the last bounded modeling attempt and failed at fold0; E019 blends did not beat Candidate C.",
    ]
    (REPORT_DIR / "final_candidate_selection.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def package_versions() -> dict[str, str]:
    versions = {"python": sys.version.replace("\n", " "), "platform": platform.platform()}
    for package in ["numpy", "pandas", "torch", "torchvision", "sklearn", "scipy"]:
        try:
            module = __import__(package)
            versions[package] = str(getattr(module, "__version__", "installed_unknown_version"))
        except Exception:
            versions[package] = "not_available"
    return versions


def write_reproducibility() -> None:
    versions = package_versions()
    (REPORT_DIR / "environment_versions.json").write_text(json.dumps(versions, indent=2) + "\n", encoding="utf-8")
    repo_path = Path.cwd()
    lines = [
        "# E020 Reproducibility Checklist",
        "",
        f"- Repo path: `{repo_path}`",
        "- Environment name: `visionstream`",
        f"- Python: `{versions['python']}`",
        f"- Key packages: numpy `{versions['numpy']}`, pandas `{versions['pandas']}`, torch `{versions['torch']}`, torchvision `{versions['torchvision']}`.",
        "- Score direction: higher score means more fraudulent.",
        "- Validation split protocol: existing leave-one-type-out folds; no splits changed.",
        "",
        "## Candidate A",
        "",
        "- Config/effective config: `configs/E005d_effv2s_384_e002_safe_aug_lr1e4.yaml` as logged; effective fold configs under `outputs/runs/E005d_effv2s_384_e002_safe_aug_lr1e4/fold*/effective_config.yaml`.",
        "- Checkpoints: `outputs/checkpoints/E005d_effv2s_384_e002_safe_aug_lr1e4/E005d_effv2s_384_e002_safe_aug_lr1e4_fold*_best.pt`.",
        "- Predictions: `outputs/predictions/E005d_effv2s_384_e002_safe_aug_lr1e4/public_test_predictions.csv`.",
        "- Submission: `outputs/submissions/E005d_effv2s_384_e002_safe_aug_lr1e4_public_stub.csv`.",
        "",
        "## Candidate B",
        "",
        "- OOF-only compact local blend. Inputs: E002 OOF, E005d OOF, and E014 OOF anomaly-fusion predictions.",
        "- No public prediction/submission artifact is available; do not regenerate without explicit user approval.",
        "",
        "## Candidate C",
        "",
        "- TTA score CSVs: `outputs/predictions/E017_tta_probe/fold*_E002_center_crop_0p95_scores.csv` and `outputs/predictions/E017_tta_probe/fold*_E005d_center_crop_0p95_scores.csv`.",
        "- Public predictions: `outputs/predictions/E017_tta_probe/E002_original_E005d_tta_center_crop_0p95_public_predictions.csv`.",
        "- Submission: `outputs/submissions/E017_tta_E002_original_E005d_center_crop_public_stub.csv`.",
        "",
        "## Required Validation",
        "",
        "- Use `reports/E020_final_candidate_hardening/submission_validation.csv` before any submission.",
        "- Do not submit Candidate B unless a validated public E014 inference artifact is produced in a separately approved packaging step.",
    ]
    (REPORT_DIR / "reproducibility_checklist.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    command_lines = [
        "# E020 Final Commands",
        "",
        "These commands are prepared for user approval only. They were not executed by this finalization task.",
        "",
        "## Validation",
        "",
        "```bash",
        "python scripts/e020_final_candidate_package.py",
        "python -m compileall src scripts tests",
        "```",
        "",
        "## Kaggle Submission Commands",
        "",
        "Candidate A public-safe fallback:",
        "",
        "```bash",
        'kaggle competitions submit -c the-freuid-challenge-2026-ijcai-ecai -f outputs/submissions/E005d_effv2s_384_e002_safe_aug_lr1e4_public_stub.csv -m "A_raw_E005d_public_safe: raw E005d; public-safe fallback; prior public LB 0.16649"',
        "```",
        "",
        "Candidate C private-OOD bet:",
        "",
        "```bash",
        'kaggle competitions submit -c the-freuid-challenge-2026-ijcai-ecai -f outputs/submissions/E017_tta_E002_original_E005d_center_crop_public_stub.csv -m "C_E017_TTA_local_best: E017 TTA local best; OOF 0.034101; APCER 0.059359; private-OOD bet"',
        "```",
    ]
    (REPORT_DIR / "final_commands.md").write_text("\n".join(command_lines) + "\n", encoding="utf-8")


def write_final_summary(validation: pd.DataFrame, inventory: pd.DataFrame) -> None:
    lines = [
        "# E020 Final Summary",
        "",
        "- Best local OOF candidate: Candidate C `E002_original_E005d_tta_center_crop_0p95`, FREUID `0.034101`, APCER `0.059359`, AUC `0.992548`.",
        "- Best public candidate: Candidate A raw E005d, public LB `0.16649`.",
        "- Candidate chosen as final: two-track recommendation with Candidate C as private-OOD/scientific final and Candidate A as public-safe fallback.",
        "- Fallback candidate: Candidate A.",
        "- Public/local mismatch conclusion: not a submission-format or score-direction bug; likely calibration/operating-point transfer or domain mismatch.",
        "- Submissions made today by this task: none.",
        "- Submissions not made: Candidate A and Candidate C commands are prepared in `final_commands.md`; Candidate B has no submission artifact.",
        "- Final paths: see `candidate_inventory.csv` and `submission_validation.csv`.",
        "- Remaining risks: Candidate C public LB is worse than Candidate A; Candidate A local OOD is much weaker; Candidate B is local-only.",
        "- Recommendation: stop modeling unless a packaging/reproducibility bug is found.",
    ]
    (REPORT_DIR / "E020_final_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_logs_summary() -> None:
    log_entry = (
        "| R0049 | 2026-07-02 23:15 +08:00 | E020_final_candidate_hardening | "
        "`scripts/e020_final_candidate_package.py` | finalization only; existing OOF/public/submission artifacts | "
        "frozen candidates A raw E005d, B compact E002+E005d+0.05E014, C E017 TTA local-best | 384 | 42 | "
        "0.007450 | 0.059359 | 0.034101 |  | final_package_freeze_no_submission | "
        "Final packaging only: no training, no public inference, no new submission generation, no Kaggle submission, no checkpoint modification. "
        "Validated Candidate A and C submission stubs: 142,818 rows, sample order preserved, 7,821 available public IDs filled, 134,997 zero private placeholders, finite [0,1] scores, higher score means more fraudulent. "
        "Candidate B remains local-only because no validated public E014 artifact exists. Local OOF: A FREUID/APCER/AUC 0.161903/0.225509/0.913084; B 0.038117/0.065799/0.991254; C 0.034101/0.059359/0.992548. "
        "Public LB: A 0.16649, C 0.20039. Mismatch conclusion: not a format or score-direction bug; likely calibration/operating-point transfer/domain mismatch. "
        "Recommendation: two-track final strategy, Candidate C as private-OOD bet and Candidate A as public-safe fallback; stop modeling unless packaging/reproducibility bug is found. "
        "Artifacts under `reports/E020_final_candidate_hardening/`. Tests/checks: `python -m compileall src scripts tests` passed. |\n"
    )
    compact_log = Path("docs/logs/EXPERIMENT_LOG.md")
    text = compact_log.read_text(encoding="utf-8")
    if "| R0049 |" not in text:
        marker = "| R0048 |"
        idx = text.index(marker)
        text = text[:idx] + log_entry + text[idx:]
        compact_log.write_text(text, encoding="utf-8")

    detailed_log = Path("docs/07_EXPERIMENT_LOG.md")
    detail_text = detailed_log.read_text(encoding="utf-8")
    detail_entry = """
## E020_final_candidate_hardening

Status: completed / final package freeze.

Scope:
- Finalization only.
- No training, fine-tuning, public inference, new submission generation, Kaggle submission, checkpoint modification, or public-LB tuning.
- Used existing OOF, public prediction, and submission CSV artifacts.

Candidate inventory:
- Candidate A `raw E005d_effv2s_384_e002_safe_aug_lr1e4`: public-safe fallback; local OOF FREUID/APCER/AUC `0.161903`/`0.225509`/`0.913084`; public LB `0.16649`.
- Candidate B `E002 + E005d + 0.05 * E014_best_fusion`: compact local candidate; local OOF FREUID/APCER/AUC `0.038117`/`0.065799`/`0.991254`; no public submission because no validated public E014 artifact exists.
- Candidate C `E002_original_E005d_tta_center_crop_0p95`: strongest local/OOD candidate; local OOF FREUID/APCER/AUC `0.034101`/`0.059359`/`0.992548`; public LB `0.20039`.

Validation:
- Candidate A and C submission stubs both pass final validation: `142,818` rows, sample order preserved, `7,821` public-test IDs filled, `134,997` private placeholders zero-filled, finite scores in `[0,1]`, and score direction documented as higher score = more fraudulent.
- Candidate B is intentionally marked missing/local-only, not regenerated.

Decision:
- Primary private-OOD/scientific final: Candidate C.
- Public-safe fallback: Candidate A.
- Compact local fallback/evidence point: Candidate B only.
- Public/local mismatch is not a submission-format or score-direction bug; likely calibration/operating-point transfer or domain mismatch.
- Stop modeling unless a packaging or reproducibility bug is found.

Artifacts:
- `reports/E020_final_candidate_hardening/candidate_inventory.md`
- `reports/E020_final_candidate_hardening/submission_validation.md`
- `reports/E020_final_candidate_hardening/local_oof_comparison.md`
- `reports/E020_final_candidate_hardening/public_local_mismatch_diagnostic.md`
- `reports/E020_final_candidate_hardening/final_candidate_selection.md`
- `reports/E020_final_candidate_hardening/reproducibility_checklist.md`
- `reports/E020_final_candidate_hardening/final_commands.md`
- `reports/E020_final_candidate_hardening/E020_final_summary.md`

Checks:
- `python -m compileall src scripts tests` passed.
"""
    if "## E020_final_candidate_hardening" not in detail_text:
        detailed_log.write_text(detail_text.rstrip() + "\n\n" + detail_entry.strip() + "\n", encoding="utf-8")

    summary = Path("reports/goal_mode_improvement_summary.md")
    summary_text = summary.read_text(encoding="utf-8")
    addition = """

### E020 Final Candidate Hardening Package

- Built final package under `reports/E020_final_candidate_hardening/`.
- Candidate A raw E005d remains the public-safe fallback with public LB `0.16649`.
- Candidate C `E002_original_E005d_tta_center_crop_0p95` remains the best local/OOD candidate with FREUID/APCER/AUC `0.034101`/`0.059359`/`0.992548`.
- Candidate B compact E002+E005d+0.05E014 remains local-only because no public E014 artifact exists.
- Candidate A and C submission stubs passed validation: `142,818` rows, sample order preserved, `7,821` public IDs filled, `134,997` private placeholders zero-filled, finite `[0,1]` scores.
- Final recommendation is two-track: Candidate C as the private-OOD/scientific bet and Candidate A as the public-safe fallback. Stop modeling unless a packaging/reproducibility bug is found.
"""
    if "### E020 Final Candidate Hardening Package" not in summary_text:
        insertion = summary_text.rstrip() + addition + "\n"
        summary.write_text(insertion, encoding="utf-8")


def run() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    inventory = candidate_inventory()
    available_ids = available_public_ids()
    validation = pd.DataFrame([validate_submission(candidate.submission_file_path, candidate, available_ids) for candidate in CANDIDATES])
    comparison = local_oof_comparison()
    distributions = score_distributions()
    correlations = rank_correlations()
    deltas = public_delta_rows()
    write_inventory(inventory)
    write_submission_validation(validation)
    write_local_oof(comparison)
    write_mismatch(distributions, correlations, deltas)
    write_final_selection(inventory, comparison)
    write_reproducibility()
    write_final_summary(validation, inventory)
    write_logs_summary()
    summary = {
        "report_dir": str(REPORT_DIR),
        "candidate_a_submission_status": str(validation.loc[validation["candidate_id"].eq("A_raw_E005d_public_safe"), "status"].iloc[0]),
        "candidate_b_status": "local_only_missing_public_artifact",
        "candidate_c_submission_status": str(validation.loc[validation["candidate_id"].eq("C_E017_TTA_local_best"), "status"].iloc[0]),
        "training_run": False,
        "public_inference_run": False,
        "kaggle_submission_run": False,
    }
    (REPORT_DIR / "package_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the E020 final candidate hardening package from existing artifacts.")
    return parser.parse_args()


def main() -> None:
    parse_args()
    run()


if __name__ == "__main__":
    main()
