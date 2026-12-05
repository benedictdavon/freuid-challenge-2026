#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from freuid.anomaly.patchcore_fusion import error_overlap, load_preferred_anchor_scores
from scripts.e024b_fold1_diagnostic import load_scores, markdown_table, metric_bundle_fast
from scripts.e024c2_text_code_oof_squeeze import CODE_COL, TEXT_COL
from scripts.e024cd2_memory_quality_probe import load_existing_e024c_frame
from scripts.e024f_fraud_prototype_text_code_patchcore import EXPERIMENT_LABEL as E024F_LABEL


EXPERIMENT_LABEL = "E025A_genuine_tail_normalized_selective_rescue"
E024B_LABEL = "E024B_generalized_patchcore_e005d_features"
REPORT_LABEL = "E025_genuine_tail_rescue"
FRAUDPROTO_COLUMN = "text_code_fraudproto_max_raw_component"
FRAUDPROTO_VARIANT = "top1000"

WEIGHTS = (0.02, 0.04, 0.06, 0.08)
DELTAS = (0.00, 0.02, 0.05)
BASE_LOWER_BOUNDS = (0.90, 0.95, 0.97)
AUX_THRESHOLDS = (0.98, 0.99, 0.995)
BASE_UPPER_BOUND = 0.995
MIN_GATE_SHARE = 0.01
MAX_GATE_SHARE = 0.10
MAX_NEW_FNS_ALL = 4


def genuine_percentile(values: np.ndarray, genuine_calibration: np.ndarray) -> np.ndarray:
    """Return the empirical genuine percentile defined by the E025A proposal."""
    values = np.asarray(values, dtype=float)
    calibration = np.sort(np.asarray(genuine_calibration, dtype=float))
    if not np.isfinite(values).all() or not np.isfinite(calibration).all():
        raise ValueError("Genuine-tail normalization requires finite values.")
    if len(calibration) == 0:
        raise ValueError("Genuine-tail normalization requires at least one genuine calibration score.")
    counts = np.searchsorted(calibration, values, side="right")
    return (1.0 + counts.astype(float)) / float(len(calibration) + 1)


def attach_cross_fitted_genuine_percentiles(frame: pd.DataFrame, score_columns: tuple[str, ...]) -> pd.DataFrame:
    """Calibrate each fold against genuine OOF rows from the other folds only."""
    output = frame.copy()
    folds = sorted(int(value) for value in output["fold"].unique())
    for score_column in score_columns:
        values = output[score_column].to_numpy(dtype=float)
        percentile = np.empty(len(output), dtype=float)
        for fold in folds:
            target_mask = output["fold"].astype(int).eq(fold).to_numpy()
            calibration_mask = (~target_mask) & output["label"].astype(int).eq(0).to_numpy()
            percentile[target_mask] = genuine_percentile(values[target_mask], values[calibration_mask])
        output[f"q_{score_column}"] = percentile
    return output


def attach_calibration_percentiles(
    target: pd.DataFrame,
    calibration: pd.DataFrame,
    score_columns: tuple[str, ...],
) -> pd.DataFrame:
    """Attach percentiles to a held-out fold using genuine rows from its outer train split."""
    output = target.copy()
    genuine = calibration.loc[calibration["label"].astype(int).eq(0)]
    for score_column in score_columns:
        output[f"q_{score_column}"] = genuine_percentile(
            output[score_column].to_numpy(dtype=float),
            genuine[score_column].to_numpy(dtype=float),
        )
    return output


def score_columns(frame: pd.DataFrame) -> tuple[str, ...]:
    columns = ["e005d_score", "e024c_score", "e024c_max_raw", "e024c2_mean_raw"]
    if "fraudproto_top1000_raw" in frame.columns:
        columns.append("fraudproto_top1000_raw")
    return tuple(columns)


def load_frame(
    *,
    e024b_prediction_dir: Path,
    e024f_prediction_dir: Path,
    folds: tuple[int, ...],
) -> pd.DataFrame:
    e005d, _ = load_preferred_anchor_scores(folds, prefer_e017=False)
    e005d = e005d[["id", "fold", "label", "anchor_score"]].rename(columns={"anchor_score": "e005d_score"})
    e017, _ = load_preferred_anchor_scores(folds, prefer_e017=True)
    e017 = e017[["id", "fold", "label", "anchor_score"]].rename(columns={"anchor_score": "e017_score"})
    category_scores = load_scores(e024b_prediction_dir, folds)[["id", "fold", "label", TEXT_COL, CODE_COL]]
    e024c = load_existing_e024c_frame(e024b_prediction_dir, folds, e017.rename(columns={"e017_score": "anchor_score"}))
    e024c = e024c[["id", "fold", "label", "candidate_score"]].rename(columns={"candidate_score": "e024c_score"})

    frame = e005d.merge(e017, on=["id", "fold", "label"], how="inner", validate="one_to_one")
    frame = frame.merge(category_scores, on=["id", "fold", "label"], how="inner", validate="one_to_one")
    frame = frame.merge(e024c, on=["id", "fold", "label"], how="inner", validate="one_to_one")
    if len(frame) != len(e005d):
        raise ValueError(f"E025A frame lost rows while merging OOF inputs: e005d={len(e005d)} merged={len(frame)}")
    frame["e024c_max_raw"] = np.maximum(frame[TEXT_COL].to_numpy(dtype=float), frame[CODE_COL].to_numpy(dtype=float))
    frame["e024c2_mean_raw"] = 0.5 * frame[TEXT_COL].to_numpy(dtype=float) + 0.5 * frame[CODE_COL].to_numpy(dtype=float)

    fraud_parts = []
    for fold in folds:
        path = e024f_prediction_dir / FRAUDPROTO_VARIANT / f"fold{fold}_fraudproto_text_code_scores.csv"
        if path.exists():
            fraud_parts.append(pd.read_csv(path, dtype={"id": str})[["id", "fold", "label", FRAUDPROTO_COLUMN]])
    if len(fraud_parts) == len(folds):
        fraud = pd.concat(fraud_parts, ignore_index=True).rename(columns={FRAUDPROTO_COLUMN: "fraudproto_top1000_raw"})
        frame = frame.merge(fraud, on=["id", "fold", "label"], how="inner", validate="one_to_one")
        if len(frame) != len(e005d):
            raise ValueError("E025A fraud-prototype merge lost OOF rows.")

    frame = frame.sort_values(["fold", "id"]).reset_index(drop=True)
    for column in score_columns(frame):
        if not np.isfinite(frame[column].to_numpy(dtype=float)).all():
            raise ValueError(f"E025A source column is non-finite: {column}")
    return frame


def _token(value: float) -> str:
    return f"{float(value):.3f}".replace(".", "p").rstrip("0").rstrip("p")


def _rescue_spec(
    *,
    family: str,
    base_component: str,
    auxiliary_component: str,
    gate_mode: str,
    weight: float,
    delta: float,
    base_lower: float,
    aux_threshold: float,
) -> dict[str, Any]:
    return {
        "method": (
            f"{family}_{base_component}_by_{auxiliary_component}_{gate_mode}"
            f"_w{_token(weight)}_d{_token(delta)}_base{_token(base_lower)}_aux{_token(aux_threshold)}"
        ),
        "family": family,
        "base_component": base_component,
        "auxiliary_component": auxiliary_component,
        "gate_mode": gate_mode,
        "weight": float(weight),
        "delta": float(delta),
        "base_lower": float(base_lower),
        "base_upper": float(BASE_UPPER_BOUND),
        "aux_threshold": float(aux_threshold),
        "selectable": True,
    }


def candidate_grid(available_columns: tuple[str, ...]) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = [
        {
            "method": "e005d_raw_baseline",
            "family": "baseline",
            "base_component": "e005d_score",
            "auxiliary_component": "",
            "gate_mode": "none",
            "weight": 0.0,
            "delta": 0.0,
            "base_lower": np.nan,
            "base_upper": np.nan,
            "aux_threshold": np.nan,
            "selectable": True,
        },
        {
            "method": "e024c_raw_baseline",
            "family": "baseline",
            "base_component": "e024c_score",
            "auxiliary_component": "",
            "gate_mode": "none",
            "weight": 0.0,
            "delta": 0.0,
            "base_lower": np.nan,
            "base_upper": np.nan,
            "aux_threshold": np.nan,
            "selectable": True,
        },
        {
            "method": "e005d_genuine_tail_percentile_control",
            "family": "percentile_control",
            "base_component": "e005d_score",
            "auxiliary_component": "",
            "gate_mode": "none",
            "weight": 0.0,
            "delta": 0.0,
            "base_lower": np.nan,
            "base_upper": np.nan,
            "aux_threshold": np.nan,
            "selectable": False,
        },
        {
            "method": "e024c_genuine_tail_percentile_control",
            "family": "percentile_control",
            "base_component": "e024c_score",
            "auxiliary_component": "",
            "gate_mode": "none",
            "weight": 0.0,
            "delta": 0.0,
            "base_lower": np.nan,
            "base_upper": np.nan,
            "aux_threshold": np.nan,
            "selectable": False,
        },
    ]
    families: list[tuple[str, str, str, tuple[str, ...]]] = [
        ("public_safe", "e005d_score", "e024c_max_raw", ("max_aux",)),
        ("public_safe_e024c2", "e005d_score", "e024c2_mean_raw", ("max_aux", "both_text_code")),
        ("local_aggressive_e024c2_tail_interpolation", "e024c_score", "e024c2_mean_raw", ("max_aux", "both_text_code")),
    ]
    if "fraudproto_top1000_raw" in available_columns:
        families.append(("local_aggressive_fraudproto", "e024c_score", "fraudproto_top1000_raw", ("max_aux",)))
    for family, base, auxiliary, modes in families:
        for gate_mode in modes:
            for weight in WEIGHTS:
                for delta in DELTAS:
                    for base_lower in BASE_LOWER_BOUNDS:
                        for aux_threshold in AUX_THRESHOLDS:
                            candidates.append(
                                _rescue_spec(
                                    family=family,
                                    base_component=base,
                                    auxiliary_component=auxiliary,
                                    gate_mode=gate_mode,
                                    weight=weight,
                                    delta=delta,
                                    base_lower=base_lower,
                                    aux_threshold=aux_threshold,
                                )
                            )
    return candidates


def candidate_score(frame: pd.DataFrame, spec: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    base_component = str(spec["base_component"])
    if str(spec["family"]) == "baseline":
        return frame[base_component].to_numpy(dtype=float), np.zeros(len(frame), dtype=bool)
    base = frame[f"q_{base_component}"].to_numpy(dtype=float)
    if str(spec["family"]) == "percentile_control":
        return base, np.zeros(len(frame), dtype=bool)
    auxiliary = frame[f"q_{spec['auxiliary_component']}"].to_numpy(dtype=float)
    mask = (
        (base >= float(spec["base_lower"]))
        & (base <= float(spec["base_upper"]))
        & (auxiliary >= float(spec["aux_threshold"]))
    )
    if str(spec["gate_mode"]) == "both_text_code":
        mask &= (
            frame["q_e024c_max_raw"].to_numpy(dtype=float) >= float(spec["aux_threshold"])
        ) & (
            frame["q_e024c2_mean_raw"].to_numpy(dtype=float) >= float(spec["aux_threshold"])
        )
        # The separate text/code percentiles are attached by prepare_percentiles.
        mask &= (
            frame["q_text_like_raw"].to_numpy(dtype=float) >= float(spec["aux_threshold"])
        ) & (
            frame["q_code_like_raw"].to_numpy(dtype=float) >= float(spec["aux_threshold"])
        )
    correction = float(spec["weight"]) * np.maximum(auxiliary - base - float(spec["delta"]), 0.0)
    return base + np.where(mask, correction, 0.0), mask


def prepare_percentiles(frame: pd.DataFrame, *, cross_fitted: bool, calibration: pd.DataFrame | None = None) -> pd.DataFrame:
    work = frame.copy()
    work["text_like_raw"] = work[TEXT_COL].to_numpy(dtype=float)
    work["code_like_raw"] = work[CODE_COL].to_numpy(dtype=float)
    columns = (*score_columns(work), "text_like_raw", "code_like_raw")
    if cross_fitted:
        return attach_cross_fitted_genuine_percentiles(work, columns)
    if calibration is None:
        raise ValueError("Outer-heldout E025A scoring requires an explicit train calibration frame.")
    calibration_work = calibration.copy()
    calibration_work["text_like_raw"] = calibration_work[TEXT_COL].to_numpy(dtype=float)
    calibration_work["code_like_raw"] = calibration_work[CODE_COL].to_numpy(dtype=float)
    return attach_calibration_percentiles(work, calibration_work, columns)


def _usage(mask: np.ndarray) -> dict[str, Any]:
    share = float(np.mean(mask)) if len(mask) else 0.0
    return {
        "gate_rows": int(mask.sum()),
        "gate_share": share,
        "gate_usage_target_ok": bool(MIN_GATE_SHARE <= share <= MAX_GATE_SHARE),
    }


def evaluate_fixed(frame: pd.DataFrame, candidates: list[dict[str, Any]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    prepared = prepare_percentiles(frame, cross_fitted=True)
    rows: list[dict[str, Any]] = []
    overlap_rows: list[dict[str, Any]] = []
    labels_all = prepared["label"].to_numpy(dtype=int)
    e024c_all = prepared["e024c_score"].to_numpy(dtype=float)
    e024c_metrics = metric_bundle_fast(labels_all, e024c_all)
    for spec in candidates:
        scores, mask = candidate_score(prepared, spec)
        metrics = metric_bundle_fast(labels_all, scores)
        rows.append(
            {
                "fold": "all",
                **spec,
                **metrics,
                **_usage(mask),
                "freuid_delta_vs_e024c": float(e024c_metrics["freuid_error_score"]) - float(metrics["freuid_error_score"]),
                "apcer_delta_vs_e024c": float(metrics["apcer_at_1pct_bpcer"]) - float(e024c_metrics["apcer_at_1pct_bpcer"]),
            }
        )
        overlap_rows.append({"fold": "all", **spec, **error_overlap(labels_all, e024c_all, scores), **_usage(mask)})
    return pd.DataFrame(rows), pd.DataFrame(overlap_rows)


def nested_select(frame: pd.DataFrame, candidates: list[dict[str, Any]]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    nested_scores = np.empty(len(frame), dtype=float)
    selection_rows: list[dict[str, Any]] = []
    for heldout in sorted(int(value) for value in frame["fold"].unique()):
        train_raw = frame.loc[frame["fold"].astype(int).ne(heldout)].copy()
        heldout_raw = frame.loc[frame["fold"].astype(int).eq(heldout)].copy()
        train = prepare_percentiles(train_raw, cross_fitted=True)
        heldout_frame = prepare_percentiles(heldout_raw, cross_fitted=False, calibration=train_raw)
        train_rows = []
        for spec in candidates:
            scores, mask = candidate_score(train, spec)
            train_rows.append({**spec, **metric_bundle_fast(train["label"].to_numpy(dtype=int), scores), **_usage(mask)})
        train_metrics = pd.DataFrame(train_rows)
        allowed = train_metrics.loc[
            train_metrics["selectable"].astype(bool)
            & (
                train_metrics["family"].eq("baseline")
                | train_metrics["gate_usage_target_ok"].astype(bool)
            )
        ]
        if allowed.empty:
            raise ValueError("E025A nested selection has no allowed baseline or 1-10% gate candidate.")
        best = allowed.sort_values(["freuid_error_score", "apcer_at_1pct_bpcer", "audet", "method"]).iloc[0]
        selected = {key: best[key] for key in candidates[0].keys()}
        selected["weight"] = float(selected["weight"])
        selected["delta"] = float(selected["delta"])
        selected["base_lower"] = float(selected["base_lower"]) if pd.notna(selected["base_lower"]) else np.nan
        selected["base_upper"] = float(selected["base_upper"]) if pd.notna(selected["base_upper"]) else np.nan
        selected["aux_threshold"] = float(selected["aux_threshold"]) if pd.notna(selected["aux_threshold"]) else np.nan
        scores, mask = candidate_score(heldout_frame, selected)
        heldout_positions = np.flatnonzero(frame["fold"].astype(int).eq(heldout).to_numpy())
        nested_scores[heldout_positions] = scores
        labels = heldout_frame["label"].to_numpy(dtype=int)
        baseline = heldout_frame["e024c_score"].to_numpy(dtype=float)
        metrics = metric_bundle_fast(labels, scores)
        baseline_metrics = metric_bundle_fast(labels, baseline)
        selection_rows.append(
            {
                "heldout_fold": heldout,
                "selected_method": str(selected["method"]),
                "selected_family": str(selected["family"]),
                "selected_base": str(selected["base_component"]),
                "selected_auxiliary": str(selected["auxiliary_component"]),
                "selected_gate_mode": str(selected["gate_mode"]),
                "selected_weight": float(selected["weight"]),
                "selected_delta": float(selected["delta"]),
                "selected_base_lower": selected["base_lower"],
                "selected_aux_threshold": selected["aux_threshold"],
                "train_freuid": float(best["freuid_error_score"]),
                "train_gate_share": float(best["gate_share"]),
                "heldout_freuid": float(metrics["freuid_error_score"]),
                "heldout_audet": float(metrics["audet"]),
                "heldout_apcer": float(metrics["apcer_at_1pct_bpcer"]),
                "heldout_auc": float(metrics["auc_secondary"]),
                "e024c_freuid": float(baseline_metrics["freuid_error_score"]),
                "e024c_apcer": float(baseline_metrics["apcer_at_1pct_bpcer"]),
                "freuid_delta_vs_e024c": float(baseline_metrics["freuid_error_score"]) - float(metrics["freuid_error_score"]),
                "apcer_delta_vs_e024c": float(metrics["apcer_at_1pct_bpcer"]) - float(baseline_metrics["apcer_at_1pct_bpcer"]),
                **_usage(mask),
                **error_overlap(labels, baseline, scores),
            }
        )
    nested = frame[["id", "fold", "label", "e005d_score", "e024c_score"]].assign(e025a_nested_score=nested_scores)
    labels = nested["label"].to_numpy(dtype=int)
    baseline = nested["e024c_score"].to_numpy(dtype=float)
    metrics = metric_bundle_fast(labels, nested_scores)
    baseline_metrics = metric_bundle_fast(labels, baseline)
    summary = pd.DataFrame(
        [
            {
                "method": "nested_selected_e025a_genuine_tail_rescue",
                **metrics,
                "e024c_freuid": float(baseline_metrics["freuid_error_score"]),
                "e024c_apcer": float(baseline_metrics["apcer_at_1pct_bpcer"]),
                "freuid_delta_vs_e024c": float(baseline_metrics["freuid_error_score"]) - float(metrics["freuid_error_score"]),
                "apcer_delta_vs_e024c": float(metrics["apcer_at_1pct_bpcer"]) - float(baseline_metrics["apcer_at_1pct_bpcer"]),
                **error_overlap(labels, baseline, nested_scores),
            }
        ]
    )
    return pd.DataFrame(selection_rows), summary, nested


def decision_payload(fixed: pd.DataFrame, selection: pd.DataFrame, summary: pd.DataFrame, runtime_seconds: float) -> dict[str, Any]:
    nested = summary.iloc[0]
    fixed_pool = fixed.loc[
        fixed["fold"].astype(str).eq("all")
        & fixed["selectable"].astype(bool)
        & ~fixed["family"].eq("baseline")
    ].sort_values(["freuid_error_score", "apcer_at_1pct_bpcer", "audet", "method"])
    target_pool = fixed_pool.loc[fixed_pool["gate_usage_target_ok"].astype(bool)]
    best_fixed = (target_pool if not target_pool.empty else fixed_pool).iloc[0]
    fixed_target_available = not target_pool.empty
    checks = {
        "nested_oof_beats_e024c": bool(float(nested["freuid_error_score"]) < float(nested["e024c_freuid"])),
        "nested_apcer_not_worse_than_e024c": bool(float(nested["apcer_at_1pct_bpcer"]) <= float(nested["e024c_apcer"]) + 1e-12),
        "no_heldout_fold_apcer_worse_than_e024c": bool((selection["apcer_delta_vs_e024c"].astype(float) <= 1e-12).all()),
        "nested_new_false_negatives_vs_e024c_low": bool(int(nested["new_false_negatives_vs_anchor"]) <= MAX_NEW_FNS_ALL),
        "at_least_one_fixed_rescue_within_gate_target": bool(fixed_target_available),
        "selected_nonbaseline_gates_within_target": bool(
            selection.loc[~selection["selected_family"].eq("baseline"), "gate_usage_target_ok"].astype(bool).all()
        ),
    }
    promoted = bool(all(checks.values()))
    return {
        "decision": "promote_nested_oof_candidate" if promoted else "reject_nested_safety_gate",
        "checks": checks,
        "gate_target": {"min_share": MIN_GATE_SHARE, "max_share": MAX_GATE_SHARE},
        "best_fixed_method": str(best_fixed["method"]),
        "best_fixed_freuid": float(best_fixed["freuid_error_score"]),
        "best_fixed_apcer": float(best_fixed["apcer_at_1pct_bpcer"]),
        "best_fixed_gate_share": float(best_fixed["gate_share"]),
        "best_fixed_within_gate_target": bool(fixed_target_available),
        "nested_freuid": float(nested["freuid_error_score"]),
        "nested_apcer": float(nested["apcer_at_1pct_bpcer"]),
        "nested_delta_vs_e024c": float(nested["freuid_delta_vs_e024c"]),
        "nested_new_false_negatives_vs_e024c": int(nested["new_false_negatives_vs_anchor"]),
        "runtime_seconds": float(runtime_seconds),
        "next_action": (
            "Run public-transfer sanity for the selected public-safe policy before any submission."
            if promoted
            else "Keep E024C as the public baseline; do not generate E025A public inference."
        ),
    }


def write_report(report_path: Path, fixed: pd.DataFrame, selection: pd.DataFrame, summary: pd.DataFrame, decision: dict[str, Any]) -> None:
    fixed_all = fixed.loc[fixed["fold"].astype(str).eq("all")].sort_values(
        ["gate_usage_target_ok", "freuid_error_score", "apcer_at_1pct_bpcer", "method"], ascending=[False, True, True, True]
    )
    lines = [
        "# E025A Genuine-Tail-Normalized Selective Rescue",
        "",
        "Scope: OOF-only reuse of E005d/E017 anchors, E024B text/code scores, E024C, and optional existing E024F top1000 fraud-prototype scores. No training, feature extraction, public inference, submission generation, or public-LB tuning was run.",
        "",
        "Each target fold is normalized against genuine samples from the other folds. In nested selection, inner-train rows are cross-fitted again and the held-out fold is calibrated only from its outer-train genuine rows.",
        "",
        f"- decision: `{decision['decision']}`",
        f"- fixed best {'within' if decision['best_fixed_within_gate_target'] else 'outside'} the 1-10% gate target: `{decision['best_fixed_method']}` FREUID/APCER `{decision['best_fixed_freuid']:.9f}`/`{decision['best_fixed_apcer']:.9f}`, gate share `{decision['best_fixed_gate_share']:.3%}`",
        f"- nested FREUID/APCER: `{decision['nested_freuid']:.9f}`/`{decision['nested_apcer']:.9f}`",
        f"- nested delta vs E024C: `{decision['nested_delta_vs_e024c']:.9f}`; new FNs vs E024C: `{decision['nested_new_false_negatives_vs_e024c']}`",
        f"- next action: {decision['next_action']}",
        "",
        "## Decision Checks",
        "",
        markdown_table(pd.DataFrame([decision["checks"]])),
        "",
        "## Nested Held-Out Selection",
        "",
        markdown_table(selection),
        "",
        "## Nested Summary",
        "",
        markdown_table(summary),
        "",
        "## Top Fixed Candidates",
        "",
        markdown_table(
            fixed_all.head(25)[
                [
                    "method", "family", "gate_mode", "weight", "delta", "base_lower", "aux_threshold",
                    "gate_share", "gate_usage_target_ok", "freuid_error_score", "apcer_at_1pct_bpcer",
                    "freuid_delta_vs_e024c",
                ]
            ]
        ),
    ]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate E025A genuine-tail-normalized selective rescue on OOF scores only.")
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--e024b-prediction-dir", type=Path, default=Path("outputs/predictions") / E024B_LABEL)
    parser.add_argument("--e024f-prediction-dir", type=Path, default=Path("outputs/predictions") / E024F_LABEL)
    parser.add_argument("--report-dir", type=Path, default=Path("reports") / REPORT_LABEL)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    started = time.time()
    args = parse_args(argv)
    folds = tuple(int(value) for value in args.folds)
    frame = load_frame(e024b_prediction_dir=args.e024b_prediction_dir, e024f_prediction_dir=args.e024f_prediction_dir, folds=folds)
    candidates = candidate_grid(score_columns(frame))
    fixed, overlap = evaluate_fixed(frame, candidates)
    selection, summary, nested = nested_select(frame, candidates)
    decision = decision_payload(fixed, selection, summary, time.time() - started)

    args.report_dir.mkdir(parents=True, exist_ok=True)
    fixed.to_csv(args.report_dir / "e025a_fixed_candidate_metrics.csv", index=False)
    overlap.to_csv(args.report_dir / "e025a_fixed_candidate_overlap_vs_e024c.csv", index=False)
    selection.to_csv(args.report_dir / "e025a_nested_selection.csv", index=False)
    summary.to_csv(args.report_dir / "e025a_nested_summary.csv", index=False)
    nested.to_csv(args.report_dir / "e025a_nested_oof_scores.csv", index=False)
    (args.report_dir / "e025a_decision.json").write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    write_report(args.report_dir / "e025a_genuine_tail_selective_rescue.md", fixed, selection, summary, decision)
    print(json.dumps({**decision, "report_dir": str(args.report_dir), "candidates": len(candidates)}, indent=2))


if __name__ == "__main__":
    main()
