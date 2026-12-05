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
from scripts.e024b_fold1_diagnostic import markdown_table, metric_bundle_fast
from scripts.e024cd2_memory_quality_probe import load_existing_e024c_frame
from scripts.e024f_fraud_prototype_text_code_patchcore import (
    E024B_LABEL,
    E024C_BASELINE_APCER,
    E024C_BASELINE_FREUID,
    EXPERIMENT_LABEL as E024F_LABEL,
    PrototypeSpec,
    build_model_frame,
    prototype_specs,
    score_path,
)


EXPERIMENT_LABEL = "E024F2_fold_safe_fraudproto_gating"
GOAL_REPORT_LABEL = "E024_patchcore_overnight_goal"
ANCHOR_WEIGHTS = (0.03, 0.05, 0.07)
GATE_THRESHOLDS = (0.50, 0.70)
BLEND_E024C_SHARES = (0.75, 0.50)
CAP_VALUES = (0.005, 0.010, 0.020, 0.030)
MAX_NEW_FNS_ALL = 4
MAX_NEW_FNS_PROTECTED_FOLD = 4


def load_score_frames(prediction_dir: Path, specs: list[PrototypeSpec], folds: tuple[int, ...]) -> dict[str, pd.DataFrame]:
    frames: dict[str, pd.DataFrame] = {}
    for spec in specs:
        parts = []
        for fold in folds:
            path = score_path(prediction_dir, spec.name, fold)
            if not path.exists():
                raise FileNotFoundError(f"Missing existing E024F score file: {path}")
            parts.append(pd.read_csv(path, dtype={"id": str}))
        frame = pd.concat(parts, ignore_index=True)
        required = {"id", "fold", "label", "text_code_fraudproto_max_raw_component"}
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"E024F score frame {spec.name} missing columns: {sorted(missing)}")
        if not np.isfinite(frame["text_code_fraudproto_max_raw_component"].to_numpy(dtype=float)).all():
            raise ValueError(f"E024F score frame {spec.name} has non-finite text/code components.")
        frames[spec.name] = frame
    return frames


def build_e024f2_frame(
    *,
    anchor: pd.DataFrame,
    e024c_frame: pd.DataFrame,
    score_frames: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    frame = build_model_frame(anchor=anchor, e024c_frame=e024c_frame, score_frames=score_frames)
    e024c_rank = e024c_frame[["id", "fold", "label", "text_code_max_fold_rank"]].rename(
        columns={"text_code_max_fold_rank": "e024c_text_code_fold_rank"}
    )
    frame = frame.merge(e024c_rank, on=["id", "fold", "label"], how="inner", validate="one_to_one")
    if len(frame) != len(anchor):
        raise ValueError(f"E024F2 frame lost rows while merging E024C rank: anchor={len(anchor)} merged={len(frame)}")
    return frame.sort_values(["fold", "id"]).reset_index(drop=True)


def _format_float_token(value: float) -> str:
    return f"{float(value):.3f}".replace(".", "p").rstrip("0").rstrip("p")


def candidate_grid(specs: list[PrototypeSpec]) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = [
        {
            "method": "e024c_baseline",
            "prototype_variant": "e024c",
            "max_patches_per_category": 0,
            "anchor_weight": 0.0,
            "strategy": "e024c_baseline",
            "gate_threshold": np.nan,
            "blend_e024c_share": np.nan,
            "cap_value": np.nan,
        }
    ]
    for spec in specs:
        for weight in ANCHOR_WEIGHTS:
            prefix = f"fraudproto_{spec.name}_w{_format_float_token(weight)}"
            candidates.append(
                {
                    "method": f"{prefix}_plain_e024f",
                    "prototype_variant": spec.name,
                    "max_patches_per_category": int(spec.max_patches_per_category),
                    "anchor_weight": float(weight),
                    "strategy": "plain_e024f",
                    "gate_threshold": np.nan,
                    "blend_e024c_share": np.nan,
                    "cap_value": np.nan,
                }
            )
            for threshold in GATE_THRESHOLDS:
                candidates.append(
                    {
                        "method": f"{prefix}_gate_e024c_rank_ge_{_format_float_token(threshold)}",
                        "prototype_variant": spec.name,
                        "max_patches_per_category": int(spec.max_patches_per_category),
                        "anchor_weight": float(weight),
                        "strategy": "gate_e024c_rank",
                        "gate_threshold": float(threshold),
                        "blend_e024c_share": np.nan,
                        "cap_value": np.nan,
                    }
                )
            for e024c_share in BLEND_E024C_SHARES:
                e024f_share = 1.0 - float(e024c_share)
                candidates.append(
                    {
                        "method": f"{prefix}_blend_e024c{_format_float_token(e024c_share)}_e024f{_format_float_token(e024f_share)}",
                        "prototype_variant": spec.name,
                        "max_patches_per_category": int(spec.max_patches_per_category),
                        "anchor_weight": float(weight),
                        "strategy": "blend_e024c_e024f",
                        "gate_threshold": np.nan,
                        "blend_e024c_share": float(e024c_share),
                        "cap_value": np.nan,
                    }
                )
            candidates.extend(
                [
                    {
                        "method": f"{prefix}_agree_anchor_direction",
                        "prototype_variant": spec.name,
                        "max_patches_per_category": int(spec.max_patches_per_category),
                        "anchor_weight": float(weight),
                        "strategy": "agree_anchor_direction",
                        "gate_threshold": np.nan,
                        "blend_e024c_share": np.nan,
                        "cap_value": np.nan,
                    },
                    {
                        "method": f"{prefix}_agree_rank_side",
                        "prototype_variant": spec.name,
                        "max_patches_per_category": int(spec.max_patches_per_category),
                        "anchor_weight": float(weight),
                        "strategy": "agree_rank_side",
                        "gate_threshold": np.nan,
                        "blend_e024c_share": np.nan,
                        "cap_value": np.nan,
                    },
                ]
            )
            for cap in CAP_VALUES:
                candidates.append(
                    {
                        "method": f"{prefix}_cap_delta_{_format_float_token(cap)}",
                        "prototype_variant": spec.name,
                        "max_patches_per_category": int(spec.max_patches_per_category),
                        "anchor_weight": float(weight),
                        "strategy": "cap_delta_vs_e024c",
                        "gate_threshold": np.nan,
                        "blend_e024c_share": np.nan,
                        "cap_value": float(cap),
                    }
                )
    return candidates


def e024f_score(frame: pd.DataFrame, spec: dict[str, Any]) -> np.ndarray:
    variant = str(spec["prototype_variant"])
    rank_col = f"{variant}_text_code_fold_rank"
    if rank_col not in frame.columns:
        raise ValueError(f"Missing E024F rank column: {rank_col}")
    anchor = frame["anchor_score"].to_numpy(dtype=float)
    rank = frame[rank_col].to_numpy(dtype=float)
    weight = float(spec["anchor_weight"])
    return (1.0 - weight) * anchor + weight * rank


def candidate_score(frame: pd.DataFrame, spec: dict[str, Any]) -> np.ndarray:
    e024c = frame["e024c_score"].to_numpy(dtype=float)
    strategy = str(spec["strategy"])
    if strategy == "e024c_baseline":
        return e024c

    e024f = e024f_score(frame, spec)
    if strategy == "plain_e024f":
        return e024f
    if strategy == "gate_e024c_rank":
        threshold = float(spec["gate_threshold"])
        e024c_rank = frame["e024c_text_code_fold_rank"].to_numpy(dtype=float)
        return np.where(e024c_rank >= threshold, e024f, e024c)
    if strategy == "blend_e024c_e024f":
        e024c_share = float(spec["blend_e024c_share"])
        return e024c_share * e024c + (1.0 - e024c_share) * e024f
    if strategy == "agree_anchor_direction":
        anchor = frame["anchor_score"].to_numpy(dtype=float)
        e024c_rank = frame["e024c_text_code_fold_rank"].to_numpy(dtype=float)
        e024f_rank = frame[f"{spec['prototype_variant']}_text_code_fold_rank"].to_numpy(dtype=float)
        mask = (e024c_rank - anchor) * (e024f_rank - anchor) >= 0.0
        return np.where(mask, e024f, e024c)
    if strategy == "agree_rank_side":
        e024c_rank = frame["e024c_text_code_fold_rank"].to_numpy(dtype=float)
        e024f_rank = frame[f"{spec['prototype_variant']}_text_code_fold_rank"].to_numpy(dtype=float)
        mask = (e024c_rank >= 0.5) == (e024f_rank >= 0.5)
        return np.where(mask, e024f, e024c)
    if strategy == "cap_delta_vs_e024c":
        cap = float(spec["cap_value"])
        return e024c + np.clip(e024f - e024c, -cap, cap)
    raise ValueError(f"Unknown E024F2 strategy: {strategy}")


def overlap_vs_e024c(labels: np.ndarray, e024c_scores: np.ndarray, candidate_scores: np.ndarray) -> dict[str, int]:
    overlap = error_overlap(labels, e024c_scores, candidate_scores)
    return {
        "e024c_false_negatives": int(overlap["anchor_false_negatives"]),
        "method_false_negatives": int(overlap["method_false_negatives"]),
        "recovered_e024c_false_negatives": int(overlap["recovered_anchor_false_negatives"]),
        "new_false_negatives_vs_e024c": int(overlap["new_false_negatives_vs_anchor"]),
        "false_negative_overlap": int(overlap["false_negative_overlap"]),
        "e024c_false_positives": int(overlap["anchor_false_positives"]),
        "method_false_positives": int(overlap["method_false_positives"]),
        "new_false_positives_vs_e024c": int(overlap["new_false_positives_vs_anchor"]),
        "recovered_e024c_false_positives": int(overlap["recovered_anchor_false_positives"]),
    }


def table(frame: pd.DataFrame, columns: list[str] | None = None, max_rows: int = 30) -> str:
    selected = frame
    if columns is not None:
        selected = selected[[column for column in columns if column in selected.columns]]
    return markdown_table(selected, max_rows=max_rows)


def evaluate_fixed(frame: pd.DataFrame, candidates: list[dict[str, Any]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    metric_rows: list[dict[str, Any]] = []
    overlap_rows: list[dict[str, Any]] = []
    labels_all = frame["label"].to_numpy(dtype=int)
    e024c_all = frame["e024c_score"].to_numpy(dtype=float)
    e024c_metrics_all = metric_bundle_fast(labels_all, e024c_all)
    for spec in candidates:
        scores = candidate_score(frame, spec)
        metrics = metric_bundle_fast(labels_all, scores)
        metric_rows.append(
            {
                "fold": "all",
                **spec,
                **metrics,
                "freuid_delta_vs_e024c": float(e024c_metrics_all["freuid_error_score"]) - float(metrics["freuid_error_score"]),
                "apcer_delta_vs_e024c": float(metrics["apcer_at_1pct_bpcer"]) - float(e024c_metrics_all["apcer_at_1pct_bpcer"]),
            }
        )
        overlap_rows.append({"fold": "all", **spec, **overlap_vs_e024c(labels_all, e024c_all, scores)})
        for fold, group in frame.groupby("fold", sort=True):
            positions = frame.index.get_indexer(group.index)
            labels = group["label"].to_numpy(dtype=int)
            fold_scores = scores[positions]
            e024c_scores = group["e024c_score"].to_numpy(dtype=float)
            fold_metrics = metric_bundle_fast(labels, fold_scores)
            e024c_metrics = metric_bundle_fast(labels, e024c_scores)
            metric_rows.append(
                {
                    "fold": int(fold),
                    **spec,
                    **fold_metrics,
                    "freuid_delta_vs_e024c": float(e024c_metrics["freuid_error_score"]) - float(fold_metrics["freuid_error_score"]),
                    "apcer_delta_vs_e024c": float(fold_metrics["apcer_at_1pct_bpcer"]) - float(e024c_metrics["apcer_at_1pct_bpcer"]),
                }
            )
            overlap_rows.append({"fold": int(fold), **spec, **overlap_vs_e024c(labels, e024c_scores, fold_scores)})
    return pd.DataFrame(metric_rows), pd.DataFrame(overlap_rows)


def nested_select(frame: pd.DataFrame, candidates: list[dict[str, Any]]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    nested_scores = np.empty(len(frame), dtype=float)
    selection_rows: list[dict[str, Any]] = []
    folds = sorted(int(fold) for fold in frame["fold"].unique())
    for heldout in folds:
        train = frame.loc[frame["fold"].astype(int) != heldout].copy()
        train_rows = []
        for spec in candidates:
            train_scores = candidate_score(train, spec)
            train_rows.append({**spec, **metric_bundle_fast(train["label"].to_numpy(dtype=int), train_scores)})
        best = pd.DataFrame(train_rows).sort_values(["freuid_error_score", "apcer_at_1pct_bpcer", "audet", "method"]).iloc[0]
        selected = {key: best[key] for key in candidates[0].keys()}
        selected["max_patches_per_category"] = int(selected["max_patches_per_category"])
        selected["anchor_weight"] = float(selected["anchor_weight"])
        selected["gate_threshold"] = float(selected["gate_threshold"]) if pd.notna(selected["gate_threshold"]) else np.nan
        selected["blend_e024c_share"] = float(selected["blend_e024c_share"]) if pd.notna(selected["blend_e024c_share"]) else np.nan
        selected["cap_value"] = float(selected["cap_value"]) if pd.notna(selected["cap_value"]) else np.nan

        heldout_mask = frame["fold"].astype(int) == heldout
        heldout_frame = frame.loc[heldout_mask].copy()
        heldout_scores = candidate_score(heldout_frame, selected)
        nested_scores[np.flatnonzero(heldout_mask.to_numpy())] = heldout_scores
        labels = heldout_frame["label"].to_numpy(dtype=int)
        e024c_scores = heldout_frame["e024c_score"].to_numpy(dtype=float)
        heldout_metrics = metric_bundle_fast(labels, heldout_scores)
        e024c_metrics = metric_bundle_fast(labels, e024c_scores)
        selection_rows.append(
            {
                "heldout_fold": int(heldout),
                "selected_method": str(selected["method"]),
                "selected_prototype_variant": str(selected["prototype_variant"]),
                "selected_anchor_weight": float(selected["anchor_weight"]),
                "selected_strategy": str(selected["strategy"]),
                "selected_gate_threshold": selected["gate_threshold"],
                "selected_blend_e024c_share": selected["blend_e024c_share"],
                "selected_cap_value": selected["cap_value"],
                "train_freuid": float(best["freuid_error_score"]),
                "heldout_freuid": float(heldout_metrics["freuid_error_score"]),
                "heldout_audet": float(heldout_metrics["audet"]),
                "heldout_apcer": float(heldout_metrics["apcer_at_1pct_bpcer"]),
                "heldout_auc": float(heldout_metrics["auc_secondary"]),
                "e024c_freuid": float(e024c_metrics["freuid_error_score"]),
                "e024c_apcer": float(e024c_metrics["apcer_at_1pct_bpcer"]),
                "freuid_delta_vs_e024c": float(e024c_metrics["freuid_error_score"]) - float(heldout_metrics["freuid_error_score"]),
                "apcer_delta_vs_e024c": float(heldout_metrics["apcer_at_1pct_bpcer"]) - float(e024c_metrics["apcer_at_1pct_bpcer"]),
                **overlap_vs_e024c(labels, e024c_scores, heldout_scores),
            }
        )

    nested_frame = frame[["id", "fold", "label", "anchor_score", "e024c_score"]].assign(e024f2_nested_score=nested_scores)
    labels = nested_frame["label"].to_numpy(dtype=int)
    e024c_scores = nested_frame["e024c_score"].to_numpy(dtype=float)
    nested_metrics = metric_bundle_fast(labels, nested_scores)
    e024c_metrics = metric_bundle_fast(labels, e024c_scores)
    summary = pd.DataFrame(
        [
            {
                "method": "nested_selected_e024f2_fold_safe_fraudproto",
                **nested_metrics,
                "e024c_freuid": float(e024c_metrics["freuid_error_score"]),
                "e024c_apcer": float(e024c_metrics["apcer_at_1pct_bpcer"]),
                "freuid_delta_vs_e024c": float(e024c_metrics["freuid_error_score"]) - float(nested_metrics["freuid_error_score"]),
                "apcer_delta_vs_e024c": float(nested_metrics["apcer_at_1pct_bpcer"]) - float(e024c_metrics["apcer_at_1pct_bpcer"]),
                **overlap_vs_e024c(labels, e024c_scores, nested_scores),
            }
        ]
    )
    return pd.DataFrame(selection_rows), summary, nested_frame


def decision_payload(
    *,
    fixed_metrics: pd.DataFrame,
    nested_selection: pd.DataFrame,
    nested_summary: pd.DataFrame,
    runtime_seconds: float,
) -> dict[str, Any]:
    summary = nested_summary.iloc[0]
    fixed = fixed_metrics.loc[~fixed_metrics["method"].eq("e024c_baseline") & fixed_metrics["fold"].astype(str).eq("all")].sort_values(
        ["freuid_error_score", "apcer_at_1pct_bpcer", "audet", "method"]
    )
    best_fixed = fixed.iloc[0]
    nested_beats_e024c = float(summary["freuid_error_score"]) < E024C_BASELINE_FREUID
    nested_apcer_ok = float(summary["apcer_at_1pct_bpcer"]) <= E024C_BASELINE_APCER + 1e-12
    fold1 = nested_selection.loc[nested_selection["heldout_fold"].astype(int).eq(1)].iloc[0]
    fold4 = nested_selection.loc[nested_selection["heldout_fold"].astype(int).eq(4)].iloc[0]
    fold1_ok = bool(float(fold1["freuid_delta_vs_e024c"]) >= -1e-12 and float(fold1["apcer_delta_vs_e024c"]) <= 1e-12)
    fold4_ok = bool(float(fold4["freuid_delta_vs_e024c"]) >= -1e-12 and float(fold4["apcer_delta_vs_e024c"]) <= 1e-12)
    new_fns_low = bool(int(summary["new_false_negatives_vs_e024c"]) <= MAX_NEW_FNS_ALL)
    protected_new_fns_low = bool(
        int(fold1["new_false_negatives_vs_e024c"]) <= MAX_NEW_FNS_PROTECTED_FOLD
        and int(fold4["new_false_negatives_vs_e024c"]) <= MAX_NEW_FNS_PROTECTED_FOLD
    )
    promoted = bool(nested_beats_e024c and nested_apcer_ok and fold1_ok and fold4_ok and new_fns_low and protected_new_fns_low)
    if promoted:
        decision = "promote_nested_oof_candidate"
        next_action = "Run public-transfer sanity before considering exactly one public E024F2 candidate."
    elif nested_beats_e024c:
        decision = "reject_nested_safety_gate"
        next_action = "Do not generate public E024F2; aggregate OOF improves but a protected safety rule failed."
    else:
        decision = "reject_no_nested_improvement"
        next_action = "Do not generate public E024F2; keep E024C as accepted PatchCore/public-best."
    return {
        "decision": decision,
        "selected_family": str(summary.get("selection_family", "unknown")),
        "checks": {
            "nested_oof_beats_e024c": nested_beats_e024c,
            "nested_apcer_not_worse_than_e024c": nested_apcer_ok,
            "fold1_freuid_apcer_not_worse_than_e024c": fold1_ok,
            "fold4_freuid_apcer_not_worse_than_e024c": fold4_ok,
            "allfold_new_fns_low_vs_e024c": new_fns_low,
            "protected_fold_new_fns_low_vs_e024c": protected_new_fns_low,
        },
        "new_fn_limits": {
            "max_new_fns_all": MAX_NEW_FNS_ALL,
            "max_new_fns_fold1_fold4": MAX_NEW_FNS_PROTECTED_FOLD,
        },
        "best_fixed_method": str(best_fixed["method"]),
        "best_fixed_freuid": float(best_fixed["freuid_error_score"]),
        "best_fixed_apcer": float(best_fixed["apcer_at_1pct_bpcer"]),
        "nested_freuid": float(summary["freuid_error_score"]),
        "nested_apcer": float(summary["apcer_at_1pct_bpcer"]),
        "nested_delta_vs_e024c": float(summary["freuid_delta_vs_e024c"]),
        "nested_new_false_negatives_vs_e024c": int(summary["new_false_negatives_vs_e024c"]),
        "runtime_seconds": float(runtime_seconds),
        "next_action": next_action,
    }


def nested_candidate_grid(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [spec for spec in candidates if str(spec["strategy"]) != "plain_e024f"]


def nested_family_groups(candidates: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    nested_candidates = nested_candidate_grid(candidates)
    return {
        "all_constrained": nested_candidates,
        "gate_e024c_rank": [spec for spec in nested_candidates if str(spec["strategy"]) in {"e024c_baseline", "gate_e024c_rank"}],
        "blend_e024c_e024f": [spec for spec in nested_candidates if str(spec["strategy"]) in {"e024c_baseline", "blend_e024c_e024f"}],
        "agree_anchor_direction": [
            spec for spec in nested_candidates if str(spec["strategy"]) in {"e024c_baseline", "agree_anchor_direction"}
        ],
        "agree_rank_side": [spec for spec in nested_candidates if str(spec["strategy"]) in {"e024c_baseline", "agree_rank_side"}],
        "cap_delta_vs_e024c": [spec for spec in nested_candidates if str(spec["strategy"]) in {"e024c_baseline", "cap_delta_vs_e024c"}],
    }


def _family_check(summary: pd.Series, selection: pd.DataFrame) -> dict[str, bool]:
    fold1 = selection.loc[selection["heldout_fold"].astype(int).eq(1)].iloc[0]
    fold4 = selection.loc[selection["heldout_fold"].astype(int).eq(4)].iloc[0]
    return {
        "nested_oof_beats_e024c": bool(float(summary["freuid_error_score"]) < E024C_BASELINE_FREUID),
        "nested_apcer_not_worse_than_e024c": bool(float(summary["apcer_at_1pct_bpcer"]) <= E024C_BASELINE_APCER + 1e-12),
        "fold1_freuid_apcer_not_worse_than_e024c": bool(
            float(fold1["freuid_delta_vs_e024c"]) >= -1e-12 and float(fold1["apcer_delta_vs_e024c"]) <= 1e-12
        ),
        "fold4_freuid_apcer_not_worse_than_e024c": bool(
            float(fold4["freuid_delta_vs_e024c"]) >= -1e-12 and float(fold4["apcer_delta_vs_e024c"]) <= 1e-12
        ),
        "allfold_new_fns_low_vs_e024c": bool(int(summary["new_false_negatives_vs_e024c"]) <= MAX_NEW_FNS_ALL),
        "protected_fold_new_fns_low_vs_e024c": bool(
            int(fold1["new_false_negatives_vs_e024c"]) <= MAX_NEW_FNS_PROTECTED_FOLD
            and int(fold4["new_false_negatives_vs_e024c"]) <= MAX_NEW_FNS_PROTECTED_FOLD
        ),
    }


def nested_select_families(
    frame: pd.DataFrame,
    candidates: list[dict[str, Any]],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    summary_parts: list[pd.DataFrame] = []
    selection_parts: list[pd.DataFrame] = []
    nested_frames: dict[str, pd.DataFrame] = {}
    for family, subset in nested_family_groups(candidates).items():
        selection, summary, nested_frame = nested_select(frame, subset)
        selection = selection.assign(selection_family=family)
        summary = summary.assign(selection_family=family)
        checks = _family_check(summary.iloc[0], selection)
        for key, value in checks.items():
            summary[key] = bool(value)
        summary["passes_hard_acceptance"] = bool(all(checks.values()))
        summary_parts.append(summary)
        selection_parts.append(selection)
        nested_frames[family] = nested_frame.assign(selection_family=family)

    family_summary = pd.concat(summary_parts, ignore_index=True)
    family_selection = pd.concat(selection_parts, ignore_index=True)
    passing = family_summary.loc[family_summary["passes_hard_acceptance"].astype(bool)].copy()
    if passing.empty:
        selected_summary = family_summary.sort_values(["freuid_error_score", "apcer_at_1pct_bpcer", "audet", "selection_family"]).head(1)
    else:
        selected_summary = passing.sort_values(["freuid_error_score", "apcer_at_1pct_bpcer", "audet", "selection_family"]).head(1)
    selected_family = str(selected_summary.iloc[0]["selection_family"])
    selected_selection = family_selection.loc[family_selection["selection_family"].eq(selected_family)].reset_index(drop=True)
    selected_nested_frame = nested_frames[selected_family]
    return family_selection, family_summary, nested_frames, selected_selection, selected_summary.reset_index(drop=True), selected_nested_frame


def write_report(
    *,
    report_path: Path,
    fixed_metrics: pd.DataFrame,
    fixed_overlap: pd.DataFrame,
    nested_selection: pd.DataFrame,
    nested_summary: pd.DataFrame,
    family_summary: pd.DataFrame,
    decision: dict[str, Any],
) -> None:
    summary = nested_summary.iloc[0]
    top_fixed = fixed_metrics.loc[fixed_metrics["fold"].astype(str).eq("all")].sort_values(
        ["freuid_error_score", "apcer_at_1pct_bpcer", "audet", "method"]
    )
    top_methods = [str(method) for method in top_fixed.head(8)["method"]]
    fold_metrics = fixed_metrics.loc[fixed_metrics["method"].isin(top_methods)].copy()
    fold_metrics["fold_sort"] = fold_metrics["fold"].map(lambda value: 99 if str(value) == "all" else int(value))
    fold_metrics = fold_metrics.sort_values(["method", "fold_sort"]).drop(columns=["fold_sort"])
    lines = [
        "# E024F2 Fold-Safe Fraud-Prototype Gating",
        "",
        "Scope: OOF-only constrained variants using existing E024F fraud-prototype scores and existing E024C text/code OOF scores. No feature extraction, model training, fine-tuning, public inference, submission generation, raw image export, crop export, mask export, or heatmap export was run.",
        "",
        "## Candidate Families",
        "",
        "- E024C baseline control.",
        "- Plain E024F controls for existing top1000/top3000/top5000 prototype sizes and weights 0.03/0.05/0.07. These are reported as controls but excluded from nested selection because E024F already failed fold safety.",
        "- Apply E024F only when E024C text/code anomaly rank is at least 0.50 or 0.70.",
        "- Blend E024C/E024F as 0.75/0.25 and 0.50/0.50.",
        "- Apply E024F only when E024F and E024C agree by anchor-relative direction or median rank side.",
        "- Cap per-image E024F correction relative to E024C by 0.005, 0.010, 0.020, or 0.030.",
        "",
        "## Decision",
        "",
        f"- decision: `{decision['decision']}`",
        f"- selected nested family: `{decision['selected_family']}`",
        f"- nested FREUID/APCER: `{decision['nested_freuid']:.9f}`/`{decision['nested_apcer']:.9f}`",
        f"- nested FREUID delta vs E024C: `{decision['nested_delta_vs_e024c']:.9f}`",
        f"- nested new false negatives vs E024C: `{decision['nested_new_false_negatives_vs_e024c']}`",
        f"- best fixed method: `{decision['best_fixed_method']}` FREUID/APCER `{decision['best_fixed_freuid']:.9f}`/`{decision['best_fixed_apcer']:.9f}`",
        f"- next action: {decision['next_action']}",
        "",
        "## Decision Checks",
        "",
        table(pd.DataFrame([decision["checks"]])),
        "",
        "## Nested Family Summary",
        "",
        table(
            family_summary.sort_values(["passes_hard_acceptance", "freuid_error_score"], ascending=[False, True]),
            columns=[
                "selection_family",
                "passes_hard_acceptance",
                "freuid_error_score",
                "audet",
                "apcer_at_1pct_bpcer",
                "auc_secondary",
                "freuid_delta_vs_e024c",
                "apcer_delta_vs_e024c",
                "new_false_negatives_vs_e024c",
                "fold1_freuid_apcer_not_worse_than_e024c",
                "fold4_freuid_apcer_not_worse_than_e024c",
                "protected_fold_new_fns_low_vs_e024c",
            ],
            max_rows=20,
        ),
        "",
        "## Nested Summary",
        "",
        table(nested_summary),
        "",
        "## Nested Held-Out Fold Selection",
        "",
        table(nested_selection),
        "",
        "## Top Fixed All-Fold Metrics",
        "",
        table(
            top_fixed.head(12),
            columns=[
                "method",
                "strategy",
                "prototype_variant",
                "anchor_weight",
                "freuid_error_score",
                "audet",
                "apcer_at_1pct_bpcer",
                "auc_secondary",
                "freuid_delta_vs_e024c",
                "apcer_delta_vs_e024c",
            ],
        ),
        "",
        "## Fold Metrics For Top Fixed Methods",
        "",
        table(
            fold_metrics,
            columns=[
                "method",
                "fold",
                "strategy",
                "freuid_error_score",
                "audet",
                "apcer_at_1pct_bpcer",
                "auc_secondary",
                "freuid_delta_vs_e024c",
                "apcer_delta_vs_e024c",
            ],
        ),
        "",
        "## Overlap For Top Fixed Methods",
        "",
        table(
            fixed_overlap.loc[fixed_overlap["method"].isin(top_methods) & fixed_overlap["fold"].astype(str).eq("all")],
            columns=[
                "method",
                "strategy",
                "e024c_false_negatives",
                "method_false_negatives",
                "recovered_e024c_false_negatives",
                "new_false_negatives_vs_e024c",
                "e024c_false_positives",
                "method_false_positives",
                "new_false_positives_vs_e024c",
                "recovered_e024c_false_positives",
            ],
        ),
    ]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run E024F2 fold-safe fraud-prototype OOF gating using existing E024F scores only.")
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--prototype-patches", type=int, nargs="+", default=[1000, 3000, 5000])
    parser.add_argument("--prediction-dir", type=Path, default=Path("outputs/predictions") / E024F_LABEL)
    parser.add_argument("--e024b-prediction-dir", type=Path, default=Path("outputs/predictions") / E024B_LABEL)
    parser.add_argument("--report-dir", type=Path, default=Path("reports") / GOAL_REPORT_LABEL)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    started = time.time()
    args = parse_args(argv)
    folds = tuple(int(fold) for fold in args.folds)
    specs = prototype_specs([int(value) for value in args.prototype_patches])
    score_frames = load_score_frames(args.prediction_dir, specs, folds)
    anchor, _anchor_info = load_preferred_anchor_scores(folds, prefer_e017=True)
    e024c_frame = load_existing_e024c_frame(args.e024b_prediction_dir, folds, anchor)
    frame = build_e024f2_frame(anchor=anchor, e024c_frame=e024c_frame, score_frames=score_frames)
    candidates = candidate_grid(specs)
    fixed_metrics, fixed_overlap = evaluate_fixed(frame, candidates)
    family_selection, family_summary, _family_nested_frames, nested_selection, nested_summary, nested_frame = nested_select_families(
        frame, candidates
    )
    decision = decision_payload(
        fixed_metrics=fixed_metrics,
        nested_selection=nested_selection,
        nested_summary=nested_summary,
        runtime_seconds=time.time() - started,
    )

    args.report_dir.mkdir(parents=True, exist_ok=True)
    fixed_metrics_path = args.report_dir / "e024f2_fixed_candidate_metrics.csv"
    fixed_overlap_path = args.report_dir / "e024f2_fixed_candidate_overlap_vs_e024c.csv"
    family_summary_path = args.report_dir / "e024f2_nested_family_summary.csv"
    family_selection_path = args.report_dir / "e024f2_nested_family_selection.csv"
    nested_selection_path = args.report_dir / "e024f2_nested_selection.csv"
    nested_summary_path = args.report_dir / "e024f2_nested_summary.csv"
    nested_scores_path = args.report_dir / "e024f2_nested_oof_scores.csv"
    decision_path = args.report_dir / "e024f2_decision.json"
    report_path = args.report_dir / "e024f2_fold_safe_fraudproto_gating.md"
    fixed_metrics.to_csv(fixed_metrics_path, index=False)
    fixed_overlap.to_csv(fixed_overlap_path, index=False)
    family_summary.to_csv(family_summary_path, index=False)
    family_selection.to_csv(family_selection_path, index=False)
    nested_selection.to_csv(nested_selection_path, index=False)
    nested_summary.to_csv(nested_summary_path, index=False)
    nested_frame.to_csv(nested_scores_path, index=False)
    decision_path.write_text(json.dumps(decision, indent=2, default=str) + "\n", encoding="utf-8")
    write_report(
        report_path=report_path,
        fixed_metrics=fixed_metrics,
        fixed_overlap=fixed_overlap,
        nested_selection=nested_selection,
        nested_summary=nested_summary,
        family_summary=family_summary,
        decision=decision,
    )
    print(
        json.dumps(
            {
                "decision": decision["decision"],
                "nested_freuid": decision["nested_freuid"],
                "nested_apcer": decision["nested_apcer"],
                "nested_delta_vs_e024c": decision["nested_delta_vs_e024c"],
                "best_fixed_method": decision["best_fixed_method"],
                "report_path": str(report_path),
                "decision_path": str(decision_path),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
