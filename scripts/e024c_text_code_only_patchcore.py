#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from freuid.anomaly.patchcore_fusion import error_overlap, load_preferred_anchor_scores
from scripts.e024b_fold1_diagnostic import fold_rank, load_scores, markdown_table, metric_bundle_fast


SOURCE_LABEL = "E024B_generalized_patchcore_e005d_features"
EXPERIMENT_LABEL = "E024C_text_code_only_patchcore"
BASELINE_E017_FREUID = 0.03410138654934791
TEXT_COL = "text_like_top5_distance"
CODE_COL = "code_like_top5_distance"
COMPONENTS = ("text_like", "code_like", "text_code_max")
WEIGHTS = (0.03, 0.05)
GATES = ("none", "text_or_code_ge_0p50")


def load_frame(prediction_dir: Path, folds: tuple[int, ...], prefer_anchor: str) -> pd.DataFrame:
    scores = load_scores(prediction_dir, folds)
    required = {"id", "fold", "label", TEXT_COL, CODE_COL}
    missing = required - set(scores.columns)
    if missing:
        raise ValueError(f"E024B category scores missing columns: {sorted(missing)}")
    anchor, _anchor_info = load_preferred_anchor_scores(folds, prefer_e017=prefer_anchor == "e017")
    frame = anchor.merge(scores, on=["id", "fold", "label"], how="inner", validate="one_to_one")
    if len(frame) != len(anchor):
        raise ValueError(f"Anchor/score mismatch: anchor={len(anchor)} merged={len(frame)}")
    frame = frame.sort_values(["fold", "id"]).reset_index(drop=True)
    frame["text_code_max_top5_distance"] = np.maximum(frame[TEXT_COL].to_numpy(dtype=float), frame[CODE_COL].to_numpy(dtype=float))
    frame["text_like_rank"] = fold_rank(frame, TEXT_COL)
    frame["code_like_rank"] = fold_rank(frame, CODE_COL)
    frame["text_code_max_rank"] = fold_rank(frame, "text_code_max_top5_distance")
    return frame


def candidate_grid() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = [{"method": "anchor_only", "component": "anchor", "weight": 0.0, "gate": "none"}]
    for component in COMPONENTS:
        for weight in WEIGHTS:
            for gate in GATES:
                suffix = "" if gate == "none" else f"_{gate}"
                rows.append(
                    {
                        "method": f"anchor_plus_{weight:.2f}_{component}_fold_rank{suffix}",
                        "component": component,
                        "weight": float(weight),
                        "gate": gate,
                    }
                )
    return rows


def candidate_score(frame: pd.DataFrame, spec: dict[str, Any]) -> np.ndarray:
    anchor = frame["anchor_score"].to_numpy(dtype=float)
    weight = float(spec["weight"])
    if weight == 0.0:
        return anchor
    component = str(spec["component"])
    if component == "text_like":
        rank = frame["text_like_rank"].to_numpy(dtype=float)
    elif component == "code_like":
        rank = frame["code_like_rank"].to_numpy(dtype=float)
    elif component == "text_code_max":
        rank = frame["text_code_max_rank"].to_numpy(dtype=float)
    else:
        raise ValueError(f"Unknown E024C component: {component}")
    blended = (1.0 - weight) * anchor + weight * rank
    gate = str(spec["gate"])
    if gate == "none":
        return blended
    if gate == "text_or_code_ge_0p50":
        mask = (frame["text_like_rank"].to_numpy(dtype=float) >= 0.50) | (frame["code_like_rank"].to_numpy(dtype=float) >= 0.50)
        return np.where(mask, blended, anchor)
    raise ValueError(f"Unknown E024C gate: {gate}")


def evaluate_candidates(frame: pd.DataFrame, candidates: list[dict[str, Any]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    metric_rows: list[dict[str, Any]] = []
    overlap_rows: list[dict[str, Any]] = []
    labels_all = frame["label"].to_numpy(dtype=int)
    anchor_all = frame["anchor_score"].to_numpy(dtype=float)
    for spec in candidates:
        scores = candidate_score(frame, spec)
        metric_rows.append({"fold": "all", **spec, **metric_bundle_fast(labels_all, scores)})
        overlap_rows.append({"fold": "all", **spec, **error_overlap(labels_all, anchor_all, scores)})
        for fold, group in frame.groupby("fold", sort=True):
            positions = frame.index.get_indexer(group.index)
            labels = group["label"].to_numpy(dtype=int)
            fold_scores = scores[positions]
            metric_rows.append({"fold": int(fold), **spec, **metric_bundle_fast(labels, fold_scores)})
            overlap_rows.append({"fold": int(fold), **spec, **error_overlap(labels, group["anchor_score"].to_numpy(dtype=float), fold_scores)})
    return pd.DataFrame(metric_rows), pd.DataFrame(overlap_rows)


def anchor_metric_by_fold(metrics: pd.DataFrame) -> pd.DataFrame:
    return metrics.loc[metrics["method"].eq("anchor_only"), ["fold", "freuid_error_score", "apcer_at_1pct_bpcer"]].rename(
        columns={"freuid_error_score": "anchor_freuid", "apcer_at_1pct_bpcer": "anchor_apcer"}
    )


def nested_select(frame: pd.DataFrame, candidates: list[dict[str, Any]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    nested_scores = np.empty(len(frame), dtype=float)
    rows: list[dict[str, Any]] = []
    for heldout in sorted(int(fold) for fold in frame["fold"].unique()):
        train = frame.loc[frame["fold"].astype(int) != heldout].copy()
        train_rows = []
        for spec in candidates:
            train_scores = candidate_score(train, spec)
            train_rows.append({**spec, **metric_bundle_fast(train["label"].to_numpy(dtype=int), train_scores)})
        best = pd.DataFrame(train_rows).sort_values(["freuid_error_score", "apcer_at_1pct_bpcer", "audet", "method"]).iloc[0]
        selected = {
            "method": str(best["method"]),
            "component": str(best["component"]),
            "weight": float(best["weight"]),
            "gate": str(best["gate"]),
        }
        heldout_mask = frame["fold"].astype(int) == heldout
        heldout_frame = frame.loc[heldout_mask].copy()
        heldout_scores = candidate_score(heldout_frame, selected)
        nested_scores[np.flatnonzero(heldout_mask.to_numpy())] = heldout_scores
        heldout_metrics = metric_bundle_fast(heldout_frame["label"].to_numpy(dtype=int), heldout_scores)
        heldout_anchor_metrics = metric_bundle_fast(
            heldout_frame["label"].to_numpy(dtype=int),
            heldout_frame["anchor_score"].to_numpy(dtype=float),
        )
        heldout_overlap = error_overlap(
            heldout_frame["label"].to_numpy(dtype=int),
            heldout_frame["anchor_score"].to_numpy(dtype=float),
            heldout_scores,
        )
        rows.append(
            {
                "heldout_fold": heldout,
                "selected_method": selected["method"],
                "selected_component": selected["component"],
                "selected_weight": selected["weight"],
                "selected_gate": selected["gate"],
                "train_freuid": float(best["freuid_error_score"]),
                "heldout_freuid": float(heldout_metrics["freuid_error_score"]),
                "heldout_apcer": float(heldout_metrics["apcer_at_1pct_bpcer"]),
                "anchor_freuid": float(heldout_anchor_metrics["freuid_error_score"]),
                "anchor_apcer": float(heldout_anchor_metrics["apcer_at_1pct_bpcer"]),
                "freuid_delta_vs_anchor": float(heldout_anchor_metrics["freuid_error_score"]) - float(heldout_metrics["freuid_error_score"]),
                "apcer_delta_vs_anchor": float(heldout_metrics["apcer_at_1pct_bpcer"]) - float(heldout_anchor_metrics["apcer_at_1pct_bpcer"]),
                **heldout_overlap,
            }
        )
    summary_metrics = metric_bundle_fast(frame["label"].to_numpy(dtype=int), nested_scores)
    anchor_metrics = metric_bundle_fast(frame["label"].to_numpy(dtype=int), frame["anchor_score"].to_numpy(dtype=float))
    summary_overlap = error_overlap(frame["label"].to_numpy(dtype=int), frame["anchor_score"].to_numpy(dtype=float), nested_scores)
    summary = pd.DataFrame(
        [
            {
                "method": "nested_selected_e024c",
                **summary_metrics,
                "anchor_freuid": float(anchor_metrics["freuid_error_score"]),
                "anchor_apcer": float(anchor_metrics["apcer_at_1pct_bpcer"]),
                "freuid_delta_vs_anchor": float(anchor_metrics["freuid_error_score"]) - float(summary_metrics["freuid_error_score"]),
                "apcer_delta_vs_anchor": float(summary_metrics["apcer_at_1pct_bpcer"]) - float(anchor_metrics["apcer_at_1pct_bpcer"]),
                **summary_overlap,
            }
        ]
    )
    return pd.DataFrame(rows), summary


def promotion_decision(nested_selection: pd.DataFrame, nested_summary: pd.DataFrame) -> dict[str, Any]:
    summary = nested_summary.iloc[0]
    fold1 = nested_selection.loc[nested_selection["heldout_fold"].astype(int) == 1].iloc[0]
    fold4 = nested_selection.loc[nested_selection["heldout_fold"].astype(int) == 4].iloc[0]
    checks = {
        "nested_oof_beats_e017": bool(float(summary["freuid_error_score"]) < BASELINE_E017_FREUID),
        "fold1_freuid_not_worse": bool(float(fold1["freuid_delta_vs_anchor"]) >= -1e-12),
        "fold1_apcer_not_worse": bool(float(fold1["apcer_delta_vs_anchor"]) <= 1e-12),
        "fold4_freuid_improved_or_neutral": bool(float(fold4["freuid_delta_vs_anchor"]) >= -1e-12),
        "fold4_apcer_improved_or_neutral": bool(float(fold4["apcer_delta_vs_anchor"]) <= 1e-12),
        "allfold_apcer_not_worse": bool(float(summary["apcer_delta_vs_anchor"]) <= 1e-12),
        "no_heldout_fold_apcer_worse": bool((nested_selection["apcer_delta_vs_anchor"].astype(float) <= 1e-12).all()),
    }
    return {
        "decision": "promote_local_candidate" if all(checks.values()) else "reject_or_keep_diagnostic",
        "checks": checks,
    }


def write_report(
    *,
    report_dir: Path,
    metrics: pd.DataFrame,
    overlap: pd.DataFrame,
    nested_selection: pd.DataFrame,
    nested_summary: pd.DataFrame,
    decision: dict[str, Any],
) -> None:
    merged = metrics.merge(overlap, on=["fold", "method", "component", "weight", "gate"], how="inner", validate="one_to_one")
    all_metrics = merged.loc[merged["fold"].astype(str).eq("all")].sort_values(
        ["freuid_error_score", "apcer_at_1pct_bpcer", "audet", "method"]
    )
    top_methods = all_metrics.head(10)["method"].tolist()
    fold_view = merged.loc[merged["method"].isin(top_methods)].sort_values(["method", "fold"])
    lines = [
        "# E024C Text/Code-Only PatchCore Diagnostic",
        "",
        "Scope: OOF-only reuse of existing E024B category-level score CSVs. No feature extraction, training, public inference, or submission generation was run.",
        "",
        f"- decision: `{decision['decision']}`",
        "- promotion rule: nested OOF < 0.034101, fold1 not worse, fold4 improved/neutral, APCER not worse.",
        "",
        "## Promotion Checks",
        "",
        markdown_table(pd.DataFrame([decision["checks"]])),
        "",
        "## All-Fold Fixed Candidates",
        "",
        markdown_table(
            all_metrics[
                [
                    "method",
                    "component",
                    "weight",
                    "gate",
                    "freuid_error_score",
                    "audet",
                    "apcer_at_1pct_bpcer",
                    "auc_secondary",
                    "recovered_anchor_false_negatives",
                    "new_false_negatives_vs_anchor",
                ]
            ],
            max_rows=30,
        ),
        "",
        "## Fold Metrics For Top Fixed Candidates",
        "",
        markdown_table(
            fold_view[
                [
                    "method",
                    "fold",
                    "freuid_error_score",
                    "apcer_at_1pct_bpcer",
                    "recovered_anchor_false_negatives",
                    "new_false_negatives_vs_anchor",
                ]
            ],
            max_rows=80,
        ),
        "",
        "## Nested Selection",
        "",
        markdown_table(nested_selection, max_rows=20),
        "",
        "## Nested OOF Summary",
        "",
        markdown_table(nested_summary, max_rows=10),
    ]
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "E024C_text_code_only_patchcore_decision.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate E024C text/code-only PatchCore OOF blends.")
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--prediction-dir", type=Path, default=Path("outputs/predictions") / SOURCE_LABEL)
    parser.add_argument("--report-dir", type=Path, default=Path("reports") / EXPERIMENT_LABEL)
    parser.add_argument("--prefer-anchor", choices=["e017", "compact"], default="e017")
    args = parser.parse_args()

    frame = load_frame(args.prediction_dir, tuple(int(fold) for fold in args.folds), args.prefer_anchor)
    candidates = candidate_grid()
    metrics, overlap = evaluate_candidates(frame, candidates)
    nested_selection, nested_summary = nested_select(frame, candidates)
    decision = promotion_decision(nested_selection, nested_summary)

    args.report_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(args.report_dir / "fixed_candidate_metrics.csv", index=False)
    overlap.to_csv(args.report_dir / "fixed_candidate_overlap.csv", index=False)
    nested_selection.to_csv(args.report_dir / "nested_selection.csv", index=False)
    nested_summary.to_csv(args.report_dir / "nested_summary.csv", index=False)
    (args.report_dir / "decision.json").write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    write_report(
        report_dir=args.report_dir,
        metrics=metrics,
        overlap=overlap,
        nested_selection=nested_selection,
        nested_summary=nested_summary,
        decision=decision,
    )
    print(args.report_dir / "E024C_text_code_only_patchcore_decision.md")


if __name__ == "__main__":
    main()
