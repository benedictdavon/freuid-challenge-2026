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

from freuid.anomaly.patchcore_fusion import error_overlap
from scripts.e024b_fold1_diagnostic import markdown_table, metric_bundle_fast
from scripts.e024c2_text_code_oof_squeeze import (
    CODE_COL,
    E024C_BASELINE_FREUID,
    TEXT_COL,
    fold_rank,
    load_frame,
)


EXPERIMENT_LABEL = "E024D_visual_text_code_patchcore"
GOAL_REPORT_LABEL = "E024_patchcore_overnight_goal"
COMPONENTS = ("text_like", "code_like", "text_code_max")
WEIGHTS = (0.03, 0.05, 0.07)
GATES = ("none", "rank_ge_0p50", "rank_ge_0p70")


def _component_values(frame: pd.DataFrame, component: str, transform: str) -> np.ndarray:
    if transform == "raw":
        col = f"{component}_raw_component"
    elif transform == "fold_rank":
        col = f"{component}_fold_rank"
    else:
        raise ValueError(f"Unknown transform: {transform}")
    if col not in frame.columns:
        raise ValueError(f"Missing component column: {col}")
    return frame[col].to_numpy(dtype=float)


def candidate_grid() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = [
        {
            "method": "anchor_only",
            "mode": "anchor",
            "component": "anchor",
            "transform": "none",
            "weight": 0.0,
            "gate": "none",
        }
    ]
    for component in COMPONENTS:
        rows.append(
            {
                "method": f"standalone_{component}_raw",
                "mode": "standalone",
                "component": component,
                "transform": "raw",
                "weight": 1.0,
                "gate": "none",
            }
        )
        rows.append(
            {
                "method": f"standalone_{component}_fold_rank",
                "mode": "standalone",
                "component": component,
                "transform": "fold_rank",
                "weight": 1.0,
                "gate": "none",
            }
        )
        for weight in WEIGHTS:
            for gate in GATES:
                rows.append(
                    {
                        "method": f"anchor_plus_{weight:.2f}_{component}_fold_rank_{gate}",
                        "mode": "blend",
                        "component": component,
                        "transform": "fold_rank",
                        "weight": float(weight),
                        "gate": gate,
                    }
                )
    return rows


def _gate_mask(values: np.ndarray, gate: str) -> np.ndarray:
    if gate == "none":
        return np.ones(len(values), dtype=bool)
    if gate == "rank_ge_0p50":
        return values >= 0.50
    if gate == "rank_ge_0p70":
        return values >= 0.70
    raise ValueError(f"Unknown E024D gate: {gate}")


def candidate_score(frame: pd.DataFrame, spec: dict[str, Any]) -> np.ndarray:
    mode = str(spec["mode"])
    anchor = frame["anchor_score"].to_numpy(dtype=float)
    if mode == "anchor":
        return anchor
    values = _component_values(frame, str(spec["component"]), str(spec["transform"]))
    if mode == "standalone":
        return values
    if mode != "blend":
        raise ValueError(f"Unknown candidate mode: {mode}")
    weight = float(spec["weight"])
    blended = (1.0 - weight) * anchor + weight * values
    mask = _gate_mask(values, str(spec["gate"]))
    return np.where(mask, blended, anchor)


def evaluate_fixed(frame: pd.DataFrame, candidates: list[dict[str, Any]]) -> tuple[pd.DataFrame, pd.DataFrame]:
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
            overlap_rows.append(
                {
                    "fold": int(fold),
                    **spec,
                    **error_overlap(labels, group["anchor_score"].to_numpy(dtype=float), fold_scores),
                }
            )
    return pd.DataFrame(metric_rows), pd.DataFrame(overlap_rows)


def nested_select(frame: pd.DataFrame, candidates: list[dict[str, Any]]) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    nested_scores = np.empty(len(frame), dtype=float)
    rows: list[dict[str, Any]] = []
    folds = sorted(int(fold) for fold in frame["fold"].unique())
    for heldout in folds:
        train = frame.loc[frame["fold"].astype(int) != heldout].copy()
        train_rows = []
        for spec in candidates:
            train_scores = candidate_score(train, spec)
            train_rows.append({**spec, **metric_bundle_fast(train["label"].to_numpy(dtype=int), train_scores)})
        best = pd.DataFrame(train_rows).sort_values(["freuid_error_score", "apcer_at_1pct_bpcer", "audet", "method"]).iloc[0]
        selected = {
            "method": str(best["method"]),
            "mode": str(best["mode"]),
            "component": str(best["component"]),
            "transform": str(best["transform"]),
            "weight": float(best["weight"]),
            "gate": str(best["gate"]),
        }
        heldout_mask = frame["fold"].astype(int) == heldout
        heldout_frame = frame.loc[heldout_mask].copy()
        heldout_scores = candidate_score(heldout_frame, selected)
        nested_scores[np.flatnonzero(heldout_mask.to_numpy())] = heldout_scores
        heldout_metrics = metric_bundle_fast(heldout_frame["label"].to_numpy(dtype=int), heldout_scores)
        anchor_metrics = metric_bundle_fast(
            heldout_frame["label"].to_numpy(dtype=int),
            heldout_frame["anchor_score"].to_numpy(dtype=float),
        )
        rows.append(
            {
                "heldout_fold": int(heldout),
                "selected_method": selected["method"],
                "selected_mode": selected["mode"],
                "selected_component": selected["component"],
                "selected_transform": selected["transform"],
                "selected_weight": selected["weight"],
                "selected_gate": selected["gate"],
                "train_freuid": float(best["freuid_error_score"]),
                "heldout_freuid": float(heldout_metrics["freuid_error_score"]),
                "heldout_audet": float(heldout_metrics["audet"]),
                "heldout_apcer": float(heldout_metrics["apcer_at_1pct_bpcer"]),
                "heldout_auc": float(heldout_metrics["auc_secondary"]),
                "anchor_freuid": float(anchor_metrics["freuid_error_score"]),
                "anchor_apcer": float(anchor_metrics["apcer_at_1pct_bpcer"]),
                "freuid_delta_vs_anchor": float(anchor_metrics["freuid_error_score"]) - float(heldout_metrics["freuid_error_score"]),
                "apcer_delta_vs_anchor": float(heldout_metrics["apcer_at_1pct_bpcer"]) - float(anchor_metrics["apcer_at_1pct_bpcer"]),
                **error_overlap(
                    heldout_frame["label"].to_numpy(dtype=int),
                    heldout_frame["anchor_score"].to_numpy(dtype=float),
                    heldout_scores,
                ),
            }
        )
    summary_metrics = metric_bundle_fast(frame["label"].to_numpy(dtype=int), nested_scores)
    anchor_metrics = metric_bundle_fast(frame["label"].to_numpy(dtype=int), frame["anchor_score"].to_numpy(dtype=float))
    summary = pd.DataFrame(
        [
            {
                "method": "nested_selected_e024d_visual_text_code",
                **summary_metrics,
                "e024c_baseline_freuid": E024C_BASELINE_FREUID,
                "delta_vs_e024c_baseline": E024C_BASELINE_FREUID - float(summary_metrics["freuid_error_score"]),
                "anchor_freuid": float(anchor_metrics["freuid_error_score"]),
                "anchor_apcer": float(anchor_metrics["apcer_at_1pct_bpcer"]),
                "freuid_delta_vs_anchor": float(anchor_metrics["freuid_error_score"]) - float(summary_metrics["freuid_error_score"]),
                "apcer_delta_vs_anchor": float(summary_metrics["apcer_at_1pct_bpcer"]) - float(anchor_metrics["apcer_at_1pct_bpcer"]),
                **error_overlap(frame["label"].to_numpy(dtype=int), frame["anchor_score"].to_numpy(dtype=float), nested_scores),
            }
        ]
    )
    return pd.DataFrame(rows), summary, nested_scores


def summarize_runtime_and_memory(anomaly_dir: Path, score_report_dir: Path) -> dict[str, Any]:
    memory_files = sorted(anomaly_dir.glob("fold*_category_memory_bank.pt"))
    score_summary_path = score_report_dir / "generalized_score_summary.json"
    score_summary = json.loads(score_summary_path.read_text(encoding="utf-8")) if score_summary_path.exists() else []
    runtime_ms = [float(item.get("mean_runtime_ms", 0.0)) for item in score_summary if item.get("mean_runtime_ms") is not None]
    return {
        "memory_files": len(memory_files),
        "memory_total_gb": float(sum(path.stat().st_size for path in memory_files) / (1024**3)),
        "score_mean_ms_per_image": float(np.mean(runtime_ms)) if runtime_ms else None,
    }


def decision_payload(
    *,
    fixed_metrics: pd.DataFrame,
    nested_selection: pd.DataFrame,
    nested_summary: pd.DataFrame,
    runtime_memory: dict[str, Any],
    runtime_seconds: float,
) -> dict[str, Any]:
    summary = nested_summary.iloc[0]
    best_fixed = fixed_metrics.loc[fixed_metrics["fold"].astype(str).eq("all")].sort_values(
        ["freuid_error_score", "apcer_at_1pct_bpcer", "audet", "method"]
    ).iloc[0]
    nested_beats_e024c = float(summary["freuid_error_score"]) < E024C_BASELINE_FREUID
    no_apcer_worse = bool((nested_selection["apcer_delta_vs_anchor"].astype(float) <= 1e-12).all())
    fold1 = nested_selection.loc[nested_selection["heldout_fold"].astype(int).eq(1)].iloc[0]
    fold4 = nested_selection.loc[nested_selection["heldout_fold"].astype(int).eq(4)].iloc[0]
    fold1_ok = bool(float(fold1["freuid_delta_vs_anchor"]) >= -1e-12 and float(fold1["apcer_delta_vs_anchor"]) <= 1e-12)
    fold4_ok = bool(float(fold4["freuid_delta_vs_anchor"]) >= -1e-12 and float(fold4["apcer_delta_vs_anchor"]) <= 1e-12)
    promoted = bool(nested_beats_e024c and no_apcer_worse and fold1_ok and fold4_ok)
    if promoted:
        decision = "promote_nested_oof_candidate"
        next_action = "Run public-transfer sanity, then generate at most one public candidate after explicit approval."
    elif nested_beats_e024c:
        decision = "reject_nested_safety_gate"
        next_action = "Do not generate public E024D; proceed to E024D2 only if visual memory quality warrants it."
    else:
        decision = "reject_no_nested_improvement"
        next_action = "Do not generate public E024D; consider E024D2 or stop PatchCore branch."
    return {
        "decision": decision,
        "checks": {
            "nested_oof_beats_e024c": nested_beats_e024c,
            "no_heldout_fold_apcer_worse_vs_anchor": no_apcer_worse,
            "fold1_not_worse_vs_anchor": fold1_ok,
            "fold4_not_worse_vs_anchor": fold4_ok,
        },
        "best_fixed_method": str(best_fixed["method"]),
        "best_fixed_freuid": float(best_fixed["freuid_error_score"]),
        "nested_freuid": float(summary["freuid_error_score"]),
        "nested_delta_vs_e024c": float(summary["delta_vs_e024c_baseline"]),
        "runtime_seconds": float(runtime_seconds),
        "runtime_memory": runtime_memory,
        "next_action": next_action,
    }


def write_report(
    *,
    report_path: Path,
    fixed_metrics: pd.DataFrame,
    fixed_overlap: pd.DataFrame,
    nested_selection: pd.DataFrame,
    nested_summary: pd.DataFrame,
    decision: dict[str, Any],
) -> None:
    fixed = fixed_metrics.merge(
        fixed_overlap,
        on=["fold", "method", "mode", "component", "transform", "weight", "gate"],
        how="inner",
        validate="one_to_one",
    )
    all_view = fixed.loc[fixed["fold"].astype(str).eq("all")].sort_values(
        ["freuid_error_score", "apcer_at_1pct_bpcer", "audet", "method"]
    )
    top_methods = set(all_view.head(10)["method"].astype(str))
    fold_view = fixed.loc[fixed["method"].isin(top_methods)].sort_values(["method", "fold"])
    runtime_memory = decision["runtime_memory"]
    lines = [
        "# E024D Visual Text/Code PatchCore Decision",
        "",
        "Scope: visual-stat category assignment, text/code categories only, fold-local OOF validation. No public inference, submission generation, neural training, raw image export, crop export, mask export, or heatmap export was run.",
        "",
        f"- decision: `{decision['decision']}`",
        f"- nested FREUID: `{decision['nested_freuid']:.9f}`",
        f"- nested delta vs E024C `0.032811`: `{decision['nested_delta_vs_e024c']:.9f}`",
        f"- best fixed method: `{decision['best_fixed_method']}` FREUID `{decision['best_fixed_freuid']:.9f}`",
        f"- memory files: `{runtime_memory['memory_files']}`, total GB: `{runtime_memory['memory_total_gb']:.3f}`",
        f"- mean scoring ms/image: `{runtime_memory['score_mean_ms_per_image']}`",
        f"- nested script runtime seconds: `{decision['runtime_seconds']:.2f}`",
        f"- next action: {decision['next_action']}",
        "",
        "## Decision Checks",
        "",
        markdown_table(pd.DataFrame([decision["checks"]])),
        "",
        "## Nested OOF Summary",
        "",
        markdown_table(nested_summary),
        "",
        "## Nested Held-Out Fold Metrics",
        "",
        markdown_table(nested_selection, max_rows=20),
        "",
        "## Best Fixed All-Fold Candidates",
        "",
        markdown_table(
            all_view[
                [
                    "method",
                    "mode",
                    "component",
                    "transform",
                    "weight",
                    "gate",
                    "freuid_error_score",
                    "audet",
                    "apcer_at_1pct_bpcer",
                    "auc_secondary",
                ]
            ],
            max_rows=30,
        ),
        "",
        "## Per-Fold Metrics For Top Fixed Candidates",
        "",
        markdown_table(
            fold_view[
                [
                    "method",
                    "fold",
                    "freuid_error_score",
                    "audet",
                    "apcer_at_1pct_bpcer",
                    "auc_secondary",
                    "recovered_anchor_false_negatives",
                    "new_false_negatives_vs_anchor",
                ]
            ],
            max_rows=100,
        ),
    ]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Nested validation for E024D visual text/code PatchCore.")
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--prediction-dir", type=Path, default=Path("outputs/predictions") / EXPERIMENT_LABEL)
    parser.add_argument("--anomaly-dir", type=Path, default=Path("outputs/anomaly") / EXPERIMENT_LABEL)
    parser.add_argument("--score-report-dir", type=Path, default=Path("reports") / EXPERIMENT_LABEL)
    parser.add_argument("--report-dir", type=Path, default=Path("reports") / GOAL_REPORT_LABEL)
    parser.add_argument("--prefer-anchor", choices=["e017", "compact"], default="e017")
    args = parser.parse_args()

    started = time.perf_counter()
    folds = tuple(int(fold) for fold in args.folds)
    frame = load_frame(args.prediction_dir, folds, args.prefer_anchor)
    frame["text_code_max_fold_rank"] = fold_rank(frame, "text_code_max_raw_component")
    for col in (TEXT_COL, CODE_COL):
        if col not in frame.columns:
            raise ValueError(f"Missing required E024D text/code score column: {col}")
    candidates = candidate_grid()
    fixed_metrics, fixed_overlap = evaluate_fixed(frame, candidates)
    nested_selection, nested_summary, nested_scores = nested_select(frame, candidates)
    runtime_memory = summarize_runtime_and_memory(args.anomaly_dir, args.score_report_dir)
    decision = decision_payload(
        fixed_metrics=fixed_metrics,
        nested_selection=nested_selection,
        nested_summary=nested_summary,
        runtime_memory=runtime_memory,
        runtime_seconds=time.perf_counter() - started,
    )

    args.report_dir.mkdir(parents=True, exist_ok=True)
    fixed_metrics.to_csv(args.report_dir / "e024d_fixed_candidate_metrics.csv", index=False)
    fixed_overlap.to_csv(args.report_dir / "e024d_fixed_candidate_overlap.csv", index=False)
    nested_selection.to_csv(args.report_dir / "e024d_nested_selection.csv", index=False)
    nested_summary.to_csv(args.report_dir / "e024d_nested_summary.csv", index=False)
    frame[["id", "fold", "label", "anchor_score"]].assign(e024d_nested_score=nested_scores).to_csv(
        args.report_dir / "e024d_nested_oof_scores.csv",
        index=False,
    )
    (args.report_dir / "e024d_decision.json").write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    report_path = args.report_dir / "e024d_visual_category_decision.md"
    write_report(
        report_path=report_path,
        fixed_metrics=fixed_metrics,
        fixed_overlap=fixed_overlap,
        nested_selection=nested_selection,
        nested_summary=nested_summary,
        decision=decision,
    )
    print(report_path)
    print(decision["decision"])


if __name__ == "__main__":
    main()
