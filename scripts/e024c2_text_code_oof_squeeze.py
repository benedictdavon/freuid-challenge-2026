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

from freuid.anomaly.patchcore_fusion import error_overlap, load_preferred_anchor_scores, rank01
from scripts.e024b_fold1_diagnostic import fold_rank, load_scores, markdown_table, metric_bundle_fast


SOURCE_LABEL = "E024B_generalized_patchcore_e005d_features"
EXPERIMENT_LABEL = "E024_patchcore_overnight_goal"
E024C_BASELINE_FREUID = 0.03281090682004606
TEXT_COL = "text_like_top5_distance"
CODE_COL = "code_like_top5_distance"
COMPONENT_SPECS: tuple[tuple[str, float, float, str], ...] = (
    ("text_like", 1.0, 0.0, "text_like only"),
    ("code_like", 0.0, 1.0, "code_like only"),
    ("text_code_max", np.nan, np.nan, "max(text_like, code_like)"),
    ("text_code_w70_30", 0.7, 0.3, "0.7 * text_like + 0.3 * code_like"),
    ("text_code_w50_50", 0.5, 0.5, "0.5 * text_like + 0.5 * code_like"),
    ("text_code_w30_70", 0.3, 0.7, "0.3 * text_like + 0.7 * code_like"),
)
WEIGHTS = (0.03, 0.05, 0.07, 0.10)
TRANSFORMS = ("fold_rank", "clip_p95_fold_rank", "clip_p99_fold_rank", "zscore_global_rank")
GATES = ("none", "rank_ge_0p50", "rank_ge_0p70", "anchor_uncertainty_band", "text_code_disagreement_high")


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
    text = frame[TEXT_COL].to_numpy(dtype=float)
    code = frame[CODE_COL].to_numpy(dtype=float)
    if not np.isfinite(text).all() or not np.isfinite(code).all():
        raise ValueError("Text/code PatchCore scores contain non-finite values.")
    frame["anchor_rank"] = fold_rank(frame, "anchor_score")
    frame["text_like_raw_component"] = text
    frame["code_like_raw_component"] = code
    frame["text_code_max_raw_component"] = np.maximum(text, code)
    frame["text_code_w70_30_raw_component"] = 0.7 * text + 0.3 * code
    frame["text_code_w50_50_raw_component"] = 0.5 * text + 0.5 * code
    frame["text_code_w30_70_raw_component"] = 0.3 * text + 0.7 * code
    add_component_transforms(frame)
    frame["text_code_disagreement_abs"] = np.abs(
        frame["text_like_fold_rank"].to_numpy(dtype=float) - frame["code_like_fold_rank"].to_numpy(dtype=float)
    )
    return frame


def _clip_then_fold_rank(frame: pd.DataFrame, raw_col: str, quantile: float) -> np.ndarray:
    output = np.empty(len(frame), dtype=float)
    for _, group in frame.groupby("fold", sort=True):
        positions = frame.index.get_indexer(group.index)
        values = group[raw_col].to_numpy(dtype=float)
        cap = float(np.quantile(values, quantile))
        output[positions] = rank01(np.minimum(values, cap))
    return output


def _fold_zscore_global_rank(frame: pd.DataFrame, raw_col: str) -> np.ndarray:
    zscores = np.empty(len(frame), dtype=float)
    for _, group in frame.groupby("fold", sort=True):
        positions = frame.index.get_indexer(group.index)
        values = group[raw_col].to_numpy(dtype=float)
        std = float(np.std(values))
        if std <= 0.0:
            zscores[positions] = 0.0
        else:
            zscores[positions] = (values - float(np.mean(values))) / std
    return rank01(zscores)


def add_component_transforms(frame: pd.DataFrame) -> None:
    for component, _text_weight, _code_weight, _description in COMPONENT_SPECS:
        raw_col = f"{component}_raw_component"
        frame[f"{component}_fold_rank"] = fold_rank(frame, raw_col)
        frame[f"{component}_clip_p95_fold_rank"] = _clip_then_fold_rank(frame, raw_col, 0.95)
        frame[f"{component}_clip_p99_fold_rank"] = _clip_then_fold_rank(frame, raw_col, 0.99)
        frame[f"{component}_zscore_global_rank"] = _fold_zscore_global_rank(frame, raw_col)


def candidate_grid() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = [
        {
            "method": "anchor_only",
            "component": "anchor",
            "component_description": "anchor only",
            "transform": "none",
            "weight": 0.0,
            "gate": "none",
        }
    ]
    descriptions = {name: description for name, _tw, _cw, description in COMPONENT_SPECS}
    for component, _tw, _cw, _description in COMPONENT_SPECS:
        for transform in TRANSFORMS:
            for weight in WEIGHTS:
                for gate in GATES:
                    rows.append(
                        {
                            "method": f"anchor_plus_{weight:.2f}_{component}_{transform}_{gate}",
                            "component": component,
                            "component_description": descriptions[component],
                            "transform": transform,
                            "weight": float(weight),
                            "gate": gate,
                        }
                    )
    return rows


def gate_mask(frame: pd.DataFrame, component_values: np.ndarray, gate: str) -> np.ndarray:
    if gate == "none":
        return np.ones(len(frame), dtype=bool)
    if gate == "rank_ge_0p50":
        return component_values >= 0.50
    if gate == "rank_ge_0p70":
        return component_values >= 0.70
    if gate == "anchor_uncertainty_band":
        anchor_rank = frame["anchor_rank"].to_numpy(dtype=float)
        return (anchor_rank >= 0.20) & (anchor_rank <= 0.90)
    if gate == "text_code_disagreement_high":
        return frame["text_code_disagreement_abs"].to_numpy(dtype=float) >= 0.40
    raise ValueError(f"Unknown E024C2 gate: {gate}")


def candidate_score(frame: pd.DataFrame, spec: dict[str, Any]) -> np.ndarray:
    anchor = frame["anchor_score"].to_numpy(dtype=float)
    weight = float(spec["weight"])
    if weight == 0.0:
        return anchor
    component = str(spec["component"])
    transform = str(spec["transform"])
    score_col = f"{component}_{transform}"
    if score_col not in frame.columns:
        raise ValueError(f"Unknown E024C2 component/transform column: {score_col}")
    component_values = frame[score_col].to_numpy(dtype=float)
    blended = (1.0 - weight) * anchor + weight * component_values
    mask = gate_mask(frame, component_values, str(spec["gate"]))
    return np.where(mask, blended, anchor)


def evaluate_fixed_all(frame: pd.DataFrame, candidates: list[dict[str, Any]]) -> pd.DataFrame:
    metric_rows: list[dict[str, Any]] = []
    labels_all = frame["label"].to_numpy(dtype=int)
    for spec in candidates:
        scores = candidate_score(frame, spec)
        metric_rows.append({"fold": "all", **spec, **metric_bundle_fast(labels_all, scores)})
    return pd.DataFrame(metric_rows)


def evaluate_detailed_methods(
    frame: pd.DataFrame,
    candidates: list[dict[str, Any]],
    method_names: set[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    candidate_by_method = {str(spec["method"]): spec for spec in candidates}
    metric_rows: list[dict[str, Any]] = []
    overlap_rows: list[dict[str, Any]] = []
    labels_all = frame["label"].to_numpy(dtype=int)
    anchor_all = frame["anchor_score"].to_numpy(dtype=float)
    for method in sorted(method_names):
        spec = candidate_by_method[method]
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
        train_all = pd.DataFrame(train_rows)
        best = train_all.sort_values(["freuid_error_score", "apcer_at_1pct_bpcer", "audet", "method"]).iloc[0]
        selected = {
            "method": str(best["method"]),
            "component": str(best["component"]),
            "component_description": str(best["component_description"]),
            "transform": str(best["transform"]),
            "weight": float(best["weight"]),
            "gate": str(best["gate"]),
        }
        heldout_mask = frame["fold"].astype(int) == heldout
        heldout_frame = frame.loc[heldout_mask].copy()
        heldout_scores = candidate_score(heldout_frame, selected)
        nested_scores[np.flatnonzero(heldout_mask.to_numpy())] = heldout_scores
        heldout_metrics = metric_bundle_fast(heldout_frame["label"].to_numpy(dtype=int), heldout_scores)
        heldout_anchor_metrics = metric_bundle_fast(heldout_frame["label"].to_numpy(dtype=int), heldout_frame["anchor_score"].to_numpy(dtype=float))
        heldout_overlap = error_overlap(
            heldout_frame["label"].to_numpy(dtype=int),
            heldout_frame["anchor_score"].to_numpy(dtype=float),
            heldout_scores,
        )
        rows.append(
            {
                "heldout_fold": int(heldout),
                "selected_method": selected["method"],
                "selected_component": selected["component"],
                "selected_transform": selected["transform"],
                "selected_weight": selected["weight"],
                "selected_gate": selected["gate"],
                "train_freuid": float(best["freuid_error_score"]),
                "heldout_freuid": float(heldout_metrics["freuid_error_score"]),
                "heldout_audet": float(heldout_metrics["audet"]),
                "heldout_apcer": float(heldout_metrics["apcer_at_1pct_bpcer"]),
                "heldout_auc": float(heldout_metrics["auc_secondary"]),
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
                "method": "nested_selected_e024c2",
                **summary_metrics,
                "e024c_baseline_freuid": E024C_BASELINE_FREUID,
                "delta_vs_e024c_baseline": E024C_BASELINE_FREUID - float(summary_metrics["freuid_error_score"]),
                "anchor_freuid": float(anchor_metrics["freuid_error_score"]),
                "anchor_apcer": float(anchor_metrics["apcer_at_1pct_bpcer"]),
                "freuid_delta_vs_anchor": float(anchor_metrics["freuid_error_score"]) - float(summary_metrics["freuid_error_score"]),
                "apcer_delta_vs_anchor": float(summary_metrics["apcer_at_1pct_bpcer"]) - float(anchor_metrics["apcer_at_1pct_bpcer"]),
                **summary_overlap,
            }
        ]
    )
    return pd.DataFrame(rows), summary, nested_scores


def decision_payload(
    *,
    fixed_metrics: pd.DataFrame,
    nested_selection: pd.DataFrame,
    nested_summary: pd.DataFrame,
    runtime_seconds: float,
    memory_summary: dict[str, Any],
) -> dict[str, Any]:
    summary = nested_summary.iloc[0]
    all_fixed = fixed_metrics.sort_values(["freuid_error_score", "apcer_at_1pct_bpcer", "audet", "method"])
    best_fixed = all_fixed.iloc[0]
    fixed_best_improves = float(best_fixed["freuid_error_score"]) < E024C_BASELINE_FREUID
    nested_beats_e024c = float(summary["freuid_error_score"]) < E024C_BASELINE_FREUID
    no_fold_apcer_worse = bool((nested_selection["apcer_delta_vs_anchor"].astype(float) <= 1e-12).all())
    fold1 = nested_selection.loc[nested_selection["heldout_fold"].astype(int).eq(1)].iloc[0]
    fold4 = nested_selection.loc[nested_selection["heldout_fold"].astype(int).eq(4)].iloc[0]
    fold1_ok = bool(float(fold1["freuid_delta_vs_anchor"]) >= -1e-12 and float(fold1["apcer_delta_vs_anchor"]) <= 1e-12)
    fold4_ok = bool(float(fold4["freuid_delta_vs_anchor"]) >= -1e-12 and float(fold4["apcer_delta_vs_anchor"]) <= 1e-12)
    promoted = bool(nested_beats_e024c and no_fold_apcer_worse and fold1_ok and fold4_ok)
    if promoted:
        decision = "promote_nested_oof_candidate"
        next_action = "Generate exactly one public candidate only after public-transfer sanity and submission approval."
    elif nested_beats_e024c:
        decision = "reject_nested_safety_gate"
        next_action = "Proceed to E024D visual text/code category assignment because E024C2 improved nested FREUID but worsened a held-out fold APCER."
    elif fixed_best_improves and not nested_beats_e024c:
        decision = "reject_overfit_fixed_candidate"
        next_action = "Proceed to E024D visual text/code category assignment."
    else:
        decision = "reject_no_nested_improvement"
        next_action = "Proceed to E024D visual text/code category assignment."
    return {
        "decision": decision,
        "checks": {
            "nested_oof_beats_e024c": nested_beats_e024c,
            "no_heldout_fold_apcer_worse_vs_anchor": no_fold_apcer_worse,
            "fold1_not_worse_vs_anchor": fold1_ok,
            "fold4_not_worse_vs_anchor": fold4_ok,
            "best_fixed_allfold_beats_e024c": bool(fixed_best_improves),
        },
        "best_fixed_method": str(best_fixed["method"]),
        "best_fixed_freuid": float(best_fixed["freuid_error_score"]),
        "nested_freuid": float(summary["freuid_error_score"]),
        "nested_delta_vs_e024c": float(summary["delta_vs_e024c_baseline"]),
        "runtime_seconds": float(runtime_seconds),
        "memory_summary": memory_summary,
        "next_action": next_action,
    }


def summarize_memory(memory_dir: Path) -> dict[str, Any]:
    files = sorted(memory_dir.glob("fold*_category_memory_bank.pt"))
    sizes = [path.stat().st_size for path in files if path.exists()]
    return {
        "new_memory_files": 0,
        "reused_memory_files": len(sizes),
        "reused_memory_total_gb": float(sum(sizes) / (1024**3)),
        "reused_memory_max_file_gb": float(max(sizes) / (1024**3)) if sizes else 0.0,
        "note": "E024C2 is OOF-only and reuses E024B category score CSVs; no memory was rebuilt.",
    }


def write_goal_plan(report_dir: Path) -> None:
    lines = [
        "# E024 PatchCore Overnight Goal Plan",
        "",
        "Objective: improve the current PatchCore local/private-OOD candidate beyond E024C nested OOF FREUID `0.032811` without neural training, public-LB tuning, raw image export, or public inference before a stronger nested candidate exists.",
        "",
        "Ordered queue:",
        "",
        "1. `E024C2_text_code_oof_squeeze`: OOF-only expansion over existing E024B text/code scores, with nested fold validation as the decision gate.",
        "2. `E024D_visual_text_code_patchcore`: if E024C2 fails, add visual patch statistics and rerun fold0/fold4 before all folds.",
        "3. `E024D2_confident_genuine_memory`: if category/memory quality looks promising, rebuild cleaner genuine memory banks.",
        "4. `E024E_multiscale_e005d_patchcore`: only if prior methods are promising or inconclusive and compute remains.",
        "5. Public generation: exactly one candidate only if nested OOF beats E024C and fold1/fold4/APCER checks pass.",
        "",
        "Current step: run E024C2 first. No public inference or submission is allowed from E024C2 unless nested OOF beats `0.032811`.",
    ]
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "goal_plan.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_report(
    *,
    report_dir: Path,
    fixed_metrics: pd.DataFrame,
    detailed_metrics: pd.DataFrame,
    detailed_overlap: pd.DataFrame,
    nested_selection: pd.DataFrame,
    nested_summary: pd.DataFrame,
    decision: dict[str, Any],
) -> None:
    merged = detailed_metrics.merge(
        detailed_overlap,
        on=["fold", "method", "component", "component_description", "transform", "weight", "gate"],
        how="inner",
        validate="one_to_one",
    )
    all_metrics = merged.loc[merged["fold"].astype(str).eq("all")].sort_values(
        ["freuid_error_score", "apcer_at_1pct_bpcer", "audet", "method"]
    )
    fixed_view = fixed_metrics.sort_values(["freuid_error_score", "apcer_at_1pct_bpcer", "audet", "method"])
    top_methods = all_metrics.head(12)["method"].tolist()
    fold_view = merged.loc[merged["method"].isin(top_methods)].sort_values(["method", "fold"])
    lines = [
        "# E024C2 Text/Code OOF Squeeze",
        "",
        "Scope: OOF-only reuse of existing E024B category-level score CSVs. No feature extraction, training, public inference, submission generation, raw image export, or public-LB tuning was run.",
        "",
        f"- decision: `{decision['decision']}`",
        f"- nested FREUID delta vs E024C `0.032811`: `{decision['nested_delta_vs_e024c']:.9f}`",
        f"- runtime seconds: `{decision['runtime_seconds']:.2f}`",
        f"- memory: `{decision['memory_summary']['note']}` Reused memory files `{decision['memory_summary']['reused_memory_files']}`, total `{decision['memory_summary']['reused_memory_total_gb']:.3f}` GB.",
        f"- next action: {decision['next_action']}",
        "",
        "## Grid",
        "",
        "- components: `text_like`, `code_like`, `max(text_like, code_like)`, weighted text/code `0.7/0.3`, `0.5/0.5`, `0.3/0.7`.",
        "- anchor weights: `0.03`, `0.05`, `0.07`, `0.10`.",
        "- gates: none, component rank >= 0.50, component rank >= 0.70, anchor uncertainty band (`0.20 <= anchor_fold_rank <= 0.90`), high text/code disagreement (`abs(text_rank-code_rank) >= 0.40`).",
        "- robust transforms: fold-rank, raw clipped at p95 then fold-rank, raw clipped at p99 then fold-rank, fold-zscore then global rank.",
        "",
        "## Decision Checks",
        "",
        markdown_table(pd.DataFrame([decision["checks"]])),
        "",
        "## Nested OOF Summary",
        "",
        markdown_table(nested_summary, max_rows=10),
        "",
        "## Nested Held-Out Fold Metrics",
        "",
        markdown_table(nested_selection, max_rows=20),
        "",
        "## Best Fixed All-Fold Candidates",
        "",
        markdown_table(
            fixed_view[
                [
                    "method",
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
            max_rows=40,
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
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "e024c2_oof_squeeze.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run E024C2 OOF-only text/code PatchCore squeeze.")
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--prediction-dir", type=Path, default=Path("outputs/predictions") / SOURCE_LABEL)
    parser.add_argument("--memory-dir", type=Path, default=Path("outputs/anomaly") / SOURCE_LABEL)
    parser.add_argument("--report-dir", type=Path, default=Path("reports") / EXPERIMENT_LABEL)
    parser.add_argument("--prefer-anchor", choices=["e017", "compact"], default="e017")
    args = parser.parse_args()

    started = time.perf_counter()
    folds = tuple(int(fold) for fold in args.folds)
    frame = load_frame(args.prediction_dir, folds, args.prefer_anchor)
    candidates = candidate_grid()
    fixed_metrics = evaluate_fixed_all(frame, candidates)
    nested_selection, nested_summary, nested_scores = nested_select(frame, candidates)
    fixed_top_methods = set(
        fixed_metrics.sort_values(["freuid_error_score", "apcer_at_1pct_bpcer", "audet", "method"]).head(12)["method"].astype(str)
    )
    nested_methods = set(nested_selection["selected_method"].astype(str))
    detailed_methods = fixed_top_methods | nested_methods | {"anchor_only"}
    detailed_metrics, detailed_overlap = evaluate_detailed_methods(frame, candidates, detailed_methods)
    runtime_seconds = time.perf_counter() - started
    memory_summary = summarize_memory(args.memory_dir)
    decision = decision_payload(
        fixed_metrics=fixed_metrics,
        nested_selection=nested_selection,
        nested_summary=nested_summary,
        runtime_seconds=runtime_seconds,
        memory_summary=memory_summary,
    )

    args.report_dir.mkdir(parents=True, exist_ok=True)
    write_goal_plan(args.report_dir)
    fixed_metrics.to_csv(args.report_dir / "e024c2_fixed_candidate_metrics.csv", index=False)
    detailed_metrics.to_csv(args.report_dir / "e024c2_detailed_top_candidate_metrics.csv", index=False)
    detailed_overlap.to_csv(args.report_dir / "e024c2_detailed_top_candidate_overlap.csv", index=False)
    nested_selection.to_csv(args.report_dir / "e024c2_nested_selection.csv", index=False)
    nested_summary.to_csv(args.report_dir / "e024c2_nested_summary.csv", index=False)
    frame[["id", "fold", "label", "anchor_score"]].assign(e024c2_nested_score=nested_scores).to_csv(
        args.report_dir / "e024c2_nested_oof_scores.csv",
        index=False,
    )
    (args.report_dir / "e024c2_decision.json").write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    write_report(
        report_dir=args.report_dir,
        fixed_metrics=fixed_metrics,
        detailed_metrics=detailed_metrics,
        detailed_overlap=detailed_overlap,
        nested_selection=nested_selection,
        nested_summary=nested_summary,
        decision=decision,
    )
    print(args.report_dir / "e024c2_oof_squeeze.md")
    print(decision["decision"])


if __name__ == "__main__":
    main()
