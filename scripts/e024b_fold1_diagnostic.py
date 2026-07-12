#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from freuid.anomaly.patchcore_category_scoring import GPC_CATEGORY_TOP5_COLUMNS, GPC_SCORE_COLUMNS
from freuid.anomaly.patchcore_fusion import error_overlap, load_preferred_anchor_scores, rank01
from freuid.metrics.freuid import det_curve
from freuid.pipeline import binary_auc


E024B_LABEL = "E024B_generalized_patchcore_e005d_features"
BASELINE_E017_FREUID = 0.034101
P99_COL = "gpc_p99_distance"


def markdown_table(frame: pd.DataFrame, max_rows: int = 30) -> str:
    if frame.empty:
        return "_No rows._"
    view = frame.head(max_rows).copy()
    for col in view.columns:
        if pd.api.types.is_float_dtype(view[col]):
            view[col] = view[col].map(lambda value: "" if pd.isna(value) else f"{value:.6g}")
    view = view.astype(str)
    widths = [max(len(str(col)), *(len(row[i]) for row in view.to_numpy())) for i, col in enumerate(view.columns)]
    header = "| " + " | ".join(str(col).ljust(widths[i]) for i, col in enumerate(view.columns)) + " |"
    sep = "| " + " | ".join("-" * widths[i] for i in range(len(widths))) + " |"
    rows = ["| " + " | ".join(row[i].ljust(widths[i]) for i in range(len(widths))) + " |" for row in view.to_numpy()]
    return "\n".join([header, sep, *rows])


def fold_rank(frame: pd.DataFrame, score_col: str) -> np.ndarray:
    output = np.empty(len(frame), dtype=float)
    for _, group in frame.groupby("fold", sort=True):
        positions = frame.index.get_indexer(group.index)
        output[positions] = rank01(group[score_col].to_numpy(dtype=float))
    return output


def metric_bundle_fast(labels: np.ndarray, scores: np.ndarray) -> dict[str, float | int]:
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)
    curve = det_curve(labels, scores)

    eligible = np.where(curve.bpcer <= 0.01)[0]
    if eligible.size == 0:
        raise RuntimeError("No threshold satisfied BPCER <= 1%.")
    eligible_apcer = curve.apcer[eligible]
    best_apcer = np.min(eligible_apcer)
    threshold = np.min(curve.thresholds[eligible][eligible_apcer == best_apcer])
    bpcer_at_threshold = curve.bpcer[eligible][np.where((eligible_apcer == best_apcer) & (curve.thresholds[eligible] == threshold))[0][0]]

    # curve.bpcer is monotonic. Collapse duplicate x-values by keeping the
    # lowest APCER at each BPCER without rescanning the full curve per x-value.
    xs, starts = np.unique(curve.bpcer, return_index=True)
    min_apcer = np.minimum.reduceat(curve.apcer, starts)
    audet = float(np.trapezoid(min_apcer, xs))
    gain_audet = 1.0 - audet
    gain_apcer = 1.0 - float(best_apcer)
    denominator = gain_audet + gain_apcer
    freuid = 1.0 if denominator <= 0.0 else float(1.0 - (2.0 * gain_audet * gain_apcer / denominator))
    genuine_scores = scores[labels == 0]
    fraud_scores = scores[labels == 1]
    return {
        "rows": int(len(labels)),
        "positives": int((labels == 1).sum()),
        "negatives": int((labels == 0).sum()),
        "freuid_error_score": freuid,
        "audet": audet,
        "apcer_at_1pct_bpcer": float(best_apcer),
        "bpcer_at_threshold": float(bpcer_at_threshold),
        "threshold_at_1pct_bpcer": float(threshold),
        "auc_secondary": float(binary_auc(labels, scores)),
        "bpcer_at_0p5": float(np.mean(genuine_scores >= 0.5)),
        "apcer_at_0p5": float(np.mean(fraud_scores < 0.5)),
    }


def load_scores(prediction_dir: Path, folds: tuple[int, ...]) -> pd.DataFrame:
    frames = []
    for fold in folds:
        path = prediction_dir / f"fold{fold}_generalized_patchcore_scores.csv"
        if not path.exists():
            raise FileNotFoundError(path)
        frames.append(pd.read_csv(path, dtype={"id": str}))
    scores = pd.concat(frames, ignore_index=True)
    if scores["id"].duplicated().any():
        raise ValueError("PatchCore score frame contains duplicate ids.")
    return scores


def load_merged_frame(prediction_dir: Path, folds: tuple[int, ...], prefer_anchor: str) -> pd.DataFrame:
    scores = load_scores(prediction_dir, folds)
    anchor, _anchor_info = load_preferred_anchor_scores(folds, prefer_e017=prefer_anchor == "e017")
    merged = anchor.merge(scores, on=["id", "fold", "label"], how="inner", validate="one_to_one")
    if len(merged) != len(anchor):
        raise ValueError(f"Anchor/score row mismatch: anchor={len(anchor)} merged={len(merged)}.")
    merged = merged.sort_values(["fold", "id"]).reset_index(drop=True)
    merged["anchor_rank"] = fold_rank(merged, "anchor_score")
    merged["gpc_p99_rank"] = fold_rank(merged, P99_COL)
    return merged


def candidate_score(frame: pd.DataFrame, weight: float, *, gate: str = "none") -> np.ndarray:
    anchor = frame["anchor_score"].to_numpy(dtype=float)
    p99_rank = frame["gpc_p99_rank"].to_numpy(dtype=float)
    anchor_rank = frame["anchor_rank"].to_numpy(dtype=float)
    blended = (1.0 - float(weight)) * anchor + float(weight) * p99_rank
    if weight == 0.0 or gate == "none":
        return blended
    if gate == "p99_ge_0p50":
        mask = p99_rank >= 0.50
    elif gate == "p99_ge_0p70":
        mask = p99_rank >= 0.70
    elif gate == "protect_anchor_low10_p99_ge_0p50":
        mask = (anchor_rank >= 0.10) & (p99_rank >= 0.50)
    elif gate == "protect_anchor_low20_p99_ge_0p50":
        mask = (anchor_rank >= 0.20) & (p99_rank >= 0.50)
    else:
        raise ValueError(f"Unknown gate: {gate}")
    return np.where(mask, blended, anchor)


def candidate_name(weight: float, gate: str) -> str:
    if weight == 0.0:
        return "anchor_only"
    suffix = "" if gate == "none" else f"_{gate}"
    return f"anchor_plus_{weight:.2f}_gpc_p99_fold_rank{suffix}"


def candidate_grid(weights: tuple[float, ...], gates: tuple[str, ...]) -> list[dict[str, Any]]:
    rows = [{"method": "anchor_only", "weight": 0.0, "gate": "none"}]
    for weight in weights:
        for gate in gates:
            rows.append({"method": candidate_name(weight, gate), "weight": float(weight), "gate": gate})
    return rows


def evaluate_candidates(frame: pd.DataFrame, candidates: list[dict[str, Any]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    metric_rows: list[dict[str, Any]] = []
    overlap_rows: list[dict[str, Any]] = []
    for spec in candidates:
        scores = candidate_score(frame, float(spec["weight"]), gate=str(spec["gate"]))
        metric_rows.append({"fold": "all", **spec, **metric_bundle_fast(frame["label"].to_numpy(dtype=int), scores)})
        overlap_rows.append({"fold": "all", **spec, **error_overlap(frame["label"].to_numpy(dtype=int), frame["anchor_score"].to_numpy(dtype=float), scores)})
        for fold, group in frame.groupby("fold", sort=True):
            positions = frame.index.get_indexer(group.index)
            labels = group["label"].to_numpy(dtype=int)
            fold_scores = scores[positions]
            metric_rows.append({"fold": int(fold), **spec, **metric_bundle_fast(labels, fold_scores)})
            overlap_rows.append({"fold": int(fold), **spec, **error_overlap(labels, group["anchor_score"].to_numpy(dtype=float), fold_scores)})
    return pd.DataFrame(metric_rows), pd.DataFrame(overlap_rows)


def nested_select(frame: pd.DataFrame, candidates: list[dict[str, Any]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    nested_scores = np.empty(len(frame), dtype=float)
    selection_rows: list[dict[str, Any]] = []
    folds = sorted(int(fold) for fold in frame["fold"].unique())
    for heldout in folds:
        train = frame.loc[frame["fold"].astype(int) != heldout].copy()
        train_rows = []
        for spec in candidates:
            train_scores = candidate_score(train, float(spec["weight"]), gate=str(spec["gate"]))
            train_rows.append({**spec, **metric_bundle_fast(train["label"].to_numpy(dtype=int), train_scores)})
        train_all = pd.DataFrame(train_rows)
        best = train_all.sort_values(["freuid_error_score", "apcer_at_1pct_bpcer", "audet", "method"]).iloc[0]
        heldout_mask = frame["fold"].astype(int) == heldout
        heldout_frame = frame.loc[heldout_mask].copy()
        heldout_scores = candidate_score(heldout_frame, float(best["weight"]), gate=str(best["gate"]))
        nested_scores[np.flatnonzero(heldout_mask.to_numpy())] = heldout_scores
        heldout_metrics = metric_bundle_fast(heldout_frame["label"].to_numpy(dtype=int), heldout_scores)
        heldout_overlap = error_overlap(
            heldout_frame["label"].to_numpy(dtype=int),
            heldout_frame["anchor_score"].to_numpy(dtype=float),
            heldout_scores,
        )
        selection_rows.append(
            {
                "heldout_fold": int(heldout),
                "selected_method": str(best["method"]),
                "selected_weight": float(best["weight"]),
                "selected_gate": str(best["gate"]),
                "train_freuid": float(best["freuid_error_score"]),
                "heldout_freuid": float(heldout_metrics["freuid_error_score"]),
                "heldout_apcer": float(heldout_metrics["apcer_at_1pct_bpcer"]),
                **heldout_overlap,
            }
        )
    nested_metrics = metric_bundle_fast(frame["label"].to_numpy(dtype=int), nested_scores)
    nested_overlap = error_overlap(frame["label"].to_numpy(dtype=int), frame["anchor_score"].to_numpy(dtype=float), nested_scores)
    summary = pd.DataFrame([{"method": "nested_selected_e024b", **nested_metrics, **nested_overlap}])
    return pd.DataFrame(selection_rows), summary


def score_component_diagnostics(frame: pd.DataFrame, weights: tuple[float, ...]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    fold1 = frame.loc[frame["fold"].astype(int) == 1].reset_index(drop=True)
    labels = fold1["label"].to_numpy(dtype=int)
    anchor_scores = fold1["anchor_score"].to_numpy(dtype=float)
    anchor_metrics = metric_bundle_fast(labels, anchor_scores)
    for col in GPC_SCORE_COLUMNS:
        raw_metrics = metric_bundle_fast(labels, fold1[col].to_numpy(dtype=float))
        raw_overlap = error_overlap(labels, anchor_scores, fold1[col].to_numpy(dtype=float))
        rows.append(
            {
                "component": col,
                "method": f"standalone_{col}",
                "weight": np.nan,
                "freuid_delta_vs_anchor": float(anchor_metrics["freuid_error_score"]) - float(raw_metrics["freuid_error_score"]),
                "apcer_delta_vs_anchor": float(raw_metrics["apcer_at_1pct_bpcer"]) - float(anchor_metrics["apcer_at_1pct_bpcer"]),
                **raw_metrics,
                **raw_overlap,
            }
        )
        ranked = fold_rank(fold1, col)
        for weight in weights:
            blend = (1.0 - weight) * anchor_scores + weight * ranked
            metrics = metric_bundle_fast(labels, blend)
            overlap = error_overlap(labels, anchor_scores, blend)
            rows.append(
                {
                    "component": col,
                    "method": f"anchor_plus_{weight:.2f}_{col}_fold_rank",
                    "weight": float(weight),
                    "freuid_delta_vs_anchor": float(anchor_metrics["freuid_error_score"]) - float(metrics["freuid_error_score"]),
                    "apcer_delta_vs_anchor": float(metrics["apcer_at_1pct_bpcer"]) - float(anchor_metrics["apcer_at_1pct_bpcer"]),
                    **metrics,
                    **overlap,
                }
            )
    return pd.DataFrame(rows)


def category_distribution_by_label(frame: pd.DataFrame) -> pd.DataFrame:
    fold1 = frame.loc[frame["fold"].astype(int) == 1]
    rows: list[dict[str, Any]] = []
    for col in GPC_CATEGORY_TOP5_COLUMNS:
        if col not in fold1.columns:
            continue
        for label, group in fold1.groupby("label", sort=True):
            values = group[col].dropna().to_numpy(dtype=float)
            if len(values) == 0:
                rows.append(
                    {
                        "category_score": col,
                        "label": int(label),
                        "rows": 0,
                        "mean": np.nan,
                        "median": np.nan,
                        "p90": np.nan,
                        "p95": np.nan,
                        "p99": np.nan,
                        "max": np.nan,
                    }
                )
                continue
            rows.append(
                {
                    "category_score": col,
                    "label": int(label),
                    "rows": int(len(values)),
                    "mean": float(np.mean(values)),
                    "median": float(np.median(values)),
                    "p90": float(np.quantile(values, 0.90)),
                    "p95": float(np.quantile(values, 0.95)),
                    "p99": float(np.quantile(values, 0.99)),
                    "max": float(np.max(values)),
                }
            )
    return pd.DataFrame(rows)


def add_split_metadata(frame: pd.DataFrame, split_dir: Path, data_root: Path) -> pd.DataFrame:
    split_frames = []
    for fold in sorted(int(fold) for fold in frame["fold"].unique()):
        path = split_dir / f"leave_one_type_out_fold{fold}.csv"
        if path.exists():
            split_frames.append(pd.read_csv(path, dtype={"id": str}).loc[lambda df: df["role"].eq("valid")])
    if not split_frames:
        return frame
    metadata = pd.concat(split_frames, ignore_index=True)
    train = pd.read_csv(data_root / "train_labels.csv", dtype={"id": str})
    metadata = metadata.merge(train[["id", "image_path"]], on="id", how="left", validate="one_to_one")
    columns = ["id", "type", "country", "subtype", "is_digital_normalized", "image_path"]
    return frame.merge(metadata[columns], on="id", how="left", validate="one_to_one")


def image_geometry(path: Path) -> tuple[int, int] | tuple[None, None]:
    try:
        with Image.open(path) as image:
            return int(image.width), int(image.height)
    except Exception:
        return None, None


def add_geometry(frame: pd.DataFrame, data_root: Path, image_stats_path: Path = Path("reports/image_stats.csv")) -> pd.DataFrame:
    output = frame.copy()
    if image_stats_path.exists():
        stats = pd.read_csv(image_stats_path, dtype={"id": str})
        cols = ["id", "width", "height", "aspect_ratio", "megapixels"]
        available = [col for col in cols if col in stats.columns]
        if set(cols).issubset(available):
            stats_view = stats.loc[stats["split"].astype(str).eq("train"), cols].rename(
                columns={
                    "width": "image_width",
                    "height": "image_height",
                    "aspect_ratio": "image_aspect_ratio",
                    "megapixels": "image_area_mp",
                }
            )
            return output.merge(stats_view, on="id", how="left", validate="one_to_one")

    widths: list[int | None] = []
    heights: list[int | None] = []
    for value in output.get("image_path", pd.Series([""] * len(output))).fillna("").astype(str):
        width, height = image_geometry(data_root / value)
        widths.append(width)
        heights.append(height)
    output["image_width"] = widths
    output["image_height"] = heights
    output["image_aspect_ratio"] = output["image_width"].astype(float) / output["image_height"].astype(float)
    output["image_area_mp"] = (output["image_width"].astype(float) * output["image_height"].astype(float)) / 1_000_000.0
    return output


def type_geometry_summary(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    for fold, group in frame.groupby("fold", sort=True):
        rows.append(
            {
                "fold": int(fold),
                "rows": int(len(group)),
                "type": ",".join(sorted(group["type"].dropna().astype(str).unique().tolist())[:5]),
                "positives": int((group["label"].astype(int) == 1).sum()),
                "negatives": int((group["label"].astype(int) == 0).sum()),
                "mean_width": float(group["image_width"].mean()),
                "mean_height": float(group["image_height"].mean()),
                "mean_aspect": float(group["image_aspect_ratio"].mean()),
                "p95_aspect": float(group["image_aspect_ratio"].quantile(0.95)),
                "mean_area_mp": float(group["image_area_mp"].mean()),
            }
        )
    by_fold = pd.DataFrame(rows)
    type_rows = []
    for type_name, group in frame.groupby("type", dropna=False):
        type_rows.append(
            {
                "type": str(type_name),
                "folds": ",".join(str(int(fold)) for fold in sorted(group["fold"].unique())),
                "rows": int(len(group)),
                "label_mean": float(group["label"].astype(int).mean()),
                "mean_aspect": float(group["image_aspect_ratio"].mean()),
                "mean_area_mp": float(group["image_area_mp"].mean()),
                "mean_gpc_p99_rank": float(group["gpc_p99_rank"].mean()),
                "mean_anchor_rank": float(group["anchor_rank"].mean()),
            }
        )
    return by_fold, pd.DataFrame(type_rows).sort_values(["folds", "type"])


def outlier_tables(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    fold1 = frame.loc[frame["fold"].astype(int) == 1].copy()
    method_scores = candidate_score(fold1, 0.10, gate="none")
    anchor_threshold = metric_bundle_fast(fold1["label"].to_numpy(dtype=int), fold1["anchor_score"].to_numpy(dtype=float))["threshold_at_1pct_bpcer"]
    method_threshold = metric_bundle_fast(fold1["label"].to_numpy(dtype=int), method_scores)["threshold_at_1pct_bpcer"]
    fold1["safe_candidate_score"] = method_scores
    fold1["score_delta_vs_anchor"] = fold1["safe_candidate_score"] - fold1["anchor_score"]
    anchor_pred = fold1["anchor_score"].to_numpy(dtype=float) >= float(anchor_threshold)
    method_pred = method_scores >= float(method_threshold)
    fraud = fold1["label"].to_numpy(dtype=int) == 1
    fold1["new_false_negative_for_0p10_p99"] = (~(fraud & ~anchor_pred)) & (fraud & ~method_pred)
    genuine_outliers = fold1.loc[fold1["label"].astype(int) == 0].sort_values(P99_COL, ascending=False)
    new_fns = fold1.loc[fold1["new_false_negative_for_0p10_p99"]].sort_values("score_delta_vs_anchor")
    cols = [
        "id",
        "type",
        "label",
        "anchor_score",
        "anchor_rank",
        P99_COL,
        "gpc_p99_rank",
        "safe_candidate_score",
        "score_delta_vs_anchor",
        "image_width",
        "image_height",
        "image_aspect_ratio",
        "image_area_mp",
    ]
    return genuine_outliers[cols].head(30), new_fns[cols].head(80)


def load_memory_coverage(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for item in payload:
        selected = item.get("selected_category_patch_counts", {})
        total = item.get("category_patch_counts", {})
        for category, selected_count in selected.items():
            rows.append(
                {
                    "fold": int(item["fold"]),
                    "category": category,
                    "train_category_patches": int(total.get(category, 0)),
                    "selected_memory_patches": int(selected_count),
                    "global_memory_patch_count": int(item.get("global_memory_patch_count", 0)),
                    "genuine_train_image_count": int(item.get("genuine_train_image_count", 0)),
                }
            )
    return pd.DataFrame(rows)


def write_reports(
    *,
    frame: pd.DataFrame,
    report_dir: Path,
    safe_metrics: pd.DataFrame,
    safe_overlap: pd.DataFrame,
    nested_selection: pd.DataFrame,
    nested_summary: pd.DataFrame,
    component_metrics: pd.DataFrame,
    category_distribution: pd.DataFrame,
    genuine_outliers: pd.DataFrame,
    new_fns: pd.DataFrame,
    memory_coverage: pd.DataFrame,
    fold_geometry: pd.DataFrame,
    type_geometry: pd.DataFrame,
) -> None:
    report_dir.mkdir(parents=True, exist_ok=True)
    safe_view = safe_metrics.merge(
        safe_overlap,
        on=["fold", "method", "weight", "gate"],
        how="inner",
        validate="one_to_one",
        suffixes=("", "_overlap"),
    )
    fold1_anchor = safe_view[(safe_view["fold"].astype(str) == "1") & (safe_view["method"] == "anchor_only")]
    fold1_safe = safe_view[
        (safe_view["fold"].astype(str) == "1") & (safe_view["method"] == "anchor_plus_0.10_gpc_p99_fold_rank")
    ]
    fold1_best_safe = (
        safe_view[(safe_view["fold"].astype(str) == "1") & (safe_view["method"] != "anchor_only")]
        .sort_values(["freuid_error_score", "apcer_at_1pct_bpcer", "method"])
        .head(8)
    )
    component_worst = component_metrics.sort_values(["freuid_delta_vs_anchor", "apcer_delta_vs_anchor"]).head(12)
    category_gap = category_distribution.pivot(index="category_score", columns="label", values="p99").reset_index()
    if 0 in category_gap.columns and 1 in category_gap.columns:
        category_gap["fraud_minus_genuine_p99"] = category_gap[1] - category_gap[0]
        category_gap = category_gap.sort_values("fraud_minus_genuine_p99")

    lines = [
        "# E024B Fold1 Failure Diagnostic",
        "",
        "Scope: existing fold-local OOF/validation predictions only. No feature extraction, training, public inference, or submission generation was run.",
        "",
        "## Headline",
        "",
        "- Fold1 is the only fold where the strict E024B per-fold diagnostic worsens versus the E017 anchor.",
        "- The all-fold best fixed candidate `anchor_plus_0.10_gpc_p99_fold_rank` is small enough to improve combined OOF, but it adds fold1 false negatives.",
        "- The failure is primarily a global blend/operating-point issue: fold1 damage appears across p99-like and max/top1 components, while lower weights and gating reduce but do not remove the fold1 tradeoff.",
        "",
        "## Anchor Vs E024B On Fold1",
        "",
        markdown_table(pd.concat([fold1_anchor, fold1_safe], ignore_index=True)[["method", "freuid_error_score", "apcer_at_1pct_bpcer", "auc_secondary", "threshold_at_1pct_bpcer"]]),
        "",
        "## Safer Fold1 Candidates",
        "",
        markdown_table(fold1_best_safe[["method", "freuid_error_score", "apcer_at_1pct_bpcer", "auc_secondary", "new_false_negatives_vs_anchor", "recovered_anchor_false_negatives"]]),
        "",
        "## Which Component Worsens Fold1",
        "",
        markdown_table(component_worst[["component", "method", "freuid_delta_vs_anchor", "apcer_delta_vs_anchor", "freuid_error_score", "apcer_at_1pct_bpcer", "new_false_negatives_vs_anchor", "recovered_anchor_false_negatives"]], max_rows=12),
        "",
        "## Category Distance Distributions By Label",
        "",
        markdown_table(category_distribution, max_rows=30),
        "",
        "## Category P99 Gap",
        "",
        markdown_table(category_gap, max_rows=20),
        "",
        "## Genuine High-Score Outliers",
        "",
        markdown_table(genuine_outliers, max_rows=30),
        "",
        "## New False Negatives For 0.10 P99 Blend",
        "",
        markdown_table(new_fns, max_rows=80),
        "",
        "## Memory Category Coverage",
        "",
        markdown_table(memory_coverage[memory_coverage["fold"].astype(int) == 1], max_rows=20),
        "",
        "## Fold Type And Geometry Differences",
        "",
        markdown_table(fold_geometry, max_rows=10),
        "",
        "## Type Geometry Summary",
        "",
        markdown_table(type_geometry, max_rows=20),
    ]
    (report_dir / "fold1_failure_diagnostic.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    safe_all = safe_view[safe_view["fold"].astype(str) == "all"].sort_values(
        ["freuid_error_score", "apcer_at_1pct_bpcer", "audet", "method"]
    )
    safe_lines = [
        "# E024B Safer Fixed Blend Diagnostic",
        "",
        "Scope: existing OOF predictions only. Candidate grid uses weights `0.03`, `0.05`, `0.07`, and `0.10`, plus low-risk protection gates.",
        "",
        "## All-Fold Ranking",
        "",
        markdown_table(safe_all[["method", "weight", "gate", "freuid_error_score", "audet", "apcer_at_1pct_bpcer", "auc_secondary"]], max_rows=30),
        "",
        "## Fold-Level Metrics For Top All-Fold Candidates",
        "",
    ]
    top_methods = safe_all.head(8)["method"].tolist()
    safe_lines.append(
        markdown_table(
            safe_view[safe_view["method"].isin(top_methods)].sort_values(["method", "fold"])[
                [
                    "method",
                    "fold",
                    "freuid_error_score",
                    "apcer_at_1pct_bpcer",
                    "new_false_negatives_vs_anchor",
                    "recovered_anchor_false_negatives",
                ]
            ],
            max_rows=80,
        )
    )
    (report_dir / "safe_blend_oof_diagnostic.md").write_text("\n".join(safe_lines) + "\n", encoding="utf-8")

    nested_lines = [
        "# E024B Nested Blend Validation",
        "",
        "For each held-out fold, the candidate was selected on the other four folds and evaluated on the held-out fold.",
        "",
        "## Nested Selection",
        "",
        markdown_table(nested_selection, max_rows=20),
        "",
        "## Nested OOF Summary",
        "",
        markdown_table(nested_summary, max_rows=10),
        "",
        f"- E017 baseline FREUID reference: `{BASELINE_E017_FREUID:.6f}`",
        f"- Nested beats E017: `{bool(float(nested_summary['freuid_error_score'].iloc[0]) < BASELINE_E017_FREUID)}`",
    ]
    (report_dir / "nested_blend_validation.md").write_text("\n".join(nested_lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnose E024B fold1 damage and evaluate safer OOF-only blends.")
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--prediction-dir", type=Path, default=Path("outputs/predictions") / E024B_LABEL)
    parser.add_argument("--report-dir", type=Path, default=Path("reports") / E024B_LABEL)
    parser.add_argument("--anomaly-dir", type=Path, default=Path("outputs/anomaly") / E024B_LABEL)
    parser.add_argument("--split-dir", type=Path, default=Path("outputs/splits"))
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--prefer-anchor", choices=["e017", "compact"], default="e017")
    args = parser.parse_args()

    folds = tuple(int(fold) for fold in args.folds)
    frame = load_merged_frame(args.prediction_dir, folds, args.prefer_anchor)
    frame = add_split_metadata(frame, args.split_dir, args.data_root)
    frame = add_geometry(frame, args.data_root)

    weights = (0.03, 0.05, 0.07, 0.10)
    gates = ("none", "p99_ge_0p50", "protect_anchor_low20_p99_ge_0p50")
    candidates = candidate_grid(weights, gates)
    safe_metrics, safe_overlap = evaluate_candidates(frame, candidates)
    nested_candidates = candidate_grid(weights, ("none",))
    nested_selection, nested_summary = nested_select(frame, nested_candidates)
    component_metrics = score_component_diagnostics(frame, weights)
    category_distribution = category_distribution_by_label(frame)
    genuine_outliers, new_fns = outlier_tables(frame)
    memory_coverage = load_memory_coverage(args.anomaly_dir / "generalized_memory_summary_allfold.json")
    fold_geometry, type_geometry = type_geometry_summary(frame)

    args.report_dir.mkdir(parents=True, exist_ok=True)
    safe_metrics.to_csv(args.report_dir / "safe_blend_oof_metrics.csv", index=False)
    safe_overlap.to_csv(args.report_dir / "safe_blend_oof_overlap.csv", index=False)
    nested_selection.to_csv(args.report_dir / "nested_blend_selection.csv", index=False)
    nested_summary.to_csv(args.report_dir / "nested_blend_summary.csv", index=False)
    component_metrics.to_csv(args.report_dir / "fold1_score_component_diagnostic.csv", index=False)
    category_distribution.to_csv(args.report_dir / "fold1_category_distance_by_label.csv", index=False)
    genuine_outliers.to_csv(args.report_dir / "fold1_genuine_high_score_outliers.csv", index=False)
    new_fns.to_csv(args.report_dir / "fold1_new_false_negatives_0p10_p99.csv", index=False)
    memory_coverage.to_csv(args.report_dir / "memory_category_coverage.csv", index=False)
    fold_geometry.to_csv(args.report_dir / "fold_type_geometry_summary.csv", index=False)
    type_geometry.to_csv(args.report_dir / "type_geometry_summary.csv", index=False)

    write_reports(
        frame=frame,
        report_dir=args.report_dir,
        safe_metrics=safe_metrics,
        safe_overlap=safe_overlap,
        nested_selection=nested_selection,
        nested_summary=nested_summary,
        component_metrics=component_metrics,
        category_distribution=category_distribution,
        genuine_outliers=genuine_outliers,
        new_fns=new_fns,
        memory_coverage=memory_coverage,
        fold_geometry=fold_geometry,
        type_geometry=type_geometry,
    )

    summary = {
        "safe_blend_best": safe_metrics[safe_metrics["fold"].astype(str) == "all"]
        .sort_values(["freuid_error_score", "apcer_at_1pct_bpcer", "audet", "method"])
        .head(1)
        .to_dict(orient="records")[0],
        "nested_summary": nested_summary.to_dict(orient="records")[0],
        "reports": {
            "fold1_failure": str(args.report_dir / "fold1_failure_diagnostic.md"),
            "safe_blend": str(args.report_dir / "safe_blend_oof_diagnostic.md"),
            "nested": str(args.report_dir / "nested_blend_validation.md"),
        },
    }
    (args.report_dir / "fold1_diagnostic_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(args.report_dir / "fold1_failure_diagnostic.md")
    print(args.report_dir / "safe_blend_oof_diagnostic.md")
    print(args.report_dir / "nested_blend_validation.md")


if __name__ == "__main__":
    main()
