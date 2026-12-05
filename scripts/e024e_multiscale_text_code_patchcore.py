#!/usr/bin/env python
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from freuid.anomaly.patch_features import extract_patch_features_for_frame, load_fold_frame, load_patch_feature_cache
from freuid.anomaly.patchcore_category_memory import build_category_memory_bank
from freuid.anomaly.patchcore_fusion import error_overlap, load_preferred_anchor_scores
from freuid.pipeline import RunLogger
from scripts.e024b_fold1_diagnostic import fold_rank, markdown_table, metric_bundle_fast
from scripts.e024cd2_memory_quality_probe import CODE_COL, TEXT_COL, load_existing_e024c_frame, score_text_code_cache


EXPERIMENT_LABEL = "E024E_multiscale_text_code_patchcore"
FINAL_FEATURE_LABEL = "E024A_vanilla_patchcore_e005d_features"
FINAL_SCORE_LABEL = "E024B_generalized_patchcore_e005d_features"
GOAL_REPORT_LABEL = "E024_patchcore_overnight_goal"
E024C_BASELINE_FREUID = 0.03281090682004606
E024C_BASELINE_APCER = 0.057246226190751185
SCALE_WEIGHTS: tuple[tuple[str, float, float], ...] = (
    ("mid70_final30", 0.70, 0.30),
    ("mid50_final50", 0.50, 0.50),
    ("mid30_final70", 0.30, 0.70),
)
ANCHOR_WEIGHTS = (0.05, 0.07)


def mid_feature_path(feature_dir: Path, fold: int, split: str) -> Path:
    return feature_dir / f"fold{int(fold)}_{split}_mid_patch_features.npz"


def ensure_mid_feature_cache(
    *,
    folds: tuple[int, ...],
    feature_dir: Path,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    feature_layer: int,
    spatial_size: int,
    max_patches_per_image: int,
    force_extract: bool,
) -> pd.DataFrame:
    feature_dir.mkdir(parents=True, exist_ok=True)
    log = RunLogger(feature_dir / "mid_patch_feature_extract.log")
    rows: list[dict[str, Any]] = []
    for fold in folds:
        for split in ("train", "valid"):
            output_path = mid_feature_path(feature_dir, fold, split)
            if output_path.exists() and not force_extract:
                with np.load(output_path, allow_pickle=False) as data:
                    rows.append(
                        {
                            "fold": int(fold),
                            "split": split,
                            "output_path": str(output_path),
                            "skipped_existing": True,
                            "rows": int(len(data["ids"])),
                            "patches_per_image": int(data["patch_features"].shape[1]),
                            "feature_dim": int(data["patch_features"].shape[2]),
                            "patch_grid_shape": list(map(int, data["patch_grid_shape"][0].tolist())),
                            "feature_layer": int(data["feature_layer"][0]),
                            "spatial_size": int(data["spatial_size"][0]),
                        }
                    )
                continue
            config, frame, config_path, checkpoint_path = load_fold_frame(int(fold), split)
            log.section(f"fold{fold}_{split}_mid")
            log.item("config", config_path)
            log.item("checkpoint", checkpoint_path)
            log.item("rows", len(frame))
            summary = extract_patch_features_for_frame(
                config=config,
                checkpoint_path=checkpoint_path,
                frame=frame,
                fold=int(fold),
                split=split,
                output_path=output_path,
                batch_size=int(batch_size),
                num_workers=int(num_workers),
                device=device,
                logger=log,
                spatial_size=int(spatial_size),
                max_patches_per_image=int(max_patches_per_image),
                include_visual_stats=False,
                feature_layer=int(feature_layer),
            )
            rows.append({"fold": int(fold), "split": split, "skipped_existing": False, **summary})
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
    if device.type == "cuda":
        rows.append({"peak_gpu_memory_gb": float(torch.cuda.max_memory_allocated(device) / (1024**3))})
    summary = pd.DataFrame(rows)
    summary.to_json(feature_dir / "mid_patch_feature_extract_summary.json", orient="records", indent=2)
    log.item("summary", feature_dir / "mid_patch_feature_extract_summary.json")
    log.close()
    return summary


def load_final_text_code_scores(prediction_dir: Path, folds: tuple[int, ...]) -> pd.DataFrame:
    frames = []
    for fold in folds:
        path = prediction_dir / f"fold{int(fold)}_generalized_patchcore_scores.csv"
        if not path.exists():
            raise FileNotFoundError(path)
        frame = pd.read_csv(path, dtype={"id": str})
        required = {"id", "fold", "label", TEXT_COL, CODE_COL}
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"Final text/code score file {path} is missing columns: {sorted(missing)}")
        frames.append(
            frame[["id", "fold", "label", TEXT_COL, CODE_COL]].rename(
                columns={
                    TEXT_COL: "final_text_like_top5_distance",
                    CODE_COL: "final_code_like_top5_distance",
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def score_mid_text_code(
    *,
    folds: tuple[int, ...],
    feature_dir: Path,
    prediction_dir: Path,
    device: torch.device,
    max_memory_patches: int,
    max_memory_patches_per_category: int,
    seed: int,
    force_score: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    prediction_dir.mkdir(parents=True, exist_ok=True)
    score_frames: list[pd.DataFrame] = []
    memory_rows: list[dict[str, Any]] = []
    for fold in folds:
        output_path = prediction_dir / f"fold{int(fold)}_mid_text_code_scores.csv"
        if output_path.exists() and not force_score:
            cached = pd.read_csv(output_path, dtype={"id": str})
            score_frames.append(cached)
            memory_rows.append({"fold": int(fold), "skipped_existing_scores": True})
            continue
        train_cache = load_patch_feature_cache(mid_feature_path(feature_dir, fold, "train"))
        valid_cache = load_patch_feature_cache(mid_feature_path(feature_dir, fold, "valid"))
        memory = build_category_memory_bank(
            train_cache=train_cache,
            validation_ids=valid_cache["ids"],
            max_memory_patches=int(max_memory_patches),
            max_memory_patches_per_category=int(max_memory_patches_per_category),
            seed=int(seed),
        )
        scores = score_text_code_cache(valid_cache=valid_cache, memory_bank=memory, fold=int(fold), device=device)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        scores.to_csv(output_path, index=False)
        score_frames.append(scores)
        category_counts = memory["metadata"].get("selected_category_patch_counts", {})
        memory_rows.append(
            {
                "fold": int(fold),
                "skipped_existing_scores": False,
                "global_memory_patch_count": int(memory["metadata"].get("global_memory_patch_count", 0)),
                "text_like_memory_patches": int(category_counts.get("text_like", 0)),
                "code_like_memory_patches": int(category_counts.get("code_like", 0)),
                "feature_dim": int(memory["metadata"].get("feature_dim", 0)),
                "category_assignment": str(memory["metadata"].get("category_assignment", "")),
            }
        )
        del train_cache, valid_cache, memory, scores
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    combined = pd.concat(score_frames, ignore_index=True)
    required = {"id", "fold", "label", TEXT_COL, CODE_COL}
    missing = required - set(combined.columns)
    if missing:
        raise ValueError(f"Mid text/code scores missing columns: {sorted(missing)}")
    combined = combined[["id", "fold", "label", TEXT_COL, CODE_COL]].rename(
        columns={
            TEXT_COL: "mid_text_like_top5_distance",
            CODE_COL: "mid_code_like_top5_distance",
        }
    )
    return combined, pd.DataFrame(memory_rows)


def add_multiscale_components(frame: pd.DataFrame) -> pd.DataFrame:
    output = frame.copy()
    output["mid_text_code_raw_component"] = np.maximum(
        output["mid_text_like_top5_distance"].to_numpy(dtype=float),
        output["mid_code_like_top5_distance"].to_numpy(dtype=float),
    )
    output["final_text_code_raw_component"] = np.maximum(
        output["final_text_like_top5_distance"].to_numpy(dtype=float),
        output["final_code_like_top5_distance"].to_numpy(dtype=float),
    )
    if not np.isfinite(output["mid_text_code_raw_component"].to_numpy(dtype=float)).all():
        raise ValueError("Mid text/code component contains non-finite values.")
    if not np.isfinite(output["final_text_code_raw_component"].to_numpy(dtype=float)).all():
        raise ValueError("Final text/code component contains non-finite values.")
    output["mid_text_code_fold_rank"] = fold_rank(output, "mid_text_code_raw_component")
    output["final_text_code_fold_rank"] = fold_rank(output, "final_text_code_raw_component")
    for name, mid_weight, final_weight in SCALE_WEIGHTS:
        output[f"multiscale_{name}_component"] = (
            float(mid_weight) * output["mid_text_code_fold_rank"].to_numpy(dtype=float)
            + float(final_weight) * output["final_text_code_fold_rank"].to_numpy(dtype=float)
        )
    return output


def load_multiscale_frame(
    *,
    folds: tuple[int, ...],
    anchor: pd.DataFrame,
    final_prediction_dir: Path,
    mid_score_frame: pd.DataFrame,
    e024c_frame: pd.DataFrame,
) -> pd.DataFrame:
    final_scores = load_final_text_code_scores(final_prediction_dir, folds)
    frame = anchor.merge(final_scores, on=["id", "fold", "label"], how="inner", validate="one_to_one")
    frame = frame.merge(mid_score_frame, on=["id", "fold", "label"], how="inner", validate="one_to_one")
    frame = frame.merge(
        e024c_frame[["id", "fold", "label", "candidate_score"]].rename(columns={"candidate_score": "e024c_score"}),
        on=["id", "fold", "label"],
        how="inner",
        validate="one_to_one",
    )
    if len(frame) != len(anchor):
        raise ValueError(f"Anchor/final/mid/E024C mismatch: anchor={len(anchor)} merged={len(frame)}")
    return add_multiscale_components(frame.sort_values(["fold", "id"]).reset_index(drop=True))


def candidate_grid() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = [
        {
            "method": "anchor_only",
            "scale_blend": "anchor",
            "mid_weight": 0.0,
            "final_weight": 0.0,
            "anchor_weight": 0.0,
        }
    ]
    for scale_name, mid_weight, final_weight in SCALE_WEIGHTS:
        for anchor_weight in ANCHOR_WEIGHTS:
            rows.append(
                {
                    "method": f"anchor_plus_{anchor_weight:.2f}_multiscale_{scale_name}",
                    "scale_blend": scale_name,
                    "mid_weight": float(mid_weight),
                    "final_weight": float(final_weight),
                    "anchor_weight": float(anchor_weight),
                }
            )
    return rows


def candidate_score(frame: pd.DataFrame, spec: dict[str, Any]) -> np.ndarray:
    anchor = frame["anchor_score"].to_numpy(dtype=float)
    anchor_weight = float(spec["anchor_weight"])
    if anchor_weight == 0.0:
        return anchor
    component_col = f"multiscale_{spec['scale_blend']}_component"
    if component_col not in frame.columns:
        raise ValueError(f"Missing multiscale component column: {component_col}")
    component = frame[component_col].to_numpy(dtype=float)
    return (1.0 - anchor_weight) * anchor + anchor_weight * component


def evaluate_fixed(frame: pd.DataFrame, candidates: list[dict[str, Any]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    metric_rows: list[dict[str, Any]] = []
    overlap_rows: list[dict[str, Any]] = []
    labels_all = frame["label"].to_numpy(dtype=int)
    anchor_all = frame["anchor_score"].to_numpy(dtype=float)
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
        overlap_rows.append({"fold": "all", **spec, **error_overlap(labels_all, anchor_all, scores)})
        for fold, group in frame.groupby("fold", sort=True):
            positions = frame.index.get_indexer(group.index)
            labels = group["label"].to_numpy(dtype=int)
            fold_scores = scores[positions]
            fold_metrics = metric_bundle_fast(labels, fold_scores)
            e024c_metrics = metric_bundle_fast(labels, group["e024c_score"].to_numpy(dtype=float))
            metric_rows.append(
                {
                    "fold": int(fold),
                    **spec,
                    **fold_metrics,
                    "freuid_delta_vs_e024c": float(e024c_metrics["freuid_error_score"]) - float(fold_metrics["freuid_error_score"]),
                    "apcer_delta_vs_e024c": float(fold_metrics["apcer_at_1pct_bpcer"]) - float(e024c_metrics["apcer_at_1pct_bpcer"]),
                }
            )
            overlap_rows.append({"fold": int(fold), **spec, **error_overlap(labels, group["anchor_score"].to_numpy(dtype=float), fold_scores)})
    return pd.DataFrame(metric_rows), pd.DataFrame(overlap_rows)


def nested_select(frame: pd.DataFrame, candidates: list[dict[str, Any]]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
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
            "scale_blend": str(best["scale_blend"]),
            "mid_weight": float(best["mid_weight"]),
            "final_weight": float(best["final_weight"]),
            "anchor_weight": float(best["anchor_weight"]),
        }
        heldout_mask = frame["fold"].astype(int) == heldout
        heldout_frame = frame.loc[heldout_mask].copy()
        heldout_scores = candidate_score(heldout_frame, selected)
        nested_scores[np.flatnonzero(heldout_mask.to_numpy())] = heldout_scores
        labels = heldout_frame["label"].to_numpy(dtype=int)
        heldout_metrics = metric_bundle_fast(labels, heldout_scores)
        e024c_metrics = metric_bundle_fast(labels, heldout_frame["e024c_score"].to_numpy(dtype=float))
        anchor_metrics = metric_bundle_fast(labels, heldout_frame["anchor_score"].to_numpy(dtype=float))
        rows.append(
            {
                "heldout_fold": int(heldout),
                "selected_method": selected["method"],
                "selected_scale_blend": selected["scale_blend"],
                "selected_mid_weight": selected["mid_weight"],
                "selected_final_weight": selected["final_weight"],
                "selected_anchor_weight": selected["anchor_weight"],
                "train_freuid": float(best["freuid_error_score"]),
                "heldout_freuid": float(heldout_metrics["freuid_error_score"]),
                "heldout_audet": float(heldout_metrics["audet"]),
                "heldout_apcer": float(heldout_metrics["apcer_at_1pct_bpcer"]),
                "heldout_auc": float(heldout_metrics["auc_secondary"]),
                "e024c_freuid": float(e024c_metrics["freuid_error_score"]),
                "e024c_apcer": float(e024c_metrics["apcer_at_1pct_bpcer"]),
                "anchor_freuid": float(anchor_metrics["freuid_error_score"]),
                "anchor_apcer": float(anchor_metrics["apcer_at_1pct_bpcer"]),
                "freuid_delta_vs_e024c": float(e024c_metrics["freuid_error_score"]) - float(heldout_metrics["freuid_error_score"]),
                "apcer_delta_vs_e024c": float(heldout_metrics["apcer_at_1pct_bpcer"]) - float(e024c_metrics["apcer_at_1pct_bpcer"]),
                "freuid_delta_vs_anchor": float(anchor_metrics["freuid_error_score"]) - float(heldout_metrics["freuid_error_score"]),
                "apcer_delta_vs_anchor": float(heldout_metrics["apcer_at_1pct_bpcer"]) - float(anchor_metrics["apcer_at_1pct_bpcer"]),
                **error_overlap(labels, heldout_frame["anchor_score"].to_numpy(dtype=float), heldout_scores),
            }
        )
    nested_frame = frame[["id", "fold", "label", "anchor_score", "e024c_score"]].assign(e024e_nested_score=nested_scores)
    labels = nested_frame["label"].to_numpy(dtype=int)
    nested_metrics = metric_bundle_fast(labels, nested_scores)
    e024c_metrics = metric_bundle_fast(labels, nested_frame["e024c_score"].to_numpy(dtype=float))
    anchor_metrics = metric_bundle_fast(labels, nested_frame["anchor_score"].to_numpy(dtype=float))
    summary = pd.DataFrame(
        [
            {
                "method": "nested_selected_e024e_multiscale_text_code",
                **nested_metrics,
                "e024c_freuid": float(e024c_metrics["freuid_error_score"]),
                "e024c_apcer": float(e024c_metrics["apcer_at_1pct_bpcer"]),
                "anchor_freuid": float(anchor_metrics["freuid_error_score"]),
                "anchor_apcer": float(anchor_metrics["apcer_at_1pct_bpcer"]),
                "freuid_delta_vs_e024c": float(e024c_metrics["freuid_error_score"]) - float(nested_metrics["freuid_error_score"]),
                "apcer_delta_vs_e024c": float(nested_metrics["apcer_at_1pct_bpcer"]) - float(e024c_metrics["apcer_at_1pct_bpcer"]),
                "freuid_delta_vs_anchor": float(anchor_metrics["freuid_error_score"]) - float(nested_metrics["freuid_error_score"]),
                "apcer_delta_vs_anchor": float(nested_metrics["apcer_at_1pct_bpcer"]) - float(anchor_metrics["apcer_at_1pct_bpcer"]),
                **error_overlap(labels, nested_frame["anchor_score"].to_numpy(dtype=float), nested_scores),
            }
        ]
    )
    return pd.DataFrame(rows), summary, nested_frame


def score_correlations(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    components = {
        "mid_text_code_fold_rank": frame["mid_text_code_fold_rank"].to_numpy(dtype=float),
        "final_text_code_fold_rank": frame["final_text_code_fold_rank"].to_numpy(dtype=float),
        "anchor_score": frame["anchor_score"].to_numpy(dtype=float),
        "e024c_score": frame["e024c_score"].to_numpy(dtype=float),
    }
    names = list(components)
    for left_index, left in enumerate(names):
        for right in names[left_index + 1 :]:
            rows.append(
                {
                    "left": left,
                    "right": right,
                    "pearson": float(pd.Series(components[left]).corr(pd.Series(components[right]), method="pearson")),
                    "spearman": float(pd.Series(components[left]).corr(pd.Series(components[right]), method="spearman")),
                }
            )
    return pd.DataFrame(rows)


def decision_payload(
    *,
    fixed_metrics: pd.DataFrame,
    nested_selection: pd.DataFrame,
    nested_summary: pd.DataFrame,
    runtime_seconds: float,
    feature_summary: pd.DataFrame,
    memory_summary: pd.DataFrame,
    feature_layer: int,
    spatial_size: int,
) -> dict[str, Any]:
    summary = nested_summary.iloc[0]
    fixed = fixed_metrics.loc[fixed_metrics["fold"].astype(str).eq("all")].sort_values(
        ["freuid_error_score", "apcer_at_1pct_bpcer", "audet", "method"]
    )
    best_fixed = fixed.iloc[0]
    nested_beats_e024c = float(summary["freuid_error_score"]) < E024C_BASELINE_FREUID
    nested_apcer_ok = float(summary["apcer_at_1pct_bpcer"]) <= E024C_BASELINE_APCER + 1e-12
    fold1 = nested_selection.loc[nested_selection["heldout_fold"].astype(int).eq(1)].iloc[0]
    fold4 = nested_selection.loc[nested_selection["heldout_fold"].astype(int).eq(4)].iloc[0]
    fold1_ok = bool(float(fold1["freuid_delta_vs_e024c"]) >= -1e-12 and float(fold1["apcer_delta_vs_e024c"]) <= 1e-12)
    fold4_ok = bool(float(fold4["freuid_delta_vs_e024c"]) >= -1e-12 and float(fold4["apcer_delta_vs_e024c"]) <= 1e-12)
    no_fold_apcer_worse = bool((nested_selection["apcer_delta_vs_e024c"].astype(float) <= 1e-12).all())
    promoted = bool(nested_beats_e024c and nested_apcer_ok and fold1_ok and fold4_ok and no_fold_apcer_worse)
    if promoted:
        decision = "promote_nested_oof_candidate"
        next_action = "Run public-transfer sanity before generating exactly one public E024E candidate."
    elif nested_beats_e024c:
        decision = "reject_nested_safety_gate"
        next_action = "Do not generate public E024E; nested OOF improves but fold/APCER safety failed."
    else:
        decision = "reject_no_nested_improvement"
        next_action = "Do not generate public E024E; keep E024C as the accepted PatchCore candidate."
    feature_rows = feature_summary.loc[feature_summary.get("output_path", pd.Series(dtype=object)).notna()] if not feature_summary.empty else feature_summary
    return {
        "decision": decision,
        "checks": {
            "nested_oof_beats_e024c": nested_beats_e024c,
            "nested_apcer_not_worse_than_e024c": nested_apcer_ok,
            "fold1_not_worse_than_e024c": fold1_ok,
            "fold4_not_worse_than_e024c": fold4_ok,
            "no_heldout_fold_apcer_worse_than_e024c": no_fold_apcer_worse,
        },
        "best_fixed_method": str(best_fixed["method"]),
        "best_fixed_freuid": float(best_fixed["freuid_error_score"]),
        "best_fixed_apcer": float(best_fixed["apcer_at_1pct_bpcer"]),
        "nested_freuid": float(summary["freuid_error_score"]),
        "nested_apcer": float(summary["apcer_at_1pct_bpcer"]),
        "nested_delta_vs_e024c": float(summary["freuid_delta_vs_e024c"]),
        "runtime_seconds": float(runtime_seconds),
        "feature_layer": int(feature_layer),
        "mid_spatial_size": int(spatial_size),
        "mid_feature_files": int(len(feature_rows)),
        "mid_feature_total_gb": float(sum(Path(path).stat().st_size for path in feature_rows["output_path"].astype(str) if Path(path).exists()) / (1024**3))
        if not feature_rows.empty and "output_path" in feature_rows.columns
        else 0.0,
        "mid_memory_scored_folds": int((~memory_summary.get("skipped_existing_scores", pd.Series(dtype=bool)).astype(bool)).sum())
        if not memory_summary.empty
        else 0,
        "next_action": next_action,
    }


def write_report(
    *,
    report_path: Path,
    fixed_metrics: pd.DataFrame,
    fixed_overlap: pd.DataFrame,
    nested_selection: pd.DataFrame,
    nested_summary: pd.DataFrame,
    correlation: pd.DataFrame,
    feature_summary: pd.DataFrame,
    memory_summary: pd.DataFrame,
    decision: dict[str, Any],
) -> None:
    fixed = fixed_metrics.merge(
        fixed_overlap,
        on=["fold", "method", "scale_blend", "mid_weight", "final_weight", "anchor_weight"],
        how="inner",
        validate="one_to_one",
    )
    all_view = fixed.loc[fixed["fold"].astype(str).eq("all")].sort_values(
        ["freuid_error_score", "apcer_at_1pct_bpcer", "audet", "method"]
    )
    top_methods = set(all_view.head(10)["method"].astype(str))
    fold_view = fixed.loc[fixed["method"].isin(top_methods)].sort_values(["method", "fold"])
    lines = [
        "# E024E Multiscale Text/Code PatchCore",
        "",
        "Scope: local OOF-only multiscale PatchCore using E005d frozen features. The mid cache is extracted from an intermediate EfficientNetV2-S feature block, final text/code distances reuse existing E024B score CSVs, and fusion is evaluated only by fixed/nested OOF validation. No neural training, fine-tuning, public inference, submission generation, raw image export, crop export, mask export, heatmap export, or public-LB tuning was run.",
        "",
        f"- decision: `{decision['decision']}`",
        f"- mid feature layer: `features[0:{decision['feature_layer'] + 1}]`, spatial grid `{decision['mid_spatial_size']}x{decision['mid_spatial_size']}`",
        f"- nested FREUID/APCER: `{decision['nested_freuid']:.9f}`/`{decision['nested_apcer']:.9f}`",
        f"- nested FREUID delta vs E024C: `{decision['nested_delta_vs_e024c']:.9f}`",
        f"- best fixed method: `{decision['best_fixed_method']}` FREUID/APCER `{decision['best_fixed_freuid']:.9f}`/`{decision['best_fixed_apcer']:.9f}`",
        f"- mid feature cache total GB: `{decision['mid_feature_total_gb']:.3f}`",
        f"- runtime seconds: `{decision['runtime_seconds']:.2f}`",
        f"- next action: {decision['next_action']}",
        "",
        "## Decision Checks",
        "",
        markdown_table(pd.DataFrame([decision["checks"]])),
        "",
        "## Candidate Grid",
        "",
        "- multiscale components: `0.70 * mid_text_code + 0.30 * final_text_code`, `0.50/0.50`, `0.30/0.70`.",
        "- anchor fusion weights: `0.05`, `0.07`.",
        "- scale components are fold-rank normalized before multiscale combination so mid/final cosine distances are not compared on incompatible raw units.",
        "",
        "## Nested OOF Summary",
        "",
        markdown_table(nested_summary, max_rows=10),
        "",
        "## Nested Held-Out Fold Metrics",
        "",
        markdown_table(nested_selection, max_rows=20),
        "",
        "## Fixed All-Fold Metrics",
        "",
        markdown_table(
            all_view[
                [
                    "method",
                    "scale_blend",
                    "mid_weight",
                    "final_weight",
                    "anchor_weight",
                    "freuid_error_score",
                    "audet",
                    "apcer_at_1pct_bpcer",
                    "auc_secondary",
                    "freuid_delta_vs_e024c",
                    "apcer_delta_vs_e024c",
                ]
            ],
            max_rows=20,
        ),
        "",
        "## Per-Fold Metrics For Top Candidates",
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
                    "freuid_delta_vs_e024c",
                    "apcer_delta_vs_e024c",
                    "recovered_anchor_false_negatives",
                    "new_false_negatives_vs_anchor",
                ]
            ],
            max_rows=100,
        ),
        "",
        "## Component Correlations",
        "",
        markdown_table(correlation, max_rows=20),
        "",
        "## Mid Feature Extraction Summary",
        "",
        markdown_table(feature_summary, max_rows=20),
        "",
        "## Mid Memory/Score Summary",
        "",
        markdown_table(memory_summary, max_rows=20),
    ]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_experiment(args: argparse.Namespace) -> None:
    started = time.perf_counter()
    folds = tuple(int(fold) for fold in args.folds)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    feature_summary = ensure_mid_feature_cache(
        folds=folds,
        feature_dir=args.mid_feature_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device=device,
        feature_layer=args.mid_feature_layer,
        spatial_size=args.mid_spatial_size,
        max_patches_per_image=args.mid_max_patches_per_image,
        force_extract=bool(args.force_extract),
    )
    mid_scores, memory_summary = score_mid_text_code(
        folds=folds,
        feature_dir=args.mid_feature_dir,
        prediction_dir=args.prediction_dir,
        device=device,
        max_memory_patches=args.max_memory_patches,
        max_memory_patches_per_category=args.max_memory_patches_per_category,
        seed=args.seed,
        force_score=bool(args.force_score),
    )
    anchor, anchor_info = load_preferred_anchor_scores(folds, prefer_e017=args.prefer_anchor == "e017")
    e024c_frame = load_existing_e024c_frame(args.final_prediction_dir, folds, anchor)
    frame = load_multiscale_frame(
        folds=folds,
        anchor=anchor,
        final_prediction_dir=args.final_prediction_dir,
        mid_score_frame=mid_scores,
        e024c_frame=e024c_frame,
    )
    candidates = candidate_grid()
    fixed_metrics, fixed_overlap = evaluate_fixed(frame, candidates)
    nested_selection, nested_summary, nested_scores = nested_select(frame, candidates)
    correlation = score_correlations(frame)
    runtime_seconds = time.perf_counter() - started
    decision = decision_payload(
        fixed_metrics=fixed_metrics,
        nested_selection=nested_selection,
        nested_summary=nested_summary,
        runtime_seconds=runtime_seconds,
        feature_summary=feature_summary,
        memory_summary=memory_summary,
        feature_layer=args.mid_feature_layer,
        spatial_size=args.mid_spatial_size,
    )
    decision["anchor_info"] = anchor_info
    decision["final_score_dir"] = str(args.final_prediction_dir)

    args.report_dir.mkdir(parents=True, exist_ok=True)
    fixed_metrics.to_csv(args.report_dir / "e024e_fixed_candidate_metrics.csv", index=False)
    fixed_overlap.to_csv(args.report_dir / "e024e_fixed_candidate_overlap.csv", index=False)
    nested_selection.to_csv(args.report_dir / "e024e_nested_selection.csv", index=False)
    nested_summary.to_csv(args.report_dir / "e024e_nested_summary.csv", index=False)
    nested_scores.to_csv(args.report_dir / "e024e_nested_oof_scores.csv", index=False)
    correlation.to_csv(args.report_dir / "e024e_component_correlations.csv", index=False)
    feature_summary.to_csv(args.report_dir / "e024e_mid_feature_summary.csv", index=False)
    memory_summary.to_csv(args.report_dir / "e024e_mid_memory_summary.csv", index=False)
    (args.report_dir / "e024e_decision.json").write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    report_path = args.report_dir / "e024e_multiscale_text_code_patchcore.md"
    write_report(
        report_path=report_path,
        fixed_metrics=fixed_metrics,
        fixed_overlap=fixed_overlap,
        nested_selection=nested_selection,
        nested_summary=nested_summary,
        correlation=correlation,
        feature_summary=feature_summary,
        memory_summary=memory_summary,
        decision=decision,
    )
    print(report_path)
    print(decision["decision"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run E024E multiscale text/code PatchCore OOF validation.")
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--mid-feature-dir", type=Path, default=Path("outputs/anomaly") / EXPERIMENT_LABEL)
    parser.add_argument("--final-prediction-dir", type=Path, default=Path("outputs/predictions") / FINAL_SCORE_LABEL)
    parser.add_argument("--prediction-dir", type=Path, default=Path("outputs/predictions") / EXPERIMENT_LABEL)
    parser.add_argument("--report-dir", type=Path, default=Path("reports") / GOAL_REPORT_LABEL)
    parser.add_argument("--mid-feature-layer", type=int, default=4)
    parser.add_argument("--mid-spatial-size", type=int, default=12)
    parser.add_argument("--mid-max-patches-per-image", type=int, default=144)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-memory-patches", type=int, default=100000)
    parser.add_argument("--max-memory-patches-per-category", type=int, default=30000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--prefer-anchor", choices=["e017", "compact"], default="e017")
    parser.add_argument("--force-extract", action="store_true")
    parser.add_argument("--force-score", action="store_true")
    return parser.parse_args()


def main() -> None:
    run_experiment(parse_args())


if __name__ == "__main__":
    main()
