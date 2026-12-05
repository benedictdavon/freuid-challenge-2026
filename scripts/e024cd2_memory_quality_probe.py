#!/usr/bin/env python
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from freuid.anomaly.patch_features import load_patch_feature_cache
from freuid.anomaly.patchcore_categories import CATEGORY_NAMES, assign_patch_categories
from freuid.anomaly.patchcore_category_memory import build_category_memory_bank
from freuid.anomaly.patchcore_category_scoring import generalized_pooled_scores
from freuid.anomaly.patchcore_fusion import error_overlap, load_preferred_anchor_scores, rank01
from scripts.e024b_fold1_diagnostic import markdown_table, metric_bundle_fast
from scripts.e024c2_text_code_oof_squeeze import CODE_COL, E024C_BASELINE_FREUID, TEXT_COL


EXPERIMENT_LABEL = "E024CD2_memory_quality_probe"
FEATURE_LABEL = "E024A_vanilla_patchcore_e005d_features"
E024B_LABEL = "E024B_generalized_patchcore_e005d_features"
E024C_WEIGHT = 0.05
E024C_BASELINE_APCER = 0.057246226190751185
TEXT_INDEX = CATEGORY_NAMES.index("text_like")
CODE_INDEX = CATEGORY_NAMES.index("code_like")
VARIANT_ORDER = (
    "all_genuine",
    "confident_genuine",
    "type_balanced_genuine",
    "type_balanced_confident_genuine",
)


@dataclass(frozen=True)
class MemoryVariant:
    name: str
    confident: bool
    type_balanced: bool
    description: str


VARIANTS = {
    "all_genuine": MemoryVariant(
        name="all_genuine",
        confident=False,
        type_balanced=False,
        description="All fold-train genuine rows; control baseline for E024C memory quality.",
    ),
    "confident_genuine": MemoryVariant(
        name="confident_genuine",
        confident=True,
        type_balanced=False,
        description="Genuine rows whose all-fold E017 OOF anchor score is in the lower quantile for the fold train cache.",
    ),
    "type_balanced_genuine": MemoryVariant(
        name="type_balanced_genuine",
        confident=False,
        type_balanced=True,
        description="All genuine rows, sampled to equal image counts per type/group before memory patch sampling.",
    ),
    "type_balanced_confident_genuine": MemoryVariant(
        name="type_balanced_confident_genuine",
        confident=True,
        type_balanced=True,
        description="Lower-quantile genuine rows selected within each type/group, then sampled to equal type/group counts.",
    ),
}


def subset_cache_rows(cache: dict[str, np.ndarray], row_indices: np.ndarray) -> dict[str, np.ndarray]:
    total_rows = len(cache["ids"])
    selected = np.asarray(row_indices, dtype=np.int64)
    if len(selected) == total_rows and np.array_equal(selected, np.arange(total_rows, dtype=np.int64)):
        return cache
    output: dict[str, np.ndarray] = {}
    for key, value in cache.items():
        if isinstance(value, np.ndarray) and value.shape[:1] == (total_rows,):
            output[key] = value[selected]
        else:
            output[key] = value
    return output


def load_cache_ids(path: Path) -> np.ndarray:
    with np.load(path, allow_pickle=False) as data:
        return data["ids"]


def _anchor_scores_for_ids(ids: np.ndarray, anchor_by_id: dict[str, float]) -> np.ndarray:
    missing = [str(value) for value in ids if str(value) not in anchor_by_id]
    if missing:
        raise ValueError(f"Missing all-fold E017 anchor scores for {len(missing)} train ids; sample={missing[:5]}")
    return np.asarray([anchor_by_id[str(value)] for value in ids], dtype=float)


def select_memory_indices(
    cache: dict[str, np.ndarray],
    *,
    variant: MemoryVariant,
    anchor_by_id: dict[str, float],
    confident_quantile: float,
    seed: int,
    fold: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    ids = np.asarray(cache["ids"]).astype(str)
    labels = np.asarray(cache["labels"]).astype(int)
    types = np.asarray(cache.get("type_or_group", np.asarray(["unknown"] * len(ids)))).astype(str)
    anchor_scores = _anchor_scores_for_ids(ids, anchor_by_id)
    base_mask = labels == 0
    if not base_mask.any():
        raise ValueError("Memory-quality probe requires at least one genuine train row.")

    confident_threshold: float | None = None
    if variant.confident and not variant.type_balanced:
        confident_threshold = float(np.quantile(anchor_scores[base_mask], float(confident_quantile)))
        base_mask = base_mask & (anchor_scores <= confident_threshold)

    rng = np.random.default_rng(int(seed) + int(fold) * 1009 + sum(ord(ch) for ch in variant.name))
    selected_parts: list[np.ndarray] = []
    type_rows: list[dict[str, Any]] = []
    for type_name in sorted(np.unique(types[base_mask]).tolist()):
        type_mask = base_mask & (types == type_name)
        type_indices = np.flatnonzero(type_mask)
        if variant.confident and variant.type_balanced:
            threshold = float(np.quantile(anchor_scores[type_indices], float(confident_quantile)))
            type_indices = type_indices[anchor_scores[type_indices] <= threshold]
        else:
            threshold = confident_threshold
        selected_parts.append(type_indices)
        type_rows.append(
            {
                "type": str(type_name),
                "eligible_rows": int(type_mask.sum()),
                "post_confidence_rows": int(len(type_indices)),
                "confidence_threshold": None if threshold is None else float(threshold),
                "anchor_score_mean": float(np.mean(anchor_scores[type_indices])) if len(type_indices) else float("nan"),
                "anchor_score_p90": float(np.quantile(anchor_scores[type_indices], 0.90)) if len(type_indices) else float("nan"),
            }
        )

    if not selected_parts:
        raise ValueError(f"Variant {variant.name} selected no rows.")
    if variant.type_balanced:
        non_empty = [part for part in selected_parts if len(part) > 0]
        if not non_empty:
            raise ValueError(f"Variant {variant.name} selected no non-empty type groups.")
        target = min(len(part) for part in non_empty)
        balanced_parts = []
        for part in selected_parts:
            if len(part) == 0:
                continue
            if len(part) > target:
                balanced_parts.append(np.sort(rng.choice(part, size=target, replace=False)))
            else:
                balanced_parts.append(np.sort(part))
        selected = np.sort(np.concatenate(balanced_parts).astype(np.int64))
    else:
        selected = np.sort(np.concatenate(selected_parts).astype(np.int64))

    selected_scores = anchor_scores[selected]
    selected_types = pd.Series(types[selected]).value_counts().sort_index().to_dict()
    summary = {
        "variant": variant.name,
        "fold": int(fold),
        "selected_rows": int(len(selected)),
        "train_rows": int(len(ids)),
        "confident_quantile": float(confident_quantile) if variant.confident else None,
        "global_confidence_threshold": confident_threshold,
        "anchor_score_mean": float(np.mean(selected_scores)),
        "anchor_score_median": float(np.median(selected_scores)),
        "anchor_score_p90": float(np.quantile(selected_scores, 0.90)),
        "anchor_score_max": float(np.max(selected_scores)),
        "selected_type_counts": {str(key): int(value) for key, value in selected_types.items()},
        "type_rows": type_rows,
    }
    return selected, summary


def _nearest_cosine_distance(patches: np.ndarray, memory: torch.Tensor, *, device: torch.device) -> np.ndarray:
    if len(patches) == 0:
        return np.asarray([], dtype=np.float32)
    patch_tensor = torch.as_tensor(patches, dtype=torch.float32, device=device)
    memory_tensor = memory.to(device=device, dtype=torch.float32)
    patch_tensor = torch.nn.functional.normalize(patch_tensor, p=2, dim=1, eps=1e-12)
    memory_tensor = torch.nn.functional.normalize(memory_tensor, p=2, dim=1, eps=1e-12)
    distances = 1.0 - torch.max(patch_tensor @ memory_tensor.T, dim=1).values
    return distances.detach().cpu().numpy().astype(np.float32)


def _category_top5_score(
    patches: np.ndarray,
    *,
    category_name: str,
    memory_bank: dict[str, Any],
    device: torch.device,
) -> float:
    memory = memory_bank["category_memory"].get(category_name)
    if memory is None or memory.numel() == 0:
        memory = memory_bank["global_memory"]
    distances = _nearest_cosine_distance(patches, memory, device=device)
    if len(distances) == 0:
        return float("nan")
    return float(generalized_pooled_scores(distances)["gpc_top5pct_mean_distance"])


def score_text_code_cache(
    *,
    valid_cache: dict[str, np.ndarray],
    memory_bank: dict[str, Any],
    fold: int,
    device: torch.device,
) -> pd.DataFrame:
    ids = np.asarray(valid_cache["ids"]).astype(str)
    labels = np.asarray(valid_cache["labels"]).astype(int)
    features = np.asarray(valid_cache["patch_features"], dtype=np.float32)
    patch_indices = np.asarray(valid_cache["patch_indices"], dtype=np.int64)
    patch_grid_shape = np.asarray(valid_cache["patch_grid_shape"], dtype=np.int64)
    patch_visual_stats = np.asarray(valid_cache["patch_visual_stats"], dtype=np.float32) if "patch_visual_stats" in valid_cache else None
    categories = assign_patch_categories(patch_indices, patch_grid_shape, patch_visual_stats=patch_visual_stats)
    rows: list[dict[str, Any]] = []
    for image_index, image_id in enumerate(ids):
        started = time.time()
        error_flag = ""
        try:
            image_features = features[image_index]
            image_categories = categories[image_index]
            text_score = _category_top5_score(
                image_features[image_categories == TEXT_INDEX],
                category_name="text_like",
                memory_bank=memory_bank,
                device=device,
            )
            code_score = _category_top5_score(
                image_features[image_categories == CODE_INDEX],
                category_name="code_like",
                memory_bank=memory_bank,
                device=device,
            )
        except Exception as exc:  # pragma: no cover - CLI safeguard.
            text_score = float("nan")
            code_score = float("nan")
            error_flag = type(exc).__name__
        rows.append(
            {
                "id": str(image_id),
                "fold": int(fold),
                "label": int(labels[image_index]),
                TEXT_COL: float(text_score),
                CODE_COL: float(code_score),
                "runtime_ms": float((time.time() - started) * 1000.0),
                "error_flag": error_flag,
            }
        )
    return pd.DataFrame(rows)


def e024c_fixed_scores(score_frame: pd.DataFrame, anchor: pd.DataFrame) -> pd.DataFrame:
    merged = anchor.merge(score_frame, on=["id", "fold", "label"], how="inner", validate="one_to_one")
    if len(merged) != len(anchor):
        raise ValueError(f"Anchor/score mismatch: anchor={len(anchor)} merged={len(merged)}")
    text = merged[TEXT_COL].to_numpy(dtype=float)
    code = merged[CODE_COL].to_numpy(dtype=float)
    if not np.isfinite(text).all() or not np.isfinite(code).all():
        raise ValueError("Text/code scores contain non-finite values.")
    merged["text_code_max_raw_component"] = np.maximum(text, code)
    component_rank = np.empty(len(merged), dtype=float)
    for _, group in merged.groupby("fold", sort=True):
        positions = merged.index.get_indexer(group.index)
        component_rank[positions] = rank01(group["text_code_max_raw_component"].to_numpy(dtype=float))
    merged["text_code_max_fold_rank"] = component_rank
    merged["candidate_score"] = (1.0 - E024C_WEIGHT) * merged["anchor_score"].to_numpy(dtype=float) + E024C_WEIGHT * component_rank
    return merged.sort_values(["fold", "id"]).reset_index(drop=True)


def load_existing_e024c_frame(prediction_dir: Path, folds: tuple[int, ...], anchor: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for fold in folds:
        path = prediction_dir / f"fold{int(fold)}_generalized_patchcore_scores.csv"
        if not path.exists():
            raise FileNotFoundError(path)
        frames.append(pd.read_csv(path, dtype={"id": str})[["id", "fold", "label", TEXT_COL, CODE_COL]])
    return e024c_fixed_scores(pd.concat(frames, ignore_index=True), anchor)


def evaluate_candidate_frames(
    candidate_frames: dict[str, pd.DataFrame],
    *,
    e024c_frame: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    metric_rows: list[dict[str, Any]] = []
    overlap_rows: list[dict[str, Any]] = []
    baseline_scores = e024c_frame["candidate_score"].to_numpy(dtype=float)
    labels_all = e024c_frame["label"].to_numpy(dtype=int)
    baseline_metrics = metric_bundle_fast(labels_all, baseline_scores)
    metric_rows.append({"variant": "e024c_existing_baseline", "fold": "all", **baseline_metrics})
    overlap_rows.append({"variant": "e024c_existing_baseline", "fold": "all", **error_overlap(labels_all, baseline_scores, baseline_scores)})
    for fold, group in e024c_frame.groupby("fold", sort=True):
        labels = group["label"].to_numpy(dtype=int)
        scores = group["candidate_score"].to_numpy(dtype=float)
        metric_rows.append({"variant": "e024c_existing_baseline", "fold": int(fold), **metric_bundle_fast(labels, scores)})
        overlap_rows.append({"variant": "e024c_existing_baseline", "fold": int(fold), **error_overlap(labels, scores, scores)})

    for variant, frame in candidate_frames.items():
        aligned = e024c_frame[["id", "fold", "label", "candidate_score"]].rename(columns={"candidate_score": "e024c_score"}).merge(
            frame[["id", "fold", "label", "candidate_score"]],
            on=["id", "fold", "label"],
            how="inner",
            validate="one_to_one",
        )
        if len(aligned) != len(e024c_frame):
            raise ValueError(f"E024C/candidate mismatch for {variant}: {len(e024c_frame)} vs {len(aligned)}")
        labels = aligned["label"].to_numpy(dtype=int)
        baseline = aligned["e024c_score"].to_numpy(dtype=float)
        candidate = aligned["candidate_score"].to_numpy(dtype=float)
        metrics = metric_bundle_fast(labels, candidate)
        baseline_all = metric_bundle_fast(labels, baseline)
        metric_rows.append(
            {
                "variant": variant,
                "fold": "all",
                **metrics,
                "freuid_delta_vs_e024c": float(baseline_all["freuid_error_score"]) - float(metrics["freuid_error_score"]),
                "apcer_delta_vs_e024c": float(metrics["apcer_at_1pct_bpcer"]) - float(baseline_all["apcer_at_1pct_bpcer"]),
            }
        )
        overlap_rows.append({"variant": variant, "fold": "all", **error_overlap(labels, baseline, candidate)})
        for fold, group in aligned.groupby("fold", sort=True):
            labels = group["label"].to_numpy(dtype=int)
            baseline = group["e024c_score"].to_numpy(dtype=float)
            candidate = group["candidate_score"].to_numpy(dtype=float)
            metrics = metric_bundle_fast(labels, candidate)
            baseline_metrics = metric_bundle_fast(labels, baseline)
            metric_rows.append(
                {
                    "variant": variant,
                    "fold": int(fold),
                    **metrics,
                    "freuid_delta_vs_e024c": float(baseline_metrics["freuid_error_score"]) - float(metrics["freuid_error_score"]),
                    "apcer_delta_vs_e024c": float(metrics["apcer_at_1pct_bpcer"]) - float(baseline_metrics["apcer_at_1pct_bpcer"]),
                }
            )
            overlap_rows.append({"variant": variant, "fold": int(fold), **error_overlap(labels, baseline, candidate)})
    return pd.DataFrame(metric_rows), pd.DataFrame(overlap_rows)


def nested_select_variants(candidate_frames: dict[str, pd.DataFrame], e024c_frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    base = e024c_frame[["id", "fold", "label", "candidate_score"]].rename(columns={"candidate_score": "e024c_score"})
    for variant, frame in candidate_frames.items():
        base = base.merge(
            frame[["id", "fold", "label", "candidate_score"]].rename(columns={"candidate_score": variant}),
            on=["id", "fold", "label"],
            how="inner",
            validate="one_to_one",
        )
    folds = sorted(int(fold) for fold in base["fold"].unique())
    selection_rows: list[dict[str, Any]] = []
    nested_scores = np.empty(len(base), dtype=float)
    for heldout in folds:
        train = base.loc[base["fold"].astype(int) != heldout]
        train_rows = []
        for variant in candidate_frames:
            train_rows.append(
                {
                    "variant": variant,
                    **metric_bundle_fast(train["label"].to_numpy(dtype=int), train[variant].to_numpy(dtype=float)),
                }
            )
        best = pd.DataFrame(train_rows).sort_values(["freuid_error_score", "apcer_at_1pct_bpcer", "audet", "variant"]).iloc[0]
        selected_variant = str(best["variant"])
        heldout_mask = base["fold"].astype(int) == heldout
        heldout_frame = base.loc[heldout_mask]
        heldout_scores = heldout_frame[selected_variant].to_numpy(dtype=float)
        nested_scores[np.flatnonzero(heldout_mask.to_numpy())] = heldout_scores
        heldout_metrics = metric_bundle_fast(heldout_frame["label"].to_numpy(dtype=int), heldout_scores)
        e024c_metrics = metric_bundle_fast(heldout_frame["label"].to_numpy(dtype=int), heldout_frame["e024c_score"].to_numpy(dtype=float))
        selection_rows.append(
            {
                "heldout_fold": int(heldout),
                "selected_variant": selected_variant,
                "train_freuid": float(best["freuid_error_score"]),
                "heldout_freuid": float(heldout_metrics["freuid_error_score"]),
                "heldout_audet": float(heldout_metrics["audet"]),
                "heldout_apcer": float(heldout_metrics["apcer_at_1pct_bpcer"]),
                "heldout_auc": float(heldout_metrics["auc_secondary"]),
                "e024c_freuid": float(e024c_metrics["freuid_error_score"]),
                "e024c_apcer": float(e024c_metrics["apcer_at_1pct_bpcer"]),
                "freuid_delta_vs_e024c": float(e024c_metrics["freuid_error_score"]) - float(heldout_metrics["freuid_error_score"]),
                "apcer_delta_vs_e024c": float(heldout_metrics["apcer_at_1pct_bpcer"]) - float(e024c_metrics["apcer_at_1pct_bpcer"]),
                **error_overlap(
                    heldout_frame["label"].to_numpy(dtype=int),
                    heldout_frame["e024c_score"].to_numpy(dtype=float),
                    heldout_scores,
                ),
            }
        )
    nested_frame = base[["id", "fold", "label", "e024c_score"]].assign(e024cd2_nested_score=nested_scores)
    labels = nested_frame["label"].to_numpy(dtype=int)
    nested_metrics = metric_bundle_fast(labels, nested_scores)
    e024c_metrics = metric_bundle_fast(labels, nested_frame["e024c_score"].to_numpy(dtype=float))
    summary = pd.DataFrame(
        [
            {
                "method": "nested_selected_e024cd2_memory_quality",
                **nested_metrics,
                "e024c_freuid": float(e024c_metrics["freuid_error_score"]),
                "e024c_apcer": float(e024c_metrics["apcer_at_1pct_bpcer"]),
                "freuid_delta_vs_e024c": float(e024c_metrics["freuid_error_score"]) - float(nested_metrics["freuid_error_score"]),
                "apcer_delta_vs_e024c": float(nested_metrics["apcer_at_1pct_bpcer"]) - float(e024c_metrics["apcer_at_1pct_bpcer"]),
                **error_overlap(labels, nested_frame["e024c_score"].to_numpy(dtype=float), nested_scores),
            }
        ]
    )
    return pd.DataFrame(selection_rows), summary, nested_frame


def decision_payload(metrics: pd.DataFrame, nested_selection: pd.DataFrame, nested_summary: pd.DataFrame, runtime_seconds: float) -> dict[str, Any]:
    fixed = metrics.loc[~metrics["variant"].eq("e024c_existing_baseline") & metrics["fold"].astype(str).eq("all")].sort_values(
        ["freuid_error_score", "apcer_at_1pct_bpcer", "audet", "variant"]
    )
    best_fixed = fixed.iloc[0]
    summary = nested_summary.iloc[0]
    nested_beats_e024c = float(summary["freuid_error_score"]) < E024C_BASELINE_FREUID
    nested_apcer_ok = float(summary["apcer_at_1pct_bpcer"]) <= E024C_BASELINE_APCER + 1e-12
    fold1 = nested_selection.loc[nested_selection["heldout_fold"].astype(int).eq(1)].iloc[0]
    fold4 = nested_selection.loc[nested_selection["heldout_fold"].astype(int).eq(4)].iloc[0]
    fold1_ok = bool(float(fold1["freuid_delta_vs_e024c"]) >= -1e-12 and float(fold1["apcer_delta_vs_e024c"]) <= 1e-12)
    fold4_ok = bool(float(fold4["freuid_delta_vs_e024c"]) >= -1e-12 and float(fold4["apcer_delta_vs_e024c"]) <= 1e-12)
    no_fold_apcer_worse = bool((nested_selection["apcer_delta_vs_e024c"].astype(float) <= 1e-12).all())
    promoted = bool(nested_beats_e024c and nested_apcer_ok and fold1_ok and fold4_ok and no_fold_apcer_worse)
    if promoted:
        decision = "promote_nested_memory_quality_candidate"
        next_action = "Run public-transfer sanity before considering exactly one public candidate."
    elif nested_beats_e024c:
        decision = "reject_nested_safety_gate"
        next_action = "Do not generate public E024C-D2; memory quality helps aggregate OOF but fails a fold/APCER safety check."
    else:
        decision = "reject_no_nested_improvement"
        next_action = "Do not generate public E024C-D2; keep E024C as the accepted PatchCore candidate."
    return {
        "decision": decision,
        "checks": {
            "nested_oof_beats_e024c": nested_beats_e024c,
            "nested_apcer_not_worse_than_e024c": nested_apcer_ok,
            "fold1_not_worse_than_e024c": fold1_ok,
            "fold4_not_worse_than_e024c": fold4_ok,
            "no_heldout_fold_apcer_worse_than_e024c": no_fold_apcer_worse,
        },
        "best_fixed_variant": str(best_fixed["variant"]),
        "best_fixed_freuid": float(best_fixed["freuid_error_score"]),
        "best_fixed_apcer": float(best_fixed["apcer_at_1pct_bpcer"]),
        "nested_freuid": float(summary["freuid_error_score"]),
        "nested_apcer": float(summary["apcer_at_1pct_bpcer"]),
        "nested_delta_vs_e024c": float(summary["freuid_delta_vs_e024c"]),
        "runtime_seconds": float(runtime_seconds),
        "next_action": next_action,
    }


def write_report(
    *,
    report_path: Path,
    metrics: pd.DataFrame,
    overlap: pd.DataFrame,
    nested_selection: pd.DataFrame,
    nested_summary: pd.DataFrame,
    memory_summary: pd.DataFrame,
    decision: dict[str, Any],
) -> None:
    all_metrics = metrics.loc[metrics["fold"].astype(str).eq("all")].sort_values(
        ["freuid_error_score", "apcer_at_1pct_bpcer", "audet", "variant"]
    )
    joined = metrics.merge(overlap, on=["variant", "fold"], how="left")
    top_variants = [variant for variant in all_metrics["variant"].tolist() if variant != "e024c_existing_baseline"][:4]
    fold_view = joined.loc[joined["variant"].isin(["e024c_existing_baseline", *top_variants])].sort_values(["variant", "fold"])
    lines = [
        "# E024C-D2 Memory Quality Probe",
        "",
        "Scope: existing E024A/E024B OOF patch feature caches only. Rebuilt fold-local genuine memory banks in RAM, scored only `text_like` and `code_like`, and applied the exact E024C formula `0.95 * E017_anchor + 0.05 * fold_rank(max(text_like, code_like))`. No feature extraction, neural training, fine-tuning, checkpoint modification, public inference, submission generation, raw image export, crop export, mask export, heatmap export, or public-LB tuning was run.",
        "",
        f"- decision: `{decision['decision']}`",
        f"- best fixed variant: `{decision['best_fixed_variant']}` FREUID/APCER `{decision['best_fixed_freuid']:.9f}`/`{decision['best_fixed_apcer']:.9f}`",
        f"- nested FREUID/APCER: `{decision['nested_freuid']:.9f}`/`{decision['nested_apcer']:.9f}`",
        f"- nested FREUID delta vs E024C: `{decision['nested_delta_vs_e024c']:.9f}`",
        f"- runtime seconds: `{decision['runtime_seconds']:.2f}`",
        f"- next action: {decision['next_action']}",
        "",
        "## Decision Checks",
        "",
        markdown_table(pd.DataFrame([decision["checks"]])),
        "",
        "## Variant Definitions",
        "",
        markdown_table(pd.DataFrame([{"variant": variant.name, "description": variant.description} for variant in VARIANTS.values()])),
        "",
        "## Fixed All-Fold Metrics",
        "",
        markdown_table(
            all_metrics[
                [
                    "variant",
                    "freuid_error_score",
                    "audet",
                    "apcer_at_1pct_bpcer",
                    "auc_secondary",
                    "freuid_delta_vs_e024c",
                    "apcer_delta_vs_e024c",
                ]
                if "freuid_delta_vs_e024c" in all_metrics.columns
                else ["variant", "freuid_error_score", "audet", "apcer_at_1pct_bpcer", "auc_secondary"]
            ],
            max_rows=20,
        ),
        "",
        "## Nested Variant Selection",
        "",
        markdown_table(nested_selection, max_rows=20),
        "",
        "## Nested OOF Summary",
        "",
        markdown_table(nested_summary, max_rows=10),
        "",
        "## Per-Fold Metrics For Top Variants",
        "",
        markdown_table(
            fold_view[
                [
                    "variant",
                    "fold",
                    "freuid_error_score",
                    "audet",
                    "apcer_at_1pct_bpcer",
                    "auc_secondary",
                    "recovered_anchor_false_negatives",
                    "new_false_negatives_vs_anchor",
                ]
            ],
            max_rows=80,
        ),
        "",
        "## Memory Selection Summary",
        "",
        markdown_table(
            memory_summary[
                [
                    "variant",
                    "fold",
                    "selected_rows",
                    "train_rows",
                    "confident_quantile",
                    "global_confidence_threshold",
                    "anchor_score_mean",
                    "anchor_score_p90",
                    "anchor_score_max",
                    "global_memory_patch_count",
                    "text_like_memory_patches",
                    "code_like_memory_patches",
                ]
            ],
            max_rows=40,
        ),
    ]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _flatten_memory_summary(selection: dict[str, Any], memory_metadata: dict[str, Any]) -> dict[str, Any]:
    selected_counts = memory_metadata.get("selected_category_patch_counts", {})
    return {
        **{key: value for key, value in selection.items() if key not in {"type_rows", "selected_type_counts"}},
        "selected_type_counts_json": json.dumps(selection.get("selected_type_counts", {}), sort_keys=True),
        "global_memory_patch_count": int(memory_metadata.get("global_memory_patch_count", 0)),
        "text_like_memory_patches": int(selected_counts.get("text_like", 0)),
        "code_like_memory_patches": int(selected_counts.get("code_like", 0)),
        "category_assignment": str(memory_metadata.get("category_assignment", "")),
    }


def run_probe(args: argparse.Namespace) -> None:
    started = time.perf_counter()
    folds = tuple(int(fold) for fold in args.folds)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    anchor, anchor_info = load_preferred_anchor_scores(folds, prefer_e017=args.prefer_anchor == "e017")
    all_anchor, _ = load_preferred_anchor_scores((0, 1, 2, 3, 4), prefer_e017=args.prefer_anchor == "e017")
    anchor_by_id = {
        str(row.id): float(row.anchor_score)
        for row in all_anchor.loc[all_anchor["label"].astype(int).eq(0), ["id", "anchor_score"]].itertuples(index=False)
    }

    args.prediction_dir.mkdir(parents=True, exist_ok=True)
    candidate_frames: dict[str, pd.DataFrame] = {}
    memory_summary_rows: list[dict[str, Any]] = []
    selected_variants = [VARIANTS[name] for name in args.variants]
    for variant in selected_variants:
        variant_frames = []
        for fold in folds:
            train_path = args.feature_dir / f"fold{fold}_train_patch_features.npz"
            valid_path = args.feature_dir / f"fold{fold}_valid_patch_features.npz"
            print(f"[{variant.name}] fold{fold}: load train cache", flush=True)
            train_cache = load_patch_feature_cache(train_path)
            selected, selection_summary = select_memory_indices(
                train_cache,
                variant=variant,
                anchor_by_id=anchor_by_id,
                confident_quantile=args.confident_quantile,
                seed=args.seed,
                fold=fold,
            )
            memory_cache = subset_cache_rows(train_cache, selected)
            validation_ids = load_cache_ids(valid_path)
            print(f"[{variant.name}] fold{fold}: build memory rows={len(selected)}", flush=True)
            memory = build_category_memory_bank(
                train_cache=memory_cache,
                validation_ids=validation_ids,
                max_memory_patches=args.max_memory_patches,
                max_memory_patches_per_category=args.max_memory_patches_per_category,
                seed=args.seed,
            )
            memory_summary_rows.append(_flatten_memory_summary(selection_summary, memory["metadata"]))
            del train_cache, memory_cache
            gc.collect()

            print(f"[{variant.name}] fold{fold}: score valid text/code", flush=True)
            valid_cache = load_patch_feature_cache(valid_path)
            scores = score_text_code_cache(valid_cache=valid_cache, memory_bank=memory, fold=fold, device=device)
            output_path = args.prediction_dir / variant.name / f"fold{fold}_text_code_scores.csv"
            output_path.parent.mkdir(parents=True, exist_ok=True)
            scores.to_csv(output_path, index=False)
            variant_frames.append(scores[["id", "fold", "label", TEXT_COL, CODE_COL]].copy())
            del valid_cache, scores, memory
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
        candidate_frames[variant.name] = e024c_fixed_scores(pd.concat(variant_frames, ignore_index=True), anchor)

    e024c_frame = load_existing_e024c_frame(args.e024b_prediction_dir, folds, anchor)
    metrics, overlap = evaluate_candidate_frames(candidate_frames, e024c_frame=e024c_frame)
    nested_selection, nested_summary, nested_scores = nested_select_variants(candidate_frames, e024c_frame)
    memory_summary = pd.DataFrame(memory_summary_rows)
    decision = decision_payload(metrics, nested_selection, nested_summary, time.perf_counter() - started)
    decision["anchor_info"] = anchor_info
    decision["confident_quantile"] = float(args.confident_quantile)

    args.report_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(args.report_dir / "e024cd2_fixed_candidate_metrics.csv", index=False)
    overlap.to_csv(args.report_dir / "e024cd2_fixed_candidate_overlap.csv", index=False)
    nested_selection.to_csv(args.report_dir / "e024cd2_nested_selection.csv", index=False)
    nested_summary.to_csv(args.report_dir / "e024cd2_nested_summary.csv", index=False)
    nested_scores.to_csv(args.report_dir / "e024cd2_nested_oof_scores.csv", index=False)
    memory_summary.to_csv(args.report_dir / "e024cd2_memory_selection_summary.csv", index=False)
    (args.report_dir / "e024cd2_decision.json").write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    report_path = args.report_dir / "e024cd2_memory_quality_probe.md"
    write_report(
        report_path=report_path,
        metrics=metrics,
        overlap=overlap,
        nested_selection=nested_selection,
        nested_summary=nested_summary,
        memory_summary=memory_summary,
        decision=decision,
    )
    print(report_path)
    print(decision["decision"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run E024C-D2 memory-quality probe using exact E024C text/code formula.")
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--feature-dir", type=Path, default=Path("outputs/anomaly") / FEATURE_LABEL)
    parser.add_argument("--e024b-prediction-dir", type=Path, default=Path("outputs/predictions") / E024B_LABEL)
    parser.add_argument("--prediction-dir", type=Path, default=Path("outputs/predictions") / EXPERIMENT_LABEL)
    parser.add_argument("--report-dir", type=Path, default=Path("reports") / "E024_patchcore_overnight_goal")
    parser.add_argument("--variants", nargs="+", choices=list(VARIANT_ORDER), default=list(VARIANT_ORDER))
    parser.add_argument("--confident-quantile", type=float, default=0.50)
    parser.add_argument("--max-memory-patches", type=int, default=100000)
    parser.add_argument("--max-memory-patches-per-category", type=int, default=30000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--prefer-anchor", choices=["e017", "compact"], default="e017")
    return parser.parse_args()


def main() -> None:
    run_probe(parse_args())


if __name__ == "__main__":
    main()
