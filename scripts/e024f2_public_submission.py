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

from freuid.anomaly.patch_features import load_patch_feature_cache
from freuid.anomaly.patchcore_category_memory import load_category_memory_bank
from freuid.anomaly.patchcore_fusion import rank01
from scripts.e024c_public_inference import (
    build_submission_stub,
    load_score_file,
    markdown_table,
    pearson,
    score_quantiles,
)
from scripts.e024f_fraud_prototype_text_code_patchcore import (
    E024B_LABEL,
    EXPERIMENT_LABEL as E024F_LABEL,
    FEATURE_LABEL,
    GOAL_REPORT_LABEL,
    PrototypeSpec,
    build_fraud_prototype_superset,
    cache_label_counts,
    ensure_fraud_train_feature_cache,
    feature_path,
    fraud_memory_for_spec,
    score_fraud_prototype_cache,
)


EXPERIMENT_LABEL = "E024F2_fold_safe_fraudproto_gating"
PUBLIC_METHOD = "fraudproto_top1000_w0p07_agree_rank_side"
PUBLIC_VARIANT = "top1000"
PUBLIC_WEIGHT = 0.07
AVAILABLE_TEST_STATUSES = {"available_local_test", "available_public_test"}


def public_fraudproto_score_path(prediction_dir: Path, variant: str, fold: int) -> Path:
    return prediction_dir / variant / f"fold{int(fold)}_public_fraudproto_scores.csv"


def score_public_fraudproto_folds(
    *,
    folds: tuple[int, ...],
    spec: PrototypeSpec,
    feature_dir: Path,
    fraud_feature_dir: Path,
    genuine_memory_dir: Path,
    prediction_dir: Path,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    train_row_batch_size: int,
    distance_batch_size: int,
    force_extract_fraud: bool,
    force_score: bool,
    keep_fraud_train_cache: bool,
) -> tuple[dict[int, pd.DataFrame], pd.DataFrame]:
    score_frames: dict[int, pd.DataFrame] = {}
    summary_rows: list[dict[str, Any]] = []
    prediction_dir.mkdir(parents=True, exist_ok=True)
    for fold in folds:
        output_path = public_fraudproto_score_path(prediction_dir, spec.name, int(fold))
        if output_path.exists() and not force_score:
            scores = pd.read_csv(output_path, dtype={"id": str})
            score_frames[int(fold)] = scores
            summary_rows.append(
                {
                    "fold": int(fold),
                    "prototype_variant": spec.name,
                    "skipped_existing_scores": True,
                    "score_path": str(output_path),
                    "rows": int(len(scores)),
                }
            )
            continue

        started = time.time()
        print(f"[E024F2 public] fold {fold}: building {spec.name} fraud prototype and scoring public cache")
        base_train_path = feature_path(feature_dir, int(fold), "train")
        base_label_counts = cache_label_counts(base_train_path)
        train_path = base_train_path
        cleanup_train_path = False
        extract_summary: dict[str, Any] = {
            "base_train_feature_cache_path": str(base_train_path),
            "base_train_feature_cache_label_counts": base_label_counts,
            "used_fraud_feature_fallback": False,
        }
        if int(base_label_counts.get(1, 0)) <= 0:
            train_path, fraud_summary = ensure_fraud_train_feature_cache(
                fold=int(fold),
                output_dir=fraud_feature_dir,
                batch_size=int(batch_size),
                num_workers=int(num_workers),
                device=device,
                force_extract=bool(force_extract_fraud),
            )
            cleanup_train_path = bool(fraud_summary.get("fraud_feature_cache_created", False)) and not keep_fraud_train_cache
            extract_summary = {
                **extract_summary,
                **fraud_summary,
                "used_fraud_feature_fallback": True,
                "fraud_feature_cache_cleanup_after_scoring": bool(cleanup_train_path),
            }

        train_cache = load_patch_feature_cache(train_path)
        public_cache = load_patch_feature_cache(feature_path(feature_dir, int(fold), "public"))
        genuine_memory = load_category_memory_bank(genuine_memory_dir / f"fold{int(fold)}_category_memory_bank.pt", device="cpu")
        superset, superset_summary = build_fraud_prototype_superset(
            train_cache=train_cache,
            genuine_memory_bank=genuine_memory,
            fold=int(fold),
            max_patches_per_category=int(spec.max_patches_per_category),
            device=device,
            train_row_batch_size=int(train_row_batch_size),
            distance_batch_size=int(distance_batch_size),
        )
        fraud_memory = fraud_memory_for_spec(superset, spec, device=device)
        scores = score_fraud_prototype_cache(
            valid_cache=public_cache,
            genuine_memory_bank=genuine_memory,
            fraud_memory=fraud_memory,
            fold=int(fold),
            device=device,
            distance_batch_size=int(distance_batch_size),
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        scores.to_csv(output_path, index=False)
        score_frames[int(fold)] = scores
        summary_rows.append(
            {
                **superset_summary,
                **extract_summary,
                "prototype_variant": spec.name,
                "max_patches_per_category": int(spec.max_patches_per_category),
                "score_path": str(output_path),
                "rows": int(len(scores)),
                "skipped_existing_scores": False,
                "seconds": float(time.time() - started),
            }
        )
        del train_cache, public_cache, genuine_memory, superset, fraud_memory, scores
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if cleanup_train_path:
            try:
                train_path.unlink(missing_ok=True)
            except TypeError:  # pragma: no cover
                if train_path.exists():
                    train_path.unlink()
    return score_frames, pd.DataFrame(summary_rows)


def build_public_fraudproto_rank_frame(prediction_dir: Path, variant: str, folds: tuple[int, ...]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for fold in folds:
        path = public_fraudproto_score_path(prediction_dir, variant, int(fold))
        if not path.exists():
            raise FileNotFoundError(path)
        scores = pd.read_csv(path, dtype={"id": str})
        required = {"id", "text_code_fraudproto_max_raw_component"}
        missing = required - set(scores.columns)
        if missing:
            raise ValueError(f"{path} missing columns: {sorted(missing)}")
        raw = scores["text_code_fraudproto_max_raw_component"].to_numpy(dtype=float)
        if not np.isfinite(raw).all():
            bad = int((~np.isfinite(raw)).sum())
            raise ValueError(f"{path} has {bad} non-finite fraud-prototype scores.")
        frames.append(
            pd.DataFrame(
                {
                    "id": scores["id"].astype(str),
                    f"{variant}_fraudproto_raw_fold{int(fold)}": raw,
                    f"{variant}_fraudproto_rank_fold{int(fold)}": rank01(raw),
                }
            )
        )
    merged = frames[0]
    for frame in frames[1:]:
        merged = merged.merge(frame, on="id", how="inner", validate="one_to_one")
    rank_cols = [f"{variant}_fraudproto_rank_fold{int(fold)}" for fold in folds]
    merged[f"e024f2_{variant}_fraudproto_rank"] = merged[rank_cols].mean(axis=1)
    return merged


def build_public_e024f2_predictions(
    *,
    e024c_predictions_path: Path,
    fraudproto_ranks: pd.DataFrame,
    output_path: Path,
    variant: str = PUBLIC_VARIANT,
    weight: float = PUBLIC_WEIGHT,
) -> pd.DataFrame:
    e024c = pd.read_csv(e024c_predictions_path, dtype={"id": str})
    required = {"id", "score", "e017_anchor_score", "e024c_text_code_rank"}
    missing = required - set(e024c.columns)
    if missing:
        raise ValueError(f"{e024c_predictions_path} missing columns: {sorted(missing)}")
    rank_col = f"e024f2_{variant}_fraudproto_rank"
    if rank_col not in fraudproto_ranks.columns:
        raise ValueError(f"Missing public fraud-prototype rank column: {rank_col}")
    merged = e024c.merge(fraudproto_ranks[["id", rank_col]], on="id", how="inner", validate="one_to_one")
    if len(merged) != len(e024c):
        raise ValueError(f"E024F2 public rows do not match E024C rows: e024c={len(e024c)} merged={len(merged)}")
    e024c_score = merged["score"].to_numpy(dtype=float)
    e024c_rank = merged["e024c_text_code_rank"].to_numpy(dtype=float)
    anchor = merged["e017_anchor_score"].to_numpy(dtype=float)
    fraud_rank = merged[rank_col].to_numpy(dtype=float)
    e024f_score = (1.0 - float(weight)) * anchor + float(weight) * fraud_rank
    use_e024f = (e024c_rank >= 0.5) == (fraud_rank >= 0.5)
    merged["e024c_score"] = e024c_score
    merged["e024f2_fraudproto_score"] = e024f_score
    merged["e024f2_use_fraudproto"] = use_e024f
    merged["score"] = np.where(use_e024f, e024f_score, e024c_score)
    merged["delta_vs_e024c"] = merged["score"].astype(float) - merged["e024c_score"].astype(float)
    if not np.isfinite(merged["score"].to_numpy(dtype=float)).all():
        raise ValueError("E024F2 public scores contain non-finite values.")
    if not ((merged["score"] >= 0.0) & (merged["score"] <= 1.0)).all():
        raise ValueError("E024F2 public scores are outside [0, 1].")
    output = merged[
        [
            "id",
            "score",
            "e024c_score",
            "e017_anchor_score",
            "e024c_text_code_rank",
            rank_col,
            "e024f2_fraudproto_score",
            "e024f2_use_fraudproto",
            "delta_vs_e024c",
        ]
    ].copy()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False)
    return output


def write_public_sanity_report(
    *,
    predictions: pd.DataFrame,
    raw_e005d_path: Path,
    e017_path: Path,
    candidate_b_path: Path | None,
    report_dir: Path,
) -> dict[str, Any]:
    report_dir.mkdir(parents=True, exist_ok=True)
    comparisons = [
        predictions[["id", "score", "e024c_score", "e024f2_fraudproto_score", "delta_vs_e024c"]].rename(
            columns={
                "score": "score_e024f2",
                "e024c_score": "score_e024c",
                "e024f2_fraudproto_score": "score_e024f_public_component",
            }
        ),
        load_score_file(raw_e005d_path, "score_raw_e005d"),
        load_score_file(e017_path, "score_e017"),
    ]
    if candidate_b_path is not None and candidate_b_path.exists():
        comparisons.append(load_score_file(candidate_b_path, "score_candidate_b"))
    merged = comparisons[0]
    for frame in comparisons[1:]:
        merged = merged.merge(frame, on="id", how="inner", validate="one_to_one")

    quantile_rows = []
    for col, name in [
        ("score_e024f2", "E024F2_public"),
        ("score_e024c", "E024C_public"),
        ("score_e024f_public_component", "E024F_public_component"),
        ("score_raw_e005d", "raw_E005d_public"),
        ("score_e017", "E017_TTA_public"),
        ("score_candidate_b", "Candidate_B_public"),
    ]:
        if col in merged.columns:
            quantile_rows.append(score_quantiles(merged, col, name))
    quantiles = pd.DataFrame(quantile_rows)

    corr_rows = []
    e024f2_values = merged["score_e024f2"].to_numpy(dtype=float)
    for col, name in [
        ("score_e024c", "E024C_public"),
        ("score_e024f_public_component", "E024F_public_component"),
        ("score_raw_e005d", "raw_E005d_public"),
        ("score_e017", "E017_TTA_public"),
        ("score_candidate_b", "Candidate_B_public"),
    ]:
        if col not in merged.columns:
            continue
        other = merged[col].to_numpy(dtype=float)
        corr_rows.append(
            {
                "candidate": name,
                "rows": int(len(merged)),
                "pearson_with_e024f2": pearson(e024f2_values, other),
                "spearman_with_e024f2": pearson(rank01(e024f2_values), rank01(other)),
            }
        )
    correlations = pd.DataFrame(corr_rows)

    shifted = merged.copy()
    shifted["abs_delta_vs_e024c"] = shifted["delta_vs_e024c"].abs()
    top_shifted = shifted.sort_values("abs_delta_vs_e024c", ascending=False).head(50)
    high_outliers = shifted.sort_values("score_e024f2", ascending=False).head(50)
    low_outliers = shifted.sort_values("score_e024f2", ascending=True).head(50)

    gate_counts = predictions["e024f2_use_fraudproto"].value_counts(dropna=False).rename_axis("use_fraudproto").reset_index(name="rows")
    gate_counts["share"] = gate_counts["rows"].astype(float) / float(len(predictions))

    quantiles.to_csv(report_dir / "e024f2_public_score_quantiles.csv", index=False)
    correlations.to_csv(report_dir / "e024f2_public_score_correlations.csv", index=False)
    top_shifted.to_csv(report_dir / "e024f2_public_top_shifted_vs_e024c.csv", index=False)
    high_outliers.to_csv(report_dir / "e024f2_public_high_outliers.csv", index=False)
    low_outliers.to_csv(report_dir / "e024f2_public_low_outliers.csv", index=False)
    gate_counts.to_csv(report_dir / "e024f2_public_gate_counts.csv", index=False)

    lines = [
        "# E024F2 Public Distribution Sanity",
        "",
        "Scope: available public-test IDs only. No public labels or public feedback are used.",
        "",
        f"Formula: `{PUBLIC_METHOD}` = use `0.93 * E017_public + 0.07 * mean_fold_rank(top1000 fraud-prototype text/code score)` only when E024C text/code rank and E024F fraud-prototype rank are on the same side of `0.50`; otherwise keep E024C public score.",
        "",
        "## Gate Counts",
        "",
        markdown_table(gate_counts, max_rows=5),
        "",
        "## Score Quantiles",
        "",
        markdown_table(quantiles, max_rows=10),
        "",
        "## Rank/Linear Correlations",
        "",
        markdown_table(correlations, max_rows=10),
        "",
        "## Largest E024F2 Shifts Vs E024C",
        "",
        markdown_table(
            top_shifted[
                [
                    "id",
                    "score_e024f2",
                    "score_e024c",
                    "score_e024f_public_component",
                    "delta_vs_e024c",
                    "score_e017",
                    "score_raw_e005d",
                ]
            ],
            max_rows=25,
        ),
        "",
        "## E024F2 Highest Scores",
        "",
        markdown_table(
            high_outliers[
                [col for col in ["id", "score_e024f2", "score_e024c", "score_e017", "score_raw_e005d", "score_candidate_b"] if col in high_outliers.columns]
            ],
            max_rows=25,
        ),
        "",
        "## E024F2 Lowest Scores",
        "",
        markdown_table(
            low_outliers[
                [col for col in ["id", "score_e024f2", "score_e024c", "score_e017", "score_raw_e005d", "score_candidate_b"] if col in low_outliers.columns]
            ],
            max_rows=25,
        ),
        "",
        "## Interpretation",
        "",
        "- E024F2 is a single fixed transfer of the best OOF fixed method; no public-label or leaderboard tuning is used.",
        "- The main transfer risk remains the known local/public mismatch in this challenge; compare this candidate against E024C before deciding to submit.",
    ]
    (report_dir / "e024f2_public_distribution_sanity.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {
        "quantiles": str(report_dir / "e024f2_public_score_quantiles.csv"),
        "correlations": str(report_dir / "e024f2_public_score_correlations.csv"),
        "top_shifted": str(report_dir / "e024f2_public_top_shifted_vs_e024c.csv"),
        "gate_counts": str(report_dir / "e024f2_public_gate_counts.csv"),
        "report": str(report_dir / "e024f2_public_distribution_sanity.md"),
        "rows": int(len(merged)),
        "use_fraudproto_rows": int(predictions["e024f2_use_fraudproto"].sum()),
        "use_fraudproto_share": float(predictions["e024f2_use_fraudproto"].mean()),
        "max_abs_delta_vs_e024c": float(predictions["delta_vs_e024c"].abs().max()),
    }


def run(args: argparse.Namespace) -> None:
    started = time.perf_counter()
    folds = tuple(int(fold) for fold in args.folds)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    spec = PrototypeSpec(PUBLIC_VARIANT, 1000)
    score_frames, score_summary = score_public_fraudproto_folds(
        folds=folds,
        spec=spec,
        feature_dir=args.feature_dir,
        fraud_feature_dir=args.fraud_feature_dir,
        genuine_memory_dir=args.genuine_memory_dir,
        prediction_dir=args.prediction_dir,
        device=device,
        batch_size=int(args.batch_size),
        num_workers=int(args.num_workers),
        train_row_batch_size=int(args.train_row_batch_size),
        distance_batch_size=int(args.distance_batch_size),
        force_extract_fraud=bool(args.force_extract_fraud),
        force_score=bool(args.force_score),
        keep_fraud_train_cache=bool(args.keep_fraud_train_cache),
    )
    args.prediction_dir.mkdir(parents=True, exist_ok=True)
    score_summary.to_csv(args.report_dir / "e024f2_public_fraudproto_score_summary.csv", index=False)
    rank_frame = build_public_fraudproto_rank_frame(args.prediction_dir, spec.name, folds)
    rank_path = args.prediction_dir / "public_fraudproto_top1000_ranks.csv"
    rank_frame.to_csv(rank_path, index=False)
    prediction_path = args.prediction_dir / "E024F2_fold_safe_fraudproto_gating_public_predictions.csv"
    predictions = build_public_e024f2_predictions(
        e024c_predictions_path=args.e024c_predictions,
        fraudproto_ranks=rank_frame,
        output_path=prediction_path,
        variant=spec.name,
        weight=PUBLIC_WEIGHT,
    )
    submission_stats = build_submission_stub(
        predictions=predictions,
        sample_submission_path=args.sample_submission,
        resolution_path=args.resolution,
        output_path=args.submission,
    )
    sanity = write_public_sanity_report(
        predictions=predictions,
        raw_e005d_path=args.raw_e005d_public,
        e017_path=args.anchor_public,
        candidate_b_path=args.candidate_b_submission,
        report_dir=args.report_dir,
    )
    summary = {
        "candidate": "E024F2_fold_safe_fraudproto_gating_public",
        "method": PUBLIC_METHOD,
        "formula": "where same-side(E024C_rank, E024F2_top1000_rank, threshold=0.50): 0.93 * E017_public + 0.07 * E024F2_top1000_rank; else E024C_public",
        "oof_reference": {
            "best_fixed_freuid": 0.03206655686609694,
            "best_fixed_apcer": 0.055985279585647585,
            "nested_freuid": 0.03215154266190212,
            "nested_apcer": 0.05612157971854026,
            "nested_new_false_negatives_vs_e024c": 0,
        },
        "score_summary_rows": int(sum(len(frame) for frame in score_frames.values())),
        "score_summary": str(args.report_dir / "e024f2_public_fraudproto_score_summary.csv"),
        "rank_path": str(rank_path),
        "prediction_path": str(prediction_path),
        "submission": submission_stats,
        "sanity": sanity,
        "runtime_seconds": float(time.perf_counter() - started),
        "kaggle_message": "E024F2 fold-safe fraud-prototype gate; OOF fixed FREUID 0.032067/APCER 0.055985; public sanity only",
    }
    if device.type == "cuda":
        summary["peak_gpu_memory_gb"] = float(torch.cuda.max_memory_allocated(device) / (1024**3))
    args.report_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.report_dir / "e024f2_public_inference_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8")
    print(summary_path)
    print(args.submission)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build E024F2 fold-safe fraud-prototype public predictions and submission stub.")
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--feature-dir", type=Path, default=Path("outputs/anomaly") / FEATURE_LABEL)
    parser.add_argument("--fraud-feature-dir", type=Path, default=Path("outputs/anomaly") / E024F_LABEL)
    parser.add_argument("--genuine-memory-dir", type=Path, default=Path("outputs/anomaly") / E024B_LABEL)
    parser.add_argument("--prediction-dir", type=Path, default=Path("outputs/predictions") / EXPERIMENT_LABEL)
    parser.add_argument("--report-dir", type=Path, default=Path("reports") / GOAL_REPORT_LABEL)
    parser.add_argument("--e024c-predictions", type=Path, default=Path("outputs/predictions/E024C_text_code_only_patchcore/E024C_text_code_patchcore_public_predictions.csv"))
    parser.add_argument("--anchor-public", type=Path, default=Path("outputs/predictions/E017_tta_probe/E002_original_E005d_tta_center_crop_0p95_public_predictions.csv"))
    parser.add_argument("--raw-e005d-public", type=Path, default=Path("outputs/predictions/E005d_effv2s_384_e002_safe_aug_lr1e4/public_test_predictions.csv"))
    parser.add_argument("--candidate-b-submission", type=Path, default=Path("outputs/submissions/E014_candidate_B_E002_E005d_0p95_E014_0p05_public_stub.csv"))
    parser.add_argument("--resolution", type=Path, default=Path("reports/test_id_resolution.csv"))
    parser.add_argument("--sample-submission", type=Path, default=Path("data/sample_submission.csv"))
    parser.add_argument("--submission", type=Path, default=Path("outputs/submissions/E024F2_fold_safe_fraudproto_gating_public_stub.csv"))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--train-row-batch-size", type=int, default=512)
    parser.add_argument("--distance-batch-size", type=int, default=4096)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--force-extract-fraud", action="store_true")
    parser.add_argument("--force-score", action="store_true")
    parser.add_argument("--keep-fraud-train-cache", action="store_true")
    return parser.parse_args()


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
