#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from freuid.anomaly.patch_features import extract_patch_features_for_frame, load_patch_feature_cache
from freuid.anomaly.patchcore_category_memory import load_category_memory_bank
from freuid.anomaly.patchcore_category_scoring import score_category_patch_feature_cache, write_category_score_frame
from freuid.anomaly.patchcore_fusion import rank01
from freuid.embeddings.e005d_embeddings import default_e005d_checkpoint_path, default_e005d_config_path, load_e005d_fold_config
from freuid.pipeline import RunLogger


E024A_LABEL = "E024A_vanilla_patchcore_e005d_features"
E024B_LABEL = "E024B_generalized_patchcore_e005d_features"
E024C_LABEL = "E024C_text_code_only_patchcore"
TEXT_COL = "text_like_top5_distance"
CODE_COL = "code_like_top5_distance"
E024C_WEIGHT = 0.05
AVAILABLE_TEST_STATUSES = {"available_local_test", "available_public_test"}


def load_public_frame(resolution_path: Path) -> pd.DataFrame:
    resolution = pd.read_csv(resolution_path, dtype={"id": str, "status": str, "image_path": str})
    frame = resolution.loc[resolution["status"].isin(AVAILABLE_TEST_STATUSES), ["id", "image_path"]].copy()
    if frame.empty:
        raise ValueError(f"No available public rows found in {resolution_path}.")
    if frame["id"].duplicated().any():
        raise ValueError("Public frame contains duplicate IDs.")
    frame["row_index"] = np.arange(len(frame), dtype=np.int64)
    frame["type"] = "public_test"
    return frame.reset_index(drop=True)


def public_feature_path(feature_dir: Path, fold: int) -> Path:
    return feature_dir / f"fold{int(fold)}_public_patch_features.npz"


def public_score_path(prediction_dir: Path, fold: int) -> Path:
    return prediction_dir / f"fold{int(fold)}_public_generalized_patchcore_scores.csv"


def extract_public_features(
    *,
    public_frame: pd.DataFrame,
    folds: tuple[int, ...],
    feature_dir: Path,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    force: bool,
) -> list[dict[str, Any]]:
    feature_dir.mkdir(parents=True, exist_ok=True)
    logger = RunLogger(feature_dir / "public_patch_feature_extract.log")
    summaries: list[dict[str, Any]] = []
    for fold in folds:
        output_path = public_feature_path(feature_dir, int(fold))
        if output_path.exists() and not force:
            summaries.append({"fold": int(fold), "output_path": str(output_path), "skipped_existing": True})
            continue
        config_path = default_e005d_config_path(int(fold))
        checkpoint_path = default_e005d_checkpoint_path(int(fold))
        config = load_e005d_fold_config(int(fold), config_path)
        logger.section(f"fold{fold}_public")
        logger.item("config", config_path)
        logger.item("checkpoint", checkpoint_path)
        logger.item("rows", len(public_frame))
        summary = extract_patch_features_for_frame(
            config=config,
            checkpoint_path=checkpoint_path,
            frame=public_frame,
            fold=int(fold),
            split="public",
            output_path=output_path,
            batch_size=batch_size,
            num_workers=num_workers,
            device=device,
            logger=logger,
            spatial_size=8,
            max_patches_per_image=64,
        )
        summary.update({"fold": int(fold), "config_path": str(config_path), "checkpoint_path": str(checkpoint_path)})
        summaries.append(summary)
    logger.close()
    (feature_dir / "public_patch_feature_extract_summary.json").write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")
    return summaries


def score_public_features(
    *,
    folds: tuple[int, ...],
    feature_dir: Path,
    memory_dir: Path,
    prediction_dir: Path,
    device: torch.device,
    force: bool,
) -> list[dict[str, Any]]:
    prediction_dir.mkdir(parents=True, exist_ok=True)
    summaries: list[dict[str, Any]] = []
    for fold in folds:
        output_path = public_score_path(prediction_dir, int(fold))
        if output_path.exists() and not force:
            scores = pd.read_csv(output_path, dtype={"id": str})
            summaries.append({"fold": int(fold), "scores": str(output_path), "rows": int(len(scores)), "skipped_existing": True})
            continue
        cache = load_patch_feature_cache(public_feature_path(feature_dir, int(fold)))
        memory = load_category_memory_bank(memory_dir / f"fold{int(fold)}_category_memory_bank.pt", device=device)
        scores = score_category_patch_feature_cache(valid_cache=cache, memory_bank=memory, fold=int(fold), device=device)
        write_category_score_frame(output_path, scores)
        summaries.append(
            {
                "fold": int(fold),
                "scores": str(output_path),
                "rows": int(len(scores)),
                "mean_runtime_ms": float(scores["runtime_ms"].mean()),
                "selected_category_patch_counts": memory["metadata"]["selected_category_patch_counts"],
            }
        )
    (prediction_dir / "public_generalized_score_summary.json").write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")
    return summaries


def build_text_code_rank_frame(prediction_dir: Path, folds: tuple[int, ...]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for fold in folds:
        path = public_score_path(prediction_dir, int(fold))
        if not path.exists():
            raise FileNotFoundError(path)
        scores = pd.read_csv(path, dtype={"id": str})
        required = {"id", TEXT_COL, CODE_COL}
        missing = required - set(scores.columns)
        if missing:
            raise ValueError(f"{path} missing columns: {sorted(missing)}")
        text_code_max = np.maximum(scores[TEXT_COL].to_numpy(dtype=float), scores[CODE_COL].to_numpy(dtype=float))
        frames.append(
            pd.DataFrame(
                {
                    "id": scores["id"].astype(str),
                    f"text_code_max_fold{int(fold)}": text_code_max,
                    f"text_code_rank_fold{int(fold)}": rank01(text_code_max),
                }
            )
        )
    merged = frames[0]
    for frame in frames[1:]:
        merged = merged.merge(frame, on="id", how="inner", validate="one_to_one")
    rank_cols = [f"text_code_rank_fold{int(fold)}" for fold in folds]
    merged["e024c_text_code_rank"] = merged[rank_cols].mean(axis=1)
    return merged


def load_score_file(path: Path, score_name: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    frame = pd.read_csv(path, dtype={"id": str})
    score_col = "score" if "score" in frame.columns else "label"
    if score_col not in frame.columns:
        raise ValueError(f"{path} does not contain score or label column.")
    if frame["id"].duplicated().any():
        raise ValueError(f"{path} contains duplicate IDs.")
    return frame[["id", score_col]].rename(columns={score_col: score_name})


def build_public_e024c_predictions(
    *,
    anchor_path: Path,
    text_code_ranks: pd.DataFrame,
    output_path: Path,
) -> pd.DataFrame:
    anchor = load_score_file(anchor_path, "e017_anchor_score")
    merged = anchor.merge(text_code_ranks[["id", "e024c_text_code_rank"]], on="id", how="inner", validate="one_to_one")
    if len(merged) != len(anchor):
        raise ValueError(f"E024C public rows do not match anchor rows: anchor={len(anchor)} merged={len(merged)}")
    merged["score"] = (1.0 - E024C_WEIGHT) * merged["e017_anchor_score"].astype(float) + E024C_WEIGHT * merged[
        "e024c_text_code_rank"
    ].astype(float)
    if not np.isfinite(merged["score"].to_numpy(dtype=float)).all():
        raise ValueError("E024C public scores contain non-finite values.")
    if not ((merged["score"] >= 0.0) & (merged["score"] <= 1.0)).all():
        raise ValueError("E024C public scores are outside [0, 1].")
    output = merged[["id", "score", "e017_anchor_score", "e024c_text_code_rank"]].copy()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False)
    return output


def build_submission_stub(
    *,
    predictions: pd.DataFrame,
    sample_submission_path: Path,
    resolution_path: Path,
    output_path: Path,
) -> dict[str, Any]:
    sample = pd.read_csv(sample_submission_path, dtype={"id": str})
    resolution = pd.read_csv(resolution_path, dtype={"id": str, "status": str})
    available_ids = set(resolution.loc[resolution["status"].isin(AVAILABLE_TEST_STATUSES), "id"].astype(str))
    pred_ids = set(predictions["id"].astype(str))
    missing = available_ids - pred_ids
    extra = pred_ids - available_ids
    if missing:
        raise ValueError(f"Missing E024C predictions for {len(missing)} available public IDs.")
    if extra:
        raise ValueError(f"E024C predictions include {len(extra)} unexpected IDs.")
    score_map = dict(zip(predictions["id"].astype(str), predictions["score"].astype(float)))
    output = sample[["id"]].copy()
    output["label"] = output["id"].map(score_map).fillna(0.0).astype(float)
    if output["id"].tolist() != sample["id"].tolist():
        raise ValueError("Submission ID order does not match sample submission.")
    if not np.isfinite(output["label"].to_numpy(dtype=float)).all():
        raise ValueError("Submission contains non-finite labels.")
    if not ((output["label"] >= 0.0) & (output["label"] <= 1.0)).all():
        raise ValueError("Submission labels are outside [0, 1].")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False)
    return {
        "submission_path": str(output_path),
        "rows": int(len(output)),
        "available_public_rows": int(len(available_ids)),
        "private_placeholder_rows": int(len(output) - len(available_ids)),
        "private_nonzero_placeholders": int(np.count_nonzero(output.loc[~output["id"].isin(available_ids), "label"].to_numpy(dtype=float))),
        "score_min": float(output["label"].min()),
        "score_mean": float(output["label"].mean()),
        "score_max": float(output["label"].max()),
    }


def score_quantiles(frame: pd.DataFrame, score_col: str, name: str) -> dict[str, Any]:
    values = frame[score_col].to_numpy(dtype=float)
    return {
        "candidate": name,
        "rows": int(len(values)),
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "min": float(np.min(values)),
        "p01": float(np.quantile(values, 0.01)),
        "p05": float(np.quantile(values, 0.05)),
        "p10": float(np.quantile(values, 0.10)),
        "p50": float(np.quantile(values, 0.50)),
        "p90": float(np.quantile(values, 0.90)),
        "p95": float(np.quantile(values, 0.95)),
        "p99": float(np.quantile(values, 0.99)),
        "max": float(np.max(values)),
    }


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) <= 1 or np.std(a) == 0.0 or np.std(b) == 0.0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def markdown_table(frame: pd.DataFrame, max_rows: int = 30) -> str:
    if frame.empty:
        return "_No rows._"
    view = frame.head(max_rows).copy()
    for col in view.columns:
        if pd.api.types.is_float_dtype(view[col]):
            view[col] = view[col].map(lambda value: "" if pd.isna(value) else f"{value:.6g}")
    view = view.astype(str)
    header = "| " + " | ".join(view.columns) + " |"
    sep = "| " + " | ".join("---" for _ in view.columns) + " |"
    rows = ["| " + " | ".join(str(value).replace("|", "\\|") for value in row) + " |" for row in view.to_numpy()]
    return "\n".join([header, sep, *rows])


def write_public_sanity_report(
    *,
    e024c: pd.DataFrame,
    raw_e005d_path: Path,
    e017_path: Path,
    candidate_b_path: Path | None,
    report_dir: Path,
) -> dict[str, Any]:
    report_dir.mkdir(parents=True, exist_ok=True)
    comparisons = [
        e024c[["id", "score"]].rename(columns={"score": "score_e024c"}),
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
        ("score_e024c", "E024C_text_code_patchcore"),
        ("score_raw_e005d", "raw_E005d_public"),
        ("score_e017", "E017_TTA_public"),
        ("score_candidate_b", "Candidate_B_public"),
    ]:
        if col in merged.columns:
            quantile_rows.append(score_quantiles(merged, col, name))
    quantiles = pd.DataFrame(quantile_rows)

    corr_rows = []
    e024c_values = merged["score_e024c"].to_numpy(dtype=float)
    for col, name in [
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
                "pearson_with_e024c": pearson(e024c_values, other),
                "spearman_with_e024c": pearson(rank01(e024c_values), rank01(other)),
            }
        )
    correlations = pd.DataFrame(corr_rows)

    shifted = merged.copy()
    shifted["delta_e024c_minus_e017"] = shifted["score_e024c"] - shifted["score_e017"]
    shifted["abs_delta_e024c_minus_e017"] = shifted["delta_e024c_minus_e017"].abs()
    top_shifted = shifted.sort_values("abs_delta_e024c_minus_e017", ascending=False).head(50)
    high_outliers = shifted.sort_values("score_e024c", ascending=False).head(50)
    low_outliers = shifted.sort_values("score_e024c", ascending=True).head(50)

    quantiles.to_csv(report_dir / "public_score_quantiles.csv", index=False)
    correlations.to_csv(report_dir / "public_score_correlations.csv", index=False)
    top_shifted.to_csv(report_dir / "public_top_shifted_vs_e017.csv", index=False)
    high_outliers.to_csv(report_dir / "public_e024c_high_outliers.csv", index=False)
    low_outliers.to_csv(report_dir / "public_e024c_low_outliers.csv", index=False)

    lines = [
        "# E024C Public Distribution Sanity",
        "",
        "Scope: available public-test IDs only. No labels or public feedback are used.",
        "",
        "## Score Quantiles",
        "",
        markdown_table(quantiles, max_rows=10),
        "",
        "## Rank/Linear Correlations",
        "",
        markdown_table(correlations, max_rows=10),
        "",
        "## Largest E024C Shifts Vs E017",
        "",
        markdown_table(top_shifted[["id", "score_e024c", "score_e017", "delta_e024c_minus_e017", "score_raw_e005d"]], max_rows=25),
        "",
        "## E024C Highest Scores",
        "",
        markdown_table(high_outliers[[col for col in ["id", "score_e024c", "score_e017", "score_raw_e005d", "score_candidate_b"] if col in high_outliers.columns]], max_rows=25),
        "",
        "## E024C Lowest Scores",
        "",
        markdown_table(low_outliers[[col for col in ["id", "score_e024c", "score_e017", "score_raw_e005d", "score_candidate_b"] if col in low_outliers.columns]], max_rows=25),
        "",
        "## Interpretation",
        "",
        "- E024C is expected to shift scores upward by adding a 5% public fold-rank anomaly component.",
        "- Submission should remain single-candidate only; no alternate weights were generated.",
        "- Public/local mismatch risk remains because E017 was locally strong but public-weak.",
    ]
    (report_dir / "public_distribution_sanity.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {
        "quantiles": str(report_dir / "public_score_quantiles.csv"),
        "correlations": str(report_dir / "public_score_correlations.csv"),
        "top_shifted": str(report_dir / "public_top_shifted_vs_e017.csv"),
        "report": str(report_dir / "public_distribution_sanity.md"),
        "rows": int(len(merged)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build E024C text/code PatchCore public predictions and submission stub.")
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--feature-dir", type=Path, default=Path("outputs/anomaly") / E024A_LABEL)
    parser.add_argument("--memory-dir", type=Path, default=Path("outputs/anomaly") / E024B_LABEL)
    parser.add_argument("--prediction-dir", type=Path, default=Path("outputs/predictions") / E024C_LABEL)
    parser.add_argument("--report-dir", type=Path, default=Path("reports") / E024C_LABEL)
    parser.add_argument("--resolution", type=Path, default=Path("reports/test_id_resolution.csv"))
    parser.add_argument("--sample-submission", type=Path, default=Path("data/sample_submission.csv"))
    parser.add_argument("--anchor-public", type=Path, default=Path("outputs/predictions/E017_tta_probe/E002_original_E005d_tta_center_crop_0p95_public_predictions.csv"))
    parser.add_argument("--raw-e005d-public", type=Path, default=Path("outputs/predictions/E005d_effv2s_384_e002_safe_aug_lr1e4/public_test_predictions.csv"))
    parser.add_argument("--candidate-b-submission", type=Path, default=Path("outputs/submissions/E014_candidate_B_E002_E005d_0p95_E014_0p05_public_stub.csv"))
    parser.add_argument("--submission", type=Path, default=Path("outputs/submissions/E024C_text_code_patchcore_public_stub.csv"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    folds = tuple(int(fold) for fold in args.folds)
    public_frame = load_public_frame(args.resolution)
    feature_summary = extract_public_features(
        public_frame=public_frame,
        folds=folds,
        feature_dir=args.feature_dir,
        batch_size=int(args.batch_size),
        num_workers=int(args.num_workers),
        device=device,
        force=bool(args.force),
    )
    score_summary = score_public_features(
        folds=folds,
        feature_dir=args.feature_dir,
        memory_dir=args.memory_dir,
        prediction_dir=args.prediction_dir,
        device=device,
        force=bool(args.force),
    )
    text_code_ranks = build_text_code_rank_frame(args.prediction_dir, folds)
    rank_path = args.prediction_dir / "public_text_code_patchcore_ranks.csv"
    args.prediction_dir.mkdir(parents=True, exist_ok=True)
    text_code_ranks.to_csv(rank_path, index=False)
    predictions = build_public_e024c_predictions(
        anchor_path=args.anchor_public,
        text_code_ranks=text_code_ranks,
        output_path=args.prediction_dir / "E024C_text_code_patchcore_public_predictions.csv",
    )
    submission_stats = build_submission_stub(
        predictions=predictions,
        sample_submission_path=args.sample_submission,
        resolution_path=args.resolution,
        output_path=args.submission,
    )
    sanity = write_public_sanity_report(
        e024c=predictions,
        raw_e005d_path=args.raw_e005d_public,
        e017_path=args.anchor_public,
        candidate_b_path=args.candidate_b_submission,
        report_dir=args.report_dir,
    )
    summary = {
        "candidate": "E024C_text_code_patchcore_public",
        "formula": "0.95 * E017_public + 0.05 * mean_fold_rank(max(text_like_top5_distance, code_like_top5_distance))",
        "feature_summary": feature_summary,
        "score_summary": score_summary,
        "rank_path": str(rank_path),
        "prediction_path": str(args.prediction_dir / "E024C_text_code_patchcore_public_predictions.csv"),
        "submission": submission_stats,
        "sanity": sanity,
        "kaggle_message": "E024C text/code PatchCore; nested OOF 0.032811; fold1/fold4 improved; private-OOD candidate",
    }
    if device.type == "cuda":
        summary["peak_gpu_memory_gb"] = float(torch.cuda.max_memory_allocated(device) / (1024**3))
    args.report_dir.mkdir(parents=True, exist_ok=True)
    (args.report_dir / "public_inference_summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8")
    print(args.report_dir / "public_inference_summary.json")
    print(args.submission)


if __name__ == "__main__":
    main()
