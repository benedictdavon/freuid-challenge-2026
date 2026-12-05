from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from freuid.metrics.freuid import bpcer_apcer_at_threshold, score_metrics
from freuid.pipeline import (
    RunLogger,
    binary_auc,
    build_dataset,
    build_loss,
    build_transforms,
    load_checkpoint_model,
    load_split,
    load_yaml,
    predict,
    transform_config,
)


REPORT_DIR = Path("reports") / "E018_low_bpcer_loss_probe"
E005D_FOLD0 = Path("outputs") / "oof" / "E005d_effv2s_384_e002_safe_aug_lr1e4_fold0_oof.csv"
E018A_CONFIG = Path("configs") / "E018a_effv2s_384_safeaug_posweight_lr1e4.yaml"
E018B_CONFIG = Path("configs") / "E018b_effv2s_384_safeaug_focalmix_lr1e4.yaml"
E018A_CHECKPOINT = (
    Path("outputs")
    / "checkpoints"
    / "E018a_effv2s_384_safeaug_posweight_lr1e4"
    / "E018a_effv2s_384_safeaug_posweight_lr1e4_fold0_best.pt"
)
E018B_CHECKPOINT = (
    Path("outputs")
    / "checkpoints"
    / "E018b_effv2s_384_safeaug_focalmix_lr1e4"
    / "E018b_effv2s_384_safeaug_focalmix_lr1e4_fold0_best.pt"
)

BASELINE = {
    "freuid_error_score": 0.1837869753044299,
    "apcer_at_1pct_bpcer": 0.2520491803278688,
    "auc_secondary": 0.8981778614297654,
    "threshold_at_1pct_bpcer": 0.001628875732421875,
}
CURRENT_BEST_FULL_OOF = 0.034101


def metric_bundle(labels: np.ndarray, scores: np.ndarray) -> dict[str, float | int]:
    metrics = score_metrics(labels.astype(int), scores.astype(float))
    bpcer_05, apcer_05 = bpcer_apcer_at_threshold(labels.astype(int), scores.astype(float), threshold=0.5)
    return {
        "rows": int(len(labels)),
        "positives": int((labels == 1).sum()),
        "negatives": int((labels == 0).sum()),
        "freuid_error_score": float(metrics.freuid_error_score),
        "audet": float(metrics.audet),
        "apcer_at_1pct_bpcer": float(metrics.apcer_at_1pct_bpcer),
        "bpcer_at_threshold": float(metrics.bpcer_at_threshold),
        "threshold_at_1pct_bpcer": float(metrics.threshold_at_1pct_bpcer),
        "auc_secondary": float(binary_auc(labels.astype(int), scores.astype(float))),
        "bpcer_at_0p5": float(bpcer_05),
        "apcer_at_0p5": float(apcer_05),
    }


def markdown_table(frame: pd.DataFrame, columns: list[str], digits: int = 6) -> str:
    view = frame[columns].copy()
    for column in view.columns:
        if pd.api.types.is_float_dtype(view[column]):
            view[column] = view[column].map(lambda value: "" if pd.isna(value) else f"{value:.{digits}f}")
    view = view.astype(str)
    header = "| " + " | ".join(view.columns) + " |"
    separator = "| " + " | ".join(["---"] * len(view.columns)) + " |"
    rows = ["| " + " | ".join(row) + " |" for row in view.to_numpy()]
    return "\n".join([header, separator, *rows])


def score_distribution(method: str, frame: pd.DataFrame) -> dict[str, Any]:
    scores = frame["score"].astype(float).to_numpy()
    quantiles = np.quantile(scores, [0.01, 0.05, 0.5, 0.95, 0.99])
    return {
        "method": method,
        "rows": int(len(scores)),
        "min": float(np.min(scores)),
        "p01": float(quantiles[0]),
        "p05": float(quantiles[1]),
        "median": float(quantiles[2]),
        "mean": float(np.mean(scores)),
        "std": float(np.std(scores)),
        "p95": float(quantiles[3]),
        "p99": float(quantiles[4]),
        "max": float(np.max(scores)),
    }


def false_negative_overlap(baseline: pd.DataFrame, candidate: pd.DataFrame, method: str, threshold: float) -> dict[str, Any]:
    merged = baseline[["id", "label", "score"]].merge(
        candidate[["id", "score"]],
        on="id",
        suffixes=("_e005d", "_candidate"),
        validate="one_to_one",
    )
    labels = merged["label"].astype(int).to_numpy()
    base_threshold = float(BASELINE["threshold_at_1pct_bpcer"])
    base_fn = (labels == 1) & (merged["score_e005d"].astype(float).to_numpy() < base_threshold)
    cand_fn = (labels == 1) & (merged["score_candidate"].astype(float).to_numpy() < threshold)
    return {
        "method": method,
        "baseline_fn": int(base_fn.sum()),
        "candidate_fn": int(cand_fn.sum()),
        "recovered_baseline_fn": int((base_fn & ~cand_fn).sum()),
        "new_false_negatives": int((~base_fn & cand_fn).sum()),
        "shared_false_negatives": int((base_fn & cand_fn).sum()),
        "candidate_threshold": float(threshold),
        "baseline_threshold": base_threshold,
    }


def predict_checkpoint(
    method: str,
    config_path: Path,
    checkpoint_path: Path,
    output_path: Path,
    *,
    fold: int,
    num_workers: int,
) -> dict[str, Any]:
    if output_path.exists():
        frame = pd.read_csv(output_path, dtype={"id": str})
        return {"method": method, "output": str(output_path), "rows": int(len(frame)), "predicted": False}

    config = load_yaml(config_path)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for E018 checkpoint diagnostics.")
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(device)
    train_df, valid_df = load_split(config, fold)
    _, eval_tf = build_transforms(int(config["model"]["image_size"]), transform_config(config))
    loader = DataLoader(
        build_dataset(valid_df, Path(config["data"]["root"]), eval_tf, require_label=True, config=config),
        batch_size=int(config["training"]["batch_size"]),
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    model, _deviations = load_checkpoint_model(config, checkpoint_path, device)
    criterion, _loss_info = build_loss(config, train_df, device=device)
    log_file = REPORT_DIR / f"{method}_fold{fold}_prediction_log.txt"
    logger = RunLogger(log_file)
    start = time.time()
    predictions, _stats = predict(
        model,
        loader,
        device,
        amp=bool(config["training"].get("amp", True)),
        label=f"{method} fold{fold}",
        logger=logger,
        criterion=criterion,
    )
    elapsed = time.time() - start
    labels = valid_df.set_index("id").loc[predictions["id"], "label"].astype(int).to_numpy()
    predictions["label"] = labels
    predictions["fold"] = fold
    predictions["method"] = method
    output_path.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output_path, index=False)
    peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
    logger.item("prediction_output", output_path)
    logger.item("prediction_seconds", f"{elapsed:.3f}")
    logger.item("peak_gpu_memory_gb", f"{peak_gb:.3f}")
    logger.close()
    return {
        "method": method,
        "output": str(output_path),
        "rows": int(len(predictions)),
        "predicted": True,
        "prediction_seconds": elapsed,
        "prediction_peak_gpu_memory_gb": peak_gb,
    }


def load_prediction(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype={"id": str})
    required = {"id", "score", "label", "fold"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{path} missing columns: {sorted(missing)}")
    if frame["id"].duplicated().any():
        raise ValueError(f"{path} has duplicate ids.")
    if not np.isfinite(frame["score"].astype(float)).all():
        raise ValueError(f"{path} has non-finite scores.")
    return frame


def build_diagnostics(num_workers: int) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    prediction_runs = [
        predict_checkpoint(
            "E018a_bce_pos_weight_auto",
            E018A_CONFIG,
            E018A_CHECKPOINT,
            REPORT_DIR / "E018a_fold0_best_predictions.csv",
            fold=0,
            num_workers=num_workers,
        ),
        predict_checkpoint(
            "E018b_bce_focal_mix",
            E018B_CONFIG,
            E018B_CHECKPOINT,
            REPORT_DIR / "E018b_fold0_best_predictions.csv",
            fold=0,
            num_workers=num_workers,
        ),
    ]
    pd.DataFrame(prediction_runs).to_csv(REPORT_DIR / "prediction_regeneration_summary.csv", index=False)

    e005d = load_prediction(E005D_FOLD0)
    candidates = {
        "E005d_baseline": e005d,
        "E018a_bce_pos_weight_auto": load_prediction(REPORT_DIR / "E018a_fold0_best_predictions.csv"),
        "E018b_bce_focal_mix": load_prediction(REPORT_DIR / "E018b_fold0_best_predictions.csv"),
    }

    metric_rows = []
    for method, frame in candidates.items():
        labels = frame["label"].astype(int).to_numpy()
        scores = frame["score"].astype(float).to_numpy()
        row = {"method": method, **metric_bundle(labels, scores)}
        row["delta_freuid_vs_e005d"] = float(row["freuid_error_score"] - BASELINE["freuid_error_score"])
        row["delta_apcer_vs_e005d"] = float(row["apcer_at_1pct_bpcer"] - BASELINE["apcer_at_1pct_bpcer"])
        metric_rows.append(row)
    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(REPORT_DIR / "fold0_metrics.csv", index=False)

    distributions = pd.DataFrame([score_distribution(method, frame) for method, frame in candidates.items()])
    distributions.to_csv(REPORT_DIR / "fold0_score_distributions.csv", index=False)

    fn_rows = []
    for _, row in metrics.loc[metrics["method"] != "E005d_baseline"].iterrows():
        method = str(row["method"])
        fn_rows.append(false_negative_overlap(e005d, candidates[method], method, float(row["threshold_at_1pct_bpcer"])))
    false_negatives = pd.DataFrame(fn_rows)
    false_negatives.to_csv(REPORT_DIR / "fold0_false_negative_overlap.csv", index=False)

    selected = metrics.loc[metrics["method"] != "E005d_baseline"].copy()
    selected["passes_fold0_gate"] = (
        (selected["freuid_error_score"] <= BASELINE["freuid_error_score"] - 0.005)
        | (
            (selected["apcer_at_1pct_bpcer"] < BASELINE["apcer_at_1pct_bpcer"])
            & (selected["freuid_error_score"] <= BASELINE["freuid_error_score"])
        )
    )
    selected.to_csv(REPORT_DIR / "fold0_gate_decision.csv", index=False)
    rejected = bool(not selected["passes_fold0_gate"].any())

    decision_lines = [
        "# E018 Low-BPCER Loss Probe Fold0 Decision",
        "",
        "Higher score means more fraudulent. FREUID/APCER are lower better.",
        "",
        "## Decision",
        "",
        "- E018a `bce_pos_weight` and E018b `bce_focal_mix` both fail the fold0 promotion gate.",
        "- No fold4 run is promoted; no public inference or submission is generated.",
        "- Current best local OOF remains `E002_original_E005d_tta_center_crop_0p95` with FREUID `0.034101`.",
        "",
        "## Fold0 Metrics",
        "",
        markdown_table(
            metrics,
            [
                "method",
                "freuid_error_score",
                "delta_freuid_vs_e005d",
                "audet",
                "apcer_at_1pct_bpcer",
                "delta_apcer_vs_e005d",
                "auc_secondary",
                "threshold_at_1pct_bpcer",
            ],
        ),
        "",
        "## Score Distributions",
        "",
        markdown_table(distributions, ["method", "min", "p01", "p05", "median", "mean", "std", "p95", "p99", "max"]),
        "",
        "## False-Negative Overlap vs E005d",
        "",
        markdown_table(
            false_negatives,
            [
                "method",
                "baseline_fn",
                "candidate_fn",
                "recovered_baseline_fn",
                "new_false_negatives",
                "shared_false_negatives",
            ],
            digits=3,
        ),
        "",
        "## Runtime And Memory",
        "",
        "- E018a full fold0 was manually stopped after epoch 2 validation failed the gate; observed console window was about 39 minutes after full-run start. Best checkpoint was epoch 1.",
        "- E018b full fold0 was manually stopped after epoch 2 validation failed the gate; observed console window was about 41 minutes after full-run start. Best checkpoint was epoch 1.",
        "- The interrupted full runs did not emit `run_summary.json`; smoke checks logged peak GPU memory `3.651 GB` for both variants.",
        "- Regenerated local validation prediction artifacts are listed in `prediction_regeneration_summary.csv`.",
    ]
    (REPORT_DIR / "fold0_decision.md").write_text("\n".join(decision_lines) + "\n", encoding="utf-8")

    final_lines = [
        "# E018 Low-BPCER Loss Probe Final Report",
        "",
        "## Outcome",
        "",
        f"- Rejected at fold0: `{'yes' if rejected else 'no'}`.",
        f"- No E018 variant beats current best full OOF FREUID `{CURRENT_BEST_FULL_OOF:.6f}`.",
        "- No fold4 run, full OOF, public inference, or submission was run.",
        "- Final recommendation: freeze the E017/E020 final candidates; stop modeling unless new external evidence changes the public/local diagnosis.",
        "",
        "## Implemented Loss Options",
        "",
        "- `bce`: default `BCEWithLogitsLoss`, preserving existing configs.",
        "- `bce_pos_weight`: `BCEWithLogitsLoss(pos_weight=...)`; `pos_weight: auto` resolves from the training fold only.",
        "- `bce_focal_mix`: stable logits-based BCE/focal mixture.",
        "",
        "## Fold0 Decision Summary",
        "",
        markdown_table(
            selected,
            [
                "method",
                "freuid_error_score",
                "delta_freuid_vs_e005d",
                "apcer_at_1pct_bpcer",
                "delta_apcer_vs_e005d",
                "auc_secondary",
                "passes_fold0_gate",
            ],
        ),
        "",
        "## Artifacts",
        "",
        "- `fold0_metrics.csv`",
        "- `fold0_score_distributions.csv`",
        "- `fold0_false_negative_overlap.csv`",
        "- `fold0_gate_decision.csv`",
        "- `E018a_fold0_best_predictions.csv`",
        "- `E018b_fold0_best_predictions.csv`",
    ]
    (REPORT_DIR / "final_report.md").write_text("\n".join(final_lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build E018 low-BPCER loss fold0 diagnostics.")
    parser.add_argument("--num-workers", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    build_diagnostics(num_workers=int(args.num_workers))


if __name__ == "__main__":
    main()
