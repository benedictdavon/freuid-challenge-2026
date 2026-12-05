from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from freuid.external.sunlight_cuenet import DEFAULT_CHECKPOINT_DIR, DEFAULT_EXTERNAL_REPO, load_cuenet_model
from freuid.external.sunlight_training import (
    DEFAULT_CHECKPOINT_NAME,
    EXPERIMENT,
    SunlightWeakDataset,
    bucket_order_frame,
    disable_cuenet_map_sigmoid,
    load_e005d_fold,
    load_fold_rows,
    padded_collate,
    stratified_cap,
)
from freuid.metrics.freuid import score_metrics
from freuid.pipeline import binary_auc


REPORT_DIR = Path("reports") / EXPERIMENT / "fix_probe"
OUTPUT_DIR = Path("outputs") / "sunlight_fixes" / EXPERIMENT
FEATURE_COLUMNS = [
    "logit_top1",
    "logit_top5",
    "logit_top10",
    "logit_mean",
    "logit_logmeanexp_tau1",
    "logit_logmeanexp_tau2",
    "logit_p99",
    "logit_max_minus_p99",
    "logit_max_minus_top5",
    "prob_mean",
    "prob_top5",
    "prob_top10",
    "prob_area_gt_0p5",
    "prob_area_gt_0p9",
]


def checkpoint_slug(name: str) -> str:
    stem = Path(str(name)).stem
    return "".join(char if char.isalnum() else "_" for char in stem).strip("_").lower()


@dataclass(frozen=True)
class HeadFit:
    name: str
    feature_columns: list[str]
    weights: list[float]
    bias: float
    mean: list[float]
    std: list[float]
    training_loss: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run bounded Sunlight fix diagnostics on frozen map summaries.")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--max-train-rows", type=int, default=4000)
    parser.add_argument("--max-valid-rows", type=int, default=2000)
    parser.add_argument("--max-long-side", type=int, default=768)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--checkpoint-name", default=DEFAULT_CHECKPOINT_NAME)
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--external-repo", type=Path, default=DEFAULT_EXTERNAL_REPO)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--force-extract", action="store_true")
    parser.add_argument("--head-epochs", type=int, default=400)
    parser.add_argument("--progress-every", type=int, default=10)
    return parser.parse_args()


def _top_fraction(values: torch.Tensor, fraction: float) -> torch.Tensor:
    k = max(1, int(math.ceil(values.numel() * fraction)))
    return torch.topk(values, k=k, largest=True, sorted=False).values.mean()


def _logmeanexp(values: torch.Tensor, tau: float) -> torch.Tensor:
    scaled = values / float(tau)
    return torch.logsumexp(scaled, dim=0).sub(math.log(values.numel())).mul(float(tau))


def map_feature_rows(batch: dict[str, Any], map_logits: torch.Tensor) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    masks = batch["valid_mask"].to(device=map_logits.device, dtype=torch.bool)
    labels = batch["label"].detach().cpu().numpy().astype(int).tolist()
    for index, image_id in enumerate(batch["id"]):
        values = map_logits[index].detach().float()[masks[index].expand_as(map_logits[index])].reshape(-1)
        probs = torch.sigmoid(values)
        top1 = _top_fraction(values, 0.01)
        top5 = _top_fraction(values, 0.05)
        top10 = _top_fraction(values, 0.10)
        p99 = torch.quantile(values, 0.99)
        row = {
            "id": str(image_id),
            "label": int(labels[index]),
            "logit_top1": float(top1.item()),
            "logit_top5": float(top5.item()),
            "logit_top10": float(top10.item()),
            "logit_mean": float(values.mean().item()),
            "logit_logmeanexp_tau1": float(_logmeanexp(values, 1.0).item()),
            "logit_logmeanexp_tau2": float(_logmeanexp(values, 2.0).item()),
            "logit_p99": float(p99.item()),
            "logit_max_minus_p99": float((values.max() - p99).item()),
            "logit_max_minus_top5": float((values.max() - top5).item()),
            "prob_mean": float(probs.mean().item()),
            "prob_top5": float(_top_fraction(probs, 0.05).item()),
            "prob_top10": float(_top_fraction(probs, 0.10).item()),
            "prob_area_gt_0p5": float((probs > 0.5).float().mean().item()),
            "prob_area_gt_0p9": float((probs > 0.9).float().mean().item()),
        }
        rows.append(row)
    return rows


def extract_features(args: argparse.Namespace, feature_path: Path) -> pd.DataFrame:
    if feature_path.exists() and not args.force_extract:
        return pd.read_csv(feature_path, dtype={"id": str, "split": str})
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    train_df, valid_df = load_fold_rows(fold=int(args.fold))
    train_df = stratified_cap(train_df, int(args.max_train_rows), seed=42 + int(args.fold))
    valid_df = stratified_cap(valid_df, int(args.max_valid_rows), seed=142 + int(args.fold))
    train_df = bucket_order_frame(
        train_df,
        data_root=Path("data"),
        max_long_side=int(args.max_long_side),
        batch_size=int(args.batch_size),
        seed=42 + int(args.fold),
        shuffle=False,
    )
    valid_df = bucket_order_frame(
        valid_df,
        data_root=Path("data"),
        max_long_side=int(args.max_long_side),
        batch_size=int(args.batch_size),
        seed=142 + int(args.fold),
        shuffle=False,
    )
    loaders = {
        "train": DataLoader(
            SunlightWeakDataset(train_df, Path("data"), max_long_side=int(args.max_long_side)),
            batch_size=int(args.batch_size),
            shuffle=False,
            num_workers=int(args.num_workers),
            pin_memory=device.type == "cuda",
            collate_fn=padded_collate,
        ),
        "valid": DataLoader(
            SunlightWeakDataset(valid_df, Path("data"), max_long_side=int(args.max_long_side)),
            batch_size=int(args.batch_size),
            shuffle=False,
            num_workers=int(args.num_workers),
            pin_memory=device.type == "cuda",
            collate_fn=padded_collate,
        ),
    }
    model = load_cuenet_model(args.checkpoint_dir / str(args.checkpoint_name), external_repo=args.external_repo, device=device)
    disable_cuenet_map_sigmoid(model)
    model.eval()
    started = time.perf_counter()
    rows: list[dict[str, Any]] = []
    with torch.inference_mode():
        for split, loader in loaders.items():
            for step, batch in enumerate(loader, start=1):
                images = batch["image"].to(device, non_blocking=True)
                outputs = model(images)
                map_logits = outputs[0]
                for row in map_feature_rows(batch, map_logits):
                    row["split"] = split
                    rows.append(row)
                if int(args.progress_every) > 0 and step % int(args.progress_every) == 0:
                    print(f"{split}: extracted {step * int(args.batch_size)} rows", flush=True)
    frame = pd.DataFrame(rows)
    frame["checkpoint_name"] = str(args.checkpoint_name)
    frame["max_long_side"] = int(args.max_long_side)
    frame["extract_seconds"] = time.perf_counter() - started
    if device.type == "cuda":
        frame["peak_gpu_memory_gb"] = float(torch.cuda.max_memory_allocated(device) / (1024**3))
    feature_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(feature_path, index=False)
    return frame


def metric_row(method: str, split: str, labels: np.ndarray, scores: np.ndarray) -> dict[str, Any]:
    metrics = score_metrics(labels.astype(int), scores.astype(float))
    return {
        "method": method,
        "split": split,
        "rows": int(len(labels)),
        "freuid_error_score": float(metrics.freuid_error_score),
        "audet": float(metrics.audet),
        "apcer_at_1pct_bpcer": float(metrics.apcer_at_1pct_bpcer),
        "auc_secondary": float(binary_auc(labels.astype(int), scores.astype(float))),
        "threshold_at_1pct_bpcer": float(metrics.threshold_at_1pct_bpcer),
        "score_min": float(np.min(scores)),
        "score_mean": float(np.mean(scores)),
        "score_max": float(np.max(scores)),
    }


def standardize(train: pd.DataFrame, valid: pd.DataFrame, columns: list[str]) -> tuple[torch.Tensor, torch.Tensor, np.ndarray, np.ndarray]:
    mean = train[columns].astype(float).mean().to_numpy(dtype=np.float32)
    std = train[columns].astype(float).std(ddof=0).replace(0.0, 1.0).to_numpy(dtype=np.float32)
    x_train = ((train[columns].to_numpy(dtype=np.float32) - mean) / std).astype(np.float32)
    x_valid = ((valid[columns].to_numpy(dtype=np.float32) - mean) / std).astype(np.float32)
    return torch.from_numpy(x_train), torch.from_numpy(x_valid), mean, std


def train_head(
    name: str,
    train: pd.DataFrame,
    valid: pd.DataFrame,
    columns: list[str],
    *,
    epochs: int,
    ranking_weight: float = 0.0,
    tail_weight: float = 0.0,
) -> tuple[HeadFit, np.ndarray, np.ndarray]:
    torch.manual_seed(1234)
    x_train, x_valid, mean, std = standardize(train, valid, columns)
    y_train = torch.from_numpy(train["label"].to_numpy(dtype=np.float32))
    model = nn.Linear(len(columns), 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.03, weight_decay=1e-3)
    final_loss = 0.0
    for _epoch in range(int(epochs)):
        logits = model(x_train).view(-1)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y_train)
        if ranking_weight > 0.0:
            fraud = logits[y_train >= 0.5]
            genuine = logits[y_train < 0.5]
            if fraud.numel() and genuine.numel():
                # Sample deterministic subsets to keep the pair matrix bounded.
                fraud = fraud[: min(512, fraud.numel())]
                genuine = genuine[: min(512, genuine.numel())]
                loss = loss + float(ranking_weight) * torch.relu(1.0 - fraud[:, None] + genuine[None, :]).mean()
        if tail_weight > 0.0:
            fraud = logits[y_train >= 0.5]
            if fraud.numel():
                k = max(1, int(math.ceil(float(fraud.numel()) * 0.25)))
                tail = torch.topk(fraud, k=k, largest=False, sorted=False).values
                loss = loss + float(tail_weight) * torch.nn.functional.binary_cross_entropy_with_logits(tail, torch.ones_like(tail))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        final_loss = float(loss.detach().item())
    with torch.no_grad():
        train_scores = torch.sigmoid(model(x_train).view(-1)).numpy()
        valid_scores = torch.sigmoid(model(x_valid).view(-1)).numpy()
        weights = model.weight.detach().view(-1).numpy().astype(float).tolist()
        bias = float(model.bias.detach().item())
    return (
        HeadFit(
            name=name,
            feature_columns=columns,
            weights=weights,
            bias=bias,
            mean=mean.astype(float).tolist(),
            std=std.astype(float).tolist(),
            training_loss=final_loss,
        ),
        train_scores,
        valid_scores,
    )


def direct_scores(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    return {
        "frozen_top1_pool": 1.0 / (1.0 + np.exp(-frame["logit_top1"].to_numpy(dtype=float))),
        "frozen_top5_pool": 1.0 / (1.0 + np.exp(-frame["logit_top5"].to_numpy(dtype=float))),
        "frozen_top10_pool": 1.0 / (1.0 + np.exp(-frame["logit_top10"].to_numpy(dtype=float))),
        "frozen_logmeanexp_tau1": 1.0 / (1.0 + np.exp(-frame["logit_logmeanexp_tau1"].to_numpy(dtype=float))),
        "frozen_logmeanexp_tau2": 1.0 / (1.0 + np.exp(-frame["logit_logmeanexp_tau2"].to_numpy(dtype=float))),
        "frozen_top1_spike_adjust_0p5": 1.0
        / (1.0 + np.exp(-(frame["logit_top1"].to_numpy(dtype=float) - 0.5 * frame["logit_max_minus_top5"].to_numpy(dtype=float)))),
        "frozen_top1_spike_adjust_1p0": 1.0
        / (1.0 + np.exp(-(frame["logit_top1"].to_numpy(dtype=float) - frame["logit_max_minus_top5"].to_numpy(dtype=float)))),
    }


def append_e005d_scores(frame: pd.DataFrame, fold: int) -> pd.DataFrame:
    oof_path = Path("outputs") / "oof" / "E005d_effv2s_384_e002_safe_aug_lr1e4_oof.csv"
    if oof_path.exists():
        e005d = pd.read_csv(oof_path, dtype={"id": str})
    else:
        e005d = load_e005d_fold(fold)
    e005d = e005d[["id", "score"]].rename(columns={"score": "e005d_oof_score"}).drop_duplicates("id")
    merged = frame.merge(e005d, on="id", how="left")
    if merged["e005d_oof_score"].isna().any():
        fold_scores = load_e005d_fold(fold)[["id", "score"]].rename(columns={"score": "e005d_oof_score_fold"})
        merged = merged.merge(fold_scores, on="id", how="left")
        merged["e005d_oof_score"] = merged["e005d_oof_score"].fillna(merged["e005d_oof_score_fold"])
        merged = merged.drop(columns=["e005d_oof_score_fold"])
    return merged


def markdown_table(frame: pd.DataFrame, columns: list[str]) -> str:
    view = frame[columns].copy()
    for column in view.columns:
        if pd.api.types.is_float_dtype(view[column]):
            view[column] = view[column].map(lambda value: "" if pd.isna(value) else f"{value:.6f}")
    view = view.astype(str)
    header = "| " + " | ".join(view.columns) + " |"
    separator = "| " + " | ".join(["---"] * len(view.columns)) + " |"
    rows = ["| " + " | ".join(row) + " |" for row in view.to_numpy()]
    return "\n".join([header, separator, *rows])


def write_report(metrics: pd.DataFrame, feature_path: Path, fits: list[HeadFit], args: argparse.Namespace, slug: str) -> Path:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    valid = metrics.loc[metrics["split"] == "valid"].sort_values(["freuid_error_score", "apcer_at_1pct_bpcer"])
    lines = [
        "# E022R Sunlight Fix Probe",
        "",
        "Numeric frozen-map summaries only; no raw maps, heatmaps, masks, public inference, or submissions were generated.",
        "",
        "## Setup",
        "",
        f"- Fold: `{args.fold}`.",
        f"- Checkpoint: `{args.checkpoint_name}`.",
        f"- Train/valid caps: `{args.max_train_rows}` / `{args.max_valid_rows}`.",
        f"- Feature cache: `{feature_path}`.",
        "",
        "## Valid Metrics",
        "",
        markdown_table(
            valid,
            [
                "method",
                "freuid_error_score",
                "audet",
                "apcer_at_1pct_bpcer",
                "auc_secondary",
                "threshold_at_1pct_bpcer",
                "score_min",
                "score_mean",
                "score_max",
            ],
        ),
        "",
        "## Learned Heads",
        "",
    ]
    for fit in fits:
        lines.extend(
            [
                f"### {fit.name}",
                "",
                f"- Features: `{', '.join(fit.feature_columns)}`.",
                f"- Final training loss: `{fit.training_loss:.6f}`.",
                "",
            ]
        )
    report_path = REPORT_DIR / f"{slug}_fix_probe_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


def main() -> None:
    args = parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    slug = checkpoint_slug(str(args.checkpoint_name))
    feature_path = OUTPUT_DIR / f"fold{args.fold}_{slug}_train{args.max_train_rows}_valid{args.max_valid_rows}_frozen_map_features.csv"
    features = extract_features(args, feature_path)
    features = append_e005d_scores(features, int(args.fold))
    train = features.loc[features["split"] == "train"].reset_index(drop=True)
    valid = features.loc[features["split"] == "valid"].reset_index(drop=True)

    metrics = []
    for split_name, split_frame in [("train", train), ("valid", valid)]:
        labels = split_frame["label"].to_numpy(dtype=int)
        for method, scores in direct_scores(split_frame).items():
            metrics.append(metric_row(method, split_name, labels, scores))
        if "e005d_oof_score" in split_frame:
            metrics.append(metric_row("e005d_oof_reference", split_name, labels, split_frame["e005d_oof_score"].to_numpy(dtype=float)))

    fits: list[HeadFit] = []
    head_specs = [
        ("frozen_map_stat_head_bce", FEATURE_COLUMNS, 0.0, 0.0),
        ("frozen_map_stat_head_ranking_tail", FEATURE_COLUMNS, 0.1, 0.1),
    ]
    if "e005d_oof_score" in features.columns and features["e005d_oof_score"].notna().all():
        head_specs.append(("hybrid_e005d_sunlight_stat_head", ["e005d_oof_score", *FEATURE_COLUMNS], 0.0, 0.0))
    for name, columns, ranking_weight, tail_weight in head_specs:
        fit, train_scores, valid_scores = train_head(
            name,
            train,
            valid,
            columns,
            epochs=int(args.head_epochs),
            ranking_weight=ranking_weight,
            tail_weight=tail_weight,
        )
        fits.append(fit)
        metrics.append(metric_row(name, "train", train["label"].to_numpy(dtype=int), train_scores))
        metrics.append(metric_row(name, "valid", valid["label"].to_numpy(dtype=int), valid_scores))

    metrics_frame = pd.DataFrame(metrics)
    metrics_frame["checkpoint_name"] = str(args.checkpoint_name)
    run_slug = f"{slug}_train{args.max_train_rows}_valid{args.max_valid_rows}_side{args.max_long_side}"
    metrics_path = REPORT_DIR / f"{run_slug}_fix_probe_metrics.csv"
    metrics_frame.to_csv(metrics_path, index=False)
    (REPORT_DIR / f"{run_slug}_fix_probe_head_fits.json").write_text(
        json.dumps([fit.__dict__ for fit in fits], indent=2) + "\n",
        encoding="utf-8",
    )
    report_path = write_report(metrics_frame, feature_path, fits, args, run_slug)
    print(f"metrics={metrics_path}", flush=True)
    print(f"report={report_path}", flush=True)


if __name__ == "__main__":
    main()
