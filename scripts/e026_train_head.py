#!/usr/bin/env python
from __future__ import annotations

import argparse
import copy
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from freuid.features.e026_feature_cache import E026FeatureDataset, assert_disjoint_caches, default_cache_dir
from freuid.metrics.freuid import score_metrics
from freuid.models.patch_token_residual_mil import (
    PatchTokenResidualMIL,
    PatchTokenResidualMILConfig,
    load_residual_head_checkpoint,
    residual_mil_loss,
    save_residual_head_checkpoint,
)
from freuid.pipeline import binary_auc, load_yaml


def seed_everything(seed: int) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def metric_bundle(labels: np.ndarray, scores: np.ndarray) -> dict[str, float | int]:
    metrics = score_metrics(labels, scores)
    return {
        "rows": int(len(labels)),
        "positives": int((labels == 1).sum()),
        "negatives": int((labels == 0).sum()),
        "freuid_error_score": float(metrics.freuid_error_score),
        "audet": float(metrics.audet),
        "apcer_at_1pct_bpcer": float(metrics.apcer_at_1pct_bpcer),
        "bpcer_at_threshold": float(metrics.bpcer_at_threshold),
        "threshold_at_1pct_bpcer": float(metrics.threshold_at_1pct_bpcer),
        "auc_secondary": float(binary_auc(labels, scores)),
    }


def to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        key: value.to(device, non_blocking=True) if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
    }


def make_loader(dataset: E026FeatureDataset, *, batch_size: int, shuffle: bool, seed: int, num_workers: int) -> DataLoader:
    generator = torch.Generator().manual_seed(int(seed))
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=bool(shuffle),
        num_workers=int(num_workers),
        pin_memory=torch.cuda.is_available(),
        persistent_workers=bool(num_workers > 0),
        generator=generator,
    )


def train_epoch(
    model: PatchTokenResidualMIL,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    *,
    device: torch.device,
    scaler: torch.amp.GradScaler,
    amp: bool,
    lambda_distill: float,
    lambda_sparse: float,
) -> dict[str, float]:
    model.train()
    totals = {"loss": 0.0, "bce": 0.0, "distill": 0.0, "sparse": 0.0}
    rows = 0
    for batch in loader:
        batch = to_device(batch, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=bool(amp and device.type == "cuda")):
            output = model(
                batch["tokens"],
                batch["base_logit"],
                batch["token_positions"],
                batch["token_categories"],
                batch["token_mask"],
            )
            loss, parts = residual_mil_loss(
                output,
                batch["label"],
                lambda_distill=lambda_distill,
                lambda_sparse=lambda_sparse,
            )
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        count = int(batch["label"].numel())
        rows += count
        totals["loss"] += float(loss.detach()) * count
        for key in ("bce", "distill", "sparse"):
            totals[key] += float(parts[key].detach()) * count
    return {key: value / max(1, rows) for key, value in totals.items()}


@torch.no_grad()
def evaluate_objective(
    model: PatchTokenResidualMIL,
    loader: DataLoader,
    *,
    device: torch.device,
    amp: bool,
    lambda_distill: float,
    lambda_sparse: float,
) -> dict[str, float]:
    model.eval()
    totals = {"loss": 0.0, "bce": 0.0, "distill": 0.0, "sparse": 0.0}
    rows = 0
    for batch in loader:
        batch = to_device(batch, device)
        with torch.amp.autocast("cuda", enabled=bool(amp and device.type == "cuda")):
            output = model(
                batch["tokens"],
                batch["base_logit"],
                batch["token_positions"],
                batch["token_categories"],
                batch["token_mask"],
            )
            loss, parts = residual_mil_loss(
                output,
                batch["label"],
                lambda_distill=lambda_distill,
                lambda_sparse=lambda_sparse,
            )
        count = int(batch["label"].numel())
        rows += count
        totals["loss"] += float(loss.detach()) * count
        for key in ("bce", "distill", "sparse"):
            totals[key] += float(parts[key].detach()) * count
    return {key: value / max(1, rows) for key, value in totals.items()}


@torch.no_grad()
def predict(model: PatchTokenResidualMIL, loader: DataLoader, device: torch.device, amp: bool) -> pd.DataFrame:
    model.eval()
    rows: list[dict[str, Any]] = []
    for batch in loader:
        ids = [str(value) for value in batch["id"]]
        batch = to_device(batch, device)
        with torch.amp.autocast("cuda", enabled=bool(amp and device.type == "cuda")):
            output = model(
                batch["tokens"],
                batch["base_logit"],
                batch["token_positions"],
                batch["token_categories"],
                batch["token_mask"],
            )
        attention = output.attention_weights.detach().float().cpu().numpy()
        categories = batch["token_categories"].detach().cpu().numpy()
        arrays = {
            "label": batch["label"].detach().cpu().numpy(),
            "base_logit": output.base_logit.detach().float().cpu().numpy(),
            "raw_residual": output.raw_residual.detach().float().cpu().numpy(),
            "bounded_residual": output.bounded_residual.detach().float().cpu().numpy(),
            "final_logit": output.final_logit.detach().float().cpu().numpy(),
            "score": output.final_probability.detach().float().cpu().numpy(),
            "attention_entropy": output.attention_entropy.detach().float().cpu().numpy(),
            "attention_max": output.attention_max.detach().float().cpu().numpy(),
        }
        for index, image_id in enumerate(ids):
            text_mask = categories[index] == 0
            code_mask = categories[index] == 4
            rows.append(
                {
                    "id": image_id,
                    **{key: float(value[index]) for key, value in arrays.items()},
                    "base_score": float(1.0 / (1.0 + np.exp(-arrays["base_logit"][index]))),
                    "attention_text": float(attention[index, text_mask].sum()),
                    "attention_code": float(attention[index, code_mask].sum()),
                }
            )
    frame = pd.DataFrame(rows)
    frame["label"] = frame["label"].astype(int)
    return frame


def train_fold(
    *,
    config: dict[str, Any],
    fold: int,
    cache_root: Path,
    checkpoint_root: Path,
    prediction_root: Path,
    run_name: str,
    max_epochs: int | None,
    max_train_rows: int | None,
    max_valid_rows: int | None,
    train_selection: str,
    valid_selection: str,
    device: torch.device,
) -> dict[str, Any]:
    seed = int(config["experiment"].get("seed", 42))
    seed_everything(seed)
    train_dir = default_cache_dir(cache_root, fold, "train")
    valid_dir = default_cache_dir(cache_root, fold, "valid")
    assert_disjoint_caches(train_dir, valid_dir, fold)
    train_dataset = E026FeatureDataset(
        train_dir,
        max_rows=max_train_rows,
        selection=train_selection,
        seed=seed,
    )
    valid_dataset = E026FeatureDataset(
        valid_dir,
        max_rows=max_valid_rows,
        selection=valid_selection,
        seed=seed,
    )

    training_cfg = config["training"]
    model_cfg = PatchTokenResidualMILConfig.from_dict(config.get("model"))
    model = PatchTokenResidualMIL(model_cfg).to(device)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable,
        lr=float(training_cfg.get("learning_rate", 1e-4)),
        weight_decay=float(training_cfg.get("weight_decay", 1e-4)),
    )
    amp = bool(training_cfg.get("amp", True))
    scaler = torch.amp.GradScaler("cuda", enabled=bool(amp and device.type == "cuda"))
    batch_size = int(training_cfg.get("batch_size", 256))
    num_workers = int(training_cfg.get("num_workers", 0))
    train_loader = make_loader(train_dataset, batch_size=batch_size, shuffle=True, seed=seed, num_workers=num_workers)
    train_eval_loader = make_loader(train_dataset, batch_size=batch_size, shuffle=False, seed=seed, num_workers=num_workers)
    valid_loader = make_loader(valid_dataset, batch_size=batch_size, shuffle=False, seed=seed, num_workers=num_workers)

    first = next(iter(valid_loader))
    first_device = to_device(first, device)
    model.eval()
    with torch.no_grad():
        initial = model(
            first_device["tokens"], first_device["base_logit"], first_device["token_positions"],
            first_device["token_categories"], first_device["token_mask"],
        )
    identity_max_error = float((initial.final_logit - initial.base_logit).abs().max().cpu())
    if identity_max_error > 1e-7:
        raise RuntimeError(f"Zero-initialized E026 head does not reproduce E005d logits: {identity_max_error}")

    lambda_distill = float(training_cfg.get("lambda_distill", 0.10))
    lambda_sparse = float(training_cfg.get("lambda_sparse", 0.01))
    initial_train_objective = evaluate_objective(
        model,
        train_eval_loader,
        device=device,
        amp=amp,
        lambda_distill=lambda_distill,
        lambda_sparse=lambda_sparse,
    )

    checkpoint_dir = checkpoint_root / run_name
    prediction_dir = prediction_root / run_name
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    prediction_dir.mkdir(parents=True, exist_ok=True)
    best_path = checkpoint_dir / f"{run_name}_fold{fold}_best.pt"
    final_path = checkpoint_dir / f"{run_name}_fold{fold}_final.pt"
    epochs = int(max_epochs or training_cfg.get("epochs", 10))
    patience = int(training_cfg.get("early_stopping_patience", 3))
    best_key = (float("inf"), float("inf"))
    stale = 0
    epoch_rows: list[dict[str, Any]] = []
    started = time.time()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(1, epochs + 1):
        train_stats = train_epoch(
            model,
            train_loader,
            optimizer,
            device=device,
            scaler=scaler,
            amp=amp,
            lambda_distill=lambda_distill,
            lambda_sparse=lambda_sparse,
        )
        train_eval_stats = evaluate_objective(
            model,
            train_eval_loader,
            device=device,
            amp=amp,
            lambda_distill=lambda_distill,
            lambda_sparse=lambda_sparse,
        )
        valid_predictions = predict(model, valid_loader, device, amp)
        metrics = metric_bundle(valid_predictions["label"].to_numpy(dtype=int), valid_predictions["score"].to_numpy(dtype=float))
        residual = valid_predictions["bounded_residual"].to_numpy(dtype=float)
        row = {
            "fold": int(fold),
            "epoch": int(epoch),
            **{f"train_{key}": float(value) for key, value in train_stats.items()},
            **{f"train_eval_{key}": float(value) for key, value in train_eval_stats.items()},
            **metrics,
            "residual_mean": float(np.mean(residual)),
            "residual_abs_mean": float(np.mean(np.abs(residual))),
            "residual_p99_abs": float(np.quantile(np.abs(residual), 0.99)),
        }
        epoch_rows.append(row)
        key = (float(metrics["freuid_error_score"]), float(metrics["apcer_at_1pct_bpcer"]))
        if key < best_key:
            best_key = key
            stale = 0
            save_residual_head_checkpoint(
                best_path,
                model,
                fold=fold,
                epoch=epoch,
                metrics=row,
                optimizer_state_dict=optimizer.state_dict(),
                extra={"identity_max_error": identity_max_error, "cache_root": str(cache_root)},
            )
        else:
            stale += 1
        print(json.dumps({"fold": fold, "epoch": epoch, "train_loss": train_stats["loss"], **metrics}))
        if stale >= patience:
            break

    save_residual_head_checkpoint(
        final_path,
        model,
        fold=fold,
        epoch=int(epoch_rows[-1]["epoch"]),
        metrics=epoch_rows[-1],
        optimizer_state_dict=optimizer.state_dict(),
        extra={"identity_max_error": identity_max_error, "cache_root": str(cache_root)},
    )
    best_model, best_payload = load_residual_head_checkpoint(best_path, device)
    best_predictions = predict(best_model, valid_loader, device, amp)
    best_predictions.insert(1, "fold", int(fold))
    prediction_path = prediction_dir / f"fold{fold}_predictions.csv"
    best_predictions.to_csv(prediction_path, index=False)
    epoch_path = prediction_dir / f"fold{fold}_epoch_metrics.csv"
    pd.DataFrame(epoch_rows).to_csv(epoch_path, index=False)
    runtime = time.time() - started
    peak_gb = float(torch.cuda.max_memory_allocated(device) / 1024**3) if device.type == "cuda" else 0.0
    summary = {
        "fold": int(fold),
        "run_name": run_name,
        "best_epoch": int(best_payload["epoch"]),
        "best_metrics": best_payload["metrics"],
        "identity_max_error": identity_max_error,
        "initial_train_objective": initial_train_objective,
        "final_train_objective": {
            key: float(epoch_rows[-1][f"train_eval_{key}"])
            for key in ("loss", "bce", "distill", "sparse")
        },
        "training_objective_decreased": bool(
            float(epoch_rows[-1]["train_eval_loss"]) < float(initial_train_objective["loss"])
        ),
        "train_rows": len(train_dataset),
        "valid_rows": len(valid_dataset),
        "train_selection": str(train_selection),
        "valid_selection": str(valid_selection),
        "runtime_seconds": float(runtime),
        "peak_gpu_memory_gb": peak_gb,
        "best_checkpoint": str(best_path),
        "final_checkpoint": str(final_path),
        "predictions": str(prediction_path),
        "epoch_metrics": str(epoch_path),
    }
    (prediction_dir / f"fold{fold}_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train E026 gated-attention residual head from frozen feature caches.")
    parser.add_argument("--config", type=Path, default=Path("configs/E026_patch_token_residual_mil_head.yaml"))
    parser.add_argument("--folds", nargs="+", type=int, default=[0])
    parser.add_argument("--cache-root", type=Path, default=None)
    parser.add_argument("--run-name", default="E026_patch_token_residual_mil_head")
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--max-train-rows", type=int, default=None)
    parser.add_argument("--max-valid-rows", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None, help="Smoke/runtime override; the configured value remains the default.")
    parser.add_argument(
        "--train-selection",
        choices=["head", "balanced", "hardest_base_loss", "hardest_base_loss_balanced"],
        default="head",
    )
    parser.add_argument(
        "--valid-selection",
        choices=["head", "balanced", "hardest_base_loss", "hardest_base_loss_balanced"],
        default="head",
    )
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    config = load_yaml(args.config)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested for E026 head training but unavailable")
    cache_root = args.cache_root or Path(config["cache"]["root"])
    summaries = []
    for fold in args.folds:
        requested_batch = int(args.batch_size or config["training"].get("batch_size", 256))
        batch_candidates = list(dict.fromkeys([requested_batch, max(1, requested_batch // 2), max(1, requested_batch // 4)]))
        oom_adjustments = []
        for batch_size in batch_candidates:
            attempt_config = copy.deepcopy(config)
            attempt_config["training"]["batch_size"] = int(batch_size)
            try:
                summary = train_fold(
                    config=attempt_config,
                    fold=int(fold),
                    cache_root=cache_root,
                    checkpoint_root=Path(config["outputs"]["checkpoints"]),
                    prediction_root=Path(config["outputs"]["predictions"]),
                    run_name=str(args.run_name),
                    max_epochs=args.max_epochs,
                    max_train_rows=args.max_train_rows,
                    max_valid_rows=args.max_valid_rows,
                    train_selection=str(args.train_selection),
                    valid_selection=str(args.valid_selection),
                    device=device,
                )
                break
            except torch.cuda.OutOfMemoryError:
                oom_adjustments.append({"failed_batch_size": int(batch_size), "next_action": "clear_cuda_and_reduce_batch"})
                torch.cuda.empty_cache()
        else:
            raise RuntimeError(f"E026 head training exhausted OOM batch fallbacks: {batch_candidates}")
        summary["requested_batch_size"] = requested_batch
        summary["effective_batch_size"] = int(batch_size)
        summary["oom_adjustments"] = oom_adjustments
        summary_path = Path(config["outputs"]["predictions"]) / str(args.run_name) / f"fold{int(fold)}_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        summaries.append(summary)
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
