from __future__ import annotations

import argparse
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

from freuid.features.e027_feature_cache import (
    E027FeatureDataset,
    assert_disjoint_caches,
    balanced_subset,
    default_cache_dir,
    known_public_ids,
)
from freuid.losses.hard_tail_pairwise import construct_bounded_pairs, hard_tail_objective
from freuid.metrics.freuid import score_metrics
from freuid.models.hard_tail_residual_head import (
    EXPERIMENT_ID,
    HardTailResidualConfig,
    HardTailResidualHead,
    load_head_checkpoint,
    save_head_checkpoint,
)
from freuid.pipeline import binary_auc, load_yaml
from freuid.sampling.hard_tail_sampler import HardPools, MixedHardTailBatchSampler, select_hard_pools


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write(chr(10))


def seed_everything(seed: int) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def output_dir(root: Path, run_name: str) -> Path:
    return root if run_name == EXPERIMENT_ID else root / run_name


def metric_bundle(labels: np.ndarray, scores: np.ndarray) -> dict[str, float | int]:
    metrics = score_metrics(labels, scores)
    threshold = float(metrics.threshold_at_1pct_bpcer)
    prediction = scores >= threshold
    fraud = labels == 1
    genuine = labels == 0
    return {
        "rows": int(len(labels)),
        "positives": int(fraud.sum()),
        "negatives": int(genuine.sum()),
        "freuid_error_score": float(metrics.freuid_error_score),
        "audet": float(metrics.audet),
        "apcer_at_1pct_bpcer": float(metrics.apcer_at_1pct_bpcer),
        "bpcer_at_threshold": float(metrics.bpcer_at_threshold),
        "threshold_at_1pct_bpcer": threshold,
        "auc_secondary": float(binary_auc(labels, scores)),
        "false_negatives": int((fraud & ~prediction).sum()),
        "false_positives": int((genuine & prediction).sum()),
    }


def to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        key: value.to(device, non_blocking=True) if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
    }


def make_eval_loader(dataset: E027FeatureDataset, batch_size: int, num_workers: int) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=False,
        num_workers=int(num_workers),
        pin_memory=torch.cuda.is_available(),
        persistent_workers=bool(num_workers > 0),
    )


def loss_kwargs(training: dict[str, Any]) -> dict[str, float]:
    return {
        "margin": float(training["margin"]),
        "lambda_rank": float(training["lambda_rank"]),
        "lambda_anchor": float(training["lambda_anchor"]),
        "lambda_sparse": float(training["lambda_sparse"]),
    }


def train_epoch(
    model: HardTailResidualHead,
    loader: DataLoader,
    sampler: MixedHardTailBatchSampler,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    *,
    device: torch.device,
    amp: bool,
    training: dict[str, Any],
    epoch: int,
    seed: int,
) -> dict[str, float | int]:
    model.train()
    sampler.set_epoch(epoch)
    totals = {"loss": 0.0, "bce": 0.0, "rank": 0.0, "anchor": 0.0, "sparse": 0.0}
    rows = 0
    pair_count = 0
    steps_with_pairs = 0
    pair_generator = torch.Generator().manual_seed(seed + epoch * 7919)
    for batch in loader:
        batch = to_device(batch, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=bool(amp and device.type == "cuda")):
            output = model(batch["feature"], batch["base_logit"])
            paired = construct_bounded_pairs(
                output.final_logit[batch["is_hard_genuine"].bool()],
                output.final_logit[batch["is_hard_fraud"].bool()],
                max_pairs=int(training["pair_cap"]),
                repeats=int(training["pair_repeats"]),
                generator=pair_generator,
            )
            parts = hard_tail_objective(output, batch["label"], *paired, **loss_kwargs(training))
        scaler.scale(parts.total).backward()
        scaler.step(optimizer)
        scaler.update()
        count = int(batch["label"].numel())
        rows += count
        pair_count += int(parts.pair_count)
        steps_with_pairs += int(parts.pair_count > 0)
        for key in totals:
            value = parts.total if key == "loss" else getattr(parts, key)
            totals[key] += float(value.detach()) * count
    return {
        **{key: value / max(1, rows) for key, value in totals.items()},
        "rows_sampled": int(rows),
        "ranking_pairs": int(pair_count),
        "steps_with_pairs": int(steps_with_pairs),
        "steps": int(len(loader)),
    }


@torch.no_grad()
def predict(
    model: HardTailResidualHead,
    dataset: E027FeatureDataset,
    loader: DataLoader,
    device: torch.device,
    amp: bool,
) -> pd.DataFrame:
    model.eval()
    ids: list[str] = []
    rows: list[int] = []
    arrays: dict[str, list[np.ndarray]] = {
        key: [] for key in (
            "label", "base_logit", "raw_residual", "bounded_residual", "final_logit",
            "score", "is_hard_genuine", "is_hard_fraud",
        )
    }
    for batch in loader:
        ids.extend(str(value) for value in batch["id"])
        rows.extend(int(value) for value in batch["row"])
        moved = to_device(batch, device)
        with torch.amp.autocast("cuda", enabled=bool(amp and device.type == "cuda")):
            output = model(moved["feature"], moved["base_logit"])
        values = {
            "label": moved["label"],
            "base_logit": output.base_logit,
            "raw_residual": output.raw_residual,
            "bounded_residual": output.bounded_residual,
            "final_logit": output.final_logit,
            "score": output.final_probability,
            "is_hard_genuine": moved["is_hard_genuine"],
            "is_hard_fraud": moved["is_hard_fraud"],
        }
        for key, value in values.items():
            arrays[key].append(value.detach().float().cpu().numpy())
    frame = pd.DataFrame({"id": ids, "row": rows})
    for key, values in arrays.items():
        frame[key] = np.concatenate(values)
    frame["label"] = frame["label"].astype(int)
    frame["is_hard_genuine"] = frame["is_hard_genuine"].astype(bool)
    frame["is_hard_fraud"] = frame["is_hard_fraud"].astype(bool)
    frame["base_score"] = 1.0 / (1.0 + np.exp(-frame["base_logit"].to_numpy(dtype=float)))
    metadata = dataset.metadata.copy()
    metadata["_row"] = np.arange(len(metadata), dtype=int)
    keep = [column for column in ("_row", "type", "country", "subtype", "is_digital") if column in metadata]
    frame = frame.merge(metadata[keep], left_on="row", right_on="_row", how="left", validate="one_to_one").drop(columns=["_row"])
    return frame


def pool_summary(
    fold: int,
    metadata: pd.DataFrame,
    labels: np.ndarray,
    logits: np.ndarray,
    global_indices: np.ndarray,
    pools: HardPools,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    local_to_global = np.asarray(global_indices, dtype=np.int64)
    pool_rows = []
    selected_rows = []
    definitions = (
        ("hard_genuine", pools.genuine_indices, pools.genuine_threshold),
        ("hard_fraud", pools.fraud_indices, pools.fraud_threshold),
    )
    for name, local_indices, threshold in definitions:
        global_rows = local_to_global[local_indices]
        selected = metadata.iloc[global_rows].copy()
        selected["pool"] = name
        selected["base_logit"] = logits[local_indices]
        selected_rows.append(selected)
        scores = logits[local_indices]
        base = {
            "fold": fold,
            "pool": name,
            "dimension": "overall",
            "group": "all",
            "count": len(local_indices),
            "fraction": len(local_indices) / len(labels),
            "threshold": threshold,
            "score_min": float(np.min(scores)),
            "score_p01": float(np.quantile(scores, 0.01)),
            "score_p05": float(np.quantile(scores, 0.05)),
            "score_p50": float(np.quantile(scores, 0.50)),
            "score_p95": float(np.quantile(scores, 0.95)),
            "score_p99": float(np.quantile(scores, 0.99)),
            "score_max": float(np.max(scores)),
        }
        pool_rows.append(base)
        for column in ("type", "country", "subtype", "is_digital"):
            if column not in selected:
                continue
            counts = selected[column].astype(str).value_counts(dropna=False)
            for group, count in counts.items():
                pool_rows.append({
                    **base,
                    "dimension": column,
                    "group": str(group),
                    "count": int(count),
                    "fraction": float(count / len(selected)),
                })
    return pd.DataFrame(pool_rows), pd.concat(selected_rows, ignore_index=True)


def train_fold(
    config: dict[str, Any],
    fold: int,
    *,
    run_name: str,
    device: torch.device,
    max_epochs: int | None = None,
    max_train_rows: int | None = None,
    max_valid_rows: int | None = None,
    batch_size_override: int | None = None,
) -> dict[str, Any]:
    seed = int(config["experiment"]["seed"])
    seed_everything(seed)
    cache_root = Path(config["cache"]["root"])
    train_dir = default_cache_dir(cache_root, fold, "train")
    valid_dir = default_cache_dir(cache_root, fold, "valid")
    assert_disjoint_caches(train_dir, valid_dir, fold)

    all_train_labels = np.load(train_dir / "labels.npy", mmap_mode="r")
    all_train_logits = np.load(train_dir / "base_logits.npy", mmap_mode="r")
    all_valid_labels = np.load(valid_dir / "labels.npy", mmap_mode="r")
    train_indices = balanced_subset(all_train_labels, max_train_rows, seed)
    valid_indices = balanced_subset(all_valid_labels, max_valid_rows, seed + 1)
    train_metadata = pd.read_csv(train_dir / "metadata.csv", dtype={"id": str})
    valid_metadata = pd.read_csv(valid_dir / "metadata.csv", dtype={"id": str})
    local_labels = np.asarray(all_train_labels[train_indices], dtype=np.int8)
    local_logits = np.asarray(all_train_logits[train_indices], dtype=np.float32)
    local_ids = train_metadata.iloc[train_indices]["id"].astype(str).to_numpy()
    pools = select_hard_pools(
        local_labels,
        local_logits,
        ids=local_ids,
        validation_ids=set(valid_metadata["id"].astype(str)),
        public_ids=known_public_ids(),
        genuine_fraction=float(config["training"]["hard_genuine_fraction"]),
        fraud_fraction=float(config["training"]["hard_fraud_fraction"]),
    )
    global_hard_genuine = set(train_indices[pools.genuine_indices].tolist())
    global_hard_fraud = set(train_indices[pools.fraud_indices].tolist())
    train_dataset = E027FeatureDataset(
        train_dir,
        train_indices,
        hard_genuine=global_hard_genuine,
        hard_fraud=global_hard_fraud,
    )
    valid_dataset = E027FeatureDataset(valid_dir, valid_indices)

    training = config["training"]
    batch_size = int(batch_size_override or training["batch_size"])
    sampler = MixedHardTailBatchSampler(local_labels, pools, batch_size, seed=seed)
    train_loader = DataLoader(
        train_dataset,
        batch_sampler=sampler,
        num_workers=int(training["num_workers"]),
        pin_memory=device.type == "cuda",
    )
    train_eval_loader = make_eval_loader(train_dataset, batch_size, int(training["num_workers"]))
    valid_loader = make_eval_loader(valid_dataset, batch_size, int(training["num_workers"]))

    model = HardTailResidualHead(HardTailResidualConfig.from_dict(config["model"])).to(device)
    if sum(parameter.numel() for parameter in model.parameters()) != int(config["model"]["input_dim"]) + 1:
        raise RuntimeError("E027A trainable parameter count is not the declared linear head")
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
    )
    amp = bool(training["amp"])
    scaler = torch.amp.GradScaler("cuda", enabled=bool(amp and device.type == "cuda"))

    first = next(iter(valid_loader))
    first = to_device(first, device)
    with torch.no_grad():
        initial = model(first["feature"], first["base_logit"])
    identity_error = float((initial.final_logit - initial.base_logit).abs().max().cpu())
    if identity_error != 0.0:
        raise RuntimeError(f"E027A identity failure: {identity_error}")

    checkpoint_root = output_dir(Path(config["outputs"]["checkpoints"]), run_name)
    prediction_root = output_dir(Path(config["outputs"]["predictions"]), run_name)
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    prediction_root.mkdir(parents=True, exist_ok=True)
    best_path = checkpoint_root / f"{run_name}_fold{fold}_best.pt"
    final_path = checkpoint_root / f"{run_name}_fold{fold}_final.pt"
    epochs = int(max_epochs or training["epochs"])
    patience = int(training["early_stopping_patience"])
    best_key = (float("inf"), float("inf"))
    stale = 0
    epoch_rows = []
    started = time.time()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for epoch in range(1, epochs + 1):
        train_stats = train_epoch(
            model,
            train_loader,
            sampler,
            optimizer,
            scaler,
            device=device,
            amp=amp,
            training=training,
            epoch=epoch,
            seed=seed,
        )
        valid_predictions = predict(model, valid_dataset, valid_loader, device, amp)
        metrics = metric_bundle(
            valid_predictions["label"].to_numpy(dtype=int),
            valid_predictions["score"].to_numpy(dtype=float),
        )
        residual = valid_predictions["bounded_residual"].to_numpy(dtype=float)
        row = {
            "fold": fold,
            "epoch": epoch,
            **{f"train_{key}": value for key, value in train_stats.items()},
            **metrics,
            "residual_mean": float(residual.mean()),
            "residual_std": float(residual.std()),
            "residual_abs_mean": float(np.abs(residual).mean()),
            "residual_max_abs": float(np.abs(residual).max(initial=0.0)),
        }
        epoch_rows.append(row)
        key = (float(metrics["freuid_error_score"]), float(metrics["apcer_at_1pct_bpcer"]))
        if key < best_key:
            best_key = key
            stale = 0
            save_head_checkpoint(
                best_path,
                model,
                fold=fold,
                epoch=epoch,
                metrics=row,
                optimizer_state_dict=optimizer.state_dict(),
                extra={
                    "identity_max_error": identity_error,
                    "hard_genuine_threshold": pools.genuine_threshold,
                    "hard_fraud_threshold": pools.fraud_threshold,
                    "hard_genuine_count": len(pools.genuine_indices),
                    "hard_fraud_count": len(pools.fraud_indices),
                    "fixed_training_config": training,
                },
            )
        else:
            stale += 1
        print(json.dumps({"fold": fold, "epoch": epoch, **train_stats, **metrics}))
        if stale >= patience:
            break

    save_head_checkpoint(
        final_path,
        model,
        fold=fold,
        epoch=epoch_rows[-1]["epoch"],
        metrics=epoch_rows[-1],
        optimizer_state_dict=optimizer.state_dict(),
        extra={"identity_max_error": identity_error, "fixed_training_config": training},
    )
    best_model, best_payload = load_head_checkpoint(best_path, device)
    train_predictions = predict(best_model, train_dataset, train_eval_loader, device, amp)
    valid_predictions = predict(best_model, valid_dataset, valid_loader, device, amp)
    train_predictions.insert(1, "fold", fold)
    valid_predictions.insert(1, "fold", fold)
    train_predictions.to_csv(prediction_root / f"fold{fold}_train_predictions.csv", index=False)
    valid_predictions.to_csv(prediction_root / f"fold{fold}_predictions.csv", index=False)
    pd.DataFrame(epoch_rows).to_csv(prediction_root / f"fold{fold}_epoch_metrics.csv", index=False)

    summary_frame, pool_frame = pool_summary(
        fold, train_metadata, local_labels, local_logits, train_indices, pools
    )
    summary_frame.to_csv(prediction_root / f"fold{fold}_hard_pool_summary.csv", index=False)
    pool_frame.to_csv(prediction_root / f"fold{fold}_hard_pools.csv", index=False)
    pairing = pd.DataFrame(epoch_rows)[
        ["fold", "epoch", "train_ranking_pairs", "train_steps_with_pairs", "train_steps", "train_rank", "train_loss"]
    ]
    pairing.to_csv(prediction_root / f"fold{fold}_pairing_diagnostics.csv", index=False)

    runtime = time.time() - started
    peak_gb = float(torch.cuda.max_memory_allocated(device) / 1024**3) if device.type == "cuda" else 0.0
    summary = {
        "fold": fold,
        "run_name": run_name,
        "identity_max_error": identity_error,
        "train_rows": len(train_dataset),
        "valid_rows": len(valid_dataset),
        "hard_genuine_rows": len(pools.genuine_indices),
        "hard_fraud_rows": len(pools.fraud_indices),
        "hard_genuine_threshold": pools.genuine_threshold,
        "hard_fraud_threshold": pools.fraud_threshold,
        "best_epoch": int(best_payload["epoch"]),
        "best_metrics": best_payload["metrics"],
        "first_train_loss": float(epoch_rows[0]["train_loss"]),
        "final_train_loss": float(epoch_rows[-1]["train_loss"]),
        "total_loss_decreased": bool(epoch_rows[-1]["train_loss"] < epoch_rows[0]["train_loss"]),
        "runtime_seconds": runtime,
        "peak_gpu_memory_gb": peak_gb,
        "best_checkpoint": str(best_path),
        "final_checkpoint": str(final_path),
    }
    write_json(prediction_root / f"fold{fold}_summary.json", summary)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the fixed E027A hard-tail pairwise residual head.")
    parser.add_argument("--config", type=Path, default=Path("configs/E027A_e005d_hard_tail_pairwise_residual_head.yaml"))
    parser.add_argument("--folds", nargs="+", type=int, default=[0])
    parser.add_argument("--run-name", default=EXPERIMENT_ID)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--max-train-rows", type=int, default=None)
    parser.add_argument("--max-valid-rows", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml(args.config)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    summaries = []
    for fold in args.folds:
        summaries.append(
            train_fold(
                config,
                int(fold),
                run_name=args.run_name,
                device=device,
                max_epochs=args.max_epochs,
                max_train_rows=args.max_train_rows,
                max_valid_rows=args.max_valid_rows,
                batch_size_override=args.batch_size,
            )
        )
    root = output_dir(Path(config["outputs"]["predictions"]), args.run_name)
    write_json(root / "training_summary.json", summaries)
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
