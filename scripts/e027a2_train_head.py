from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from freuid.features.e027_feature_cache import E027FeatureDataset, assert_disjoint_caches, balanced_subset, default_cache_dir, known_public_ids
from freuid.losses.hard_tail_pairwise import hard_tail_objective
from freuid.models.hard_tail_residual_head import HardTailResidualConfig, HardTailResidualHead, load_head_checkpoint, save_head_checkpoint
from freuid.pipeline import load_yaml
from freuid.sampling.crossfitted_hard_tail import SourceFoldBalancedBatchSampler, select_crossfitted_hard_pools, validate_and_join_oof
from freuid.sampling.semi_hard_pairing import construct_semi_hard_pairs, pair_diagnostics
from scripts.e027_train_head import make_eval_loader, metric_bundle, predict, seed_everything, to_device, write_json


RUN_ID = "E027A2_crossfitted_hard_tail_pairwise_residual_head"


def output_dir(root: Path, run_name: str) -> Path:
    return root if run_name == RUN_ID else root / run_name


def loss_kwargs(training: dict[str, Any]) -> dict[str, float]:
    return {key: float(training[key]) for key in ("margin", "lambda_rank", "lambda_anchor", "lambda_sparse")}


def train_epoch(model, loader, sampler, optimizer, scaler, *, device, amp, training, epoch):
    model.train()
    sampler.set_epoch(epoch)
    totals = {key: 0.0 for key in ("loss", "bce", "rank", "anchor", "sparse")}
    rows = pair_count = steps_with_pairs = 0
    gap_parts = []
    for batch in loader:
        batch = to_device(batch, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=bool(amp and device.type == "cuda")):
            output = model(batch["feature"], batch["base_logit"])
            paired = construct_semi_hard_pairs(
                output.final_logit, output.base_logit, batch["is_hard_genuine"], batch["is_hard_fraud"],
                max_pairs=int(training["pair_cap"]), shifts=int(training["pair_repeats"]),
                margin=float(training["margin"]), near_margin=float(training["near_margin_offset"]),
            )
            parts = hard_tail_objective(output, batch["label"], paired.genuine_logits, paired.fraud_logits, **loss_kwargs(training))
        scaler.scale(parts.total).backward()
        scaler.step(optimizer)
        scaler.update()
        count = int(batch["label"].numel())
        rows += count
        pair_count += int(parts.pair_count)
        steps_with_pairs += int(parts.pair_count > 0)
        if paired.genuine_indices.numel():
            gap_parts.append((output.base_logit[paired.fraud_indices] - output.base_logit[paired.genuine_indices]).detach().float().cpu().numpy())
        for key in totals:
            value = parts.total if key == "loss" else getattr(parts, key)
            totals[key] += float(value.detach()) * count
    gaps = np.concatenate(gap_parts) if gap_parts else np.array([])
    diag = pair_diagnostics(np.zeros(len(gaps)), gaps, margin=float(training["margin"]), near_margin=float(training["near_margin_offset"]))
    return {**{key: value / max(1, rows) for key, value in totals.items()}, "rows_sampled": rows,
            "ranking_pairs": pair_count, "steps_with_pairs": steps_with_pairs, "steps": len(loader),
            **{f"base_pair_{key}": value for key, value in diag.items()}}


def add_oof_provenance(frame: pd.DataFrame, oof: pd.DataFrame) -> pd.DataFrame:
    provenance = oof[["id", "fold", "score", "logit"]].rename(
        columns={"fold": "source_fold", "score": "crossfit_score", "logit": "crossfit_logit"}
    )
    return frame.merge(provenance, on="id", how="left", validate="one_to_one")


def train_fold(config: dict[str, Any], fold: int, *, run_name: str, device: torch.device,
               max_epochs: int | None = None, max_train_rows: int | None = None,
               max_valid_rows: int | None = None, batch_size_override: int | None = None) -> dict[str, Any]:
    seed = int(config["experiment"]["seed"])
    seed_everything(seed)
    cache_root = Path(config["cache"]["root"])
    train_dir, valid_dir = default_cache_dir(cache_root, fold, "train"), default_cache_dir(cache_root, fold, "valid")
    assert_disjoint_caches(train_dir, valid_dir, fold)
    all_train_labels = np.load(train_dir / "labels.npy", mmap_mode="r")
    all_valid_labels = np.load(valid_dir / "labels.npy", mmap_mode="r")
    train_indices = balanced_subset(all_train_labels, max_train_rows, seed)
    valid_indices = balanced_subset(all_valid_labels, max_valid_rows, seed + 1)
    train_metadata = pd.read_csv(train_dir / "metadata.csv", dtype={"id": str})
    valid_metadata = pd.read_csv(valid_dir / "metadata.csv", dtype={"id": str})
    local_metadata = train_metadata.iloc[train_indices].reset_index(drop=True)
    local_labels = np.asarray(all_train_labels[train_indices], dtype=np.int8)
    oof = pd.read_csv(config["source"]["crossfitted_oof"], dtype={"id": str})
    joined = validate_and_join_oof(local_metadata, local_labels, oof, outer_fold=fold,
                                   validation_ids=set(valid_metadata["id"]), public_ids=known_public_ids())
    pools = select_crossfitted_hard_pools(
        joined, genuine_fraction=float(config["training"]["hard_genuine_fraction"]),
        fraud_fraction=float(config["training"]["hard_fraud_fraction"]),
    )
    global_hard_g = set(train_indices[pools.genuine_indices].tolist())
    global_hard_f = set(train_indices[pools.fraud_indices].tolist())
    train_dataset = E027FeatureDataset(train_dir, train_indices, hard_genuine=global_hard_g, hard_fraud=global_hard_f)
    valid_dataset = E027FeatureDataset(valid_dir, valid_indices)
    training = config["training"]
    batch_size = int(batch_size_override or training["batch_size"])
    sampler = SourceFoldBalancedBatchSampler(local_labels, pools, batch_size, seed=seed)
    train_loader = DataLoader(train_dataset, batch_sampler=sampler, num_workers=int(training["num_workers"]), pin_memory=device.type == "cuda")
    train_eval_loader = make_eval_loader(train_dataset, batch_size, int(training["num_workers"]))
    valid_loader = make_eval_loader(valid_dataset, batch_size, int(training["num_workers"]))

    model = HardTailResidualHead(HardTailResidualConfig.from_dict(config["model"])).to(device)
    if sum(parameter.numel() for parameter in model.parameters()) != 1281:
        raise RuntimeError("E027A2 must have exactly 1,281 trainable parameters")
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(training["learning_rate"]), weight_decay=float(training["weight_decay"]))
    amp = bool(training["amp"])
    scaler = torch.amp.GradScaler("cuda", enabled=bool(amp and device.type == "cuda"))
    first = to_device(next(iter(valid_loader)), device)
    with torch.no_grad():
        initial = model(first["feature"], first["base_logit"])
    identity_error = float((initial.final_logit - initial.base_logit).abs().max().cpu())
    if identity_error != 0:
        raise RuntimeError(f"Identity initialization failed: {identity_error}")

    checkpoint_root = output_dir(Path(config["outputs"]["checkpoints"]), run_name)
    prediction_root = output_dir(Path(config["outputs"]["predictions"]), run_name)
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    prediction_root.mkdir(parents=True, exist_ok=True)
    best_path = checkpoint_root / f"{run_name}_fold{fold}_best.pt"
    final_path = checkpoint_root / f"{run_name}_fold{fold}_final.pt"
    epochs, patience = int(max_epochs or training["epochs"]), int(training["early_stopping_patience"])
    best_key, stale, epoch_rows, sampling_rows = (float("inf"), float("inf")), 0, [], []
    started = time.time()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for epoch in range(1, epochs + 1):
        train_stats = train_epoch(model, train_loader, sampler, optimizer, scaler, device=device, amp=amp, training=training, epoch=epoch)
        trace = sampler.last_trace.copy()
        trace["outer_fold"], trace["epoch"] = fold, epoch
        trace["country"] = trace["cache_row"].map(local_metadata["country"].astype(str))
        for dimension, subset in (("source_fold", trace.query("component != 'random'")), ("country", trace.query("component != 'random'"))):
            counts = subset.groupby(["component", dimension]).size()
            for (component, group), count in counts.items():
                sampling_rows.append({"outer_fold": fold, "epoch": epoch, "component": component, "dimension": dimension,
                                      "group": group, "count": int(count), "fraction": float(count / len(subset.query("component == @component")))})
        valid_predictions = predict(model, valid_dataset, valid_loader, device, amp)
        metrics = metric_bundle(valid_predictions["label"].to_numpy(int), valid_predictions["score"].to_numpy(float))
        residual = valid_predictions["bounded_residual"].to_numpy(float)
        row = {"fold": fold, "epoch": epoch, **{f"train_{key}": value for key, value in train_stats.items()}, **metrics,
               "residual_mean": float(residual.mean()), "residual_std": float(residual.std()),
               "residual_abs_mean": float(np.abs(residual).mean()), "residual_max_abs": float(np.abs(residual).max(initial=0))}
        epoch_rows.append(row)
        key = (float(metrics["freuid_error_score"]), float(metrics["apcer_at_1pct_bpcer"]))
        if key < best_key:
            best_key, stale = key, 0
            save_head_checkpoint(best_path, model, fold=fold, epoch=epoch, metrics=row, optimizer_state_dict=optimizer.state_dict(),
                                 extra={"run_id": RUN_ID, "identity_max_error": identity_error, "hard_genuine_count": len(pools.genuine_indices),
                                        "hard_fraud_count": len(pools.fraud_indices), "fixed_training_config": training})
        else:
            stale += 1
        print(json.dumps({"fold": fold, "epoch": epoch, **train_stats, **metrics}))
        if stale >= patience:
            break

    save_head_checkpoint(final_path, model, fold=fold, epoch=epoch_rows[-1]["epoch"], metrics=epoch_rows[-1],
                         optimizer_state_dict=optimizer.state_dict(), extra={"run_id": RUN_ID, "fixed_training_config": training})
    best_model, best_payload = load_head_checkpoint(best_path, device)
    train_predictions = add_oof_provenance(predict(best_model, train_dataset, train_eval_loader, device, amp), oof)
    valid_predictions = add_oof_provenance(predict(best_model, valid_dataset, valid_loader, device, amp), oof)
    train_predictions.insert(1, "fold", fold)
    valid_predictions.insert(1, "fold", fold)
    train_predictions.to_csv(prediction_root / f"fold{fold}_train_predictions.csv", index=False)
    valid_predictions.to_csv(prediction_root / f"fold{fold}_predictions.csv", index=False)
    pd.DataFrame(epoch_rows).to_csv(prediction_root / f"fold{fold}_epoch_metrics.csv", index=False)
    pd.DataFrame(sampling_rows).to_csv(prediction_root / f"fold{fold}_sampling_diagnostics.csv", index=False)
    membership = pools.membership.copy()
    membership["outer_base_logit"] = np.asarray(np.load(train_dir / "base_logits.npy", mmap_mode="r"))[train_indices[pools.membership["cache_row"].to_numpy(int)]]
    membership.to_csv(prediction_root / f"fold{fold}_hard_pools.csv", index=False)

    runtime = time.time() - started
    summary = {"fold": fold, "run_name": run_name, "identity_max_error": identity_error,
               "train_rows": len(train_dataset), "valid_rows": len(valid_dataset),
               "hard_genuine_rows": len(pools.genuine_indices), "hard_fraud_rows": len(pools.fraud_indices),
               "source_folds": sorted(map(int, joined["source_fold"].unique())), "best_epoch": int(best_payload["epoch"]),
               "best_metrics": best_payload["metrics"], "first_train_loss": float(epoch_rows[0]["train_loss"]),
               "final_train_loss": float(epoch_rows[-1]["train_loss"]),
               "total_loss_decreased": bool(epoch_rows[-1]["train_loss"] < epoch_rows[0]["train_loss"]),
               "runtime_seconds": runtime,
               "peak_gpu_memory_gb": float(torch.cuda.max_memory_allocated(device) / 1024 ** 3) if device.type == "cuda" else 0.0,
               "best_checkpoint": str(best_path), "final_checkpoint": str(final_path)}
    write_json(prediction_root / f"fold{fold}_summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/E027A2_crossfitted_hard_tail_pairwise_residual_head.yaml"))
    parser.add_argument("--folds", nargs="+", type=int, default=[0])
    parser.add_argument("--run-name", default=RUN_ID)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--max-epochs", type=int)
    parser.add_argument("--max-train-rows", type=int)
    parser.add_argument("--max-valid-rows", type=int)
    parser.add_argument("--batch-size", type=int)
    args = parser.parse_args()
    config = load_yaml(args.config)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    summaries = [train_fold(config, fold, run_name=args.run_name, device=device, max_epochs=args.max_epochs,
                            max_train_rows=args.max_train_rows, max_valid_rows=args.max_valid_rows,
                            batch_size_override=args.batch_size) for fold in args.folds]
    write_json(output_dir(Path(config["outputs"]["predictions"]), args.run_name) / "training_summary.json", summaries)
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
