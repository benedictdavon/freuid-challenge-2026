"""Weak-supervised Sunlight/CueNet fine-tuning helpers for FREUID."""

from __future__ import annotations

import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from freuid.external.sunlight_cuenet import DEFAULT_CHECKPOINT_DIR, DEFAULT_EXTERNAL_REPO, load_cuenet_model
from freuid.external.sunlight_pooling import map_quantiles, pool_map_logits, spike_penalty
from freuid.metrics.freuid import bpcer_apcer_at_threshold, score_metrics
from freuid.pipeline import binary_auc, metric_row, resolve_image_path


EXPERIMENT = "E022_sunlight_cuenet_weak_supervised_finetune"
DEFAULT_CHECKPOINT_NAME = "ICCV2025_DeepID_Detection_1st_Sunlight-002.pt"


@dataclass(frozen=True)
class SunlightRunConfig:
    fold: int
    lr: float
    scope: str = "decoder_head"
    epochs: int = 1
    max_train_rows: int | None = 4000
    max_valid_rows: int | None = 2000
    max_long_side: int = 768
    batch_size: int = 1
    grad_accum_steps: int = 16
    num_workers: int = 4
    amp: bool = True
    weight_decay: float = 1e-4
    seed: int = 42
    checkpoint_name: str = DEFAULT_CHECKPOINT_NAME
    encoder_lr: float | None = None
    decoder_lr: float | None = None
    run_kind: str = "pilot"
    pooling: str = "top1_mean"
    logsumexp_tau: float = 1.0
    spike_penalty_weight: float = 0.0
    ranking_loss_weight: float = 0.0
    fraud_tail_loss_weight: float = 0.0
    ranking_margin: float = 1.0
    hard_fraud_oversample_factor: float = 0.0
    hard_fraud_quantile: float = 0.35
    hard_fraud_score_path: str = "outputs/oof/E005d_effv2s_384_e002_safe_aug_lr1e4_oof.csv"
    pseudo_mask_weight: float = 0.0
    pseudo_mask_top_fraction: float = 0.05
    pseudo_mask_min_prob: float = 0.90


NORMALIZE_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32)
NORMALIZE_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32)
NORMALIZED_WHITE = ((torch.ones(3, dtype=torch.float32) - NORMALIZE_MEAN) / NORMALIZE_STD).view(3, 1, 1)


class SunlightWeakDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, data_root: Path, *, max_long_side: int) -> None:
        self.frame = frame.reset_index(drop=True).copy()
        self.data_root = Path(data_root)
        self.max_long_side = int(max_long_side)
        self.normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.frame.iloc[index]
        path = resolve_image_path(self.data_root, str(row["image_path"]))
        with Image.open(path) as image:
            rgb = image.convert("RGB")
            width, height = rgb.size
            scale = min(1.0, float(self.max_long_side) / float(max(width, height)))
            if scale < 1.0:
                size = (max(1, round(width * scale)), max(1, round(height * scale)))
                rgb = rgb.resize(size, Image.Resampling.BILINEAR)
            tensor = transforms.functional.to_tensor(rgb)
            tensor = self.normalize(tensor)
        return {
            "image": tensor,
            "valid_mask": torch.ones((1, tensor.shape[-2], tensor.shape[-1]), dtype=torch.bool),
            "label": torch.tensor(float(row["label"]), dtype=torch.float32),
            "id": str(row["id"]),
        }


def padded_collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
    if not batch:
        raise ValueError("Cannot collate an empty Sunlight batch.")
    max_height = max(int(item["image"].shape[-2]) for item in batch)
    max_width = max(int(item["image"].shape[-1]) for item in batch)
    images = []
    masks = []
    labels = []
    ids = []
    for item in batch:
        image = item["image"]
        mask = item["valid_mask"]
        canvas = NORMALIZED_WHITE.to(dtype=image.dtype).repeat(1, max_height, max_width)
        mask_canvas = torch.zeros((1, max_height, max_width), dtype=torch.bool)
        height, width = int(image.shape[-2]), int(image.shape[-1])
        canvas[:, :height, :width] = image
        mask_canvas[:, :height, :width] = mask
        images.append(canvas)
        masks.append(mask_canvas)
        labels.append(item["label"])
        ids.append(item["id"])
    return {"image": torch.stack(images, dim=0), "valid_mask": torch.stack(masks, dim=0), "label": torch.stack(labels).view(-1), "id": ids}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def load_fold_rows(
    *,
    fold: int,
    train_csv: Path = Path("data/train_labels.csv"),
    split_dir: Path = Path("outputs/splits"),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    metadata = pd.read_csv(train_csv, dtype={"id": str}).reset_index(drop=True)
    metadata["row_index"] = np.arange(len(metadata), dtype=int)
    split = pd.read_csv(split_dir / f"leave_one_type_out_fold{fold}.csv")
    train_rows = split.loc[split["role"].astype(str).str.lower() == "train", "row_index"].astype(int).to_numpy()
    valid_rows = split.loc[split["role"].astype(str).str.lower() == "valid", "row_index"].astype(int).to_numpy()
    train_df = metadata.iloc[train_rows].copy()
    valid_df = metadata.iloc[valid_rows].copy()
    if valid_df["label"].nunique() < 2:
        raise ValueError(f"Fold {fold} validation rows must contain both labels.")
    return train_df, valid_df


def stratified_cap(frame: pd.DataFrame, max_rows: int | None, *, seed: int) -> pd.DataFrame:
    if max_rows is None or len(frame) <= int(max_rows):
        return frame.reset_index(drop=True).copy()
    max_rows = int(max_rows)
    rng = np.random.default_rng(seed)
    pieces = []
    labels = sorted(frame["label"].astype(int).unique().tolist())
    remaining = max_rows
    for index, label in enumerate(labels):
        group = frame.loc[frame["label"].astype(int) == label]
        if index == len(labels) - 1:
            take = remaining
        else:
            take = int(round(max_rows * len(group) / len(frame)))
            take = max(1, min(len(group), take))
        remaining -= take
        sampled_index = rng.choice(group.index.to_numpy(), size=min(take, len(group)), replace=False)
        pieces.append(group.loc[sampled_index])
    return pd.concat(pieces, ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def apply_hard_fraud_oversampling(train_df: pd.DataFrame, cfg: SunlightRunConfig) -> tuple[pd.DataFrame, dict[str, Any]]:
    factor = float(cfg.hard_fraud_oversample_factor)
    if factor <= 0.0:
        return train_df.reset_index(drop=True).copy(), {"enabled": False, "reason": "factor_disabled"}
    score_path = Path(str(cfg.hard_fraud_score_path))
    if not score_path.exists():
        return train_df.reset_index(drop=True).copy(), {"enabled": False, "reason": "score_path_missing", "score_path": str(score_path)}
    scores = pd.read_csv(score_path, dtype={"id": str})
    if "id" not in scores.columns or "score" not in scores.columns:
        return train_df.reset_index(drop=True).copy(), {"enabled": False, "reason": "score_columns_missing", "score_path": str(score_path)}
    score_frame = scores[["id", "score"]].rename(columns={"score": "_hard_fraud_score"}).drop_duplicates("id")
    merged = train_df.reset_index(drop=True).merge(score_frame, on="id", how="left")
    fraud = merged.loc[(merged["label"].astype(int) == 1) & merged["_hard_fraud_score"].notna()].copy()
    if fraud.empty:
        return train_df.reset_index(drop=True).copy(), {"enabled": False, "reason": "no_scored_fraud_rows", "score_path": str(score_path)}
    quantile = float(np.clip(float(cfg.hard_fraud_quantile), 0.0, 1.0))
    cutoff = float(fraud["_hard_fraud_score"].astype(float).quantile(quantile))
    hard = fraud.loc[fraud["_hard_fraud_score"].astype(float) <= cutoff].copy()
    if hard.empty:
        return train_df.reset_index(drop=True).copy(), {"enabled": False, "reason": "no_hard_frauds_after_cutoff", "score_path": str(score_path)}
    extra_count = max(1, int(round(len(hard) * factor)))
    sampled = hard.sample(n=extra_count, replace=True, random_state=int(cfg.seed + cfg.fold + 991)).drop(columns=["_hard_fraud_score"])
    base = merged.drop(columns=["_hard_fraud_score"])
    output = pd.concat([base, sampled], ignore_index=True).sample(frac=1.0, random_state=int(cfg.seed + cfg.fold + 992)).reset_index(drop=True)
    return output, {
        "enabled": True,
        "score_path": str(score_path),
        "factor": factor,
        "quantile": quantile,
        "cutoff": cutoff,
        "base_rows": int(len(train_df)),
        "scored_fraud_rows": int(len(fraud)),
        "hard_fraud_rows": int(len(hard)),
        "added_rows": int(extra_count),
        "output_rows": int(len(output)),
    }


def _scaled_shape(path: Path, max_long_side: int) -> tuple[int, int]:
    with Image.open(path) as image:
        width, height = image.size
    scale = min(1.0, float(max_long_side) / float(max(width, height)))
    return max(1, round(height * scale)), max(1, round(width * scale))


def bucket_order_frame(
    frame: pd.DataFrame,
    *,
    data_root: Path,
    max_long_side: int,
    batch_size: int,
    seed: int,
    shuffle: bool,
) -> pd.DataFrame:
    if batch_size <= 1 or frame.empty:
        return frame.reset_index(drop=True).copy()
    rows = frame.reset_index(drop=True).copy()
    heights: list[int] = []
    widths: list[int] = []
    for image_path in rows["image_path"].astype(str).tolist():
        height, width = _scaled_shape(resolve_image_path(data_root, image_path), max_long_side)
        heights.append(height)
        widths.append(width)
    rows["_scaled_h"] = heights
    rows["_scaled_w"] = widths
    aspect = rows["_scaled_w"].astype(float) / rows["_scaled_h"].astype(float).clip(lower=1.0)
    area = rows["_scaled_w"].astype(float) * rows["_scaled_h"].astype(float)
    rows["_bucket_aspect"] = np.round(aspect * 4.0) / 4.0
    rows["_bucket_area"] = np.floor(np.log2(area.clip(lower=1.0))).astype(int)

    rng = np.random.default_rng(seed)
    chunks: list[pd.DataFrame] = []
    for _key, group in rows.groupby(["_bucket_aspect", "_bucket_area"], sort=True):
        group = group.sample(frac=1.0, random_state=int(rng.integers(0, 2**31 - 1))) if shuffle else group
        for start in range(0, len(group), batch_size):
            chunk = group.iloc[start : start + batch_size].copy()
            chunks.append(chunk)
    if shuffle:
        rng.shuffle(chunks)
    ordered = pd.concat(chunks, ignore_index=True)
    return ordered.drop(columns=["_scaled_h", "_scaled_w", "_bucket_aspect", "_bucket_area"]).reset_index(drop=True)


def disable_cuenet_map_sigmoid(model: nn.Module) -> None:
    if hasattr(model, "outc") and hasattr(model.outc, "activation"):
        model.outc.activation = None


def keep_batchnorm_eval(model: nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.eval()


def set_trainable_scope(model: nn.Module, scope: str) -> dict[str, Any]:
    scope = str(scope)
    for parameter in model.parameters():
        parameter.requires_grad = False

    train_prefixes: tuple[str, ...]
    if scope == "decoder_head":
        train_prefixes = ("PPN.", "FPN.", "head.", "outc.")
    elif scope == "last_stage_decoder":
        train_prefixes = (
            "backbone.stages.3.",
            "backbone.downsample_layers.3.",
            "backbone.norm.",
            "PPN.",
            "FPN.",
            "head.",
            "outc.",
        )
    else:
        raise ValueError(f"Unsupported Sunlight trainable scope: {scope}.")

    trainable_names = []
    frozen_names = []
    for name, parameter in model.named_parameters():
        trainable = name.startswith(train_prefixes)
        parameter.requires_grad = trainable
        (trainable_names if trainable else frozen_names).append(name)

    trainable_params = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    frozen_params = sum(parameter.numel() for parameter in model.parameters() if not parameter.requires_grad)
    if trainable_params <= 0:
        raise RuntimeError(f"Scope {scope} did not select any trainable parameters.")
    return {
        "scope": scope,
        "trainable_params": int(trainable_params),
        "frozen_params": int(frozen_params),
        "trainable_names": trainable_names,
        "frozen_names_sample": frozen_names[:20],
    }


def build_optimizer(model: nn.Module, cfg: SunlightRunConfig) -> torch.optim.Optimizer:
    if cfg.scope == "last_stage_decoder":
        decoder_params = []
        encoder_params = []
        for name, parameter in model.named_parameters():
            if not parameter.requires_grad:
                continue
            if name.startswith("backbone."):
                encoder_params.append(parameter)
            else:
                decoder_params.append(parameter)
        groups = []
        if encoder_params:
            groups.append({"params": encoder_params, "lr": float(cfg.encoder_lr or 3e-6)})
        if decoder_params:
            groups.append({"params": decoder_params, "lr": float(cfg.decoder_lr or cfg.lr)})
        return torch.optim.AdamW(groups, lr=float(cfg.lr), weight_decay=float(cfg.weight_decay))
    return torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=float(cfg.lr), weight_decay=float(cfg.weight_decay))


def forward_image_logits(
    model: nn.Module,
    images: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    *,
    pooling: str = "top1_mean",
    logsumexp_tau: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    outputs = model(images)
    if not isinstance(outputs, (tuple, list)) or len(outputs) == 0:
        raise RuntimeError(f"Unexpected CueNet output type: {type(outputs)}.")
    map_logits = outputs[0]
    image_logits = pool_map_logits(map_logits, method=pooling, valid_mask=valid_mask, tau=logsumexp_tau)
    return image_logits, map_logits


def weak_supervision_loss(
    image_logits: torch.Tensor,
    labels: torch.Tensor,
    map_logits: torch.Tensor,
    valid_mask: torch.Tensor,
    criterion: nn.Module,
    cfg: SunlightRunConfig,
) -> torch.Tensor:
    loss = criterion(image_logits, labels)
    if cfg.spike_penalty_weight > 0.0:
        loss = loss + float(cfg.spike_penalty_weight) * spike_penalty(map_logits, valid_mask).mean()
    if cfg.ranking_loss_weight > 0.0:
        fraud_logits = image_logits[labels >= 0.5]
        genuine_logits = image_logits[labels < 0.5]
        if fraud_logits.numel() and genuine_logits.numel():
            margins = float(cfg.ranking_margin) - fraud_logits[:, None] + genuine_logits[None, :]
            loss = loss + float(cfg.ranking_loss_weight) * torch.relu(margins).mean()
    if cfg.fraud_tail_loss_weight > 0.0:
        fraud_logits = image_logits[labels >= 0.5]
        if fraud_logits.numel():
            k = max(1, int(np.ceil(float(fraud_logits.numel()) * 0.25)))
            tail_logits = torch.topk(fraud_logits, k=k, largest=False, sorted=False).values
            tail_targets = torch.ones_like(tail_logits)
            tail_loss = torch.nn.functional.binary_cross_entropy_with_logits(tail_logits, tail_targets)
            loss = loss + float(cfg.fraud_tail_loss_weight) * tail_loss
    return loss


def frozen_pseudo_mask_loss(
    map_logits: torch.Tensor,
    frozen_map_logits: torch.Tensor,
    valid_mask: torch.Tensor,
    labels: torch.Tensor,
    *,
    top_fraction: float,
    min_prob: float,
) -> torch.Tensor:
    losses = []
    for index in range(int(map_logits.shape[0])):
        mask = valid_mask[index].to(device=map_logits.device, dtype=torch.bool).expand_as(map_logits[index])
        current_values = map_logits[index][mask].reshape(-1)
        frozen_values = frozen_map_logits[index].detach()[mask].reshape(-1)
        if current_values.numel() == 0:
            continue
        if labels[index] >= 0.5:
            k = max(1, int(np.ceil(float(current_values.numel()) * float(top_fraction))))
            top = torch.topk(frozen_values.float(), k=k, largest=True, sorted=False)
            confidence = torch.sigmoid(top.values.mean())
            if float(confidence.detach().cpu().item()) < float(min_prob):
                continue
            selected = current_values[top.indices]
            losses.append(torch.nn.functional.binary_cross_entropy_with_logits(selected, torch.ones_like(selected)))
        else:
            losses.append(torch.nn.functional.binary_cross_entropy_with_logits(current_values, torch.zeros_like(current_values)))
    if not losses:
        return map_logits.sum() * 0.0
    return torch.stack(losses).mean()


def gradient_health(model: nn.Module) -> dict[str, float | int | bool]:
    grads = [p.grad.detach() for p in model.parameters() if p.requires_grad and p.grad is not None]
    nonzero = [grad for grad in grads if torch.isfinite(grad).all() and float(grad.abs().sum().item()) > 0.0]
    max_abs = max((float(grad.abs().max().item()) for grad in grads if grad.numel()), default=0.0)
    return {"grad_tensors": len(grads), "nonzero_grad_tensors": len(nonzero), "max_abs_grad": max_abs, "has_gradients": len(nonzero) > 0}


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    criterion: nn.Module,
    cfg: SunlightRunConfig,
    device: torch.device,
    *,
    amp: bool,
    grad_accum_steps: int,
    pseudo_model: nn.Module | None = None,
) -> dict[str, Any]:
    model.train()
    keep_batchnorm_eval(model)
    total_loss = 0.0
    rows = 0
    batch_losses: list[float] = []
    started = time.perf_counter()
    optimizer.zero_grad(set_to_none=True)
    grad_info: dict[str, Any] = {}
    for step, batch in enumerate(loader, start=1):
        images = batch["image"].to(device, non_blocking=True)
        valid_mask = batch["valid_mask"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True).view(-1)
        with torch.amp.autocast("cuda", enabled=amp):
            logits, map_logits = forward_image_logits(model, images, valid_mask, pooling=cfg.pooling, logsumexp_tau=cfg.logsumexp_tau)
            loss = weak_supervision_loss(logits, labels, map_logits, valid_mask, criterion, cfg)
            if pseudo_model is not None and cfg.pseudo_mask_weight > 0.0:
                with torch.no_grad():
                    frozen_outputs = pseudo_model(images)
                    frozen_map_logits = frozen_outputs[0]
                pseudo_loss = frozen_pseudo_mask_loss(
                    map_logits,
                    frozen_map_logits,
                    valid_mask,
                    labels,
                    top_fraction=float(cfg.pseudo_mask_top_fraction),
                    min_prob=float(cfg.pseudo_mask_min_prob),
                )
                loss = loss + float(cfg.pseudo_mask_weight) * pseudo_loss
            scaled_loss = loss / int(grad_accum_steps)
        scaler.scale(scaled_loss).backward()
        loss_value = float(loss.detach().cpu().item())
        batch_losses.append(loss_value)
        total_loss += loss_value * len(labels)
        rows += len(labels)
        if step % int(grad_accum_steps) == 0:
            scaler.unscale_(optimizer)
            grad_info = gradient_health(model)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
    if rows and len(loader) % int(grad_accum_steps) != 0:
        scaler.unscale_(optimizer)
        grad_info = gradient_health(model)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
    window = min(25, max(1, len(batch_losses) // 4 or 1))
    first_loss = float(np.mean(batch_losses[:window])) if batch_losses else float("nan")
    last_loss = float(np.mean(batch_losses[-window:])) if batch_losses else float("nan")
    return {
        "train_loss": total_loss / max(1, rows),
        "train_rows": rows,
        "train_seconds": time.perf_counter() - started,
        "train_first_window_loss": first_loss,
        "train_last_window_loss": last_loss,
        "train_loss_delta": first_loss - last_loss if np.isfinite(first_loss) and np.isfinite(last_loss) else float("nan"),
        **grad_info,
    }


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    cfg: SunlightRunConfig,
    device: torch.device,
    *,
    amp: bool,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    model.eval()
    rows: list[dict[str, Any]] = []
    total_loss = 0.0
    labels_seen = 0
    map_prob_samples: list[torch.Tensor] = []
    map_logit_samples: list[torch.Tensor] = []
    max_map_samples = 32
    started = time.perf_counter()
    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        valid_mask = batch["valid_mask"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True).view(-1)
        with torch.amp.autocast("cuda", enabled=amp):
            logits, map_logits = forward_image_logits(model, images, valid_mask, pooling=cfg.pooling, logsumexp_tau=cfg.logsumexp_tau)
            loss = weak_supervision_loss(logits, labels, map_logits, valid_mask, criterion, cfg)
        probs = torch.sigmoid(logits)
        total_loss += float(loss.detach().cpu().item()) * len(labels)
        labels_seen += len(labels)
        if len(map_logit_samples) < max_map_samples:
            cpu_logits = map_logits.detach().float().cpu()
            map_logit_samples.append(cpu_logits)
            map_prob_samples.append(torch.sigmoid(cpu_logits))
        for image_id, label, logit, prob in zip(batch["id"], labels.detach().cpu(), logits.detach().cpu(), probs.detach().cpu()):
            rows.append({"id": str(image_id), "label": int(label.item()), "logit": float(logit.item()), "score": float(prob.item())})
    predictions = pd.DataFrame(rows)
    labels_array = predictions["label"].to_numpy(dtype=int)
    scores_array = predictions["score"].to_numpy(dtype=float)
    metrics = metric_row(labels_array, scores_array)
    metrics.update(
        {
            "validation_loss": total_loss / max(1, labels_seen),
            "valid_rows": int(labels_seen),
            "valid_seconds": time.perf_counter() - started,
            "score_fraud_mean": float(predictions.loc[predictions["label"] == 1, "score"].mean()),
            "score_genuine_mean": float(predictions.loc[predictions["label"] == 0, "score"].mean()),
            "score_min": float(predictions["score"].min()),
            "score_p50": float(predictions["score"].quantile(0.50)),
            "score_max": float(predictions["score"].max()),
        }
    )
    if map_prob_samples:
        metrics.update({f"map_prob_{k}": v for k, v in map_quantiles(torch.cat(map_prob_samples, dim=0)).items()})
        metrics.update({f"map_logit_{k}": v for k, v in map_quantiles(torch.cat(map_logit_samples, dim=0)).items()})
    return predictions, metrics


def make_loaders(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    cfg: SunlightRunConfig,
    *,
    data_root: Path,
) -> tuple[DataLoader, DataLoader]:
    train_df = bucket_order_frame(
        train_df,
        data_root=data_root,
        max_long_side=cfg.max_long_side,
        batch_size=cfg.batch_size,
        seed=cfg.seed + cfg.fold,
        shuffle=True,
    )
    valid_df = bucket_order_frame(
        valid_df,
        data_root=data_root,
        max_long_side=cfg.max_long_side,
        batch_size=cfg.batch_size,
        seed=cfg.seed + 10_000 + cfg.fold,
        shuffle=False,
    )
    train_loader = DataLoader(
        SunlightWeakDataset(train_df, data_root, max_long_side=cfg.max_long_side),
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
        collate_fn=padded_collate,
    )
    valid_loader = DataLoader(
        SunlightWeakDataset(valid_df, data_root, max_long_side=cfg.max_long_side),
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
        collate_fn=padded_collate,
    )
    return train_loader, valid_loader


def run_training(
    cfg: SunlightRunConfig,
    *,
    data_root: Path = Path("data"),
    train_csv: Path = Path("data/train_labels.csv"),
    split_dir: Path = Path("outputs/splits"),
    output_root: Path = Path("outputs") / "sunlight_finetune" / EXPERIMENT,
    checkpoint_dir: Path = DEFAULT_CHECKPOINT_DIR,
    external_repo: Path = DEFAULT_EXTERNAL_REPO,
    device: str | None = None,
) -> dict[str, Any]:
    set_seed(cfg.seed)
    resolved_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if resolved_device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(resolved_device)
    train_df, valid_df = load_fold_rows(fold=cfg.fold, train_csv=train_csv, split_dir=split_dir)
    train_df = stratified_cap(train_df, cfg.max_train_rows, seed=cfg.seed + cfg.fold)
    valid_df = stratified_cap(valid_df, cfg.max_valid_rows, seed=cfg.seed + 100 + cfg.fold)
    train_df, hard_fraud_oversampling = apply_hard_fraud_oversampling(train_df, cfg)
    train_loader, valid_loader = make_loaders(train_df, valid_df, cfg, data_root=data_root)

    checkpoint_path = checkpoint_dir / cfg.checkpoint_name
    model = load_cuenet_model(checkpoint_path, external_repo=external_repo, device=resolved_device)
    disable_cuenet_map_sigmoid(model)
    pseudo_model: nn.Module | None = None
    if cfg.pseudo_mask_weight > 0.0:
        pseudo_model = load_cuenet_model(checkpoint_path, external_repo=external_repo, device=resolved_device)
        disable_cuenet_map_sigmoid(pseudo_model)
        pseudo_model.eval()
        for parameter in pseudo_model.parameters():
            parameter.requires_grad = False
    trainable = set_trainable_scope(model, cfg.scope)
    optimizer = build_optimizer(model, cfg)
    criterion = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.amp and resolved_device.type == "cuda", init_scale=128.0)

    run_id = (
        f"fold{cfg.fold}_{cfg.run_kind}_{cfg.scope}_{cfg.pooling}_lr{cfg.lr:.0e}"
        if cfg.scope != "last_stage_decoder"
        else f"fold{cfg.fold}_{cfg.run_kind}_{cfg.scope}_{cfg.pooling}_enc{(cfg.encoder_lr or 3e-6):.0e}_dec{(cfg.decoder_lr or cfg.lr):.0e}"
    )
    run_dir = output_root / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    epoch_rows = []
    best_key: tuple[float, float] | None = None
    best_predictions: pd.DataFrame | None = None
    best_epoch = 0
    started = time.perf_counter()
    for epoch in range(1, int(cfg.epochs) + 1):
        train_stats = train_one_epoch(
            model,
            train_loader,
            optimizer,
            scaler,
            criterion,
            cfg,
            resolved_device,
            amp=bool(cfg.amp and resolved_device.type == "cuda"),
            grad_accum_steps=cfg.grad_accum_steps,
            pseudo_model=pseudo_model,
        )
        predictions, valid_stats = evaluate(
            model,
            valid_loader,
            criterion,
            cfg,
            resolved_device,
            amp=bool(cfg.amp and resolved_device.type == "cuda"),
        )
        row = {"epoch": epoch, **train_stats, **valid_stats, "lr": cfg.lr, "fold": cfg.fold}
        epoch_rows.append(row)
        key = (float(row["freuid_error_score"]), float(row["apcer_at_1pct_bpcer"]))
        if best_key is None or key < best_key:
            best_key = key
            best_epoch = epoch
            best_predictions = predictions.copy()
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": asdict(cfg),
                    "epoch": epoch,
                    "metrics": row,
                    "trainable": trainable,
                    "checkpoint_name": cfg.checkpoint_name,
                    "pooling": cfg.pooling,
                },
                run_dir / "best.pt",
            )

    if best_predictions is None:
        raise RuntimeError("Training finished without validation predictions.")
    epoch_metrics = pd.DataFrame(epoch_rows)
    epoch_metrics.to_csv(run_dir / "epoch_metrics.csv", index=False)
    best_predictions.to_csv(run_dir / "best_predictions.csv", index=False)
    peak_gb = float(torch.cuda.max_memory_allocated(resolved_device) / (1024**3)) if resolved_device.type == "cuda" else 0.0
    summary = {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "config": asdict(cfg),
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_used": cfg.checkpoint_name,
        "raw_logits_probability_interpretation": "CueNet outc sigmoid is disabled for training; raw map logits are pooled, image probabilities are sigmoid(image_logit).",
        "pooling": cfg.pooling,
        "best_epoch": best_epoch,
        "best_metrics": epoch_rows[best_epoch - 1],
        "trainable": trainable,
        "hard_fraud_oversampling": hard_fraud_oversampling,
        "runtime_seconds": time.perf_counter() - started,
        "peak_gpu_memory_gb": peak_gb,
        "outputs": {
            "epoch_metrics": str(run_dir / "epoch_metrics.csv"),
            "best_predictions": str(run_dir / "best_predictions.csv"),
            "best_checkpoint": str(run_dir / "best.pt"),
        },
    }
    (run_dir / "run_summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8")
    return summary


def score_distribution(frame: pd.DataFrame, score_col: str = "score") -> dict[str, float | int]:
    scores = frame[score_col].astype(float).to_numpy()
    return {
        "rows": int(len(scores)),
        "min": float(np.min(scores)),
        "p01": float(np.quantile(scores, 0.01)),
        "p05": float(np.quantile(scores, 0.05)),
        "median": float(np.quantile(scores, 0.50)),
        "mean": float(np.mean(scores)),
        "std": float(np.std(scores)),
        "p95": float(np.quantile(scores, 0.95)),
        "p99": float(np.quantile(scores, 0.99)),
        "max": float(np.max(scores)),
    }


def false_negative_overlap(
    baseline: pd.DataFrame,
    candidate: pd.DataFrame,
    *,
    baseline_threshold: float,
    candidate_threshold: float,
) -> dict[str, int | float]:
    merged = baseline[["id", "label", "score"]].merge(candidate[["id", "score"]], on="id", suffixes=("_baseline", "_candidate"))
    labels = merged["label"].astype(int).to_numpy()
    base_fn = (labels == 1) & (merged["score_baseline"].astype(float).to_numpy() < float(baseline_threshold))
    cand_fn = (labels == 1) & (merged["score_candidate"].astype(float).to_numpy() < float(candidate_threshold))
    return {
        "baseline_fn": int(base_fn.sum()),
        "candidate_fn": int(cand_fn.sum()),
        "recovered_baseline_fn": int((base_fn & ~cand_fn).sum()),
        "new_false_negatives": int((~base_fn & cand_fn).sum()),
        "shared_false_negatives": int((base_fn & cand_fn).sum()),
        "baseline_threshold": float(baseline_threshold),
        "candidate_threshold": float(candidate_threshold),
    }


def load_e005d_fold(fold: int) -> pd.DataFrame:
    path = Path("outputs") / "oof" / f"E005d_effv2s_384_e002_safe_aug_lr1e4_fold{fold}_oof.csv"
    return pd.read_csv(path, dtype={"id": str})


def fold_decision_payload(fold: int, candidate_predictions: pd.DataFrame) -> dict[str, Any]:
    labels = candidate_predictions["label"].astype(int).to_numpy()
    scores = candidate_predictions["score"].astype(float).to_numpy()
    metrics = asdict(score_metrics(labels, scores))
    metrics["auc_secondary"] = binary_auc(labels, scores)
    baseline = load_e005d_fold(fold)
    baseline_metrics = asdict(score_metrics(baseline["label"].to_numpy(dtype=int), baseline["score"].to_numpy(dtype=float)))
    baseline_metrics["auc_secondary"] = binary_auc(baseline["label"].to_numpy(dtype=int), baseline["score"].to_numpy(dtype=float))
    overlap = false_negative_overlap(
        baseline,
        candidate_predictions,
        baseline_threshold=float(baseline_metrics["threshold_at_1pct_bpcer"]),
        candidate_threshold=float(metrics["threshold_at_1pct_bpcer"]),
    )
    return {"metrics": metrics, "baseline_metrics": baseline_metrics, "score_distribution": score_distribution(candidate_predictions), "false_negative_overlap_vs_e005d": overlap}


def pilot_learning_status(summary: dict[str, Any]) -> dict[str, Any]:
    best = summary["best_metrics"]
    train_delta = float(best.get("train_loss_delta", float("nan")))
    auc = float(best.get("auc_secondary", float("nan")))
    fraud_mean = float(best.get("score_fraud_mean", float("nan")))
    genuine_mean = float(best.get("score_genuine_mean", float("nan")))
    freuid = float(best.get("freuid_error_score", float("nan")))
    score_span = float(best.get("score_max", 0.0)) - float(best.get("score_min", 0.0))
    finite = all(np.isfinite([train_delta, auc, fraud_mean, genuine_mean, freuid, score_span]))
    collapsed = score_span < 1e-4
    passed = bool(
        finite
        and train_delta > 0.01
        and auc > 0.70
        and fraud_mean > genuine_mean
        and not collapsed
        and freuid < 0.75
        and bool(best.get("has_gradients", True))
    )
    if passed:
        cause = "passed_learning_criteria"
    elif not bool(best.get("has_gradients", True)):
        cause = "backward_pass_has_no_gradients"
    elif collapsed:
        cause = "scores_collapsed"
    elif auc <= 0.55 and train_delta <= 0.01:
        cause = "flat_loss_and_near_random_auc"
    elif train_delta > 0.01 and auc < 0.70:
        cause = "train_loss_decreased_but_validation_did_not_separate"
    else:
        cause = "learning_criteria_not_met"
    return {
        "passed": passed,
        "cause": cause,
        "train_loss_delta": train_delta,
        "auc_secondary": auc,
        "score_fraud_mean": fraud_mean,
        "score_genuine_mean": genuine_mean,
        "freuid_error_score": freuid,
        "score_span": score_span,
    }
