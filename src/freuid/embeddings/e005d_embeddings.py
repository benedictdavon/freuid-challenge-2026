from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from freuid.pipeline import (
    RunLogger,
    build_dataset,
    build_model,
    build_transforms,
    load_split,
    load_yaml,
    transform_config,
)


E005D_EXPERIMENT_ID = "E005d_effv2s_384_e002_safe_aug_lr1e4"
E014_EXPERIMENT_ID = "E014a_e005d_embedding_svm_knn_anomaly_probe"


class E005dFeatureExtractor(nn.Module):
    """Expose EfficientNetV2-S pooled features before the final classifier."""

    hook_location = "torchvision EfficientNetV2-S: model.features -> model.avgpool -> flatten, before classifier[1]"

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        if not all(hasattr(model, attr) for attr in ("features", "avgpool", "classifier")):
            raise TypeError("E005d feature extraction currently expects the single-view torchvision EfficientNetV2-S wrapper.")
        self.model = model

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.model.features(image)
        pooled = self.model.avgpool(features)
        embedding = torch.flatten(pooled, 1)
        logit = self.model.classifier(embedding).view(-1)
        return embedding, logit


def default_e005d_config_path(fold: int) -> Path:
    effective = Path("outputs") / "runs" / E005D_EXPERIMENT_ID / f"fold{fold}" / "effective_config.yaml"
    if effective.exists():
        return effective
    candidates = sorted(Path("configs").glob("*E005d*.yaml")) + sorted(Path("configs").glob("*e005d*.yaml"))
    if not candidates:
        raise FileNotFoundError("Could not find an E005d config or effective_config.yaml.")
    return candidates[0]


def default_e005d_checkpoint_path(fold: int) -> Path:
    checkpoint_dir = Path("outputs") / "checkpoints" / E005D_EXPERIMENT_ID
    matches = sorted(checkpoint_dir.glob(f"*fold{fold}_best.pt"))
    if not matches:
        raise FileNotFoundError(f"Could not find E005d fold {fold} best checkpoint under {checkpoint_dir}.")
    return matches[0]


def default_embedding_output_path(fold: int, split: str) -> Path:
    return Path("outputs") / "embeddings" / E014_EXPERIMENT_ID / f"fold{fold}_{split}_embeddings.npz"


def default_manifest_output_path(fold: int, split: str) -> Path:
    return Path("outputs") / "embeddings" / E014_EXPERIMENT_ID / f"fold{fold}_{split}_manifest.csv"


def _load_checkpoint_model(config: dict[str, Any], checkpoint_path: Path, device: torch.device) -> nn.Module:
    model, _deviations, _metadata = build_model(config)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model


def _metadata_frame(frame: pd.DataFrame, predictions: pd.DataFrame | None = None) -> pd.DataFrame:
    manifest = frame.reset_index(drop=True).copy()
    keep = [col for col in ["id", "label", "row_index", "image_path", "type", "country", "subtype", "is_digital"] if col in manifest.columns]
    manifest = manifest[keep]
    if predictions is not None:
        pred = predictions[["id", "score", "logit"]].rename(columns={"score": "e005d_score", "logit": "e005d_logit"})
        manifest = manifest.merge(pred, on="id", how="left", validate="one_to_one")
    return manifest


@torch.no_grad()
def extract_embeddings_for_frame(
    *,
    config: dict[str, Any],
    checkpoint_path: Path,
    frame: pd.DataFrame,
    fold: int,
    split: str,
    output_path: Path,
    manifest_path: Path,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    logger: RunLogger,
    amp: bool = True,
) -> dict[str, Any]:
    _, eval_tf = build_transforms(int(config["model"]["image_size"]), transform_config(config))
    has_labels = "label" in frame.columns
    loader = DataLoader(
        build_dataset(frame, Path(config["data"]["root"]), eval_tf, require_label=has_labels, config=config),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    model = _load_checkpoint_model(config, checkpoint_path, device)
    extractor = E005dFeatureExtractor(model).to(device).eval()

    embeddings: list[np.ndarray] = []
    logits: list[np.ndarray] = []
    ids: list[str] = []
    start = time.time()
    for step, batch in enumerate(loader, start=1):
        images = batch["image"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=amp and device.type == "cuda"):
            batch_embeddings, batch_logits = extractor(images)
        embeddings.append(batch_embeddings.detach().float().cpu().numpy())
        logits.append(batch_logits.detach().float().cpu().numpy())
        ids.extend(str(value) for value in batch["id"])
        if step == 1 or step == len(loader) or step % 25 == 0:
            logger.info(f"{split} fold {fold}: batch {step}/{len(loader)}, rows={len(ids)}")

    embedding_array = np.concatenate(embeddings, axis=0).astype(np.float32)
    logit_array = np.concatenate(logits, axis=0).astype(np.float32)
    score_array = (1.0 / (1.0 + np.exp(-logit_array))).astype(np.float32)
    indexed = frame.reset_index(drop=True).set_index("id")
    labels = indexed.loc[ids, "label"].astype(int).to_numpy() if has_labels else np.full(len(ids), -1, dtype=np.int16)
    row_index = indexed.loc[ids, "row_index"].astype(int).to_numpy() if "row_index" in indexed.columns else np.arange(len(ids))
    folds = np.full(len(ids), fold, dtype=np.int16)
    type_values = indexed.loc[ids, "type"].astype(str).to_numpy() if "type" in indexed.columns else np.array(["unknown"] * len(ids))
    image_paths = indexed.loc[ids, "image_path"].astype(str).to_numpy() if "image_path" in indexed.columns else np.array([""] * len(ids))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        ids=np.asarray(ids),
        labels=labels,
        folds=folds,
        row_index=row_index,
        type_or_group=type_values,
        image_paths=image_paths,
        embeddings=embedding_array,
        e005d_score=score_array,
        e005d_logit=logit_array,
        hook_location=np.asarray([E005dFeatureExtractor.hook_location]),
    )
    manifest = _metadata_frame(frame)
    manifest["fold"] = fold
    manifest["split"] = split
    manifest["e005d_score"] = score_array
    manifest["e005d_logit"] = logit_array
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(manifest_path, index=False)

    seconds = time.time() - start
    return {
        "rows": int(len(ids)),
        "embedding_dim": int(embedding_array.shape[1]),
        "seconds": float(seconds),
        "output_path": str(output_path),
        "manifest_path": str(manifest_path),
        "hook_location": E005dFeatureExtractor.hook_location,
    }


def load_e005d_fold_config(fold: int, config_path: Path | None = None) -> dict[str, Any]:
    config = load_yaml(config_path or default_e005d_config_path(fold))
    config.setdefault("experiment", {})["id"] = E005D_EXPERIMENT_ID
    return config


def split_frame(config: dict[str, Any], fold: int, split: str) -> pd.DataFrame:
    train_df, valid_df = load_split(config, fold)
    if split == "train":
        return train_df
    if split in {"valid", "validation"}:
        return valid_df
    if split in {"public", "test", "public_test"}:
        resolution = pd.read_csv("reports/test_id_resolution.csv", dtype={"id": str, "status": str, "image_path": str, "resolved_path": str})
        available_statuses = {"available_public_test", "available_local_test"}
        public = resolution.loc[resolution["status"].isin(available_statuses), ["id", "image_path"]].copy()
        if public.empty:
            raise ValueError("No available public-test rows found in reports/test_id_resolution.csv.")
        public["row_index"] = np.arange(len(public), dtype=np.int64)
        return public
    raise ValueError(f"Unsupported split {split!r}; expected train, valid, or public.")
