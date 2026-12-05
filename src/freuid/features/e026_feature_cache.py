from __future__ import annotations

import hashlib
import json
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from numpy.lib.format import open_memmap
from torch.utils.data import DataLoader, Dataset

from freuid.anomaly.patchcore_categories import CATEGORY_NAMES, CATEGORY_TO_INDEX, assign_patch_categories
from freuid.embeddings.e005d_embeddings import default_e005d_checkpoint_path, load_e005d_fold_config, split_frame
from freuid.models.patch_token_residual_mil import freeze_module
from freuid.pipeline import RunLogger, build_dataset, build_model, build_transforms, transform_config


EXPERIMENT_ID = "E026_patch_token_residual_mil_head"
HOOK_LOCATION = "torchvision EfficientNetV2-S: model.features output before avgpool"
GRID_SIZE = 8
TOKEN_DIM = 1280
PRIMARY_CATEGORIES = (CATEGORY_TO_INDEX["text_like"], CATEGORY_TO_INDEX["code_like"])
CACHE_ARRAYS = (
    "tokens_q.npy",
    "token_scales.npy",
    "token_mask.npy",
    "base_logits.npy",
    "labels.npy",
    "token_positions.npy",
    "token_categories.npy",
)


def checkpoint_sha256(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest().upper()


def primary_token_layout(grid_size: int = GRID_SIZE) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    indices = np.arange(grid_size * grid_size, dtype=np.int16)[None, :]
    grids = np.asarray([[grid_size, grid_size]], dtype=np.int16)
    categories = assign_patch_categories(indices, grids)[0]
    selected = np.flatnonzero(np.isin(categories, PRIMARY_CATEGORIES)).astype(np.int16)
    positions = np.stack([selected // grid_size, selected % grid_size], axis=1).astype(np.int16)
    return selected, positions, categories[selected].astype(np.int16)


def quantize_tokens(tokens: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(tokens, dtype=np.float32)
    if values.ndim != 3:
        raise ValueError(f"tokens must be [B,T,D], got {values.shape}")
    max_abs = np.max(np.abs(values), axis=-1, keepdims=True)
    scales = np.maximum(max_abs / 127.0, 1e-8).astype(np.float16)
    quantized = np.clip(np.rint(values / scales.astype(np.float32)), -127, 127).astype(np.int8)
    return quantized, scales


def dequantize_tokens(quantized: np.ndarray, scales: np.ndarray) -> np.ndarray:
    return np.asarray(quantized, dtype=np.float32) * np.asarray(scales, dtype=np.float32)


def estimated_cache_bytes(rows: int, token_count: int = 16, token_dim: int = TOKEN_DIM) -> int:
    per_row = token_count * token_dim + token_count * 2 + token_count + 4 + 1
    return int(rows) * int(per_row)


def balanced_cap_frame(frame: pd.DataFrame, max_rows: int | None, seed: int = 42) -> pd.DataFrame:
    if max_rows is None or len(frame) <= int(max_rows):
        return frame.reset_index(drop=True)
    if "label" not in frame.columns:
        return frame.head(int(max_rows)).reset_index(drop=True)
    parts = []
    labels = sorted(int(value) for value in frame["label"].unique())
    per_label = max(1, int(max_rows) // max(1, len(labels)))
    for label in labels:
        group = frame.loc[frame["label"].astype(int).eq(label)]
        parts.append(group.sample(n=min(per_label, len(group)), random_state=int(seed) + label))
    output = pd.concat(parts, ignore_index=False)
    remaining = int(max_rows) - len(output)
    if remaining > 0:
        unused = frame.loc[~frame.index.isin(output.index)]
        output = pd.concat([output, unused.sample(n=min(remaining, len(unused)), random_state=int(seed) + 97)])
    return output.sort_index().head(int(max_rows)).reset_index(drop=True)


def select_cache_indices(
    labels: np.ndarray,
    logits: np.ndarray,
    max_rows: int | None,
    *,
    strategy: str = "head",
    seed: int = 42,
) -> np.ndarray:
    labels_array = np.asarray(labels, dtype=np.int64)
    logits_array = np.asarray(logits, dtype=np.float64)
    if labels_array.ndim != 1 or logits_array.shape != labels_array.shape:
        raise ValueError("cache labels and logits must be aligned one-dimensional arrays")
    row_count = len(labels_array)
    if max_rows is None or int(max_rows) >= row_count:
        return np.arange(row_count, dtype=np.int64)
    limit = int(max_rows)
    if limit <= 0:
        raise ValueError("max_rows must be positive")
    if strategy == "head":
        return np.arange(limit, dtype=np.int64)

    losses = np.logaddexp(0.0, logits_array) - labels_array * logits_array
    if strategy == "hardest_base_loss":
        return np.sort(np.argsort(-losses, kind="stable")[:limit]).astype(np.int64)
    if strategy not in {"balanced", "hardest_base_loss_balanced"}:
        raise ValueError(f"Unknown cache row selection strategy: {strategy}")

    rng = np.random.default_rng(int(seed))
    label_values = np.unique(labels_array)
    base_count, remainder = divmod(limit, len(label_values))
    selected_parts: list[np.ndarray] = []
    for offset, label in enumerate(label_values):
        candidates = np.flatnonzero(labels_array == label)
        take = min(len(candidates), base_count + int(offset < remainder))
        if strategy == "balanced":
            chosen = rng.choice(candidates, size=take, replace=False)
        else:
            local_order = np.argsort(-losses[candidates], kind="stable")
            chosen = candidates[local_order[:take]]
        selected_parts.append(np.asarray(chosen, dtype=np.int64))
    selected = np.concatenate(selected_parts) if selected_parts else np.empty(0, dtype=np.int64)
    if len(selected) < limit:
        remaining = np.setdiff1d(np.arange(row_count, dtype=np.int64), selected, assume_unique=False)
        if strategy == "balanced":
            extra = rng.choice(remaining, size=min(limit - len(selected), len(remaining)), replace=False)
        else:
            extra = remaining[np.argsort(-losses[remaining], kind="stable")[: limit - len(selected)]]
        selected = np.concatenate([selected, np.asarray(extra, dtype=np.int64)])
    return np.sort(selected[:limit]).astype(np.int64)


class FrozenE005dTokenExtractor(nn.Module):
    def __init__(self, model: nn.Module, grid_size: int = GRID_SIZE) -> None:
        super().__init__()
        if not all(hasattr(model, name) for name in ("features", "avgpool", "classifier")):
            raise TypeError("E026 requires the TorchVision E005d features/avgpool/classifier interface")
        self.model = freeze_module(model)
        self.grid_size = int(grid_size)
        selected, positions, categories = primary_token_layout(self.grid_size)
        self.register_buffer("selected_indices", torch.as_tensor(selected, dtype=torch.long), persistent=False)
        self.register_buffer("token_positions", torch.as_tensor(positions, dtype=torch.long), persistent=False)
        self.register_buffer("token_categories", torch.as_tensor(categories, dtype=torch.long), persistent=False)

    def train(self, mode: bool = True) -> "FrozenE005dTokenExtractor":
        super().train(False)
        self.model.eval()
        return self

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feature_map = self.model.features(images)
        if feature_map.ndim != 4 or feature_map.shape[1] != TOKEN_DIM:
            raise ValueError(f"Expected E005d final map [B,{TOKEN_DIM},H,W], got {tuple(feature_map.shape)}")
        pooled = self.model.avgpool(feature_map).flatten(1)
        base_logit = self.model.classifier(pooled).reshape(-1)
        grid = F.adaptive_avg_pool2d(feature_map, (self.grid_size, self.grid_size))
        tokens = F.normalize(grid.flatten(2).transpose(1, 2), p=2, dim=-1, eps=1e-12)
        return tokens.index_select(1, self.selected_indices), base_logit


def load_frozen_extractor(fold: int, device: torch.device) -> tuple[dict[str, Any], FrozenE005dTokenExtractor, Path, Path]:
    config = load_e005d_fold_config(int(fold))
    checkpoint_path = default_e005d_checkpoint_path(int(fold))
    model, _deviations, _metadata = build_model(config)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    extractor = FrozenE005dTokenExtractor(model).to(device).eval()
    config_path = Path("outputs") / "runs" / "E005d_effv2s_384_e002_safe_aug_lr1e4" / f"fold{fold}" / "effective_config.yaml"
    return config, extractor, config_path, checkpoint_path


def default_cache_dir(root: Path, fold: int, split: str) -> Path:
    return Path(root) / f"fold{int(fold)}" / str(split)


@torch.no_grad()
def extract_cache(
    *,
    fold: int,
    split: str,
    cache_dir: Path,
    frame: pd.DataFrame,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    amp: bool,
    min_free_gb: float = 3.0,
    force: bool = False,
    logger: RunLogger | None = None,
) -> dict[str, Any]:
    split = "valid" if split == "validation" else split
    if split not in {"train", "valid"}:
        raise ValueError("E026 cache extraction supports train or valid only")
    manifest_path = cache_dir / "cache_manifest.json"
    if manifest_path.exists() and not force:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("complete"):
            return {**manifest, "skipped_existing": True}

    frame = frame.reset_index(drop=True).copy()
    if frame["id"].astype(str).duplicated().any():
        raise ValueError(f"Duplicate IDs in fold {fold} {split} frame")
    expected_role = split
    if "role" in frame.columns and not frame["role"].astype(str).eq(expected_role).all():
        raise ValueError(f"Fold {fold} {split} frame contains rows from another role")
    required_bytes = estimated_cache_bytes(len(frame))
    free_bytes = shutil.disk_usage(cache_dir.parent if cache_dir.parent.exists() else Path.cwd()).free
    if free_bytes - required_bytes < float(min_free_gb) * 1024**3:
        raise RuntimeError(
            f"Insufficient disk for E026 cache: free={free_bytes / 1024**3:.2f} GiB, "
            f"required={required_bytes / 1024**3:.2f} GiB, headroom={min_free_gb:.2f} GiB"
        )

    config, extractor, config_path, checkpoint_path = load_frozen_extractor(int(fold), device)
    _, eval_transform = build_transforms(int(config["model"]["image_size"]), transform_config(config))
    dataset = build_dataset(frame, Path(config["data"]["root"]), eval_transform, require_label=True, config=config)
    loader = DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=False,
        num_workers=int(num_workers),
        pin_memory=device.type == "cuda",
        persistent_workers=bool(num_workers > 0),
    )
    cache_dir.mkdir(parents=True, exist_ok=True)
    rows = len(frame)
    selected, positions, categories = primary_token_layout()
    token_count = len(selected)
    tokens_q = open_memmap(cache_dir / "tokens_q.npy", mode="w+", dtype=np.int8, shape=(rows, token_count, TOKEN_DIM))
    scales = open_memmap(cache_dir / "token_scales.npy", mode="w+", dtype=np.float16, shape=(rows, token_count, 1))
    masks = open_memmap(cache_dir / "token_mask.npy", mode="w+", dtype=np.uint8, shape=(rows, token_count))
    logits = open_memmap(cache_dir / "base_logits.npy", mode="w+", dtype=np.float32, shape=(rows,))
    labels = open_memmap(cache_dir / "labels.npy", mode="w+", dtype=np.int8, shape=(rows,))
    np.save(cache_dir / "token_positions.npy", positions)
    np.save(cache_dir / "token_categories.npy", categories)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.time()
    cursor = 0
    max_error = 0.0
    absolute_error_sum = 0.0
    value_count = 0
    for step, batch in enumerate(loader, start=1):
        images = batch["image"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=bool(amp and device.type == "cuda")):
            batch_tokens, batch_logits = extractor(images)
        values = batch_tokens.detach().float().cpu().numpy()
        quantized, batch_scales = quantize_tokens(values)
        restored = dequantize_tokens(quantized, batch_scales)
        error = np.abs(restored - values)
        max_error = max(max_error, float(error.max(initial=0.0)))
        absolute_error_sum += float(error.sum(dtype=np.float64))
        value_count += int(error.size)
        count = len(values)
        end = cursor + count
        tokens_q[cursor:end] = quantized
        scales[cursor:end] = batch_scales
        masks[cursor:end] = 1
        logits[cursor:end] = batch_logits.detach().float().cpu().numpy()
        labels[cursor:end] = batch["label"].detach().cpu().numpy().astype(np.int8)
        cursor = end
        if logger is not None and (step == 1 or step == len(loader) or step % 50 == 0):
            logger.info(f"E026 fold{fold} {split}: batch {step}/{len(loader)}, rows={cursor}")
    if cursor != rows:
        raise RuntimeError(f"E026 cache row mismatch: expected {rows}, wrote {cursor}")
    for array in (tokens_q, scales, masks, logits, labels):
        array.flush()

    metadata_columns = [
        column
        for column in ("id", "fold_id", "role", "row_index", "label", "type", "country", "subtype", "is_digital_normalized")
        if column in frame.columns
    ]
    metadata = frame[metadata_columns].copy()
    metadata["id"] = metadata["id"].astype(str)
    metadata["fold"] = int(fold)
    metadata["split"] = split
    metadata.to_csv(cache_dir / "metadata.csv", index=False)
    seconds = time.time() - started
    checkpoint_hash = checkpoint_sha256(checkpoint_path)
    peak_gb = float(torch.cuda.max_memory_allocated(device) / 1024**3) if device.type == "cuda" else 0.0
    manifest = {
        "complete": True,
        "experiment_id": EXPERIMENT_ID,
        "fold": int(fold),
        "split": split,
        "rows": int(rows),
        "labels": {str(key): int(value) for key, value in zip(*np.unique(np.asarray(labels), return_counts=True))},
        "token_shape": [int(token_count), TOKEN_DIM],
        "native_feature_map_shape": [TOKEN_DIM, 12, 12],
        "adaptive_grid": [GRID_SIZE, GRID_SIZE],
        "selected_patch_indices": selected.astype(int).tolist(),
        "token_categories": [CATEGORY_NAMES[int(value)] for value in categories],
        "hook_location": HOOK_LOCATION,
        "normalization": "per-token L2",
        "quantization": "symmetric per-token int8 with float16 scale",
        "quantization_max_abs_error": float(max_error),
        "quantization_mean_abs_error": float(absolute_error_sum / max(1, value_count)),
        "base_context": "exact E005d scalar logit from native feature map and original classifier",
        "e005d_config_path": str(config_path),
        "e005d_checkpoint_path": str(checkpoint_path),
        "e005d_checkpoint_sha256": checkpoint_hash,
        "batch_size": int(batch_size),
        "num_workers": int(num_workers),
        "amp": bool(amp and device.type == "cuda"),
        "runtime_seconds": float(seconds),
        "peak_gpu_memory_gb": peak_gb,
        "arrays": list(CACHE_ARRAYS),
        "metadata_path": str(cache_dir / "metadata.csv"),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def validate_cache(cache_dir: Path, *, expected_fold: int | None = None, expected_split: str | None = None) -> dict[str, Any]:
    manifest_path = Path(cache_dir) / "cache_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not manifest.get("complete"):
        raise ValueError(f"Incomplete E026 cache: {cache_dir}")
    for name in CACHE_ARRAYS:
        if not (Path(cache_dir) / name).exists():
            raise FileNotFoundError(Path(cache_dir) / name)
    if expected_fold is not None and int(manifest["fold"]) != int(expected_fold):
        raise ValueError(f"Cache fold mismatch: expected {expected_fold}, got {manifest['fold']}")
    if expected_split is not None and str(manifest["split"]) != str(expected_split):
        raise ValueError(f"Cache split mismatch: expected {expected_split}, got {manifest['split']}")
    metadata = pd.read_csv(Path(cache_dir) / "metadata.csv", dtype={"id": str})
    if len(metadata) != int(manifest["rows"]) or metadata["id"].duplicated().any():
        raise ValueError(f"Cache metadata row/ID integrity failure: {cache_dir}")
    return manifest


def assert_disjoint_caches(train_dir: Path, valid_dir: Path, fold: int) -> None:
    validate_cache(train_dir, expected_fold=fold, expected_split="train")
    validate_cache(valid_dir, expected_fold=fold, expected_split="valid")
    train_ids = set(pd.read_csv(Path(train_dir) / "metadata.csv", usecols=["id"], dtype={"id": str})["id"])
    valid_ids = set(pd.read_csv(Path(valid_dir) / "metadata.csv", usecols=["id"], dtype={"id": str})["id"])
    overlap = train_ids & valid_ids
    if overlap:
        raise ValueError(f"Fold {fold} cache leakage: {len(overlap)} IDs overlap; sample={sorted(overlap)[:5]}")


class E026FeatureDataset(Dataset[dict[str, torch.Tensor | str]]):
    def __init__(
        self,
        cache_dir: Path,
        max_rows: int | None = None,
        *,
        selection: str = "head",
        seed: int = 42,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.manifest = validate_cache(self.cache_dir)
        self.metadata = pd.read_csv(self.cache_dir / "metadata.csv", dtype={"id": str})
        self.tokens_q = np.load(self.cache_dir / "tokens_q.npy", mmap_mode="r")
        self.scales = np.load(self.cache_dir / "token_scales.npy", mmap_mode="r")
        self.masks = np.load(self.cache_dir / "token_mask.npy", mmap_mode="r")
        self.logits = np.load(self.cache_dir / "base_logits.npy", mmap_mode="r")
        self.labels = np.load(self.cache_dir / "labels.npy", mmap_mode="r")
        self.positions = np.load(self.cache_dir / "token_positions.npy")
        self.categories = np.load(self.cache_dir / "token_categories.npy")
        self.indices = select_cache_indices(
            self.labels,
            self.logits,
            max_rows,
            strategy=str(selection),
            seed=int(seed),
        )
        self.rows = len(self.indices)

    def __len__(self) -> int:
        return int(self.rows)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        row = int(self.indices[index])
        tokens = dequantize_tokens(self.tokens_q[row], self.scales[row])
        return {
            "id": str(self.metadata.iloc[row]["id"]),
            "tokens": torch.from_numpy(tokens),
            "base_logit": torch.tensor(float(self.logits[row]), dtype=torch.float32),
            "label": torch.tensor(int(self.labels[row]), dtype=torch.float32),
            "token_mask": torch.from_numpy(np.asarray(self.masks[row], dtype=np.bool_).copy()),
            "token_positions": torch.from_numpy(self.positions.astype(np.int64, copy=False)),
            "token_categories": torch.from_numpy(self.categories.astype(np.int64, copy=False)),
        }


def fold_frame(fold: int, split: str, max_rows: int | None = None, seed: int = 42) -> tuple[dict[str, Any], pd.DataFrame]:
    config = load_e005d_fold_config(int(fold))
    frame = split_frame(config, int(fold), split)
    return config, balanced_cap_frame(frame, max_rows, seed=seed)
