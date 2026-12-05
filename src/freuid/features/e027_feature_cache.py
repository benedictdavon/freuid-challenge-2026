from __future__ import annotations

import hashlib
import json
import platform
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch
from numpy.lib.format import open_memmap
from torch.utils.data import Dataset


EXPERIMENT_ID = "E027A_e005d_hard_tail_pairwise_residual_head"
E005D_ID = "E005d_effv2s_384_e002_safe_aug_lr1e4"
E014_ID = "E014a_e005d_embedding_svm_knn_anomaly_probe"
FEATURE_DIM = 1280
HOOK_LOCATION = "torchvision EfficientNetV2-S: model.features -> model.avgpool -> flatten, before classifier[1]"
CACHE_ARRAYS = ("features.npy", "base_logits.npy", "labels.npy")


def checkpoint_path(fold: int) -> Path:
    return Path("outputs/checkpoints") / E005D_ID / f"{E005D_ID}_fold{int(fold)}_best.pt"


def source_paths(fold: int, split: str, root: Path = Path("outputs/embeddings") / E014_ID) -> tuple[Path, Path]:
    return root / f"fold{fold}_{split}_embeddings.npz", root / f"fold{fold}_{split}_manifest.csv"


def default_cache_dir(root: Path, fold: int, split: str) -> Path:
    return Path(root) / f"fold{int(fold)}" / str(split)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest().upper()


def known_public_ids() -> set[str]:
    path = Path("reports/test_id_resolution.csv")
    if not path.exists():
        return set()
    frame = pd.read_csv(path, dtype={"id": str, "status": str}, low_memory=False)
    mask = frame["status"].astype(str).str.contains("public|local_test", case=False, regex=True)
    return set(frame.loc[mask, "id"].astype(str))


def expected_split_frame(fold: int, split: str) -> pd.DataFrame:
    role = "valid" if split in {"valid", "validation"} else split
    path = Path("outputs/splits") / f"leave_one_type_out_fold{int(fold)}.csv"
    frame = pd.read_csv(path, dtype={"id": str})
    frame = frame.loc[frame["role"].astype(str).eq(role)].copy().reset_index(drop=True)
    if frame.empty:
        raise ValueError(f"Empty fold {fold} {role} split")
    return frame


def _classifier_reproduction(features: np.ndarray, logits: np.ndarray, checkpoint: Path) -> dict[str, float]:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = payload["model_state_dict"]
    weight = state["classifier.1.weight"].detach().cpu().numpy()[0].astype(np.float32)
    bias = float(state["classifier.1.bias"].detach().cpu().numpy()[0])
    float32_logits = np.asarray(features, dtype=np.float32) @ weight + bias
    float16_logits = np.asarray(features, dtype=np.float16).astype(np.float32) @ weight + bias
    stored = np.asarray(logits, dtype=np.float32)
    stored_error = np.abs(float32_logits - stored)
    storage_error = np.abs(float16_logits - float32_logits)
    return {
        "classifier_vs_stored_logit_mean_abs": float(stored_error.mean()),
        "classifier_vs_stored_logit_max_abs": float(stored_error.max(initial=0.0)),
        "float16_feature_logit_mean_abs": float(storage_error.mean()),
        "float16_feature_logit_max_abs": float(storage_error.max(initial=0.0)),
    }


def build_cache_from_e014(*, fold: int, split: str, cache_dir: Path, force: bool = False) -> dict[str, Any]:
    split = "valid" if split == "validation" else split
    if split not in {"train", "valid"}:
        raise ValueError("E027 cache supports train/valid only")
    manifest_path = cache_dir / "cache_manifest.json"
    if manifest_path.exists() and not force:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("complete"):
            return {**manifest, "skipped_existing": True}

    started = time.time()
    npz_path, source_manifest_path = source_paths(fold, split)
    checkpoint = checkpoint_path(fold)
    source = np.load(npz_path, allow_pickle=True)
    ids = np.asarray(source["ids"], dtype=str)
    labels = np.asarray(source["labels"], dtype=np.int8)
    logits = np.asarray(source["e005d_logit"], dtype=np.float32)
    scores = np.asarray(source["e005d_score"], dtype=np.float32)
    features = np.asarray(source["embeddings"], dtype=np.float32)
    hook = str(np.asarray(source["hook_location"]).reshape(-1)[0])
    expected = expected_split_frame(fold, split)

    if features.shape != (len(ids), FEATURE_DIM) or labels.shape != logits.shape or len(ids) != len(expected):
        raise ValueError("E014 source cache shape/row mismatch")
    if hook != HOOK_LOCATION:
        raise ValueError(f"Unexpected E014 hook: {hook}")
    if not np.array_equal(ids, expected["id"].astype(str).to_numpy()):
        raise ValueError("E014 cache IDs/order do not match fold manifest")
    if not np.array_equal(labels, expected["label"].astype(np.int8).to_numpy()):
        raise ValueError("E014 cache labels do not match fold manifest")
    if len(set(ids.tolist())) != len(ids) or set(ids).intersection(known_public_ids()):
        raise ValueError("Duplicate or public IDs found in E027 train/valid source")

    sigmoid_error = float(np.max(np.abs((1.0 / (1.0 + np.exp(-logits.astype(np.float64)))) - scores)))
    reproduction = _classifier_reproduction(features, logits, checkpoint)
    cache_dir.mkdir(parents=True, exist_ok=True)
    feature_map = open_memmap(cache_dir / "features.npy", mode="w+", dtype=np.float16, shape=features.shape)
    feature_map[:] = features.astype(np.float16)
    feature_map.flush()
    np.save(cache_dir / "base_logits.npy", logits)
    np.save(cache_dir / "labels.npy", labels)

    keep = [c for c in ("id", "row_index", "label", "type", "country", "subtype", "is_digital", "is_digital_normalized") if c in expected.columns]
    metadata = expected[keep].copy()
    if "is_digital" not in metadata and "is_digital_normalized" in metadata:
        metadata["is_digital"] = metadata.pop("is_digital_normalized")
    if "country" not in metadata:
        metadata["country"] = metadata["type"].astype(str).str.split("/", n=1).str[0]
    if "subtype" not in metadata:
        metadata["subtype"] = metadata["type"].astype(str).str.split("/", n=1).str[-1]
    metadata["fold"] = int(fold)
    metadata["split"] = split
    metadata.to_csv(cache_dir / "metadata.csv", index=False)

    source_manifest = pd.read_csv(source_manifest_path, dtype={"id": str})
    if not np.array_equal(source_manifest["id"].astype(str).to_numpy(), ids):
        raise ValueError("E014 companion manifest order mismatch")
    official_error = None
    if split == "valid":
        official_path = Path("outputs/oof") / f"{E005D_ID}_fold{fold}_oof.csv"
        official = pd.read_csv(official_path, dtype={"id": str})[["id", "score"]]
        aligned = pd.DataFrame({"id": ids, "score": scores}).merge(
            official, on="id", suffixes=("_cache", "_official"), validate="one_to_one"
        )
        if len(aligned) != len(ids):
            raise ValueError("Official E005d OOF alignment failed")
        official_error = float(np.max(np.abs(aligned["score_cache"] - aligned["score_official"])))

    manifest = {
        "complete": True,
        "experiment_id": EXPERIMENT_ID,
        "fold": int(fold),
        "split": split,
        "rows": int(len(ids)),
        "feature_dim": FEATURE_DIM,
        "feature_dtype": "float16",
        "base_logit_dtype": "float32",
        "hook_location": hook,
        "source_cache": str(npz_path),
        "source_manifest": str(source_manifest_path),
        "e005d_checkpoint_path": str(checkpoint),
        "e005d_checkpoint_size": int(checkpoint.stat().st_size),
        "e005d_checkpoint_sha256": sha256(checkpoint),
        "sigmoid_logit_score_max_abs_error": sigmoid_error,
        "official_oof_score_max_abs_error": official_error,
        **reproduction,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
        },
        "extraction_command": "python scripts/e027_extract_features.py --folds 0 1 4 (E014 conversion; no image inference)",
        "runtime_seconds": float(time.time() - started),
        "peak_gpu_memory_gb": 0.0,
        "arrays": list(CACHE_ARRAYS),
    }
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
        handle.write(chr(10))
    return manifest


def validate_cache(cache_dir: Path, *, fold: int | None = None, split: str | None = None) -> dict[str, Any]:
    manifest = json.loads((cache_dir / "cache_manifest.json").read_text(encoding="utf-8"))
    if not manifest.get("complete"):
        raise ValueError(f"Incomplete E027 cache: {cache_dir}")
    if fold is not None and int(manifest["fold"]) != int(fold):
        raise ValueError("E027 cache fold mismatch")
    if split is not None and manifest["split"] != split:
        raise ValueError("E027 cache split mismatch")
    for name in CACHE_ARRAYS:
        if not (cache_dir / name).exists():
            raise FileNotFoundError(cache_dir / name)
    metadata = pd.read_csv(cache_dir / "metadata.csv", dtype={"id": str})
    if len(metadata) != int(manifest["rows"]) or metadata["id"].duplicated().any():
        raise ValueError("E027 cache metadata integrity failure")
    return manifest


def assert_disjoint_caches(train_dir: Path, valid_dir: Path, fold: int) -> None:
    validate_cache(train_dir, fold=fold, split="train")
    validate_cache(valid_dir, fold=fold, split="valid")
    train_ids = set(pd.read_csv(train_dir / "metadata.csv", usecols=["id"], dtype={"id": str})["id"])
    valid_ids = set(pd.read_csv(valid_dir / "metadata.csv", usecols=["id"], dtype={"id": str})["id"])
    overlap = train_ids & valid_ids
    if overlap or train_ids.intersection(known_public_ids()):
        raise ValueError(f"Fold {fold} cache leakage/public overlap: {sorted(overlap)[:5]}")


def balanced_subset(labels: np.ndarray, max_rows: int | None, seed: int = 42) -> np.ndarray:
    if max_rows is None or int(max_rows) >= len(labels):
        return np.arange(len(labels), dtype=np.int64)
    rng = np.random.default_rng(seed)
    count = int(max_rows)
    parts = []
    for label in (0, 1):
        candidates = np.flatnonzero(np.asarray(labels) == label)
        parts.append(rng.choice(candidates, min(len(candidates), count // 2), replace=False))
    return np.sort(np.concatenate(parts)[:count]).astype(np.int64)


class E027FeatureDataset(Dataset[dict[str, Any]]):
    def __init__(
        self,
        cache_dir: Path,
        indices: Sequence[int] | None = None,
        hard_genuine: set[int] | None = None,
        hard_fraud: set[int] | None = None,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.manifest = validate_cache(self.cache_dir)
        self.metadata = pd.read_csv(self.cache_dir / "metadata.csv", dtype={"id": str})
        self.features = np.load(self.cache_dir / "features.npy", mmap_mode="r")
        self.logits = np.load(self.cache_dir / "base_logits.npy", mmap_mode="r")
        self.labels = np.load(self.cache_dir / "labels.npy", mmap_mode="r")
        self.indices = np.asarray(indices if indices is not None else np.arange(len(self.labels)), dtype=np.int64)
        self.hard_genuine = set(hard_genuine or ())
        self.hard_fraud = set(hard_fraud or ())

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = int(self.indices[index])
        return {
            "id": str(self.metadata.iloc[row]["id"]),
            "row": row,
            "feature": torch.from_numpy(np.asarray(self.features[row], dtype=np.float32)),
            "base_logit": torch.tensor(float(self.logits[row]), dtype=torch.float32),
            "label": torch.tensor(float(self.labels[row]), dtype=torch.float32),
            "is_hard_genuine": row in self.hard_genuine,
            "is_hard_fraud": row in self.hard_fraud,
        }
