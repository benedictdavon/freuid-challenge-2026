#!/usr/bin/env python
"""Package the frozen E024C runtime assets from the development checkout.

The script is intentionally strict: source paths are fixed to the accepted
experiment lineage, copied checkpoints must remain byte-identical, and reduced
PatchCore memories are reloaded and compared with ``torch.equal`` before they
are admitted to the generated manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Mapping

import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
SCHEMA_VERSION = 1
SELECTED_METHOD = "E024C_text_code_patchcore"
E017_METHOD = "E002_original_E005d_tta_center_crop_0p95"
TEXT_CODE_CATEGORIES = ("text_like", "code_like")

EXPERIMENTS = {
    "e002": "E002_effv2s_384_typegkf_pretrained",
    "e005d": "E005d_effv2s_384_e002_safe_aug_lr1e4",
}
CHECKPOINT_SOURCE_DIRS = {
    key: Path("outputs") / "checkpoints" / experiment
    for key, experiment in EXPERIMENTS.items()
}
MEMORY_SOURCE_DIR = Path("outputs/anomaly/E024B_generalized_patchcore_e005d_features")
CALIBRATION_SOURCE = Path("reports/E017_tta_probe/tta_params.json")


class AssetPackagingError(RuntimeError):
    """Raised when a frozen source asset is absent, malformed, or changes."""


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _relative_posix(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def _validate_sha256(value: str, *, label: str) -> str:
    normalized = str(value).lower()
    if len(normalized) != 64 or any(char not in "0123456789abcdef" for char in normalized):
        raise AssetPackagingError(f"{label} is not a valid SHA-256 digest: {value!r}")
    return normalized


def _atomic_copy(source: Path, destination: Path, *, force: bool) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    source_hash = sha256_file(source)
    if destination.exists() and not force:
        if destination.stat().st_size == source.stat().st_size and sha256_file(destination) == source_hash:
            return
        raise AssetPackagingError(f"Refusing to replace non-matching asset without --force: {destination}")
    file_descriptor, temporary_name = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent)
    os.close(file_descriptor)
    temporary_path = Path(temporary_name)
    try:
        shutil.copyfile(source, temporary_path)
        if temporary_path.stat().st_size != source.stat().st_size or sha256_file(temporary_path) != source_hash:
            raise AssetPackagingError(f"Checkpoint copy verification failed: {source} -> {destination}")
        os.replace(temporary_path, destination)
    finally:
        temporary_path.unlink(missing_ok=True)


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(file_descriptor, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def load_torch(path: Path) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def tensor_shapes(tensors: Mapping[str, torch.Tensor]) -> dict[str, list[int]]:
    return {name: list(tensor.shape) for name, tensor in sorted(tensors.items())}


def tensor_dtypes(tensors: Mapping[str, torch.Tensor]) -> dict[str, str]:
    return {name: str(tensor.dtype).removeprefix("torch.") for name, tensor in sorted(tensors.items())}


def _checkpoint_source(root: Path, family: str, fold: int) -> Path:
    experiment = EXPERIMENTS[family]
    return root / CHECKPOINT_SOURCE_DIRS[family] / f"{experiment}_fold{fold}_best.pt"


def package_checkpoint(
    *,
    source: Path,
    destination: Path,
    asset_root: Path,
    source_root: Path,
    family: str,
    fold: int,
    force: bool,
) -> dict[str, Any]:
    if not source.is_file():
        raise AssetPackagingError(f"Missing frozen {family.upper()} fold {fold} checkpoint: {source}")
    source_hash = sha256_file(source)
    _atomic_copy(source, destination, force=force)
    if sha256_file(destination) != source_hash:
        raise AssetPackagingError(f"Copied checkpoint hash changed: {destination}")

    payload = load_torch(destination)
    if not isinstance(payload, Mapping) or not isinstance(payload.get("model_state_dict"), Mapping):
        raise AssetPackagingError(f"Checkpoint lacks model_state_dict: {destination}")
    state = payload["model_state_dict"]
    if not state or any(not isinstance(value, torch.Tensor) for value in state.values()):
        raise AssetPackagingError(f"Checkpoint state_dict is empty or contains non-tensors: {destination}")
    recorded_fold = payload.get("fold")
    if recorded_fold is not None and int(recorded_fold) != int(fold):
        raise AssetPackagingError(f"Checkpoint fold mismatch for {destination}: expected {fold}, got {recorded_fold}")

    return {
        "logical_name": f"{family}_fold{fold}_checkpoint",
        "kind": "checkpoint",
        "path": destination.relative_to(asset_root).as_posix(),
        "sha256": source_hash,
        "size_bytes": destination.stat().st_size,
        "fold": int(fold),
        "origin": _relative_posix(source, source_root),
        "provenance": f"Frozen best-fold {EXPERIMENTS[family]} checkpoint; copied byte-for-byte.",
        "original_source_sha256": source_hash,
        "shapes": tensor_shapes(state),
        "dtypes": tensor_dtypes(state),
    }


def _filtered_memory_metadata(
    metadata: Mapping[str, Any],
    *,
    source: Path,
    source_root: Path,
    source_hash: str,
    fold: int,
) -> dict[str, Any]:
    if int(metadata.get("fold", -1)) != int(fold):
        raise AssetPackagingError(f"Memory fold mismatch in {source}: expected {fold}, got {metadata.get('fold')!r}")
    if int(metadata.get("feature_dim", -1)) <= 0:
        raise AssetPackagingError(f"Memory has invalid feature_dim: {source}")
    selected_counts = metadata.get("selected_category_patch_counts")
    raw_counts = metadata.get("category_patch_counts")
    if not isinstance(selected_counts, Mapping) or not isinstance(raw_counts, Mapping):
        raise AssetPackagingError(f"Memory metadata lacks category counts: {source}")
    for category in TEXT_CODE_CATEGORIES:
        if int(selected_counts.get(category, 0)) <= 0 or int(raw_counts.get(category, 0)) <= 0:
            raise AssetPackagingError(f"Memory has no usable {category} rows: {source}")
    required_scalars = (
        "genuine_train_image_count",
        "train_image_count",
        "seed",
        "feature_dim",
        "category_assignment",
    )
    missing = [name for name in required_scalars if name not in metadata]
    if missing:
        raise AssetPackagingError(f"Memory metadata missing fields {missing}: {source}")
    return {
        "format_version": 1,
        "fold": int(fold),
        "category_names": list(TEXT_CODE_CATEGORIES),
        "category_patch_counts": {name: int(raw_counts[name]) for name in TEXT_CODE_CATEGORIES},
        "selected_category_patch_counts": {name: int(selected_counts[name]) for name in TEXT_CODE_CATEGORIES},
        "train_image_count": int(metadata["train_image_count"]),
        "genuine_train_image_count": int(metadata["genuine_train_image_count"]),
        "seed": int(metadata["seed"]),
        "feature_dim": int(metadata["feature_dim"]),
        "category_assignment": str(metadata["category_assignment"]),
        "source_memory_path": _relative_posix(source, source_root),
        "source_memory_sha256": source_hash,
        "reduction": "lossless_text_like_and_code_like_only",
    }


def _verify_reduced_memory(
    path: Path,
    *,
    expected_tensors: Mapping[str, torch.Tensor],
    expected_metadata: Mapping[str, Any],
) -> dict[str, torch.Tensor]:
    payload = load_torch(path)
    if not isinstance(payload, Mapping) or set(payload) != {"category_memory", "metadata"}:
        raise AssetPackagingError(f"Reduced memory contains unexpected fields: {path}")
    tensors = payload["category_memory"]
    if not isinstance(tensors, Mapping) or set(tensors) != set(TEXT_CODE_CATEGORIES):
        raise AssetPackagingError(f"Reduced memory categories are not exactly text/code: {path}")
    for category in TEXT_CODE_CATEGORIES:
        tensor = tensors[category]
        expected = expected_tensors[category]
        if not isinstance(tensor, torch.Tensor) or tensor.dtype != expected.dtype or tensor.shape != expected.shape:
            raise AssetPackagingError(f"Reduced {category} tensor schema changed: {path}")
        if not torch.equal(tensor, expected):
            raise AssetPackagingError(f"Reduced {category} tensor values changed: {path}")
    if payload["metadata"] != dict(expected_metadata):
        raise AssetPackagingError(f"Reduced memory metadata changed: {path}")
    return dict(tensors)


def package_text_code_memory(
    *,
    source: Path,
    destination: Path,
    asset_root: Path,
    source_root: Path,
    fold: int,
    force: bool,
) -> dict[str, Any]:
    if not source.is_file():
        raise AssetPackagingError(f"Missing frozen fold {fold} category memory: {source}")
    source_hash = sha256_file(source)
    payload = load_torch(source)
    if not isinstance(payload, Mapping):
        raise AssetPackagingError(f"Memory payload is not a mapping: {source}")
    category_memory = payload.get("category_memory")
    metadata = payload.get("metadata")
    if not isinstance(category_memory, Mapping) or not isinstance(metadata, Mapping):
        raise AssetPackagingError(f"Memory lacks category_memory or metadata: {source}")
    tensors: dict[str, torch.Tensor] = {}
    feature_dim = int(metadata.get("feature_dim", -1))
    for category in TEXT_CODE_CATEGORIES:
        tensor = category_memory.get(category)
        if not isinstance(tensor, torch.Tensor) or tensor.ndim != 2 or tensor.shape[0] == 0:
            raise AssetPackagingError(f"Memory category {category} is absent or malformed: {source}")
        if tensor.shape[1] != feature_dim:
            raise AssetPackagingError(f"Memory feature dimension mismatch for {category}: {source}")
        if not tensor.is_floating_point() or not torch.isfinite(tensor).all():
            raise AssetPackagingError(f"Memory category {category} is non-finite or non-floating: {source}")
        tensors[category] = tensor.detach().cpu().contiguous().clone()
    reduced_metadata = _filtered_memory_metadata(
        metadata,
        source=source,
        source_root=source_root,
        source_hash=source_hash,
        fold=fold,
    )
    reduced_payload = {"category_memory": tensors, "metadata": reduced_metadata}

    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not force:
        _verify_reduced_memory(destination, expected_tensors=tensors, expected_metadata=reduced_metadata)
    else:
        file_descriptor, temporary_name = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent)
        os.close(file_descriptor)
        temporary_path = Path(temporary_name)
        try:
            torch.save(reduced_payload, temporary_path)
            _verify_reduced_memory(temporary_path, expected_tensors=tensors, expected_metadata=reduced_metadata)
            os.replace(temporary_path, destination)
        finally:
            temporary_path.unlink(missing_ok=True)
    verified_tensors = _verify_reduced_memory(destination, expected_tensors=tensors, expected_metadata=reduced_metadata)

    return {
        "logical_name": f"e024c_fold{fold}_text_code_memory",
        "kind": "text_code_memory",
        "path": destination.relative_to(asset_root).as_posix(),
        "sha256": sha256_file(destination),
        "size_bytes": destination.stat().st_size,
        "fold": int(fold),
        "origin": _relative_posix(source, source_root),
        "provenance": "Lossless extraction of only text_like/code_like tensors from the frozen E024B genuine-only memory.",
        "original_source_sha256": source_hash,
        "shapes": tensor_shapes(verified_tensors),
        "dtypes": tensor_dtypes(verified_tensors),
        "metadata": reduced_metadata,
    }


def _finite_platt_map(value: Any, *, label: str) -> dict[str, dict[str, float]]:
    if not isinstance(value, Mapping) or set(value) != {str(fold) for fold in range(5)}:
        raise AssetPackagingError(f"{label} must contain exactly folds 0..4")
    result: dict[str, dict[str, float]] = {}
    for fold in range(5):
        params = value[str(fold)]
        if not isinstance(params, Mapping) or set(params) != {"a", "b"}:
            raise AssetPackagingError(f"{label} fold {fold} must contain only a and b")
        a = float(params["a"])
        b = float(params["b"])
        if not math.isfinite(a) or not math.isfinite(b):
            raise AssetPackagingError(f"{label} fold {fold} contains non-finite parameters")
        result[str(fold)] = {"a": a, "b": b}
    return result


def derive_calibration(source: Path, *, source_root: Path) -> dict[str, Any]:
    if not source.is_file():
        raise AssetPackagingError(f"Missing E017 calibration source: {source}")
    try:
        raw = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AssetPackagingError(f"Cannot read E017 calibration source {source}: {exc}") from exc
    per_fold = raw.get("calibration", {}).get("per_fold_platt") if isinstance(raw, Mapping) else None
    if not isinstance(per_fold, Mapping):
        raise AssetPackagingError(f"E017 calibration source lacks calibration.per_fold_platt: {source}")
    e002 = _finite_platt_map(per_fold.get("score_E002_original"), label="E002 original Platt")
    e005d = _finite_platt_map(
        per_fold.get("score_E005d_original_plus_center_crop_0p95_mean"),
        label="E005d original+center-crop Platt",
    )
    return {
        "schema_version": 1,
        "method": E017_METHOD,
        "score_direction": "higher_score_means_more_fraudulent",
        "safe_logit_epsilon": 1e-6,
        "views": {"e002": ["original"], "e005d": ["original", "center_crop_0p95"]},
        "view_blend": {"e005d_original": 0.5, "e005d_center_crop_0p95": 0.5},
        "model_blend": {"e002": 0.5, "e005d": 0.5},
        "fold_aggregation": "arithmetic_mean",
        "folds": [0, 1, 2, 3, 4],
        "platt": {
            "e002_original": e002,
            "e005d_original_plus_center_crop_0p95_mean": e005d,
        },
        "source": {
            "path": _relative_posix(source, source_root),
            "sha256": sha256_file(source),
        },
    }


def package_calibration(
    *,
    source: Path,
    destination: Path,
    asset_root: Path,
    source_root: Path,
    force: bool,
) -> dict[str, Any]:
    calibration = derive_calibration(source, source_root=source_root)
    if destination.exists() and not force:
        try:
            existing = json.loads(destination.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise AssetPackagingError(f"Existing calibration is unreadable: {destination}: {exc}") from exc
        if existing != calibration:
            raise AssetPackagingError(f"Refusing to replace non-matching calibration without --force: {destination}")
    else:
        _atomic_json(destination, calibration)
    if json.loads(destination.read_text(encoding="utf-8")) != calibration:
        raise AssetPackagingError(f"Calibration round-trip changed values: {destination}")
    return {
        "logical_name": "e017_tta_calibration",
        "kind": "calibration",
        "path": destination.relative_to(asset_root).as_posix(),
        "sha256": sha256_file(destination),
        "size_bytes": destination.stat().st_size,
        "fold": None,
        "origin": _relative_posix(source, source_root),
        "provenance": "Exact required Platt parameters derived from the frozen E017 tta_params.json.",
        "original_source_sha256": calibration["source"]["sha256"],
        "shapes": {},
        "dtypes": {},
    }


def package_assets(source_root: Path, output_root: Path, *, force: bool = False) -> dict[str, Any]:
    source_root = Path(source_root).resolve()
    output_root = Path(output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []

    for family in ("e002", "e005d"):
        for fold in range(5):
            records.append(
                package_checkpoint(
                    source=_checkpoint_source(source_root, family, fold),
                    destination=output_root / "checkpoints" / family / f"fold{fold}_best.pt",
                    asset_root=output_root,
                    source_root=source_root,
                    family=family,
                    fold=fold,
                    force=force,
                )
            )
    for fold in range(5):
        records.append(
            package_text_code_memory(
                source=source_root / MEMORY_SOURCE_DIR / f"fold{fold}_category_memory_bank.pt",
                destination=output_root / "memories" / f"fold{fold}_text_code.pt",
                asset_root=output_root,
                source_root=source_root,
                fold=fold,
                force=force,
            )
        )
    records.append(
        package_calibration(
            source=source_root / CALIBRATION_SOURCE,
            destination=output_root / "calibration" / "e017_tta_calibration.json",
            asset_root=output_root,
            source_root=source_root,
            force=force,
        )
    )
    records.sort(key=lambda item: item["logical_name"])
    logical_names = [str(item["logical_name"]) for item in records]
    paths = [str(item["path"]) for item in records]
    if len(logical_names) != len(set(logical_names)) or len(paths) != len(set(paths)):
        raise AssetPackagingError("Generated asset manifest contains duplicate logical names or paths")
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "selected_method": SELECTED_METHOD,
        "asset_count": len(records),
        "total_size_bytes": sum(int(item["size_bytes"]) for item in records),
        "assets": records,
    }
    _atomic_json(output_root / "manifest.json", manifest)
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=REPO_ROOT, help="Development checkout containing outputs/ and reports/.")
    parser.add_argument("--output-root", type=Path, default=REPO_ROOT / "assets", help="Destination asset directory.")
    parser.add_argument("--force", action="store_true", help="Replace existing non-matching packaged assets.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = package_assets(args.source_root, args.output_root, force=bool(args.force))
    print(f"asset_manifest={Path(args.output_root).resolve() / 'manifest.json'}")
    print(f"asset_count={manifest['asset_count']}")
    print(f"total_size_bytes={manifest['total_size_bytes']}")


if __name__ == "__main__":
    main()
