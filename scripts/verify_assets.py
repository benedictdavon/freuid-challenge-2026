#!/usr/bin/env python
"""Fail-closed verification for the packaged E024C asset manifest."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Mapping

import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.package_repro_assets import load_torch, sha256_file, tensor_dtypes, tensor_shapes


SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
WINDOWS_ABSOLUTE_PATTERN = re.compile(r"^[A-Za-z]:[\\/]")
REQUIRED_RECORD_FIELDS = {
    "logical_name",
    "kind",
    "path",
    "sha256",
    "size_bytes",
    "fold",
    "origin",
    "provenance",
    "shapes",
    "dtypes",
}
EXPECTED_KINDS = {"checkpoint", "text_code_memory", "calibration"}


class AssetVerificationError(RuntimeError):
    """Raised when an asset manifest or packaged asset cannot be trusted."""


def _reject_absolute_paths(value: Any, location: str = "manifest") -> None:
    if isinstance(value, Mapping):
        for key, child in value.items():
            _reject_absolute_paths(child, f"{location}.{key}")
        return
    if isinstance(value, list):
        for index, child in enumerate(value):
            _reject_absolute_paths(child, f"{location}[{index}]")
        return
    if isinstance(value, str) and (
        WINDOWS_ABSOLUTE_PATTERN.match(value) or value.startswith("\\\\") or value.startswith("/")
    ):
        raise AssetVerificationError(f"Absolute local path is forbidden at {location}: {value!r}")


def _safe_asset_path(asset_root: Path, relative_path: str) -> Path:
    path = Path(relative_path)
    if path.is_absolute() or not path.parts or any(part in {"", ".", ".."} for part in path.parts):
        raise AssetVerificationError(f"Asset path must be a normalized relative path: {relative_path!r}")
    root = asset_root.resolve()
    resolved = (root / path).resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise AssetVerificationError(f"Asset path escapes asset root: {relative_path!r}") from exc
    return resolved


def _validate_tensor_schema(record: Mapping[str, Any], tensors: Mapping[str, torch.Tensor]) -> None:
    actual_shapes = tensor_shapes(tensors)
    actual_dtypes = tensor_dtypes(tensors)
    expected_shapes = record.get("shapes")
    expected_dtypes = record.get("dtypes")
    if not isinstance(expected_shapes, Mapping) or not isinstance(expected_dtypes, Mapping):
        raise AssetVerificationError(f"Asset {record.get('logical_name')} has invalid tensor schema fields")
    normalized_shapes = {str(name): [int(value) for value in shape] for name, shape in expected_shapes.items()}
    normalized_dtypes = {str(name): str(dtype) for name, dtype in expected_dtypes.items()}
    if actual_shapes != normalized_shapes:
        raise AssetVerificationError(f"Tensor shapes changed for {record['logical_name']}")
    if actual_dtypes != normalized_dtypes:
        raise AssetVerificationError(f"Tensor dtypes changed for {record['logical_name']}")


def _deep_verify(path: Path, record: Mapping[str, Any]) -> None:
    kind = str(record["kind"])
    if kind == "checkpoint":
        payload = load_torch(path)
        if not isinstance(payload, Mapping) or not isinstance(payload.get("model_state_dict"), Mapping):
            raise AssetVerificationError(f"Checkpoint lacks model_state_dict: {path}")
        tensors = payload["model_state_dict"]
        if not tensors or any(not isinstance(value, torch.Tensor) for value in tensors.values()):
            raise AssetVerificationError(f"Checkpoint has invalid state_dict: {path}")
        _validate_tensor_schema(record, tensors)
        if record.get("fold") is not None and payload.get("fold") is not None:
            if int(record["fold"]) != int(payload["fold"]):
                raise AssetVerificationError(f"Checkpoint fold metadata changed: {path}")
        return
    if kind == "text_code_memory":
        payload = load_torch(path)
        if not isinstance(payload, Mapping) or set(payload) != {"category_memory", "metadata"}:
            raise AssetVerificationError(f"Reduced memory has unexpected top-level fields: {path}")
        tensors = payload["category_memory"]
        if not isinstance(tensors, Mapping) or set(tensors) != {"text_like", "code_like"}:
            raise AssetVerificationError(f"Reduced memory must contain exactly text_like and code_like: {path}")
        if any(not isinstance(value, torch.Tensor) or not torch.isfinite(value).all() for value in tensors.values()):
            raise AssetVerificationError(f"Reduced memory contains invalid tensors: {path}")
        _validate_tensor_schema(record, tensors)
        metadata = payload["metadata"]
        if not isinstance(metadata, Mapping) or list(metadata.get("category_names", [])) != ["text_like", "code_like"]:
            raise AssetVerificationError(f"Reduced memory metadata changed: {path}")
        _reject_absolute_paths(metadata, f"memory[{record['logical_name']}].metadata")
        if record.get("fold") is None or int(metadata.get("fold", -1)) != int(record["fold"]):
            raise AssetVerificationError(f"Reduced memory fold metadata changed: {path}")
        return
    if kind == "calibration":
        try:
            calibration = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise AssetVerificationError(f"Calibration is unreadable: {path}: {exc}") from exc
        required = {"schema_version", "method", "safe_logit_epsilon", "folds", "platt", "source"}
        if not isinstance(calibration, Mapping) or not required.issubset(calibration):
            raise AssetVerificationError(f"Calibration schema is incomplete: {path}")
        _reject_absolute_paths(calibration, f"calibration[{record['logical_name']}]")
        if calibration["folds"] != [0, 1, 2, 3, 4]:
            raise AssetVerificationError(f"Calibration folds changed: {path}")
        platt = calibration["platt"]
        if not isinstance(platt, Mapping) or set(platt) != {
            "e002_original",
            "e005d_original_plus_center_crop_0p95_mean",
        }:
            raise AssetVerificationError(f"Calibration Platt groups changed: {path}")
        return
    raise AssetVerificationError(f"Unsupported asset kind: {kind}")


def verify_manifest(
    manifest_path: Path,
    *,
    asset_root: Path | None = None,
    deep: bool = True,
) -> dict[str, Any]:
    manifest_path = Path(manifest_path).resolve()
    if not manifest_path.is_file():
        raise AssetVerificationError(f"Asset manifest does not exist: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AssetVerificationError(f"Cannot read asset manifest {manifest_path}: {exc}") from exc
    if not isinstance(manifest, Mapping) or int(manifest.get("schema_version", -1)) != 1:
        raise AssetVerificationError("Asset manifest schema_version must be 1")
    _reject_absolute_paths(manifest)
    if manifest.get("selected_method") != "E024C_text_code_patchcore":
        raise AssetVerificationError("Asset manifest selected_method is not the frozen E024C method")
    records = manifest.get("assets")
    if not isinstance(records, list) or not records:
        raise AssetVerificationError("Asset manifest assets must be a non-empty list")
    if int(manifest.get("asset_count", -1)) != len(records):
        raise AssetVerificationError("Asset manifest asset_count does not match assets")
    root = Path(asset_root).resolve() if asset_root is not None else manifest_path.parent.resolve()
    names: set[str] = set()
    relative_paths: set[str] = set()
    verified_bytes = 0
    kind_counts: dict[str, int] = {}
    for index, raw_record in enumerate(records):
        if not isinstance(raw_record, Mapping):
            raise AssetVerificationError(f"Asset record {index} is not an object")
        missing = REQUIRED_RECORD_FIELDS - set(raw_record)
        if missing:
            raise AssetVerificationError(f"Asset record {index} is missing fields: {sorted(missing)}")
        name = str(raw_record["logical_name"])
        relative_path = str(raw_record["path"])
        kind = str(raw_record["kind"])
        if not name or name in names:
            raise AssetVerificationError(f"Duplicate or empty asset logical_name: {name!r}")
        if relative_path in relative_paths:
            raise AssetVerificationError(f"Duplicate asset path: {relative_path}")
        if kind not in EXPECTED_KINDS:
            raise AssetVerificationError(f"Unknown asset kind for {name}: {kind}")
        digest = str(raw_record["sha256"]).lower()
        if SHA256_PATTERN.fullmatch(digest) is None:
            raise AssetVerificationError(f"Invalid SHA-256 for {name}")
        expected_size = raw_record["size_bytes"]
        if isinstance(expected_size, bool) or not isinstance(expected_size, int) or expected_size <= 0:
            raise AssetVerificationError(f"Invalid size_bytes for {name}")
        path = _safe_asset_path(root, relative_path)
        if not path.is_file() or path.is_symlink():
            raise AssetVerificationError(f"Required asset is missing or symlinked: {path}")
        if path.stat().st_size != expected_size:
            raise AssetVerificationError(f"Asset size mismatch for {name}: expected {expected_size}, got {path.stat().st_size}")
        actual_digest = sha256_file(path)
        if actual_digest != digest:
            raise AssetVerificationError(f"Asset SHA-256 mismatch for {name}: expected {digest}, got {actual_digest}")
        if deep:
            _deep_verify(path, raw_record)
        names.add(name)
        relative_paths.add(relative_path)
        verified_bytes += expected_size
        kind_counts[kind] = kind_counts.get(kind, 0) + 1
    if int(manifest.get("total_size_bytes", -1)) != verified_bytes:
        raise AssetVerificationError("Asset manifest total_size_bytes does not match verified assets")
    if kind_counts != {"checkpoint": 10, "text_code_memory": 5, "calibration": 1}:
        raise AssetVerificationError(f"Asset kind inventory is incomplete: {kind_counts}")
    return {
        "manifest": str(manifest_path),
        "asset_root": str(root),
        "asset_count": len(records),
        "verified_bytes": verified_bytes,
        "deep": bool(deep),
        "kind_counts": kind_counts,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=REPO_ROOT / "assets" / "manifest.json")
    parser.add_argument("--asset-root", type=Path, default=None)
    parser.add_argument("--no-deep", action="store_true", help="Verify paths, sizes, and hashes without loading torch payloads.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = verify_manifest(args.manifest, asset_root=args.asset_root, deep=not bool(args.no_deep))
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
