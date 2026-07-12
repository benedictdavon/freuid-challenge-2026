"""Asset, prediction, and atomic submission validation."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from .constants import MANIFEST_FILENAME
from .image_io import ImageInput


def confine_output_path(output_path: str | Path, writable_root: str | Path) -> Path:
    """Resolve *output_path* and require it to stay below the writable root."""

    root = Path(writable_root).resolve()
    destination = Path(output_path).resolve()
    if destination == root:
        raise ValueError(f"Submission output must be a file below {root}, not the root itself.")
    try:
        destination.relative_to(root)
    except ValueError as exc:
        raise ValueError(
            f"Submission output {destination} is outside the only writable root {root}."
        ) from exc
    return destination


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _asset_path(assets_dir: Path, declared: str) -> Path:
    relative = Path(declared)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Manifest asset path must be safe and relative: {declared!r}")
    if relative.parts and relative.parts[0] == assets_dir.name:
        candidate = assets_dir.parent / relative
    else:
        candidate = assets_dir / relative
    resolved_assets = assets_dir.resolve()
    resolved = candidate.resolve()
    try:
        resolved.relative_to(resolved_assets)
    except ValueError as exc:
        raise ValueError(f"Manifest asset escapes assets directory: {declared!r}") from exc
    return resolved


def verify_asset_manifest(assets_dir: str | Path) -> dict[str, int]:
    root = Path(assets_dir)
    manifest_path = root / MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Required asset manifest is missing: {manifest_path}")
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = payload.get("assets")
    if not isinstance(entries, list) or not entries:
        raise ValueError("Asset manifest must contain a non-empty 'assets' list.")
    seen: set[str] = set()
    total_bytes = 0
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise ValueError(f"Asset manifest entry {index} is not an object.")
        declared = entry.get("path")
        expected_hash = str(entry.get("sha256", "")).lower()
        expected_size = entry.get("size_bytes", entry.get("size"))
        if not isinstance(declared, str) or not declared:
            raise ValueError(f"Asset manifest entry {index} lacks a path.")
        if declared in seen:
            raise ValueError(f"Asset manifest contains duplicate path: {declared}")
        seen.add(declared)
        if len(expected_hash) != 64 or any(ch not in "0123456789abcdef" for ch in expected_hash):
            raise ValueError(f"Asset manifest has invalid SHA-256 for {declared}.")
        try:
            expected_size_int = int(expected_size)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Asset manifest has invalid size for {declared}.") from exc
        path = _asset_path(root, declared)
        if not path.is_file():
            raise FileNotFoundError(f"Required frozen asset is missing: {path}")
        actual_size = path.stat().st_size
        if actual_size != expected_size_int:
            raise ValueError(
                f"Asset size mismatch for {declared}: expected {expected_size_int}, got {actual_size}."
            )
        actual_hash = sha256_file(path)
        if actual_hash != expected_hash:
            raise ValueError(
                f"Asset SHA-256 mismatch for {declared}: expected {expected_hash}, got {actual_hash}."
            )
        total_bytes += actual_size
    return {"asset_count": len(entries), "total_bytes": total_bytes}


def validate_prediction_mapping(
    inputs: Sequence[ImageInput], predictions: Mapping[str, float]
) -> list[tuple[str, float]]:
    expected_ids = [item.id for item in inputs]
    if len(expected_ids) != len(set(expected_ids)):
        raise ValueError("Input cohort contains duplicate IDs.")
    actual_ids = set(predictions)
    expected_set = set(expected_ids)
    missing = expected_set - actual_ids
    extra = actual_ids - expected_set
    if missing or extra:
        raise ValueError(
            f"Prediction IDs do not match inputs; missing={sorted(missing)[:5]}, "
            f"extra={sorted(extra)[:5]}."
        )
    rows: list[tuple[str, float]] = []
    for image_id in sorted(expected_ids):
        score = float(predictions[image_id])
        if not np.isfinite(score):
            raise ValueError(f"Prediction for {image_id!r} is not finite.")
        if score < 0.0 or score > 1.0:
            raise ValueError(f"Prediction for {image_id!r} is outside [0, 1]: {score}")
        rows.append((image_id, score))
    return rows


def write_submission_atomic(
    output_path: str | Path,
    inputs: Sequence[ImageInput],
    predictions: Mapping[str, float],
) -> Path:
    rows = validate_prediction_mapping(inputs, predictions)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            prefix=f".{destination.name}.",
            suffix=".tmp",
            dir=destination.parent,
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(["id", "label"])
            for image_id, score in rows:
                writer.writerow([image_id, format(score, ".17g")])
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return destination


def validate_submission_csv(
    path: str | Path, expected_ids: Sequence[str] | None = None
) -> dict[str, int]:
    submission_path = Path(path)
    with submission_path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        try:
            header = next(reader)
        except StopIteration as exc:
            raise ValueError("Submission CSV is empty.") from exc
        if header != ["id", "label"]:
            raise ValueError(f"Submission header must be exactly id,label; got {header}.")
        rows = list(reader)
    ids = [row[0] for row in rows if len(row) == 2]
    if len(ids) != len(rows):
        raise ValueError("Every submission row must have exactly two columns.")
    if len(ids) != len(set(ids)):
        raise ValueError("Submission contains duplicate IDs.")
    for row in rows:
        try:
            score = float(row[1])
        except ValueError as exc:
            raise ValueError(f"Submission score is not numeric for ID {row[0]!r}.") from exc
        if not np.isfinite(score) or score < 0.0 or score > 1.0:
            raise ValueError(f"Invalid submission score for ID {row[0]!r}: {score}")
    if expected_ids is not None and set(ids) != set(map(str, expected_ids)):
        raise ValueError("Submission IDs do not exactly match the expected cohort.")
    return {"rows": len(rows), "unique_ids": len(set(ids))}


verify_assets = verify_asset_manifest
