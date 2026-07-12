#!/usr/bin/env python
"""Merge frozen public scores with released private predictions in sample order."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


REPO_ROOT = Path(__file__).resolve().parents[1]
SCORE_DIRECTION = "higher_score_means_more_fraudulent"


class MergeValidationError(ValueError):
    """Raised when source predictions cannot form an exact final submission."""


@dataclass(frozen=True)
class ScoreValue:
    raw: str
    numeric: float


def _sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    import hashlib

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _read_sample(path: Path) -> list[str]:
    path = Path(path)
    if not path.is_file():
        raise MergeValidationError(f"Official sample submission does not exist: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        if header != ["id", "label"]:
            raise MergeValidationError(f"Official sample header must be exactly id,label; got {header!r}")
        ids: list[str] = []
        for line_number, row in enumerate(reader, start=2):
            if len(row) != 2 or not row[0]:
                raise MergeValidationError(f"Malformed official sample row {line_number}")
            ids.append(row[0])
    if not ids:
        raise MergeValidationError("Official sample submission is empty")
    duplicates = sorted(image_id for image_id, count in Counter(ids).items() if count > 1)
    if duplicates:
        raise MergeValidationError(f"Official sample contains duplicate IDs: {duplicates[:10]}")
    return ids


def _read_predictions(path: Path, *, source_name: str) -> dict[str, ScoreValue]:
    path = Path(path)
    if not path.is_file():
        raise MergeValidationError(f"{source_name} prediction file does not exist: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        if not header or len(header) != len(set(header)) or "id" not in header:
            raise MergeValidationError(f"{source_name} header must contain one unique id column")
        score_column = "score" if "score" in header else "label" if "label" in header else None
        if score_column is None:
            raise MergeValidationError(f"{source_name} must contain score or label")
        id_index = header.index("id")
        score_index = header.index(score_column)
        predictions: dict[str, ScoreValue] = {}
        for line_number, row in enumerate(reader, start=2):
            if len(row) != len(header):
                raise MergeValidationError(f"Malformed {source_name} row {line_number}")
            image_id = row[id_index]
            raw_score = row[score_index]
            if not image_id:
                raise MergeValidationError(f"{source_name} row {line_number} has an empty ID")
            if image_id in predictions:
                raise MergeValidationError(f"{source_name} contains duplicate ID {image_id!r}")
            try:
                score = float(raw_score)
            except ValueError as exc:
                raise MergeValidationError(f"{source_name} row {line_number} has a non-numeric score") from exc
            if not math.isfinite(score):
                raise MergeValidationError(f"{source_name} row {line_number} has a non-finite score")
            if not 0.0 <= score <= 1.0:
                raise MergeValidationError(f"{source_name} row {line_number} score is outside [0,1]")
            predictions[image_id] = ScoreValue(raw=raw_score, numeric=score)
    if not predictions:
        raise MergeValidationError(f"{source_name} prediction file is empty")
    return predictions


def _atomic_submission(path: Path, ids: list[str], values: dict[str, ScoreValue]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(file_descriptor, "w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(["id", "label"])
            for image_id in ids:
                writer.writerow([image_id, values[image_id].raw])
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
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


def merge_predictions(
    *,
    sample_submission: Path,
    frozen_public: Path,
    private_predictions: Path,
    output: Path,
    manifest_path: Path | None = None,
) -> dict[str, Any]:
    sample_submission = Path(sample_submission).resolve()
    frozen_public = Path(frozen_public).resolve()
    private_predictions = Path(private_predictions).resolve()
    output = Path(output).resolve()
    manifest_path = (
        Path(manifest_path).resolve()
        if manifest_path is not None
        else output.with_suffix(output.suffix + ".manifest.json")
    )
    if output in {sample_submission, frozen_public, private_predictions}:
        raise MergeValidationError("Output must not overwrite any source file")
    if manifest_path in {sample_submission, frozen_public, private_predictions, output}:
        raise MergeValidationError("Manifest path must be distinct from all sources and output")

    sample_ids = _read_sample(sample_submission)
    sample_set = set(sample_ids)
    public = _read_predictions(frozen_public, source_name="frozen public")
    private = _read_predictions(private_predictions, source_name="private")
    overlap = sorted(set(public) & set(private))
    if overlap:
        raise MergeValidationError(f"Public/private IDs are not disjoint; sample={overlap[:10]}")
    union = set(public) | set(private)
    unexpected = sorted(union - sample_set)
    missing = sorted(sample_set - union)
    if unexpected:
        raise MergeValidationError(f"Prediction sources contain {len(unexpected)} unexpected IDs; sample={unexpected[:10]}")
    if missing:
        raise MergeValidationError(f"Prediction sources are missing {len(missing)} official IDs; sample={missing[:10]}")
    if len(union) != len(sample_ids):
        raise MergeValidationError("Every official ID must be filled exactly once")

    merged = dict(public)
    merged.update(private)
    _atomic_submission(output, sample_ids, merged)
    retained_ids = [image_id for image_id in sample_ids if image_id in public]
    updated_ids = [image_id for image_id in sample_ids if image_id in private]
    manifest = {
        "schema_version": 1,
        "score_direction": SCORE_DIRECTION,
        "output": {
            "path": output.as_posix(),
            "sha256": _sha256_file(output),
            "size_bytes": output.stat().st_size,
            "rows": len(sample_ids),
        },
        "sources": {
            "sample_submission": {
                "path": sample_submission.as_posix(),
                "sha256": _sha256_file(sample_submission),
                "size_bytes": sample_submission.stat().st_size,
            },
            "frozen_public": {
                "path": frozen_public.as_posix(),
                "sha256": _sha256_file(frozen_public),
                "size_bytes": frozen_public.stat().st_size,
                "rows": len(public),
            },
            "private_predictions": {
                "path": private_predictions.as_posix(),
                "sha256": _sha256_file(private_predictions),
                "size_bytes": private_predictions.stat().st_size,
                "rows": len(private),
            },
        },
        "retained_public_count": len(retained_ids),
        "updated_private_count": len(updated_ids),
        "retained_public_ids": retained_ids,
        "updated_private_ids": updated_ids,
        "public_private_disjoint": True,
        "official_order_preserved": True,
        "labels_used": False,
    }
    _atomic_json(manifest_path, manifest)
    return manifest


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-submission", type=Path, required=True)
    parser.add_argument("--frozen-public", type=Path, required=True)
    parser.add_argument("--private-predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "final_kaggle_submission.csv")
    parser.add_argument("--manifest", type=Path, default=None)
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    manifest = merge_predictions(
        sample_submission=args.sample_submission,
        frozen_public=args.frozen_public,
        private_predictions=args.private_predictions,
        output=args.output,
        manifest_path=args.manifest,
    )
    print(f"submission={manifest['output']['path']}")
    print(f"submission_sha256={manifest['output']['sha256']}")
    print(f"retained_public_count={manifest['retained_public_count']}")
    print(f"updated_private_count={manifest['updated_private_count']}")


if __name__ == "__main__":
    main()
