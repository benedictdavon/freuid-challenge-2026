#!/usr/bin/env python
"""Validate a FREUID filesystem-contract submission against a flat image set."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from typing import Iterable


REPO_ROOT = Path(__file__).resolve().parents[1]
SUPPORTED_EXTENSIONS = {".jpeg", ".jpg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


class SubmissionValidationError(ValueError):
    """Raised when input discovery or submission validation fails."""


def duplicate_values(values: Iterable[str]) -> list[str]:
    """Return duplicate values in deterministic order using linear counting."""

    return sorted(value for value, count in Counter(values).items() if count > 1)


def discover_image_ids(image_dir: Path) -> list[str]:
    image_dir = Path(image_dir)
    if not image_dir.is_dir():
        raise SubmissionValidationError(f"Image directory does not exist: {image_dir}")
    ids: list[str] = []
    for path in image_dir.iterdir():
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            ids.append(path.stem)
    if not ids:
        raise SubmissionValidationError(f"No supported image files found directly under {image_dir}")
    duplicates = duplicate_values(ids)
    if duplicates:
        raise SubmissionValidationError(f"Duplicate image filename stems: {duplicates[:10]}")
    return sorted(ids)


def _read_submission(path: Path) -> list[tuple[str, float]]:
    path = Path(path)
    if not path.is_file():
        raise SubmissionValidationError(f"Submission does not exist: {path}")
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.reader(handle)
            header = next(reader, None)
            if header != ["id", "label"]:
                raise SubmissionValidationError(f"Submission header must be exactly id,label; got {header!r}")
            rows: list[tuple[str, float]] = []
            for line_number, row in enumerate(reader, start=2):
                if len(row) != 2:
                    raise SubmissionValidationError(f"Submission row {line_number} must have exactly two fields")
                image_id = row[0]
                if not image_id:
                    raise SubmissionValidationError(f"Submission row {line_number} has an empty id")
                try:
                    score = float(row[1])
                except ValueError as exc:
                    raise SubmissionValidationError(f"Submission row {line_number} has a non-numeric label") from exc
                if not math.isfinite(score):
                    raise SubmissionValidationError(f"Submission row {line_number} has a non-finite label")
                if not 0.0 <= score <= 1.0:
                    raise SubmissionValidationError(f"Submission row {line_number} label is outside [0,1]")
                rows.append((image_id, score))
    except UnicodeError as exc:
        raise SubmissionValidationError(f"Submission is not valid UTF-8: {path}") from exc
    if not rows:
        raise SubmissionValidationError("Submission contains no prediction rows")
    return rows


def validate_submission(
    image_dir: Path,
    submission_path: Path,
    *,
    require_sorted: bool = True,
) -> dict[str, object]:
    expected_ids = discover_image_ids(image_dir)
    rows = _read_submission(submission_path)
    submitted_ids = [image_id for image_id, _score in rows]
    duplicate_ids = duplicate_values(submitted_ids)
    if duplicate_ids:
        raise SubmissionValidationError(f"Submission contains duplicate IDs: {duplicate_ids[:10]}")
    expected_set = set(expected_ids)
    submitted_set = set(submitted_ids)
    missing = sorted(expected_set - submitted_set)
    extra = sorted(submitted_set - expected_set)
    if missing:
        raise SubmissionValidationError(f"Submission is missing {len(missing)} IDs; sample={missing[:10]}")
    if extra:
        raise SubmissionValidationError(f"Submission contains {len(extra)} extra IDs; sample={extra[:10]}")
    if len(rows) != len(expected_ids):
        raise SubmissionValidationError(f"Submission row count mismatch: expected {len(expected_ids)}, got {len(rows)}")
    if require_sorted and submitted_ids != expected_ids:
        raise SubmissionValidationError("Submission rows are not deterministically sorted by ID")
    scores = [score for _image_id, score in rows]
    return {
        "images": str(Path(image_dir).resolve()),
        "submission": str(Path(submission_path).resolve()),
        "rows": len(rows),
        "score_min": min(scores),
        "score_max": max(scores),
        "sorted": submitted_ids == expected_ids,
        "supported_extensions": sorted(SUPPORTED_EXTENSIONS),
    }


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True, help="Flat directory containing organizer input images.")
    parser.add_argument("--submission", type=Path, required=True, help="CSV expected to have the exact id,label schema.")
    parser.add_argument("--allow-unsorted", action="store_true", help="Accept exact ID sets even if row order is not sorted.")
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    result = validate_submission(args.images, args.submission, require_sorted=not bool(args.allow_unsorted))
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
