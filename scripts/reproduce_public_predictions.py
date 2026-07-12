#!/usr/bin/env python
"""Run the packaged predictor on a flat public cohort and compare frozen scores."""

from __future__ import annotations

import argparse
import csv
import importlib
import inspect
import json
import math
import os
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
SUPPORTED_EXTENSIONS = {".jpeg", ".jpg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


class PublicReproductionError(RuntimeError):
    """Raised when public prediction generation or parity comparison fails."""


def discover_images(image_dir: Path) -> list[Path]:
    image_dir = Path(image_dir)
    if not image_dir.is_dir():
        raise PublicReproductionError(f"Public image directory does not exist: {image_dir}")
    paths = sorted(
        (path for path in image_dir.iterdir() if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS),
        key=lambda path: (path.stem, path.name),
    )
    if not paths:
        raise PublicReproductionError(f"No supported images found directly under {image_dir}")
    stems = [path.stem for path in paths]
    duplicates = sorted(stem for stem, count in Counter(stems).items() if count > 1)
    if duplicates:
        raise PublicReproductionError(f"Duplicate image stems: {duplicates[:10]}")
    return paths


def load_predictor() -> Callable[..., Mapping[str, float]]:
    import sys

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    try:
        module = importlib.import_module("prepare_submission")
    except ImportError as exc:
        raise PublicReproductionError(f"Cannot import prepare_submission from {REPO_ROOT}") from exc
    predictor = getattr(module, "predict_labels", None)
    if not callable(predictor):
        raise PublicReproductionError("prepare_submission.predict_labels is not callable")
    return predictor


def invoke_predictor(
    predictor: Callable[..., Mapping[str, float]],
    image_paths: list[Path],
    *,
    batch_size: int | None,
    device: str | None,
    assets_dir: Path | None,
) -> dict[str, float]:
    signature = inspect.signature(predictor)
    optional = {"batch_size": batch_size, "device": device, "assets_dir": assets_dir}
    kwargs = {name: value for name, value in optional.items() if value is not None and name in signature.parameters}
    result = predictor(image_paths, **kwargs)
    if not isinstance(result, Mapping):
        raise PublicReproductionError("predict_labels must return a mapping of id to score")
    expected = {path.stem for path in image_paths}
    actual = {str(key) for key in result}
    if actual != expected:
        raise PublicReproductionError(
            f"predict_labels ID mismatch: missing={sorted(expected - actual)[:10]}, extra={sorted(actual - expected)[:10]}"
        )
    predictions: dict[str, float] = {}
    for key, value in result.items():
        score = float(value)
        if not math.isfinite(score) or not 0.0 <= score <= 1.0:
            raise PublicReproductionError(f"Invalid score for {key!r}: {value!r}")
        predictions[str(key)] = score
    return predictions


def write_predictions_atomic(path: Path, predictions: Mapping[str, float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(file_descriptor, "w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(["id", "label"])
            for image_id in sorted(predictions):
                writer.writerow([image_id, format(float(predictions[image_id]), ".17g")])
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _read_score_file(path: Path) -> dict[str, float]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or "id" not in reader.fieldnames:
            raise PublicReproductionError(f"Reference file lacks id: {path}")
        score_column = "score" if "score" in reader.fieldnames else "label" if "label" in reader.fieldnames else None
        if score_column is None:
            raise PublicReproductionError(f"Reference file lacks score or label: {path}")
        result: dict[str, float] = {}
        for line_number, row in enumerate(reader, start=2):
            image_id = str(row["id"])
            if image_id in result:
                raise PublicReproductionError(f"Duplicate reference ID {image_id!r} at line {line_number}")
            try:
                score = float(row[score_column])
            except (TypeError, ValueError) as exc:
                raise PublicReproductionError(f"Invalid reference score at line {line_number}") from exc
            if not math.isfinite(score):
                raise PublicReproductionError(f"Non-finite reference score at line {line_number}")
            result[image_id] = score
    if not result:
        raise PublicReproductionError(f"Reference file is empty: {path}")
    return result


def _rank_average(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        ranks[order[start:end]] = (start + end - 1) / 2.0
        start = end
    return ranks


def _correlation(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) <= 1 or float(np.std(a)) == 0.0 or float(np.std(b)) == 0.0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def compare_predictions(generated: Mapping[str, float], reference: Mapping[str, float]) -> dict[str, Any]:
    generated_ids = set(generated)
    reference_ids = set(reference)
    missing = sorted(reference_ids - generated_ids)
    extra = sorted(generated_ids - reference_ids)
    common = sorted(generated_ids & reference_ids)
    if not common:
        raise PublicReproductionError("Generated and reference predictions have no common IDs")
    generated_values = np.asarray([generated[image_id] for image_id in common], dtype=np.float64)
    reference_values = np.asarray([reference[image_id] for image_id in common], dtype=np.float64)
    absolute = np.abs(generated_values - reference_values)
    generated_rank = _rank_average(generated_values)
    reference_rank = _rank_average(reference_values)
    return {
        "compared_ids": len(common),
        "missing_ids": missing,
        "extra_ids": extra,
        "max_absolute_difference": float(np.max(absolute)),
        "mean_absolute_difference": float(np.mean(absolute)),
        "p50_absolute_difference": float(np.quantile(absolute, 0.50)),
        "p95_absolute_difference": float(np.quantile(absolute, 0.95)),
        "p99_absolute_difference": float(np.quantile(absolute, 0.99)),
        "pearson": _correlation(generated_values, reference_values),
        "spearman": _correlation(generated_rank, reference_rank),
        "rank_equality": bool(np.array_equal(generated_rank, reference_rank)),
        "differing_rows_above_1e_6": int(np.count_nonzero(absolute > 1e-6)),
        "differing_rows_above_1e_5": int(np.count_nonzero(absolute > 1e-5)),
        "parity_at_1e_6": bool(not missing and not extra and float(np.max(absolute)) <= 1e-6),
    }


def reproduce_public(
    *,
    image_dir: Path,
    output: Path,
    reference: Path | None = None,
    report: Path | None = None,
    batch_size: int | None = None,
    device: str | None = None,
    assets_dir: Path | None = None,
    predictor: Callable[..., Mapping[str, float]] | None = None,
) -> dict[str, Any]:
    image_paths = discover_images(image_dir)
    active_predictor = predictor or load_predictor()
    predictions = invoke_predictor(
        active_predictor,
        image_paths,
        batch_size=batch_size,
        device=device,
        assets_dir=assets_dir,
    )
    write_predictions_atomic(Path(output), predictions)
    summary: dict[str, Any] = {
        "images": str(Path(image_dir).resolve()),
        "output": str(Path(output).resolve()),
        "rows": len(predictions),
        "deterministic_order": True,
    }
    if reference is not None:
        summary["reference"] = str(Path(reference).resolve())
        summary["parity"] = compare_predictions(predictions, _read_score_file(reference))
    if report is not None:
        report_path = Path(report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        file_descriptor, temporary_name = tempfile.mkstemp(prefix=f".{report_path.name}.", suffix=".tmp", dir=report_path.parent)
        temporary_path = Path(temporary_name)
        try:
            with os.fdopen(file_descriptor, "w", encoding="utf-8", newline="\n") as handle:
                json.dump(summary, handle, indent=2, sort_keys=True, allow_nan=False)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_path, report_path)
        finally:
            temporary_path.unlink(missing_ok=True)
    return summary


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path, default=None)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--device", choices=["cpu", "cuda"], default=None)
    parser.add_argument("--assets-dir", type=Path, default=None)
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    summary = reproduce_public(
        image_dir=args.images,
        output=args.output,
        reference=args.reference,
        report=args.report,
        batch_size=args.batch_size,
        device=args.device,
        assets_dir=args.assets_dir,
    )
    print(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
