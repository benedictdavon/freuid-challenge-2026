from __future__ import annotations

import csv
from pathlib import Path

import pytest
from PIL import Image

from freuid_repro.image_io import discover_images, read_rgb_image, validate_readable_images
from freuid_repro.validation import confine_output_path
from scripts.validate_submission import (
    SubmissionValidationError,
    duplicate_values,
    validate_submission,
)


SUPPORTED_CASES = (
    ("a.JPEG", "JPEG"),
    ("b.JPG", "JPEG"),
    ("c.PNG", "PNG"),
    ("d.WEBP", "WEBP"),
    ("e.BMP", "BMP"),
    ("f.TIF", "TIFF"),
    ("g.TIFF", "TIFF"),
)


def _image(path: Path, image_format: str = "PNG") -> None:
    Image.new("RGB", (8, 6), color=(31, 63, 127)).save(path, format=image_format)


def _submission(path: Path, rows: list[tuple[str, str]], header: tuple[str, ...] = ("id", "label")) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def test_flat_discovery_supports_every_extension_case_insensitively(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    for filename, image_format in SUPPORTED_CASES:
        _image(data / filename, image_format)
    (data / "ignored.txt").write_text("ignored", encoding="utf-8")
    nested = data / "nested"
    nested.mkdir()
    _image(nested / "nested.png")

    discovered = discover_images(data)

    assert [item.id for item in discovered] == list("abcdefg")
    assert all(item.path.parent == data for item in discovered)
    validate_readable_images(discovered)


def test_flat_discovery_rejects_empty_and_duplicate_stems(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="No supported"):
        discover_images(empty)

    duplicated = tmp_path / "duplicated"
    duplicated.mkdir()
    _image(duplicated / "same.jpg", "JPEG")
    _image(duplicated / "same.png", "PNG")
    with pytest.raises(ValueError, match="Duplicate prediction ID"):
        discover_images(duplicated)


def test_corrupt_supported_image_is_rejected(tmp_path: Path) -> None:
    corrupt = tmp_path / "corrupt.PNG"
    corrupt.write_bytes(b"not an image")
    with pytest.raises(ValueError, match="unreadable or corrupt"):
        read_rgb_image(corrupt)


def test_validate_submission_exact_schema_ids_scores_and_order(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    _image(data / "b.png")
    _image(data / "a.jpg", "JPEG")
    _submission(tmp_path / "submission.csv", [("a", "0.125"), ("b", "1.0")])

    summary = validate_submission(data, tmp_path / "submission.csv")

    assert summary["rows"] == 2
    assert summary["sorted"] is True
    assert summary["score_min"] == 0.125
    assert summary["score_max"] == 1.0


@pytest.mark.parametrize(
    ("header", "rows", "message"),
    [
        (("id", "score"), [("a", "0.1")], "header"),
        (("id", "label"), [("a", "nan")], "non-finite"),
        (("id", "label"), [("a", "1.1")], "outside"),
        (("id", "label"), [("a", "0.1"), ("a", "0.2")], "duplicate"),
        (("id", "label"), [("extra", "0.1")], "missing"),
    ],
)
def test_validate_submission_rejects_contract_violations(
    tmp_path: Path,
    header: tuple[str, ...],
    rows: list[tuple[str, str]],
    message: str,
) -> None:
    data = tmp_path / "data"
    data.mkdir()
    _image(data / "a.png")
    path = tmp_path / "submission.csv"
    _submission(path, rows, header=header)
    with pytest.raises(SubmissionValidationError, match=message):
        validate_submission(data, path)


def test_validate_submission_rejects_unsorted_rows(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    _image(data / "a.png")
    _image(data / "b.png")
    path = tmp_path / "submission.csv"
    _submission(path, [("b", "0.2"), ("a", "0.1")])
    with pytest.raises(SubmissionValidationError, match="sorted"):
        validate_submission(data, path)
    assert validate_submission(data, path, require_sorted=False)["rows"] == 2


def test_duplicate_detection_is_linear_safe_for_private_scale() -> None:
    values = [f"id_{index:06d}" for index in range(100_000)]
    values.append("id_099999")
    assert duplicate_values(values) == ["id_099999"]


def test_container_output_is_confined_to_submissions() -> None:
    assert confine_output_path(
        "/submissions/nested/submission.csv", "/submissions"
    ) == Path("/submissions/nested/submission.csv").resolve()
    with pytest.raises(ValueError, match="outside the only writable root"):
        confine_output_path("/app/submission.csv", "/submissions")
    with pytest.raises(ValueError, match="not the root itself"):
        confine_output_path("/submissions", "/submissions")
