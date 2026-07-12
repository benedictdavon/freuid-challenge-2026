from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.reproduce_public_predictions import PublicReproductionError, reproduce_public


def _inputs(tmp_path: Path, ids: tuple[str, ...] = ("b", "a")) -> Path:
    directory = tmp_path / "images"
    directory.mkdir()
    for image_id in ids:
        (directory / f"{image_id}.png").write_bytes(b"synthetic fixture")
    return directory


def test_reproduction_is_sorted_byte_deterministic_and_reports_exact_parity(tmp_path: Path) -> None:
    images = _inputs(tmp_path)
    reference = tmp_path / "reference.csv"
    reference.write_text("id,score\na,0.1\nb,0.9\n", encoding="utf-8")

    def predictor(paths: list[Path], batch_size: int | None = None, device: str | None = None) -> dict[str, float]:
        assert [path.stem for path in paths] == ["a", "b"]
        assert batch_size == 7
        assert device == "cpu"
        return {"b": 0.9, "a": 0.1}

    output_one = tmp_path / "one.csv"
    output_two = tmp_path / "two.csv"
    report = tmp_path / "report.json"
    first = reproduce_public(
        image_dir=images,
        output=output_one,
        reference=reference,
        report=report,
        batch_size=7,
        device="cpu",
        predictor=predictor,
    )
    reproduce_public(image_dir=images, output=output_two, predictor=predictor, batch_size=7, device="cpu")

    assert output_one.read_bytes() == output_two.read_bytes()
    assert output_one.read_text(encoding="utf-8").splitlines() == ["id,label", "a,0.10000000000000001", "b,0.90000000000000002"]
    assert first["parity"]["max_absolute_difference"] == 0.0
    assert first["parity"]["rank_equality"] is True
    assert first["parity"]["parity_at_1e_6"] is True
    assert json.loads(report.read_text(encoding="utf-8"))["rows"] == 2


def test_single_constant_row_report_uses_null_correlations_not_nan(tmp_path: Path) -> None:
    images = _inputs(tmp_path, ids=("only",))
    reference = tmp_path / "reference.csv"
    reference.write_text("id,label\nonly,0.5\n", encoding="utf-8")
    report = tmp_path / "report.json"
    summary = reproduce_public(
        image_dir=images,
        output=tmp_path / "submission.csv",
        reference=reference,
        report=report,
        predictor=lambda _paths: {"only": 0.5},
    )
    assert summary["parity"]["pearson"] is None
    assert summary["parity"]["spearman"] is None
    assert "NaN" not in report.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "result",
    [
        {"a": 0.1},
        {"a": 0.1, "b": float("nan")},
        {"a": 0.1, "b": 1.1},
    ],
)
def test_reproduction_rejects_incomplete_or_invalid_predictor_output(
    tmp_path: Path,
    result: dict[str, float],
) -> None:
    images = _inputs(tmp_path)
    with pytest.raises(PublicReproductionError):
        reproduce_public(
            image_dir=images,
            output=tmp_path / "submission.csv",
            predictor=lambda _paths: result,
        )
