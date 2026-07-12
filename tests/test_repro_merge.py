from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from scripts.merge_private_predictions import MergeValidationError, merge_predictions


def _csv(path: Path, header: list[str], rows: list[list[str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def _valid_sources(tmp_path: Path) -> tuple[Path, Path, Path]:
    sample = tmp_path / "sample.csv"
    public = tmp_path / "public.csv"
    private = tmp_path / "private.csv"
    _csv(sample, ["id", "label"], [["c", "777"], ["a", "888"], ["b", "999"]])
    _csv(
        public,
        ["id", "score", "diagnostic"],
        [["a", "0.12345678901234567", "x"], ["c", "0.2", "y"]],
    )
    _csv(private, ["id", "label"], [["b", "0.3"]])
    return sample, public, private


def test_merge_preserves_sample_order_and_public_score_text_exactly(tmp_path: Path) -> None:
    sample, public, private = _valid_sources(tmp_path)
    output = tmp_path / "final.csv"
    manifest_path = tmp_path / "manifest.json"

    manifest = merge_predictions(
        sample_submission=sample,
        frozen_public=public,
        private_predictions=private,
        output=output,
        manifest_path=manifest_path,
    )

    assert output.read_text(encoding="utf-8").splitlines() == [
        "id,label",
        "c,0.2",
        "a,0.12345678901234567",
        "b,0.3",
    ]
    assert manifest["retained_public_ids"] == ["c", "a"]
    assert manifest["updated_private_ids"] == ["b"]
    assert manifest["labels_used"] is False
    loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert loaded["output"]["sha256"] == manifest["output"]["sha256"]
    assert all(len(source["sha256"]) == 64 for source in loaded["sources"].values())


def test_merge_rejects_public_private_overlap_without_touching_output(tmp_path: Path) -> None:
    sample, public, private = _valid_sources(tmp_path)
    _csv(private, ["id", "label"], [["a", "0.3"], ["b", "0.4"]])
    output = tmp_path / "final.csv"
    output.write_text("sentinel\n", encoding="utf-8")
    with pytest.raises(MergeValidationError, match="not disjoint"):
        merge_predictions(
            sample_submission=sample,
            frozen_public=public,
            private_predictions=private,
            output=output,
        )
    assert output.read_text(encoding="utf-8") == "sentinel\n"


@pytest.mark.parametrize(
    ("public_rows", "private_rows", "message"),
    [
        ([["a", "0.1"], ["c", "0.2"]], [], "empty"),
        ([["a", "0.1"]], [["b", "0.2"]], "missing"),
        ([["a", "0.1"], ["c", "0.2"]], [["unexpected", "0.3"]], "unexpected"),
        ([["a", "nan"], ["c", "0.2"]], [["b", "0.3"]], "non-finite"),
        ([["a", "-0.1"], ["c", "0.2"]], [["b", "0.3"]], "outside"),
    ],
)
def test_merge_rejects_invalid_populations_and_scores(
    tmp_path: Path,
    public_rows: list[list[str]],
    private_rows: list[list[str]],
    message: str,
) -> None:
    sample, public, private = _valid_sources(tmp_path)
    _csv(public, ["id", "score"], public_rows)
    _csv(private, ["id", "label"], private_rows)
    with pytest.raises(MergeValidationError, match=message):
        merge_predictions(
            sample_submission=sample,
            frozen_public=public,
            private_predictions=private,
            output=tmp_path / "final.csv",
        )


def test_merge_rejects_duplicate_prediction_ids(tmp_path: Path) -> None:
    sample, public, private = _valid_sources(tmp_path)
    _csv(public, ["id", "score"], [["a", "0.1"], ["a", "0.2"], ["c", "0.3"]])
    with pytest.raises(MergeValidationError, match="duplicate"):
        merge_predictions(
            sample_submission=sample,
            frozen_public=public,
            private_predictions=private,
            output=tmp_path / "final.csv",
        )
