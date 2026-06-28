from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from freuid.data.splits import parse_country, parse_subtype


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def load_config(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    with path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


def read_csv_if_exists(path: Path | None) -> pd.DataFrame | None:
    if path is None or not path.exists():
        return None
    return pd.read_csv(path)


def list_image_files(root: Path) -> list[Path]:
    if not root.exists():
        return []
    return sorted(path for path in root.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)


def normalize_bool_series(series: pd.Series) -> pd.Series:
    mapping = {
        "true": True,
        "false": False,
        "1": True,
        "0": False,
        "yes": True,
        "no": False,
        "y": True,
        "n": False,
    }
    return series.map(lambda value: mapping.get(str(value).strip().lower(), np.nan) if not pd.isna(value) else np.nan)


def validate_schema(df: pd.DataFrame | None, required: list[str], optional: list[str]) -> dict[str, Any]:
    if df is None:
        return {"present": False, "required": required, "missing_required": required, "optional_present": []}
    columns = list(df.columns)
    return {
        "present": True,
        "rows": int(len(df)),
        "columns": columns,
        "required": required,
        "missing_required": [col for col in required if col not in columns],
        "optional_present": [col for col in optional if col in columns],
    }


def resolve_image_path(data_root: Path, image_root: Path | None, value: str) -> Path:
    raw_path = Path(value)
    if raw_path.is_absolute():
        return raw_path
    candidates = [data_root / raw_path]
    if image_root is not None:
        candidates.extend([image_root / raw_path, image_root / raw_path.name])
    if raw_path.parts:
        # Some Kaggle extracts produce data/train/train/<file> while CSV paths
        # remain train/<file>. Recognize that layout without rewriting metadata.
        candidates.append(data_root / raw_path.parts[0] / raw_path)
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def build_test_metadata(
    sample_df: pd.DataFrame | None,
    test_df: pd.DataFrame | None,
    public_test_dir: Path,
) -> pd.DataFrame | None:
    if test_df is not None:
        return test_df.copy()
    if sample_df is None or "id" not in sample_df.columns:
        return None
    inferred = sample_df[["id"]].copy()
    inferred["image_path"] = inferred["id"].astype(str).map(lambda value: f"{public_test_dir.name}/{value}.jpeg")
    return inferred


def add_type_fields(train_df: pd.DataFrame | None) -> pd.DataFrame | None:
    if train_df is None:
        return None
    df = train_df.copy()
    if "type" in df.columns:
        df["country"] = df["type"].map(parse_country)
        df["subtype"] = df["type"].map(parse_subtype)
    if "is_digital" in df.columns:
        df["is_digital_normalized"] = normalize_bool_series(df["is_digital"])
    return df


def duplicate_summary(df: pd.DataFrame | None, columns: list[str]) -> dict[str, Any]:
    if df is None:
        return {}
    out: dict[str, Any] = {}
    for column in columns:
        if column not in df.columns:
            continue
        duplicated = df[column].duplicated(keep=False)
        out[column] = {
            "duplicate_rows": int(duplicated.sum()),
            "duplicate_values": int(df.loc[duplicated, column].nunique()),
            "examples": [str(value) for value in df.loc[duplicated, column].drop_duplicates().head(20).tolist()],
        }
    return out


def referenced_paths(df: pd.DataFrame | None, data_root: Path, image_root: Path | None) -> set[Path]:
    if df is None or "image_path" not in df.columns:
        return set()
    return {resolve_image_path(data_root, image_root, str(value)).resolve() for value in df["image_path"].astype(str)}


def image_hash(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_image_table(
    df: pd.DataFrame | None,
    *,
    split: str,
    data_root: Path,
    image_root: Path | None,
    hash_existing: bool,
    compute_brightness: bool,
) -> pd.DataFrame:
    base_columns = [
        "split",
        "id",
        "image_path",
        "resolved_path",
        "file_exists",
        "opens_successfully",
        "width",
        "height",
        "aspect_ratio",
        "megapixels",
        "color_mode",
        "n_channels",
        "is_jpeg",
        "file_size_bytes",
        "brightness_mean",
        "brightness_std",
        "file_hash",
        "error",
    ]
    if df is None or "image_path" not in df.columns:
        return pd.DataFrame(columns=base_columns)

    try:
        from PIL import Image
    except ImportError:
        rows = []
        for _, row in df.iterrows():
            rows.append(
                {
                    "split": split,
                    "id": row.get("id"),
                    "image_path": row.get("image_path"),
                    "resolved_path": "",
                    "file_exists": False,
                    "opens_successfully": False,
                    "error": "Pillow is not installed.",
                }
            )
        return pd.DataFrame(rows, columns=base_columns)

    rows: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        image_path_value = str(row["image_path"])
        resolved = resolve_image_path(data_root, image_root, image_path_value)
        record: dict[str, Any] = {
            "split": split,
            "id": row.get("id"),
            "image_path": image_path_value,
            "resolved_path": str(resolved),
            "file_exists": resolved.exists(),
            "opens_successfully": False,
            "width": np.nan,
            "height": np.nan,
            "aspect_ratio": np.nan,
            "megapixels": np.nan,
            "color_mode": "",
            "n_channels": np.nan,
            "is_jpeg": False,
            "file_size_bytes": resolved.stat().st_size if resolved.exists() else np.nan,
            "brightness_mean": np.nan,
            "brightness_std": np.nan,
            "file_hash": "",
            "error": "",
        }
        if not resolved.exists():
            record["error"] = "missing_file"
            rows.append(record)
            continue
        try:
            with Image.open(resolved) as image:
                record["opens_successfully"] = True
                record["width"], record["height"] = image.size
                record["aspect_ratio"] = float(image.width / image.height) if image.height else np.nan
                record["megapixels"] = float((image.width * image.height) / 1_000_000)
                record["color_mode"] = image.mode
                record["n_channels"] = len(image.getbands())
                record["is_jpeg"] = image.format == "JPEG"
                if compute_brightness:
                    grayscale = image.convert("L").resize((64, 64))
                    gray_array = np.asarray(grayscale, dtype=np.float32)
                    record["brightness_mean"] = float(gray_array.mean())
                    record["brightness_std"] = float(gray_array.std())
            if hash_existing:
                record["file_hash"] = image_hash(resolved)
        except Exception as exc:  # noqa: BLConvNeXt-Tiny 384 baseline - report corrupt/unreadable images without stopping audit
            record["error"] = f"open_error:{type(exc).__name__}"
        rows.append(record)
    return pd.DataFrame(rows, columns=base_columns)


def summarize_numeric_by_split(image_stats: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for split, group in image_stats.groupby("split", dropna=False):
        row: dict[str, Any] = {"split": split, "rows": len(group)}
        row["file_exists"] = int(group["file_exists"].sum())
        row["opens_successfully"] = int(group["opens_successfully"].sum())
        for column in ["width", "height", "aspect_ratio", "megapixels", "file_size_bytes", "brightness_mean", "brightness_std"]:
            valid = pd.to_numeric(group[column], errors="coerce").dropna()
            row[f"{column}_mean"] = float(valid.mean()) if len(valid) else np.nan
            row[f"{column}_p50"] = float(valid.median()) if len(valid) else np.nan
            row[f"{column}_min"] = float(valid.min()) if len(valid) else np.nan
            row[f"{column}_max"] = float(valid.max()) if len(valid) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def counts_for_labels(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    table = (
        df.groupby(group_col, dropna=False)["label"]
        .agg(rows="count", positive_count="sum", positive_rate="mean")
        .reset_index()
        .sort_values(["rows", group_col], ascending=[False, True])
    )
    return table


def make_metadata_artifacts(train_df: pd.DataFrame, reports_dir: Path) -> dict[str, Any]:
    reports_dir.mkdir(parents=True, exist_ok=True)
    label_counts = train_df["label"].value_counts().sort_index()
    type_counts = counts_for_labels(train_df, "type")
    if "country" in train_df.columns:
        type_counts["country"] = type_counts["type"].map(parse_country)
        type_counts["subtype"] = type_counts["type"].map(parse_subtype)
    type_counts.to_csv(reports_dir / "type_distribution.csv", index=False)
    type_counts.to_csv(reports_dir / "label_by_type.csv", index=False)
    counts_for_labels(train_df, "country").to_csv(reports_dir / "label_by_country.csv", index=False)
    counts_for_labels(train_df, "subtype").to_csv(reports_dir / "label_by_subtype.csv", index=False)
    counts_for_labels(train_df, "is_digital_normalized").to_csv(reports_dir / "label_by_is_digital.csv", index=False)

    type_label_cardinality = train_df.groupby("type")["label"].nunique()
    rare_counts = {f"types_under_{threshold}": int((train_df["type"].value_counts() < threshold).sum()) for threshold in [20, 50, 100, 500]}

    return {
        "label_counts": {str(k): int(v) for k, v in label_counts.items()},
        "positive_rate": float(train_df["label"].mean()),
        "type_count": int(train_df["type"].nunique()),
        "types_with_both_labels": int((type_label_cardinality == 2).sum()),
        "single_class_types": int((type_label_cardinality == 1).sum()),
        **rare_counts,
    }


def write_eda_summary(summary: dict[str, Any], reports_dir: Path) -> None:
    rows: list[dict[str, Any]] = []

    def add(section: str, metric: str, value: Any, note: str = "") -> None:
        rows.append({"section": section, "metric": metric, "value": value, "note": note})

    for key, value in summary["counts"].items():
        add("counts", key, value)
    for key, value in summary["schema_validation"].items():
        add("schema", key, value)
    for key, value in summary["metadata_summary"].items():
        add("metadata", key, json.dumps(value) if isinstance(value, dict) else value)
    for key, value in summary["risks"].items():
        add("risks", key, value)
    pd.DataFrame(rows).to_csv(reports_dir / "eda_summary.csv", index=False)


def write_report(summary: dict[str, Any], reports_dir: Path) -> None:
    report_path = reports_dir / "data_audit.md"
    lines = [
        "# FREUID Data Audit",
        "",
        f"Created: {summary['created_at']}",
        f"Dataset root: `{summary['paths']['data_root']}`",
        "",
        "This report contains metadata and aggregate image-property summaries only.",
        "No raw images, thumbnails, crops, OCR dumps, visual grids, submissions, model training, or hidden-label inspection were produced.",
        "",
        "## Count Reconciliation",
    ]
    for key, value in summary["counts"].items():
        lines.append(f"- {key}: {value}")
    lines.extend(["", f"Count reconciliation status: **{summary['count_reconciliation_status']}**"])
    if summary["count_reconciliation_status"] == "expected_unreleased_private_test_placeholders":
        lines.extend(
            [
                "",
                "The sample submission contains IDs whose private-test images are not locally released yet.",
                "For current public-LB submissions, predict available public-test images and fill unreleased private-placeholder IDs with `0.0`.",
                "Final/private submissions require real predictions after private images are released.",
            ]
        )
    lines.extend(["", "## Schema Validation"])
    for key, value in summary["schema_validation"].items():
        lines.append(f"- {key}: {value}")
    lines.extend(["", "## Metadata Summary"])
    for key, value in summary["metadata_summary"].items():
        lines.append(f"- {key}: {value}")
    lines.extend(["", "## Missing, Corrupt, Duplicate Summary"])
    for key, value in summary["quality_summary"].items():
        lines.append(f"- {key}: {value}")
    lines.extend(["", "## Train/Test Image-Property Shift"])
    lines.append("See `reports/train_test_shift.csv`. If a split has no readable images, shift metrics are unresolved.")
    lines.extend(["", "## Duplicate and Leakage Diagnostics"])
    for risk, value in summary["risks"].items():
        lines.append(f"- {risk}: {value}")
    lines.extend(["", "## Decision", summary["decision"], "", "## Next Action", summary["next_action"]])
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit FREUID metadata and image properties without exporting raw images.")
    parser.add_argument("--config", default="configs/data_audit.yaml")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--train-csv", default=None)
    parser.add_argument("--test-csv", default=None)
    parser.add_argument("--sample-submission", default=None)
    parser.add_argument("--hash-files", action="store_true", help="Compute MD5 hashes for existing image files.")
    parser.add_argument("--compute-brightness", action="store_true", help="Decode images to compute brightness/contrast.")
    args = parser.parse_args()

    config = load_config(Path(args.config) if args.config else None)
    data_root = Path(args.data_root or config.get("data_root", "data"))
    train_csv = Path(args.train_csv or config.get("train_csv", data_root / "train_labels.csv"))
    test_csv_value = args.test_csv or config.get("test_csv")
    sample_submission = Path(args.sample_submission or config.get("sample_submission", data_root / "sample_submission.csv"))
    train_image_root = Path(config.get("train_image_root", data_root))
    public_test_dir = Path(config.get("public_test_dir", data_root / "public_test"))
    test_image_root = Path(config.get("test_image_root", data_root))
    reports_dir = Path(config.get("reports_dir", "reports"))
    summary_path = Path(config.get("summary_path", "outputs/audit/summary.json"))
    hash_files = bool(args.hash_files or config.get("hash_files", False))
    compute_brightness = bool(args.compute_brightness or config.get("compute_brightness", False))

    train_df = add_type_fields(read_csv_if_exists(train_csv))
    test_csv_df = read_csv_if_exists(Path(test_csv_value) if test_csv_value else None)
    sample_df = read_csv_if_exists(sample_submission)
    test_df = build_test_metadata(sample_df, test_csv_df, public_test_dir)

    if train_df is None:
        raise FileNotFoundError(f"Train CSV not found: {train_csv}")
    if sample_df is None:
        raise FileNotFoundError(f"Sample submission CSV not found: {sample_submission}")

    reports_dir.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    train_files = list_image_files(train_image_root / "train") if (train_image_root / "train").exists() else list_image_files(train_image_root)
    if train_image_root.name == "data":
        train_files = list_image_files(train_image_root / "train")
    test_files = list_image_files(public_test_dir)

    train_refs = referenced_paths(train_df, data_root, train_image_root)
    test_refs = referenced_paths(test_df, data_root, test_image_root)
    train_file_set = {path.resolve() for path in train_files}
    test_file_set = {path.resolve() for path in test_files}

    image_stats = pd.concat(
        [
            inspect_image_table(
                train_df,
                split="train",
                data_root=data_root,
                image_root=train_image_root,
                hash_existing=hash_files,
                compute_brightness=compute_brightness,
            ),
            inspect_image_table(
                test_df,
                split="test",
                data_root=data_root,
                image_root=test_image_root,
                hash_existing=hash_files,
                compute_brightness=compute_brightness,
            ),
        ],
        ignore_index=True,
    )
    image_stats.to_csv(reports_dir / "image_stats.csv", index=False)

    shift = summarize_numeric_by_split(image_stats)
    shift.to_csv(reports_dir / "train_test_shift.csv", index=False)

    if hash_files and "file_hash" in image_stats.columns:
        hash_dupes = image_stats[(image_stats["file_hash"] != "") & image_stats["file_hash"].duplicated(keep=False)].copy()
    else:
        hash_dupes = pd.DataFrame(columns=image_stats.columns)
    hash_dupes.to_csv(reports_dir / "near_duplicates.csv", index=False)

    metadata_summary = make_metadata_artifacts(train_df, reports_dir)

    label_valid = "label" in train_df.columns and set(train_df["label"].dropna().astype(int).unique().tolist()).issubset({0, 1})
    is_digital_values = sorted(map(str, train_df["is_digital"].dropna().unique().tolist())) if "is_digital" in train_df.columns else []
    schema_validation = {
        "train_schema": validate_schema(train_df, ["id", "image_path", "label", "is_digital", "type"], []),
        "sample_submission_schema": validate_schema(sample_df, ["id", "label"], []),
        "test_schema": validate_schema(test_csv_df, ["id", "image_path"], ["type", "is_digital"]) if test_csv_df is not None else "test.csv not present; inferred test paths from sample_submission ids",
        "label_binary": bool(label_valid),
        "is_digital_values": is_digital_values,
        "is_digital_normalized_nulls": int(train_df["is_digital_normalized"].isna().sum()) if "is_digital_normalized" in train_df.columns else None,
    }

    rows_sharing_image_files = int(train_df["image_path"].duplicated(keep=False).sum()) if "image_path" in train_df.columns else 0
    missing_train_files = int((~image_stats.loc[image_stats["split"] == "train", "file_exists"]).sum())
    missing_test_files = int((~image_stats.loc[image_stats["split"] == "test", "file_exists"]).sum())
    corrupt_train_files = int(((image_stats["split"] == "train") & image_stats["file_exists"] & ~image_stats["opens_successfully"]).sum())
    corrupt_test_files = int(((image_stats["split"] == "test") & image_stats["file_exists"] & ~image_stats["opens_successfully"]).sum())
    extra_train_files = sorted(str(path) for path in (train_file_set - train_refs))
    extra_test_files = sorted(str(path) for path in (test_file_set - test_refs))

    counts = {
        "train_image_count": len(train_files),
        "test_image_count": len(test_files),
        "train_labels_row_count": len(train_df),
        "train_labels_unique_id_count": int(train_df["id"].nunique()),
        "train_labels_unique_image_path_count": int(train_df["image_path"].nunique()),
        "sample_submission_row_count": len(sample_df),
        "sample_submission_unique_id_count": int(sample_df["id"].nunique()),
        "test_csv_exists": bool(test_csv_df is not None),
        "test_csv_row_count": int(len(test_csv_df)) if test_csv_df is not None else None,
        "missing_train_files": missing_train_files,
        "missing_test_files": missing_test_files,
        "extra_train_image_files_not_referenced": len(extra_train_files),
        "extra_test_image_files_not_referenced": len(extra_test_files),
        "duplicate_train_ids": int(train_df["id"].duplicated().sum()),
        "duplicate_train_image_paths": int(train_df["image_path"].duplicated().sum()),
        "duplicate_sample_submission_ids": int(sample_df["id"].duplicated().sum()),
        "rows_sharing_image_files": rows_sharing_image_files,
    }

    quality_summary = {
        "missing_train_files": missing_train_files,
        "missing_test_files": missing_test_files,
        "corrupt_train_files": corrupt_train_files,
        "corrupt_test_files": corrupt_test_files,
        "duplicate_file_hash_rows": int(len(hash_dupes)),
        "duplicate_train_ids": counts["duplicate_train_ids"],
        "duplicate_train_image_paths": counts["duplicate_train_image_paths"],
    }

    if counts["train_image_count"] == 0 and counts["missing_train_files"] == counts["train_labels_row_count"]:
        mismatch_status = "unresolved: train CSV exists but local train image directory is empty"
    elif counts["test_image_count"] != counts["sample_submission_row_count"] and test_csv_df is None:
        mismatch_status = "expected_unreleased_private_test_placeholders"
    elif counts["test_image_count"] != counts["sample_submission_row_count"]:
        mismatch_status = "unresolved: public_test image count does not match sample_submission row count"
    elif missing_train_files or missing_test_files:
        mismatch_status = "unresolved: referenced image files are missing"
    else:
        mismatch_status = "explained: CSV and local image counts reconcile"

    risks = {
        "fold_leakage_duplicate_paths": "No duplicate train image paths found." if counts["duplicate_train_image_paths"] == 0 else "Duplicate image paths require grouped splitting.",
        "fold_leakage_exact_hashes": "Exact duplicate hash scan not enabled." if not hash_files else f"{len(hash_dupes)} rows share duplicate hashes.",
        "train_test_similarity": "Do not infer test labels from train/test image similarity; use diagnostics only for leakage risk.",
        "count_mismatch": (
            f"{mismatch_status}; available public-test images can be predicted for current public LB, "
            "and unreleased private-test ids use 0.0 placeholders until private images are released."
            if mismatch_status == "expected_unreleased_private_test_placeholders"
            else mismatch_status
        ),
        "captured_domain_rarity": f"is_digital=False rows: {int((train_df['is_digital_normalized'] == False).sum())}",
    }

    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "paths": {
            "data_root": str(data_root),
            "train_csv": str(train_csv),
            "test_csv": str(test_csv_value) if test_csv_value else None,
            "sample_submission": str(sample_submission),
        },
        "counts": counts,
        "schema_validation": schema_validation,
        "metadata_summary": metadata_summary,
        "quality_summary": quality_summary,
        "image_decode_options": {
            "hash_files": hash_files,
            "compute_brightness": compute_brightness,
        },
        "count_reconciliation_status": mismatch_status,
        "extra_files_examples": {
            "train": extra_train_files[:20],
            "test": extra_test_files[:20],
        },
        "duplicates": {
            "train": duplicate_summary(train_df, ["id", "image_path"]),
            "sample_submission": duplicate_summary(sample_df, ["id"]),
            "test": duplicate_summary(test_df, ["id", "image_path"]) if test_df is not None else {},
        },
        "risks": risks,
        "decision": (
            "Train data and public-test data are usable; unreleased private-test IDs require dummy outputs "
            "for current public-LB submissions."
            if mismatch_status == "expected_unreleased_private_test_placeholders"
            else "Training is blocked until non-placeholder missing image files or unresolved dataset path issues are fixed."
        ),
        "next_action": (
            "Generate validation splits, validate metrics on real train metadata, and run exactly one sanity baseline "
            "to verify training/inference/submission plumbing. Replace private placeholders when private images are released."
            if mismatch_status == "expected_unreleased_private_test_placeholders"
            else "After dataset path reconciliation, rerun this audit, then generate validation splits and validate metrics on real train metadata."
        ),
    }

    write_eda_summary(summary, reports_dir)
    write_report(summary, reports_dir)
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")

    print(f"wrote {reports_dir / 'data_audit.md'}")
    print(f"wrote {reports_dir / 'eda_summary.csv'}")
    print(f"wrote {reports_dir / 'type_distribution.csv'}")
    print(f"wrote {reports_dir / 'image_stats.csv'}")
    print(f"wrote {reports_dir / 'label_by_type.csv'}")
    print(f"wrote {reports_dir / 'label_by_is_digital.csv'}")
    print(f"wrote {summary_path}")
    print(f"count_reconciliation_status={mismatch_status}")


if __name__ == "__main__":
    main()
