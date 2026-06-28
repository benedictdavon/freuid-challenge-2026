from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from freuid.data.splits import (
    SplitIndices,
    build_duplicate_safe_groups,
    country_holdout,
    group_kfold_by_type,
    leave_one_type_out,
    parse_country,
    parse_subtype,
    pseudo_private_two_type_holdout,
    random_stratified_split,
    subtype_holdout,
)


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_")


def prepare_metadata(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path).reset_index(drop=True)
    required = {"id", "image_path", "label", "is_digital", "type"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")
    df["row_index"] = np.arange(len(df), dtype=int)
    df["country"] = df["type"].map(parse_country)
    df["subtype"] = df["type"].map(parse_subtype)
    df["is_digital_normalized"] = df["is_digital"].astype(str).str.lower().map({"true": True, "false": False})
    return df


def split_record(df: pd.DataFrame, split: SplitIndices, split_family: str, fold_id: int) -> dict[str, Any]:
    train = df.iloc[split.train_idx]
    valid = df.iloc[split.valid_idx]
    valid_labels = set(valid["label"].astype(int).unique().tolist())
    train_labels = set(train["label"].astype(int).unique().tolist())
    return {
        "split_family": split_family,
        "split_name": split.name,
        "fold_id": fold_id,
        "train_rows": int(len(train)),
        "valid_rows": int(len(valid)),
        "train_positive_rate": float(train["label"].mean()) if len(train) else np.nan,
        "valid_positive_rate": float(valid["label"].mean()) if len(valid) else np.nan,
        "valid_type_values": "|".join(sorted(map(str, valid["type"].unique().tolist()))),
        "valid_countries": "|".join(sorted(map(str, valid["country"].unique().tolist()))),
        "valid_subtypes": "|".join(sorted(map(str, valid["subtype"].unique().tolist()))),
        "valid_is_digital_counts": ";".join(
            f"{key}:{value}" for key, value in valid["is_digital_normalized"].value_counts(dropna=False).sort_index().items()
        ),
        "train_has_both_labels": train_labels == {0, 1},
        "valid_has_both_labels": valid_labels == {0, 1},
        "usable_for_freuid_metric": train_labels == {0, 1} and valid_labels == {0, 1},
        "notes": split.metadata,
    }


def assignment_frame(df: pd.DataFrame, split: SplitIndices, split_family: str, fold_id: int) -> pd.DataFrame:
    rows = []
    for role, indices in [("train", split.train_idx), ("valid", split.valid_idx)]:
        part = df.iloc[indices][["row_index", "id", "label", "type", "country", "subtype", "is_digital_normalized"]].copy()
        part.insert(0, "role", role)
        part.insert(0, "fold_id", fold_id)
        part.insert(0, "split_name", split.name)
        part.insert(0, "split_family", split_family)
        rows.append(part)
    return pd.concat(rows, ignore_index=True)


def add_balance_rows(df: pd.DataFrame, split: SplitIndices, split_family: str, fold_id: int) -> tuple[list[dict], list[dict], list[dict]]:
    label_rows: list[dict] = []
    type_rows: list[dict] = []
    digital_rows: list[dict] = []
    for role, indices in [("train", split.train_idx), ("valid", split.valid_idx)]:
        part = df.iloc[indices]
        for label, count in part["label"].value_counts().sort_index().items():
            label_rows.append({"split_family": split_family, "fold_id": fold_id, "role": role, "label": int(label), "rows": int(count)})
        for type_value, group in part.groupby("type"):
            type_rows.append(
                {
                    "split_family": split_family,
                    "fold_id": fold_id,
                    "role": role,
                    "type": type_value,
                    "rows": len(group),
                    "positive_rate": float(group["label"].mean()),
                }
            )
        for value, count in part["is_digital_normalized"].value_counts(dropna=False).sort_index().items():
            digital_rows.append(
                {"split_family": split_family, "fold_id": fold_id, "role": role, "is_digital": value, "rows": int(count)}
            )
    return label_rows, type_rows, digital_rows


def write_summary_md(summary_df: pd.DataFrame, output_path: Path) -> None:
    usable = int(summary_df["usable_for_freuid_metric"].sum())
    total = len(summary_df)
    lines = [
        "# Split Summary",
        "",
        f"Wrote deterministic validation splits: {total}",
        f"Usable for FREUID metric computation: {usable}/{total}",
        "",
        "There are only 5 train `type` values, so GroupKFold by exact type is effectively one held-out type per fold.",
        "`is_digital=False` has only 20 rows and is reported as a fragile diagnostic, not used as a primary split.",
        "",
        "## Splits",
    ]
    for _, row in summary_df.iterrows():
        lines.append(
            f"- {row['split_family']} fold {row['fold_id']}: valid_rows={row['valid_rows']}, "
            f"valid_positive_rate={row['valid_positive_rate']:.6f}, usable={row['usable_for_freuid_metric']}, "
            f"valid_types={row['valid_type_values']}"
        )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate deterministic FREUID validation splits.")
    parser.add_argument("--train-csv", default="data/train_labels.csv")
    parser.add_argument("--output-dir", default="outputs/splits")
    parser.add_argument("--reports-dir", default="reports")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = prepare_metadata(Path(args.train_csv))
    output_dir = Path(args.output_dir)
    reports_dir = Path(args.reports_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    all_splits: list[tuple[str, int, SplitIndices]] = []
    all_splits.append(("random_stratified_smoke", 0, random_stratified_split(df, valid_size=0.2, seed=args.seed)))

    for fold_id, split in enumerate(group_kfold_by_type(df, n_splits=df["type"].nunique())):
        all_splits.append(("type_group_kfold", fold_id, split))

    for fold_id, split in enumerate(leave_one_type_out(df, min_count=20, require_both_labels=True)):
        all_splits.append(("leave_one_type_out", fold_id, split))

    for fold_id, split in enumerate(pseudo_private_two_type_holdout(df, min_count=20, max_splits=10, seed=args.seed)):
        all_splits.append(("pseudo_private_two_type_holdout", fold_id, split))

    for fold_id, country in enumerate(sorted(df["country"].unique())):
        all_splits.append(("country_holdout", fold_id, country_holdout(df, country=country)))

    for fold_id, subtype in enumerate(sorted(df["subtype"].unique())):
        all_splits.append(("subtype_holdout", fold_id, subtype_holdout(df, subtype=subtype)))

    duplicate_groups = build_duplicate_safe_groups(df, primary_group_col="type", duplicate_group_cols=[])
    pd.DataFrame({"row_index": df["row_index"], "id": df["id"], "duplicate_safe_group": duplicate_groups}).to_csv(
        output_dir / "duplicate_safe_groups.csv", index=False
    )

    summary_rows: list[dict] = []
    label_rows: list[dict] = []
    type_rows: list[dict] = []
    digital_rows: list[dict] = []
    manifest_rows: list[dict] = []

    for split_family, fold_id, split in all_splits:
        file_name = f"{safe_name(split_family)}_fold{fold_id}.csv"
        assignment = assignment_frame(df, split, split_family, fold_id)
        assignment.to_csv(output_dir / file_name, index=False)
        manifest_rows.append({"split_family": split_family, "fold_id": fold_id, "file": str(output_dir / file_name)})
        summary_rows.append(split_record(df, split, split_family, fold_id))
        labels, types, digital = add_balance_rows(df, split, split_family, fold_id)
        label_rows.extend(labels)
        type_rows.extend(types)
        digital_rows.extend(digital)

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(reports_dir / "split_summary.csv", index=False)
    pd.DataFrame(label_rows).to_csv(reports_dir / "split_label_balance.csv", index=False)
    pd.DataFrame(type_rows).to_csv(reports_dir / "split_type_balance.csv", index=False)
    pd.DataFrame(digital_rows).to_csv(reports_dir / "split_is_digital_balance.csv", index=False)
    pd.DataFrame(manifest_rows).to_csv(output_dir / "manifest.csv", index=False)
    write_summary_md(summary_df, reports_dir / "split_summary.md")

    print(f"wrote {reports_dir / 'split_summary.md'}")
    print(f"wrote {reports_dir / 'split_summary.csv'}")
    print(f"wrote {reports_dir / 'split_label_balance.csv'}")
    print(f"wrote {reports_dir / 'split_type_balance.csv'}")
    print(f"wrote {reports_dir / 'split_is_digital_balance.csv'}")
    print(f"wrote split assignment files under {output_dir}")
    print(f"total_splits={len(summary_df)}")
    print(f"usable_for_freuid={int(summary_df['usable_for_freuid_metric'].sum())}")


if __name__ == "__main__":
    main()

