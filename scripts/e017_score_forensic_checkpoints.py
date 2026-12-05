#!/usr/bin/env python
"""Score E017 forensic checkpoint features.

This script is intentionally feature-only: it writes finite CSV tables with one
row per image and one prefixed feature namespace per checkpoint. Fusion and
promotion decisions are handled by scripts/e017_fusion_diagnostic.py.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from freuid.external.forensic_fusion import (
    CHECKPOINT_SPECS,
    E017_EXPERIMENT_ID,
    checkpoint_prefixes,
    dataframe_to_markdown,
    prefix_feature_row,
    unavailable_checkpoint_row,
    validate_forensic_feature_frame,
    write_csv_checked,
)
from freuid.external.sunlight_cuenet import (
    DEFAULT_CHECKPOINT_DIR,
    DEFAULT_EXTERNAL_REPO,
    SunlightCueNetScorer,
)
from freuid.pipeline import resolve_image_path


DEFAULT_OUTPUT_DIR = Path("outputs/predictions") / E017_EXPERIMENT_ID
DEFAULT_REPORT_DIR = Path("reports") / E017_EXPERIMENT_ID
DEFAULT_SPLIT_DIR = Path("outputs/splits")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["valid", "public"], default="valid")
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 4])
    parser.add_argument("--max-rows", type=int, default=None, help="Optional smoke-test row cap.")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--train-csv", type=Path, default=Path("data/train_labels.csv"))
    parser.add_argument("--split-dir", type=Path, default=DEFAULT_SPLIT_DIR)
    parser.add_argument("--test-resolution-csv", type=Path, default=Path("reports/test_id_resolution.csv"))
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--external-repo", type=Path, default=DEFAULT_EXTERNAL_REPO)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Torch device for checkpoint inference.",
    )
    parser.add_argument(
        "--continue-on-checkpoint-error",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Write unavailable feature columns instead of aborting if a checkpoint cannot load.",
    )
    return parser.parse_args()


def load_validation_rows(args: argparse.Namespace) -> pd.DataFrame:
    train = pd.read_csv(args.train_csv).reset_index().rename(columns={"index": "row_index"})
    rows: list[pd.DataFrame] = []
    for fold in args.folds:
        split_path = args.split_dir / f"leave_one_type_out_fold{fold}.csv"
        if not split_path.exists():
            raise FileNotFoundError(f"missing split file: {split_path}")
        split = pd.read_csv(split_path)
        valid = split.loc[split["role"] == "valid", ["row_index", "fold_id"]].copy()
        fold_rows = valid.merge(train, on="row_index", how="left", validate="one_to_one")
        fold_rows = fold_rows.rename(columns={"fold_id": "fold"})
        fold_rows["fold"] = fold
        rows.append(fold_rows)
    frame = pd.concat(rows, ignore_index=True)
    required = {"id", "label", "fold", "image_path"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"validation rows missing columns: {sorted(missing)}")
    if args.max_rows is not None:
        frame = frame.groupby("fold", group_keys=False).head(args.max_rows).reset_index(drop=True)
    return frame


def load_public_rows(args: argparse.Namespace) -> pd.DataFrame:
    if not args.test_resolution_csv.exists():
        raise FileNotFoundError(f"missing public test resolution file: {args.test_resolution_csv}")
    frame = pd.read_csv(args.test_resolution_csv)
    if "status" in frame.columns:
        frame = frame.loc[frame["status"].astype(str).str.startswith("available")].copy()
    required = {"id", "image_path"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"public rows missing columns: {sorted(missing)}")
    if args.max_rows is not None:
        frame = frame.head(args.max_rows).reset_index(drop=True)
    return frame.reset_index(drop=True)


def image_path_for_row(row: pd.Series, data_root: Path) -> Path:
    image_path = Path(str(row["image_path"]))
    if image_path.is_absolute():
        return image_path
    return resolve_image_path(data_root, str(row["image_path"]))


def load_scorer(
    *,
    checkpoint_dir: Path,
    checkpoint_name: str,
    device: str,
    external_repo: Path,
) -> SunlightCueNetScorer:
    checkpoint_path = checkpoint_dir / checkpoint_name
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint_path}")
    return SunlightCueNetScorer(
        checkpoint_path=checkpoint_path,
        device=device,
        external_repo=external_repo,
    )


def score_checkpoint(
    rows: pd.DataFrame,
    *,
    prefix: str,
    checkpoint_name: str,
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, dict[str, object]]:
    started = perf_counter()
    status: dict[str, object] = {
        "prefix": prefix,
        "checkpoint_name": checkpoint_name,
        "checkpoint_path": str(args.checkpoint_dir / checkpoint_name),
        "loaded": False,
        "rows": int(len(rows)),
        "image_errors": 0,
        "load_error": "",
        "elapsed_sec": 0.0,
    }
    try:
        scorer = load_scorer(
            checkpoint_dir=args.checkpoint_dir,
            checkpoint_name=checkpoint_name,
            device=args.device,
            external_repo=args.external_repo,
        )
        status["loaded"] = True
    except Exception as exc:
        if not args.continue_on_checkpoint_error:
            raise
        status["load_error"] = str(exc)
        placeholder = unavailable_checkpoint_row(prefix, checkpoint_name, str(exc), available=False)
        feature_frame = pd.DataFrame([{"id": row["id"], **placeholder} for _, row in rows.iterrows()])
        status["elapsed_sec"] = round(perf_counter() - started, 3)
        return feature_frame, status

    scored_rows: list[dict[str, object]] = []
    for index, row in rows.iterrows():
        try:
            path = image_path_for_row(row, args.data_root)
            prediction = scorer.predict_path(path)
            features = prefix_feature_row(prefix, prediction.to_score_row(), available=True)
        except Exception as exc:
            status["image_errors"] = int(status["image_errors"]) + 1
            features = unavailable_checkpoint_row(prefix, checkpoint_name, str(exc), available=True)
        scored_rows.append({"id": row["id"], **features})
        if (index + 1) % 100 == 0:
            print(f"[{prefix}] scored {index + 1}/{len(rows)} rows", flush=True)

    feature_frame = pd.DataFrame(scored_rows)
    status["elapsed_sec"] = round(perf_counter() - started, 3)
    return feature_frame, status


def merge_checkpoint_features(base_rows: pd.DataFrame, feature_tables: list[pd.DataFrame]) -> pd.DataFrame:
    keep_cols = [
        column
        for column in ["id", "label", "fold", "image_path", "type", "is_digital"]
        if column in base_rows.columns
    ]
    merged = base_rows[keep_cols].copy()
    for table in feature_tables:
        merged = merged.merge(table, on="id", how="left", validate="one_to_one")
    validate_forensic_feature_frame(merged, required_prefixes=checkpoint_prefixes())
    return merged


def write_report(
    *,
    args: argparse.Namespace,
    output_paths: list[Path],
    checkpoint_status: pd.DataFrame,
    rows: pd.DataFrame,
) -> Path:
    args.report_dir.mkdir(parents=True, exist_ok=True)
    status_path = args.report_dir / "checkpoint_status.csv"
    checkpoint_status.to_csv(status_path, index=False)
    params = {
        "experiment_id": E017_EXPERIMENT_ID,
        "split": args.split,
        "folds": args.folds,
        "max_rows": args.max_rows,
        "device": args.device,
        "checkpoint_dir": str(args.checkpoint_dir),
        "external_repo": str(args.external_repo),
        "rows": int(len(rows)),
        "outputs": [str(path) for path in output_paths],
    }
    params_path = args.report_dir / "score_params.json"
    params_path.write_text(json.dumps(params, indent=2) + "\n", encoding="utf-8")
    report_path = args.report_dir / "score_report.md"
    lines = [
        "# E017 Forensic Checkpoint Scoring",
        "",
        f"- split: `{args.split}`",
        f"- rows: `{len(rows)}`",
        f"- device: `{args.device}`",
        f"- output files: `{len(output_paths)}`",
        f"- checkpoint status: `{status_path}`",
        f"- params: `{params_path}`",
        "",
        "## Outputs",
        "",
    ]
    lines.extend(f"- `{path}`" for path in output_paths)
    lines.extend(["", "## Checkpoints", "", dataframe_to_markdown(checkpoint_status), ""])
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)

    rows = load_validation_rows(args) if args.split == "valid" else load_public_rows(args)
    feature_tables: list[pd.DataFrame] = []
    statuses: list[dict[str, object]] = []
    for checkpoint_name, prefix in CHECKPOINT_SPECS:
        print(f"Scoring {prefix}: {checkpoint_name}", flush=True)
        table, status = score_checkpoint(
            rows,
            prefix=prefix,
            checkpoint_name=checkpoint_name,
            args=args,
        )
        feature_tables.append(table)
        statuses.append(status)

    merged = merge_checkpoint_features(rows, feature_tables)
    output_paths: list[Path] = []
    if args.split == "valid":
        for fold, fold_rows in merged.groupby("fold", sort=True):
            path = args.output_dir / f"fold{int(fold)}_forensic_features.csv"
            output_paths.append(write_csv_checked(fold_rows.reset_index(drop=True), path))
    else:
        path = args.output_dir / "public_forensic_features.csv"
        output_paths.append(write_csv_checked(merged.reset_index(drop=True), path))

    checkpoint_status = pd.DataFrame(statuses)
    report_path = write_report(
        args=args,
        output_paths=output_paths,
        checkpoint_status=checkpoint_status,
        rows=rows,
    )
    print(f"Wrote {len(output_paths)} feature file(s)")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
