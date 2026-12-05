from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from freuid.external.sunlight_cuenet import (
    BASE_OUTPUT_METADATA_COLUMNS,
    DEFAULT_CHECKPOINT_DIR,
    DEFAULT_EXTERNAL_REPO,
    SUNLIGHT_FEATURE_COLUMNS,
    SunlightCueNetScorer,
)
from freuid.pipeline import resolve_image_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score one Sunlight/CueNet checkpoint on one FREUID validation fold.")
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--checkpoint-name", required=True)
    parser.add_argument("--checkpoint-type", default=None)
    parser.add_argument("--output", required=True)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--train-csv", type=Path, default=Path("data/train_labels.csv"))
    parser.add_argument("--split-dir", type=Path, default=Path("outputs/splits"))
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--external-repo", type=Path, default=DEFAULT_EXTERNAL_REPO)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--save-every", type=int, default=25)
    parser.add_argument("--progress-every", type=int, default=250)
    parser.add_argument("--runtime-guard-sample-size", type=int, default=0)
    parser.add_argument("--force", action="store_true", help="Ignore an existing output CSV and rescore from scratch.")
    return parser.parse_args()


def load_fold_rows(args: argparse.Namespace) -> pd.DataFrame:
    train = pd.read_csv(args.train_csv, dtype={"id": str}).reset_index().rename(columns={"index": "row_index"})
    split_path = args.split_dir / f"leave_one_type_out_fold{args.fold}.csv"
    if not split_path.exists():
        raise FileNotFoundError(f"Missing split file: {split_path}")
    split = pd.read_csv(split_path)
    valid = split.loc[split["role"] == "valid", ["row_index"]].copy()
    rows = valid.merge(train, on="row_index", how="left", validate="one_to_one")
    rows["fold"] = int(args.fold)
    required = {"id", "label", "fold", "image_path"}
    missing = required.difference(rows.columns)
    if missing:
        raise ValueError(f"Fold rows missing columns: {sorted(missing)}")
    return rows.reset_index(drop=True)


def output_columns() -> list[str]:
    return ["id", "label", "fold", "image_path", "sunlight_real_score", "sunlight_fraud_score", *BASE_OUTPUT_METADATA_COLUMNS, *SUNLIGHT_FEATURE_COLUMNS]


def error_row(row: pd.Series, args: argparse.Namespace, message: str) -> dict[str, Any]:
    values: dict[str, Any] = {
        "id": str(row["id"]),
        "label": int(row["label"]),
        "fold": int(args.fold),
        "image_path": str(row["image_path"]),
        "sunlight_real_score": 0.0,
        "sunlight_fraud_score": 0.0,
        "checkpoint_name": args.checkpoint_name,
        "checkpoint_type": args.checkpoint_type or "",
        "checkpoint_path": str(args.checkpoint_dir / args.checkpoint_name),
        "model_output_shape": "",
        "score_direction": "higher_sunlight_fraud_score_means_more_fraudulent",
        "runtime_ms": 0.0,
        "error_flag": True,
        "error_message": message[:500],
    }
    values.update({column: 0.0 for column in SUNLIGHT_FEATURE_COLUMNS})
    return values


def prediction_row(row: pd.Series, prediction: Any, args: argparse.Namespace) -> dict[str, Any]:
    values = {
        "id": str(row["id"]),
        "label": int(row["label"]),
        "fold": int(args.fold),
        "image_path": str(row["image_path"]),
        **prediction.to_score_row(),
    }
    if args.checkpoint_type:
        values["checkpoint_type"] = args.checkpoint_type
    return values


def existing_rows(output: Path, *, force: bool) -> pd.DataFrame:
    if force or not output.exists():
        return pd.DataFrame(columns=output_columns())
    frame = pd.read_csv(output, dtype={"id": str})
    missing = set(output_columns()).difference(frame.columns)
    if missing:
        raise ValueError(f"Existing output is missing columns and cannot be resumed: {sorted(missing)[:8]}")
    return frame[output_columns()].copy()


def write_output(rows: list[dict[str, Any]], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=output_columns()).to_csv(output, index=False)


def main() -> None:
    args = parse_args()
    output = Path(args.output)
    rows = load_fold_rows(args)
    existing = existing_rows(output, force=bool(args.force))
    completed_ids = set(existing["id"].astype(str).tolist()) if not existing.empty else set()
    scored_rows: list[dict[str, Any]] = existing.to_dict("records") if not existing.empty else []
    todo = rows.loc[~rows["id"].astype(str).isin(completed_ids)].reset_index(drop=True)
    checkpoint_path = args.checkpoint_dir / args.checkpoint_name
    print(f"fold={args.fold} rows={len(rows)} existing={len(existing)} todo={len(todo)} output={output}", flush=True)
    if todo.empty:
        write_output(scored_rows, output)
        return

    scorer = SunlightCueNetScorer(
        checkpoint_path=checkpoint_path,
        checkpoint_dir=args.checkpoint_dir,
        external_repo=args.external_repo,
        device=args.device,
    )
    if args.checkpoint_type and scorer.checkpoint_info.candidate_type != args.checkpoint_type:
        print(
            f"warning: requested checkpoint-type={args.checkpoint_type} but inferred={scorer.checkpoint_info.candidate_type}",
            flush=True,
        )

    guard_n = int(args.runtime_guard_sample_size)
    started = time.perf_counter()
    for index, row in todo.iterrows():
        try:
            path = resolve_image_path(args.data_root, str(row["image_path"]))
            prediction = scorer.predict_path(path)
            scored_rows.append(prediction_row(row, prediction, args))
        except Exception as exc:
            scored_rows.append(error_row(row, args, str(exc)))

        done = len(scored_rows)
        if args.save_every > 0 and done % int(args.save_every) == 0:
            write_output(scored_rows, output)
        if args.progress_every > 0 and (index + 1) % int(args.progress_every) == 0:
            elapsed = time.perf_counter() - started
            rate = (index + 1) / max(elapsed, 1e-9)
            remaining = (len(todo) - index - 1) / max(rate, 1e-9)
            print(
                f"scored {done}/{len(rows)} total, batch_progress={index + 1}/{len(todo)}, "
                f"rate={rate:.3f} rows/s, eta_min={remaining / 60.0:.1f}",
                flush=True,
            )
        if guard_n > 0 and (index + 1) >= guard_n:
            print(f"runtime guard stopped after {guard_n} newly scored rows", flush=True)
            break

    write_output(scored_rows, output)
    errors = sum(bool(row.get("error_flag", False)) for row in scored_rows)
    print(f"wrote={output} rows={len(scored_rows)} errors={errors}", flush=True)


if __name__ == "__main__":
    main()

