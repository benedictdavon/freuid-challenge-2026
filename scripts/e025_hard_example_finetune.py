#!/usr/bin/env python
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from freuid.anomaly.patchcore_fusion import rank01
from scripts.e024c2_text_code_oof_squeeze import load_frame as load_e024c_frame


EXPERIMENT_LABEL = "E025_hard_example_e005d_finetune"
DEFAULT_BASE_CONFIG = Path("outputs/runs/E005d_effv2s_384_e002_safe_aug_lr1e4/fold0/effective_config.yaml")
DEFAULT_E005D_OOF = Path("outputs/oof/E005d_effv2s_384_e002_safe_aug_lr1e4_oof.csv")
DEFAULT_E024B_DIR = Path("outputs/predictions/E024B_generalized_patchcore_e005d_features")
DEFAULT_CHECKPOINT_TEMPLATE = (
    "outputs/checkpoints/E005d_effv2s_384_e002_safe_aug_lr1e4/"
    "E005d_effv2s_384_e002_safe_aug_lr1e4_fold{fold}_best.pt"
)
DEFAULT_OUTPUT_ROOT = Path("outputs/experiments/E025_hard_example_e005d_finetune")
DEFAULT_REPORT_DIR = Path("reports/E025_hard_example_e005d_finetune")
DEFAULT_FOLDS = (0, 1, 2, 3, 4)


def markdown_table(frame: pd.DataFrame, columns: list[str] | None = None, max_rows: int | None = None) -> str:
    if columns is not None:
        frame = frame[columns]
    if max_rows is not None:
        frame = frame.head(max_rows)
    headers = [str(col) for col in frame.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in frame.iterrows():
        values = []
        for value in row.tolist():
            if isinstance(value, float):
                values.append(f"{value:.6g}")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def fold_rank(frame: pd.DataFrame, score_col: str) -> np.ndarray:
    output = np.empty(len(frame), dtype=float)
    for _, group in frame.groupby("fold", sort=True):
        positions = frame.index.get_indexer(group.index)
        output[positions] = rank01(group[score_col].to_numpy(dtype=float))
    return output


def lr_tag(lr: float) -> str:
    base, exponent = f"{float(lr):.0e}".split("e")
    return f"lr{base}e{abs(int(exponent))}"


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        loaded = yaml.safe_load(file)
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected YAML mapping in {path}")
    return loaded


def build_mining_frame(
    *,
    folds: tuple[int, ...],
    train_csv: Path,
    e005d_oof: Path,
    e024b_dir: Path,
    low_score_rank_quantile: float,
    fraud_e024c_rank_quantile: float,
    genuine_e024c_rank_quantile: float,
    fraud_low_classifier_bonus: float,
    fraud_high_e024c_bonus: float,
    genuine_hard_negative_bonus: float,
    max_sample_weight: float,
    class_normalize_weights: bool,
) -> pd.DataFrame:
    metadata = pd.read_csv(train_csv)
    required_metadata = {"id", "label"}
    missing_metadata = required_metadata - set(metadata.columns)
    if missing_metadata:
        raise ValueError(f"Training metadata missing columns: {sorted(missing_metadata)}")
    metadata["id"] = metadata["id"].astype(str)

    e024c = load_e024c_frame(e024b_dir, folds, prefer_anchor="e017")
    e024c = e024c[["id", "fold", "label", "anchor_score", "anchor_rank", "text_code_max_fold_rank", "text_code_max_raw_component"]].copy()
    e024c["id"] = e024c["id"].astype(str)

    e005d = pd.read_csv(e005d_oof)[["id", "score", "fold", "label"]].rename(columns={"score": "e005d_oof_score"})
    e005d["id"] = e005d["id"].astype(str)
    merged = e024c.merge(
        e005d[["id", "e005d_oof_score"]],
        on="id",
        how="inner",
        validate="one_to_one",
    )
    if len(merged) != len(e024c):
        raise ValueError(f"E005d OOF merge lost rows: e024c={len(e024c)} merged={len(merged)}")
    merged["e005d_fold_rank"] = fold_rank(merged, "e005d_oof_score")

    full = metadata.merge(
        merged[
            [
                "id",
                "fold",
                "label",
                "anchor_score",
                "anchor_rank",
                "e005d_oof_score",
                "e005d_fold_rank",
                "text_code_max_fold_rank",
                "text_code_max_raw_component",
            ]
        ],
        on="id",
        how="left",
        suffixes=("", "_oof"),
        validate="one_to_one",
    )
    if full["fold"].isna().any():
        missing = full.loc[full["fold"].isna(), "id"].head(5).tolist()
        raise ValueError(f"Missing E024C/E005d OOF diagnostics for {int(full['fold'].isna().sum())} rows; sample={missing}")
    if not (full["label"].astype(int).to_numpy() == full["label_oof"].astype(int).to_numpy()).all():
        raise ValueError("OOF diagnostic labels do not match training metadata labels.")
    full = full.drop(columns=["label_oof"])

    labels = full["label"].astype(int).to_numpy()
    anchor_rank = full["anchor_rank"].to_numpy(dtype=float)
    e005d_rank = full["e005d_fold_rank"].to_numpy(dtype=float)
    e024c_rank = full["text_code_max_fold_rank"].to_numpy(dtype=float)

    fraud_low_classifier = (labels == 1) & ((anchor_rank <= low_score_rank_quantile) | (e005d_rank <= low_score_rank_quantile))
    fraud_high_e024c = (labels == 1) & (e024c_rank >= fraud_e024c_rank_quantile)
    genuine_high_e024c = (labels == 0) & (e024c_rank >= genuine_e024c_rank_quantile)

    weights = np.ones(len(full), dtype=float)
    weights += fraud_low_classifier.astype(float) * float(fraud_low_classifier_bonus)
    weights += fraud_high_e024c.astype(float) * float(fraud_high_e024c_bonus)
    weights += genuine_high_e024c.astype(float) * float(genuine_hard_negative_bonus)
    weights = np.minimum(weights, float(max_sample_weight))
    if class_normalize_weights:
        for label in sorted(set(labels.tolist())):
            mask = labels == int(label)
            label_mean = float(np.mean(weights[mask]))
            if label_mean <= 0.0 or not np.isfinite(label_mean):
                raise ValueError(f"Cannot class-normalize weights for label {label}: mean={label_mean}")
            weights[mask] = weights[mask] / label_mean

    full["e025_fraud_low_classifier"] = fraud_low_classifier.astype(int)
    full["e025_fraud_high_e024c"] = fraud_high_e024c.astype(int)
    full["e025_genuine_high_e024c"] = genuine_high_e024c.astype(int)
    full["e025_sample_weight"] = weights
    full["e025_trigger_count"] = (
        full["e025_fraud_low_classifier"] + full["e025_fraud_high_e024c"] + full["e025_genuine_high_e024c"]
    )
    return full


def split_training_summary(weighted: pd.DataFrame, config: dict[str, Any], folds: tuple[int, ...]) -> pd.DataFrame:
    split_files = config.get("split", {}).get("fold_files", {})
    rows: list[dict[str, Any]] = []
    for fold in folds:
        key = str(fold)
        if isinstance(split_files, dict):
            split_path = Path(split_files[key])
        elif isinstance(split_files, list):
            split_path = Path(split_files[int(fold)])
        else:
            raise ValueError("Base config must provide split.fold_files for E025.")
        split = pd.read_csv(split_path)
        train_rows = split.loc[split["role"] == "train", "row_index"].astype(int).to_numpy()
        valid_rows = split.loc[split["role"] == "valid", "row_index"].astype(int).to_numpy()
        train = weighted.iloc[train_rows]
        valid = weighted.iloc[valid_rows]
        rows.append(
            {
                "fold": int(fold),
                "train_rows": int(len(train)),
                "valid_rows": int(len(valid)),
                "train_fraud_rows": int(train["label"].astype(int).sum()),
                "train_genuine_rows": int((train["label"].astype(int) == 0).sum()),
                "sample_weight_mean": float(train["e025_sample_weight"].mean()),
                "sample_weight_max": float(train["e025_sample_weight"].max()),
                "fraud_low_classifier_rows": int(train["e025_fraud_low_classifier"].sum()),
                "fraud_high_e024c_rows": int(train["e025_fraud_high_e024c"].sum()),
                "genuine_high_e024c_rows": int(train["e025_genuine_high_e024c"].sum()),
                "valid_type_count": int(valid["type"].nunique()) if "type" in valid.columns else 0,
            }
        )
    return pd.DataFrame(rows)


def build_config(
    *,
    base_config: dict[str, Any],
    experiment_id: str,
    weighted_train_csv: Path,
    learning_rate: float,
    epochs: int,
    checkpoint_template: str,
) -> dict[str, Any]:
    config = copy.deepcopy(base_config)
    config["experiment"]["id"] = experiment_id
    config["experiment"]["type"] = "HARD_EXAMPLE_FINETUNE"
    config["experiment"]["description"] = "E025 E005d fine-tune with E024C-mined hard-example weighted sampling."
    config["experiment"]["purpose"] = (
        "Start from the E005d checkpoint and oversample fraud low-score misses, "
        "fraud text/code anomalies, and genuine high-E024C hard negatives."
    )
    config["data"]["train_csv"] = weighted_train_csv.as_posix()
    model_cfg = config.setdefault("model", {})
    model_cfg["pretrained"] = False
    model_cfg["allow_pretrained_download"] = False
    model_cfg["checkpoint_initialization"] = "E005d fold-wise best checkpoint via training.init_checkpoint_template"
    training = config.setdefault("training", {})
    training["enabled"] = True
    training["epochs"] = int(epochs)
    training["max_epochs"] = int(epochs)
    training["early_stopping_patience"] = 1 if int(epochs) > 1 else None
    training["loss"] = "BCEWithLogitsLoss"
    training["learning_rate"] = float(learning_rate)
    training["lr"] = float(learning_rate)
    training["min_lr"] = min(float(training.get("min_lr", 1e-6)), float(learning_rate) * 0.10)
    training["sample_weight_col"] = "e025_sample_weight"
    training["weighted_sampler_epoch_multiplier"] = 1.0
    training["init_checkpoint_template"] = checkpoint_template
    training["init_checkpoint_strict"] = True
    training["public_inference_after_training"] = False

    outputs = config.setdefault("outputs", {})
    outputs["run_dir"] = f"outputs/runs/{experiment_id}"
    outputs["checkpoints_dir"] = f"outputs/checkpoints/{experiment_id}"
    outputs["oof_predictions"] = f"outputs/oof/{experiment_id}_fold{{fold}}_oof.csv"
    outputs["combined_oof_predictions"] = f"outputs/oof/{experiment_id}_oof.csv"
    outputs["predictions_dir"] = f"outputs/predictions/{experiment_id}"
    outputs["public_predictions"] = f"outputs/predictions/{experiment_id}/public_test_predictions.csv"
    outputs["submission_path"] = f"outputs/submissions/{experiment_id}_public_stub.csv"
    outputs["log_dir"] = f"outputs/logs/{experiment_id}"
    outputs["console_log"] = f"outputs/logs/{experiment_id}/{experiment_id}_fold{{fold}}_console_log.txt"
    outputs["report_dir"] = f"reports/{experiment_id}"
    outputs["validation_report"] = f"reports/{experiment_id}/{experiment_id}_validation.md"
    return config


def write_configs(
    *,
    base_config: dict[str, Any],
    weighted_train_csv: Path,
    lrs: tuple[float, ...],
    epochs: int,
    checkpoint_template: str,
    config_dir: Path,
) -> list[Path]:
    config_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for lr in lrs:
        experiment_id = f"{EXPERIMENT_LABEL}_{lr_tag(lr)}"
        config = build_config(
            base_config=base_config,
            experiment_id=experiment_id,
            weighted_train_csv=weighted_train_csv,
            learning_rate=float(lr),
            epochs=int(epochs),
            checkpoint_template=checkpoint_template,
        )
        path = config_dir / f"{experiment_id}.yaml"
        path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        paths.append(path)
    return paths


def write_report(
    *,
    report_dir: Path,
    output_root: Path,
    weighted_train_csv: Path,
    mining_frame_csv: Path,
    config_paths: list[Path],
    weighted: pd.DataFrame,
    fold_summary: pd.DataFrame,
    params: dict[str, Any],
) -> Path:
    report_dir.mkdir(parents=True, exist_ok=True)
    summary_csv = report_dir / "hard_example_sampling_summary.csv"
    fold_csv = report_dir / "fold_training_weight_summary.csv"
    params_path = report_dir / "hard_example_sampling_params.json"
    fold_summary.to_csv(fold_csv, index=False)

    trigger_cols = ["e025_fraud_low_classifier", "e025_fraud_high_e024c", "e025_genuine_high_e024c"]
    label_summary = (
        weighted.groupby("label")
        .agg(
            rows=("id", "count"),
            weight_mean=("e025_sample_weight", "mean"),
            weight_max=("e025_sample_weight", "max"),
            fraud_low_classifier=("e025_fraud_low_classifier", "sum"),
            fraud_high_e024c=("e025_fraud_high_e024c", "sum"),
            genuine_high_e024c=("e025_genuine_high_e024c", "sum"),
        )
        .reset_index()
    )
    label_summary.to_csv(summary_csv, index=False)
    params_path.write_text(json.dumps(params, indent=2, default=str) + "\n", encoding="utf-8")

    top_weighted = weighted.sort_values(["e025_sample_weight", "e025_trigger_count", "text_code_max_fold_rank"], ascending=False)
    top_cols = [
        "id",
        "label",
        "type",
        "fold",
        "e025_sample_weight",
        "anchor_score",
        "e005d_oof_score",
        "text_code_max_fold_rank",
        *trigger_cols,
    ]
    top_cols = [col for col in top_cols if col in top_weighted.columns]

    report_path = report_dir / "E025_hard_example_e005d_finetune_setup.md"
    lines = [
        "# E025 Hard-Example E005d Fine-Tune Setup",
        "",
        "## Design",
        "",
        "- Base model: E005d EfficientNetV2-S 384 checkpoint, loaded fold-wise before fine-tuning.",
        "- Loss: BCEWithLogitsLoss only.",
        "- Sampling: weighted replacement sampler using the `e025_sample_weight` column.",
        "- Weights are normalized within each label by default, preserving the original class prior while focusing on hard rows.",
        "- Hard fraud signals: low E017/E005d OOF rank and high E024C text/code anomaly rank.",
        "- Hard negative signal: genuine rows with high E024C text/code anomaly rank.",
        "- No raw image, crop, mask, or heatmap export is generated.",
        "",
        "## Outputs",
        "",
        f"- Weighted train metadata: `{weighted_train_csv}`",
        f"- Mining diagnostics: `{mining_frame_csv}`",
        f"- Output root: `{output_root}`",
        f"- Label summary: `{summary_csv}`",
        f"- Fold summary: `{fold_csv}`",
        f"- Params: `{params_path}`",
        "",
        "## Generated Configs",
        "",
    ]
    lines.extend(f"- `{path}`" for path in config_paths)
    lines.extend(
        [
            "",
            "## Label Weight Summary",
            "",
            markdown_table(label_summary),
            "",
            "## Fold Training Weight Summary",
            "",
            markdown_table(fold_summary),
            "",
            "## Highest Weighted Rows",
            "",
            markdown_table(top_weighted[top_cols], max_rows=20),
            "",
            "## Next Gate",
            "",
            "Run a smoke train with `--max-train-batches 1 --max-valid-batches 1`, then run a single-fold bounded gate before any all-fold training.",
        ]
    )
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build E025 hard-example E005d fine-tune metadata and configs.")
    parser.add_argument("--base-config", type=Path, default=DEFAULT_BASE_CONFIG)
    parser.add_argument("--train-csv", type=Path, default=Path("data/train_labels.csv"))
    parser.add_argument("--e005d-oof", type=Path, default=DEFAULT_E005D_OOF)
    parser.add_argument("--e024b-dir", type=Path, default=DEFAULT_E024B_DIR)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--config-dir", type=Path, default=Path("configs"))
    parser.add_argument("--folds", type=int, nargs="+", default=list(DEFAULT_FOLDS))
    parser.add_argument("--lrs", type=float, nargs="+", default=[2e-5, 5e-5])
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--checkpoint-template", default=DEFAULT_CHECKPOINT_TEMPLATE)
    parser.add_argument("--low-score-rank-quantile", type=float, default=0.25)
    parser.add_argument("--fraud-e024c-rank-quantile", type=float, default=0.75)
    parser.add_argument("--genuine-e024c-rank-quantile", type=float, default=0.95)
    parser.add_argument("--fraud-low-classifier-bonus", type=float, default=2.0)
    parser.add_argument("--fraud-high-e024c-bonus", type=float, default=1.5)
    parser.add_argument("--genuine-hard-negative-bonus", type=float, default=1.0)
    parser.add_argument("--max-sample-weight", type=float, default=4.0)
    parser.add_argument("--class-normalize-weights", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    folds = tuple(int(fold) for fold in args.folds)
    base_config = load_yaml(args.base_config)
    params = vars(args).copy()
    params["folds"] = list(folds)

    weighted = build_mining_frame(
        folds=folds,
        train_csv=args.train_csv,
        e005d_oof=args.e005d_oof,
        e024b_dir=args.e024b_dir,
        low_score_rank_quantile=float(args.low_score_rank_quantile),
        fraud_e024c_rank_quantile=float(args.fraud_e024c_rank_quantile),
        genuine_e024c_rank_quantile=float(args.genuine_e024c_rank_quantile),
        fraud_low_classifier_bonus=float(args.fraud_low_classifier_bonus),
        fraud_high_e024c_bonus=float(args.fraud_high_e024c_bonus),
        genuine_hard_negative_bonus=float(args.genuine_hard_negative_bonus),
        max_sample_weight=float(args.max_sample_weight),
        class_normalize_weights=bool(args.class_normalize_weights),
    )

    args.output_root.mkdir(parents=True, exist_ok=True)
    weighted_train_csv = args.output_root / "train_labels_e025_hard_weights.csv"
    mining_frame_csv = args.output_root / "e025_hard_example_mining_frame.csv"
    weighted.to_csv(weighted_train_csv, index=False)
    weighted.to_csv(mining_frame_csv, index=False)

    fold_summary = split_training_summary(weighted, base_config, folds)
    config_paths = write_configs(
        base_config=base_config,
        weighted_train_csv=weighted_train_csv,
        lrs=tuple(float(lr) for lr in args.lrs),
        epochs=int(args.epochs),
        checkpoint_template=str(args.checkpoint_template),
        config_dir=args.config_dir,
    )
    report_path = write_report(
        report_dir=args.report_dir,
        output_root=args.output_root,
        weighted_train_csv=weighted_train_csv,
        mining_frame_csv=mining_frame_csv,
        config_paths=config_paths,
        weighted=weighted,
        fold_summary=fold_summary,
        params=params,
    )

    result = {
        "weighted_train_csv": str(weighted_train_csv),
        "mining_frame_csv": str(mining_frame_csv),
        "config_paths": [str(path) for path in config_paths],
        "report_path": str(report_path),
        "rows": int(len(weighted)),
        "mean_sample_weight": float(weighted["e025_sample_weight"].mean()),
        "max_sample_weight": float(weighted["e025_sample_weight"].max()),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
