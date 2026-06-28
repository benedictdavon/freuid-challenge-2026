from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from freuid.metrics.freuid import score_metrics


def synthetic_scores(labels: np.ndarray, row_index: np.ndarray, scenario: str, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if scenario == "perfect":
        return labels.astype(float)
    if scenario == "inverted":
        return 1.0 - labels.astype(float)
    if scenario == "constant":
        return np.full_like(labels, 0.5, dtype=float)
    if scenario == "random":
        return rng.random(len(labels))
    if scenario == "tied":
        return ((row_index % 4) / 3.0).astype(float)
    raise ValueError(f"Unknown scenario: {scenario}")


def metric_row(scope: str, fold_id: str, labels: np.ndarray, scores: np.ndarray, scenario: str) -> dict:
    try:
        metrics = score_metrics(labels, scores)
        return {
            "scope": scope,
            "fold_id": fold_id,
            "scenario": scenario,
            "rows": len(labels),
            "positive_count": int(labels.sum()),
            "positive_rate": float(labels.mean()),
            "audet": metrics.audet,
            "apcer_at_1pct_bpcer": metrics.apcer_at_1pct_bpcer,
            "bpcer_at_threshold": metrics.bpcer_at_threshold,
            "threshold_at_1pct_bpcer": metrics.threshold_at_1pct_bpcer,
            "freuid_error_score": metrics.freuid_error_score,
            "status": "ok",
            "message": "",
        }
    except Exception as exc:  # noqa: BLConvNeXt-Tiny 384 baseline - expected for single-class diagnostics
        return {
            "scope": scope,
            "fold_id": fold_id,
            "scenario": scenario,
            "rows": len(labels),
            "positive_count": int(labels.sum()) if len(labels) else 0,
            "positive_rate": float(labels.mean()) if len(labels) else np.nan,
            "audet": np.nan,
            "apcer_at_1pct_bpcer": np.nan,
            "bpcer_at_threshold": np.nan,
            "threshold_at_1pct_bpcer": np.nan,
            "freuid_error_score": np.nan,
            "status": "error",
            "message": str(exc),
        }


def load_split_validation_labels(split_manifest: Path, train_df: pd.DataFrame) -> list[tuple[str, str, np.ndarray, np.ndarray]]:
    scopes = []
    if not split_manifest.exists():
        return scopes
    manifest = pd.read_csv(split_manifest)
    for _, row in manifest.iterrows():
        split_path = Path(row["file"])
        if not split_path.exists():
            continue
        split_df = pd.read_csv(split_path)
        valid = split_df[split_df["role"] == "valid"]
        scopes.append(
            (
                row["split_family"],
                str(row["fold_id"]),
                valid["label"].astype(int).to_numpy(),
                valid["row_index"].astype(int).to_numpy(),
            )
        )
    return scopes


def write_report(results: pd.DataFrame, output_path: Path) -> None:
    full = results[results["scope"] == "full_train"]
    lines = [
        "# Metric Validation on Real Metadata",
        "",
        "Labels come from `data/train_labels.csv`; scores are synthetic only. No model training was performed.",
        "Higher score means more fraudulent.",
        "",
        "## Full Train Synthetic Checks",
    ]
    for _, row in full.iterrows():
        lines.append(
            f"- {row['scenario']}: status={row['status']}, AuDET={row['audet']}, "
            f"APCER@1%BPCER={row['apcer_at_1pct_bpcer']}, FREUID={row['freuid_error_score']}, message={row['message']}"
        )
    lines.extend(
        [
            "",
            "## Expected Behavior",
            "- Perfect synthetic scores are best.",
            "- Inverted scores are bad.",
            "- Constant scores are finite but poor.",
            "- All-fraud and all-genuine inputs error clearly.",
            "- Single-class folds, if present, are marked as errors and are not usable for FREUID metric computation.",
            "",
            "## Split Coverage",
            f"- total_result_rows: {len(results)}",
            f"- error_rows: {int((results['status'] == 'error').sum())}",
        ]
    )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate FREUID metrics on real labels with synthetic scores.")
    parser.add_argument("--train-csv", default="data/train_labels.csv")
    parser.add_argument("--split-manifest", default="outputs/splits/manifest.csv")
    parser.add_argument("--output-csv", default="reports/metric_validation_on_real_metadata.csv")
    parser.add_argument("--output-md", default="reports/metric_validation_on_real_metadata.md")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_df = pd.read_csv(args.train_csv).reset_index(drop=True)
    labels = train_df["label"].astype(int).to_numpy()
    row_index = np.arange(len(train_df), dtype=int)
    scenarios = ["perfect", "inverted", "constant", "random", "tied"]

    rows = []
    for scenario in scenarios:
        rows.append(metric_row("full_train", "all", labels, synthetic_scores(labels, row_index, scenario, args.seed), scenario))

    for scope, fold_id, split_labels, split_row_index in load_split_validation_labels(Path(args.split_manifest), train_df):
        for scenario in scenarios:
            rows.append(
                metric_row(
                    scope,
                    fold_id,
                    split_labels,
                    synthetic_scores(split_labels, split_row_index, scenario, args.seed + int(fold_id)),
                    scenario,
                )
            )

    non_digital_mask = train_df["is_digital"].astype(str).str.lower() == "false"
    if non_digital_mask.any():
        nd_labels = labels[non_digital_mask.to_numpy()]
        nd_rows = row_index[non_digital_mask.to_numpy()]
        rows.append(metric_row("severe_imbalance_is_digital_false", "diagnostic", nd_labels, synthetic_scores(nd_labels, nd_rows, "perfect", args.seed), "perfect"))

    rows.append(metric_row("all_fraud_error_check", "diagnostic", np.ones(8, dtype=int), np.linspace(0, 1, 8), "all_fraud"))
    rows.append(metric_row("all_genuine_error_check", "diagnostic", np.zeros(8, dtype=int), np.linspace(0, 1, 8), "all_genuine"))

    results = pd.DataFrame(rows)
    output_csv = Path(args.output_csv)
    output_md = Path(args.output_md)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    output_md.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_csv, index=False)
    write_report(results, output_md)

    perfect = results[(results["scope"] == "full_train") & (results["scenario"] == "perfect")]["freuid_error_score"].iloc[0]
    inverted = results[(results["scope"] == "full_train") & (results["scenario"] == "inverted")]["freuid_error_score"].iloc[0]
    if not perfect < inverted:
        raise RuntimeError("Score-direction sanity check failed: perfect should beat inverted.")
    print(f"wrote {output_csv}")
    print(f"wrote {output_md}")
    print("score_direction_check=passed")


if __name__ == "__main__":
    main()

