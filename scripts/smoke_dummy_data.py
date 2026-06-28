from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from freuid.data.dataset import FreuidImageDataset
from freuid.data.splits import group_kfold_by_type, random_stratified_split
from freuid.metrics.freuid import score_metrics


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a no-training data smoke check.")
    parser.add_argument("--config", default="configs/dummy_smoke.yaml")
    args = parser.parse_args()

    config = load_config(Path(args.config))
    metadata_path = Path(config.get("metadata_csv", "data/train_sample_labels.csv"))
    data_root = Path(config.get("data_root", "."))
    df = pd.read_csv(metadata_path)

    dataset = FreuidImageDataset(df, root=data_root, load_image=False, require_label=True)
    split = random_stratified_split(
        df,
        label_col=config.get("label_col", "label"),
        valid_size=float(config.get("valid_size", 0.2)),
        seed=int(config.get("seed", 42)),
    )

    max_group_folds = min(int(config.get("group_kfold_splits", 3)), df["type"].nunique())
    group_folds = group_kfold_by_type(df, n_splits=max_group_folds) if max_group_folds >= 2 else []

    labels = df["label"].to_numpy()
    smoke_scores = labels.astype(float)
    metrics = score_metrics(labels, smoke_scores)

    print(f"rows={len(dataset)}")
    print(f"random_valid_rows={len(split.valid_idx)}")
    print(f"group_folds={len(group_folds)}")
    print(f"perfect_score_audet={metrics.audet:.6f}")
    print("smoke_dummy_data_ok")


if __name__ == "__main__":
    main()
