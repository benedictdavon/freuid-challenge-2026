from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

WARNING = (
    "Unavailable sample-submission IDs are filled with 0.0. "
    "Organizer confirmation is pending for this workflow."
)


def load_predictions(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    score_col = "score" if "score" in df.columns else "label" if "label" in df.columns else None
    if "id" not in df.columns or score_col is None:
        raise ValueError(f"{path} must contain columns 'id' and either 'score' or 'label'.")
    out = df[["id", score_col]].rename(columns={score_col: "label"}).copy()
    out["id"] = out["id"].astype(str)
    out["label"] = pd.to_numeric(out["label"], errors="raise")
    if not np.isfinite(out["label"]).all():
        raise ValueError("Prediction scores must be finite.")
    if not ((out["label"] >= 0.0) & (out["label"] <= 1.0)).all():
        raise ValueError("Prediction scores must be in [0, 1].")
    if out["id"].duplicated().any():
        raise ValueError("Prediction ids must be unique.")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a FREUID submission file from local test predictions.")
    parser.add_argument("--sample-submission", default="data/sample_submission.csv")
    parser.add_argument("--test-id-resolution", default="reports/test_id_resolution.csv")
    parser.add_argument("--public-predictions", required=True, help="CSV with id plus score/label for available local test ids.")
    parser.add_argument("--output", default="outputs/submissions/public_lb_stub.csv")
    args = parser.parse_args()

    sample_df = pd.read_csv(args.sample_submission)
    resolution = pd.read_csv(args.test_id_resolution, dtype={"id": str, "status": str, "image_path": str, "resolved_path": str})
    predictions = load_predictions(Path(args.public_predictions))
    sample_df["id"] = sample_df["id"].astype(str)
    resolution["id"] = resolution["id"].astype(str)

    available_ids = set(resolution.loc[resolution["status"] == "available_local_test", "id"])
    prediction_ids = set(predictions["id"])
    missing_predictions = sorted(available_ids - prediction_ids)
    extra_predictions = sorted(prediction_ids - available_ids)
    if missing_predictions:
        raise ValueError(f"Missing predictions for {len(missing_predictions)} available local test ids.")
    if extra_predictions:
        raise ValueError(f"Predictions include {len(extra_predictions)} ids that are not available local test ids.")

    pred_map = dict(zip(predictions["id"], predictions["label"]))
    output = sample_df[["id"]].copy()
    output["label"] = output["id"].map(pred_map).fillna(0.0).astype(float)
    if len(output) != len(sample_df) or output["id"].tolist() != sample_df["id"].astype(str).tolist():
        raise RuntimeError("Output row count or id order does not match sample_submission.csv.")
    if not np.isfinite(output["label"]).all() or not ((output["label"] >= 0.0) & (output["label"] <= 1.0)).all():
        raise RuntimeError("Output scores must be finite and in [0, 1].")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False)
    print(WARNING)
    print(f"wrote {output_path}")
    print(f"rows={len(output)}")
    print(f"local_test_predictions={len(available_ids)}")
    print(f"unavailable_test_placeholder_zeroes={len(output) - len(available_ids)}")


if __name__ == "__main__":
    main()
