from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from freuid.regions.region_crop_scoring import score_region_crops


EXPERIMENT = "E016_segment_border_source_probe"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score in-memory document/border crops with frozen E005d checkpoints.")
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 4])
    parser.add_argument("--region-dir", default=str(Path("outputs") / "regions" / EXPERIMENT))
    parser.add_argument("--prediction-dir", default=str(Path("outputs") / "predictions" / EXPERIMENT))
    parser.add_argument("--report-dir", default=str(Path("reports") / EXPERIMENT))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    prediction_dir = Path(args.prediction_dir)
    report_dir = Path(args.report_dir)
    prediction_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    summaries = []
    device = torch.device(args.device)
    for fold in args.folds:
        region_path = Path(args.region_dir) / f"fold{fold}_region_boxes.csv"
        boxes = pd.read_csv(region_path, dtype={"id": str})
        run = score_region_crops(
            fold=int(fold),
            region_boxes=boxes,
            batch_size=int(args.batch_size),
            num_workers=int(args.num_workers),
            device=device,
        )
        aggregate_path = prediction_dir / f"fold{fold}_region_scores.csv"
        detail_path = prediction_dir / f"fold{fold}_region_scores_long.csv"
        run.aggregate.to_csv(aggregate_path, index=False)
        run.detail.to_csv(detail_path, index=False)
        summaries.append(
            {
                "fold": int(fold),
                "images": int(len(run.aggregate)),
                "region_rows": int(len(run.detail)),
                "seconds": float(run.seconds),
                "runtime_ms_per_image": float(run.seconds * 1000.0 / max(1, len(run.aggregate))),
                "error_region_rows": int(run.detail["region_error_flag"].astype(bool).sum()),
                "aggregate_path": str(aggregate_path),
                "detail_path": str(detail_path),
            }
        )
        print(f"fold{fold}: images={len(run.aggregate)} regions={len(run.detail)} seconds={run.seconds:.2f}", flush=True)
    write_report(report_dir / "region_crop_score_report.md", pd.DataFrame(summaries))


def write_report(path: Path, summaries: pd.DataFrame) -> None:
    lines = [
        "# E016 Region Crop Score Report",
        "",
        "Frozen E005d checkpoints scored document, border, corner, center texture, and inner-document crops in memory only. No neural model was trained or fine-tuned.",
        "",
        "## Runtime",
        "",
        markdown_table(summaries),
        "",
        "- Embeddings/anomaly probes: skipped in this run because region embeddings would be large and were not needed for the primary fold gate.",
        "- Raw crop images, masks, and heatmaps were not exported.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def markdown_table(frame: pd.DataFrame, digits: int = 6) -> str:
    if frame.empty:
        return "No rows."
    view = frame.copy()
    for col in view.columns:
        if pd.api.types.is_float_dtype(view[col]):
            view[col] = view[col].map(lambda value: "" if pd.isna(value) else f"{float(value):.{digits}f}")
    view = view.astype(str)
    return "\n".join(
        [
            "| " + " | ".join(view.columns) + " |",
            "| " + " | ".join(["---"] * len(view.columns)) + " |",
            *["| " + " | ".join(row) + " |" for row in view.to_numpy()],
        ]
    )


if __name__ == "__main__":
    main()

