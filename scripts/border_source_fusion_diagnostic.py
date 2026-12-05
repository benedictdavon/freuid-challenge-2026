from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from freuid.regions.border_source_fusion import evaluate_anchor_and_region_fusions, load_fusion_frame, promotion_decision


EXPERIMENT = "E016_segment_border_source_probe"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run fold-gated E016 region/source fusion diagnostics.")
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 4])
    parser.add_argument("--prediction-dir", default=str(Path("outputs") / "predictions" / EXPERIMENT))
    parser.add_argument("--report-dir", default=str(Path("reports") / EXPERIMENT))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    prediction_dir = Path(args.prediction_dir)
    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    frames = [pd.read_csv(prediction_dir / f"fold{fold}_region_scores.csv", dtype={"id": str}) for fold in args.folds]
    region_scores = pd.concat(frames, ignore_index=True)
    frame, anchor_info = load_fusion_frame(region_scores, folds=tuple(int(fold) for fold in args.folds))
    metrics, overlap, methods = evaluate_anchor_and_region_fusions(frame)
    decision = promotion_decision(metrics, overlap)

    for fold in args.folds:
        metrics.loc[metrics["fold"].astype(int) == int(fold)].to_csv(report_dir / f"fold{fold}_fusion_metrics.csv", index=False)
        overlap.loc[overlap["fold"].astype(int) == int(fold)].to_csv(report_dir / f"fold{fold}_error_overlap.csv", index=False)
    (report_dir / "fold0_fold4_decision.json").write_text(
        json.dumps({"anchor_info": anchor_info, "decision": decision}, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    write_decision(report_dir / "fold0_fold4_decision.md", metrics, overlap, decision, anchor_info)
    print(f"verdict={decision['verdict']}", flush=True)
    print(f"decision={report_dir / 'fold0_fold4_decision.md'}", flush=True)


def write_decision(path: Path, metrics: pd.DataFrame, overlap: pd.DataFrame, decision: dict[str, Any], anchor_info: dict[str, Any]) -> None:
    best = metrics.sort_values(["fold", "freuid_error_score", "apcer_at_1pct_bpcer"]).groupby("fold", as_index=False).head(8)
    lines = [
        "# E016 Fold 0 / Fold 4 Decision",
        "",
        f"- Selected anchor: `{anchor_info['primary_anchor_column']}`",
        f"- Verdict: `{decision['verdict']}`",
        f"- Promote to all-fold: `{decision['promote_to_allfold']}`",
        "- Fusion normalization: `fold_rank01` for E016 scores.",
        "- Fusion weights tested: `0.95/0.05`, `0.90/0.10`, `0.85/0.15` anchor/E016.",
        "",
        "## Fold Decisions",
        "",
        markdown_table(pd.DataFrame(decision["fold_decisions"])),
        "",
        "## Best Metrics By Fold",
        "",
        markdown_table(best),
        "",
        "## Error Overlap Preview",
        "",
        markdown_table(overlap.sort_values(["fold", "new_false_negatives_vs_anchor", "method"]).head(24)),
        "",
        "No all-fold run should start unless this decision promotes the probe.",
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

