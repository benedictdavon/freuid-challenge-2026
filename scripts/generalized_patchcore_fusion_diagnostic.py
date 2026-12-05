#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from freuid.anomaly.patchcore_category_scoring import GPC_SCORE_COLUMNS
from freuid.anomaly.patchcore_fusion import decision_summary, evaluate_patchcore_fusions, load_preferred_anchor_scores


E024B_LABEL = "E024B_generalized_patchcore_e005d_features"


def _markdown_table(frame: pd.DataFrame, max_rows: int = 30) -> str:
    if frame.empty:
        return ""
    view = frame.head(max_rows).copy()
    columns = list(view.columns)

    def format_value(value: object) -> str:
        if isinstance(value, float):
            return f"{value:.6g}"
        return str(value)

    rows = [[format_value(value) for value in row] for row in view.to_numpy()]
    widths = [
        max(len(str(column)), *(len(row[index]) for row in rows)) if rows else len(str(column))
        for index, column in enumerate(columns)
    ]
    header = "| " + " | ".join(str(column).ljust(widths[index]) for index, column in enumerate(columns)) + " |"
    sep = "| " + " | ".join("-" * widths[index] for index in range(len(columns))) + " |"
    body = ["| " + " | ".join(row[index].ljust(widths[index]) for index in range(len(columns))) + " |" for row in rows]
    return "\n".join([header, sep, *body])


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate generalized PatchCore standalone and anchor fusions.")
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 4])
    parser.add_argument("--prediction-dir", type=Path, default=Path("outputs/predictions") / E024B_LABEL)
    parser.add_argument("--report-dir", type=Path, default=Path("reports") / E024B_LABEL)
    parser.add_argument("--sample-name", default=None)
    parser.add_argument("--prefer-anchor", choices=["e017", "compact"], default="e017")
    args = parser.parse_args()

    suffix = f"_{args.sample_name}" if args.sample_name else ""
    scores = pd.concat(
        [pd.read_csv(args.prediction_dir / f"fold{fold}_generalized_patchcore_scores{suffix}.csv", dtype={"id": str}) for fold in args.folds],
        ignore_index=True,
    )
    anchor, anchor_info = load_preferred_anchor_scores(tuple(int(fold) for fold in args.folds), prefer_e017=args.prefer_anchor == "e017")
    if args.sample_name:
        anchor = anchor.merge(scores[["id", "fold", "label"]], on=["id", "fold", "label"], how="inner", validate="one_to_one")
    merged, metrics, overlap = evaluate_patchcore_fusions(scores, anchor, patchcore_cols=list(GPC_SCORE_COLUMNS))
    decision = decision_summary(metrics, overlap)

    args.report_dir.mkdir(parents=True, exist_ok=True)
    for fold in args.folds:
        metrics.loc[metrics["fold"].astype(int) == int(fold)].to_csv(args.report_dir / f"fold{fold}_fusion_metrics{suffix}.csv", index=False)
        overlap.loc[overlap["fold"].astype(int) == int(fold)].to_csv(args.report_dir / f"fold{fold}_fusion_error_overlap{suffix}.csv", index=False)
    merged.to_csv(args.prediction_dir / f"fold{'_'.join(str(f) for f in args.folds)}_generalized_anchor_scores{suffix}.csv", index=False)
    (args.report_dir / f"fusion_decision{suffix}.json").write_text(
        json.dumps({"anchor": anchor_info, **decision}, indent=2) + "\n",
        encoding="utf-8",
    )
    fold_label = "_".join(f"fold{int(fold)}" for fold in args.folds)
    decision_path = args.report_dir / f"{fold_label}_decision{suffix}.md"
    best_view = metrics.sort_values(["fold", "freuid_error_score", "apcer_at_1pct_bpcer", "method"]).groupby("fold").head(8)
    lines = [
        "# E024B Generalized PatchCore E005d Features Decision",
        "",
        f"- verdict: `{decision['verdict']}`",
        f"- anchor: `{anchor_info['anchor_method']}`",
        f"- sample: `{args.sample_name or 'full'}`",
        "- scope: fold-local validation only; no public inference/submission/training.",
        "",
        "## Fold Results",
        "",
        _markdown_table(pd.DataFrame(decision["fold_results"]), max_rows=10),
        "",
        "## Top Metrics",
        "",
        _markdown_table(
            best_view[["fold", "method", "freuid_error_score", "apcer_at_1pct_bpcer", "auc_secondary", "pearson_with_anchor", "spearman_with_anchor"]],
            max_rows=40,
        ),
    ]
    decision_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(decision_path)


if __name__ == "__main__":
    main()
