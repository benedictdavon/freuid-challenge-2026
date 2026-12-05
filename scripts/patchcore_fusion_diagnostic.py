#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from freuid.anomaly.patch_features import EXPERIMENT_LABEL
from freuid.anomaly.patchcore_fusion import decision_summary, evaluate_patchcore_fusions, load_preferred_anchor_scores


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
    parser = argparse.ArgumentParser(description="Evaluate PatchCore standalone and anchor-fusion diagnostics.")
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 4])
    parser.add_argument("--prediction-dir", type=Path, default=Path("outputs/predictions") / EXPERIMENT_LABEL)
    parser.add_argument("--report-dir", type=Path, default=Path("reports") / EXPERIMENT_LABEL)
    parser.add_argument("--sample-name", default=None)
    parser.add_argument("--prefer-anchor", choices=["e017", "compact"], default="e017")
    args = parser.parse_args()

    suffix = f"_{args.sample_name}" if args.sample_name else ""
    score_frames = []
    for fold in args.folds:
        path = args.prediction_dir / f"fold{fold}_patchcore_scores{suffix}.csv"
        score_frames.append(pd.read_csv(path, dtype={"id": str}))
    scores = pd.concat(score_frames, ignore_index=True)
    anchor, anchor_info = load_preferred_anchor_scores(tuple(int(fold) for fold in args.folds), prefer_e017=args.prefer_anchor == "e017")
    if args.sample_name:
        anchor = anchor.merge(scores[["id", "fold", "label"]], on=["id", "fold", "label"], how="inner", validate="one_to_one")
    merged, metrics, overlap = evaluate_patchcore_fusions(scores, anchor)
    decision = decision_summary(metrics, overlap)

    args.report_dir.mkdir(parents=True, exist_ok=True)
    for fold in args.folds:
        fold_metrics = metrics.loc[metrics["fold"].astype(int) == int(fold)].copy()
        fold_overlap = overlap.loc[overlap["fold"].astype(int) == int(fold)].copy()
        fold_metrics.to_csv(args.report_dir / f"fold{fold}_fusion_metrics{suffix}.csv", index=False)
        fold_overlap.to_csv(args.report_dir / f"fold{fold}_fusion_error_overlap{suffix}.csv", index=False)
    merged.to_csv(args.prediction_dir / f"fold{'_'.join(str(f) for f in args.folds)}_patchcore_anchor_scores{suffix}.csv", index=False)
    (args.report_dir / f"fusion_decision{suffix}.json").write_text(
        json.dumps({"anchor": anchor_info, **decision}, indent=2) + "\n",
        encoding="utf-8",
    )
    decision_path = args.report_dir / f"fold0_fold4_decision{suffix}.md"
    best_view = metrics.sort_values(["fold", "freuid_error_score", "apcer_at_1pct_bpcer", "method"]).groupby("fold").head(8)
    lines = [
        "# E024A Vanilla PatchCore E005d Features Decision",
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
            best_view[
                [
                    "fold",
                    "method",
                    "freuid_error_score",
                    "apcer_at_1pct_bpcer",
                    "auc_secondary",
                    "pearson_with_anchor",
                    "spearman_with_anchor",
                ]
            ],
            max_rows=40,
        ),
        "",
        "Decision rule: promote only if fold0 or fold4 improves FREUID by at least 0.005 without material APCER worsening and without genuine-outlier collapse.",
    ]
    decision_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(decision_path)


if __name__ == "__main__":
    main()
