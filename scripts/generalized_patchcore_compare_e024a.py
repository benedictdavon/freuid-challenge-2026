#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


E024A_LABEL = "E024A_vanilla_patchcore_e005d_features"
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


def _best_non_anchor(metrics: pd.DataFrame) -> pd.Series:
    return metrics.loc[metrics["method"] != "anchor_only"].sort_values(["freuid_error_score", "apcer_at_1pct_bpcer", "method"]).iloc[0]


def _row_from_metric(label: str, metric: pd.Series, overlap: pd.DataFrame | None = None) -> dict[str, object]:
    row = {
        "candidate": label,
        "fold": int(metric["fold"]),
        "method": str(metric["method"]),
        "freuid_error_score": float(metric["freuid_error_score"]),
        "audet": float(metric["audet"]),
        "apcer_at_1pct_bpcer": float(metric["apcer_at_1pct_bpcer"]),
        "auc_secondary": float(metric["auc_secondary"]),
        "pearson_with_anchor": float(metric.get("pearson_with_anchor", 1.0)),
        "spearman_with_anchor": float(metric.get("spearman_with_anchor", 1.0)),
    }
    if overlap is not None:
        match = overlap[(overlap["fold"].astype(int) == int(metric["fold"])) & (overlap["method"] == metric["method"])]
        if not match.empty:
            over = match.iloc[0]
            row.update(
                {
                    "recovered_anchor_false_negatives": int(over["recovered_anchor_false_negatives"]),
                    "new_false_negatives_vs_anchor": int(over["new_false_negatives_vs_anchor"]),
                    "new_false_positives_vs_anchor": int(over["new_false_positives_vs_anchor"]),
                }
            )
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare E024B generalized PatchCore directly against E024A.")
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 4])
    parser.add_argument("--report-dir-a", type=Path, default=Path("reports") / E024A_LABEL)
    parser.add_argument("--report-dir-b", type=Path, default=Path("reports") / E024B_LABEL)
    parser.add_argument("--memory-summary-b", type=Path, default=Path("outputs/anomaly") / E024B_LABEL / "generalized_memory_summary.json")
    parser.add_argument("--score-summary-b", type=Path, default=Path("reports") / E024B_LABEL / "generalized_score_summary.json")
    args = parser.parse_args()

    rows = []
    for fold in args.folds:
        a_metrics = pd.read_csv(args.report_dir_a / f"fold{fold}_fusion_metrics.csv")
        a_overlap = pd.read_csv(args.report_dir_a / f"fold{fold}_fusion_error_overlap.csv")
        b_metrics = pd.read_csv(args.report_dir_b / f"fold{fold}_fusion_metrics.csv")
        b_overlap = pd.read_csv(args.report_dir_b / f"fold{fold}_fusion_error_overlap.csv")
        rows.append(_row_from_metric("anchor", a_metrics.loc[a_metrics["method"] == "anchor_only"].iloc[0], a_overlap))
        a_standalone = a_metrics[a_metrics["method"].str.startswith("patchcore_standalone_patchcore_")]
        rows.append(_row_from_metric("E024A_vanilla_standalone_best", _best_non_anchor(a_standalone), a_overlap))
        a_fusion = a_metrics[a_metrics["method"].str.startswith("anchor_plus_")]
        rows.append(_row_from_metric("E024A_vanilla_fusion_best", _best_non_anchor(a_fusion), a_overlap))
        b_standalone = b_metrics[b_metrics["method"].str.startswith("patchcore_standalone_gpc_")]
        rows.append(_row_from_metric("E024B_generalized_standalone_best", _best_non_anchor(b_standalone), b_overlap))
        b_fusion = b_metrics[b_metrics["method"].str.startswith("anchor_plus_")]
        rows.append(_row_from_metric("E024B_generalized_fusion_best", _best_non_anchor(b_fusion), b_overlap))
    comparison = pd.DataFrame(rows)
    args.report_dir_b.mkdir(parents=True, exist_ok=True)
    csv_path = args.report_dir_b / "comparison_vs_E024A.csv"
    comparison.to_csv(csv_path, index=False)
    memory_summary = json.loads(args.memory_summary_b.read_text(encoding="utf-8")) if args.memory_summary_b.exists() else []
    score_summary = json.loads(args.score_summary_b.read_text(encoding="utf-8")) if args.score_summary_b.exists() else []
    lines = [
        "# E024B Comparison vs E024A",
        "",
        "Key question: did generalized/category-conditioned memory preserve fold0 improvement while reducing fold4 collapse?",
        "",
        "## Metrics",
        "",
        _markdown_table(comparison, max_rows=40),
        "",
        "## Runtime And Memory",
        "",
        f"- E024B memory summary: `{args.memory_summary_b}`",
        f"- E024B score summary: `{args.score_summary_b}`",
        f"- Memory rows: `{len(memory_summary)}`; score rows: `{len(score_summary)}`",
    ]
    report_path = args.report_dir_b / "comparison_vs_E024A.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(report_path)


if __name__ == "__main__":
    main()
