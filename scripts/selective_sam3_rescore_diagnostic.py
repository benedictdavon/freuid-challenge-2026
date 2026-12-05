from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from freuid.fields.selective_rescore import (
    add_field_scores,
    error_overlap,
    evaluate_candidates,
    fixed_blend_candidates,
    foldswap_logistic_candidate,
    merge_anchor_features,
    promotion_decision,
)


EXPERIMENT = "E015B_selective_sam3_rescoring_probe"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run fold0/fold4 E015B selective SAM3 rescoring diagnostics.")
    parser.add_argument("--anchor-scores", default=str(Path("outputs") / "predictions" / EXPERIMENT / "fold0_fold4_anchor_scores.csv"))
    parser.add_argument("--features", default=str(Path("outputs") / "fields" / EXPERIMENT / "gated_sam3_image_features.csv"))
    parser.add_argument("--prediction-dir", default=str(Path("outputs") / "predictions" / EXPERIMENT))
    parser.add_argument("--report-dir", default=str(Path("reports") / EXPERIMENT))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    prediction_dir = Path(args.prediction_dir)
    report_dir = Path(args.report_dir)
    prediction_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    anchor = pd.read_csv(args.anchor_scores, dtype={"id": str})
    features = pd.read_csv(args.features, dtype={"id": str})
    full = merge_anchor_features(anchor, features)
    full, field_score_cols = add_field_scores(full)
    candidates = fixed_blend_candidates(full, field_score_cols)
    logistic_scores, logistic_details = foldswap_logistic_candidate(full)
    if logistic_scores is not None:
        candidates["foldswap_logistic_field_probability_gated_only"] = logistic_scores

    metrics = evaluate_candidates(full, candidates)
    overlap = error_overlap(full, candidates)
    decision = promotion_decision(metrics, overlap)
    scored = full[["id", "fold", "label", "primary_anchor_score", "has_sam3_features", "gate_name", *field_score_cols]].copy()
    for method, scores in candidates.items():
        scored[f"score__{method}"] = scores.to_numpy(dtype=float)

    scored.to_csv(prediction_dir / "fold0_fold4_selective_rescore_scores.csv", index=False)
    metrics.loc[metrics["fold"].astype(int) == 0].to_csv(report_dir / "fold0_rescore_metrics.csv", index=False)
    metrics.loc[metrics["fold"].astype(int) == 4].to_csv(report_dir / "fold4_rescore_metrics.csv", index=False)
    overlap.loc[overlap["fold"].astype(int) == 0].to_csv(report_dir / "fold0_error_overlap.csv", index=False)
    overlap.loc[overlap["fold"].astype(int) == 4].to_csv(report_dir / "fold4_error_overlap.csv", index=False)
    (report_dir / "selective_rescore_params.json").write_text(
        json.dumps({"field_score_cols": field_score_cols, "logistic": logistic_details, "decision": decision}, indent=2) + "\n",
        encoding="utf-8",
    )
    write_decision(report_dir / "selective_rescore_decision.md", metrics, overlap, decision, field_score_cols, logistic_details)
    print(f"metrics={report_dir / 'fold0_rescore_metrics.csv'};{report_dir / 'fold4_rescore_metrics.csv'}", flush=True)
    print(f"decision={report_dir / 'selective_rescore_decision.md'}", flush=True)


def write_decision(path: Path, metrics: pd.DataFrame, overlap: pd.DataFrame, decision: dict, field_score_cols: list[str], logistic_details: dict) -> None:
    lines = [
        "# E015B Selective Rescore Decision",
        "",
        "This diagnostic keeps non-gated rows at the primary anchor score exactly. Gated rows receive fixed weak blends with SAM3 field anomaly scores, plus an optional fold-swap logistic field probe when each train gate has enough rows/classes.",
        "",
        f"- Verdict: `{decision['verdict']}`",
        f"- Field score columns: {', '.join(f'`{col}`' for col in field_score_cols)}",
        f"- Logistic skipped: `{bool(logistic_details.get('skipped', False))}`",
        "",
        "## Fold Decisions",
        "",
        markdown_table(pd.DataFrame(decision["fold_decisions"])),
        "",
        "## Best Metrics By Fold",
        "",
        markdown_table(metrics.sort_values(["fold", "freuid_error_score", "apcer_at_1pct_bpcer"]).groupby("fold", as_index=False).head(6)),
        "",
        "## Error Overlap Preview",
        "",
        markdown_table(overlap.sort_values(["fold", "new_false_negatives_vs_anchor", "method"]).head(20)),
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
    header = "| " + " | ".join(view.columns) + " |"
    separator = "| " + " | ".join(["---"] * len(view.columns)) + " |"
    rows = ["| " + " | ".join(row) + " |" for row in view.to_numpy()]
    return "\n".join([header, separator, *rows])


if __name__ == "__main__":
    main()
