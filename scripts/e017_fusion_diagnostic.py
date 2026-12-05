#!/usr/bin/env python
"""Run the E017 fold0/fold4 forensic-fusion diagnostic."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from freuid.external.forensic_fusion import (
    BASELINE_METHOD,
    CHECKPOINT_SPECS,
    E017_EXPERIMENT_ID,
    build_all_candidates,
    build_e017_fusion_frame,
    dataframe_to_markdown,
    error_overlap,
    evaluate_candidates,
    fit_foldswap_logistic,
    promotion_decision,
    validate_forensic_feature_frame,
)
from freuid.fields.selective_anchor import E002_ID, E005D_ID, load_oof


DEFAULT_OUTPUT_DIR = Path("outputs/predictions") / E017_EXPERIMENT_ID
DEFAULT_REPORT_DIR = Path("reports") / E017_EXPERIMENT_ID


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 4])
    parser.add_argument(
        "--feature-csv",
        type=Path,
        nargs="*",
        default=None,
        help="Feature CSVs. Defaults to fold{fold}_forensic_features.csv in --output-dir.",
    )
    parser.add_argument("--oof-dir", type=Path, default=Path("outputs/oof"))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument(
        "--no-logistic",
        action="store_true",
        help="Disable fold-swap logistic diagnostic and run fixed blends only.",
    )
    return parser.parse_args()


def default_feature_paths(output_dir: Path, folds: Sequence[int]) -> list[Path]:
    return [output_dir / f"fold{int(fold)}_forensic_features.csv" for fold in folds]


def load_features(paths: Sequence[Path]) -> pd.DataFrame:
    missing = [path for path in paths if not path.exists()]
    if missing:
        formatted = "\n".join(f"- {path}" for path in missing)
        raise FileNotFoundError(
            "missing E017 forensic feature CSVs. Run scripts/e017_score_forensic_checkpoints.py "
            f"first.\n{formatted}"
        )
    frames = [pd.read_csv(path) for path in paths]
    features = pd.concat(frames, ignore_index=True)
    validate_forensic_feature_frame(features)
    return features


def write_decision_report(
    *,
    args: argparse.Namespace,
    feature_paths: Sequence[Path],
    metrics: pd.DataFrame,
    overlap: pd.DataFrame,
    decision: dict[str, object],
    logistic_reason: str | None,
) -> Path:
    args.report_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.report_dir / "fusion_decision.md"
    top_metrics = (
        metrics.loc[metrics["fold"].isin(args.folds)]
        .sort_values(["fold", "freuid_error_score", "apcer_at_1pct_bpcer", "method"])
        .groupby("fold", group_keys=False)
        .head(12)
    )
    baseline_rows = metrics[metrics["method"] == BASELINE_METHOD].sort_values(
        "fold", key=lambda column: column.astype(str)
    )
    overlap_view = overlap.sort_values(
        ["fold", "new_false_negatives_vs_baseline", "false_negatives", "method"]
    ).groupby("fold", group_keys=False).head(12)

    lines = [
        "# E017 Forensic Checkpoint Fusion Diagnostic",
        "",
        f"- verdict: `{decision['verdict']}`",
        f"- passed folds: `{decision['passed_folds']}/{decision['required_folds']}`",
        f"- minimum FREUID delta: `{decision['min_freuid_delta']}`",
        f"- max new false negatives: `{decision['max_new_false_negatives']}`",
        "",
        "## Feature Inputs",
        "",
    ]
    lines.extend(f"- `{path}`" for path in feature_paths)
    lines.extend(
        [
            "",
            "## Checkpoints",
            "",
            "\n".join(f"- `{prefix}`: `{name}`" for name, prefix in CHECKPOINT_SPECS),
            "",
            "## Fold Gate",
            "",
            dataframe_to_markdown(pd.DataFrame(decision["fold_results"]), max_rows=20),
            "",
            "## Raw E005d Baseline",
            "",
            dataframe_to_markdown(
                baseline_rows[
                    [
                        "method",
                        "fold",
                        "freuid_error_score",
                        "apcer_at_1pct_bpcer",
                        "threshold_at_1pct_bpcer",
                        "auc_secondary",
                    ]
                ],
                max_rows=20,
            ),
            "",
            "## Top Candidate Metrics",
            "",
            dataframe_to_markdown(
                top_metrics[
                    [
                        "method",
                        "fold",
                        "freuid_error_score",
                        "apcer_at_1pct_bpcer",
                        "bpcer_at_threshold",
                        "threshold_at_1pct_bpcer",
                        "auc_secondary",
                    ]
                ],
                max_rows=40,
            ),
            "",
            "## False Negative Overlap",
            "",
            dataframe_to_markdown(
                overlap_view[
                    [
                        "method",
                        "fold",
                        "false_negatives",
                        "baseline_false_negatives",
                        "resolved_baseline_false_negatives",
                        "new_false_negatives_vs_baseline",
                    ]
                ],
                max_rows=40,
            ),
        ]
    )
    if logistic_reason:
        lines.extend(["", "## Logistic Diagnostic", "", f"- skipped: `{logistic_reason}`"])
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)

    feature_paths = args.feature_csv or default_feature_paths(args.output_dir, args.folds)
    features = load_features(feature_paths)

    e005d_oof = load_oof(E005D_ID, args.oof_dir)
    e002_oof = load_oof(E002_ID, args.oof_dir)
    frame = build_e017_fusion_frame(features, e005d_oof, e002_oof=e002_oof)
    frame = frame.loc[frame["fold"].isin(args.folds)].copy().reset_index(drop=True)
    if frame.empty:
        raise ValueError(f"no merged rows for folds {args.folds}")

    candidates = build_all_candidates(frame, include_logistic=not args.no_logistic)
    logistic_result = fit_foldswap_logistic(frame)
    logistic_reason = None
    if args.no_logistic:
        logistic_reason = "disabled by --no-logistic"
    elif logistic_result.scores is None:
        logistic_reason = logistic_result.skipped_reason

    scores_out = frame[["id", "label", "fold", "e005d_score"]].copy()
    if "e002_score" in frame.columns:
        scores_out["e002_score"] = frame["e002_score"]
    candidate_score_frame = pd.DataFrame(
        {method: pd.Series(scores, index=frame.index, dtype=float) for method, scores in candidates.items()},
        index=frame.index,
    )
    scores_out = pd.concat([scores_out, candidate_score_frame], axis=1)

    metrics = evaluate_candidates(frame, candidates)
    overlap = error_overlap(frame, candidates, metrics)
    decision = promotion_decision(metrics, overlap, folds=args.folds)

    scores_path = args.output_dir / "fold0_fold4_fusion_scores.csv"
    metrics_path = args.output_dir / "fusion_metrics.csv"
    overlap_path = args.output_dir / "fusion_error_overlap.csv"
    params_path = args.report_dir / "fusion_params.json"
    scores_out.to_csv(scores_path, index=False)
    metrics.to_csv(metrics_path, index=False)
    overlap.to_csv(overlap_path, index=False)
    params = {
        "experiment_id": E017_EXPERIMENT_ID,
        "folds": args.folds,
        "feature_csv": [str(path) for path in feature_paths],
        "oof_dir": str(args.oof_dir),
        "candidate_count": len(candidates),
        "include_logistic": not args.no_logistic,
        "logistic_skipped_reason": logistic_reason,
        "decision": decision,
        "outputs": {
            "scores": str(scores_path),
            "metrics": str(metrics_path),
            "overlap": str(overlap_path),
        },
    }
    params_path.write_text(json.dumps(params, indent=2) + "\n", encoding="utf-8")
    report_path = write_decision_report(
        args=args,
        feature_paths=feature_paths,
        metrics=metrics,
        overlap=overlap,
        decision=decision,
        logistic_reason=logistic_reason,
    )

    print(f"Verdict: {decision['verdict']}")
    print(f"Metrics: {metrics_path}")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
