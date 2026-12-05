from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from freuid.fields.sam3_feature_extraction import fast_prompt_policy_summary
from freuid.fields.sam3_prompt_policy import FAST_PROMPTS
from freuid.fields.selective_anchor import (
    build_anchor_scores,
    summarize_anchor_metrics,
    validate_split_match,
    write_json,
)
from freuid.fields.selective_gating import GateConfig, assign_gate_flags, fold_thresholds, gate_summary, long_gate_manifest


EXPERIMENT = "E015B_selective_sam3_rescoring_probe"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build E015B fold0/fold4 anchor scores and selective SAM3 gates.")
    parser.add_argument("--folds", nargs="+", type=int, default=[0, 4])
    parser.add_argument("--output-dir", default=str(Path("outputs") / "fields" / EXPERIMENT))
    parser.add_argument("--prediction-dir", default=str(Path("outputs") / "predictions" / EXPERIMENT))
    parser.add_argument("--report-dir", default=str(Path("reports") / EXPERIMENT))
    parser.add_argument("--split-dir", default=str(Path("outputs") / "splits"))
    parser.add_argument("--primary-gate", default="G6")
    parser.add_argument("--fallback-gate", default="G2")
    parser.add_argument("--hard-cap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seconds-per-image", type=float, default=4.05)
    parser.add_argument("--model-id", default="facebook/sam3")
    parser.add_argument("--sam3-env", default="sam3")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    folds = tuple(int(fold) for fold in args.folds)
    output_dir = Path(args.output_dir)
    prediction_dir = Path(args.prediction_dir)
    report_dir = Path(args.report_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    prediction_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    anchor, anchor_info = build_anchor_scores(folds=folds)
    thresholds = fold_thresholds(anchor)
    gated = assign_gate_flags(anchor, thresholds)
    config = GateConfig(primary_gate=args.primary_gate, fallback_gate=args.fallback_gate, hard_cap=args.hard_cap, seed=args.seed)
    manifest = long_gate_manifest(gated, config)
    summary = gate_summary(gated, manifest, estimated_seconds_per_image=args.seconds_per_image)
    metrics = summarize_anchor_metrics(anchor)
    split_checks = validate_split_match(anchor, Path(args.split_dir), folds)

    anchor_path = prediction_dir / "fold0_fold4_anchor_scores.csv"
    gated_path = output_dir / "fold0_fold4_gate_flags.csv"
    manifest_path = output_dir / "gated_manifest_fold0_fold4.csv"
    summary_path = report_dir / "gate_summary.csv"
    metrics_path = report_dir / "anchor_metrics.csv"
    params_path = report_dir / "setup_params.json"

    anchor.to_csv(anchor_path, index=False)
    gated.to_csv(gated_path, index=False)
    manifest.to_csv(manifest_path, index=False)
    summary.to_csv(summary_path, index=False)
    metrics.to_csv(metrics_path, index=False)
    write_json(
        params_path,
        {
            "experiment": EXPERIMENT,
            "folds": list(folds),
            "model_id": args.model_id,
            "sam3_env": args.sam3_env,
            "fast_prompts": list(FAST_PROMPTS),
            "anchor_info": anchor_info,
            "thresholds": {str(key): value for key, value in thresholds.items()},
            "split_checks": split_checks,
        },
    )

    write_setup_report(report_dir / "setup_report.md", args, anchor, anchor_info, split_checks, anchor_path, manifest_path)
    write_anchor_summary(report_dir / "anchor_summary.md", metrics, anchor_path, metrics_path)
    write_gate_summary(report_dir / "gate_summary.md", summary, manifest, summary_path, manifest_path)

    print(f"anchor_scores={anchor_path}", flush=True)
    print(f"gated_manifest={manifest_path}", flush=True)
    print(f"selected_for_sam3={int(manifest['selected_for_sam3'].astype(bool).sum()) if len(manifest) else 0}", flush=True)
    print(f"setup_report={report_dir / 'setup_report.md'}", flush=True)


def write_setup_report(
    path: Path,
    args: argparse.Namespace,
    anchor: pd.DataFrame,
    anchor_info: dict[str, Any],
    split_checks: list[dict[str, Any]],
    anchor_path: Path,
    manifest_path: Path,
) -> None:
    e014 = anchor_info.get("e014", {})
    selected_rows_estimate = "see gate_summary.csv"
    lines = [
        "# E015B Selective SAM3 Rescoring Probe - Setup",
        "",
        "This phase uses existing OOF predictions only. It does not export raw images, crops, masks, heatmaps, visualizations, public-test inference, submissions, or train neural models.",
        "",
        "## Inputs",
        "",
        f"- E002 OOF: `outputs/oof/{anchor_info['e002_id']}_oof.csv`",
        f"- E005d OOF: `outputs/oof/{anchor_info['e005d_id']}_oof.csv`",
        f"- E014 OOF: `outputs/predictions/{anchor_info['e014_id']}/oof_predictions.csv`",
        f"- E014 best fusion available: `{bool(e014.get('available', False))}`",
        f"- E014 best fusion method: `{e014.get('best_fusion_method', 'unavailable')}`",
        "",
        "## Anchor Policy",
        "",
        "- `anchor_A = 0.5 * E002_per_fold_platt + 0.5 * E005d_per_fold_platt`.",
        "- `anchor_B = 0.95 * anchor_A + 0.05 * E014_best_fusion` when E014 is available.",
        f"- Primary anchor column: `{anchor_info['primary_anchor_column']}`.",
        f"- Rows: `{len(anchor)}` across folds `{sorted(anchor['fold'].astype(int).unique().tolist())}`.",
        "",
        "## SAM3 Policy",
        "",
        f"- Conda env expected for extraction: `{args.sam3_env}`.",
        f"- Model id: `{args.model_id}`.",
        f"- Fast prompts only: {fast_prompt_policy_summary()}.",
        f"- Prompt count per gated image: `{len(FAST_PROMPTS)}`.",
        f"- Runtime expectation: `{args.seconds_per_image:.2f}` seconds/image before model load, selected rows `{selected_rows_estimate}`.",
        "",
        "## Split Checks",
        "",
        markdown_table(pd.DataFrame(split_checks)),
        "",
        "## Generated Artifacts",
        "",
        f"- Anchor scores: `{anchor_path}`",
        f"- Gate manifest: `{manifest_path}`",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_anchor_summary(path: Path, metrics: pd.DataFrame, anchor_path: Path, metrics_path: Path) -> None:
    lines = [
        "# E015B Anchor Summary",
        "",
        "Higher scores mean more fraudulent. The expected all-fold baseline from E014a is `E002_E005d_per_fold_platt_average` FREUID 0.038269; this report is restricted to fold0/fold4.",
        "",
        markdown_table(metrics),
        "",
        "## Generated Artifacts",
        "",
        f"- `{anchor_path}`",
        f"- `{metrics_path}`",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_gate_summary(path: Path, summary: pd.DataFrame, manifest: pd.DataFrame, summary_path: Path, manifest_path: Path) -> None:
    selected = manifest.loc[manifest["selected_for_sam3"].astype(bool)] if len(manifest) else pd.DataFrame()
    lines = [
        "# E015B Gate Summary",
        "",
        "Gates are defined from anchor scores, fold thresholds, and E002/E005d rank disagreement. Labels are reported only for local validation diagnostics.",
        "",
        f"- Selected SAM3 gate rows: `{len(selected)}`",
        f"- Selected gate name: `{selected['gate_name'].iloc[0] if len(selected) else 'none'}`",
        "",
        markdown_table(summary),
        "",
        "## Generated Artifacts",
        "",
        f"- `{summary_path}`",
        f"- `{manifest_path}`",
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
