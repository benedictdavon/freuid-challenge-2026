from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from freuid.external.sunlight_training import (
    DEFAULT_CHECKPOINT_NAME,
    EXPERIMENT,
    SunlightRunConfig,
    fold_decision_payload,
    pilot_learning_status,
    run_training,
)


REPORT_DIR = Path("reports") / EXPERIMENT


def markdown_table(rows: list[dict[str, Any]], columns: list[str]) -> str:
    if not rows:
        return ""
    frame = pd.DataFrame(rows)
    view = frame[columns].copy()
    for column in view.columns:
        if pd.api.types.is_float_dtype(view[column]):
            view[column] = view[column].map(lambda value: "" if pd.isna(value) else f"{value:.6f}")
    view = view.astype(str)
    header = "| " + " | ".join(view.columns) + " |"
    separator = "| " + " | ".join(["---"] * len(view.columns)) + " |"
    body = ["| " + " | ".join(row) + " |" for row in view.to_numpy()]
    return "\n".join([header, separator, *body])


def write_lr_report(pilot_rows: list[dict[str, Any]], selected: dict[str, Any] | None) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    lines = [
        "# E022 Sunlight/CueNet Weak Fine-Tuning LR Search",
        "",
        "- Checkpoint used: `ICCV2025_DeepID_Detection_1st_Sunlight-002.pt`.",
        "- Raw logits/probability interpretation: CueNet map sigmoid is disabled during fine-tuning; raw map logits use BCEWithLogitsLoss and image probabilities are `sigmoid(top_1pct_mean_logit)`.",
        "- Pooling: top-1% mean over raw map logits.",
        "- Public inference/submission: not run.",
        "",
        "## Pilot Results",
        "",
        markdown_table(
            pilot_rows,
            [
                "lr",
                "scope",
                "epochs",
                "passed",
                "cause",
                "train_loss_delta",
                "freuid_error_score",
                "apcer_at_1pct_bpcer",
                "auc_secondary",
                "score_fraud_mean",
                "score_genuine_mean",
                "runtime_seconds",
                "peak_gpu_memory_gb",
            ],
        ),
        "",
        "## Decision",
        "",
    ]
    if selected is None:
        lines.append("- All configured pilot candidates failed; E022 is rejected unless fallback scope is run later.")
    else:
        lines.append(f"- Selected pilot: scope `{selected['scope']}`, LR `{selected['lr']}`.")
    (REPORT_DIR / "lr_search_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_fold_decision(path: Path, *, fold: int, summary: dict[str, Any], decision: dict[str, Any], promoted: bool, reason: str) -> None:
    best = summary["best_metrics"]
    lines = [
        f"# E022 Fold{fold} Decision",
        "",
        f"- Checkpoint used: `{summary['checkpoint_used']}`.",
        f"- Raw logits/probability interpretation: {summary['raw_logits_probability_interpretation']}",
        f"- Pooling: `{summary['pooling']}`.",
        f"- Trainable modules: `{summary['trainable']['scope']}`.",
        f"- Trainable param count: `{summary['trainable']['trainable_params']}`.",
        f"- LR: `{summary['config']['lr']}`.",
        f"- Runtime seconds: `{summary['runtime_seconds']:.2f}`.",
        f"- Peak GPU memory GB: `{summary['peak_gpu_memory_gb']:.3f}`.",
        f"- Decision: `{'promote' if promoted else 'reject'}` - {reason}.",
        "",
        "## Metrics",
        "",
        markdown_table(
            [
                {"method": "E005d_baseline", **decision["baseline_metrics"]},
                {"method": "E022", **decision["metrics"]},
            ],
            ["method", "freuid_error_score", "audet", "apcer_at_1pct_bpcer", "auc_secondary", "threshold_at_1pct_bpcer"],
        ),
        "",
        "## Loss Curves",
        "",
        markdown_table(
            [
                {
                    "epoch": best["epoch"],
                    "train_loss": best["train_loss"],
                    "train_first_window_loss": best["train_first_window_loss"],
                    "train_last_window_loss": best["train_last_window_loss"],
                    "validation_loss": best["validation_loss"],
                }
            ],
            ["epoch", "train_loss", "train_first_window_loss", "train_last_window_loss", "validation_loss"],
        ),
        "",
        "## Score Distribution",
        "",
        markdown_table([decision["score_distribution"]], ["rows", "min", "p01", "p05", "median", "mean", "std", "p95", "p99", "max"]),
        "",
        "## Map Quantiles",
        "",
        markdown_table(
            [
                {key: value for key, value in best.items() if key.startswith("map_prob_")},
                {key: value for key, value in best.items() if key.startswith("map_logit_")},
            ],
            [key for key in best if key.startswith("map_prob_")][:5] or [key for key in best if key.startswith("map_logit_")][:5],
        ),
        "",
        "## FN Recovery/New FNs vs E005d",
        "",
        markdown_table([decision["false_negative_overlap_vs_e005d"]], list(decision["false_negative_overlap_vs_e005d"].keys())),
        "",
        "- Public inference/submission: not run.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run bounded E022 Sunlight/CueNet weak-supervised LR diagnostics.")
    parser.add_argument("--run-pilots", action="store_true")
    parser.add_argument("--run-full-fold0", action="store_true")
    parser.add_argument("--run-fold4", action="store_true")
    parser.add_argument("--pilot-epochs", type=int, default=1)
    parser.add_argument("--full-epochs", type=int, default=2)
    parser.add_argument("--max-train-rows", type=int, default=4000)
    parser.add_argument("--max-valid-rows", type=int, default=2000)
    parser.add_argument("--full-max-train-rows", type=int, default=-1)
    parser.add_argument("--full-max-valid-rows", type=int, default=-1)
    parser.add_argument("--max-long-side", type=int, default=768)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum-steps", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default=None)
    parser.add_argument("--checkpoint-name", default=DEFAULT_CHECKPOINT_NAME)
    parser.add_argument("--pooling", default="top1_mean")
    parser.add_argument("--logsumexp-tau", type=float, default=1.0)
    parser.add_argument("--spike-penalty-weight", type=float, default=0.0)
    parser.add_argument("--ranking-loss-weight", type=float, default=0.0)
    parser.add_argument("--fraud-tail-loss-weight", type=float, default=0.0)
    parser.add_argument("--ranking-margin", type=float, default=1.0)
    return parser.parse_args()


def pilot_cfg(lr: float, scope: str, args: argparse.Namespace) -> SunlightRunConfig:
    return SunlightRunConfig(
        fold=0,
        lr=lr,
        scope=scope,
        epochs=int(args.pilot_epochs),
        max_train_rows=int(args.max_train_rows),
        max_valid_rows=int(args.max_valid_rows),
        max_long_side=int(args.max_long_side),
        batch_size=int(args.batch_size),
        grad_accum_steps=int(args.grad_accum_steps),
        num_workers=int(args.num_workers),
        checkpoint_name=str(args.checkpoint_name),
        run_kind="pilot",
        encoder_lr=3e-6 if scope == "last_stage_decoder" else None,
        decoder_lr=1e-5 if scope == "last_stage_decoder" else None,
        pooling=str(args.pooling),
        logsumexp_tau=float(args.logsumexp_tau),
        spike_penalty_weight=float(args.spike_penalty_weight),
        ranking_loss_weight=float(args.ranking_loss_weight),
        fraud_tail_loss_weight=float(args.fraud_tail_loss_weight),
        ranking_margin=float(args.ranking_margin),
    )


def main() -> None:
    args = parse_args()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    candidates = [(1e-5, "decoder_head"), (3e-5, "decoder_head"), (3e-6, "decoder_head"), (1e-6, "decoder_head"), (1e-4, "decoder_head")]
    pilot_rows: list[dict[str, Any]] = []
    selected: dict[str, Any] | None = None
    summaries: list[dict[str, Any]] = []
    if args.run_pilots:
        for lr, scope in candidates:
            summary = run_training(pilot_cfg(lr, scope, args), device=args.device)
            status = pilot_learning_status(summary)
            best = summary["best_metrics"]
            row = {
                "lr": lr,
                "scope": scope,
                "epochs": args.pilot_epochs,
                **status,
                "apcer_at_1pct_bpcer": best["apcer_at_1pct_bpcer"],
                "runtime_seconds": summary["runtime_seconds"],
                "peak_gpu_memory_gb": summary["peak_gpu_memory_gb"],
                "run_dir": summary["run_dir"],
            }
            pilot_rows.append(row)
            summaries.append(summary)
            write_lr_report(pilot_rows, selected)
            if status["passed"]:
                selected = {"lr": lr, "scope": scope, "summary": summary}
                break
        if selected is None:
            summary = run_training(pilot_cfg(1e-5, "last_stage_decoder", args), device=args.device)
            status = pilot_learning_status(summary)
            best = summary["best_metrics"]
            row = {
                "lr": 1e-5,
                "scope": "last_stage_decoder",
                "epochs": args.pilot_epochs,
                **status,
                "apcer_at_1pct_bpcer": best["apcer_at_1pct_bpcer"],
                "runtime_seconds": summary["runtime_seconds"],
                "peak_gpu_memory_gb": summary["peak_gpu_memory_gb"],
                "run_dir": summary["run_dir"],
            }
            pilot_rows.append(row)
            summaries.append(summary)
            if status["passed"]:
                selected = {"lr": 1e-5, "scope": "last_stage_decoder", "summary": summary}
        write_lr_report(pilot_rows, selected)
        (REPORT_DIR / "pilot_summaries.json").write_text(json.dumps(summaries, indent=2, default=str) + "\n", encoding="utf-8")

    if selected is None and (REPORT_DIR / "selected_pilot.json").exists():
        selected = json.loads((REPORT_DIR / "selected_pilot.json").read_text(encoding="utf-8"))
    elif selected is not None:
        serializable = {"lr": selected["lr"], "scope": selected["scope"]}
        (REPORT_DIR / "selected_pilot.json").write_text(json.dumps(serializable, indent=2) + "\n", encoding="utf-8")

    if selected is None:
        print("No selected pilot; stop before full fold0.", flush=True)
        return

    if args.run_full_fold0:
        full_cfg = SunlightRunConfig(
            fold=0,
            lr=float(selected["lr"]),
            scope=str(selected["scope"]),
            epochs=int(args.full_epochs),
            max_train_rows=None if args.full_max_train_rows < 0 else int(args.full_max_train_rows),
            max_valid_rows=None if args.full_max_valid_rows < 0 else int(args.full_max_valid_rows),
            max_long_side=int(args.max_long_side),
            batch_size=int(args.batch_size),
            grad_accum_steps=int(args.grad_accum_steps),
            num_workers=int(args.num_workers),
            checkpoint_name=str(args.checkpoint_name),
            run_kind="full",
            encoder_lr=3e-6 if selected["scope"] == "last_stage_decoder" else None,
            decoder_lr=1e-5 if selected["scope"] == "last_stage_decoder" else None,
            pooling=str(args.pooling),
            logsumexp_tau=float(args.logsumexp_tau),
            spike_penalty_weight=float(args.spike_penalty_weight),
            ranking_loss_weight=float(args.ranking_loss_weight),
            fraud_tail_loss_weight=float(args.fraud_tail_loss_weight),
            ranking_margin=float(args.ranking_margin),
        )
        summary = run_training(full_cfg, device=args.device)
        preds = pd.read_csv(Path(summary["outputs"]["best_predictions"]), dtype={"id": str})
        decision = fold_decision_payload(0, preds)
        metrics = decision["metrics"]
        baseline = decision["baseline_metrics"]
        promoted = (
            metrics["freuid_error_score"] < 0.183787
            or metrics["apcer_at_1pct_bpcer"] < 0.252049
            or metrics["auc_secondary"] > 0.90
        ) and not (metrics["freuid_error_score"] > 0.25 or metrics["auc_secondary"] < 0.80)
        reason = "fold0 gate passed" if promoted else "fold0 gate failed"
        write_fold_decision(REPORT_DIR / "fold0_decision.md", fold=0, summary=summary, decision=decision, promoted=promoted, reason=reason)
        (REPORT_DIR / "fold0_summary.json").write_text(json.dumps({"summary": summary, "decision": decision, "promoted": promoted}, indent=2, default=str) + "\n", encoding="utf-8")
        if not promoted:
            print("Full fold0 failed; stop before fold4.", flush=True)
            return

    if args.run_fold4:
        full_cfg = SunlightRunConfig(
            fold=4,
            lr=float(selected["lr"]),
            scope=str(selected["scope"]),
            epochs=int(args.full_epochs),
            max_train_rows=None if args.full_max_train_rows < 0 else int(args.full_max_train_rows),
            max_valid_rows=None if args.full_max_valid_rows < 0 else int(args.full_max_valid_rows),
            max_long_side=int(args.max_long_side),
            batch_size=int(args.batch_size),
            grad_accum_steps=int(args.grad_accum_steps),
            num_workers=int(args.num_workers),
            checkpoint_name=str(args.checkpoint_name),
            run_kind="full",
            encoder_lr=3e-6 if selected["scope"] == "last_stage_decoder" else None,
            decoder_lr=1e-5 if selected["scope"] == "last_stage_decoder" else None,
            pooling=str(args.pooling),
            logsumexp_tau=float(args.logsumexp_tau),
            spike_penalty_weight=float(args.spike_penalty_weight),
            ranking_loss_weight=float(args.ranking_loss_weight),
            fraud_tail_loss_weight=float(args.fraud_tail_loss_weight),
            ranking_margin=float(args.ranking_margin),
        )
        summary = run_training(full_cfg, device=args.device)
        preds = pd.read_csv(Path(summary["outputs"]["best_predictions"]), dtype={"id": str})
        decision = fold_decision_payload(4, preds)
        metrics = decision["metrics"]
        overlap = decision["false_negative_overlap_vs_e005d"]
        promoted = metrics["freuid_error_score"] <= 0.06 and metrics["apcer_at_1pct_bpcer"] <= 0.11 and overlap["new_false_negatives"] <= 100
        reason = "fold4 gate passed" if promoted else "fold4 gate failed"
        write_fold_decision(REPORT_DIR / "fold4_decision.md", fold=4, summary=summary, decision=decision, promoted=promoted, reason=reason)
        (REPORT_DIR / "fold4_summary.json").write_text(json.dumps({"summary": summary, "decision": decision, "promoted": promoted}, indent=2, default=str) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
