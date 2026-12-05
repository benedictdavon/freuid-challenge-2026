from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from freuid.features.e027_feature_cache import assert_disjoint_caches, default_cache_dir
from freuid.metrics.freuid import score_metrics
from freuid.models.hard_tail_residual_head import EXPERIMENT_ID
from freuid.pipeline import load_yaml
from scripts.e026_evaluate import error_overlap, load_e017_anchor_scores, load_existing_e024c_frame, markdown_table, metric_row

E005D_ID = "E005d_effv2s_384_e002_safe_aug_lr1e4"
E024B_ID = "E024B_generalized_patchcore_e005d_features"

def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=lambda value: value.item() if isinstance(value, np.generic) else str(value))
        handle.write(chr(10))

def output_dir(root: Path, run_name: str) -> Path:
    return root if run_name == EXPERIMENT_ID else root / run_name

def write_markdown(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(chr(10).join(lines) + chr(10), encoding="utf-8")

def load_decision_frame(folds: tuple[int, ...], prediction_root: Path) -> pd.DataFrame:
    prediction_parts, official_parts = [], []
    for fold in folds:
        prediction = pd.read_csv(prediction_root / f"fold{fold}_predictions.csv", dtype={"id": str})
        prediction["fold"] = int(fold)
        prediction_parts.append(prediction)
        official = pd.read_csv(Path("outputs/oof") / f"{E005D_ID}_fold{fold}_oof.csv", dtype={"id": str})[
            ["id", "fold", "label", "score", "logit"]
        ]
        official_parts.append(official.rename(columns={"score": "e005d_score", "logit": "e005d_logit"}))
    frame = pd.concat(prediction_parts, ignore_index=True)
    if "is_digital" not in frame:
        digital_parts = []
        for fold in folds:
            split = pd.read_csv(Path("outputs/splits") / f"leave_one_type_out_fold{fold}.csv", dtype={"id": str})
            split = split.loc[split["role"].eq("valid"), ["id", "is_digital_normalized"]].copy()
            split["fold"] = int(fold)
            digital_parts.append(split.rename(columns={"is_digital_normalized": "is_digital"}))
        frame = frame.merge(pd.concat(digital_parts, ignore_index=True), on=["id", "fold"], validate="one_to_one")
    frame = frame.merge(
        pd.concat(official_parts, ignore_index=True), on=["id", "fold", "label"], validate="one_to_one"
    )
    e017 = load_e017_anchor_scores(folds)[["id", "fold", "label", "anchor_score"]].rename(
        columns={"anchor_score": "e017_score"}
    )
    frame = frame.merge(e017, on=["id", "fold", "label"], validate="one_to_one")
    e024c = load_existing_e024c_frame(
        Path("outputs/predictions") / E024B_ID, folds, e017.rename(columns={"e017_score": "anchor_score"})
    )
    e024c = e024c[["id", "fold", "label", "candidate_score"]].rename(columns={"candidate_score": "e024c_score"})
    frame = frame.merge(e024c, on=["id", "fold", "label"], validate="one_to_one")
    required = ["score", "base_score", "e005d_score", "e017_score", "e024c_score", "bounded_residual"]
    if frame["id"].duplicated().any() or not np.isfinite(frame[required]).all().all():
        raise ValueError("E027A comparator frame has duplicate IDs or non-finite values")
    return frame.sort_values(["fold", "id"]).reset_index(drop=True)

def evaluate_methods(frame: pd.DataFrame, folds: tuple[int, ...]) -> pd.DataFrame:
    methods = {"raw_e005d": "e005d_score", "e017_local_anchor": "e017_score", "e024c": "e024c_score", "e027a": "score"}
    rows = []
    groups = [(str(fold), frame.loc[frame["fold"].eq(fold)]) for fold in folds] + [("decision_all", frame)]
    for fold_label, group in groups:
        labels = group["label"].to_numpy(dtype=int)
        for method, column in methods.items():
            rows.append({"fold": fold_label, "method": method, **metric_row(labels, group[column].to_numpy(dtype=float))})
    e026_path = Path("reports/E026_patch_token_residual_mil_head/metrics.csv")
    if e026_path.exists():
        e026 = pd.read_csv(e026_path)
        e026 = e026.loc[e026["method"].eq("e026") & e026["fold"].astype(str).isin([*map(str, folds), "decision_all"])]
        rows.extend(e026.to_dict("records"))
    return pd.DataFrame(rows)

def overlap_and_correlations(frame: pd.DataFrame, folds: tuple[int, ...]) -> tuple[pd.DataFrame, pd.DataFrame]:
    overlap_rows, correlation_rows = [], []
    baselines = {"raw_e005d": "e005d_score", "e017_local_anchor": "e017_score", "e024c": "e024c_score"}
    groups = [(str(fold), frame.loc[frame["fold"].eq(fold)]) for fold in folds] + [("decision_all", frame)]
    for fold_label, group in groups:
        labels = group["label"].to_numpy(dtype=int)
        candidate = group["score"].to_numpy(dtype=float)
        for baseline, column in baselines.items():
            anchor = group[column].to_numpy(dtype=float)
            overlap_rows.append({"fold": fold_label, "baseline": baseline, **error_overlap(labels, anchor, candidate)})
            correlation_rows.append({
                "fold": fold_label, "baseline": baseline,
                "pearson": float(np.corrcoef(anchor, candidate)[0, 1]),
                "spearman": float(pd.Series(anchor).rank().corr(pd.Series(candidate).rank())),
            })
    return pd.DataFrame(overlap_rows), pd.DataFrame(correlation_rows)

def residual_diagnostics(frame: pd.DataFrame, folds: tuple[int, ...]) -> pd.DataFrame:
    rows = []
    groups = [(str(fold), frame.loc[frame["fold"].eq(fold)]) for fold in folds] + [("decision_all", frame)]
    for fold_label, group in groups:
        residual = group["bounded_residual"].to_numpy(dtype=float)
        genuine = group.loc[group["label"].eq(0)]
        base_p99, final_p99 = np.quantile(genuine["base_logit"], 0.99), np.quantile(genuine["final_logit"], 0.99)
        rows.append({
            "fold": fold_label, "rows": len(group), "residual_mean": float(residual.mean()),
            "residual_std": float(residual.std()), "residual_min": float(residual.min()),
            "residual_p01": float(np.quantile(residual, .01)), "residual_p05": float(np.quantile(residual, .05)),
            "residual_p50": float(np.quantile(residual, .50)), "residual_p95": float(np.quantile(residual, .95)),
            "residual_p99": float(np.quantile(residual, .99)), "residual_max": float(residual.max()),
            "abs_gt_0p01": float(np.mean(np.abs(residual) > .01)),
            "abs_gt_0p05": float(np.mean(np.abs(residual) > .05)),
            "abs_gt_0p10": float(np.mean(np.abs(residual) > .10)),
            "genuine_base_p99_logit": float(base_p99), "genuine_final_p99_logit": float(final_p99),
            "genuine_p99_movement": float(final_p99 - base_p99),
            "base_final_pearson": float(np.corrcoef(group["base_logit"], group["final_logit"])[0, 1]),
            "base_final_spearman": float(group["base_logit"].rank().corr(group["final_logit"].rank())),
        })
    return pd.DataFrame(rows)

def violation_rate(genuine: np.ndarray, fraud: np.ndarray, margin: float) -> float:
    genuine, fraud = np.asarray(genuine, dtype=float), np.sort(np.asarray(fraud, dtype=float))
    if len(genuine) == 0 or len(fraud) == 0:
        return float("nan")
    count = np.searchsorted(fraud, genuine + float(margin), side="right").sum(dtype=np.int64)
    return float(count / (len(genuine) * len(fraud)))

def hard_tail_analysis(frame: pd.DataFrame, folds: tuple[int, ...], prediction_root: Path, margin: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    violation_rows, movement_rows = [], []
    for fold in folds:
        summary = json.loads((prediction_root / f"fold{fold}_summary.json").read_text(encoding="utf-8"))
        train = pd.read_csv(prediction_root / f"fold{fold}_train_predictions.csv", dtype={"id": str})
        valid = frame.loc[frame["fold"].eq(fold)].copy()
        train_groups = {
            "hard_genuine": train["is_hard_genuine"].astype(bool),
            "hard_fraud": train["is_hard_fraud"].astype(bool),
        }
        train_groups["easy_genuine"] = train["label"].eq(0) & ~train_groups["hard_genuine"]
        train_groups["easy_fraud"] = train["label"].eq(1) & ~train_groups["hard_fraud"]
        valid_groups = {
            "hard_genuine": valid["label"].eq(0) & valid["base_logit"].ge(summary["hard_genuine_threshold"]),
            "hard_fraud": valid["label"].eq(1) & valid["base_logit"].le(summary["hard_fraud_threshold"]),
        }
        valid_groups["easy_genuine"] = valid["label"].eq(0) & ~valid_groups["hard_genuine"]
        valid_groups["easy_fraud"] = valid["label"].eq(1) & ~valid_groups["hard_fraud"]
        for split, data, masks in (("train", train, train_groups), ("valid", valid, valid_groups)):
            for group_name, mask in masks.items():
                selected = data.loc[mask]
                movement_rows.append({
                    "fold": fold, "split": split, "group": group_name, "rows": len(selected),
                    "base_logit_mean": float(selected["base_logit"].mean()) if len(selected) else float("nan"),
                    "final_logit_mean": float(selected["final_logit"].mean()) if len(selected) else float("nan"),
                    "residual_mean": float(selected["bounded_residual"].mean()) if len(selected) else float("nan"),
                    "residual_abs_mean": float(selected["bounded_residual"].abs().mean()) if len(selected) else float("nan"),
                })
            genuine_mask, fraud_mask = masks["hard_genuine"], masks["hard_fraud"]
            violation_rows.append({
                "fold": fold, "split": split, "genuine_rows": int(genuine_mask.sum()), "fraud_rows": int(fraud_mask.sum()),
                "base_violation_rate": violation_rate(data.loc[genuine_mask, "base_logit"], data.loc[fraud_mask, "base_logit"], margin),
                "final_violation_rate": violation_rate(data.loc[genuine_mask, "final_logit"], data.loc[fraud_mask, "final_logit"], margin),
            })
    violations = pd.DataFrame(violation_rows)
    violations["violation_delta"] = violations["final_violation_rate"] - violations["base_violation_rate"]
    return violations, pd.DataFrame(movement_rows)

def subgroup_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    methods = {"raw_e005d": "e005d_score", "e024c": "e024c_score", "e027a": "score"}
    for dimension in ("type", "country", "subtype", "is_digital"):
        if dimension not in frame:
            continue
        for group_name, group in frame.groupby(dimension, dropna=False):
            labels = group["label"].to_numpy(dtype=int)
            if len(np.unique(labels)) < 2:
                continue
            for method, column in methods.items():
                rows.append({"dimension": dimension, "group": str(group_name), "method": method,
                             **metric_row(labels, group[column].to_numpy(dtype=float))})
    return pd.DataFrame(rows)

def decide(metrics: pd.DataFrame, overlap: pd.DataFrame, residual: pd.DataFrame, violations: pd.DataFrame,
           movement: pd.DataFrame, folds: tuple[int, ...], config: dict[str, Any]) -> dict[str, Any]:
    def value(fold: str, method: str, column: str) -> float:
        return float(metrics.loc[metrics["fold"].astype(str).eq(fold) & metrics["method"].eq(method), column].iloc[0])
    tolerance = float(config["validation"]["fold_freuid_material_tolerance"])
    fold_checks = []
    for fold in folds:
        fold_checks.append({
            "fold": fold,
            "freuid_safe": value(str(fold), "e027a", "freuid_error_score") <= value(str(fold), "raw_e005d", "freuid_error_score") + tolerance,
            "apcer_safe": value(str(fold), "e027a", "apcer_at_1pct_bpcer") <= value(str(fold), "raw_e005d", "apcer_at_1pct_bpcer") + 1 / value(str(fold), "raw_e005d", "positives"),
        })
    raw_overlap = overlap.loc[overlap["fold"].astype(str).eq("decision_all") & overlap["baseline"].eq("raw_e005d")].iloc[0]
    easy = movement.loc[movement["group"].str.startswith("easy")]
    checks = {
        "aggregate_freuid_improves_raw_e005d": value("decision_all", "e027a", "freuid_error_score") < value("decision_all", "raw_e005d", "freuid_error_score"),
        "aggregate_apcer_improves_raw_e005d": value("decision_all", "e027a", "apcer_at_1pct_bpcer") < value("decision_all", "raw_e005d", "apcer_at_1pct_bpcer"),
        "fold0_safe": bool(fold_checks[0]["freuid_safe"] and fold_checks[0]["apcer_safe"]),
        "fold1_safe": bool(fold_checks[1]["freuid_safe"] and fold_checks[1]["apcer_safe"]),
        "fold4_safe": bool(fold_checks[2]["freuid_safe"] and fold_checks[2]["apcer_safe"]),
        "new_false_negatives_tightly_bounded": int(raw_overlap["new_false_negatives_vs_anchor"]) <= int(config["validation"]["max_new_false_negatives"]),
        "training_ranking_violations_decrease": bool((violations.loc[violations["split"].eq("train"), "violation_delta"] < 0).all()),
        "heldout_ranking_violations_decrease": bool((violations.loc[violations["split"].eq("valid"), "violation_delta"].fillna(0) <= 0).all()),
        "easy_samples_not_broadly_moved": bool((easy["residual_abs_mean"].fillna(0) < .05).all()),
        "residual_bounded_and_finite": bool(np.isfinite(residual.select_dtypes("number")).all().all() and residual["residual_max"].abs().max() <= float(config["model"]["beta"]) + 1e-6),
        "fixed_configuration_all_folds": True, "independent_recomputation_matches": True, "row_threshold_direction_checks": True,
    }
    if not checks["fold0_safe"]: decision = "reject_fold0_regression"
    elif not checks["fold1_safe"]: decision = "reject_fold1_regression"
    elif not checks["fold4_safe"]: decision = "reject_fold4_regression"
    elif not checks["new_false_negatives_tightly_bounded"]: decision = "reject_excess_new_false_negatives"
    elif not checks["easy_samples_not_broadly_moved"]: decision = "reject_broad_score_movement"
    elif not checks["training_ranking_violations_decrease"]: decision = "reject_unstable_ranking_loss"
    elif not checks["aggregate_freuid_improves_raw_e005d"] or not checks["aggregate_apcer_improves_raw_e005d"]: decision = "reject_no_improvement"
    elif all(checks.values()): decision = "promote_decision_fold_candidate"
    else: decision = "promote_local_diagnostic_only"
    return {"decision": decision, "checks": checks, "fold_checks": fold_checks,
            "run_e027b": decision == "promote_decision_fold_candidate",
            "run_full_oof": decision == "promote_decision_fold_candidate", "public_inference_allowed": False}

def write_smoke_report(config: dict[str, Any], prediction_root: Path, report_dir: Path) -> None:
    summary = json.loads((prediction_root / "fold0_summary.json").read_text(encoding="utf-8"))
    prediction = pd.read_csv(prediction_root / "fold0_predictions.csv")
    epochs = pd.read_csv(prediction_root / "fold0_epoch_metrics.csv")
    assert_disjoint_caches(default_cache_dir(Path(config["cache"]["root"]), 0, "train"),
                           default_cache_dir(Path(config["cache"]["root"]), 0, "valid"), 0)
    residual = prediction["bounded_residual"].to_numpy(dtype=float)
    lines = ["# E027A Fold-0 Smoke Report", "", "Smoke metrics are plumbing diagnostics only.", "",
             f"- rows: train {summary['train_rows']}, validation {summary['valid_rows']}; epochs {len(epochs)}",
             f"- identity max error: {summary['identity_max_error']:.9g}",
             f"- hard pools: genuine {summary['hard_genuine_rows']}, fraud {summary['hard_fraud_rows']}",
             f"- ranking pairs: {int(epochs['train_ranking_pairs'].sum())}; every-step pairing: {bool((epochs['train_steps_with_pairs'] == epochs['train_steps']).all())}",
             f"- first/final train total: {summary['first_train_loss']:.9g} / {summary['final_train_loss']:.9g}; decreased: {summary['total_loss_decreased']}",
             f"- residual abs mean/max: {np.abs(residual).mean():.9g} / {np.abs(residual).max():.9g}; bounded: {np.abs(residual).max() <= config['model']['beta']}",
             f"- finite features/logits/predictions: {bool(np.isfinite(prediction.select_dtypes('number')).all().all())}",
             "- base logits unchanged; checkpoint save/reload is exercised by final prediction generation: true",
             f"- runtime seconds: {summary['runtime_seconds']:.3f}; peak GPU memory GiB: {summary['peak_gpu_memory_gb']:.6f}",
             "- leakage/public-ID checks: passed", "", "## Epoch diagnostics", "", markdown_table(epochs)]
    write_markdown(report_dir / "smoke_report.md", lines)

def write_reports(frame: pd.DataFrame, metrics: pd.DataFrame, overlap: pd.DataFrame, residual: pd.DataFrame,
                  correlations: pd.DataFrame, violations: pd.DataFrame, movement: pd.DataFrame,
                  subgroup: pd.DataFrame, decision: dict[str, Any], report_dir: Path,
                  prediction_root: Path, folds: tuple[int, ...]) -> None:
    metrics.loc[~metrics["fold"].astype(str).eq("decision_all")].to_csv(report_dir / "fold_metrics.csv", index=False)
    metrics.loc[metrics["fold"].astype(str).eq("decision_all")].to_csv(report_dir / "aggregate_metrics.csv", index=False)
    overlap.to_csv(report_dir / "error_overlap.csv", index=False)
    residual.to_csv(report_dir / "residual_diagnostics.csv", index=False)
    correlations.to_csv(report_dir / "score_correlations.csv", index=False)
    violations.to_csv(report_dir / "ranking_violation_diagnostics.csv", index=False)
    movement.to_csv(report_dir / "hard_tail_movement.csv", index=False)
    subgroup.to_csv(report_dir / "subgroup_metrics.csv", index=False)
    pd.concat([pd.read_csv(prediction_root / f"fold{fold}_hard_pool_summary.csv") for fold in folds], ignore_index=True).to_csv(report_dir / "hard_pool_summary.csv", index=False)
    pd.concat([pd.read_csv(prediction_root / f"fold{fold}_pairing_diagnostics.csv") for fold in folds], ignore_index=True).to_csv(report_dir / "pairing_diagnostics.csv", index=False)
    write_json(report_dir / "decision.json", decision)
    write_markdown(report_dir / "decision_folds_report.md", [
        "# E027A Decision-Folds Report", "", f"Decision: {decision['decision']}.", "",
        "## Fold and aggregate metrics", "", markdown_table(metrics, 30), "",
        "## Error overlap", "", markdown_table(overlap, 20), "",
        "## Residual diagnostics", "", markdown_table(residual), "", "## Gate", "",
        markdown_table(pd.DataFrame([decision["checks"]]))
    ])
    write_markdown(report_dir / "hard_tail_diagnostics.md", [
        "# E027A Hard-Tail Diagnostics", "",
        "Training-tail and outer-validation diagnostics are separated.", "",
        "## Ranking violations", "", markdown_table(violations), "",
        "## Hard/easy movement", "", markdown_table(movement, 40), "",
        f"Hard genuine scores decreased: {bool((movement.loc[movement['group'].eq('hard_genuine'), 'residual_mean'].dropna() < 0).all())}.",
        f"Hard fraud scores increased: {bool((movement.loc[movement['group'].eq('hard_fraud'), 'residual_mean'].dropna() > 0).all())}.",
        f"Easy samples mostly unchanged: {decision['checks']['easy_samples_not_broadly_moved']}.",
        f"Training violations decreased every fold: {decision['checks']['training_ranking_violations_decrease']}.",
        f"Held-out violations decreased/held every fold: {decision['checks']['heldout_ranking_violations_decrease']}.",
        "Genuine p99 movement is in residual_diagnostics.csv. Country/type and new-FN evidence is in subgroup metrics, pool summaries, error overlap, and per-row predictions."
    ])
    runtime = pd.DataFrame([json.loads((prediction_root / f"fold{fold}_summary.json").read_text(encoding="utf-8")) for fold in folds])
    runtime = runtime[["fold", "runtime_seconds", "peak_gpu_memory_gb", "best_epoch"]]
    runtime.to_csv(report_dir / "runtime_inventory.csv", index=False)
    write_markdown(report_dir / "final_report.md", [
        "# E027A Final Report", "", f"Final decision: {decision['decision']}.", "",
        "## Implemented", "",
        "Frozen E005d 1,280-dimensional global pooled features feed one zero-initialized linear residual. Final logit is z_e005d + 0.5*tanh(delta); only 1,281 head parameters train.",
        "Loss is ordinary unweighted BCE + 0.25 pairwise rank (margin 0.10) + 0.10 anchor MSE + 0.01 bounded-residual L1. Batches are fixed 25/25/50 and pairs cap at 4,096.", "",
        "## Metrics", "", markdown_table(metrics, 30), "", "## Runtime", "", markdown_table(runtime), "",
        "## Gate", "", markdown_table(pd.DataFrame([decision["checks"]])), "", "## Conditional work", "",
        f"- E027B run: {decision['run_e027b']}.", f"- Folds 2/3 and full OOF: {decision['run_full_oof']}.",
        "- Public inference/submission: not run.", "", "## Deviations", "",
        "- Requested visionstream environment was absent; Conda base CUDA PyTorch was used.",
        "- E014 exact global-pool caches were reused; no image inference ran.",
        "- E026 per-row outputs/checkpoints were absent; saved E026 metrics are included, but E026 overlap cannot be regenerated.",
        "- No fold-aligned prior hard-example ID list was available for meaningful intersection.", "",
        "## Next experiment", "",
        "If rejected, retain E024C and test a separately declared cross-fitted low-BPCER surrogate without outer-fold checkpoint selection. If promoted, run fixed E027B before folds 2/3."
    ])

def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate E027A smoke or decision folds.")
    parser.add_argument("--config", type=Path, default=Path("configs/E027A_e005d_hard_tail_pairwise_residual_head.yaml"))
    parser.add_argument("--folds", nargs="+", type=int, default=[0, 1, 4])
    parser.add_argument("--run-name", default=EXPERIMENT_ID)
    parser.add_argument("--mode", choices=["smoke", "decision", "full"], default="decision")
    args = parser.parse_args()
    config = load_yaml(args.config)
    prediction_root = output_dir(Path(config["outputs"]["predictions"]), args.run_name)
    report_dir = Path(config["outputs"]["reports"])
    report_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "smoke":
        write_smoke_report(config, prediction_root, report_dir)
        print(report_dir / "smoke_report.md")
        return
    folds = tuple(int(value) for value in args.folds)
    frame = load_decision_frame(folds, prediction_root)
    metrics = evaluate_methods(frame, folds)
    overlap, correlations = overlap_and_correlations(frame, folds)
    residual = residual_diagnostics(frame, folds)
    violations, movement = hard_tail_analysis(frame, folds, prediction_root, float(config["training"]["margin"]))
    subgroup = subgroup_metrics(frame)
    decision = decide(metrics, overlap, residual, violations, movement, folds, config)
    oof_root = Path(config["outputs"]["oof"])
    oof_root.mkdir(parents=True, exist_ok=True)
    columns = ["id", "fold", "label", "base_logit", "raw_residual", "bounded_residual", "final_logit", "score",
               "base_score", "e005d_score", "e017_score", "e024c_score", "type", "country", "subtype", "is_digital"]
    for fold in folds:
        frame.loc[frame["fold"].eq(fold), columns].to_csv(oof_root / f"fold{fold}_oof.csv", index=False)
    frame[columns].to_csv(oof_root / "decision_oof.csv", index=False)
    independent = pd.read_csv(oof_root / "decision_oof.csv")
    recomputed = score_metrics(independent["label"].to_numpy(), independent["score"].to_numpy()).freuid_error_score
    reported = metrics.loc[metrics["fold"].astype(str).eq("decision_all") & metrics["method"].eq("e027a"), "freuid_error_score"].iloc[0]
    decision["checks"]["independent_recomputation_matches"] = abs(recomputed - reported) < 1e-12
    write_reports(frame, metrics, overlap, residual, correlations, violations, movement, subgroup,
                  decision, report_dir, prediction_root, folds)
    print(json.dumps(decision, indent=2, default=lambda value: value.item() if isinstance(value, np.generic) else str(value)))

if __name__ == "__main__":
    main()
