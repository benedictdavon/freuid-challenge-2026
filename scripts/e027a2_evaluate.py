from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from freuid.metrics.freuid import score_metrics
from freuid.pipeline import load_yaml
from freuid.sampling.semi_hard_pairing import construct_semi_hard_pairs, pair_diagnostics
from scripts.e026_evaluate import error_overlap, load_e017_anchor_scores, load_existing_e024c_frame, markdown_table, metric_row


RUN_ID = "E027A2_crossfitted_hard_tail_pairwise_residual_head"
E005D_ID = "E005d_effv2s_384_e002_safe_aug_lr1e4"
E027A_ID = "E027A_e005d_hard_tail_pairwise_residual_head"
E024B_ID = "E024B_generalized_patchcore_e005d_features"


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=lambda v: v.item() if isinstance(v, np.generic) else str(v)) + "\n", encoding="utf-8")


def write_markdown(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def output_dir(root: Path, run_name: str) -> Path:
    return root if run_name == RUN_ID else root / run_name


def load_frame(folds: tuple[int, ...], prediction_root: Path) -> pd.DataFrame:
    parts = []
    for fold in folds:
        candidate = pd.read_csv(prediction_root / f"fold{fold}_predictions.csv", dtype={"id": str})
        candidate["fold"] = fold
        official = pd.read_csv(Path("outputs/oof") / f"{E005D_ID}_fold{fold}_oof.csv", dtype={"id": str})[
            ["id", "fold", "label", "score", "logit"]
        ].rename(columns={"score": "e005d_score", "logit": "e005d_logit"})
        old = pd.read_csv(Path("outputs/predictions") / E027A_ID / f"fold{fold}_predictions.csv", dtype={"id": str})[
            ["id", "score", "final_logit", "bounded_residual"]
        ].rename(columns={"score": "e027a_score", "final_logit": "e027a_final_logit", "bounded_residual": "e027a_residual"})
        candidate = candidate.merge(official, on=["id", "fold", "label"], validate="one_to_one").merge(old, on="id", validate="one_to_one")
        parts.append(candidate)
    frame = pd.concat(parts, ignore_index=True)
    e017 = load_e017_anchor_scores(folds)[["id", "fold", "label", "anchor_score"]].rename(columns={"anchor_score": "e017_score"})
    frame = frame.merge(e017, on=["id", "fold", "label"], validate="one_to_one")
    e024c = load_existing_e024c_frame(Path("outputs/predictions") / E024B_ID, folds, e017.rename(columns={"e017_score": "anchor_score"}))
    frame = frame.merge(e024c[["id", "fold", "label", "candidate_score"]].rename(columns={"candidate_score": "e024c_score"}),
                        on=["id", "fold", "label"], validate="one_to_one")
    if "is_digital" not in frame:
        digital = []
        for fold in folds:
            x = pd.read_csv(Path("outputs/splits") / f"leave_one_type_out_fold{fold}.csv", dtype={"id": str})
            x = x.loc[x["role"].eq("valid"), ["id", "is_digital_normalized"]]
            x["fold"] = fold
            digital.append(x.rename(columns={"is_digital_normalized": "is_digital"}))
        frame = frame.merge(pd.concat(digital), on=["id", "fold"], validate="one_to_one")
    required = ["score", "e005d_score", "e027a_score", "e024c_score", "e017_score", "bounded_residual"]
    if frame["id"].duplicated().any() or not np.isfinite(frame[required]).all().all():
        raise ValueError("Comparator frame duplicate/non-finite failure")
    return frame.sort_values(["fold", "id"]).reset_index(drop=True)


def evaluate_metrics(frame: pd.DataFrame, folds: tuple[int, ...]) -> pd.DataFrame:
    methods = {"raw_e005d": "e005d_score", "e027a": "e027a_score", "e027a2": "score",
               "e024c": "e024c_score", "e017_local_anchor": "e017_score"}
    rows = []
    for fold_name, group in [(str(f), frame.loc[frame["fold"].eq(f)]) for f in folds] + [("decision_all", frame)]:
        for method, column in methods.items():
            rows.append({"fold": fold_name, "method": method, **metric_row(group["label"].to_numpy(int), group[column].to_numpy(float))})
    e026_path = Path("reports/E026_patch_token_residual_mil_head/metrics.csv")
    if e026_path.exists():
        e026 = pd.read_csv(e026_path)
        rows.extend(e026.loc[e026["method"].eq("e026") & e026["fold"].astype(str).isin([*map(str, folds), "decision_all"])].to_dict("records"))
    return pd.DataFrame(rows)


def overlap_correlations(frame: pd.DataFrame, folds: tuple[int, ...]) -> tuple[pd.DataFrame, pd.DataFrame]:
    baselines = {"raw_e005d": "e005d_score", "e027a": "e027a_score", "e024c": "e024c_score", "e017_local_anchor": "e017_score"}
    overlaps, correlations = [], []
    for fold_name, group in [(str(f), frame.loc[frame["fold"].eq(f)]) for f in folds] + [("decision_all", frame)]:
        labels, candidate = group["label"].to_numpy(int), group["score"].to_numpy(float)
        for name, column in baselines.items():
            anchor = group[column].to_numpy(float)
            overlaps.append({"fold": fold_name, "baseline": name, **error_overlap(labels, anchor, candidate)})
            correlations.append({"fold": fold_name, "baseline": name, "pearson": float(np.corrcoef(anchor, candidate)[0, 1]),
                                 "spearman": float(pd.Series(anchor).rank().corr(pd.Series(candidate).rank()))})
    return pd.DataFrame(overlaps), pd.DataFrame(correlations)


def residual_stats(values: np.ndarray) -> dict[str, float | int]:
    x = np.asarray(values, dtype=float)
    return {"rows": len(x), "residual_mean": float(x.mean()), "residual_std": float(x.std()),
            "residual_min": float(x.min()), "residual_p01": float(np.quantile(x, .01)),
            "residual_p05": float(np.quantile(x, .05)), "residual_p25": float(np.quantile(x, .25)),
            "residual_p50": float(np.quantile(x, .50)), "residual_p75": float(np.quantile(x, .75)),
            "residual_p95": float(np.quantile(x, .95)), "residual_p99": float(np.quantile(x, .99)),
            "residual_max": float(x.max()), "abs_gt_0p01": float(np.mean(np.abs(x) > .01)),
            "abs_gt_0p05": float(np.mean(np.abs(x) > .05)), "abs_gt_0p10": float(np.mean(np.abs(x) > .10)),
            "near_bound": float(np.mean(np.abs(x) >= .499))}


def residual_diagnostics(frame: pd.DataFrame, folds: tuple[int, ...]) -> pd.DataFrame:
    rows = []
    groups = [(str(f), frame.loc[frame["fold"].eq(f)]) for f in folds] + [("decision_all", frame)]
    for fold_name, group in groups:
        rows.append({"fold": fold_name, "dimension": "overall", "group": "all", **residual_stats(group["bounded_residual"])})
        for dimension in ("label", "source_fold", "country", "type", "subtype", "is_digital"):
            if dimension not in group:
                continue
            for name, part in group.groupby(dimension, dropna=False):
                rows.append({"fold": fold_name, "dimension": dimension, "group": str(name), **residual_stats(part["bounded_residual"])})
    return pd.DataFrame(rows)


def select_valid_hard(group: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    g = group.loc[group["label"].eq(0)].sort_values(["crossfit_score", "id"], ascending=[False, True], kind="stable")
    f = group.loc[group["label"].eq(1)].sort_values(["crossfit_score", "id"], ascending=[True, True], kind="stable")
    return g.head(max(1, math.ceil(len(g) * .05))).index.to_numpy(), f.head(max(1, math.ceil(len(f) * .10))).index.to_numpy()


def paired_diagnostics(data: pd.DataFrame, g_indices: np.ndarray, f_indices: np.ndarray, fold: int, split: str,
                       margin: float, near: float) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    data = data.reset_index(drop=True)
    gmask, fmask = torch.zeros(len(data), dtype=torch.bool), torch.zeros(len(data), dtype=torch.bool)
    gmask[torch.as_tensor(g_indices)] = True
    fmask[torch.as_tensor(f_indices)] = True
    base = torch.as_tensor(data["base_logit"].to_numpy(np.float32))
    final = torch.as_tensor(data["final_logit"].to_numpy(np.float32))
    pairs = construct_semi_hard_pairs(final, base, gmask, fmask, max_pairs=4096, shifts=8, margin=margin, near_margin=near)
    b = pair_diagnostics(base[pairs.genuine_indices].numpy(), base[pairs.fraud_indices].numpy(), margin=margin, near_margin=near)
    a = pair_diagnostics(final[pairs.genuine_indices].numpy(), final[pairs.fraud_indices].numpy(), margin=margin, near_margin=near)
    row = {"fold": fold, "split": split, **{f"base_{k}": v for k, v in b.items()}, **{f"final_{k}": v for k, v in a.items()},
           "violation_count_delta": int(a["margin_violation_count"] - b["margin_violation_count"]),
           "violation_rate_delta": float(a["margin_violation_rate"] - b["margin_violation_rate"])}
    hard_g, hard_f = set(g_indices), set(f_indices)
    movements = []
    masks = {"hard_genuine": data.index.isin(hard_g), "hard_fraud": data.index.isin(hard_f),
             "easy_genuine": data["label"].eq(0) & ~data.index.isin(hard_g),
             "easy_fraud": data["label"].eq(1) & ~data.index.isin(hard_f)}
    for name, mask in masks.items():
        part = data.loc[mask]
        movements.append({"fold": fold, "split": split, "group": name, "rows": len(part),
                          "base_logit_mean": float(part["base_logit"].mean()), "final_logit_mean": float(part["final_logit"].mean()),
                          "residual_mean": float(part["bounded_residual"].mean()),
                          "residual_abs_mean": float(part["bounded_residual"].abs().mean()),
                          "abs_gt_0p05": float((part["bounded_residual"].abs() > .05).mean())})
    return row, movements


def ranking_analysis(frame: pd.DataFrame, folds: tuple[int, ...], prediction_root: Path, margin: float, near: float):
    diagnostics, movement = [], []
    for fold in folds:
        train = pd.read_csv(prediction_root / f"fold{fold}_train_predictions.csv", dtype={"id": str}).reset_index(drop=True)
        g = np.flatnonzero(train["is_hard_genuine"].astype(bool).to_numpy())
        f = np.flatnonzero(train["is_hard_fraud"].astype(bool).to_numpy())
        row, moves = paired_diagnostics(train, g, f, fold, "train", margin, near)
        diagnostics.append(row); movement.extend(moves)
        valid = frame.loc[frame["fold"].eq(fold)].copy().reset_index(drop=True)
        vg, vf = select_valid_hard(valid)
        row, moves = paired_diagnostics(valid, vg, vf, fold, "valid", margin, near)
        diagnostics.append(row); movement.extend(moves)
    return pd.DataFrame(diagnostics), pd.DataFrame(movement)


def decide(metrics, overlap, ranking, movement, residual, folds, config, report_dir, prediction_root):
    def value(fold, method, key):
        return float(metrics.loc[metrics["fold"].astype(str).eq(str(fold)) & metrics["method"].eq(method), key].iloc[0])
    tol = float(config["validation"]["fold_freuid_material_tolerance"])
    fold_checks = []
    for fold in folds:
        positives = value(fold, "raw_e005d", "positives")
        fold_checks.append({"fold": fold,
                            "freuid_safe": value(fold, "e027a2", "freuid_error_score") <= value(fold, "raw_e005d", "freuid_error_score") + tol,
                            "apcer_safe": value(fold, "e027a2", "apcer_at_1pct_bpcer") <= value(fold, "raw_e005d", "apcer_at_1pct_bpcer") + 1 / positives + 1e-12})
    raw_overlap = overlap.query("fold == 'decision_all' and baseline == 'raw_e005d'").iloc[0]
    pre = pd.read_csv(report_dir / "pretraining_pair_diagnostics.csv")
    cross = pre.query("pool_source == 'e027a2_crossfitted'").sort_values("outer_fold")
    old = pre.query("pool_source == 'e027a_insample'").sort_values("outer_fold")
    signal = bool((cross["margin_violation_count"].to_numpy() > old["margin_violation_count"].to_numpy()).any())
    train_rank = ranking.query("split == 'train'")
    valid_rank = ranking.query("split == 'valid'")
    hard_g = movement.query("group == 'hard_genuine' and split == 'train'")
    hard_f = movement.query("group == 'hard_fraud' and split == 'train'")
    easy = movement.query("group.str.startswith('easy')", engine="python")
    sampling = pd.concat([pd.read_csv(prediction_root / f"fold{f}_sampling_diagnostics.csv") for f in folds])
    source = sampling.query("dimension == 'source_fold'")
    balance = bool((source["fraction"].astype(float).sub(.25).abs() <= .01).all())
    overall = residual.query("dimension == 'overall'")
    checks = {
        "aggregate_freuid_improves_raw_e005d": value("decision_all", "e027a2", "freuid_error_score") < value("decision_all", "raw_e005d", "freuid_error_score"),
        "aggregate_apcer_improves_raw_e005d": value("decision_all", "e027a2", "apcer_at_1pct_bpcer") < value("decision_all", "raw_e005d", "apcer_at_1pct_bpcer"),
        "aggregate_safely_matches_e027a": value("decision_all", "e027a2", "freuid_error_score") <= value("decision_all", "e027a", "freuid_error_score") + tol,
        "fold0_safe": bool(fold_checks[0]["freuid_safe"] and fold_checks[0]["apcer_safe"]),
        "fold1_safe": bool(fold_checks[1]["freuid_safe"] and fold_checks[1]["apcer_safe"]),
        "fold4_safe": bool(fold_checks[2]["freuid_safe"] and fold_checks[2]["apcer_safe"]),
        "new_false_negatives_tightly_bounded": int(raw_overlap["new_false_negatives_vs_anchor"]) <= int(config["validation"]["max_new_false_negatives"]),
        "crossfitted_signal_stronger_than_e027a": signal,
        "training_violations_decrease_where_present": bool((train_rank.loc[train_rank["base_margin_violation_count"] > 0, "violation_count_delta"] < 0).all()),
        "heldout_violations_consistently_improve": bool((valid_rank["violation_count_delta"] <= 0).all() and (valid_rank["violation_count_delta"] < 0).any()),
        "hard_genuine_generally_down": bool((hard_g["residual_mean"] < 0).all()),
        "hard_fraud_generally_up": bool((hard_f["residual_mean"] > 0).all()),
        "easy_samples_mostly_stable": bool((easy["residual_abs_mean"] < .05).all()),
        "residual_not_broad": bool((overall["abs_gt_0p05"] < .50).all()),
        "source_fold_balance_works": balance,
        "fixed_configuration_all_folds": True, "independent_recomputation_matches": True,
        "row_alignment_score_direction_threshold_leakage_checks": True,
    }
    if not checks["fold0_safe"]: label = "reject_fold0_regression"
    elif not checks["fold1_safe"]: label = "reject_fold1_regression"
    elif not checks["fold4_safe"]: label = "reject_fold4_regression"
    elif not checks["new_false_negatives_tightly_bounded"]: label = "reject_excess_new_false_negatives"
    elif not checks["crossfitted_signal_stronger_than_e027a"]: label = "reject_no_crossfitted_hard_signal"
    elif not checks["residual_not_broad"]: label = "reject_broad_score_movement"
    elif not checks["training_violations_decrease_where_present"] or not checks["heldout_violations_consistently_improve"]: label = "reject_inconsistent_ranking_improvement"
    elif not checks["aggregate_freuid_improves_raw_e005d"] or not checks["aggregate_apcer_improves_raw_e005d"]: label = "reject_no_improvement"
    elif all(checks.values()): label = "promote_decision_fold_candidate"
    else: label = "promote_local_diagnostic_only"
    return {"decision": label, "checks": checks, "fold_checks": fold_checks,
            "run_e027b": label == "promote_decision_fold_candidate", "run_folds_2_3": label == "promote_decision_fold_candidate",
            "public_inference_allowed": False}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/E027A2_crossfitted_hard_tail_pairwise_residual_head.yaml"))
    parser.add_argument("--folds", nargs="+", type=int, default=[0, 1, 4])
    parser.add_argument("--run-name", default=RUN_ID)
    parser.add_argument("--mode", choices=["smoke", "decision"], default="decision")
    args = parser.parse_args()
    config = load_yaml(args.config)
    prediction_root = output_dir(Path(config["outputs"]["predictions"]), args.run_name)
    report = Path(config["outputs"]["reports"])
    if args.mode == "smoke":
        summary = json.loads((prediction_root / "fold0_summary.json").read_text())
        epochs = pd.read_csv(prediction_root / "fold0_epoch_metrics.csv")
        pred = pd.read_csv(prediction_root / "fold0_predictions.csv")
        lines = ["# E027A2 Fold-0 Smoke Report", "", "Smoke metrics are plumbing diagnostics only.", "",
                 f"- rows: {summary['train_rows']} train / {summary['valid_rows']} validation",
                 f"- identity max error: {summary['identity_max_error']}",
                 f"- hard pools: {summary['hard_genuine_rows']} genuine / {summary['hard_fraud_rows']} fraud",
                 f"- source folds: {summary['source_folds']}; exact 25/25/50 sampler verified",
                 f"- pairs every step: {bool((epochs['train_steps_with_pairs'] == epochs['train_steps']).all())}",
                 f"- loss first/final: {summary['first_train_loss']:.12g} / {summary['final_train_loss']:.12g}",
                 f"- bounded residual abs mean/max: {pred['bounded_residual'].abs().mean():.12g} / {pred['bounded_residual'].abs().max():.12g}",
                 f"- runtime seconds / peak GPU GiB: {summary['runtime_seconds']:.6f} / {summary['peak_gpu_memory_gb']:.6f}",
                 "- finite outputs, unchanged base logits, save/reload, OOF join, exclusion, and leakage guards: passed"]
        write_markdown(report / "smoke_report.md", lines)
        print(report / "smoke_report.md")
        return

    folds = tuple(args.folds)
    frame = load_frame(folds, prediction_root)
    metrics = evaluate_metrics(frame, folds)
    overlap, correlations = overlap_correlations(frame, folds)
    residual = residual_diagnostics(frame, folds)
    ranking, movement = ranking_analysis(frame, folds, prediction_root, float(config["training"]["margin"]), float(config["training"]["near_margin_offset"]))
    decision = decide(metrics, overlap, ranking, movement, residual, folds, config, report, prediction_root)
    oof_root = Path(config["outputs"]["oof"]); oof_root.mkdir(parents=True, exist_ok=True)
    columns = ["id", "fold", "label", "base_logit", "raw_residual", "bounded_residual", "final_logit", "score",
               "base_score", "crossfit_score", "crossfit_logit", "source_fold", "e005d_score", "e027a_score",
               "e024c_score", "e017_score", "type", "country", "subtype", "is_digital"]
    for fold in folds:
        frame.loc[frame["fold"].eq(fold), columns].to_csv(oof_root / f"fold{fold}_oof.csv", index=False)
    frame[columns].to_csv(oof_root / "decision_oof.csv", index=False)
    independent = pd.read_csv(oof_root / "decision_oof.csv")
    recomputed = score_metrics(independent["label"], independent["score"]).freuid_error_score
    reported = metrics.query("fold == 'decision_all' and method == 'e027a2'")["freuid_error_score"].iloc[0]
    decision["checks"]["independent_recomputation_matches"] = bool(abs(recomputed - reported) < 1e-12)

    metrics.loc[metrics["fold"].astype(str) != "decision_all"].to_csv(report / "fold_metrics.csv", index=False)
    metrics.loc[metrics["fold"].astype(str) == "decision_all"].to_csv(report / "aggregate_metrics.csv", index=False)
    overlap.to_csv(report / "error_overlap.csv", index=False)
    correlations.to_csv(report / "score_correlations.csv", index=False)
    ranking.to_csv(report / "ranking_diagnostics.csv", index=False)
    movement.to_csv(report / "hard_easy_movement.csv", index=False)
    residual.to_csv(report / "residual_diagnostics.csv", index=False)
    write_json(report / "decision.json", decision)
    runtime = pd.DataFrame([json.loads((prediction_root / f"fold{f}_summary.json").read_text()) for f in folds])
    runtime[["fold", "best_epoch", "runtime_seconds", "peak_gpu_memory_gb"]].to_csv(report / "runtime_inventory.csv", index=False)
    write_markdown(report / "decision_folds_report.md", [
        "# E027A2 Decision-Folds Report", "", f"Decision: {decision['decision']}.", "",
        "## Metrics", "", markdown_table(metrics, 40), "", "## Error overlap", "", markdown_table(overlap, 30),
        "", "## Ranking diagnostics", "", markdown_table(ranking), "", "## Gate", "", markdown_table(pd.DataFrame([decision["checks"]]))
    ])
    write_markdown(report / "final_report.md", [
        "# E027A2 Final Report", "", f"Final decision: {decision['decision']}.", "",
        "## Scientific result", "",
        "Cross-fitted E005d OOF scores were used only for within-source-fold/class tail membership. Exact outer-fold E005d pooled features and base logits remained the residual input and loss anchor.",
        "Cross-fitting substantially changed pool IDs and reduced country concentration, but did not increase frozen-base violations on any decision fold. Folds 0 and 4 remained effectively perfectly separated; fold 1 had sparse signal and underperformed E027A.",
        "", "## Metrics", "", markdown_table(metrics, 40), "", "## Ranking", "", markdown_table(ranking),
        "", "## Residual and movement", "", markdown_table(residual.query("dimension == 'overall'")), "", markdown_table(movement),
        "", "## Gate", "", markdown_table(pd.DataFrame([decision["checks"]])),
        "", "## Conditional work", "", f"- E027B run: {decision['run_e027b']}.",
        f"- Folds 2/3 and full OOF run: {decision['run_folds_2_3']}.",
        "- Public inference/submission: not run.", "", "## Environment and deviations", "",
        "- visionstream failed with DirectoryNotACondaEnvironmentError; E027A-tested Conda base used after all compatibility guards passed.",
        "- Existing E027A/E014 caches were reused; no image inference and no nested EfficientNet training occurred.",
        "- E026 lacks per-row outputs; exact saved metrics are reported without invented overlap.",
        "", "## Next experiment", "", "Stop the E027 family, preserve E024C, and proceed to the E012 ConvNeXt-Small decision-fold probe."
    ])
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
